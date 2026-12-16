"""Deterministic, metered sub-calibration with one level of child obligations."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction as F
from inspect import signature
from itertools import combinations, product
import math
from random import Random
from types import MappingProxyType
from typing import Callable, Hashable, Mapping, Sequence

import numpy as np
from numpy.polynomial import Polynomial

from .m13_contracts import IndependentTrialLedger, MeasurementReceipt
from .m13_credit import EconomicEntry, M13CreditLedger


READ_COST = F(3, 100)


class InvestigationStatus(str, Enum):
    RESOLVED = "RESOLVED"
    REFUTED = "REFUTED"
    UNRESOLVED = "UNRESOLVED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


def _text(value):
    return type(value) is str and bool(value)


def _freeze_strings(record, *names):
    for name in names:
        values = getattr(record, name)
        if not isinstance(values, (tuple, list)) or not all(map(_text, values)):
            raise ValueError("Expected a sequence of nonempty strings")
        object.__setattr__(record, name, tuple(values))


@dataclass(frozen=True)
class InvestigationObligation:
    obligation_id: str
    parent_id: str | None
    depth: int
    unresolved_premise: str
    competing_hypotheses: tuple[str, ...]
    decision_criteria: tuple[str, ...]
    allowed_protocol_ids: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    remaining_reads: int
    remaining_cost: float | F
    remaining_time: int

    def __post_init__(self):
        if type(self.depth) is not int or self.depth not in (1, 2):
            raise ValueError("Recursion depth cap exceeded")
        if (not _text(self.obligation_id) or not _text(self.unresolved_premise)
                or (self.depth == 1 and self.parent_id is not None)
                or (self.depth == 2 and not _text(self.parent_id))
                or self.parent_id == self.obligation_id):
            raise ValueError("Invalid investigation lineage")
        if (any(type(x) is not int or x < 0 for x in (self.remaining_reads, self.remaining_time))
                or isinstance(self.remaining_cost, bool) or not math.isfinite(self.remaining_cost)
                or self.remaining_cost < 0):
            raise ValueError("Invalid investigation budget")
        _freeze_strings(self, "competing_hypotheses", "decision_criteria",
                        "allowed_protocol_ids", "evidence_refs")


@dataclass(frozen=True)
class InvestigationResult:
    obligation_id: str
    status: InvestigationStatus
    posterior_summary: tuple[tuple[str, float], ...]
    established_premises: tuple[str, ...]
    invalidated_versions: tuple[str, ...]
    receipt_ids: tuple[str, ...]
    cost: float
    llm_calls: int = 0

    def __post_init__(self):
        if type(self.llm_calls) is not int or self.llm_calls != 0:
            raise ValueError("Deterministic investigations cannot use LLM calls")
        if not _text(self.obligation_id) or not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError("Invalid investigation result")
        summary = tuple((key, float(value)) for key, value in self.posterior_summary)
        if any(not _text(key) or not math.isfinite(v) for key, v in summary):
            raise ValueError("Invalid posterior summary")
        object.__setattr__(self, "posterior_summary", summary)
        object.__setattr__(self, "status", InvestigationStatus(self.status))
        _freeze_strings(self, "established_premises", "invalidated_versions", "receipt_ids")


@dataclass(frozen=True)
class InvestigationFrame:
    root_obligation_id: str
    active_child_id: str | None
    dependency_versions: tuple[str, ...]
    budget_reservation_id: str

    def __post_init__(self):
        if (not _text(self.root_obligation_id) or not _text(self.budget_reservation_id)
                or (self.active_child_id is not None and not _text(self.active_child_id))):
            raise ValueError("Missing investigation or reservation identifier")
        _freeze_strings(self, "dependency_versions")


class RecursiveInvestigationExecutor:
    """One physical trial. Each dispatched scalar costs one read and one clock tick.

    A child exclusively holds the active frame until it returns. Its journal is
    a suffix of the root journal, so resuming the parent never refunds a read.
    """

    def __init__(self, root: InvestigationObligation, *, instrument_id: str = "instrument",
                 credit: M13CreditLedger | None = None, trials: IndependentTrialLedger | None = None,
                 read_cost: float | F = READ_COST, measurement_epoch: int = 1,
                 calibration_generation: int = 1):
        if root.depth != 1 or not _text(instrument_id):
            raise ValueError("Expected a root obligation and an instrument")
        if isinstance(read_cost, bool) or not math.isfinite(read_cost) or read_cost < 0:
            raise ValueError("Expected a finite nonnegative read tariff")
        if any(type(v) is not int or v < 0 for v in (measurement_epoch, calibration_generation)):
            raise ValueError("Expected nonnegative integer measurement and calibration versions")
        self.root = root
        self.instrument_id = instrument_id
        self.read_cost = F(str(read_cost))
        self.measurement_epoch = measurement_epoch
        self.calibration_generation = calibration_generation
        self.credit = credit if credit is not None else M13CreditLedger()
        self.trials = trials if trials is not None else IndependentTrialLedger()
        self._active = root
        self._reserved: set[str] = set()
        self._start = 0
        self._first_receipt = 0
        self._history: list[str] = []
        self._receipts: list[str] = []

    @property
    def frame(self) -> InvestigationFrame:
        active = self._active
        child_id = active.obligation_id if active.depth == 2 else None
        return InvestigationFrame(self.root.obligation_id, child_id, active.evidence_refs,
                                  active.obligation_id + "/budget")

    @property
    def reads(self) -> int:
        return len(self._history)

    @property
    def elapsed_time(self) -> int:
        return self.reads

    @property
    def cost(self) -> float:
        return float(self.reads * self.read_cost)

    @property
    def receipt_ids(self) -> tuple[str, ...]:
        return tuple(self._receipts)

    def _fits(self, reads: int, cost: F, time: int) -> bool:
        used = self.reads - self._start
        return (used + reads <= self._active.remaining_reads
                and used + time <= self._active.remaining_time
                and used * self.read_cost + cost <= F(str(self._active.remaining_cost)))

    def reserve_child_budget(
        self, child: InvestigationObligation,
    ) -> InvestigationFrame | InvestigationResult:
        if self._active.depth == 2:
            raise ValueError("Recursion depth cap exceeded")
        if (child.depth != 2 or child.parent_id != self.root.obligation_id
                or child.obligation_id in self._reserved
                or not set(child.allowed_protocol_ids) <= set(self.root.allowed_protocol_ids)):
            raise ValueError("Invalid child or unauthorized protocol")
        if not self._fits(child.remaining_reads, F(str(child.remaining_cost)), child.remaining_time):
            return InvestigationResult(child.obligation_id, InvestigationStatus.BUDGET_EXHAUSTED,
                                       (), (), (), (), 0.0)
        self._reserved.add(child.obligation_id)
        self._active = child
        self._start = self.reads
        self._first_receipt = len(self._receipts)
        return self.frame

    def read(self, protocol_id: str, acquire: Callable, *args: float,
             frame: InvestigationFrame | None = None) -> float | InvestigationResult:
        """Debit before dispatch. Only the reserved frame may read during a child."""
        if (frame is not None or self._active.depth == 2) and frame != self.frame:
            raise ValueError("Inactive investigation frame")
        if protocol_id not in self._active.allowed_protocol_ids:
            raise ValueError("Unauthorized protocol")
        if not self._fits(1, self.read_cost, 1):
            return self.finish(InvestigationStatus.BUDGET_EXHAUSTED)
        trial = self.root.obligation_id
        key = f"{trial}/read/{self.reads + 1}"
        if any(r.receipt_id == key for r in self.trials.receipts):
            raise ValueError("Duplicate physical acquisition")
        self.credit.record(EconomicEntry(key, trial, c_probe=float(self.read_cost),
                                         exploratory=True, step=self.reads + 1))
        self._history.append(f"{protocol_id}{args}")
        value = float(acquire(*args))
        self.trials.append(MeasurementReceipt(
            key, protocol_id, self.instrument_id, self.measurement_epoch,
            self.calibration_generation, trial, trial, trial,
            self.elapsed_time, None, tuple(self._history), {"depth": self._active.depth},
            {protocol_id: value}, None, float(self.read_cost), False,
        ))
        self._receipts.append(key)
        return value

    def finish(self, status: InvestigationStatus, *, posterior=(), established=(),
               invalidated=()) -> InvestigationResult:
        """Return only the child's own receipts and cost, or the entire root trial."""
        result = InvestigationResult(
            self._active.obligation_id, status, posterior, established, invalidated,
            self.receipt_ids[self._first_receipt:], float((self.reads - self._start) * self.read_cost),
        )
        self._active = self.root
        self._start = 0
        self._first_receipt = 0
        return result


InvestigationExecutor = RecursiveInvestigationExecutor


@dataclass(frozen=True)
class NoisyShapePosterior:
    """Shape probabilities and conditional gain moments from one reference triplet."""

    status: InvestigationStatus
    shape_probabilities: Mapping[Hashable, float]
    gain_means: Mapping[Hashable, float]
    gain_variances: Mapping[Hashable, float]
    action: Hashable | None
    action_error_probability: float
    further_read_net_value_upper_bound: float


def _shape_responses(shape_weights, sigma):
    weights = (dict(shape_weights) if isinstance(shape_weights, Mapping)
               else dict(enumerate(shape_weights)))
    if not weights or not all(map(math.isfinite, weights.values())) or not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected finite shape responses and nonnegative noise")
    return weights


def infer_noisy_shape_posterior(
    y0: float, y1: float, y_quarter: float, sigma: float,
    shape_weights: Mapping[Hashable, float] | Sequence[float], *,
    prior_gain_mean: float = 0.0, prior_gain_var: float = 4.0, action_fn: Callable | None = None,
    read_cost: float = 0.03, unresolved_prob_threshold: float = 0.10,
) -> NoisyShapePosterior:
    """Infer a uniform mixture of shapes given their quarter-level response coefficients.

    A sequence labels shapes by index. The optional decision rule takes a shape
    and optionally its posterior gain mean. Under unit misclassification loss,
    distinct shapes can support the same action. The remaining Bayes error bounds
    the value of even a perfect further read. Cost cannot resolve an unsafe tie.
    """
    weights = _shape_responses(shape_weights, sigma)
    if (not all(map(math.isfinite, (y0, y1, y_quarter, prior_gain_mean, prior_gain_var, read_cost)))
            or prior_gain_var < 0 or read_cost < 0
            or not 0 <= unresolved_prob_threshold <= 1):
        raise ValueError("Invalid shape observations, noise, prior or decision parameters")

    z1, zq = float(y1 - y0), float(y_quarter - y0)
    noise = sigma ** 2
    log_mass, means, variances = {}, {}, {}
    for shape, w in weights.items():
        residual = zq - w * z1
        if noise == 0:
            tol = 16 * math.ulp(max(abs(y0), abs(y1), abs(y_quarter)))
            compatible = (abs(residual) <= tol
                          and (prior_gain_var > 0 or abs(z1 - prior_gain_mean) <= tol))
            log_mass[shape] = 0.0 if compatible else -math.inf
            means[shape], variances[shape] = z1, 0.0
            continue

        # With A = [[2, 1], [1, 2]], b = [1, w], q = b' A^-1 b, the
        # GLS gain t = b' A^-1 z / q and residual zq - w*z1 are independent.
        # The transform has determinant one. Marginalizing gain gives variances
        # prior_gain_var + noise/q and 3*q*noise respectively.
        q = 2 * (1 - w + w * w) / 3
        t = ((2 - w) * z1 + (2 * w - 1) * zq) / (3 * q)
        denom = noise + q * prior_gain_var
        means[shape] = (noise * prior_gain_mean + q * prior_gain_var * t) / denom
        variances[shape] = noise * prior_gain_var / denom
        log_mass[shape] = -0.5 * (math.log(denom) + q * (t - prior_gain_mean) ** 2 / denom
                                  + residual ** 2 / (3 * q * noise))

    peak = max(log_mass.values())
    if peak == -math.inf:
        empty = MappingProxyType({})
        return NoisyShapePosterior(InvestigationStatus.REFUTED, empty, empty, empty,
                                   None, 1.0, 1.0 - read_cost)
    mass = {m: math.exp(ll - peak) for m, ll in log_mass.items()}
    total = math.fsum(mass.values())
    probabilities = {m: p / total for m, p in mass.items()}

    if action_fn is not None:
        try:
            signature(action_fn).bind(None, 0.0)
            takes_gain = True
        except (TypeError, ValueError):
            takes_gain = False
    actions = Counter()
    for shape, probability in probabilities.items():
        if probability:
            action = shape
            if action_fn is not None:
                action = action_fn(shape, means[shape]) if takes_gain else action_fn(shape)
            actions[action] += probability
    best = max(actions, key=actions.get)
    error = math.fsum(p for action, p in actions.items() if action != best)
    resolved = error <= unresolved_prob_threshold
    return NoisyShapePosterior(
        InvestigationStatus.RESOLVED if resolved else InvestigationStatus.UNRESOLVED,
        MappingProxyType(probabilities), MappingProxyType(means), MappingProxyType(variances),
        best if resolved else None, error, error - read_cost,
    )


@dataclass(frozen=True)
class InvestigationRun:
    result: InvestigationResult
    child: InvestigationResult | None = None
    action: Hashable | None = None
    ratios: tuple[float, ...] = ()
    shape_posterior: NoisyShapePosterior | None = None

    @property
    def eligible(self) -> bool:
        return self.result.status == InvestigationStatus.RESOLVED

    @property
    def reads(self) -> int:
        return len(self.result.receipt_ids)


def _child_read(executor, premise, hypotheses, criterion, protocol, acquire, *args):
    trial = executor.root.obligation_id
    child = InvestigationObligation(
        trial + "/child", trial, 2, premise, hypotheses, (criterion,), (protocol,),
        executor.receipt_ids, 1, executor.read_cost, 1,
    )
    reservation = executor.reserve_child_budget(child)
    if isinstance(reservation, InvestigationResult):
        return reservation
    return executor.read(protocol, acquire, *args, frame=reservation)


def run_depth2_nonlinear_investigation(
    reference: Callable[[float], float], sigma: float,
    shape_weights: Mapping[Hashable, float] | Sequence[float], *,
    action_fn: Callable | None = None, read_cost: float | F = READ_COST,
    measurement_epoch: int = 1, calibration_generation: int = 1,
    max_cost: float | F | None = None, max_reads: int = 3, max_time: int = 3,
    trial_id: str = "shape", instrument_id: str = "instrument",
    credit: M13CreditLedger | None = None, trials: IndependentTrialLedger | None = None,
) -> InvestigationRun:
    """Read two anchors, then reserve a single interior read to resolve the decision."""
    weights = _shape_responses(shape_weights, sigma)
    hypotheses = tuple(f"shape={m}" for m in weights)
    root = InvestigationObligation(
        trial_id, None, 1, "calibrated decision", hypotheses, ("posterior action error",),
        ("reference",), (), max_reads, 3 * F(str(read_cost)) if max_cost is None else max_cost,
        max_time,
    )
    executor = InvestigationExecutor(
        root, instrument_id=instrument_id, credit=credit, trials=trials, read_cost=read_cost,
        measurement_epoch=measurement_epoch, calibration_generation=calibration_generation,
    )
    anchors = []
    for level in (0.0, 1.0):
        value = executor.read("reference", reference, level)
        if isinstance(value, InvestigationResult):
            return InvestigationRun(value)
        anchors.append(value)
    quarter = _child_read(executor, "interior shape", hypotheses, "joint gain and shape posterior",
                          "reference", reference, 0.25)
    if isinstance(quarter, InvestigationResult):
        return InvestigationRun(executor.finish(quarter.status), quarter)
    posterior = infer_noisy_shape_posterior(
        *anchors, quarter, sigma, weights, action_fn=action_fn, read_cost=float(read_cost),
    )
    summary = tuple((f"shape={m}", p) for m, p in posterior.shape_probabilities.items())
    child = executor.finish(posterior.status, posterior=summary)
    result = executor.finish(posterior.status, posterior=summary)
    return InvestigationRun(result, child, posterior.action, shape_posterior=posterior)


_TARGETS = (F(2, 5), F(3, 5))


def _response(x: F, mode: int) -> F:
    # Keep both aliases exactly equal before applying the common affine map.
    return x + mode * F(5, 6) * x * (1 - x)


class LocalNonlinearInstrument:
    """A signed affine instrument with independent shape modes between anchors."""

    def __init__(self, j: int, x: float | F, modes: tuple[int, ...], *, offset: float = 0,
                 gain: float = 1, sigma: float = 0, seed: int = 0):
        x = F(str(x))
        if (type(j) is not int or j not in range(4) or x not in _TARGETS
                or len(modes) != 4 or any(type(m) is not int or m not in (0, 1) for m in modes)
                or not all(map(math.isfinite, (offset, gain, sigma))) or not gain or sigma < 0):
            raise ValueError("Invalid nonlinear instrument")
        self._s = (j + x) / 4
        self._modes = tuple(modes)
        self._offset = offset
        self._gain = gain
        self.sigma = sigma
        self._rng = Random(seed)

    def _read(self, level: F) -> float:
        j = min(3, math.floor(4 * level))
        h = (j + _response(4 * level - j, self._modes[j])) / 4
        return self._offset + self._gain * float(h) + self._rng.gauss(0, self.sigma)

    def read_channel(self) -> float:
        return self._read(self._s)

    def read_reference(self, level: float) -> float:
        if not 0 <= level <= 1:
            raise ValueError("Reference must lie in [0, 1]")
        return self._read(F(str(level)))


def _possible_targets(u: float, mode: int | None) -> tuple[F, ...]:
    """Nearest response on the discrete support, preserving both aliases at 0.6."""
    errors = {(x, m): abs(u - _response(x, m)) for x, m in product(_TARGETS, (0, 1))
              if mode is None or mode == m}
    best = min(errors.values())
    if best > 0.1:
        return ()
    return tuple(x for (x, _), error in errors.items() if math.isclose(error, best, abs_tol=1e-12))


def _midpoint_mode(ref, zero, gain, j):
    midpoint = 4 * (ref - zero) / gain - j
    return min((0, 1), key=lambda m: abs(midpoint - _response(F(1, 2), m)))


def _calibrate_interval(executor, instrument, zero, gain, j) -> InvestigationResult:
    ref = _child_read(executor, f"shape of interval {j}", ("linear", "nonlinear"),
                      "nearest midpoint response", "reference", instrument.read_reference,
                      (j + 0.5) / 4)
    if isinstance(ref, InvestigationResult):
        return ref
    mode = _midpoint_mode(ref, zero, gain, j)
    return executor.finish(InvestigationStatus.RESOLVED, posterior=(("linear", 1 - mode),
                                                                   ("nonlinear", mode)),
                           established=(f"M[{j}]={mode}",))


def _run_local(instrument: LocalNonlinearInstrument, strategy: str,
               executor: RecursiveInvestigationExecutor) -> InvestigationRun:
    readings = []
    for op, fn, args in (("reference", instrument.read_reference, (0,)),
                         ("reference", instrument.read_reference, (1,)),
                         ("target", instrument.read_channel, ())):
        value = executor.read(op, fn, *args)
        if isinstance(value, InvestigationResult):
            return InvestigationRun(value)
        readings.append(value)
    zero, one, target = readings
    gain = one - zero
    if abs(gain) <= 3 * math.sqrt(2) * instrument.sigma:
        return InvestigationRun(executor.finish(InvestigationStatus.UNRESOLVED))
    scaled = 4 * (target - zero) / gain
    j = math.floor(scaled)
    u = scaled - j
    if j not in range(4):
        return InvestigationRun(executor.finish(InvestigationStatus.UNRESOLVED))

    ambiguous = len(_possible_targets(u, None)) == 2
    child = mode = denied = None
    if ambiguous and strategy == "recursive":
        child = _calibrate_interval(executor, instrument, zero, gain, j)
        if child.status == InvestigationStatus.RESOLVED:
            mode = int(dict(child.posterior_summary)["nonlinear"])
    # The fixed design always pays for interval zero, even for an easy target.
    elif strategy == "fixed" or (ambiguous and strategy == "flat"):
        interval = 0 if strategy == "fixed" else j
        ref = executor.read("reference", instrument.read_reference, (interval + 0.5) / 4)
        if isinstance(ref, InvestigationResult):
            denied = ref
        elif interval == j:
            mode = _midpoint_mode(ref, zero, gain, j)

    # Recompute the parent decision, including the unresolved tie on a denied child.
    targets = _possible_targets(u, mode)
    posterior = tuple((f"X={float(x)}", 1 / len(targets)) for x in targets)
    action = round(j + targets[0]) / 4 if targets else None
    if denied is not None:
        return InvestigationRun(replace(denied, posterior_summary=posterior), action=action)
    status = InvestigationStatus.RESOLVED if len(posterior) == 1 else InvestigationStatus.UNRESOLVED
    if child is not None and child.status != InvestigationStatus.RESOLVED:
        status = child.status
    established = (posterior[0][0],) if status == InvestigationStatus.RESOLVED else ()
    return InvestigationRun(executor.finish(status, posterior=posterior, established=established),
                            child, action)


def _local_executor(trial_id, max_reads, max_cost, max_time, credit, trials,
                    read_cost=READ_COST, measurement_epoch=1, calibration_generation=1):
    root = InvestigationObligation(
        trial_id, None, 1, "nearest actuator", ("X=0.4", "X=0.6"), ("unique target",),
        ("target", "reference"), (), max_reads, max_cost, max_time,
    )
    return RecursiveInvestigationExecutor(
        root, instrument_id="local", credit=credit, trials=trials, read_cost=read_cost,
        measurement_epoch=measurement_epoch, calibration_generation=calibration_generation,
    )


def run_local_nonlinear_investigation(
    instrument: LocalNonlinearInstrument, *, max_reads: int = 4, max_cost: float = 0.12,
    max_time: int = 4, trial_id: str = "local", credit: M13CreditLedger | None = None,
    trials: IndependentTrialLedger | None = None, read_cost: float | F = READ_COST,
    measurement_epoch: int = 1, calibration_generation: int = 1,
) -> InvestigationRun:
    executor = _local_executor(trial_id, max_reads, max_cost, max_time, credit, trials,
                               read_cost, measurement_epoch, calibration_generation)
    return _run_local(instrument, "recursive", executor)


def run_adaptive_flat_nonlinear_planner(
    instrument: LocalNonlinearInstrument, *, max_reads: int = 4, max_cost: float = 0.12,
    max_time: int = 4, trial_id: str = "flat", credit: M13CreditLedger | None = None,
    trials: IndependentTrialLedger | None = None, read_cost: float | F = READ_COST,
    measurement_epoch: int = 1, calibration_generation: int = 1,
) -> InvestigationRun:
    """Use the same conditional fourth probe directly in the root frame."""
    executor = _local_executor(trial_id, max_reads, max_cost, max_time, credit, trials,
                               read_cost, measurement_epoch, calibration_generation)
    return _run_local(instrument, "flat", executor)


@dataclass(frozen=True)
class BenchmarkScore:
    states: int
    accuracy: F
    reads: F
    child_triggers: int
    llm_calls: int

    @property
    def net_payoff(self) -> F:
        return self.accuracy - READ_COST * self.reads


def _nonadaptive_bound(states) -> BenchmarkScore:
    """Give the planner the affine calibration for free.

    A target read leaves at most three fixed references, each revealing at
    most one interval mode. Grant all three modes and maximize the number of
    correct actions in each indistinguishable group. Without any target read
    the independent modes alone cannot improve on the modal actuator.
    """
    best = max(Counter(j + (x > 0.5) for j, x, _ in states).values())
    for covered in combinations(range(4), 3):
        groups = defaultdict(Counter)
        for j, x, modes in states:
            response = _response(x, modes[j])
            observation = j, response, tuple(modes[i] for i in covered)
            groups[observation][j + (x > 0.5)] += 1
        best = max(best, sum(max(actions.values()) for actions in groups.values()))
    return BenchmarkScore(len(states), F(best, len(states)), F(4), 0, 0)


def enumerate_local_nonlinear_benchmark() -> dict[str, BenchmarkScore]:
    states = tuple(product(range(4), _TARGETS, product((0, 1), repeat=4)))
    result = {"nonadaptive_4_read_upper_bound": _nonadaptive_bound(states)}
    for name, strategy in (("parent_only_3_reads", "parent"),
                           ("parent_plus_fixed_local_ref_4_reads", "fixed"),
                           ("adaptive_recursive_depth2", "recursive"),
                           ("adaptive_flat_planner", "flat")):
        correct = reads = children = calls = 0
        for j, x, modes in states:
            instrument = LocalNonlinearInstrument(j, x, modes, offset=0.37, gain=-1.5)
            if strategy == "recursive":
                run = run_local_nonlinear_investigation(instrument)
            elif strategy == "flat":
                run = run_adaptive_flat_nonlinear_planner(instrument)
            else:
                run = _run_local(instrument, strategy, _local_executor(name, 4, 0.12, 4, None, None))
            correct += run.action == round(j + x) / 4
            reads += run.reads
            children += run.child is not None
            calls += run.result.llm_calls + (run.child.llm_calls if run.child else 0)
        n = len(states)
        result[name] = BenchmarkScore(n, F(correct, n), F(reads, n), children, calls)
    return result


class ExponentialRelaxationInstrument:
    """Continuous single or double relaxation with independent observation noise."""

    def __init__(self, c: float, A: float, k1: float, *, B: float = 0, k2: float | None = None,
                 sigma: float = 0, seed: int = 0):
        if (not all(map(math.isfinite, (c, A, k1, B, sigma))) or k1 <= 0 or sigma < 0
                or (B and k2 is None) or (k2 is not None and (not math.isfinite(k2) or k2 <= 0))):
            raise ValueError("Invalid exponential relaxation")
        self._c = c
        self._modes = ((A, k1),) if k2 is None else ((A, k1), (B, k2))
        self.sigma = sigma
        self._rng = Random(seed)

    def read(self, t: float) -> float:
        if not math.isfinite(t) or t < 0:
            raise ValueError("Invalid sample time")
        signal = self._c + math.fsum(a * math.exp(-k * t) for a, k in self._modes)
        return signal + self._rng.gauss(0, self.sigma)


def _sufficient_signal(y, sigma, min_snr):
    # Each first difference has noise standard deviation sqrt(2) * sigma.
    floor = max(16 * math.ulp(max(map(abs, y))), min_snr * math.sqrt(2) * sigma)
    return min(abs(y[1] - y[0]), abs(y[2] - y[1])) > floor


def test_single_exponential_joint_residual(
    samples: Sequence[float], sigma: float, *, min_snr: float = 3, residual_limit: float = 3,
) -> InvestigationStatus:
    """Profile out c and A, then minimize the four-sample residual over 0 < r < 1.

    The residual limit is in units of the known sample noise standard deviation.
    A boundary optimum with small residual leaves the decay rate unidentified.
    """
    if (len(samples) != 4 or not all(map(math.isfinite, samples))
            or any(not math.isfinite(x) or x <= 0 for x in (sigma, min_snr, residual_limit))):
        raise ValueError("Expected four finite samples and positive noise and thresholds")
    if not _sufficient_signal(samples, sigma, min_snr):
        return InvestigationStatus.UNRESOLVED

    # The span of (1, r**m) is also spanned by 1 and z_m = sum(r**i for i < m).
    # This basis stays well conditioned as r approaches one. After centering,
    # maximize C(r)^2 / D(r), with C = dot(y,z) and D = 4 * dot(z,z).
    y = np.asarray(samples, dtype=float) - samples[0]
    y -= y.mean()
    c = Polynomial([-y[0], y[2] + y[3], y[3]])
    d = Polynomial([3, 4, 6, 4, 3])
    stationary = (2 * c.deriv() * d - c * d.deriv()).roots()
    rates = [float(r.real) for r in stationary if abs(r.imag) < 1e-10 and 0 < r.real < 1]

    def residual(r):
        z = np.array([0, 1, 1 + r, 1 + r + r * r], dtype=float)
        z -= z.mean()
        return float(np.linalg.norm(y - z * ((y @ z) / (z @ z))))

    rate = min([*rates, 0.0, 1.0], key=residual)
    if residual(rate) > residual_limit * sigma:
        return InvestigationStatus.REFUTED
    if rate in (0, 1):
        return InvestigationStatus.UNRESOLVED
    return InvestigationStatus.RESOLVED


# This is a public statistical test, including when imported by a pytest module.
test_single_exponential_joint_residual.__test__ = False


def run_exponential_relaxation_investigation(
    instrument: ExponentialRelaxationInstrument, *, delta: float = 1, tol: float = 1e-9,
    min_snr: float = 3, residual_limit: float = 3, max_reads: int = 4,
    max_cost: float = 0.12, max_time: int = 4, trial_id: str = "relaxation",
    credit: M13CreditLedger | None = None, trials: IndependentTrialLedger | None = None,
    read_cost: float | F = READ_COST, measurement_epoch: int = 1, calibration_generation: int = 1,
) -> InvestigationRun:
    if (not math.isfinite(tol) or tol < 0
            or any(not math.isfinite(x) or x <= 0 for x in (delta, min_snr, residual_limit))):
        raise ValueError("Invalid sample interval or test thresholds")
    root = InvestigationObligation(
        trial_id, None, 1, "single exponential", ("single", "multiple"),
        ("consistent decay",), ("sample",), (), max_reads, max_cost, max_time,
    )
    executor = RecursiveInvestigationExecutor(
        root, instrument_id="relaxation", credit=credit, trials=trials, read_cost=read_cost,
        measurement_epoch=measurement_epoch, calibration_generation=calibration_generation,
    )
    y = []
    for m in range(3):
        value = executor.read("sample", instrument.read, m * delta)
        if isinstance(value, InvestigationResult):
            return InvestigationRun(value)
        y.append(value)
    if not _sufficient_signal(y, instrument.sigma, min_snr):
        return InvestigationRun(executor.finish(InvestigationStatus.UNRESOLVED))
    r1 = (y[2] - y[1]) / (y[1] - y[0])
    ratios = (r1,)
    fourth = _child_read(executor, "constant decay ratio", root.competing_hypotheses,
                         "joint residual" if instrument.sigma else "equal ratios",
                         "sample", instrument.read, 3 * delta)
    if isinstance(fourth, InvestigationResult):
        child = fourth
    else:
        y.append(fourth)
        if instrument.sigma:
            status = test_single_exponential_joint_residual(
                y, instrument.sigma, min_snr=min_snr, residual_limit=residual_limit,
            )
        else:
            r2 = (y[3] - y[2]) / (y[2] - y[1])
            ratios = (r1, r2)
            status = (InvestigationStatus.RESOLVED if 0 < r1 < 1 and abs(r1 - r2) <= tol
                      else InvestigationStatus.REFUTED)
        child = executor.finish(
            status, established=("constant decay",) if status == InvestigationStatus.RESOLVED else (),
            invalidated=("single/v1",) if status == InvestigationStatus.REFUTED else (),
        )
    accepted = child.status == InvestigationStatus.RESOLVED and not child.invalidated_versions
    result = executor.finish(child.status, established=("single exponential",) if accepted else (),
                             invalidated=child.invalidated_versions)
    return InvestigationRun(result, child, ratios=ratios)
