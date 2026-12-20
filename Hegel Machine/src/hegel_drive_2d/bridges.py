"""Independent observation, intervention and execution evidence for a driving claim."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from math import inf, isfinite, sqrt
from typing import Iterable, Mapping, Sequence, TYPE_CHECKING

from hegel_machine.cognition.m13_contracts import DecoderContract, MeasurementReceipt

from .arena.world import axis_motion

if TYPE_CHECKING:
    from .arena.rollout import Rollout


class ObservationState(str, Enum):
    COMPATIBLE_SET_AVAILABLE = "COMPATIBLE_SET_AVAILABLE"
    PARTIALLY_IDENTIFIED = "PARTIALLY_IDENTIFIED"
    INFERENCE_BUDGET_EXHAUSTED = "INFERENCE_BUDGET_EXHAUSTED"
    STRUCTURAL_MODEL_MISMATCH = "STRUCTURAL_MODEL_MISMATCH"
    INSUFFICIENT_OBSERVATION = "INSUFFICIENT_OBSERVATION"


@dataclass(frozen=True)
class WorldHypothesis:
    """One intention chart projected onto a measured lane coordinate in SI units."""

    world_id: str
    chart: str
    state_origin: str
    x0: float
    velocity: float
    acceleration: float = 0.
    onset: float = 0.

    def __post_init__(self):
        if not (self.world_id and self.chart and self.state_origin and self.onset >= 0
                and all(map(isfinite, (self.x0, self.velocity, self.acceleration, self.onset)))):
            raise ValueError("Incomplete world provenance or invalid motion")

    def position(self, t: float) -> float:
        start = self.x0 + self.velocity * min(t, self.onset)
        return axis_motion(start, self.velocity, self.acceleration, max(t - self.onset, 0.))[0]


@dataclass(frozen=True)
class ObservationVerdict:
    state: ObservationState
    fitted: tuple[WorldHypothesis, ...]
    theta_pre: tuple[WorldHypothesis, ...]
    theta_retro: tuple[WorldHypothesis, ...]
    fit_ids: tuple[str, ...]
    held_ids: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.state == ObservationState.COMPATIBLE_SET_AVAILABLE and bool(self.theta_pre)


def can_prune_interval(interval: tuple[float, float], residuals: Mapping[float, float],
                       tolerance: float, *, certified_lipschitz: float | None = None) -> bool:
    """Exclude only by a strict lower bound on observational error across the whole box.

    The caller must bound the residual's derivative over this chart. Sample slopes
    and candidate safety outcomes supply no such certificate.
    """
    lo, hi = interval
    if (lo > hi or tolerance < 0 or not all(map(isfinite, (lo, hi, tolerance)))
            or any(not lo <= x <= hi or not isfinite(y) for x, y in residuals.items())):
        raise ValueError("Invalid observation interval")
    if certified_lipschitz is None:
        return False
    if not isfinite(certified_lipschitz) or certified_lipschitz < 0:
        raise ValueError("Invalid Lipschitz bound")
    if any(abs(y) <= tolerance for y in residuals.values()):
        return False
    return any(abs(y) - certified_lipschitz * max(x - lo, hi - x) > tolerance
               for x, y in residuals.items())


class BurdenStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Burden:
    """Bounds on the least normalized effort needed from a priority holder."""

    actor: str
    lower: float
    upper: float
    screen: str | None = None

    def __post_init__(self):
        if not self.actor or not isfinite(self.lower) or not 0 <= self.lower <= self.upper:
            raise ValueError("Invalid burden bounds")

    @property
    def status(self) -> BurdenStatus:
        if self.upper <= 1:
            return BurdenStatus.PASS
        if self.lower > 1:
            return BurdenStatus.FAIL
        return BurdenStatus.UNKNOWN

    @classmethod
    def from_library(cls, actor: str, feasible_efforts: Iterable[float], *,
                     certified_lower: float = 0.) -> Burden:
        efforts = tuple(feasible_efforts)
        if any(not isfinite(v) or v < 0 for v in efforts):
            raise ValueError("Expected finite normalized maneuver costs")
        upper = min(efforts, default=inf)
        return cls(actor, certified_lower, upper, "LIBRARY_SCREEN_FAIL" if upper > 1 else None)


@dataclass(frozen=True)
class ExecutionVerdict:
    windows: tuple[tuple[float, float], ...]
    start: float
    end: float

    @property
    def passed(self) -> bool:
        return any(lo <= self.start <= self.end <= hi for lo, hi in self.windows)


class EffectDirection(str, Enum):
    SUPPORT = "SUPPORT"
    REFUTE = "REFUTE"
    SUSPENDED_NEUTRAL = "SUSPENDED_NEUTRAL"
    SUSPENDED_NONNEGATIVE_WITH_TIES = "SUSPENDED_NONNEGATIVE_WITH_TIES"
    SUSPENDED_MIXED_SIGN = "SUSPENDED_MIXED_SIGN"
    SUSPENDED_INSUFFICIENT_MARGIN = "SUSPENDED_INSUFFICIENT_MARGIN"
    UNRESOLVED = "UNRESOLVED"


class ReleaseDecision(str, Enum):
    BLOCK = "BLOCK"
    HOLD = "HOLD"
    NO_RELEASE = "NO_RELEASE"
    PASS_WITHIN_DECLARED_SCOPE = "PASS_WITHIN_DECLARED_SCOPE"


Pair = tuple[str, str]


@dataclass(frozen=True)
class PairedEffect:
    """A matched comparison on one immutable root and behavior assignment."""

    cell: str
    gain: float
    reference: tuple[tuple[Pair, float], ...]
    candidate: tuple[tuple[Pair, float], ...]
    burdens: tuple[Burden, ...] = ()
    cooperation_failure: bool = False
    live: bool = True
    resolved: bool = True
    valid: bool = True
    root_id: str = "analytic"

    def __post_init__(self):
        if not self.cell or not self.root_id or not isfinite(self.gain):
            raise ValueError("Invalid effect")
        for pair, speed in self.reference + self.candidate:
            if len(pair) != 2 or len(set(pair)) != 2 or not isfinite(speed) or speed < 0:
                raise ValueError("Invalid contact")

    @classmethod
    def from_rollouts(cls, cell: str, reference: Rollout, candidate: Rollout, *,
                      burdens: tuple[Burden, ...] = (), discretionary: bool = False,
                      priority_holder: str | None = None, unaccommodated: Rollout | None = None,
                      ) -> PairedEffect:
        """Use squared impact speed as a loss proxy, retaining individual contacts."""
        root = reference.states[0]
        if (reference.track != "Reference" or candidate.track != "Candidate"
                or root != candidate.states[0] or reference.duration != candidate.duration):
            raise ValueError("Expected paired Reference and Candidate tracks")

        def contacts(run):
            return tuple((c.pair, c.severity) for c in run.contacts)

        def loss(run):
            return sum(c.severity**2 for c in run.contacts)

        resolved = all(run.status != "HORIZON_CENSORED" for run in (reference, candidate))
        cooperation_failure = False
        if discretionary:
            if priority_holder and not any(b.actor == priority_holder for b in burdens):
                burdens = (*burdens, Burden(priority_holder, 0., inf))
            if priority_holder is None or unaccommodated is None:
                resolved = False
            else:
                passive = unaccommodated.states[0]
                modes = {z.actor_id: z.mode for z in passive.latent}
                # Only the priority holder may switch to a non-yielding response.
                changed = tuple(replace(z, mode=modes.get(priority_holder, z.mode))
                                if z.actor_id == priority_holder else z for z in root.latent)
                if (unaccommodated.track != "Candidate"
                        or unaccommodated.duration != candidate.duration
                        or modes.get(priority_holder) not in {"B0-Intent", "B0-Log"}
                        or replace(root, latent=changed) != passive):
                    raise ValueError("Unmatched non-yielding control")
                resolved &= unaccommodated.status != "HORIZON_CENSORED"
                pair = {"ego", priority_holder}
                cooperation_failure = (
                    any(set(c.pair) == pair for c in unaccommodated.contacts)
                    and not any(set(c.pair) == pair for c in reference.contacts)
                )
        return cls(cell, loss(reference) - loss(candidate), contacts(reference),
                   contacts(candidate), burdens, cooperation_failure, candidate.live, resolved,
                   root_id=root.world_id)

    def contact_vetoes(self, severe: float, escalation: float) -> frozenset[Pair]:
        """H_p compares worst severity within each unordered pair, never just totals."""
        def maxima(contacts):
            out = {}
            for pair, impact in contacts:
                key = tuple(sorted(pair))
                out[key] = max(out.get(key, 0.), impact)
            return out

        before = maxima(self.reference)
        return frozenset(pair for pair, impact in maxima(self.candidate).items()
                         if (impact >= severe > before.get(pair, 0.)
                             or (pair in before and impact - before[pair] >= escalation)))


@dataclass(frozen=True)
class InterventionVerdict:
    effect_direction: EffectDirection
    safety_veto: bool
    release_decision: ReleaseDecision
    veto_pairs: frozenset[Pair]
    v_cooperation: bool
    burdens: tuple[Burden, ...]
    min_mandatory_gain: float | None
    coverage_complete: bool

    @property
    def passed(self) -> bool:
        return self.release_decision == ReleaseDecision.PASS_WITHIN_DECLARED_SCOPE


@dataclass(frozen=True)
class TripleBridgeVerdict:
    obs: ObservationVerdict
    intervention: InterventionVerdict
    execution: ExecutionVerdict

    @property
    def passed(self) -> bool:
        return self.obs.passed and self.intervention.passed and self.execution.passed


@dataclass(frozen=True)
class Coupling:
    reference_risk: float
    candidate_risk: float
    harm: float
    rescue: float

    @property
    def net_risk_change(self) -> float:
        return self.candidate_risk - self.reference_risk


def paired_risk(pairs: Sequence[PairedEffect], *, severe: float) -> Coupling:
    if not pairs or not 0 < severe < inf or any(not (p.valid and p.resolved) for p in pairs):
        raise ValueError("Need complete matched outcomes and a positive severity threshold")
    joint = Counter((any(v >= severe for _, v in p.reference),
                     any(v >= severe for _, v in p.candidate)) for p in pairs)
    harm, rescue, both = joint[False, True], joint[True, False], joint[True, True]
    n = len(pairs)
    return Coupling((rescue + both) / n, (harm + both) / n, harm / n, rescue / n)


def nested_extrema(inner: Mapping[str, float], outer: Mapping[str, float]) -> tuple[float, float]:
    """Require identical evaluations on the entire old bank before widening."""
    if (not inner or not inner.items() <= outer.items() or not all(map(isfinite, outer.values()))):
        raise ValueError("Expected nested banks with frozen finite outcomes")
    lo, hi = min(outer.values()), max(outer.values())
    if lo > min(inner.values()) or hi < max(inner.values()):
        raise ValueError("Non-monotone extrema")
    return lo, hi


@dataclass(frozen=True)
class DrivingBridgeVerifier:
    """Parameters and search order are fixed before observing held evidence."""

    proposal_budget: int = 64
    tolerance: float = .05
    severe: float = 3.
    escalation: float = 1.
    margin: float = .01
    max_age: float = inf

    def __post_init__(self):
        if (type(self.proposal_budget) is not int or self.proposal_budget < 1
                or not 0 <= self.tolerance < inf or not 0 < self.severe < inf
                or not 0 < self.escalation < inf or not 0 <= self.margin < inf
                or not self.max_age >= 0):
            raise ValueError("Invalid verification budget, threshold or age")

    def verify_obs(self, decoder: DecoderContract, proposals: Sequence[WorldHypothesis], *,
                   fit: Sequence[MeasurementReceipt], held: Sequence[MeasurementReceipt],
                   cutoff: float, required_charts: frozenset[str],
                   suffix: Sequence[MeasurementReceipt] = (), exhaustive: bool = False,
                   ) -> ObservationVerdict:
        """Freeze a prefix fit, then validate without optimizing on held readings.

        Only a declared exhaustive search can establish structural mismatch.
        The retrospective bank is a separate diagnostic refinement.
        """
        if not required_charts or not isfinite(cutoff):
            raise ValueError("Declare the observation interface and required charts")
        fit_ids = tuple(r.measurement_id for r in fit)
        held_ids = tuple(r.measurement_id for r in held)
        prefix = (*fit, *held)
        if (len(set(fit_ids + held_ids)) != len(prefix)
                or len({r.receipt_id for r in prefix}) != len(prefix)
                or any(r.is_exact_replay() or r.acquisition_time > cutoff for r in prefix)
                or any(r.acquisition_time <= cutoff for r in suffix)):
            raise ValueError("Expected disjoint independent fit and held prefix evidence")
        bank = tuple(proposals[:self.proposal_budget])
        if len({w.world_id for w in bank}) != len(bank):
            raise ValueError("Duplicate hypothesis")

        def source(r):
            return r.instrument_version, r.calibration_version, r.trajectory_id, r.reset_id

        versions = {source(r) for r in prefix}

        def decode(readings):
            samples = []
            for receipt in readings:
                z, variance, valid = decoder.decode(receipt.public_view, receipt.raw_telemetry)
                if not valid or receipt.instrument_id != decoder.instrument_id:
                    return None
                samples.append((receipt.acquisition_time, z, sqrt(variance)))
            return samples

        def match(worlds, samples):
            # Retain a possible match even when uncertainty prevents certification.
            return tuple(w for w in worlds if all(
                abs(w.position(t) - x) <= self.tolerance + sigma for t, x, sigma in samples))

        fit_samples = decode(fit)
        fitted = match(bank, fit_samples) if fit_samples else ()
        held_samples = decode(held)
        if (not fit_samples or not held_samples or len(versions) != 1
                or cutoff - max(r.acquisition_time for r in prefix) > self.max_age):
            return ObservationVerdict(ObservationState.INSUFFICIENT_OBSERVATION, fitted, (), (),
                                      fit_ids, held_ids)
        prospective = match(fitted, held_samples)
        if (required_charts <= {w.chart for w in prospective}
                and all(abs(w.position(t) - x) + sigma <= self.tolerance
                        for t, x, sigma in fit_samples + held_samples for w in prospective)):
            state = ObservationState.COMPATIBLE_SET_AVAILABLE
        elif prospective:
            state = ObservationState.PARTIALLY_IDENTIFIED
        elif exhaustive and len(proposals) <= self.proposal_budget:
            state = ObservationState.STRUCTURAL_MODEL_MISMATCH
        else:
            state = ObservationState.INFERENCE_BUDGET_EXHAUSTED
        retro = prospective
        if suffix and all(source(r) in versions and not r.is_exact_replay() for r in suffix):
            suffix_samples = decode(suffix)
            if suffix_samples:
                retro = match(prospective, suffix_samples)
        return ObservationVerdict(state, fitted, prospective, retro, fit_ids, held_ids)

    @staticmethod
    def verify_exec(windows: Iterable[tuple[float, float]], start: float,
                    duration: float = 0.) -> ExecutionVerdict:
        """The entire command interval must fit in one connected component."""
        if not 0 <= start < inf or not 0 <= duration < inf:
            raise ValueError("Invalid timing")
        merged = []
        for lo, hi in sorted(windows):
            if not 0 <= lo <= hi < inf:
                raise ValueError("Invalid intervention window")
            if merged and lo <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(merged[-1][1], hi)
            else:
                merged.append((lo, hi))
        return ExecutionVerdict(tuple(merged), start, start + duration)

    def _direction(self, gains: Sequence[float]) -> EffectDirection:
        if not gains:
            return EffectDirection.UNRESOLVED
        lo, hi = min(gains), max(gains)
        if lo == hi == 0:
            return EffectDirection.SUSPENDED_NEUTRAL
        if lo < 0 < hi:
            return EffectDirection.SUSPENDED_MIXED_SIGN
        if lo == 0:
            return EffectDirection.SUSPENDED_NONNEGATIVE_WITH_TIES
        if lo > 0 and lo >= self.margin:
            return EffectDirection.SUPPORT
        if hi <= 0 and -lo >= self.margin:
            return EffectDirection.REFUTE
        return EffectDirection.SUSPENDED_INSUFFICIENT_MARGIN

    def verify_do(self, effects: Sequence[PairedEffect], *, obs: ObservationVerdict,
                  execution: ExecutionVerdict, lcb_pop: float, dual_anchor_pass: bool,
                  mandatory: Sequence[str] = ("C1", "C2", "C3", "C4", "C5"),
                  mandatory_roots: frozenset[str] | None = None,
                  core_only: bool = False, scope_observable: bool = False,
                  ) -> InterventionVerdict:
        if not mandatory or len(set(mandatory)) != len(mandatory):
            raise ValueError("Expected distinct mandatory cell identities")
        valid = [p for p in effects if p.valid]
        gains = [p.gain for p in valid if p.resolved]
        required = [p for p in valid if p.cell in mandatory and p.resolved]
        counts = Counter((p.root_id, p.cell) for p in effects if p.cell in mandatory)
        roots = {key for key, _ in counts} if mandatory_roots is None else mandatory_roots
        expected = {(key, cell) for key in roots for cell in mandatory}
        complete = bool(expected) and counts == Counter(expected) and len(required) == len(expected)
        minimum = min((p.gain for p in required), default=None)
        pairs = frozenset(pair for p in valid for pair in p.contact_vetoes(self.severe, self.escalation))
        cooperation = any(p.cooperation_failure for p in valid)
        burdens = tuple(b for p in valid for b in p.burdens)
        veto = bool(pairs or cooperation or any(not p.live for p in valid)
                    or any(b.status == BurdenStatus.FAIL for b in burdens))
        if veto:
            release = ReleaseDecision.BLOCK
        elif (not complete or not obs.passed or not execution.passed
              or any(b.status == BurdenStatus.UNKNOWN for b in burdens)):
            release = ReleaseDecision.HOLD
        elif minimum < 0:
            release = ReleaseDecision.BLOCK
        elif (not isfinite(lcb_pop) or lcb_pop <= 0 or not dual_anchor_pass
              or (core_only and not scope_observable)):
            release = ReleaseDecision.NO_RELEASE
        else:
            release = ReleaseDecision.PASS_WITHIN_DECLARED_SCOPE
        return InterventionVerdict(self._direction(gains), veto, release, pairs, cooperation,
                                   burdens, minimum, complete)

    def verify_all(self, obs: ObservationVerdict, effects: Sequence[PairedEffect],
                   execution: ExecutionVerdict, **requirements) -> TripleBridgeVerdict:
        intervention = self.verify_do(effects, obs=obs, execution=execution, **requirements)
        return TripleBridgeVerdict(obs, intervention, execution)
