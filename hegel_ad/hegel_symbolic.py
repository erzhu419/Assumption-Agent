"""Shared structural search over causal support traces, with optional provenance.

The data retained for reinterpretation are pre-step packets, applied commands
and *arrived* measurements. An unobserved latent variable stays set-valued.
"""

from dataclasses import dataclass, replace
from itertools import product
from math import cos, sin
from statistics import median

from .bicycle2d import Model, allocate, homotopy, predict, predict_neighbor
from .contracts import (
    CrossBackendAction, ObservationPacket, PredictionCommitment, validate_observation_packet,
)
from .detection import Divergence, innovation, window_statistic
from .inheritance import DependencyGraph, InheritanceGate


@dataclass(frozen=True, slots=True)
class Operators:
    """Compose a transport shift, an axle cap, radial coupling and social response."""

    delay: float
    mu: float
    radial: bool
    cutin: bool

    def compile(self):
        allocator = "circle" if self.radial else ("box" if self.mu < .90 else "nominal")
        return Model(self.mu, self.delay, allocator,
                     "aggressive_cutin" if self.cutin else "yielding")


# Fixed Dev search space. The Cartesian product also includes joint interventions
# that do not occur in the six single-stream examples.
DSL = tuple(Operators(*args) for args in product(
    (.05, .25), (.90, .32), (False, True), (False, True)))
GRID = {"nominal" if i == 0 else f"h{i}": op.compile() for i, op in enumerate(DSL)}


def measurement(packet):
    values = packet.ego
    if len(packet.neighbors) >= 2:
        lateral = packet.vx * sin(packet.psi) + packet.vy * cos(packet.psi)
        return values + (packet.neighbors[1][3] + lateral,)
    return values


def forecast(packet, action, model, history):
    values = predict(packet, action, model, history)
    if len(packet.neighbors) >= 2:
        return values + (predict_neighbor(packet, model),)
    return values


@dataclass(frozen=True, slots=True)
class Transition:
    packet: ObservationPacket
    action: CrossBackendAction
    arrived: ObservationPacket

    def __post_init__(self):
        validate_observation_packet(self.packet)
        validate_observation_packet(self.arrived)
        if self.arrived.t != self.packet.t + 1:
            raise ValueError("noncausal replay transition")
        if self.arrived.receipts and self.arrived.receipts[-1].post_shield_action != self.action:
            raise ValueError("replay requires the executed command")


@dataclass(frozen=True, slots=True)
class Interpretation:
    resolution: str
    compatible: tuple[str, ...]

    @property
    def verdict(self):
        return self.compatible[0] if self.resolution == "exact" else "undecidable"


def replay(trace, scale, thresholds, library=GRID):
    """Invert the recorded actions only. No labels or counterfactual observations.

    Exact means point identification *within the discrete candidate set*.
    Missing history (in particular, missing delay inputs) is not zero-filled.
    """
    if not trace or any(step.packet.t != i or not step.arrived.receipts
                        or (i and trace[i-1].arrived != step.packet)
                        or len(measurement(step.packet)) != len(scale)
                        or len(measurement(step.arrived)) != len(scale)
                        for i, step in enumerate(trace)):
        return Interpretation("unknown", ())
    history = ()
    series = {h: [] for h in library}
    for step in trace:
        for h, model in library.items():
            y_hat = forecast(step.packet, step.action, model, history)
            p = PredictionCommitment(step.arrived.t, h, y_hat, scale)
            series[h].append(innovation(p, measurement(step.arrived)))
        history += (step.action,)
    survivors = tuple(h for h, rows in series.items() if window_statistic(rows) <= thresholds[h])
    resolution = "unknown" if not survivors else "exact" if len(survivors) == 1 else "interval"
    return Interpretation(resolution, survivors)


def sensor_anomaly(trace, scale, q):
    """Fit constant r/a offsets from support, without reading simulator offsets.

    A median fixed-point update subtracts a trial offset before prediction
    and restores it at the measurement. Require a persistent large correction
    and compatibility of every corrected channel with the nominal dynamics.
    """
    if len(trace) < 4:
        return False
    yaw = accel = 0.
    for _ in range(6):
        history, errors = (), []
        for step in trace:
            p = step.packet
            corrected = replace(p, r=p.r - yaw, a_meas=p.a_meas - accel)
            predicted = list(forecast(corrected, step.action, GRID["nominal"], history))
            predicted[5] += yaw
            predicted[7] += accel
            commitment = PredictionCommitment(step.arrived.t, "offset", tuple(predicted), scale)
            errors.append(innovation(commitment, measurement(step.arrived)))
            history += (step.action,)
        if max(abs(yaw) / scale[5], abs(accel) / scale[7]) > 5 and window_statistic(errors) <= q:
            return True
        yaw += median(e[5] for e in errors) * scale[5]
        accel += median(e[7] for e in errors) * scale[7]
    return False


def limit_subsumes(model, old=Model()):
    """The radial lift has an identity face over the old law, including saturation.

    In the common interior both allocators have unit scale. Outside it the
    old law is recovered at lambda=0 for each normalized force request.
    """
    cap = min(old.mu, model.mu)
    for x, y in ((0., 0.), (.3, -.4), (-.8, .8), (0., 1.5), (1.5, 0.)):
        f0 = allocate(x, y, old.mu, old.coupling)
        f1 = allocate(x, y, model.mu, model.coupling)
        if homotopy(f0, f1, 0.) != f0 or homotopy(f0, f1, 1.) != f1:
            return False
        inside = x * cap / 2, y * cap / 2
        if not (allocate(*inside, model.mu, model.coupling)
                == allocate(*inside, old.mu, old.coupling) == inside):
            return False
    return True


@dataclass(frozen=True, slots=True)
class Revision:
    kind: str
    hypotheses: tuple[str, ...]
    divergence: Divergence
    historical: tuple[Interpretation, ...]
    branches: tuple[tuple[str, ...], ...] = ()


class SymbolicLibrary:
    """Flat and dependency-aware variants use one proposal and validation pipeline."""

    def __init__(self, *, flat=False, baseline=None):
        self.flat = flat
        self.gate = InheritanceGate(baseline, graph=None if flat else DependencyGraph())
        self.traces: dict[str, tuple[Transition, ...]] = {}
        self.diagnostic = None
        self.clock = 0

    def active(self):
        pending = self.gate.provisional
        proposals = self.gate.history + ((pending,) if pending else ())
        if not proposals:
            return ("nominal",)
        # A branch has its own explicit union of incompatible alternatives.
        # Flat routing always mixes the full surviving pool, without dependencies.
        selected = proposals if self.flat else proposals[-1:]
        return tuple(dict.fromkeys(("nominal",) + tuple(
            h for p in selected for h in p.payload.hypotheses)))

    def context(self, compatible, posterior):
        """Enter a branch at 9:1 posterior odds. Exit on contrary evidence.

        Before identification all plausible alternatives compete. The guard is
        recomputed from arrived innovations only and cannot weaken the shield.
        """
        proposal = self.gate.provisional or self.gate.committed
        if self.flat or not proposal or not proposal.payload.branches:
            return compatible
        for group in proposal.payload.branches:
            mass = sum(posterior[h] for h in group if h in compatible)
            if mass > .9:
                return {h: compatible[h] for h in group if h in compatible}
        return compatible

    def revise(self, support_id, trace, audit, scale, thresholds):
        self.diagnostic = None
        self.gate.discard_provisional()
        self.clock += len(trace)
        if audit.alarm_t is None:
            return None
        trace = tuple(trace)
        # Test an observation offset with the dynamics *held fixed*. Do not
        # explain a measurement-only discrepancy by changing the physical law.
        if sensor_anomaly(trace, scale, thresholds["nominal"]):
            self.diagnostic = "sensor_anomaly"
            return None
        result = replay(trace, scale, thresholds)
        if not result.compatible:
            self.diagnostic = "unexplained"
            return None

        previous = self.gate.history
        past = tuple(replay(self.traces[p.support_id], scale, thresholds) for p in previous)
        options = result.compatible
        conflicts = [p for p, old in zip(previous, past) if old.compatible
                     and set(old.compatible).isdisjoint(options)]
        branches = ()
        if conflicts and not self.flat:
            kind = "evidence_incompatibility_branch"
            old = previous[-1].payload
            groups = old.branches or (old.hypotheses,)
            # Keep disjoint contexts. An overlapping new fit refines an
            # existing context without duplicating posterior probability.
            prior = tuple(tuple(h for h in group if h not in options) for group in groups)
            branches = tuple(g for g in prior if g) + (options,)
            options = tuple(h for group in branches for h in group)
        elif all(GRID[h].coupling == "circle" or GRID[h].behavior != "yielding"
                 for h in options):
            # No lift on an axis-only trace that still admits a decoupled fit.
            if not all(limit_subsumes(GRID[h]) for h in options):
                self.diagnostic = "failed_limit"
                return None
            kind = "dimensional_lift"
        else:
            kind = "recalibrate"
        revision = Revision(kind, options, audit.earliest_divergence, past + (result,), branches)
        dependencies = () if self.flat else tuple(p.cert_id for p in previous)
        proposal = self.gate.freeze(revision, support_id, self.clock, dependencies=dependencies)
        self.traces[support_id] = trace
        self.diagnostic = kind
        return proposal

    def invalidate(self, root_id):
        removed = self.gate.invalidate(root_id)
        for key in tuple(self.traces):
            if f"cert:{key}" in removed:
                self.diagnostic = None
                del self.traces[key]
        return removed
