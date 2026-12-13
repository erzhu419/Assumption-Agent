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
from .detection import Divergence, EpisodeAudit, innovation, window_statistic
from .inheritance import DependencyGraph, InheritanceGate, Proposal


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


def measurement(packet, *, dim=None):
    values = packet.ego
    if len(packet.neighbors) >= 2:
        lateral = packet.vx * sin(packet.psi) + packet.vy * cos(packet.psi)
        return values + (packet.neighbors[1][3] + lateral,)
    return values + (0.,) if dim == 9 else values


def forecast(packet, action, model, history, *, dim=None):
    values = predict(packet, action, model, history)
    if len(packet.neighbors) >= 2:
        return values + (predict_neighbor(packet, model),)
    return values + (0.,) if dim == 9 else values


def validate_active_channels(channels, dim):
    """An empty or out-of-range observation mask would silently pass every model."""
    if channels is not None and (
            type(channels) is not tuple or not channels
            or any(type(i) is not int or not 0 <= i < dim for i in channels)
            or len(set(channels)) != len(channels)):
        raise ValueError("invalid active_channels")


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

    def observed_channels(self, values, active_channels=None):
        """Project both sides of an innovation, retaining the original channel indices."""
        if len(values) == 9 and (len(self.packet.neighbors) < 2 or len(self.arrived.neighbors) < 2):
            values = values[:8] + (0.,)
        if active_channels is not None:
            return tuple(v if i in active_channels else 0. for i, v in enumerate(values))
        return values


@dataclass(frozen=True, slots=True)
class Interpretation:
    resolution: str
    compatible: tuple[str, ...]

    @property
    def verdict(self):
        return self.compatible[0] if self.resolution == "exact" else "undecidable"


def replay(trace, scale, thresholds, library=GRID, *, audit=None, active_channels=None,
           predictor=None):
    """Invert the recorded actions only. No labels or counterfactual observations.

    Exact means point identification *within the discrete candidate set*.
    Missing history (in particular, missing delay inputs) is not zero-filled.
    """
    predictor = predictor or forecast
    dim = len(scale)
    validate_active_channels(active_channels, dim)
    if not trace or any(step.packet.t != i or not step.arrived.receipts
                        or (i and trace[i-1].arrived != step.packet)
                        or len(measurement(step.packet, dim=dim)) != dim
                        or len(measurement(step.arrived, dim=dim)) != dim
                        for i, step in enumerate(trace)):
        return Interpretation("unknown", ())
    history = ()
    series = {h: [] for h in library}
    for step in trace:
        y = step.observed_channels(measurement(step.arrived, dim=dim), active_channels)
        for h, model in library.items():
            y_hat = predictor(step.packet, step.action, model, history, dim=dim)
            p = PredictionCommitment(step.arrived.t, h,
                                     step.observed_channels(y_hat, active_channels), scale)
            series[h].append(innovation(p, y))
            if audit is not None and h == "nominal":
                # Reconstruct the nominal crossing without importing an alarm
                # from a previously active (possibly withdrawn) model pool.
                audit.commit((p,))
                audit.observe(step.arrived.t, y)
        history += (step.action,)
    survivors = tuple(h for h, rows in series.items() if window_statistic(rows) <= thresholds[h])
    resolution = "unknown" if not survivors else "exact" if len(survivors) == 1 else "interval"
    return Interpretation(resolution, survivors)


def sensor_anomaly(trace, scale, q, *, active_channels=None, predictor=None):
    """Fit constant r/a offsets from support, without reading simulator offsets.

    A median fixed-point update subtracts a trial offset before prediction
    and restores it at the measurement. Require a persistent large correction
    and compatibility of every corrected channel with the nominal dynamics.
    """
    validate_active_channels(active_channels, len(scale))
    if len(trace) < 4:
        return False
    predictor = predictor or forecast
    yaw = accel = 0.
    for _ in range(6):
        history, errors = (), []
        for step in trace:
            p = step.packet
            corrected = replace(p, r=p.r - yaw, a_meas=p.a_meas - accel)
            predicted = list(predictor(corrected, step.action, GRID["nominal"], history,
                                       dim=len(scale)))
            predicted[5] += yaw
            predicted[7] += accel
            y_hat = step.observed_channels(tuple(predicted), active_channels)
            commitment = PredictionCommitment(step.arrived.t, "offset", y_hat, scale)
            y = step.observed_channels(measurement(step.arrived, dim=len(scale)), active_channels)
            errors.append(innovation(commitment, y))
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
    divergence: Divergence | None
    historical: tuple[Interpretation, ...]
    branches: tuple[tuple[str, ...], ...] = ()
    ambiguity: str = "exact"
    raw_obs_ids: tuple[str, ...] = ()
    # A separately validated, self-contained branch. Online revisions remain
    # cumulative and keep all their existing certificate dependencies.
    independent: bool = False


class SymbolicLibrary:
    """Flat and dependency-aware variants use one proposal and validation pipeline."""

    def __init__(self, *, flat=False, baseline=None, use_graph: bool = True,
                 use_guard: bool = True, allow_rebuild: bool = True,
                 bound="mixture_martingale", max_attempts=None,
                 active_channels=None, predictor=None):
        if flat:  # Original graphless, ungrouped ablation.
            use_graph = use_guard = allow_rebuild = False
        self.use_graph, self.use_guard, self.allow_rebuild = use_graph, use_guard, allow_rebuild
        self.flat = not use_graph
        self.active_channels = active_channels
        self.predictor = predictor
        self.gate = InheritanceGate(baseline, graph=DependencyGraph() if use_graph else None,
                                    bound=bound, max_attempts=max_attempts,
                                    allow_rebuild=allow_rebuild)
        self.raw_traces: dict[str, tuple[Transition, ...]] = {}
        self._notices: set[str] = set()
        self._rebuild_sources: set[str] = set()
        self._rebuild_seq = 0
        self.replay_work = 0
        self.deadline_exceeded = False
        self.diagnostic = None
        self.clock = 0

    @property
    def traces(self):
        graph = self.gate.graph
        return {k: v for k, v in self.raw_traces.items() if graph is None or graph.valid(k)}

    @property
    def _grouped(self):
        return self.use_graph or self.use_guard

    def _live_proposals(self):
        pending = self.gate.provisional
        return self.gate.history + ((pending,) if pending else ())

    def active(self):
        proposals = self._live_proposals()
        if not proposals:
            return ("nominal",)
        # A branch has its own explicit union of incompatible alternatives.
        cumulative = self._grouped and not proposals[-1].payload.independent
        selected = proposals[-1:] if cumulative else proposals
        return tuple(dict.fromkeys(("nominal",) + tuple(
            h for p in selected for h in p.payload.hypotheses)))

    def branches(self):
        """Read the live groups without copying sibling laws into a certificate."""
        proposals = self._live_proposals()
        if not proposals or not self._grouped:
            return ()
        latest = proposals[-1].payload
        if latest.independent and len(proposals) > 1:
            return tuple(p.payload.hypotheses for p in proposals)
        return latest.branches

    def context(self, compatible, posterior):
        """Enter a branch at 9:1 posterior odds. Exit on contrary evidence.

        Before identification all plausible alternatives compete. The guard is
        recomputed from arrived innovations only and cannot weaken the shield.
        """
        if not self.use_guard:
            return compatible
        for group in self.branches():
            mass = sum(posterior[h] for h in group if h in compatible)
            if mass > .9:
                return {h: compatible[h] for h in group if h in compatible}
        return compatible

    def _replay(self, trace, scale, thresholds, *, audit=None):
        self.replay_work += len(trace)
        return replay(trace, scale, thresholds, audit=audit, active_channels=self.active_channels,
                      predictor=self.predictor)

    def revise(self, support_id, trace, audit, scale, thresholds):
        self.diagnostic = None
        self.gate.discard_provisional()
        self.clock += len(trace)
        if audit.alarm_t is None:
            return None
        trace = tuple(trace)
        # Test an observation offset with the dynamics *held fixed*. Do not
        # explain a measurement-only discrepancy by changing the physical law.
        if sensor_anomaly(trace, scale, thresholds["nominal"], active_channels=self.active_channels,
                          predictor=self.predictor):
            self.diagnostic = "sensor_anomaly"
            return None
        result = self._replay(trace, scale, thresholds)
        if not result.compatible:
            self.diagnostic = "unexplained"
            return None

        previous = self.gate.history
        past = tuple(self._replay(self.raw_traces[k], scale, thresholds)
                     for p in previous for k in p.payload.raw_obs_ids)
        revision = self._revision(result, audit.earliest_divergence, past,
                                  previous[-1].payload if previous else None, (support_id,))
        if revision is None:
            return None
        proposal = self._freeze(revision, support_id)
        self.raw_traces[support_id] = trace
        return proposal

    def _revision(self, result, divergence, past, old, raw_obs_ids):
        options = result.compatible
        ambiguity = "finite_noise_ambiguity" if len(options) > 1 else "exact"
        conflicts = any(row.compatible and set(row.compatible).isdisjoint(options) for row in past)
        branches = ()
        if conflicts and self._grouped:
            kind = "evidence_incompatibility_branch"
            groups = (self.branches() if old.independent else old.branches) or (old.hypotheses,)
            # Keep disjoint contexts. An overlapping new fit refines an
            # existing context without duplicating posterior probability.
            prior = tuple(tuple(h for h in group if h not in options) for group in groups)
            branches = tuple(g for g in prior if g) + (options,)
            options = tuple(h for group in branches for h in group)
        elif all(GRID[h].coupling == "circle" for h in options):
            # No lift on an axis-only trace that still admits a decoupled fit.
            if not all(limit_subsumes(GRID[h]) for h in options):
                self.diagnostic = "failed_limit"
                return None
            kind = "dimensional_lift"
        elif all(GRID[h].behavior != "yielding" for h in options):
            kind = "social_mode_selection"
        else:
            kind = "recalibrate"
        return Revision(kind, options, divergence, past + (result,), branches, ambiguity,
                        raw_obs_ids)

    def _freeze(self, revision, support_id, *, rebuild=False):
        dependencies = tuple(p.cert_id for p in self.gate.history) if self.use_graph else ()
        roots = revision.raw_obs_ids if self.use_graph and rebuild else ()
        proposal = self.gate.freeze(revision, support_id, self.clock, dependencies=dependencies,
                                    raw_obs_ids=roots)
        self.diagnostic = revision.kind
        return proposal

    def invalidate(self, root_id):
        previous = {p.cert_id: p.payload.raw_obs_ids for p in self._live_proposals()}
        if self.use_graph:
            removed = self.gate.invalidate(root_id)
            for key in removed:
                self.raw_traces.pop(key, None)
        elif not self.allow_rebuild:
            raise ValueError("flat model pool does not support causal withdrawal")
        elif root_id in self.raw_traces:
            del self.raw_traces[root_id]
            removed = {root_id}
            if any(root_id in sources for sources in previous.values()):
                removed.update(previous)
                self.gate.discard_derived()
        else:
            removed = self.gate.invalidate(root_id)

        # Only policies that lose planning rights can add new rebuild work.
        # Keep earlier work pending as long as its raw observations survive.
        # Graphless raw IDs can also coincide with generated certificate IDs.
        revoked = (previous.keys() & removed) - {p.cert_id for p in self._live_proposals()}
        newly_affected = {k for cert in revoked for k in previous[cert]}
        self._rebuild_sources = (self._rebuild_sources | newly_affected) & self.raw_traces.keys()
        if revoked:
            self.diagnostic = None
        return removed

    @staticmethod
    def _check_budget(max_replays):
        if max_replays is not None and (type(max_replays) is not int or max_replays < 0):
            raise ValueError("max_replays must be a nonnegative step count")

    def rebuild_from_surviving(self, scale, thresholds, *,
                               max_replays: int | None = None) -> tuple[Proposal | None, int]:
        """Replay whole traces in arrival order and freeze one unvalidated policy.

        A deadline charges transition steps. No partially rebuilt policy receives
        planning rights, even when several complete traces fit before the cutoff.
        """
        self._check_budget(max_replays)
        self.deadline_exceeded = False
        if not self.allow_rebuild or not self._rebuild_sources:
            return None, 0
        previous = self.gate.committed
        revision = previous.payload if previous else None
        sources = []
        work = 0
        for key, trace in self.traces.items():
            if key not in self._rebuild_sources:
                continue
            if max_replays is not None and work + len(trace) > max_replays:
                self.deadline_exceeded = True
                return None, work
            work += len(trace)
            audit = EpisodeAudit({"nominal": thresholds["nominal"]})
            result = self._replay(trace, scale, thresholds, audit=audit)
            if not result.compatible:
                self.diagnostic = "unexplained"
                return None, work
            sources.append(key)
            revision = self._revision(result, audit.earliest_divergence,
                                      revision.historical if revision else (), revision,
                                      tuple(sources))
            if revision is None:
                return None, work
        if not sources:
            return None, work
        while True:
            self._rebuild_seq += 1
            support_id = f"rebuild:{sources[-1]}:{self._rebuild_seq}"
            if self.gate.support_available(support_id):
                proposal = self._freeze(revision, support_id, rebuild=True)
                self._rebuild_sources.difference_update(sources)
                return proposal, work

    def _stale_certs(self):
        """Audit surviving commitments from their parents, independently of deletion."""
        history = self.gate.history
        if not history:
            return 0
        graph = self.gate.graph
        ledgers = self.gate.validation_ledgers
        # Check each original test once, even when several descendants share it.
        unsupported = {p.cert_id for p in history
                       if not ledgers[p.cert_id].surviving(lambda k: k not in self._notices).admits()}

        def supported(cert):
            pending, seen = [cert], set()
            while pending:
                key = pending.pop()
                if key in seen:
                    continue
                seen.add(key)
                if key in unsupported:
                    return False
                if graph is not None:
                    if key in self._notices or not graph.valid(key):
                        return False
                    pending.extend(graph[key].provenance_ids)
            return True

        stale = 0
        for p in history:
            inherited = self.flat and self.use_guard and not p.payload.independent and stale > 0
            if (inherited or self._notices.intersection(p.payload.raw_obs_ids)
                    or not supported(p.cert_id)):
                stale += 1
        return stale

    def notify_invalid(self, obs_id, scale, thresholds, *, max_replays=None) -> dict:
        """Report removed evidence IDs, stale commitments and actual replay cost.

        Restricted flat ablations receive the notice for scoring only. Grouped
        policies inherit the earlier groups, so later commitments can be stale too.
        """
        self._check_budget(max_replays)
        self.deadline_exceeded = False
        removed, proposal, work = set(), None, 0
        if obs_id in self.raw_traces or self.gate.knows_source(obs_id):
            self._notices.add(obs_id)
        if self.use_graph or self.allow_rebuild:
            removed = self.invalidate(obs_id)
            proposal, work = self.rebuild_from_surviving(
                scale, thresholds, max_replays=max_replays)
        return dict(revoked_count=len(removed), stale_certs=self._stale_certs(), replay_work=work,
                    rebuilt_proposal=proposal, deadline_exceeded=self.deadline_exceeded,
                    policy_qualification=self.gate.policy_qualification)
