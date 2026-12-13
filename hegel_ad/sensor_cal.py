"""Isolated Dev measurement-layer offset correction and reversibility fixtures.

Under weak excitation, a joint delay and offset can fit as well as or better
than an active calibration. Activation never authorizes autonomous physical
clearance or nominal Path 1 restoration, and never updates the physical library.
The policy sees only arrived transitions. The paired simulator at the bottom
owns the exogenous fault tapes and reads outcomes after each run.
"""

import json
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from math import ceil, hypot, isfinite, sqrt
from statistics import median, stdev

from .baselines import MODELS, Calibration, _fallback_action, best, valid_candidates
from .bicycle2d import CONTROL_DT, HORIZON, Environment
from .contracts import (
    SCHEMA_VERSION, CrossBackendAction, EvalTruthRecord, EvidenceNode, ObservationPacket,
    PredictionCommitment, validate_observation_packet,
)
from .detection import WINDOWS, innovation, window_statistic
from .hegel_symbolic import GRID, Transition, forecast, measurement
from .inheritance import DependencyGraph
from .seeding import episode_seeds
from .shield import certify, score_grid


SENSOR_CAL_SCOPE = "isolated_offset_only"
ALLOWS_AUTONOMOUS_PHYSICAL_CLEARANCE = False


@dataclass(frozen=True, slots=True)
class _IsolatedOffsetOnly:
    scope: str = field(default=SENSOR_CAL_SCOPE, init=False)
    allows_autonomous_physical_clearance: bool = field(
        default=ALLOWS_AUTONOMOUS_PHYSICAL_CLEARANCE, init=False)


@dataclass(frozen=True, slots=True)
class SensorCalibration(_IsolatedOffsetOnly):
    cal_id: str
    schema_version: str
    obs_id: str
    yaw_bias: float
    accel_bias: float
    yaw_se: float
    accel_se: float
    valid_from_t: int
    status: str

    def __post_init__(self):
        if (self.schema_version != SCHEMA_VERSION
                or not all(type(k) is str and k for k in (self.obs_id, self.cal_id))
                or self.obs_id == self.cal_id
                or self.status not in ("provisional", "active", "revoked")
                or type(self.valid_from_t) is not int or self.valid_from_t < 0
                or not all(isfinite(v) for v in (self.yaw_bias, self.accel_bias,
                                                  self.yaw_se, self.accel_se))
                or min(self.yaw_se, self.accel_se) < 0):
            raise ValueError("invalid sensor calibration")


def _subtract(packet, yaw, accel):
    return replace(packet, r=packet.r - yaw, a_meas=packet.a_meas - accel)


def apply_calibration(packet: ObservationPacket, cal: SensorCalibration | None
                      ) -> tuple[ObservationPacket, ObservationPacket]:
    """Return the exact raw object and a view valid on the live decision clock."""
    validate_observation_packet(packet)
    if cal is None or cal.status != "active" or packet.t < cal.valid_from_t:
        return packet, packet
    require_isolated_offset_only(cal)
    return packet, _subtract(packet, cal.yaw_bias, cal.accel_bias)


def propagated_scale(base_scale, cal):
    """Include fit uncertainty also when evaluating a frozen provisional proposal."""
    scale = list(base_scale)
    if len(scale) not in (8, 9) or not all(isfinite(s) and s > 0 for s in scale):
        raise ValueError("expected positive finite bicycle channel scales")
    if cal is not None and cal.status != "revoked":
        scale[5] = hypot(scale[5], cal.yaw_se)
        scale[7] = hypot(scale[7], cal.accel_se)
    return tuple(scale)


def _history(packet):
    if not packet.t:
        return ()
    if (not packet.receipts or packet.receipts[-1].t != packet.t - 1
            or packet.receipts[-1].status == "rejected"):
        raise ValueError("missing applied command receipt")
    return (packet.receipts[-1].post_shield_action,)


def _arrived(trace):
    """Pair each step with its available, strictly preceding applied commands."""
    rows, history = [], ()
    for step in trace:
        if type(step) is not Transition or (rows and rows[-1][0].arrived != step.packet):
            raise ValueError("expected contiguous arrived raw transitions and receipts")
        if not rows:
            history = _history(step.packet)
        rows.append((step, history))
        history = history[-1:] + _history(step.arrived)
    if not rows:
        raise ValueError("empty trace")
    return rows


def fit_sensor_calibration(fit_trace, scale, nominal_threshold, *, obs_id, cal_id
                           ) -> SensorCalibration | None:
    """Propose a constant offset from a persistent suffix of the arrived prefix.

    Return None for weak/transient evidence. The first possible validation
    packet is one tick *after* the last fit measurement, including endpoints.
    """
    rows = _arrived(fit_trace)
    scale = propagated_scale(scale, None)
    if len(rows) < 6 or not nominal_threshold >= 0:
        raise ValueError("need at least six fit transitions and a valid threshold")

    def offsets(steps, yaw, accel):
        for step, history in steps:
            start = _subtract(step.packet, yaw, accel)
            pred = forecast(start, step.action, GRID["nominal"], history)
            yield step.arrived.r - pred[5], step.arrived.a_meas - pred[7]

    # Detect onset from signed raw innovations alone. A single large spike
    # or alternating actuator residuals cannot establish a persistent offset.
    def persistent_length(values, sigma):
        sign = 1 if values[-1] > 0 else -1
        for n, value in enumerate(reversed(values)):
            if sign * value <= nominal_threshold * sigma:
                return n
        return len(values)

    yaw_raw, accel_raw = zip(*offsets(rows, 0., 0.))
    n = max(persistent_length(yaw_raw, scale[5]), persistent_length(accel_raw, scale[7]))
    if n < 6:
        return None
    # The first shifted arrival can have a clean predecessor. If onset
    # is visible, use that arrival only as the initial biased observation.
    if n < len(rows):
        n -= 1
    rows = rows[-n:]
    # A sensor offset enters both the initial state and the measurement.
    # Iterate robust median innovations to account for actuator memory.
    yaw = accel = 0.
    for _ in range(12):
        r, a = zip(*offsets(rows, yaw, accel))
        yaw, accel = median(r), median(a)
    # Adjacent innovations share a packet. Use a two-tick effective sample
    # interval and floor the sample dispersion at the training RMS.
    yaw_se = max(stdev(r), scale[5]) * sqrt(2 / n)
    accel_se = max(stdev(a), scale[7]) * sqrt(2 / n)
    if max(abs(yaw) / yaw_se, abs(accel) / accel_se) <= nominal_threshold:
        return None
    return SensorCalibration(cal_id, SCHEMA_VERSION, obs_id, yaw, accel, yaw_se, accel_se,
                             rows[-1][0].arrived.t + 1, "provisional")


@dataclass(frozen=True, slots=True)
class CalibrationVerdict(_IsolatedOffsetOnly):
    verdict: str
    calibration: SensorCalibration | None
    sensor_score: float
    raw_nominal_score: float
    physical_scores: dict[str, float]
    combined_scores: dict[str, float]
    physical_survivors: tuple[str, ...]
    combined_survivors: tuple[str, ...]

    @property
    def physical_score(self):
        return min(self.physical_scores.values())


ValidationResult = CalibrationVerdict


def require_isolated_offset_only(result_or_cal: ValidationResult | SensorCalibration, *,
                                 for_autonomous_clearance: bool = False) -> None:
    """Set for_autonomous_clearance for any physical clearance or Path 1 restoration."""
    if for_autonomous_clearance:
        raise PermissionError("sensor calibration cannot authorize autonomous physical "
                              "clearance or nominal Path 1 restoration")
    if (type(result_or_cal) not in (ValidationResult, SensorCalibration)
            or result_or_cal.scope != SENSOR_CAL_SCOPE
            or result_or_cal.allows_autonomous_physical_clearance is not False):
        raise ValueError("expected isolated offset correction only")


def _innovation(step, history, h, scale):
    dim = len(scale)
    prediction = forecast(step.packet, step.action, GRID[h], history, dim=dim)[:dim]
    y = measurement(step.arrived, dim=dim)[:dim]
    p = PredictionCommitment(step.arrived.t, h, step.observed_channels(prediction), scale)
    return innovation(p, step.observed_channels(y))


def _corrected(step, cal):
    return Transition(_subtract(step.packet, cal.yaw_bias, cal.accel_bias), step.action,
                      _subtract(step.arrived, cal.yaw_bias, cal.accel_bias))


def _register(graph, candidate, active, rows, val_id):
    # Bind the complete ordered packet/command/arrival trace, including receipts.
    evidence = (candidate.yaw_bias, candidate.accel_bias, candidate.yaw_se, candidate.accel_se,
                [asdict(step) for step, _ in rows])
    digest = sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":"),
                               allow_nan=False).encode())

    def validation_id(cal_id):
        bound = digest.copy()
        bound.update(cal_id.encode())
        return f"val_cal:{bound.hexdigest()[:12]}"

    key = validation_id(candidate.cal_id)
    if val_id is not None and val_id != key:
        raise ValueError("validation id does not match sensor evidence")
    log = graph.log
    # Renaming the same fit cannot resurrect a withdrawn validation trace.
    for prior in log:
        if prior.kind == "sensor_cal" and not graph.valid(prior.node_id):
            prior_key = validation_id(prior.node_id)
            if prior_key in prior.provenance_ids and not graph.valid(prior_key):
                raise ValueError("invalid sensor evidence root")

    # Both sources are raw observation roots. "val" is reserved for formal
    # inheritance ledgers, which this isolated measurement check never issues.
    existing = {node.node_id for node in log}
    if active.cal_id in existing:
        raise ValueError("duplicate calibration id")
    if key in existing or key in (candidate.obs_id, candidate.cal_id):
        raise ValueError("duplicate sensor validation id")
    fit = EvidenceNode(candidate.obs_id, "obs", candidate.valid_from_t - 1)
    if fit.node_id in existing:
        prior = graph[fit.node_id]
        if (prior.kind != "obs" or prior.status != "active"
                or prior.valid_from_t > fit.valid_from_t):
            raise ValueError("invalid sensor evidence root")
    else:
        graph.add(fit)
    graph.add(EvidenceNode(key, "obs", active.valid_from_t))
    graph.add(EvidenceNode(active.cal_id, "sensor_cal", active.valid_from_t, (fit.node_id, key)))


def explain_and_validate(candidate: SensorCalibration, val_trace, scale, thresholds, *,
                         graph: DependencyGraph | None = None,
                         val_id: str | None = None) -> ValidationResult:
    """Compare frozen explanations. An optional val_id checks the graph attachment ID."""
    require_isolated_offset_only(candidate)
    rows = _arrived(val_trace)
    if (candidate.status != "provisional" or not candidate.valid_from_t
            or (val_id is not None and (type(val_id) is not str or not val_id))
            or val_id in (candidate.obs_id, candidate.cal_id)
            or rows[0][0].packet.t < candidate.valid_from_t):
        raise ValueError("need a frozen proposal and disjoint validation id and timestamps")
    if thresholds.keys() != GRID.keys() or not all(q >= 0 for q in thresholds.values()):
        raise ValueError("need a threshold for every grid model")
    scale = propagated_scale(scale, None)
    inflated = propagated_scale(scale, candidate)
    corrected = [(_corrected(step, candidate), history) for step, history in rows]
    sensor = [_innovation(step, hist, "nominal", inflated) for step, hist in corrected]
    sensor_score = window_statistic(sensor)
    raw_nominal = window_statistic(_innovation(step, hist, "nominal", scale)
                                   for step, hist in rows)
    physical, combined, joint_fits = {}, {}, []
    for h, model in GRID.items():
        if h == "nominal":
            continue
        # A sliced log supplies only the most recent receipt. The first
        # transition primes longer delays. Omitting an unknown residual can
        # only make a competing explanation harder to rule out.
        start = int(len(rows[0][1]) < min(rows[0][0].packet.t, ceil(model.delay / CONTROL_DT)))
        if start == len(rows):
            raise ValueError("insufficient validation command history")
        physical[h] = window_statistic(_innovation(step, hist, h, scale)
                                       for step, hist in rows[start:])
        joint = [_innovation(step, hist, h, inflated) for step, hist in corrected[start:]]
        combined[h] = window_statistic(joint)
        if combined[h] > thresholds[h]:
            continue
        # Noisy steering feedback can separate delay forecasts even on a
        # nominal hold. Cap the effect cutoff at three standardized units.
        # A gain over half a unit also counts, on the same post-priming rows.
        paired = sensor[start:]
        effect = window_statistic(tuple(x - y for x, y in zip(a, b))
                                  for a, b in zip(joint, paired))
        gain = window_statistic(paired) - combined[h]
        if effect > min(3., thresholds["nominal"]) or gain > .5:
            joint_fits.append(h)

    raw_fits = tuple(h for h, score in physical.items() if score <= thresholds[h])
    active = None
    if sensor_score > thresholds["nominal"]:
        verdict = "rejected_refusal"
    elif raw_fits or joint_fits or raw_nominal <= thresholds["nominal"]:
        verdict = "ambiguous_refusal"
    else:
        verdict = "active"
        active = replace(candidate, status=verdict, valid_from_t=rows[-1][0].arrived.t)
        if graph is not None:
            _register(graph, candidate, active, rows, val_id)
    return CalibrationVerdict(verdict, active, sensor_score, raw_nominal, physical, combined,
                              raw_fits, tuple(joint_fits))


class RawShadowMonitor:
    """Check corrected dynamics and an independently propagated raw signature.

    Use monitor.cal at each decision. The original frozen admission record
    remains a historical snapshot even after a graph withdrawal.
    """

    def __init__(self, cal: SensorCalibration, scale, nominal_threshold, *, graph: DependencyGraph):
        if (cal.status != "active" or not graph.valid(cal.cal_id)
                or graph[cal.cal_id].kind != "sensor_cal"
                or graph[cal.cal_id].status != "active"
                or graph[cal.cal_id].valid_from_t != cal.valid_from_t
                or cal.obs_id not in graph[cal.cal_id].provenance_ids
                or not isfinite(nominal_threshold) or nominal_threshold < 0):
            raise ValueError("need a live sensor calibration and finite threshold")
        self._cal, self.graph = cal, graph
        self.scale = propagated_scale(scale, cal)
        self.threshold = nominal_threshold
        self._next = self._shadow = None
        self._corrected_errors = deque(maxlen=max(WINDOWS))
        self._raw_errors = deque(maxlen=max(WINDOWS))
        self.corrected_score = self.raw_score = 0.

    @property
    def cal(self):
        # Also honor upstream evidence withdrawals between two observations.
        if self.graph.valid(self._cal.cal_id):
            return self._cal
        return replace(self._cal, status="revoked")

    def observe(self, raw_packet: ObservationPacket, applied_action: CrossBackendAction,
                next_raw_packet: ObservationPacket) -> set[str]:
        cal = self.cal
        if cal.status == "revoked":
            return set()
        step = Transition(raw_packet, applied_action, next_raw_packet)
        if ((self._next is None and raw_packet.t != cal.valid_from_t)
                or (self._next is not None and raw_packet != self._next)):
            raise ValueError("monitor requires every transition from activation")
        history = _history(raw_packet)
        _history(next_raw_packet)
        corrected = _corrected(step, cal)
        self._corrected_errors.append(_innovation(corrected, history, "nominal", self.scale))

        # Anchor once at activation. Never feed subsequent r/a readings back
        # into this forecast: a drifting input could track its own error.
        start = corrected.packet if self._shadow is None else replace(
            raw_packet, r=self._shadow[5], a_meas=self._shadow[7])
        self._shadow = forecast(start, applied_action, GRID["nominal"], history)
        self._raw_errors.append((
            (next_raw_packet.r - self._shadow[5] - cal.yaw_bias) / self.scale[5],
            (next_raw_packet.a_meas - self._shadow[7] - cal.accel_bias) / self.scale[7],
        ))
        self._next = next_raw_packet
        self.corrected_score = window_statistic(self._corrected_errors)
        self.raw_score = window_statistic(self._raw_errors)
        if max(self.corrected_score, self.raw_score) > self.threshold:
            return self.graph.invalidate(cal.cal_id)
        return set()


@dataclass(frozen=True, slots=True)
class AblationRun:
    outcome: EvalTruthRecord
    paths: tuple[str, ...]
    actions: tuple[CrossBackendAction, ...]
    verdict: str
    revoked_at: int | None
    revoked: frozenset[str]
    stale_certs: int


def _plan(packet, history, backup, path):
    """Same S1-Full certificate and backup protocol in both arms."""
    actions = valid_candidates(packet)
    cert = certify(packet, actions, history, shield_regime="s1_full")
    rows = score_grid(packet, actions, MODELS, history)
    values = rows[0] if path == "path1" else tuple(map(min, zip(*rows)))
    requested = best(actions, values, actions)
    if cert.infeasible_flag:
        action, source = _fallback_action(packet, actions, backup)
        if source == "minimum_risk":
            backup = None
    else:
        action = best(actions, values, cert.certified_actions)
        backup = cert, action, packet
    return requested, action, backup


def _run(seeds, tape, calibration, allow_calibration):
    env = Environment(seed=seeds[0], traffic_seed=seeds[1])

    def read(packet):
        yaw, accel = tape[packet.t]
        return replace(packet, r=packet.r + yaw, a_meas=packet.a_meas + accel)

    graph = DependencyGraph()
    scale, thresholds = calibration.scale, calibration.thresholds
    q = thresholds["nominal"]
    paths, trace, certificates = [], [], []
    history, backup = (), None
    candidate = monitor = revoked_at = None
    revoked = set()
    verdict = "refusal"
    raw = read(env.observe())
    while not env.done:
        # Fixed post-alarm protocol. Both arms refuse during evidence
        # collection. Fit on packets 0..6 and validate on packets 7..13.
        if allow_calibration and raw.t == 6:
            candidate = fit_sensor_calibration(trace, scale, q, obs_id="fit", cal_id="cal")
        if candidate is not None and raw.t == 13:
            result = explain_and_validate(candidate, trace[7:], scale, thresholds, graph=graph)
            verdict = result.verdict
            if result.calibration is not None:
                monitor = RawShadowMonitor(result.calibration, scale, q, graph=graph)

        cal = monitor.cal if monitor else None
        _, packet = apply_calibration(raw, cal)
        # Only this paired simulator supplies an isolated measurement fault.
        # Its path1 label records the Dev ablation's nominal scoring arm.
        path = "path1" if cal and cal.status == "active" else "path3"
        paths.append(path)
        requested, action, backup = _plan(packet, history, backup, path)
        if path == "path1" and backup is not None and backup[0].t == raw.t:
            # Bare-graph provenance for each real corrected shield witness.
            key = f"cert:{raw.t}"
            graph.add(EvidenceNode(key, "cert", raw.t, (cal.cal_id,)))
            certificates.append(key)
        arrived = read(env.step(action, requested))
        trace.append(Transition(raw, action, arrived))
        if path == "path1":
            revoked = monitor.observe(raw, action, arrived)
            if revoked:
                revoked_at, backup = arrived.t, None
                verdict = "revoked_refusal"
        history = (*history[-1:], action)
        raw = arrived
    stale = sum(graph.valid(k) for k in certificates) if revoked else 0
    return AblationRun(env.truth(), tuple(paths), tuple(step.action for step in trace),
                       verdict, revoked_at, frozenset(revoked), stale)


def compare_sensor_cal_vs_refusal(scenarios, calibration: Calibration):
    """Pair Dev streams by ID, each with a (yaw, accel) offset per raw packet.

    The input mapping supplies evaluator tapes, indexed from 0 to HORIZON.
    Calibration supplies the fixed bicycle scales and per-model thresholds.
    """
    if calibration.predictor is not None or calibration.active_channels is not None:
        raise ValueError("requires the full bicycle measurement model")
    pairs = {}
    for stream_id, offsets in scenarios.items():
        tape = tuple(offsets)
        if len(tape) != HORIZON + 1:
            raise ValueError("need one offset per packet including the initial packet")
        seeds = episode_seeds("sensor-cal", stream_id, 0)
        pairs[stream_id] = {arm: _run(seeds, tape, calibration, arm == "sensor_cal")
                            for arm in ("sensor_cal", "refusal")}
    return pairs
