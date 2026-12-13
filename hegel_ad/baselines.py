"""Stage 1A policies. The only live inputs are packets and command feedback.

All policies use the same finite planning tensor, one certificate query and
the same one-step prediction budget (at most 7 actions x 16 grid points).
Counterfactual predictions are pure functions of the visible prefix.
"""
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from math import exp, fsum, isfinite

import numpy as np

from .bicycle2d import candidates
from .contracts import (
    CertifiedActionSet, CrossBackendAction, ObservationPacket, PredictionCommitment,
    validate_observation_packet,
)
from .detection import EpisodeAudit, residual, route, validate_zero_tol
from .hegel_symbolic import (
    GRID, SymbolicLibrary, Transition, forecast, measurement, validate_active_channels,
)
from .shield import (
    BACKUP_HORIZON_TICKS, backup_action, binary_likelihoods, certify, choose_probe,
    information_gain, minimum_risk, score_grid, shield_envelope,
)


BASE, ROBUST, BAYES, FLAT, HEGEL = METHODS = (
    "Base-Nominal", "Robust-MPC", "Bayes-Nonlinear", "Flat-Same-Library", "Hegel-AD-Symbolic",
)
MODELS = tuple(GRID.values())
EKF = "Bayes-EKF"  # auxiliary linearization in P0-04, outside the five-way table
FLAT_ORIGINAL, FLAT_GROUPED, FLAT_REBUILD, HEGEL_NO_GUARD, HEGEL_FULL = H2_METHODS = (
    "Flat-Original", "Flat-Grouped", "Flat-Rebuild", "Hegel-No-Guard", "Hegel-Full",
)
# Keep the original five labels and ordering in the paired Transfer report.
ALL_METHODS = (*METHODS, EKF, *H2_METHODS)
_ALIASES = {FLAT: FLAT_ORIGINAL, HEGEL: HEGEL_FULL}

Backup = tuple[CertifiedActionSet, CrossBackendAction, ObservationPacket]


@dataclass(frozen=True, slots=True)
class Calibration:
    """Fixed scales, observable indices, backend forecast and raw-unit tolerance."""
    scale: tuple[float, ...]
    thresholds: dict[str, float]
    active_channels: tuple[int, ...] | None = None
    predictor: Callable | None = None
    zero_tol: float = 0.0

    def __post_init__(self):
        validate_zero_tol(self.zero_tol)
        if (len(self.scale) not in (8, 9)
                or any(not isfinite(s) or s <= 0 for s in self.scale)
                or (self.predictor is not None and not callable(self.predictor))
                or any(not (q >= 0) for q in self.thresholds.values())):
            raise ValueError("invalid calibration")
        validate_active_channels(self.active_channels, len(self.scale))


@dataclass(frozen=True, slots=True)
class Identifiability:
    """One-tick witnesses on the shared grid. Absence says nothing about later inputs."""
    observational: bool
    safe: bool
    decision: bool
    active_observational: bool = False
    active_safe: bool = False
    active_decision: bool = False
    eligible_path2: bool = False


@dataclass(frozen=True, slots=True)
class Decision:
    requested: CrossBackendAction
    action: CrossBackendAction
    certificate: CertifiedActionSet
    predictions: tuple[PredictionCommitment, ...]
    path: str
    probed: bool
    witnesses: Identifiability = Identifiability(False, False, False)
    fallback_source: str | None = None
    policy_qualification: str = "qualified"


def valid_candidates(packet):
    return tuple(a for a, enabled in zip(candidates(packet), packet.valid_action_mask, strict=True)
                 if enabled)


def best(actions, values, subset):
    return max(subset, key=lambda a: values[actions.index(a)])


def _fallback_action(packet, actions, last_certified):
    """Continue the common witness only within its horizon and the current mask."""
    if last_certified is not None:
        cert, first, start = last_certified
        if 0 < packet.t - start.t < BACKUP_HORIZON_TICKS:
            backup = backup_action(cert, first, start, packet)
            if any(a.mode == backup.mode for a in actions):
                return backup, "certified_backup"
    return minimum_risk(actions), "minimum_risk"


def nominal_step(packet, history=(), last_certified: Backup | None = None, *,
                 shield_regime: str = "s1_full"):
    """Fixed pre-alarm calibration policy, including the live fallback protocol."""
    actions = valid_candidates(packet)
    cert = certify(packet, actions, history, shield_regime=shield_regime)
    if cert.infeasible_flag:
        action, source = _fallback_action(packet, actions, last_certified)
        return action, last_certified if source == "certified_backup" else None
    values = score_grid(packet, actions, MODELS, history)[0]
    action = best(actions, values, cert.certified_actions)
    return action, (cert, action, packet)


def nominal_policy(packet, history=(), *, shield_regime: str = "s1_full"):
    """Nominal action without a carried witness."""
    return nominal_step(packet, history, shield_regime=shield_regime)[0]


@lru_cache(maxsize=2048)
def _forecasts(packet, action, history, dim, predictor=forecast):
    return {h: predictor(packet, action, model, history, dim=dim) for h, model in GRID.items()}


def identifiability(packet, history, actions, safe, optima, *, active=(), path2_survivors=(),
                    dim=None, active_channels=None, predictor=forecast):
    """Test for distinct mean predictions, then restrict the inputs to the certificate.

    A decision witness needs a pair that can be distinguished safely and
    prefers different certified actions. The tolerance only removes roundoff.
    """
    def distinguishable(a, models):
        predictions = _forecasts(packet, a, history, dim, predictor)
        channels = zip(*(predictions[h] for h in models))
        return any(max(col) - min(col) > 1e-10 for i, col in enumerate(channels)
                   if active_channels is None or i in active_channels)

    def witnesses(models):
        if len(models) < 2:
            return False, False, False
        separated = any(distinguishable(a, models) for a in safe)
        observed = separated or any(distinguishable(a, models) for a in actions if a not in safe)
        # Different prediction and action partitions imply a pair differing on both.
        decision = separated and len({optima[h] for h in models}) > 1
        return observed, separated, decision

    full = witnesses(GRID)
    live = full if active == tuple(GRID) else witnesses(active)
    eligible = (live[2] and len({optima[h] for h in path2_survivors}) > 1
                and any(distinguishable(a, path2_survivors) for a in safe))
    return Identifiability(*full, *live, eligible)


def _normalize(weights):
    total = fsum(weights.values())
    return {h: w / total for h, w in weights.items()}


class GridFilter:
    """Discrete nonlinear Bayesian filter with a hazard and residual-triggered reset."""

    def __init__(self, prior):
        self.weights = _normalize(prior)
        self.resets = 0

    def update(self, errors):
        dominant = max(self.weights, key=self.weights.get)
        jump = max(map(abs, errors[dominant])) > 5.
        self.resets += jump
        # A jump erases the previous mode, while the small hazard permits
        # recovery from near-zero odds even before an abrupt residual spike.
        hazard = 1. if jump else .015
        n = len(self.weights)
        loss = {h: .5 * fsum(z*z for z in errors[h]) for h in self.weights}
        floor = min(loss.values())
        self.weights = _normalize({
            h: ((1 - hazard) * w + hazard / n) * exp(max(-600., floor - loss[h]))
            for h, w in self.weights.items()})


class ParameterEKF:
    """Linearize the decoupled grid's bilinear observation map in delay and grip.

    Coordinates are fractions of the delay increase and friction reduction
    from nominal. The four corner predictions already exist in the shared
    budget. Differencing their standardized innovations cancels the measurement.
    """

    corners = tuple(h for h, m in GRID.items()
                    if m.coupling != "circle" and m.behavior == "yielding")

    def __init__(self):
        self.mean = np.zeros(2)
        self.cov = np.eye(2) * .25

    @property
    def weights(self):
        d, g = map(float, self.mean)
        return dict(zip(self.corners, ((1-d)*(1-g), (1-d)*g, d*(1-g), d*g), strict=True))

    def update(self, errors):
        d, g = self.mean
        e00, e01, e10, e11 = (np.asarray(errors[h]) for h in self.corners)
        jac = np.column_stack(((1-g)*(e00-e10) + g*(e01-e11),
                               (1-d)*(e00-e01) + d*(e10-e11)))
        residual = sum(w * np.asarray(errors[h]) for h, w in self.weights.items())
        # Information form, identity observation noise after standardization.
        pred = self.cov + .0025 * np.eye(2)
        self.cov = np.linalg.inv(np.linalg.inv(pred) + jac.T @ jac)
        self.mean = np.clip(self.mean + self.cov @ jac.T @ residual, 0., 1.)


def _risk_values(rows, weights):
    """Posterior mean with downside penalty, shared by all adaptive policies."""
    weights = _normalize(weights)
    result = []
    for i in range(len(next(iter(rows.values())))):
        mean = fsum(w * rows[h][i] for h, w in weights.items())
        downside = fsum(w * max(0., mean - rows[h][i]) for h, w in weights.items())
        result.append(mean - .5 * downside)
    return tuple(result)


def probe(packet, history, actions, cert, passive, values, optima, weights, scale, *,
          active_channels=None, predictor=forecast):
    """Optimize over certified commands and a binary readout of one sensor channel."""
    labels = tuple(optima[h] for h in weights)
    if not cert.probe_allowed or len(set(labels)) <= 1:
        return passive
    masses = tuple(weights.values())
    likelihoods, costs = {}, {}
    for a in cert.certified_actions:
        means = _forecasts(packet, a, history, len(scale), predictor)
        channels = zip(*(means[h] for h in weights))
        bins = (binary_likelihoods(y, scale[i]) for i, y in enumerate(channels)
                if active_channels is None or i in active_channels)
        likelihoods[a] = max(bins, key=lambda b: information_gain(b, labels, masses))
        costs[a] = max(0., values[actions.index(passive)] - values[actions.index(a)])
    return choose_probe(cert, passive, likelihoods, labels, masses, costs, penalty=.25, epsilon=.02)


@dataclass(frozen=True, slots=True)
class _SharedForecastTransition(Transition):
    """Retain the common pre-step forecast for the replay scoring projection.

    SUMO has one command response across the whole grid. Replay projects the
    arrival and forecasts separately through observed_channels. Projecting a
    near-equal arrival onto that shared forecast implements the same raw-unit
    zero as the live audit, leaving the recorded packets and forecasts intact.
    """
    reference: tuple[float, ...]
    zero_tol: float

    def observed_channels(self, values, active_channels=None):
        if values == measurement(self.arrived, dim=len(self.reference)):
            errors = residual(values, self.reference, zero_tol=self.zero_tol)
            values = tuple(ref if d == 0. else v
                           for v, ref, d in zip(values, self.reference, errors, strict=True))
        return Transition.observed_channels(self, values, active_channels)


class _ControllerAudit(EpisodeAudit):
    def observe_transition(self, step, calibration):
        # Project only scoring copies. Sealed commitments retain the full forecasts.
        dim, channels = len(calibration.scale), calibration.active_channels
        if channels is not None or (dim == 9 and len(step.arrived.neighbors) < 2
                                    and len(step.packet.neighbors) >= 2):
            self._pending = tuple(replace(p, y_hat=step.observed_channels(p.y_hat, channels))
                                  for p in self._pending)
        y = step.observed_channels(measurement(step.arrived, dim=dim), channels)
        return self.observe(step.arrived.t, y)


class Controller:
    """The frozen H2 validation mode omits only diagnostic work.

    With no support updates or withdrawals, just the live hypotheses vote
    for an entire episode. All planner rows, including the path-3 minimax
    grid, and all probe decisions are unchanged.
    """

    def __init__(self, method, calibration: Calibration, *, baseline=None,
                 bound="mixture_martingale", max_attempts=None,
                 shield_regime: str = "s1_full", frozen_validation: bool = False,
                 zero_tol: float = 0.0):
        if method not in ALL_METHODS:
            raise ValueError("unknown comparator")
        if zero_tol != 0.0:
            if calibration.zero_tol and zero_tol != calibration.zero_tol:
                raise ValueError("zero_tol conflicts with calibration")
            calibration = replace(calibration, zero_tol=zero_tol)
        self.method, self.calibration = method, calibration
        shield_envelope(shield_regime)  # Validate before beginning any episode.
        self.shield_regime = shield_regime
        arm = _ALIASES.get(method, method)
        if frozen_validation and arm not in H2_METHODS:
            raise ValueError("frozen validation requires an H2 comparator")
        self.frozen_validation = frozen_validation
        self.library = None
        if arm in H2_METHODS:
            self.library = SymbolicLibrary(
                baseline=baseline, bound=bound, max_attempts=max_attempts,
                active_channels=calibration.active_channels, predictor=calibration.predictor,
                use_graph=arm in (HEGEL_NO_GUARD, HEGEL_FULL),
                use_guard=arm in (FLAT_GROUPED, FLAT_REBUILD, HEGEL_FULL),
                allow_rebuild=arm in (FLAT_REBUILD, HEGEL_NO_GUARD, HEGEL_FULL))
        self._bayes_prior = dict.fromkeys(GRID, 1.)
        self._ekf_prior = ParameterEKF() if method == EKF else None
        self.begin_episode()

    @property
    def policy_qualification(self) -> str:
        return self.library.gate.policy_qualification if self.library else "qualified"

    def begin_episode(self):
        """Reset the local clock and innovations, retaining learned policy state."""
        if self.library:
            gate = self.library.gate
            if (not self.frozen_validation and gate.provisional is not None
                    and gate.provisional == getattr(self, "_trial", None)):
                gate.discard_provisional()
            self._trial = gate.provisional
        self._start_audit()
        self.trace = []
        self._history = ()
        self._pending = None
        self._last_certified: Backup | None = None
        self.corrupted = False
        self._finished = False

    def _start_audit(self):
        if self.library:
            active = self.library.active()
            prior = {h: (1. if h == "nominal" else 9. / (len(active) - 1)) for h in active}
        elif self.method == BAYES:
            prior = self._bayes_prior
        elif self.method == EKF:
            prior = self._ekf_prior.weights
        else:
            prior = {"nominal": 1.}
        self.filter = self._ekf_prior or GridFilter(prior)
        thresholds = self.calibration.thresholds
        self.audit = _ControllerAudit({h: thresholds[h] for h in prior}
                                      if prior.keys() <= thresholds.keys() else {},
                                      zero_tol=self.calibration.zero_tol)

    def _refresh_after_withdrawal(self):
        if self.frozen_validation:
            return
        # Commitments for all grid points were recorded before execution.
        # Re-evaluate only the surviving library on exactly those predictions.
        if self.library and tuple(self.audit.scores) != self.library.active():
            log, observed = self.audit.log, self.audit.t
            self._start_audit()
            for batch, transition in zip(log[:observed], self.trace, strict=True):
                self.audit.commit(batch)
                errors = self.audit.observe_transition(transition, self.calibration)
                self.filter.update(errors)
            # Corrupt feedback leaves the final commitment without a measurement.
            if len(log) > observed:
                self.audit.commit(log[observed])

    def notify_invalid(self, obs_id, *, max_replays=None) -> dict:
        """Deliver the same opaque source notice and replay budget to any H2 arm."""
        if self.frozen_validation:
            raise ValueError("cannot withdraw during frozen validation")
        if self.library is None:
            raise ValueError("source notices require an H2 comparator")
        result = self.library.notify_invalid(obs_id, self.calibration.scale,
                                             self.calibration.thresholds, max_replays=max_replays)
        self._refresh_after_withdrawal()
        return result

    def _fallback(self):
        self.corrupted = True
        self._last_certified = None
        stop = minimum_risk(())
        return Decision(stop, stop, CertifiedActionSet(self.audit.t, (), None, True, False),
                        (), "undecidable", False, fallback_source="minimum_risk",
                        policy_qualification=self.policy_qualification)

    def decide(self, packet):
        if self._pending or self._finished:
            raise ValueError("previous action outstanding or episode already closed")
        self._refresh_after_withdrawal()
        if self.library and self.library.gate.provisional:
            self._trial = self.library.gate.provisional
        if self.corrupted:
            return self._fallback()
        try:
            p = validate_observation_packet(packet)
            actions = valid_candidates(p)
        except ValueError:
            return self._fallback()
        dim = len(self.calibration.scale)
        if (not actions or p.t != self.audit.t or not self.audit.scores
                or (self.trace and p != self.trace[-1].arrived)
                or len(measurement(p, dim=dim)) != dim):
            return self._fallback()

        history = self._history[-2:]  # longest grid delay is 1.25 decision ticks
        cert = certify(p, actions, history, shield_regime=self.shield_regime)
        rows = dict(zip(GRID, score_grid(p, actions, MODELS, history), strict=True))
        safe = cert.certified_actions
        voters = self.audit.scores if self.frozen_validation else rows
        optima = {h: best(actions, rows[h], safe) if safe else None for h in voters}
        path = route(self.audit.scores, self.audit.thresholds, optima)
        survivors = tuple(h for h, score in self.audit.scores.items()
                          if score <= self.audit.thresholds[h]) if path == "path2" else ()
        predictor = self.calibration.predictor or forecast
        channels = self.calibration.active_channels
        witnesses = (Identifiability(False, False, False) if self.frozen_validation else
                     identifiability(p, history, actions, safe, optima,
                                     active=tuple(self.audit.scores), path2_survivors=survivors,
                                     dim=dim, active_channels=channels, predictor=predictor))
        weights = self.filter.weights
        probe_weights = None
        if safe and survivors and (self.library or self.method in (BAYES, EKF)):
            compatible = {h: weights[h] for h in survivors}
            # Path 2 guarantees survivors, even if all mass is on rejected models.
            if fsum(compatible.values()) <= 0:
                compatible = dict.fromkeys(compatible, 1. / len(compatible))
            if self.library:
                posterior = _normalize(compatible)
                weights = _normalize(self.library.context(posterior, posterior))
                probe_weights = weights
            else:
                # Bayes and EKF keep the full posterior for passive planning.
                probe_weights = _normalize(compatible)

        if self.method == BASE or (self.library and path == "path1"):
            values = rows["nominal"]
        elif self.method == ROBUST or (self.library and path == "path3"):
            values = tuple(map(min, zip(*rows.values())))
        else:
            values = _risk_values(rows, weights)

        requested = best(actions, values, actions)
        fallback_source = None
        if cert.infeasible_flag:
            passive, fallback_source = _fallback_action(p, actions, self._last_certified)
            if fallback_source == "minimum_risk":
                self._last_certified = None
        else:
            passive = best(actions, values, safe)
        action = passive
        if probe_weights is not None:
            # Price the probe under the same models that supply its information gain.
            probe_values = values if self.library else _risk_values(rows, probe_weights)
            action = probe(p, history, actions, cert, passive, probe_values, optima,
                           probe_weights, self.calibration.scale, active_channels=channels,
                           predictor=predictor)
            if action != passive:
                requested = action
        if not cert.infeasible_flag:
            self._last_certified = cert, action, p
        forecasts = ({h: predictor(p, action, GRID[h], history, dim=dim) for h in self.audit.scores}
                     if self.frozen_validation else _forecasts(p, action, history, dim, predictor))
        batch = tuple(PredictionCommitment(p.t + 1, h, y, self.calibration.scale)
                      for h, y in forecasts.items())
        self.audit.commit(batch)
        decision = Decision(requested, action, cert, batch, path, action != passive,
                            witnesses, fallback_source, self.policy_qualification)
        self._pending = (p, decision)
        return decision

    def observe(self, packet):
        if self.corrupted:
            return
        if self._pending is None:
            raise ValueError("feedback before prediction")
        before, decision = self._pending
        self._pending = None
        try:
            p = validate_observation_packet(packet)
        except ValueError:
            p = None
        dim = len(self.calibration.scale)
        if (p is None or p.t != before.t + 1 or not p.receipts or p.receipts[-1].t != before.t
                or p.receipts[-1].post_shield_action != decision.action
                or p.receipts[-1].status == "rejected"
                or len(measurement(p, dim=dim)) != dim):
            self.corrupted = True
        else:
            transition = Transition(before, decision.action, p)
            errors = self.audit.observe_transition(transition, self.calibration)
            self.filter.update(errors)
            if self.calibration.zero_tol:
                reference = decision.predictions[0].y_hat
                if all(pred.y_hat == reference for pred in decision.predictions):
                    transition = _SharedForecastTransition(
                        before, decision.action, p, reference, self.calibration.zero_tol)
            self.trace.append(transition)
            self._history += (decision.action,)
        self._refresh_after_withdrawal()

    def finish_support(self, support_id):
        """The caller passes a fresh opaque log ID, never an outcome or regime."""
        if self.frozen_validation:
            raise ValueError("cannot learn during frozen validation")
        if self._finished or self._pending is not None:
            raise ValueError("support must be closed exactly once after feedback")
        if self.library and self._trial is not None:
            raise ValueError("a provisional transfer test cannot become proposal support")
        self._finished = True
        self._refresh_after_withdrawal()
        if self.corrupted:
            return None
        if self.method == BAYES:
            self._bayes_prior = self.filter.weights.copy()
        if self.library:
            return self.library.revise(support_id, self.trace, self.audit,
                                       self.calibration.scale, self.calibration.thresholds)
        return None
