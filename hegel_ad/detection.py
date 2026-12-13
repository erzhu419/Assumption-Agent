"""Prequential audit. Each time series belongs to one fixed physical hypothesis."""

from dataclasses import dataclass
from math import ceil, inf, isfinite, remainder, sqrt, tau

from .contracts import PredictionCommitment


WINDOWS = (1, 4, 16)


def validate_zero_tol(zero_tol: float):
    if type(zero_tol) not in (float, int) or not isfinite(zero_tol) or zero_tol < 0:
        raise ValueError("zero_tol must be finite and nonnegative")


def residual(y, y_hat, angle_index=2, *, zero_tol: float = 0.0):
    """Wrap angles, then suppress roundoff in each channel's own units."""
    if len(y) != len(y_hat) or not y:
        raise ValueError("measurement dimension mismatch")
    errors = tuple(remainder(a - b, tau) if j == angle_index else a - b
                   for j, (a, b) in enumerate(zip(y, y_hat)))
    if not all(map(isfinite, errors)):
        raise ValueError("nonfinite measurement")
    if zero_tol != 0.0:
        validate_zero_tol(zero_tol)
        return tuple(0.0 if abs(d) <= zero_tol else d for d in errors)
    return errors


def innovation(commitment: PredictionCommitment, y, angle_index=2, *, zero_tol: float = 0.0):
    errors = residual(y, commitment.y_hat, angle_index, zero_tol=zero_tol)
    return tuple(d / scale for d, scale in zip(errors, commitment.scale_L))


def fit_scale(training_errors, floor=1e-6):
    """Diagonal RMS of wrapped one-step errors on disjoint nominal training runs."""
    rows = tuple(training_errors)
    if not rows or not rows[0] or any(len(e) != len(rows[0]) for e in rows):
        raise ValueError("expected nonempty rectangular training errors")
    if floor <= 0 or any(not all(map(isfinite, row)) for row in rows):
        raise ValueError("invalid training data")
    return tuple(max(floor, sqrt(sum(x*x for x in column) / len(rows)))
                 for column in zip(*rows))


@dataclass(frozen=True, slots=True)
class Divergence:
    t: int
    start_t: int
    channel: int
    score: float


def _ending_at(rows, t):
    for length in WINDOWS:
        if len(rows) >= length:
            for j, channel in enumerate(zip(*rows[-length:])):
                yield Divergence(t, t - length + 1, j, abs(sum(channel)) / sqrt(length))


def window_statistic(innovations):
    """Whole-prefix maximum over every contiguous window, including past peaks."""
    rows = []
    peak = 0.
    for t, row in enumerate(innovations, 1):
        if not row or (rows and len(row) != len(rows[0])) or not all(map(isfinite, row)):
            raise ValueError("invalid innovation")
        rows.append(row)
        peak = max(peak, max(item.score for item in _ending_at(rows, t)))
    return peak


def conformal_threshold(scores, alpha=.05):
    ordered = sorted(scores)
    if not 0 < alpha < 1 or any(not isfinite(x) or x < 0 for x in ordered):
        raise ValueError("invalid alpha or calibration scores")
    k = ceil((len(ordered) + 1) * (1 - alpha))
    return ordered[k - 1] if k <= len(ordered) else inf


def route(scores, thresholds, best_actions, *, corrupted=False, nominal="nominal"):
    """Return the operational route, keeping an empty audit distinct from rejection."""
    if (corrupted or not scores or scores.keys() != thresholds.keys()
            or any(not isfinite(s) or s < 0 for s in scores.values())
            or any(not (q >= 0) for q in thresholds.values())):
        return "undecidable"
    compatible = [h for h, s in scores.items() if s <= thresholds[h]]
    if not compatible:
        return "path3"
    if any(best_actions.get(h) is None for h in compatible):
        return "undecidable"
    # A surviving non-nominal law alone still needs the risk-aware planner.
    if nominal in compatible and all(best_actions[h] == best_actions[nominal] for h in compatible):
        return "path1"
    return "path2"


class EpisodeAudit:
    """A single outstanding prediction batch, sealed before entering the plant.

    The audit set is fixed for a run. Other (diagnostic) models may commit on
    the same clock, but cannot vote against discovery until explicitly admitted.
    """

    def __init__(self, thresholds, *, zero_tol: float = 0.0):
        validate_zero_tol(zero_tol)
        self.zero_tol = zero_tol
        self.thresholds = dict(thresholds)
        if any(not (q >= 0) for q in self.thresholds.values()):
            raise ValueError("invalid audit threshold")
        self.scores = dict.fromkeys(thresholds, 0.)
        self.errors = {h: [] for h in thresholds}
        self.first_crossing: dict[str, Divergence] = {}
        self.alarm_t = None
        self._log: list[tuple[PredictionCommitment, ...]] = []
        self._scales = {}
        self._pending = None
        self.t = 0

    @property
    def log(self):
        return tuple(self._log)

    def commit(self, predictions):
        batch = tuple(predictions)
        if any(type(p) is not PredictionCommitment for p in batch):
            raise ValueError("expected immutable commitments")
        ids = {p.model_id for p in batch}
        if (self._pending is not None or not batch or len(ids) != len(batch)
                or not ids.issuperset(self.thresholds)
                or any(p.t != self.t + 1 for p in batch)):
            raise ValueError("missing, duplicate, late or out-of-order prediction")
        if any(self._scales.get(p.model_id, p.scale_L) != p.scale_L for p in batch):
            raise ValueError("calibrated channel scale changed during an episode")
        self._scales.update((p.model_id, p.scale_L) for p in batch)
        self._pending = batch
        self._log.append(batch)

    def observe(self, t, y):
        if self._pending is None or t != self.t + 1:
            raise ValueError("no sealed batch for this tick")
        errors = {p.model_id: innovation(p, y, zero_tol=self.zero_tol) for p in self._pending}
        for h, q in self.thresholds.items():
            rows = self.errors[h]
            rows.append(errors[h])
            peak = max(_ending_at(rows, t), key=lambda item: item.score)
            self.scores[h] = max(self.scores[h], peak.score)
            if peak.score > q:
                self.first_crossing.setdefault(h, peak)
        if self.alarm_t is None and self.scores and len(self.first_crossing) == len(self.scores):
            self.alarm_t = t
        self._pending = None
        self.t = t
        return errors

    @property
    def earliest_divergence(self):
        return min(self.first_crossing.values(), key=lambda d: d.t, default=None)
