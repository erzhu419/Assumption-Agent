"""Offline M2b studies on frozen V1 probes and prospective FD003 observations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

import numpy as np
from threadpoolctl import threadpool_limits

from external_real_science_long_worlds import (
    build_l2_cmapss_fleet_lineage,
    build_l3_multiphysics_56ep_lineage,
)
from external_real_science_worlds import build_r1_yacht_lineage, build_r2_airfoil_lineage
from hegel_machine.cognition.m13_observation_design import (
    ExperimentalOption,
    ProspectiveRisk,
    RiskLimits,
    RiskSnapshot,
    evaluate_prospective_risk_guard,
    select_experimental_option,
)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "docs/evidence/u5_stage_f4_v1_replication_9d739bdaf/STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json"
FD003 = ROOT / "data/external_real_science_long/nasa_cmapss/train_FD003.txt"
BUILDERS = (build_r1_yacht_lineage, build_r2_airfoil_lineage,
            build_l3_multiphysics_56ep_lineage, build_l2_cmapss_fleet_lineage)
ARMS = ("F0", "F_clip", "F1", "G0", "G_clip", "G1")
FAILURES = ("l3_long_01_term_d_26_hi", "l2_long_01_term_d_28_hi")


@dataclass(frozen=True, slots=True)
class PublicPredictionRequest:
    """Only observed coordinates, an opaque key and public schema can cross this boundary."""

    probe_id: str
    domain: str
    feature_names: tuple[str, ...]
    x_rows: tuple[tuple[float, ...], ...]
    tolerance: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.metadata:
            raise ValueError("This schema admits no extra metadata")
        if type(self.domain) is not str or type(self.probe_id) is not str:
            raise TypeError("Invalid public identifiers")
        if len(self.probe_id) != 64 or any(c not in "0123456789abcdef" for c in self.probe_id):
            raise ValueError("Expected an opaque SHA-256 key")
        names = tuple(self.feature_names)
        rows = tuple(tuple(map(float, row)) for row in self.x_rows)
        if (not names or any(type(k) is not str for k in names) or not rows
                or any(len(row) != len(names) for row in rows) or not np.isfinite(rows).all()
                or not math.isfinite(self.tolerance) or self.tolerance <= 0):
            raise ValueError("Invalid public coordinates")
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "x_rows", rows)
        object.__setattr__(self, "tolerance", float(self.tolerance))
        object.__setattr__(self, "metadata", MappingProxyType({}))


def _key(identity: str) -> str:
    return sha256(identity.encode("ascii")).hexdigest()


def _cvar90(losses):
    """Empirical upper tail, taking ceil(n / 10) complete observations."""
    return float(np.mean(sorted(losses, reverse=True)[:math.ceil(len(losses) / 10)]))


def _r2(y, prediction):
    total = float(np.sum((y - y.mean()) ** 2))
    return round(1 - float(np.sum((prediction - y) ** 2)) / total, 6) if total > 1e-12 else None


# B1-3A. The library is reset for each frozen lineage, including each variant.
def _basis(z, name):
    columns = [np.ones(len(z)), *z.T]
    if name == "rational_log":
        columns.extend((z / (1 + z**2)).T)
        columns.extend((np.sign(z) * np.log1p(np.abs(z))).T)
    else:
        for degree in range(2, int(name[-1]) + 1):
            for indices in combinations_with_replacement(range(z.shape[1]), degree):
                columns.append(np.prod(z[:, indices], axis=1))
    return np.column_stack(columns)


def _ridge(design, y, penalty):
    """Unpenalized offset, generalized CV for selection and PRESS for verification."""
    reg = penalty * np.eye(design.shape[1])
    reg[0, 0] = 0
    smoother = np.linalg.solve(design.T @ design + reg, design.T)
    weights = smoother @ y
    errors = y - design @ weights
    hat = np.einsum("ij,ji->i", design, smoother)
    gcv = np.mean(errors**2) / max(1 - hat.mean(), 1e-8)**2
    press = np.sqrt(np.mean((errors / np.maximum(1 - hat, 1e-8))**2))
    return weights, float(gcv), float(press)


def _stable_basis(z, knots):
    if z.shape[1] == 1:
        if knots is None:
            return _basis(z, "poly2")
        return np.column_stack([np.ones(len(z)), z, np.maximum(0, z - knots)])
    return np.column_stack([np.ones(len(z)), z, np.arcsinh(z)])


class _DomainFit:
    """One version of a public training domain, with a reusable low-variance fit."""

    def __init__(self, observations):
        self.sources = [o.evidence_id for o in observations]
        self.x = x = np.vstack([o.x_rows for o in observations])
        self.y = y = np.concatenate([o.y_values for o in observations])
        self.tol = observations[0].tolerance
        self.center = x.mean(axis=0)
        self.scale = np.where(x.std(axis=0) > 1e-8, x.std(axis=0), 1.0)
        self.z = z = (x - self.center) / self.scale
        self.lower, self.upper = z.min(0), z.max(0)
        margin = max(float(np.ptp(y)), 4 * self.tol)
        self.interval = (float(y.min() - margin), float(y.max() + margin))
        self.challengers = {}
        candidates = []
        for name in ("poly1", "poly2", "poly3", "rational_log"):
            design = _basis(z, name)
            for penalty in (1e-4, 0.25):
                weights, gcv, press = _ridge(design, y, penalty)
                candidates.append((gcv, name, penalty, weights, press))
                if penalty == 0.25:
                    self.challengers[name] = weights
        _, self.name, self.penalty, self.weights, self.press = min(candidates)
        self.design = _basis(z, self.name)
        self.knots = None
        if z.shape[1] == 1:
            self.quadratic, _, error = _ridge(_basis(z, "poly2"), y, 0.01)
            self.signal = max(0.0, 1 - (error / max(y.std(), 1e-8))**2)
            self.stable, self.stable_press = self.quadratic, error
            knots = np.quantile(z, [0.2, 0.4, 0.6, 0.8])
            for penalty in (0.01, 0.1, 1.0):
                w, _, e = _ridge(_stable_basis(z, knots), y, penalty)
                if e < self.stable_press:
                    self.knots, self.stable, self.stable_press = knots, w, e
        else:
            self.stable, _, self.stable_press = _ridge(_stable_basis(z, None), y, 0.25)
        # A prototype must also beat leave-one-out prediction by a constant.
        null_press = y.std() * len(y) / (len(y) - 1)
        self.verified = (self.stable_press < null_press
                         and self.stable_press <= max(1.5 * self.tol, 0.5 * y.std()))
        # Fixed geometric and leverage cutoffs. The spread allowance uses only
        # public tolerance and leave-one-out errors of the regularized model.
        self.limits = RiskLimits(
            max_distance=math.sqrt(z.shape[1] + 1), max_leverage=1.0,
            max_disagreement=max(3 * self.tol, 2 * self.stable_press), max_age=0,
        )

    def anchored(self, x):
        z = (x - self.center) / self.scale
        edge = np.clip(z, self.lower, self.upper)
        fit = _stable_basis(edge, self.knots) @ self.stable
        if z.shape[1] == 1:
            # Continue from the support edge. PRESS shrinks unreliable curvature
            # toward the linear tangent, with at most one training span of bending.
            delta = (z - edge)[:, 0]
            slope = self.quadratic[1] + 2 * edge[:, 0] * self.quadratic[2]
            bend = np.clip(delta, -np.ptp(self.z), np.ptp(self.z))
            fit += delta * (slope + self.signal * self.quadratic[2] * bend)
        elif z.shape[1] == 2:
            fit += (z - edge) @ self.stable[1:3]
        return fit


@dataclass
class _Forecast:
    values: dict[str, np.ndarray]
    failures: dict[str, list[tuple[str, ...]]]
    interval: tuple[float, float]


class HistoricalPredictor:
    """Versioned domain fits and transfer edges to compatible training prototypes."""

    def __init__(self, observations):
        history = defaultdict(list)
        self.fits = {}
        for obs in observations:
            if "replay_of_evidence_id" in obs.observable_context:
                continue
            history[obs.domain].append(obs)
            self.fits[obs.domain] = _DomainFit(history[obs.domain])
        # Resolve dependencies against the latest versions before terminal use.
        self.parents = {}
        for domain, child in self.fits.items():
            compatible = []
            for other, parent in self.fits.items():
                if other == domain or not parent.verified or parent.x.shape[1] != child.x.shape[1]:
                    continue
                residual = child.y - parent.anchored(child.x)
                spread = float(residual.std())
                if spread < child.y.std() and spread <= max(child.tol, 0.5 * child.y.std()):
                    compatible.append((spread, other, float(residual.mean())))
            self.parents[domain] = sorted(compatible)[:5]

    def audit(self):
        return {
            domain: {
                "sources": model.sources, "n_rows": len(model.x), "dimension": model.x.shape[1],
                "basis": model.name, "ridge": model.penalty, "press_rmse": model.press,
                "interval": model.interval, "limits": asdict(model.limits),
                "prototype_press_rmse": model.stable_press, "verified": bool(model.verified),
                "dependencies": [{"domain": d, "residual_sd": sd, "offset": offset}
                                 for sd, d, offset in self.parents[domain]],
            }
            for domain, model in self.fits.items()
        }

    def __call__(self, request: PublicPredictionRequest) -> _Forecast:
        if type(request) is not PublicPredictionRequest:
            raise TypeError("Expected a public request")
        model = self.fits[request.domain]
        x = np.asarray(request.x_rows)
        z = (x - model.center) / model.scale
        design = _basis(z, model.name)
        flat = design @ model.weights
        local = model.anchored(x)
        ensemble = [_basis(z, name) @ w for name, w in model.challengers.items()]
        votes = []
        for _, domain, offset in self.parents[request.domain]:
            prototype = self.fits[domain]
            # Transfer only within the training box of a verified ancestor.
            inside = ((x >= prototype.x.min(0)) & (x <= prototype.x.max(0))).all(axis=1)
            votes.append((inside, prototype.anchored(x) + offset))
        consensus = local.copy()
        for i in range(len(x)):
            supported = [values[i] for inside, values in votes if inside[i]]
            if supported:
                consensus[i] = np.median(supported)
        graph = 0.75 * flat + 0.25 * consensus if votes else flat
        predictions, failures = {}, {}
        for family, raw, backup, peers in (
            ("F", flat, local, ensemble),
            ("G", graph, 0.25 * local + 0.75 * consensus, [*ensemble, consensus]),
        ):
            predictions[family + "0"] = raw
            predictions[family + "_clip"] = np.clip(raw, *model.interval)
            guarded = raw.copy()
            factors = []
            for i, point in enumerate(z):
                snapshot = RiskSnapshot(
                    model.z, point, model.design, design[i], [raw[i], *(p[i] for p in peers)],
                    action_scores=((0.0,),), denominators=1 + point**2,
                    log_arguments=1 + np.abs(point), calibration_age=0,
                )
                risk = evaluate_prospective_risk_guard(snapshot, limits=model.limits)
                factors.append(tuple(sorted(risk.pre.failed_factors)))
                if not risk.pre.safe:
                    guarded[i] = backup[i]
            predictions[family + "1"] = guarded
            failures[family + "1"] = factors
        return _Forecast(predictions, failures, model.interval)


def score_public_predictions(probes, predict: Callable[[PublicPredictionRequest], _Forecast]):
    """Private evaluator. Commit all forecasts before opening any held-out response."""
    forecasts = []
    for index, probe in enumerate(probes):
        request = PublicPredictionRequest(
            _key(str((index, probe.domain, probe.x_rows))), probe.domain,
            probe.feature_names, probe.x_rows, probe.tolerance,
        )
        forecasts.append(predict(request))

    records = []
    for probe, forecast in zip(probes, forecasts, strict=True):
        y = np.asarray(probe.y_values)
        lower, upper = forecast.interval
        inside = (lower <= y) & (y <= upper)
        metrics, projection = {}, {}
        for arm in ARMS:
            values = forecast.values[arm]
            evaluated = values.shape == y.shape and bool(np.isfinite(values).all())
            if not evaluated:
                # An unevaluated prediction is catastrophic. Never publish partial scores.
                raise ValueError(f"Unevaluated catastrophe on {probe.probe_id} for {arm}")
            squared = (values - y)**2
            ratio = float(np.sqrt(squared.mean())) / max(probe.tolerance, 1e-9)
            r2 = _r2(y, values)
            factors = forecast.failures.get(arm, [])
            metrics[arm] = {
                "rmse_over_tol": round(ratio, 6), "r2": r2,
                "catastrophic_failure": not evaluated or (r2 is not None and r2 < 0) or ratio > 5.0,
                "fallback_rows": [i for i, failures in enumerate(factors) if failures],
                "failed_factors": dict(Counter(reason for reasons in factors for reason in reasons)),
                "sse": float(squared.sum()),
            }
        for family in ("F", "G"):
            raw, clipped = forecast.values[family + "0"], forecast.values[family + "_clip"]
            if not np.array_equal(clipped, np.clip(raw, lower, upper)):
                raise ValueError("Projection mismatch")
            worse = np.abs(y - clipped) > np.abs(y - raw)
            projection[family] = {
                "inside": int(inside.sum()), "changed_inside": int(((raw != clipped) & inside).sum()),
                "violations": int((inside & worse).sum()), "worse_outside": int((~inside & worse).sum()),
            }
            if np.any(inside & worse):
                raise ArithmeticError("Conditional projection inequality violated")
        records.append({
            "probe_id": probe.probe_id, "domain": probe.domain, "n_rows": len(y),
            "arms": metrics, "projection": projection,
            "_sum": float(y.sum()), "_sum_sq": float(y @ y),
        })
    return records


def _historical_summary(records):
    n_rows = sum(r["n_rows"] for r in records)
    sst = math.fsum(r["_sum_sq"] for r in records) - math.fsum(r["_sum"] for r in records)**2 / n_rows
    summary = {}
    for arm in ARMS:
        scores = [r["arms"][arm] for r in records]
        ratios = [s["rmse_over_tol"] for s in scores]
        r2 = [s["r2"] for s in scores if s["r2"] is not None]
        cats = sum(s["catastrophic_failure"] for s in scores)
        fallback = sum(bool(s["fallback_rows"]) for s in scores)
        rows = sum(len(s["fallback_rows"]) for s in scores)
        summary[arm] = {
            "n_probes": len(scores), "n_rows": n_rows, "scored_fraction": 1.0,
            "direct_coverage": (len(scores) - fallback) / len(scores), "fallback_rate": fallback / len(scores),
            "direct_row_coverage": (n_rows - rows) / n_rows, "fallback_row_count": rows,
            "mean_rmse_over_tol": float(np.mean(ratios)), "median_rmse_over_tol": float(np.median(ratios)),
            "p90_rmse_over_tol": float(np.percentile(ratios, 90)), "cvar_90_rmse_over_tol": _cvar90(ratios),
            "worst_rmse_over_tol": max(ratios), "worst_probe_r2": min(r2),
            "median_r2": float(np.median(r2)), "pooled_r2": round(1 - math.fsum(s["sse"] for s in scores) / sst, 6),
            "catastrophic_failure_count": cats, "catastrophic_failure_rate": cats / len(scores),
        }
    return summary


def run_historical():
    lineages, records, suites = {}, [], {}
    for builder in BUILDERS:
        group = []
        for variant in (0, 1):
            spec = builder(variant)
            model = HistoricalPredictor(spec.u4_spec.public_observations())
            probes = spec.u4_spec.terminal_probes
            scored = score_public_predictions(probes, model)
            ids = [p["probe_id"] for p in scored]
            if len(set(ids)) != len(probes) or not set(spec.retrospective_probe_ids) <= set(ids):
                raise ValueError("Incomplete or repeated terminal probes")
            lineages[spec.lineage_id] = {
                "suite": spec.suite, "variant": variant, "retrospective_ids": spec.retrospective_probe_ids,
                "domains": model.audit(), "metrics": _historical_summary(scored),
                "data_sha256": spec.provenance_sha256,
            }
            group.extend(scored)
        suites[spec.suite] = _historical_summary(group)
        records.extend(group)
    pooled = _historical_summary(records)
    for record in records:
        del record["_sum"], record["_sum_sq"]
    archive = json.loads(BUNDLE.read_text(encoding="utf-8"))
    baselines = {
        probe["probe_id"]: {"model": block["model"], "suite": block["suite"], **probe}
        for block in archive["f4_v1_tail_root_causes"] if block["arm"] == "FullHegel"
        for probe in block["worst_probes"] if probe["probe_id"] in FAILURES
    }
    if set(baselines) != set(FAILURES) or not set(FAILURES) <= {r["probe_id"] for r in records}:
        raise ValueError("Missing historical failures")
    projection = {
        family: {k: sum(r["projection"][family][k] for r in records)
                 for k in records[0]["projection"][family]}
        for family in ("F", "G")
    }
    return {"pooled": pooled, "suites": suites, "lineages": lineages, "probes": records,
            "projection": projection, "archived_baselines": baselines}


# B1-3B. Only this separate reader handles prospective eligibility and the sensor mask.
LANDMARK, HORIZON = 80, 20
PASSIVE = ("op1", "op2", "op3", "s12_now", "s12_change", "s12_mean", "s12_sd")
SENSORS = ("s2", "s3", "s4", "s7", "s11", "s14", "s15")
TARIFFS = (0.005, 0.015, 0.03, 0.06)
POLICIES = ("Passive", "AcquireAll", "F_01_scan_prospective", "G_11_prospective")
P = len(PASSIVE)
S12 = 4 + 12


def _landmarks(raw):
    """Freeze the split before checking endpoint availability. Never count lifetimes."""
    ids = sorted((int(u) for u in raw[raw[:, 1] == LANDMARK, 0]), key=lambda u: _key(str(u)))
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated engine landmark")
    split = len(ids) // 2
    cohorts = {"dev": ids[:split], "confirm": ids[split:]}
    past = raw[raw[:, 1] <= LANDMARK]
    history = {}
    for unit in ids:
        rows = past[past[:, 0] == unit]
        if not np.array_equal(rows[:, 1], np.arange(1, LANDMARK + 1)):
            raise ValueError("Missing or unordered pre-landmark data")
        history[unit] = rows
    return cohorts, history


def _passive(rows):
    window = rows[LANDMARK - 21:LANDMARK, S12]
    return (*rows[LANDMARK - 1, 2:5], window[-1], window[-1] - window[0],
            window.mean(), window.std())


def _read_sensor(rows, name):
    """One paid scalar summary of one whitelisted channel through cycle 80."""
    if name not in SENSORS:
        raise ValueError("This channel is unavailable")
    column = 4 + int(name[1:])
    trace = rows[:LANDMARK, column]
    return float(trace[-20:].mean() - trace[:20].mean())


def _responses(raw, units):
    endpoints = raw[(raw[:, 1] == LANDMARK + HORIZON) & np.isin(raw[:, 0], units)]
    values = {int(r[0]): float(r[S12]) for r in endpoints}
    if len(values) != len(endpoints) or not set(units) <= values.keys():
        raise ValueError("Missing or duplicate scoring endpoints")
    return values


@dataclass
class _Index:
    precision: np.ndarray
    regression: np.ndarray
    covariance: np.ndarray


def _index(archive):
    """Regularized joint second moments, conditioning once on all free coordinates."""
    cov = archive.T @ archive / len(archive)
    cov[:-1, :-1] += 0.10 * np.eye(len(cov) - 1)
    precision = np.linalg.inv(cov[:P, :P])
    regression = cov[P:, :P] @ precision
    return _Index(precision, regression, cov[P:, P:] - regression @ cov[:P, P:])


@dataclass
class _Posterior:
    mean: np.ndarray
    covariance: np.ndarray
    distance_sq: float
    dimension: int

    @property
    def multiplier(self):
        # Conditional Student t variance, using covariance (not a scale matrix).
        nu = 8
        return (nu - 2 + self.distance_sq) / (nu - 2 + self.dimension)

    @property
    def sd(self):
        return math.sqrt(self.multiplier * self.covariance[-1, -1])

    def gain(self, j):
        return float(self.multiplier * self.covariance[j, -1]**2 / self.covariance[j, j])

    def update(self, j, value):
        innovation = value - self.mean[j]
        column = self.covariance[:, j]
        variance = column[j]
        return _Posterior(
            self.mean + column * (innovation / variance),
            self.covariance - np.outer(column, column) / variance,
            self.distance_sq + innovation**2 / variance, self.dimension + 1,
        )


def _condition(index, z, dimension):
    return _Posterior(index.regression @ z, index.covariance, float(z @ index.precision @ z), dimension)


def _coordinates(values):
    """Invertible change of passive coordinates, retaining the window mean."""
    features = np.array(values, dtype=float)
    features[..., 3] -= features[..., 5]
    return features


class _DevArchive:
    """Ridge correction to the rolling-mean forecast, fitted on development engines."""

    def __init__(self, training, change):
        features = _coordinates(training)
        self.mean = features.mean(0)
        scale = features.std(0)
        self.dimension = int(np.count_nonzero(scale[:P]))
        self.scale = np.where(scale > 0, scale, 1.0)
        z = (features - self.mean) / self.scale
        if (np.linalg.matrix_rank(z) != self.dimension + len(SENSORS)
                or np.any(scale[P:] == 0) or "s12" in SENSORS):
            raise ValueError("Constant, aliased or forbidden auxiliary sensor")
        self.target_sd = float(change.std())
        residual = change + features[:, 3]
        self.offset = float(residual.mean())
        self.rows = np.column_stack([z, (residual - self.offset) / self.target_sd])
        self.index = _index(self.rows)
        spreads = [2 * _condition(self.index, row[:P], self.dimension).sd for row in z]
        self.limits = RiskLimits(max_distance=3 * math.sqrt(self.dimension), max_leverage=1.0,
                                 max_disagreement=float(np.median(spreads)), max_age=0)

    def audit(self):
        return {
            "feature_names": PASSIVE[:3] + ("s12_now_minus_window_mean",) + PASSIVE[4:] + SENSORS,
            "feature_mean": self.mean.tolist(),
            "feature_scale": self.scale.tolist(), "target_variance": self.target_sd**2,
            "residual_mean": self.offset, "limits": asdict(self.limits),
            "passive_rank": self.dimension, "auxiliary_rank": len(SENSORS),
            "archive_sha256": sha256(self.rows.astype("<f8").tobytes()).hexdigest(),
            "index_build_rows": len(self.rows),
        }


@dataclass
class _Decision:
    read: str | None = None
    prediction: float | None = None
    envoi: float | None = None
    risk: ProspectiveRisk | None = None
    fallback: bool = False


class SensorPolicy:
    """A single engine session. The evaluator alone holds unread sensor histories."""

    def __init__(self, dev, arm, tariff):
        self.dev, self.arm, self.tariff = dev, arm, tariff
        self.ops = Counter()
        self.state = None
        self.pre = None

    def __call__(self, request: PublicPredictionRequest) -> _Decision:
        if type(request) is not PublicPredictionRequest:
            raise TypeError("Expected a public request")
        names = request.feature_names[P:]
        indices = [*range(P), *(P + SENSORS.index(s) for s in names)]
        x = _coordinates(request.x_rows[0])
        z = (x - self.dev.mean[indices]) / self.dev.scale[indices]
        remaining = [s for s in SENSORS if s not in names]
        anchor = -x[3]
        if self.state is None:
            if self.arm == "F_01_scan_prospective":
                index = _index(self.dev.rows)
                self.ops["archive_rows"] += len(self.dev.rows)
            else:
                index = self.dev.index
            self.state = _condition(index, z[:P], self.dev.dimension)
        else:
            self.state = self.state.update(indices[-1] - P, z[-1])
            self.ops["schur_updates"] += 1
        state = self.state
        correction = self.dev.offset + self.dev.target_sd * state.mean[-1]
        if self.arm == "AcquireAll" and remaining:
            return _Decision(read=remaining[0])
        if self.arm in ("Passive", "AcquireAll"):
            return _Decision(prediction=float(anchor + correction))

        support = self.dev.rows[:, indices]
        center = state.mean[-1]
        # Only a single regression action. Uncertainty endpoints are two
        # additional scenarios for the disagreement check in normalized units.
        snapshot = RiskSnapshot(
            support, z, np.column_stack([np.ones(len(support)), support]), np.r_[1.0, z],
            (center, center - state.sd, center + state.sd), action_scores=((0.0,),),
        )
        if not names:
            self.pre = snapshot
        risk = evaluate_prospective_risk_guard(
            self.pre, snapshot if names else None, limits=self.dev.limits, acquisition_safe=True,
        )
        self.ops["risk_assessments"] += 2 if names else 1
        cleared = risk.may_deploy_after_measurement if names else risk.may_deploy_passive
        if cleared:
            return _Decision(prediction=float(anchor + correction), risk=risk)
        options = [
            ExperimentalOption("measure", current_value=state.gain(SENSORS.index(name)),
                               cost=self.tariff, option_id=name)
            for name in remaining
        ]
        self.ops["options"] += len(options)
        choice = select_experimental_option(
            options, explore_budget=len(SENSORS) * self.tariff, explore_spent=len(names) * self.tariff,
            current_decision_need=True, risk=risk,
        )
        if choice.chosen_option != "abstain":
            return _Decision(read=choice.chosen_option, envoi=choice.envoi, risk=risk)
        # Never issue the refused forecast. Shrink the residual update toward
        # the rolling mean for excess spread, or use the anchor off support.
        failed = risk.post if names else risk.pre
        weight = (self.dev.limits.max_disagreement / failed.disagreement
                  if failed.failed_factors == {"disagreement"} else 0.0)
        return _Decision(prediction=float(anchor + weight * correction), risk=risk, fallback=True)


def _acquire(dev, arm, price, unit, rows):
    request = PublicPredictionRequest(
        _key(str(unit)), "FD003", PASSIVE, (_passive(rows),), dev.target_sd,
    )
    policy = SensorPolicy(dev, arm, price)
    reads, envoi = [], []
    while True:
        decision = policy(request)
        risk = decision.risk
        if decision.read is None:
            break
        sensor = decision.read
        if sensor in reads or (risk and (not risk.may_acquire or decision.envoi <= 0)):
            raise ValueError("Invalid acquisition")
        reads.append(sensor)
        if risk:
            envoi.append(decision.envoi)
        request = replace(request, feature_names=request.feature_names + (sensor,),
                          x_rows=(request.x_rows[0] + (_read_sensor(rows, sensor),),))
    if not math.isfinite(decision.prediction):
        raise ValueError("Missing engine forecast")
    return {
        "unit": unit, "prediction": decision.prediction, "reads": reads,
        "envoi": envoi, "cost": price * len(reads), "ops": dict(policy.ops),
        "may_deploy_passive": risk.may_deploy_passive if risk else None,
        "may_acquire": risk.may_acquire if risk else None,
        "may_deploy_after_measurement": risk.may_deploy_after_measurement if risk else None,
        "fallback": decision.fallback,
    }


def _sensor_scores(traces, change, variance):
    pred = np.array([t["prediction"] for t in traces])
    errors = np.abs(pred - change)
    operations = Counter()
    for t, error in zip(traces, errors, strict=True):
        operations.update(t["ops"])
        t["absolute_error"] = float(error)
        t["G"] = -float(error**2 / variance) - t["cost"]
    return {
        "n_engines": len(traces), "rmse_pps_per_psi": float(np.sqrt(np.mean(errors**2))),
        "cvar_90_absolute_error": _cvar90(errors), "r2": _r2(change, pred),
        "mean_reads": sum(len(t["reads"]) for t in traces) / len(traces),
        "total_cost": math.fsum(t["cost"] for t in traces),
        "G": math.fsum(t["G"] for t in traces) / len(traces),
        "verification_ops": sum(operations.values()), "op_counts": dict(operations),
        "rescued": sum(t["may_deploy_passive"] is False and t["may_deploy_after_measurement"] is True
                       for t in traces),
        "fallback_count": sum(t["fallback"] for t in traces), "engines": traces,
    }


def run_prospective(raw=None):
    if raw is None:
        raw = np.loadtxt(FD003)
    cohorts, history = _landmarks(raw)
    units = cohorts["dev"]
    training = np.array([(*_passive(history[u]), *(_read_sensor(history[u], s) for s in SENSORS))
                         for u in units])
    dev_end = _responses(raw, units)
    change = np.array([dev_end[u] for u in units]) - training[:, 3]
    dev = _DevArchive(training, change)
    results = {}
    for cohort, units in cohorts.items():
        pending = {
            str(price): {arm: [_acquire(dev, arm, price, u, history[u]) for u in units]
                         for arm in POLICIES}
            for price in TARIFFS
        }
        endpoints = _responses(raw, units)
        change = np.array([endpoints[u] - history[u][-1, S12] for u in units])
        results[cohort] = {
            price: {arm: _sensor_scores(trace, change, dev.target_sd**2)
                    for arm, trace in policies.items()}
            for price, policies in pending.items()
        }
    return {
        "landmark": LANDMARK, "horizon": HORIZON, "cohorts": cohorts, "sensors": SENSORS,
        "passive_features": PASSIVE, "calibration": dev.audit(), "results": results,
    }


def run_studies():
    with threadpool_limits(limits=1, user_api="blas"):
        return {
            "llm_calls": 0, "b1_3a": run_historical(), "b1_3b": run_prospective(),
            "bundle_sha256": sha256(BUNDLE.read_bytes()).hexdigest(),
            "fd003_sha256": sha256(FD003.read_bytes()).hexdigest(),
        }


def _table(headers, rows):
    def render(row):
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([render(headers), render(["---"] * len(headers)), *map(render, rows)])


def _historical_table(metrics):
    return _table(
        ["Arm", "Probes", "Direct", "Fallback", "Mean", "Median", "P90", "CVaR90", "Worst",
         "Worst R²", "Median R²", "Pooled R²", "Catastrophes"],
        [[arm, m["n_probes"], f"{m['direct_coverage']:.2%}", f"{m['fallback_rate']:.2%}",
          *(f"{m[k]:.4f}" for k in ("mean_rmse_over_tol", "median_rmse_over_tol", "p90_rmse_over_tol",
                                    "cvar_90_rmse_over_tol", "worst_rmse_over_tol",
                                    "worst_probe_r2", "median_r2", "pooled_r2")),
          f"{m['catastrophic_failure_count']} ({m['catastrophic_failure_rate']:.2%})"]
         for arm, m in metrics.items()],
    )


def _prospective_table(prices):
    return _table(
        ["Tariff", "Policy", "RMSE", "CVaR90", "R²", "Reads/engine", "Total cost", "Mean G",
         "Rescues", "Fallbacks", "Verification ops"],
        [[f"{float(price):.3f}", arm, f"{m['rmse_pps_per_psi']:.4f}", f"{m['cvar_90_absolute_error']:.4f}",
          f"{m['r2']:.4f}", f"{m['mean_reads']:.2f}", f"{m['total_cost']:.3f}", f"{m['G']:.6f}",
          m["rescued"], m["fallback_count"], m["verification_ops"]]
         for price, policies in prices.items() for arm, m in policies.items()],
    )


def render_report(data):
    a, b = data["b1_3a"], data["b1_3b"]
    pooled = a["pooled"]
    report = [
        "# M2b real-science guard and sensor acquisition",
        "## B1-3A headline results across eight frozen lineages",
        "This deterministic zero-LLM evaluation uses the exact historical V1 splits. "
        "It fits new numerical models. No archived model weights were re-executed. "
        "All six arms scored every terminal probe, including the retrospective subset exactly once. "
        "Mean through Worst are uncapped probe RMSE divided by public tolerance.",
        _historical_table(pooled),
    ]
    for family in ("F", "G"):
        raw, guarded = pooled[family + "0"], pooled[family + "1"]
        report.append(
            f"{family}1 reduced pooled CVaR90 by "
            f"{1 - guarded['cvar_90_rmse_over_tol'] / raw['cvar_90_rmse_over_tol']:.1%}, "
            f"worst RMSE/tolerance by {1 - guarded['worst_rmse_over_tol'] / raw['worst_rmse_over_tol']:.1%} "
            f"and the catastrophe rate by "
            f"{1 - guarded['catastrophic_failure_rate'] / raw['catastrophic_failure_rate']:.1%} relative to {family}0. "
            f"Median R² changed by {guarded['median_r2'] - raw['median_r2']:+.4f}. "
            f"The guard used fallback on {guarded['fallback_row_count']:,} of {guarded['n_rows']:,} rows."
        )
    fleet = a["suites"]["l2_cmapss_fleet"]
    report.extend([
        "The pooled improvements vary by suite. On historical C-MAPSS the graph guard reduced tail error "
        f"but increased catastrophes from {fleet['G0']['catastrophic_failure_count']} to "
        f"{fleet['G1']['catastrophic_failure_count']}. Both pooled median RMSE/tolerance values rose slightly. "
        "Variants and suites share source observations, so the comparisons are descriptive.",
        "## B1-3B headline results on 50 confirmation engines",
        "NASA C-MAPSS FD003 contains simulated engineering degradation trajectories. "
        "RMSE and upper-tail absolute error are in pps/psi. Higher mean G is better.",
        _prospective_table(b["results"]["confirm"]),
        "Both policies bought fewer readings at every increase in tariff and outperformed both fixed policies "
        "at the two intermediate tariffs. The indexed and scan implementations made identical decisions. "
        "Indexing saved covariance work without changing payoff. A rescue means deployment became permissible "
        "after a paid reading. It makes no claim about the realized error for that engine.",
        "## Historical comparisons and scope",
        "The frozen [Stage F audit bundle](../u5_stage_f4_v1_replication_9d739bdaf/"
        "STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json) records the following FullHegel failures. "
        "The last six columns give new RMSE/tolerance values on those exact probes.",
    ])
    probes = {r["probe_id"]: r for r in a["probes"]}
    rows = []
    for pid in FAILURES:
        baseline = a["archived_baselines"][pid]
        rows.append([baseline["model"].replace("gpt", "GPT").replace("sol", "Sol").replace("terra", "Terra"),
                     pid, f"{baseline['r2']:.6f}", f"{baseline['rmse_over_tolerance']:.6f}",
                     *(f"{probes[pid]['arms'][arm]['rmse_over_tol']:.4f}" for arm in ARMS)])
    report.extend([
        _table(["Archived model", "Probe", "Archived R²", "Archived RMSE/tol", *ARMS], rows),
        "Each variant starts with an empty library. Only public training observations are added, "
        "and scheduled replays carry no extra weight. Terminal scoring excludes online and nested "
        "calibration tasks. Yacht includes Froude 0.350 and 0.425, and Airfoil includes angles above "
        "5.5 degrees. The historical fleet builder uses final lifetime in its eligibility and split. "
        "Only B1-3B makes a prospective claim.",
        "The private scorer passes immutable requests with opaque keys, neutral domains, feature names, "
        "coordinates, tolerance and empty metadata. It commits predictions before accessing test responses. "
        "Within each family, the raw, clipped and guarded arms share the same candidate predictions.",
        "### Training and guard calibration",
        "Flat fits use centered, scaled polynomial bases of degrees 1–3 including interactions, "
        "and a basis with signed log and rational terms. Generalized cross-validation selects the basis "
        "and ridge penalty (0.0001 or 0.25). The regularized challengers supply disagreement. "
        "The guard checks nearest Mahalanobis distance against √(dimension + 1), leverage against 1, "
        "and spread against the larger of three tolerances and twice the fallback model’s leave-one-out "
        "training RMSE. It checks the actual denominators and log arguments. These static observations "
        "have zero calibration age and a single regression action.",
        "On rejection the local fallback uses support-anchored ridge regression. In one dimension "
        "leave-one-out error selects a quadratic or linear spline. A ridge tangent with curvature "
        "shrunk by training prediction error extends the boundary. Multivariate fits use linear and "
        "inverse hyperbolic sine terms with bounded coordinates and a linear continuation in two dimensions. "
        "The initial fallback showed higher pooled catastrophe counts during development. "
        "The revision used training residuals to adapt to curvature. Historical results are exploratory.",
        "The graph updates training prototypes on new evidence. A prototype must beat the leave-one-out "
        "constant predictor and pass a residual scale check. Edges use only equal dimensionality and "
        "offset-adjusted training residuals that improve on a constant and stay within the larger of "
        "one tolerance and half a training standard deviation. Up to five compatible prototypes vote by "
        "median within their observed boxes. The local fit supplies missing support. With edges, G0 puts "
        "25% weight on this consensus and G1 raises that share to 75% on fallback. The JSON records "
        "training evidence IDs and dependencies.",
        "### Coverage and projection",
        "A direct probe uses no fallback rows. All rows, including fallback predictions, enter the scores. "
        "The JSON also gives direct row coverage. V1 marks an unevaluated probe, a negative six-decimal "
        "probe R² or an unrounded RMSE/tolerance above 5 as catastrophic. Missing predictions stop publication. "
        "Summaries use V1’s six-decimal uncapped ratios. Pooled R² combines all benchmark-scale rows. "
        "CVaR90 averages the largest ⌈n/10⌉ losses.",
        "The independent training envelope extends each domain’s observed response range on both sides "
        "by the larger of that range and four public tolerances. The scorer checks exact projection and "
        "the absolute-error inequality point by point whenever the target is inside. "
        "Outside the envelope clipping can increase error.",
        _table(["Family", "Inside", "Changed inside", "Violations inside", "Outside", "Worse outside"],
               [[f, p["inside"], p["changed_inside"], p["violations"],
                 pooled[f + "0"]["n_rows"] - p["inside"], p["worse_outside"]]
                for f, p in a["projection"].items()]),
        "## Historical results by suite",
    ])
    for suite, metrics in a["suites"].items():
        report.extend([f"### {suite}", _historical_table(metrics)])
    report.extend([
        "## Prospective protocol",
        "All 100 engines observed at cycle 80 were eligible. SHA-256 ordering of decimal engine IDs assigned "
        "the first 50 to development and the rest to confirmation. Every engine had a cycle 100 observation. "
        "Endpoint availability is checked for scoring only. There is no lifetime threshold, RUL feature "
        "or future sensor input. The target is s12(100) − s12(80), a 20-cycle change.",
        "Free inputs are the three settings at cycle 80, current s12, its change since cycle 60 "
        "and its mean and standard deviation over cycles 60–80. Current s12 is centered on the retained "
        "window mean. Constant op3 has unit scale. Each purchase reveals one sensor’s mean over cycles "
        "61–80 minus its mean over 1–20. The seven auxiliary columns (s2, s3, s4, s7, s11, s14, s15) "
        "add seven independent dimensions on development engines. The policy receives only paid summaries.",
        "All scaling, covariance, regression and risk calibration use development data alone. A ridge model "
        "predicts a correction to the rolling-mean forecast with feature penalty 0.10 on standardized "
        "covariances. A Student t model with eight degrees of freedom rescales conditional uncertainty "
        "by observed Mahalanobis distance. Each one-step expected normalized squared-error reduction is "
        "the scaled squared sensor–response covariance divided by sensor variance. The best strictly "
        "positive net value wins. Both policies update after each read and stop at the first safe deployment.",
        "Passive deployment, acquisition feasibility and post-measurement deployment are separate permissions. "
        "Each listed sensor is feasible once. The guard checks the posterior interval width of two standard "
        "deviations against median passive width on development engines, leverage against 1 and distance "
        "against three times the square root of passive rank. A rejected forecast with no profitable read "
        "falls back to the rolling mean, retaining a proportionally shrunk correction for excess width alone. "
        "Passive and AcquireAll are unconditional controls.",
        f"Per-engine G is minus squared error divided by development target variance "
        f"({b['calibration']['target_variance']:.6f}), minus tariff times reads. Total cost sums purchases. "
        "Verification ops count development rows rescanned for covariance, options evaluated, Schur updates "
        "and guard assessments. The indexed policy reuses a 50-row index built once at training. Both policies "
        "still use support rows inside guard assessments. These counts measure work events, not elapsed time.",
        "## Development results on 50 training engines",
        "These in-sample scores describe the fitted models. Only the confirmation cohort measures "
        "out-of-sample performance.",
        _prospective_table(b["results"]["dev"]),
        "The companion JSON includes lineage and probe scores, calibration, cohort IDs, engine-level "
        "purchases, expected net values, deployment permissions, errors, payoffs and operation counts.",
    ])
    return "\n\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    out = parser.parse_args().out_dir
    data = run_studies()
    payload = json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
    report = render_report(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "m2b_real_science_guard_summary.json").write_text(payload, encoding="utf-8")
    (out / "m2b_real_science_guard_report.md").write_text(report, encoding="utf-8")
    print(f"Scored {len(data['b1_3a']['probes'])} probes per arm and "
          f"{len(data['b1_3b']['cohorts']['confirm'])} confirmation engines per tariff and policy.")
    print(f"Wrote M2b evidence to {out}")


if __name__ == "__main__":
    main()
