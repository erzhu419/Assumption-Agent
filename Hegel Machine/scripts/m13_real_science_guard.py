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
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from external_real_science_long_worlds import (
    build_l2_cmapss_fleet_lineage,
    build_l3_multiphysics_56ep_lineage,
)
from external_real_science_worlds import build_r1_yacht_lineage, build_r2_airfoil_lineage
from hegel_machine.cognition.m13_observation_design import (
    ProspectiveRisk,
    RiskLimits,
    RiskSnapshot,
    evaluate_prospective_risk_guard,
)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "docs/evidence/u5_stage_f4_v1_replication_9d739bdaf/STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json"
FD003 = ROOT / "data/external_real_science_long/nasa_cmapss/train_FD003.txt"
BUILDERS = (build_r1_yacht_lineage, build_r2_airfoil_lineage,
            build_l3_multiphysics_56ep_lineage, build_l2_cmapss_fleet_lineage)
ARMS = (
    "F0", "F_clip", "F_always_fallback", "F1", "F_always_fallback_crossfit", "F1_crossfit",
    "G0", "G_clip", "G_always_fallback", "G1",
    "G0_matched_blend", "G_always_fallback_matched", "G1_matched_blend",
    "G_always_fallback_crossfit", "G1_crossfit",
)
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
FOLD_SEED = 132001
RISK_FEATURES = ("leverage", "support_distance", "expert_disagreement",
                 "local_residual_scale", "effective_sample_size")
EXPERTS = ("f_anchor", "f_local", "f_trend", "f_ridge", "f_consensus")
TAIL_WEIGHT, PRIOR_WEIGHT = 0.25, 0.10


def _simplex(rows):
    """Euclidean projection onto a probability simplex for each row."""
    ordered = np.sort(rows, axis=1)[:, ::-1]
    thresholds = (ordered.cumsum(axis=1) - 1) / np.arange(1, rows.shape[1] + 1)
    return np.maximum(0, rows - thresholds.max(axis=1, keepdims=True))


def _risk_profiles(risk, scales):
    """Interpolate a baseline simplex and five high-risk simplexes."""
    relative = risk / scales
    relative[:, -1] = 1 / relative[:, -1]  # A smaller effective sample is riskier.
    profiles = np.column_stack([np.ones(len(risk)), np.minimum(relative, 8)])
    return profiles / profiles.sum(axis=1, keepdims=True)


def _fit_weights(risk, residuals):
    """Convex empirical mean + upper tail + squared distance from a uniform prior.

    Each prediction uses w(x) = profiles(r(x)) @ weights. The squared loss
    uses the fold's local PRESS scale, with no effect on evaluation units.
    """
    scales = np.maximum(np.median(risk, axis=0), 1e-8)
    profiles = _risk_profiles(risk, scales)
    errors = residuals / risk[:, 3, None]
    n, k = errors.shape
    tail = math.ceil(n / 10)
    weights = np.full((profiles.shape[1], k), 1 / k)
    best, squared_norm = math.inf, 0.0
    # The upper-tail order can change at a kink. Use deterministic projected
    # subgradients with accumulated squared norms and retain the best iterate.
    for step in range(128):
        conditional = profiles @ weights
        residual = (errors * conditional).sum(axis=1)
        losses = residual**2
        mass = np.full(n, 1 / n)
        mass[np.argsort(-losses, kind="stable")[:tail]] += TAIL_WEIGHT / tail
        delta = conditional - 1 / k
        value = float(mass @ losses + PRIOR_WEIGHT * np.sum(delta**2) / n)
        if step == 0:
            initial = value
        if value < best:
            best, solution = value, weights
        gradient = 2 * profiles.T @ (
            errors * (mass * residual)[:, None] + PRIOR_WEIGHT * delta / n
        )
        squared_norm += float(np.sum(gradient**2))
        weights = _simplex(weights - 0.5 * gradient / math.sqrt(squared_norm + 1e-16))
    return {
        "experts": EXPERTS[:k], "risk_scale": scales.tolist(), "weights": solution.tolist(),
        "objective": best, "prior_objective": initial,
    }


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

    def __init__(self, observations, train=None):
        self.sources = [o.evidence_id for o in observations]
        x = np.vstack([o.x_rows for o in observations])
        y = np.concatenate([o.y_values for o in observations])
        if train is not None:
            x, y = x[train], y[train]
        self.x, self.y = x, y
        self.tol = observations[0].tolerance
        self.variance_floor = max(0.1 * float(y.var()), (0.5 * self.tol)**2)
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
        trend = _basis(z, "poly1")
        penalty = np.diag([0.0] + [0.25] * z.shape[1])
        self.precision = np.linalg.inv(trend.T @ trend + penalty)
        hat = np.sum((trend @ self.precision) * trend, axis=1)
        residual = y - trend @ self.challengers["poly1"]
        self.press_squared = (residual / np.maximum(1 - hat, 1e-8))**2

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

    def experts(self, x, local, consensus):
        """Shared within-domain experts, with transfer restricted to G."""
        z = (x - self.center) / self.scale
        trend = _basis(z, "poly1")
        leverage = np.sum((trend @ self.precision) * trend, axis=1)
        d2 = np.sum((z[:, None] - self.z)**2, axis=2)
        k = math.ceil(math.sqrt(len(self.z))) - 1
        bandwidth_sq = np.partition(d2, k, axis=1)[:, k, None]
        kernel = np.exp(-0.5 * d2 / np.maximum(bandwidth_sq, 1e-8))
        kernel /= kernel.sum(axis=1, keepdims=True)
        scale = np.sqrt(np.maximum(kernel @ self.press_squared, self.variance_floor))
        size = 1 / np.sum(kernel**2, axis=1)
        values = np.column_stack([
            kernel @ self.y, local, trend @ self.challengers["poly1"],
            _basis(z, "rational_log") @ self.challengers["rational_log"], consensus,
        ])
        for family, preds in (("F", values[:, :-1]), ("G", values)):
            risk = np.column_stack([
                leverage, np.sqrt(d2.min(axis=1)), np.ptp(preds, axis=1), scale, size,
            ])
            yield family, preds, risk

    def fit_crossfit(self, observations, domain, fits):
        # C-MAPSS cycle and NOAA time are the final public coordinates.
        ordered = self.sources[0].startswith("l2_long_") or "ctx_t" in observations[0].feature_names
        order = (np.argsort(self.x[:, -1], kind="stable") if ordered else
                 np.random.default_rng(FOLD_SEED).permutation(len(self.y)))
        folds = np.array_split(order, min(5, len(order)))
        audit = {
            "fold_type": "contiguous_block" if ordered else "kfold",
            "folds": [test.tolist() for test in folds], "seed": FOLD_SEED,
            "risk_features": RISK_FEATURES, "variance_floor": self.variance_floor,
            "tail_weight": TAIL_WEIGHT, "prior_weight": PRIOR_WEIGHT,
        }
        risks, errors = defaultdict(list), defaultdict(list)
        for test in folds:
            train = np.ones(len(order), dtype=bool)
            train[test] = False
            child = _DomainFit(observations, train)
            # Refit edge eligibility and offsets without the validation block.
            # Other domains' public prototypes are independent of this child.
            parents = _parents(domain, child, fits)
            x = self.x[test]
            local = child.anchored(x)
            consensus = _consensus(fits, parents, x, local)
            for family, preds, risk in child.experts(x, local, consensus):
                risks[family].append(risk)
                errors[family].append(preds - self.y[test, None])
        for family in ("F", "G"):
            audit[family] = _fit_weights(np.vstack(risks[family]), np.vstack(errors[family]))
        self.crossfit = audit


def _parents(domain, child, fits):
    compatible = []
    for other, parent in fits.items():
        if other == domain or not parent.verified or parent.x.shape[1] != child.x.shape[1]:
            continue
        residual = child.y - parent.anchored(child.x)
        spread = float(residual.std())
        if spread < child.y.std() and spread <= max(child.tol, 0.5 * child.y.std()):
            compatible.append((spread, other, float(residual.mean())))
    return sorted(compatible)[:5]


def _consensus(fits, parents, x, local):
    votes = []
    for _, domain, offset in parents:
        prototype = fits[domain]
        # Transfer only within the training box of a verified ancestor.
        inside = ((x >= prototype.x.min(0)) & (x <= prototype.x.max(0))).all(axis=1)
        votes.append((inside, prototype.anchored(x) + offset))
    consensus = local.copy()
    for i in range(len(x)):
        supported = [values[i] for inside, values in votes if inside[i]]
        if supported:
            consensus[i] = np.median(supported)
    return consensus


@dataclass
class _Forecast:
    values: dict[str, np.ndarray]
    failures: dict[str, list[tuple[str, ...]]]
    interval: tuple[float, float]


class HistoricalPredictor:
    """Versioned domain fits and transfer edges to compatible training prototypes."""

    def __init__(self, observations):
        history = defaultdict(list)
        for obs in observations:
            if "replay_of_evidence_id" in obs.observable_context:
                continue
            history[obs.domain].append(obs)
        # Resolve dependencies against the latest versions before terminal use.
        self.fits = {domain: _DomainFit(rows) for domain, rows in history.items()}
        self.parents = {}
        for domain, child in self.fits.items():
            self.parents[domain] = _parents(domain, child, self.fits)
            child.fit_crossfit(history[domain], domain, self.fits)

    def audit(self):
        return {
            domain: {
                "sources": model.sources, "n_rows": len(model.x), "dimension": model.x.shape[1],
                "basis": model.name, "ridge": model.penalty, "press_rmse": model.press,
                "interval": model.interval, "limits": asdict(model.limits),
                "prototype_press_rmse": model.stable_press, "verified": bool(model.verified),
                "crossfit": model.crossfit,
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
        parents = self.parents[request.domain]
        consensus = _consensus(self.fits, parents, x, local)
        graph = 0.75 * flat + 0.25 * consensus if parents else flat
        predictions, failures = {}, {}
        for family, raw, backup, peers in (
            ("F", flat, local, ensemble),
            ("G", graph, 0.25 * local + 0.75 * consensus, [*ensemble, consensus]),
        ):
            predictions[family + "0"] = raw
            predictions[family + "_clip"] = np.clip(raw, *model.interval)
            predictions[family + "_always_fallback"] = backup
            factors = []
            for i, point in enumerate(z):
                snapshot = RiskSnapshot(
                    model.z, point, model.design, design[i], [raw[i], *(p[i] for p in peers)],
                    action_scores=((0.0,),), denominators=1 + point**2,
                    log_arguments=1 + np.abs(point), calibration_age=0,
                )
                risk = evaluate_prospective_risk_guard(snapshot, limits=model.limits)
                factors.append(tuple(sorted(risk.pre.failed_factors)))
            failures[family + "1"] = factors

        predictions["G0_matched_blend"] = graph
        predictions["G_always_fallback_matched"] = 0.75 * local + 0.25 * consensus
        for family, preds, risk in model.experts(x, local, consensus):
            fit = model.crossfit[family]
            weights = _risk_profiles(risk, fit["risk_scale"]) @ fit["weights"]
            predictions[family + "_always_fallback_crossfit"] = (preds * weights).sum(axis=1)

        # Freeze each family's original routing mask across backup estimators.
        for arm, backup in (
            ("F1", "F_always_fallback"), ("G1", "G_always_fallback"),
            ("G1_matched_blend", "G_always_fallback_matched"),
            ("F1_crossfit", "F_always_fallback_crossfit"),
            ("G1_crossfit", "G_always_fallback_crossfit"),
        ):
            failures[arm] = failures[arm[:2]]
            mask = [bool(row) for row in failures[arm]]
            predictions[arm] = np.where(mask, predictions[backup], predictions[arm[0] + "0"])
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
            fallback = (list(range(len(y))) if "_always_fallback" in arm else
                        [i for i, row in enumerate(factors) if row])
            negative, large = r2 is not None and r2 < 0, ratio > 5.0
            # Each of the three probe-level loss summaries is over one probe.
            normalized = round(ratio, 6)
            metrics[arm] = {
                "rmse_over_tol": normalized, "r2": r2,
                "negative_r2_count": int(negative), "nrmse_gt_5_count": int(large),
                "composite_catastrophes": int(negative or large),
                "catastrophic_failure": negative or large,
                "mean_rmse_over_tol": normalized, "cvar_90_rmse_over_tol": normalized,
                "worst_rmse_over_tol": normalized, "pooled_r2": r2,
                "direct_coverage": float(not fallback), "fallback_rate": float(bool(fallback)),
                "fallback_rows": fallback,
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
            "target_sd_over_tol": float(y.std() / probe.tolerance),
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
        cats = sum(s["composite_catastrophes"] for s in scores)
        fallback = sum(bool(s["fallback_rows"]) for s in scores)
        rows = sum(len(s["fallback_rows"]) for s in scores)
        summary[arm] = {
            "n_probes": len(scores), "n_rows": n_rows, "scored_fraction": 1.0,
            "direct_coverage": (len(scores) - fallback) / len(scores), "fallback_rate": fallback / len(scores),
            "direct_row_coverage": (n_rows - rows) / n_rows, "fallback_row_count": rows,
            "mean_rmse_over_tol": float(np.mean(ratios)), "median_rmse_over_tol": float(np.median(ratios)),
            "p90_rmse_over_tol": float(np.percentile(ratios, 90)), "cvar_90_rmse_over_tol": _cvar90(ratios),
            "worst_rmse_over_tol": max(ratios), "worst_probe_r2": min(r2, default=None),
            "median_r2": float(np.median(r2)) if r2 else None,
            "pooled_r2": round(1 - math.fsum(s["sse"] for s in scores) / sst, 6) if sst > 1e-12 else None,
            "negative_r2_count": sum(s["negative_r2_count"] for s in scores),
            "nrmse_gt_5_count": sum(s["nrmse_gt_5_count"] for s in scores),
            "composite_catastrophes": cats,
            "catastrophic_failure_count": cats, "catastrophic_failure_rate": cats / len(scores),
        }
    return summary


def run_historical():
    lineages, records, suites, fleet_spread = {}, [], {}, {}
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
        if spec.suite == "l2_cmapss_fleet":
            # Scoring-only strata. No held-out scale is sent back to routing.
            for label, small in (("below_tolerance", True), ("at_least_tolerance", False)):
                fleet_spread[label] = _historical_summary(
                    [r for r in group if (r["target_sd_over_tol"] < 1) == small])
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
            "projection": projection, "archived_baselines": baselines, "fleet_by_target_sd": fleet_spread}


# B1-3B. Only this separate reader handles prospective eligibility and the sensor mask.
LANDMARK, HORIZON = 80, 20
PASSIVE = ("op1", "op2", "op3", "s12_now", "s12_change", "s12_mean", "s12_sd")
SENSORS = ("s2", "s3", "s4", "s7", "s11", "s14", "s15")
TARIFFS = (0.005, 0.015, 0.03, 0.06)
FIXED_READS = {"Passive": 0, "AcquireAll": len(SENSORS), "Fixed_1_Sensor": 1, "Fixed_2_Sensor": 2}
SCAN = "F_01_scan_prospective"
CACHED = "F_01_inc_prospective"
GRAPH = "G_11_prospective"
POLICIES = (*FIXED_READS, SCAN, CACHED, GRAPH)
P = len(PASSIVE)
S12 = 4 + 12
POOL_SHARE = 0.35
GH_NODES, GH_WEIGHTS = np.polynomial.hermite.hermgauss(5)
GH_NODES *= math.sqrt(2)
GH_WEIGHTS /= math.sqrt(math.pi)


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
    """Joint dev Gaussian components and their conditional moments given the free channels."""

    centers: np.ndarray
    joint: np.ndarray
    log_prior_density: np.ndarray
    precision: np.ndarray
    regression: np.ndarray
    conditional: np.ndarray


def _regularized(cov):
    # The same standardized feature ridge as in the pooled reference model.
    return cov + np.diag([0.10] * (len(cov) - 1) + [1e-6])


def _index(archive):
    """Split training rows by passive window variability, then use soft likelihoods."""
    pooled = np.cov(archive, rowvar=False, ddof=0)
    high = archive[:, P - 1] > np.median(archive[:, P - 1])
    groups = (archive[~high], archive[high])
    if min(map(len, groups)) < 2:
        raise ValueError("Insufficient development data for the mixture")
    centers = np.array([group.mean(0) for group in groups])
    joint = np.array([_regularized(POOL_SHARE * pooled + (1 - POOL_SHARE)
                                   * np.cov(group, rowvar=False, ddof=0)) for group in groups])
    np.linalg.cholesky(joint)
    passive = joint[:, :P, :P]
    precision = np.linalg.inv(passive)
    regression = joint[:, P:, :P] @ precision
    log_prior = np.log(np.array(list(map(len, groups))) / len(archive))
    return _Index(centers, joint, log_prior - 0.5 * np.linalg.slogdet(passive)[1],
                  precision, regression, joint[:, P:, P:] - regression @ joint[:, :P, P:])


def _sensor_ranking(archive):
    """Greedy dev-only variance reductions, conditioning on earlier fixed purchases."""
    cov = _regularized(np.cov(archive, rowvar=False, ddof=0))
    cov = cov[P:, P:] - cov[P:, :P] @ np.linalg.solve(cov[:P, :P], cov[:P, P:])
    ranking = []
    while len(ranking) < len(SENSORS):
        j = max((j for j, name in enumerate(SENSORS) if name not in ranking),
                key=lambda j: cov[j, -1]**2 / cov[j, j])
        ranking.append(SENSORS[j])
        cov -= np.outer(cov[:, j], cov[:, j]) / cov[j, j]
    return ranking


def _probabilities(log_weights):
    weights = np.exp(log_weights - log_weights.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


@dataclass
class _Posterior:
    # Leading axes enumerate quadrature histories. For a fixed sensor prefix,
    # component covariances are shared across nodes, mixture covariances are not.
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    @property
    def mean(self):
        return np.sum(self.weights[..., None] * self.means, axis=-2)

    @property
    def covariance(self):
        centered = self.means - self.mean[..., None, :]
        return np.sum(self.weights[..., None, None] * (
            self.covariances + centered[..., :, None] * centered[..., None, :]), axis=-3)

    def target_moments(self):
        centers = self.means[..., -1]
        mean = np.sum(self.weights * centers, axis=-1)
        variance = np.sum(self.weights * (self.covariances[:, -1, -1]
                                         + (centers - mean[..., None])**2), axis=-1)
        return mean, variance

    def update(self, j, value):
        """Condition every Gaussian and reweight by the predictive sensor density."""
        column = self.covariances[:, :, j]
        var = column[:, j]
        delta = np.asarray(value)[..., None] - self.means[..., j]
        gain = column / var[:, None]
        log_likelihood = -0.5 * (np.log(var) + delta**2 / var)
        with np.errstate(divide="ignore"):
            weights = _probabilities(np.log(self.weights) + log_likelihood)
        return _Posterior(weights, self.means + delta[..., None] * gain,
                          self.covariances - gain[:, :, None] * column[:, None, :])

    def quadrature(self, j):
        """Append a node axis, integrating each component with its own location and scale."""
        means = self.means[..., j, None]
        scales = np.sqrt(self.covariances[:, j, j, None])
        shape = (*self.weights.shape[:-1], -1)
        values = (means + scales * GH_NODES).reshape(shape)
        mass = (self.weights[..., None] * GH_WEIGHTS).reshape(shape)
        parent = _Posterior(self.weights[..., None, :], self.means[..., None, :, :], self.covariances)
        return values, mass, parent.update(j, values)


def _condition(index, z):
    delta = z - index.centers[:, :P]
    log_likelihood = -0.5 * np.einsum("ki,kij,kj->k", delta, index.precision, delta)
    means = index.centers[:, P:] + np.einsum("kij,kj->ki", index.regression, delta)
    return _Posterior(_probabilities(index.log_prior_density + log_likelihood), means, index.conditional)


def _coordinates(values):
    """Invertible change of passive coordinates, retaining the window mean."""
    features = np.array(values, dtype=float)
    features[..., 3] -= features[..., 5]
    return features


class _GuardSupport:
    """Batch the owning guard's Mahalanobis and leverage checks at hypothetical nodes."""

    def __init__(self, support, limits):
        self.support = support
        self.design = np.column_stack([np.ones(len(support)), support])
        gram = self.design.T @ self.design
        self.inverse = np.linalg.inv(gram + limits.ridge * np.eye(len(gram)))
        cov = np.cov(support, rowvar=False, ddof=0)
        self.precision = np.linalg.inv(cov + limits.ridge * np.eye(len(cov)))
        self.cross = self.precision @ support.T
        self.norms = np.sum(support * self.cross.T, axis=1)

    def outside(self, points, limits):
        x = points.reshape(-1, points.shape[-1])
        phi = np.column_stack([np.ones(len(x)), x])
        leverage = np.sum((phi @ self.inverse) * phi, axis=1)
        distance_sq = np.sum((x @ self.precision) * x, axis=1)
        distance_sq += (self.norms - 2 * (x @ self.cross)).min(axis=1)
        bad = (leverage > limits.max_leverage) | (distance_sq > limits.max_distance**2)
        return bad.reshape(points.shape[:-1])


class _DevArchive:
    """All model fitting, risk calibration and index construction use development only."""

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
        self.ranking = _sensor_ranking(self.rows)
        spreads = [2 * math.sqrt(_condition(self.index, row[:P]).target_moments()[1]) for row in z]
        self.limits = RiskLimits(max_distance=3 * math.sqrt(self.dimension), max_leverage=1.0,
                                 max_disagreement=float(np.median(spreads)), max_age=0)
        self._supports = {}

    def support(self, indices):
        if indices not in self._supports:
            self._supports[indices] = _GuardSupport(self.rows[:, indices], self.limits)
        return self._supports[indices]

    def audit(self):
        return {
            "feature_names": PASSIVE[:3] + ("s12_now_minus_window_mean",) + PASSIVE[4:] + SENSORS,
            "feature_mean": self.mean.tolist(),
            "feature_scale": self.scale.tolist(), "target_variance": self.target_sd**2,
            "residual_mean": self.offset, "limits": asdict(self.limits),
            "passive_rank": self.dimension, "auxiliary_rank": len(SENSORS),
            "archive_sha256": sha256(self.rows.astype("<f8").tobytes()).hexdigest(),
            "index_build_rows": len(self.rows), "sensor_ranking": self.ranking,
            "mixture": {"components": len(self.index.joint), "partition": "median s12_sd",
                        "pooled_share": POOL_SHARE, "feature_ridge": 0.10, "target_ridge": 1e-6,
                        "min_eigenvalues": np.linalg.eigvalsh(self.index.joint)[:, 0].tolist(),
                        "condition_numbers": np.linalg.cond(self.index.joint).tolist()},
            "lookahead": 2, "gauss_hermite_points_per_component": len(GH_NODES),
        }


@dataclass
class _Decision:
    read: str | None = None
    prediction: float | None = None
    envoi: float | None = None
    risk: ProspectiveRisk | None = None
    fallback: bool = False
    stop_loss: float | None = None
    costs_1: dict[str, float] = field(default_factory=dict)
    costs_2: dict[str, float] = field(default_factory=dict)


def _stop_action(dev, mean, variance, outside):
    """Correction and risk in units of dev target SD and variance, respectively."""
    correction = dev.offset / dev.target_sd + mean
    width = 2 * np.sqrt(variance)
    weight = np.where(outside, 0.0, np.minimum(1.0, dev.limits.max_disagreement / width))
    action = weight * correction
    return action, variance + (action - correction)**2


def _branch(dev, state, indices, z, j):
    """Evaluate the permitted stop at all possible quadrature outcomes for sensor j."""
    values, mass, posterior = state.quadrature(j)
    next_indices = (*indices, P + j)
    points = np.empty((*values.shape, len(next_indices)))
    points[..., :-1] = z[..., None, :]
    points[..., -1] = values
    outside = dev.support(next_indices).outside(points, dev.limits)
    _, loss = _stop_action(dev, *posterior.target_moments(), outside)
    return mass, loss, posterior, next_indices, points


def _lookahead(dev, state, indices, z, remaining, tariff, ops):
    """Receding-horizon Bellman recursion. Minimize separately at each first outcome."""
    one, two = {}, {}
    for j in remaining:
        mass, stop, child, next_indices, points = _branch(dev, state, indices, z, j)
        ops["quadrature_nodes"] += mass.size
        one[SENSORS[j]] = float(tariff + mass @ stop)
        value = stop
        for k in remaining:
            if k == j:
                continue
            prob, final, *_ = _branch(dev, child, next_indices, points, k)
            ops["quadrature_nodes"] += prob.size
            value = np.minimum(value, tariff + np.sum(prob * final, axis=-1))
        two[SENSORS[j]] = float(tariff + mass @ value)
    return one, two


class SensorPolicy:
    """One causal session. Only the evaluator holds unread sensor histories."""

    def __init__(self, dev, arm, tariff):
        if arm not in POLICIES:
            raise ValueError("Unknown sensor policy")
        self.dev, self.arm, self.tariff = dev, arm, tariff
        self.ops = Counter()
        self.state = self.pre = self.previous = self.pending_sensor = None

    def __call__(self, request: PublicPredictionRequest) -> _Decision:
        if type(request) is not PublicPredictionRequest:
            raise TypeError("Expected a public request")
        names = request.feature_names[P:]
        if (request.domain != "FD003" or len(request.x_rows) != 1
                or request.feature_names[:P] != PASSIVE or not set(names) <= set(SENSORS)
                or len(set(names)) != len(names)):
            raise ValueError("Invalid FD003 observation")
        if self.previous is None:
            if names:
                raise ValueError("Session must start at the passive landmark")
        elif (self.pending_sensor is None or request.probe_id != self.previous.probe_id
              or request.tolerance != self.previous.tolerance
              or request.feature_names != self.previous.feature_names + (self.pending_sensor,)
              or request.x_rows[0][:-1] != self.previous.x_rows[0]):
            raise ValueError("Expected the requested measurement on the same engine")
        self.previous = request
        decision = self._decide(request, names)
        self.pending_sensor = decision.read
        return decision

    def _decide(self, request, names):
        indices = (*range(P), *(P + SENSORS.index(s) for s in names))
        x = _coordinates(request.x_rows[0])
        z = (x - self.dev.mean[list(indices)]) / self.dev.scale[list(indices)]
        anchor = -x[3]
        if self.state is None:
            if self.arm == SCAN:
                index = _index(self.dev.rows)
                self.ops["archive_rows"] += len(self.dev.rows)
            else:
                index = self.dev.index
            self.state = _condition(index, z[:P])
        else:
            self.state = self.state.update(indices[-1] - P, z[-1])
            self.ops["schur_updates"] += 1
        mean, variance = self.state.target_moments()
        if self.arm in FIXED_READS:
            if len(names) < FIXED_READS[self.arm]:
                order = SENSORS if self.arm == "AcquireAll" else self.dev.ranking
                return _Decision(read=order[len(names)])
            correction = self.dev.offset / self.dev.target_sd + mean
            return _Decision(prediction=float(anchor + self.dev.target_sd * correction))

        support = self.dev.support(indices)
        sd = math.sqrt(variance)
        snapshot = RiskSnapshot(
            support.support, z, support.design, np.r_[1.0, z],
            (mean, mean - sd, mean + sd), action_scores=((0.0,),),
        )
        if not names:
            self.pre = snapshot
        risk = evaluate_prospective_risk_guard(
            self.pre, snapshot if names else None, limits=self.dev.limits, acquisition_safe=True,
        )
        self.ops["risk_assessments"] += 2 if names else 1
        assessment = risk.post if names else risk.pre
        outside = bool(assessment.failed_factors - {"disagreement"})
        action, stop = _stop_action(self.dev, mean, variance, outside)
        decision = _Decision(risk=risk, stop_loss=float(stop))
        remaining = [j for j, s in enumerate(SENSORS) if s not in names]
        if risk.may_acquire and remaining:
            decision.costs_1, decision.costs_2 = _lookahead(
                self.dev, self.state, indices, z, remaining, self.tariff, self.ops)
            best = min(decision.costs_2, key=decision.costs_2.get)
            if decision.costs_2[best] < stop:
                decision.read = best
                decision.envoi = float(stop - decision.costs_2[best])
                return decision
        decision.prediction = float(anchor + self.dev.target_sd * action)
        decision.fallback = not assessment.safe
        return decision


def _acquire(dev, arm, price, unit, rows):
    request = PublicPredictionRequest(
        _key(str(unit)), "FD003", PASSIVE, (_passive(rows),), dev.target_sd,
    )
    policy = SensorPolicy(dev, arm, price)
    reads, envoi, decisions = [], [], []
    while True:
        decision = policy(request)
        risk = decision.risk
        if risk:
            decisions.append({
                "stop_loss": decision.stop_loss, "read": decision.read,
                "value_1": min([decision.stop_loss, *decision.costs_1.values()]),
                "value_2": min([decision.stop_loss, *decision.costs_2.values()]),
                "costs_1": decision.costs_1, "costs_2": decision.costs_2,
                "may_acquire": risk.may_acquire,
            })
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
        "envoi": envoi, "cost": price * len(reads), "ops": dict(policy.ops), "decisions": decisions,
        "may_deploy_passive": risk.may_deploy_passive if risk else None,
        "may_acquire": risk.may_acquire if risk else None,
        "may_deploy_after_measurement": risk.may_deploy_after_measurement if risk else None,
        "fallback": decision.fallback,
    }


def _sensor_scores(traces, change, variance):
    pred = np.array([t["prediction"] for t in traces])
    errors = np.abs(pred - change)
    operations = Counter()
    scored = []
    for t, error in zip(traces, errors, strict=True):
        operations.update(t["ops"])
        scored.append(dict(t, absolute_error=float(error), G=-float(error**2 / variance) - t["cost"]))
    paths = {tuple(t["reads"]) for t in traces}
    return {
        "n_engines": len(traces), "scored_fraction": 1.0,
        "rmse_pps_per_psi": float(np.sqrt(np.mean(errors**2))),
        "cvar_90_absolute_error": _cvar90(errors), "r2": _r2(change, pred),
        "mean_reads": sum(len(t["reads"]) for t in traces) / len(traces),
        "distinct_sensor_paths": len(paths),
        "distinct_first_sensors": len({p[0] for p in paths if p}),
        "distinct_first_two": len({p[:2] for p in paths if len(p) >= 2}),
        "no_reads": sum(not t["reads"] for t in traces),
        "bought_while_passive_safe": sum(t["may_deploy_passive"] is True and bool(t["reads"])
                                         for t in traces),
        "total_cost": math.fsum(t["cost"] for t in traces),
        "G": math.fsum(t["G"] for t in scored) / len(traces),
        "verification_ops": sum(operations.values()), "op_counts": dict(operations),
        "rescued": sum(t["may_deploy_passive"] is False and t["may_deploy_after_measurement"] is True
                       for t in traces),
        "fallback_count": sum(t["fallback"] for t in traces), "engines": scored,
    }


def _historical_overlap(confirm):
    """Post-commit audit. L2's source row IDs include online and nested engines."""
    historical, online, training_endpoint = set(), set(), set()
    for variant in (0, 1):
        spec = build_l2_cmapss_fleet_lineage(variant)
        training_cycles = defaultdict(set)
        for row in spec.train_source_row_ids | spec.eval_source_row_ids:
            _, u, c = row.split("_")
            unit, cycle = int(u[1:]), int(c[1:])
            historical.add(unit)
            if row in spec.train_source_row_ids:
                training_cycles[unit].add(cycle)
                if cycle == LANDMARK + HORIZON:
                    training_endpoint.add(unit)
        # Anonymous online domains expose x0 = cycle/100. Match complete cycle
        # sets to ID metadata, checking multiplicities to reject ambiguous matches.
        public_cycles = defaultdict(set)
        for obs in spec.u4_spec.public_observations():
            public_cycles[obs.domain].update(round(100 * x) for (x,) in obs.x_rows)
        signatures = Counter(map(frozenset, public_cycles.values()))
        matched = {u for u, cycles in training_cycles.items() if frozenset(cycles) in signatures}
        if Counter(frozenset(training_cycles[u]) for u in matched) != signatures:
            raise ValueError("Cannot uniquely separate online and nested L2 membership")
        online.update(matched)
    return {
        "confirmation_label": "held out from prospective fitting and previously scored in the M2b ledger at c2cecadec",
        "online_ids": sorted(online), "historical_ids": sorted(historical),
        "online_overlap_count": len(online.intersection(confirm)),
        "historical_overlap_count": len(historical.intersection(confirm)),
        "training_endpoint_units": sorted(training_endpoint.intersection(confirm)),
    }


def _paired(policies):
    """Unadjusted two-sided t intervals for paired engine payoffs, G_11 minus comparator."""
    graph = policies[GRAPH]["engines"]
    n = len(graph)
    critical = float(student_t.ppf(0.975, n - 1))
    result = {}
    for arm in (*FIXED_READS, CACHED):
        pairs = zip(graph, policies[arm]["engines"], strict=True)
        differences = []
        for g, ref in pairs:
            if g["unit"] != ref["unit"]:
                raise ValueError("Paired engines must match")
            differences.append(g["G"] - ref["G"])
        mean = float(np.mean(differences))
        half = critical * float(np.std(differences, ddof=1)) / math.sqrt(n)
        result[arm] = {"n": n, "mean_difference": mean, "ci95": [mean - half, mean + half]}
    return result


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

    # All confirmation policies at all prices commit before the first confirmation
    # target or historical membership is opened. Subsets reuse the same decisions.
    pending = {
        cohort: {str(price): {arm: [_acquire(dev, arm, price, u, history[u]) for u in ids]
                              for arm in POLICIES} for price in TARIFFS}
        for cohort, ids in cohorts.items()
    }
    confirm = cohorts["confirm"]
    endpoints = {**dev_end, **_responses(raw, confirm)}
    overlap = _historical_overlap(confirm)
    cohorts["online_unseen"] = [u for u in confirm if u not in overlap["online_ids"]]
    # Preserve the ledger key for compatibility. Only historical L2 membership is excluded.
    cohorts["project_unseen"] = [u for u in confirm if u not in overlap["historical_ids"]]
    results, paired = {}, {}
    for cohort, ids in cohorts.items():
        change = np.array([endpoints[u] - history[u][-1, S12] for u in ids])
        committed = pending["dev" if cohort == "dev" else "confirm"]
        results[cohort] = {
            price: {arm: _sensor_scores([t for t in traces if t["unit"] in ids], change, dev.target_sd**2)
                    for arm, traces in policies.items()}
            for price, policies in committed.items()
        }
        if cohort != "dev":
            paired[cohort] = {price: _paired(policies) for price, policies in results[cohort].items()}
    return {
        "landmark": LANDMARK, "horizon": HORIZON, "cohorts": cohorts, "sensors": SENSORS,
        "passive_features": PASSIVE, "calibration": dev.audit(), "results": results,
        "overlap": overlap, "paired": paired, "paired_estimand": "G_11_prospective minus comparator, mean G",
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
         "Worst R²", "Median R²", "Pooled R²", "R² < 0", "NRMSE > 5", "Composite"],
        [[arm, m["n_probes"], f"{m['direct_coverage']:.2%}", f"{m['fallback_rate']:.2%}",
          *(f"{m[k]:.4f}" for k in ("mean_rmse_over_tol", "median_rmse_over_tol", "p90_rmse_over_tol",
                                    "cvar_90_rmse_over_tol", "worst_rmse_over_tol",
                                    "worst_probe_r2", "median_r2", "pooled_r2")),
          m["negative_r2_count"], m["nrmse_gt_5_count"], m["composite_catastrophes"]]
         for arm in ARMS for m in [metrics[arm]]],
    )


def _prospective_table(prices):
    return _table(
        ["Tariff", "Policy", "RMSE", "CVaR90", "R²", "Reads/engine", "Total cost", "Mean G",
         "Paths", "First", "First two", "Rescues", "Fallbacks", "Verification ops"],
        [[f"{price:.3f}", arm, f"{m['rmse_pps_per_psi']:.4f}", f"{m['cvar_90_absolute_error']:.4f}",
          f"{m['r2']:.4f}", f"{m['mean_reads']:.2f}", f"{m['total_cost']:.3f}", f"{m['G']:.6f}",
          m["distinct_sensor_paths"], m["distinct_first_sensors"], m["distinct_first_two"],
          m["rescued"], m["fallback_count"], m["verification_ops"]]
         for price in TARIFFS for arm in POLICIES for m in [prices[str(price)][arm]]],
    )


def _paired_table(prices):
    def interval(result):
        lo, hi = result["ci95"]
        return f"{result['mean_difference']:+.5f} [{lo:+.5f}, {hi:+.5f}]"

    comparators = (*FIXED_READS, CACHED)
    return _table(
        ["Tariff", *comparators],
        [[f"{p:.3f}", *(interval(prices[str(p)][arm]) for arm in comparators)] for p in TARIFFS],
    )


def _archived_failures(a):
    probes = {r["probe_id"]: r for r in a["probes"]}
    report = [
        "### Two archived FullHegel failures",
        "The [Stage F audit bundle](../u5_stage_f4_v1_replication_9d739bdaf/"
        "STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json) supplies the archived values. "
        "Each new row covers one probe, so mean, CVaR90 and worst all equal its NRMSE.",
    ]
    for pid in FAILURES:
        baseline = a["archived_baselines"][pid]
        report.extend([
            f"**{pid}** had archived R² {baseline['r2']:.6f} and NRMSE "
            f"{baseline['rmse_over_tolerance']:.6f} with {baseline['model']}.",
            _table(["Arm", "Direct", "Fallback", "Mean = CVaR90 = Worst", "Pooled R²",
                    "R² < 0", "NRMSE > 5", "Composite"],
                   [[arm, f"{m['direct_coverage']:.0%}", f"{m['fallback_rate']:.0%}",
                     f"{m['rmse_over_tol']:.4f}", f"{m['pooled_r2']:.4f}", m["negative_r2_count"],
                     m["nrmse_gt_5_count"], m["composite_catastrophes"]]
                    for arm in ARMS for m in [probes[pid]["arms"][arm]]]),
        ])
    return report


def _prospective_results(b):
    cohorts, overlap = b["cohorts"], b["overlap"]
    confirm = b["results"]["confirm"]
    n = len(cohorts["confirm"])
    report = [
        "## B1-3B prospective FD003 results",
        f"The {n} confirmation engines were **{overlap['confirmation_label']}**. "
        f"Across both frozen L2 variants, {overlap['online_overlap_count']}/{n} appear online. "
        f"Including nested calibration raises L2 overlap to {overlap['historical_overlap_count']}/{n}. "
        f"Historical training IDs include cycle 100 for engines "
        f"{', '.join(map(str, overlap['training_endpoint_units']))}. "
        "The audit uses unit and cycle identifiers only after all decisions are committed. "
        "It matches public training cycle sets to separate online domains from nested records. "
        "Both subset analyses reuse the original confirmation forecasts.",
        "Higher mean G is better. The two fixed purchases are s15, then s14. "
        "On the full cohort, Fixed_2_Sensor leads at 0.005 and Fixed_1_Sensor leads at 0.015 and 0.060. "
        "The three adaptive arms tie for first at 0.030. Every full-cohort paired interval against "
        "the one- and two-sensor controls includes zero. The small subsets share engines with the full "
        "cohort, so their estimates are dependent and imprecise.",
        "The cached flat and graph policies use the same index and guarded decision rule by design. "
        "Their identical predictions, payoff and verification counts provide no evidence of a graph "
        "advantage. The scan diagnostic rebuilds the index from 50 rows per engine. "
        "Comparisons with unconditional controls combine purchase timing, sensor choice and guard shrinkage.",
        "### How the adaptive policy spent its budget",
        _table(["Tariff", "Reads/engine", "Zero reads", "Bought despite passive clearance",
                "First sensors purchased", "Distinct paths"],
               [[f"{price:.3f}", f"{m['mean_reads']:.2f}", m["no_reads"], m["bought_while_passive_safe"],
                 ", ".join(f"{s} ({count})" for s, count in sorted(Counter(
                     t["reads"][0] for t in m["engines"] if t["reads"]).items())),
                 m["distinct_sensor_paths"]]
                for price in TARIFFS for m in [confirm[str(price)][GRAPH]]]),
        "Paths count distinct ordered sequences including the empty sequence. First and First two count "
        "distinct prefixes among engines buying at least one and two sensors respectively. At 0.060 "
        "the variation is entirely between stopping immediately and buying s15. At lower tariffs "
        "the identity of the first sensor also varies.",
        "RMSE and CVaR90 of absolute error are in pps/psi. A rescue means the guard permitted a final "
        "prediction after refusing the passive one. Paired tables give mean per-engine G for "
        "G_11_prospective minus each comparator with unadjusted two-sided 95% Student t intervals "
        "using n − 1 degrees of freedom. A positive difference favors G_11_prospective.",
    ]
    for key, title in (("confirm", "Full confirmation cohort"),
                       ("online_unseen", "Unseen in historical online splits"),
                       ("project_unseen", "L2-unseen subset (excluded from all historical L2 records; "
                        f"note all {n} confirmation engines were previously scored in the M2b ledger at c2cecadec)")):
        ids = cohorts[key]
        report.append(f"### {title} ({len(ids)} engines)")
        if key != "confirm":
            report.append(f"Engine IDs in confirmation order are {', '.join(map(str, ids))}.")
        report.extend([_prospective_table(b["results"][key]), "#### Paired differences in mean G",
                       _paired_table(b["paired"][key])])
    return report


def render_report(data):
    a, b = data["b1_3a"], data["b1_3b"]
    pooled = a["pooled"]
    fleet = a["suites"]["l2_cmapss_fleet"]
    small = a["fleet_by_target_sd"]["below_tolerance"]
    report = [
        "# M2b real-science guard and sensor acquisition",
        "## B1-3A results across eight frozen lineages",
        f"All {len(ARMS)} arms scored all {pooled['F0']['n_probes']} terminal probes "
        f"({pooled['F0']['n_rows']:,} rows), including each retrospective probe exactly once. "
        "This offline study fits numerical models on the frozen V1 splits with zero LLM calls. "
        "Mean through Worst summarize uncapped probe RMSE divided by public tolerance (NRMSE). "
        "Direct and fallback are fractions of probes. The last three columns count probes. "
        "Composite is the union of the two failure conditions.",
        _historical_table(pooled),
        "### What selective routing contributes",
        "F1 and G1 each improve mean NRMSE and composite counts over their always-fallback controls "
        "while increasing CVaR90. For G1 versus G_always_fallback, mean NRMSE is "
        f"{pooled['G1']['mean_rmse_over_tol']:.4f} versus {pooled['G_always_fallback']['mean_rmse_over_tol']:.4f}, "
        f"composites are {pooled['G1']['composite_catastrophes']} versus "
        f"{pooled['G_always_fallback']['composite_catastrophes']}, and CVaR90 is "
        f"{pooled['G1']['cvar_90_rmse_over_tol']:.4f} versus "
        f"{pooled['G_always_fallback']['cvar_90_rmse_over_tol']:.4f}. "
        "The tail improvement over raw predictions therefore owes much to the fallback estimator.",
        "Holding consensus at 25%, selective routing lowers mean NRMSE and composite count versus "
        "G_always_fallback_matched, with slightly higher CVaR90 and worst error. Raising fallback "
        "consensus to 75% in G1 improves mean and tail loss versus G1_matched_blend while adding "
        f"{pooled['G1']['composite_catastrophes'] - pooled['G1_matched_blend']['composite_catastrophes']} "
        "composite failures. The original G0 and G0_matched_blend share a direct prediction.",
        "F1_crossfit and G1_crossfit each have higher mean, CVaR90 and worst NRMSE than both their "
        "original selective and original always-fallback controls. Their composite counts fall between those "
        "controls. Against their own cross-fitted always-fallback arms, selective routing improves the "
        "mean and composite count in both families and increases CVaR90. These comparisons are descriptive "
        "because variants and suites share observations.",
        f"On historical C-MAPSS, G0 to G1 changes negative R² from {fleet['G0']['negative_r2_count']} "
        f"to {fleet['G1']['negative_r2_count']}, NRMSE above 5 from {fleet['G0']['nrmse_gt_5_count']} "
        f"to {fleet['G1']['nrmse_gt_5_count']}, and their union from {fleet['G0']['composite_catastrophes']} "
        f"to {fleet['G1']['composite_catastrophes']}. Among {small['G0']['n_probes']} probes with target "
        f"standard deviation below tolerance, composites rise from {small['G0']['composite_catastrophes']} "
        f"to {small['G1']['composite_catastrophes']}. This accounts for the full net increase. "
        "Small target spread makes R² sensitive to modest errors. The split is a scoring diagnostic only.",
        *_prospective_results(b),
        "## Historical comparisons and scope",
        *_archived_failures(a),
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
        "inverse hyperbolic sine terms with bounded coordinates and a linear continuation in two dimensions.",
        "The graph uses the latest public observations for each domain. A prototype must beat the leave-one-out "
        "constant predictor and pass a residual scale check. Edges use only equal dimensionality and "
        "offset-adjusted training residuals that improve on a constant and stay within the larger of "
        "one tolerance and half a training standard deviation. Up to five compatible prototypes vote by "
        "median within their observed boxes. The local fit supplies missing support. With edges, G0 puts "
        "25% weight on this consensus and G1 raises that share to 75% on fallback. The JSON records "
        "training evidence IDs and dependencies.",
        "The matched arms keep the consensus weight at 25% on both paths wherever edges exist. "
        "With no edges the direct fit is flat and the fallback is local. Always-fallback arms apply "
        "the stated backup on every row. The selective arms reuse the same row decisions within each "
        "family so the fallback estimators can be compared at identical coverage.",
        "### Cross-fitted fallback",
        "Each domain supplies up to five out-of-fold blocks of public training rows. C-MAPSS and "
        f"NOAA use contiguous time blocks. Tabular folds use a shuffled split with seed {FOLD_SEED}. "
        "Each fold refits scaling, regression, parent selection and offsets without the validation rows. "
        "Flat experts are a Gaussian kernel mean with bandwidth set by the ⌈√n⌉th neighbor, the local "
        "support-anchored model, a linear trend and a rational/log ridge. Both ridge experts use 0.25. "
        "G adds the supported consensus. Prediction uses experts refitted on the full public domain.",
        "The five risk features are linear leverage, nearest standardized distance, expert range, "
        "local residual scale and effective sample size. Local variance is the kernel-weighted mean "
        "of squared leave-one-out trend residuals, floored at the larger of 10% of training response "
        "variance and one quarter of squared tolerance. The floor only affects internal weighting. "
        "Evaluation uses the original R² and tolerance definitions.",
        "Risk values relative to their out-of-fold medians (inverted for effective size) are capped "
        "at eight. A constant and the five values are normalized to mix six learned simplex vectors. "
        "The loss is squared out-of-fold error divided by local variance. The fit minimizes mean loss "
        f"plus {TAIL_WEIGHT:.2f} times its CVaR90 plus {PRIOR_WEIGHT:.2f} times the mean squared Euclidean "
        "distance of conditional weights from uniform. The best of 128 deterministic projected "
        "subgradient iterates is retained. The JSON records fold membership, weight matrices and objectives.",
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
    ]
    for suite in sorted(a["suites"]):
        report.extend([f"### {suite}", _historical_table(a["suites"][suite])])
    report.extend([
        "### Historical C-MAPSS by target spread",
        "These strata use the population standard deviation of the scored responses within each probe. "
        "The evaluator forms them after committing all predictions and routing decisions.",
        "#### Target standard deviation below tolerance",
        _historical_table(small),
        "#### Target standard deviation at least as large as tolerance",
        _historical_table(a["fleet_by_target_sd"]["at_least_tolerance"]),
        "## Prospective protocol",
        "All 100 FD003 engines observed at cycle 80 were eligible. SHA-256 ordering of decimal unit IDs "
        "assigned the first 50 to development and the rest to confirmation. All had a cycle 100 observation. "
        "Endpoint availability is checked for scoring only. No lifetime or remaining-life feature enters "
        "the split or policy. The target is s12(100) − s12(80), a 20-cycle change.",
        "Free inputs are the three settings at cycle 80, current s12, its change since cycle 60 "
        "and its mean and standard deviation over cycles 60–80. Current s12 is centered on the retained "
        "window mean. Constant op3 has unit scale. Each purchase reveals one channel’s mean over cycles "
        "61–80 minus its mean over 1–20. The evaluator sends only the requested scalar through the "
        "immutable public boundary. All policies and tariffs commit before confirmation scoring.",
        "### Shared predictive model",
        "The development archive standardizes the free and paid coordinates. Its response is the centered "
        "correction to the rolling-mean anchor, divided by the development target standard deviation. "
        "A split at the development median of passive s12 variability defines two training groups. "
        f"Each Gaussian uses its group mean, {POOL_SHARE:.0%} pooled covariance, "
        f"{1 - POOL_SHARE:.0%} group covariance and diagonal ridges of 0.10 for features and 10⁻⁶ "
        "for the standardized response. The positive definite components start with group-frequency priors. "
        "Passive likelihoods give soft posterior probabilities. Each paid scalar updates the probabilities "
        "by its conditional density and the component means and covariances by Gaussian conditioning. "
        "Predictive variance includes within- and between-component variation.",
        "All seven arms use this same model. Passive, AcquireAll and the two fixed schedules emit "
        "the posterior mean. Fixed purchases follow greedy reductions in the pooled development "
        f"conditional variance after each earlier purchase. The ranking is "
        f"{' → '.join(b['calibration']['sensor_ranking'])}. The adaptive arms have the same access "
        "to the posterior, guard and two-step search. The scan arm rebuilds the development covariance "
        "index, while both indexed arms reuse it.",
        "### Risk-aware stopping",
        "Each remaining sensor is feasible once. Passive clearance and permission to buy are separate. "
        "The guard checks nearest Mahalanobis distance against three times the square root of passive "
        "rank, leverage against one and width (two posterior standard deviations) against its development "
        "passive median. A width-only refusal scales the correction by the limit divided by width. "
        "Other refusals use the rolling-mean anchor. Simulated outcomes use the same checks.",
        "For history h, stopping loss is [Var(Y given h) + (a(h) − E[Y given h])²] divided by development "
        "target variance. The action a(h) includes any required shrinkage. With V₀ equal to stopping loss, "
        "V₁ and V₂ each minimize between stopping and buying any remaining j at its tariff plus expected "
        "next value at the preceding depth. Five-point Gauss–Hermite quadrature per component integrates "
        "each reading. The second decision is optimized separately at each first-reading outcome. "
        "The policy buys only if the best two-step cost is strictly below stopping loss and acquisition "
        "is allowed. It replans after each real purchase, so a path can exceed two reads.",
        f"Per-engine G is minus squared error divided by development target variance "
        f"({b['calibration']['target_variance']:.6f}), minus tariff times reads. Total cost sums purchases. "
        "Verification counts sum archive rows rescanned, simulated quadrature outcomes, real Schur updates "
        "and guard assessments on observed states. They count events of different costs and exclude "
        "shared model fitting. They do not estimate wall time.",
        "## Development results on 50 training engines",
        "These in-sample scores describe the fit. Only the confirmation cohort and its subsets measure "
        "held-out predictive performance.",
        _prospective_table(b["results"]["dev"]),
        "The [companion JSON](m2b_real_science_guard_summary.json) includes lineage and probe scores, "
        "calibration, cohort IDs, decision costs for both horizons, engine-level purchases, "
        "deployment permissions, errors, payoffs and operation counts.",
    ])
    return "\n\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path,
                        default=ROOT / "docs/evidence/m13_m2b_real_science_guard")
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
