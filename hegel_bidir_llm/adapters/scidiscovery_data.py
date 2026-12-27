"""Deterministic discovery splits, training-only probes and anonymous task summaries."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

from ..core.types import TaskSpec


DEFAULT_SCI_STREAM_16 = (
    ("llmsr", "P01_llmsr_bactgrow"),
    ("ode", "P05_ode_bacres1"),
    ("ode", "P09_ode_predprey1"),
    ("nist", "P13_nist_hahn1"),
    ("llmsr", "P02_llmsr_oscillator1"),
    ("ode", "P06_ode_barmag1"),
    ("ode", "P10_ode_shearflow1"),
    ("nist", "P14_nist_chwirut1"),
    ("llmsr", "P03_llmsr_oscillator2"),
    ("ode", "P07_ode_glider1"),
    ("ode", "P11_ode_shearflow2"),
    ("nist", "P15_nist_enso"),
    ("llmsr", "P04_llmsr_stressstrain"),
    ("ode", "P08_ode_glider2"),
    ("ode", "P12_ode_vdp1"),
    ("nist", "P16_nist_nelson"),
)
_NIST = {"hahn1": ("Hahn1", 236, 1), "chwirut1": ("Chwirut1", 214, 1),
         "enso": ("ENSO", 168, 1), "nelson": ("Nelson", 128, 2)}
_SEED = 2026
_SPLITS = ("train", "val", "test_id", "test_ood")


@dataclass(frozen=True)
class Problem:
    problem_id: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test_id: np.ndarray
    y_test_id: np.ndarray
    X_test_ood: np.ndarray
    y_test_ood: np.ndarray
    X_probe: np.ndarray
    indices: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_vars(self) -> int:
        return self.X_train.shape[1]


def build_probe(X_train: np.ndarray) -> np.ndarray:
    """Sample 64 Latin hypercube points and 32 margin points in the expanded box."""
    lo, hi = X_train.min(axis=0), X_train.max(axis=0)
    margin = 0.30 * (hi - lo)
    left = np.where(lo > 0, np.maximum(lo - margin, 0.25 * lo), lo - margin)
    right = hi + margin
    rng = np.random.default_rng(_SEED)
    strata = (np.arange(64)[:, None] + rng.random((64, X_train.shape[1]))) / 64
    latin = left + rng.permuted(strata, axis=0) * (right - left)
    edges = np.vstack((np.linspace(left, lo, 16, endpoint=False),
                       np.linspace(right, hi, 16, endpoint=False)))
    return np.vstack((latin, rng.permuted(edges, axis=0)))


def _stratified(arrays, rng):
    train, test_id, test_ood = arrays
    strata = np.array_split(np.argsort(train[:, -1], kind="stable"), 20)
    if len(strata[-1]) < 30:
        raise ValueError("Each training response stratum needs at least 30 rows")
    sampled = np.stack([rng.permutation(group)[:30] for group in strata])
    # Source indices are global to the concatenation of the three complete files.
    start, stop = len(train), len(train) + len(test_id)
    parts = (rng.permutation(sampled[:, :20].ravel()),
             rng.permutation(sampled[:, 20:].ravel()),
             np.arange(start, stop), np.arange(stop, stop + len(test_ood)))
    rows = np.concatenate(arrays)
    return rows[:, :-1], rows[:, -1], parts


def _extrapolation(rows, fraction, rng):
    X, y = rows[:, 1:], rows[:, 0]
    if X.shape[1] == 1:
        distance = X[:, 0]
    else:
        scaled = (X - np.median(X, axis=0)) / (X.std(axis=0) + 1e-8)
        distance = np.linalg.norm(scaled, axis=1)
    ordered = np.argsort(distance, kind="stable")
    # Cut at the closest gap so tied coordinates or radii stay together.
    boundaries = np.flatnonzero(np.diff(distance[ordered]) > 0) + 1
    if not boundaries.size:
        raise ValueError("Extrapolation requires at least two distinct distances")
    n = boundaries[np.argmin(np.abs(boundaries - int(fraction * len(rows))))]
    shuffled = rng.permutation(ordered[:n])
    a, b = int(0.6 * n), int(0.8 * n)
    return X, y, (shuffled[:a], shuffled[a:b], shuffled[b:], ordered[n:])


def _load_problem(data_dir: Path, internal_name: str) -> tuple[Problem, str]:
    tag, family, name = internal_name.split("_")
    digest = hashlib.sha256()
    rng = np.random.default_rng(_SEED)

    def read(path):
        raw = path.read_bytes()
        digest.update(raw)
        return raw.splitlines()

    if family == "llmsr":
        folder = data_dir / "llm_sr" / name
        arrays = [np.loadtxt(read(folder / f"{part}.csv"), delimiter=",", skiprows=1)
                  for part in ("train", "test_id", "test_ood")]
        X, y, parts = _stratified(arrays, rng)
    elif family == "ode":
        lines = read(data_dir / "ode_strogatz" / f"d_{name}.txt")
        rows = np.loadtxt(lines, delimiter=",", skiprows=1)
        if rows.shape != (400, 3):
            raise ValueError(f"Unexpected data shape for {tag}")
        X, y, parts = _extrapolation(rows, 0.75, rng)
    else:
        stem, count, width = _NIST[name]
        path = data_dir / "external_real_science" / f"nist_{stem}.dat"
        lines = read(path if path.exists() else data_dir / path.name)
        header = next((i for i, line in enumerate(lines) if i >= 55 and line.strip().startswith(b"Data:")), None)
        if header is None:
            raise ValueError(f"Missing data table for {tag}")
        rows = np.loadtxt(lines[header + 1:], comments=None)
        if rows.shape != (count, width + 1):
            raise ValueError(f"Unexpected data shape for {tag}")
        X, y, parts = _extrapolation(rows, 0.80, rng)
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError(f"Nonfinite observations in {tag}")
    indices = dict(zip(_SPLITS, parts))
    features = {f"X_{part}": X[idx] for part, idx in indices.items()}
    targets = {f"y_{part}": y[idx] for part, idx in indices.items()}
    problem = Problem(tag, **features, **targets, indices=indices, X_probe=build_probe(features["X_train"]))
    return problem, digest.hexdigest()


def load_problem(data_dir: Path, problem_id: str) -> Problem:
    """Load a single problem by opaque ID or registered internal name."""
    for _, name in DEFAULT_SCI_STREAM_16:
        if problem_id in (name, name.split("_")[0]):
            return _load_problem(Path(data_dir), name)[0]
    raise ValueError("Unknown discovery problem")


def _corr(x, y) -> float:
    """Pearson correlation with zero evidence for constant or missing inputs."""
    if len(x) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return 0.0
    x = x / (np.max(np.abs(x)) or 1.0)
    y = y / (np.max(np.abs(y)) or 1.0)
    x, y = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / norm) if norm else 0.0


def max_abs_corr_cross(X: np.ndarray, y: np.ndarray) -> float:
    """Return the largest absolute response correlation with a two-feature product."""
    return max((abs(_corr(a * b, y)) for a, b in combinations(X.T, 2)), default=0.0)


def is_oscillatory(x: np.ndarray, y: np.ndarray) -> bool:
    """Require persistent variation and repeated, reasonably regular crossings."""
    if len(x) < 8 or not np.isfinite(y).all():
        return False
    order = np.argsort(x, kind="stable")
    values = y[order] / (np.max(np.abs(y)) or 1.0)
    # Ignore small fluctuations around a single noisy zero crossing.
    values -= values.mean()
    away = np.abs(values) > 0.3 * values.std()
    crossings = np.flatnonzero(np.diff(np.signbit(values[away])))
    if len(crossings) < 4:
        return False
    gaps = np.diff(x[order][away][crossings])
    return bool(_corr(values[:-1], values[1:]) > 0.25 and gaps.std() < 0.5 * gaps.mean())


def is_saturating(x: np.ndarray, y: np.ndarray) -> bool:
    """Look for flattening in a response or its residual after removing a trend."""
    if len(x) < 8 or not np.isfinite(y).all():
        return False
    groups = np.array_split(np.argsort(x, kind="stable"), 8)
    y = y / (np.max(np.abs(y)) or 1.0)
    centers = np.array([np.median(x[g]) for g in groups])
    levels = np.array([np.median(y[g]) for g in groups])
    delta = np.diff(centers)
    if np.any(delta <= 0) or np.ptp(levels) < y.std():
        return False
    slopes = np.diff(levels) / delta
    left, right = abs(slopes[:2].mean()), abs(slopes[-2:].mean())
    if slopes.min() < 0 < slopes.max():
        # Removing a line shifts every slope. A plateau can then appear as a
        # single asymmetric bend with the slopes changing mostly one way.
        turns = np.count_nonzero(np.diff(np.signbit(slopes)))
        variation = np.abs(np.diff(slopes)).sum()
        return bool(turns == 1 and min(left, right) < 0.5 * max(left, right)
                    and abs(slopes[-1] - slopes[0]) >= 0.8 * variation)
    # Look for flattening away from zero, including two-sided sigmoids.
    peak = abs(slopes[2:-2].mean())
    return bool((centers[-1] > 0 and right < 0.35 * max(left, peak))
                or (centers[0] < 0 and left < 0.35 * max(right, peak)))


def residual_signals(X: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, bool]:
    """Use the same scaled training diagnostics for proposals and the linear baseline."""
    amplitudes = np.max(np.abs(X), axis=0)
    X = X / np.where(amplitudes > 0, amplitudes, 1.0)
    scale = max(float(np.max(np.abs(pred))), float(np.max(np.abs(y)))) or 1.0
    scaled_y = y / scale
    residual = scaled_y - pred / scale
    # Ignore tiny fluctuations before normalizing them for shape comparisons.
    substantial = bool(residual.std() > 0.01 * scaled_y.std())
    # Center before taking products so input offsets do not mask an interaction.
    centered = X - X.mean(axis=0)
    return {
        "has_interaction_signal": substantial and max_abs_corr_cross(centered, residual) >= 0.28,
        "has_saturation_signal": substantial and any(is_saturating(x, residual) for x in X.T),
        "has_periodic_signal": substantial and any(is_oscillatory(x, residual) for x in X.T),
    }


def train_stats(problem: Problem) -> dict:
    X, y = problem.X_train, problem.y_train
    design = np.column_stack((np.ones(len(X)), X))
    pred = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    y_std = float(y.std())
    ols_train_nrmse = float(np.sqrt(np.mean((y - pred) ** 2)) / (y_std + 1e-12))
    stats = {
        "n_vars": problem.n_vars,
        "x_min": X.min(axis=0).tolist(),
        "x_max": X.max(axis=0).tolist(),
        "x_has_nonpos": (X <= 0).any(axis=0).tolist(),
        "x_has_neg": (X < 0).any(axis=0).tolist(),
        "x_has_zero": (X == 0).any(axis=0).tolist(),
        "y_changes_sign": bool(y.min() < 0 < y.max()),
        "y_std": y_std,
        "corr_y_xi": [_corr(x, y) for x in X.T],
        "ols_train_nrmse": ols_train_nrmse,
        "nonlinear_residual": ols_train_nrmse > 0.35,
        **residual_signals(X, y, pred),
    }
    if problem.n_vars == 1:
        ordered = y[np.argsort(X[:, 0], kind="stable")]
        stats["y_lag1_autocorr_sorted"] = _corr(ordered[:-1], ordered[1:])
    else:
        stats["max_abs_corr_cross"] = max_abs_corr_cross(X, y)
    return stats


def build_train_summary(problem: Problem, stats: dict | None = None) -> str:
    """Describe training columns and six observations ranked by the response."""
    if stats is None:
        stats = train_stats(problem)
    y = problem.y_train
    rows = np.column_stack((problem.X_train, y))
    quantiles = np.percentile(rows, [0, 25, 50, 75, 100], axis=0).T
    ranks = np.rint(np.linspace(0, len(y) - 1, 6)).astype(int)
    examples = rows[np.argsort(y, kind="stable")[ranks]]

    def numbers(values):
        return "[" + ",".join(f"{v:.4g}" for v in values) + "]"

    lines = [f"problem_id={problem.problem_id} n_vars={problem.n_vars} n_train={len(y)}",
             "[min,q25,median,q75,max]"]
    for i, values in enumerate(quantiles[:-1]):
        lines.append(f"x{i} {numbers(values)} x{i}_has_nonpos={int(stats['x_has_nonpos'][i])} "
                     f"x{i}_has_neg={int(stats['x_has_neg'][i])} corr_y_x{i}={stats['corr_y_xi'][i]:.3g}")
    lines.append(f"y {numbers(quantiles[-1])} y_std={stats['y_std']:.4g} "
                 f"y_changes_sign={int(stats['y_changes_sign'])}")
    key = "y_lag1_autocorr_sorted" if problem.n_vars == 1 else "max_abs_corr_cross"
    lines.extend((f"{key}={stats[key]:.3g}", "Rows [x...,y]"))
    lines.extend(numbers(row) for row in examples)
    return "\n".join(lines)


def _ordered_stream(order_mode: str, order_seed: int) -> tuple[tuple[str, str], ...]:
    if order_mode == "original":
        return DEFAULT_SCI_STREAM_16
    if order_mode == "reversed":
        return DEFAULT_SCI_STREAM_16[::-1]
    if order_mode != "shuffled":
        raise ValueError(f"Unknown order_mode {order_mode!r}")

    # Use a separate RNG so presentation order cannot affect splits or probes.
    rng = np.random.default_rng(order_seed)
    families: dict[str, list[tuple[str, str]]] = {"llmsr": [], "ode": [], "nist": []}
    for entry in DEFAULT_SCI_STREAM_16:
        families[entry[0]].append(entry)
    for group in families.values():
        rng.shuffle(group)
    blocks = [
        [families["llmsr"][i], *families["ode"][2 * i : 2 * i + 2], families["nist"][i]]
        for i in range(4)
    ]
    rng.shuffle(blocks)
    for block in blocks:
        rng.shuffle(block)
    return tuple(entry for block in blocks for entry in block)


def load_tasks(
    data_dir: Path, max_tasks: int = 16, *, order_mode: str = "original", order_seed: int = 0,
) -> list[TaskSpec]:
    """Load a prefix of the full, ordered stream and assign phases by position."""
    if not 1 <= max_tasks <= len(DEFAULT_SCI_STREAM_16):
        raise ValueError("max_tasks must be between 1 and 16")
    stream = _ordered_stream(order_mode, order_seed)
    tasks = []
    for i, (family, name) in enumerate(stream[:max_tasks]):
        problem, digest = _load_problem(Path(data_dir), name)
        stats = train_stats(problem)
        tasks.append(TaskSpec(
            task_id=problem.problem_id, family=family, level=problem.n_vars,
            code=build_train_summary(problem, stats),
            metadata={"problem": problem, "data_sha256": digest, "train_stats": stats,
                      "internal_name": name, "phase": "Early" if i < 8 else "Late"},
        ))
    return tasks


load_stream = load_tasks
