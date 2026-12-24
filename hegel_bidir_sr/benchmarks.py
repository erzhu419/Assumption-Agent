"""Fixed row splits, unlabeled probes and anonymous training statistics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


_HERE = Path(__file__).resolve().parent
_RAW = _HERE / "data" / "raw"
_LAB = _HERE.parent / "Hegel Machine" / "data" / "external_real_science"
_LLM = {"bactgrow": 4, "oscillator1": 2, "oscillator2": 3, "stressstrain": 2}
_ODE = ("bacres1", "barmag1", "glider1", "glider2", "predprey1", "shearflow1",
        "shearflow2", "vdp1")
_NIST = {"Hahn1": (236, 1), "Chwirut1": (214, 1), "ENSO": (168, 1), "Nelson": (128, 2)}
_SPLITS = ("train", "val", "test_id", "test_ood")
_SEED = 2026

SUBSET_FULL = (
    [f"P{i:02}_llmsr_{name}" for i, name in enumerate(_LLM, 1)]
    + [f"P{i:02}_ode_{name}" for i, name in enumerate(_ODE, 5)]
    + [f"P{i:02}_nist_{name.lower()}" for i, name in enumerate(_NIST, 13)]
)
SUBSET_CANARY = [SUBSET_FULL[4]]
SUBSET_CP1 = [SUBSET_FULL[i - 1] for i in (1, 2, 5, 6, 9, 12, 13, 15)]
SUBSET_MISALIGNED = [SUBSET_FULL[i - 1] for i in (2, 5, 13, 15)]
SUBSETS = {"canary": SUBSET_CANARY, "cp1": SUBSET_CP1,
           "misaligned": SUBSET_MISALIGNED, "full": SUBSET_FULL}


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
    indices: dict[str, np.ndarray]

    @property
    def n_vars(self) -> int:
        return self.X_train.shape[1]


def build_probe(X_train: np.ndarray) -> np.ndarray:
    """Combine 64 Latin samples with 32 samples across the extrapolation margins."""
    lo, hi = X_train.min(axis=0), X_train.max(axis=0)
    margin = 0.30 * (hi - lo)
    left = np.where(lo > 0, np.maximum(lo - margin, 0.25 * lo), lo - margin)
    right = hi + margin
    rng = np.random.default_rng(_SEED)
    strata = (np.arange(64)[:, None] + rng.random((64, X_train.shape[1]))) / 64
    latin = left + rng.permuted(strata, axis=0) * (right - left)
    # Include each exact box edge and vary the other coordinates independently.
    edges = np.vstack((np.linspace(left, lo, 16, endpoint=False),
                       np.linspace(right, hi, 16, endpoint=False)))
    return np.vstack((latin, rng.permuted(edges, axis=0)))


def _official(name, rng):
    folder = _RAW / "llm_sr" / name
    arrays = [np.loadtxt(folder / f"{part}.csv", delimiter=",", skiprows=1)
              for part in ("train", "test_id", "test_ood")]
    train, test_id, test_ood = arrays
    # Draw 20 training and 10 validation rows from each training response stratum.
    strata = np.array_split(np.argsort(train[:, -1], kind="stable"), 20)
    sample = np.stack([rng.permutation(group)[:30] for group in strata])
    # Row IDs refer to a disjoint concatenation of complete source files.
    start = len(train)
    middle = start + len(test_id)
    parts = (rng.permutation(sample[:, :20].ravel()), rng.permutation(sample[:, 20:].ravel()),
             np.arange(start, middle), np.arange(middle, middle + len(test_ood)))
    rows = np.concatenate(arrays)
    if rows.shape[1] != _LLM[name] + 1:
        raise ValueError("Unexpected number of columns in official split")
    return rows[:, :-1], rows[:, -1], parts


def _lab_rows(name):
    count, n_vars = _NIST[name]
    lines = (_LAB / f"nist_{name}.dat").read_text(encoding="ascii").splitlines()
    header = next((i for i in range(55, len(lines)) if lines[i].strip().startswith("Data:")), None)
    if header is None:
        raise ValueError("Missing data table header")
    rows = np.loadtxt(lines[header + 1:], comments=None)
    if rows.shape != (count, n_vars + 1):
        raise ValueError(f"Expected {count} rows and {n_vars + 1} columns, got {rows.shape}")
    return rows


def _extrapolation(rows, retained_fraction, rng):
    X, y = rows[:, 1:], rows[:, 0]
    if X.shape[1] == 1:
        distance = X[:, 0]
    else:
        distance = np.linalg.norm((X - np.median(X, axis=0)) / (X.std(axis=0) + 1e-8), axis=1)
    # Use the nearest gap to the target row count, keeping equal radii together.
    ordered = np.argsort(distance, kind="stable")
    boundaries = np.flatnonzero(np.diff(distance[ordered]) > 0) + 1
    if boundaries.size == 0:
        raise ValueError("Extrapolation requires at least two distinct distances")
    target = int(retained_fraction * len(rows))
    n = boundaries[np.argmin(np.abs(boundaries - target))]
    shuffled = rng.permutation(ordered[:n])
    a, b = int(0.6 * n), int(0.8 * n)
    return X, y, (shuffled[:a], shuffled[a:b], shuffled[b:], ordered[n:])


def load_problem(problem_id: str) -> Problem:
    """Load one registered benchmark. Only the opaque ID survives in the result."""
    if problem_id not in SUBSET_FULL:
        raise ValueError(f"Unknown problem {problem_id!r}")
    tag, block, name = problem_id.split("_")
    rng = np.random.default_rng(_SEED)
    if block == "llmsr":
        X, y, parts = _official(name, rng)
    elif block == "ode":
        rows = np.loadtxt(_RAW / "ode_strogatz" / f"d_{name}.txt", delimiter=",", skiprows=1)
        if rows.shape != (400, 3):
            raise ValueError(f"Expected 400 rows and three columns, got {rows.shape}")
        X, y, parts = _extrapolation(rows, 0.75, rng)
    else:
        key = next(key for key in _NIST if key.lower() == name)
        X, y, parts = _extrapolation(_lab_rows(key), 0.8, rng)
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError(f"Nonfinite observations in {tag}")
    indices = dict(zip(_SPLITS, parts))
    features = {f"X_{part}": X[idx] for part, idx in indices.items()}
    targets = {f"y_{part}": y[idx] for part, idx in indices.items()}
    return Problem(tag, **features, **targets, X_probe=build_probe(features["X_train"]), indices=indices)


def build_train_summary(problem: Problem) -> str:
    """Use six observed rows at evenly spaced response ranks, including extremes."""
    def numbers(values):
        return "[" + ",".join(f"{value:.4g}" for value in values) + "]"

    y = problem.y_train
    rows = np.column_stack((problem.X_train, y))
    quantiles = np.percentile(rows, [0, 25, 50, 75, 100], axis=0).T
    lines = [f"problem_id={problem.problem_id} n_vars={problem.n_vars} n_train={len(y)}",
             "min,q25,median,q75,max[,std]"]
    lines.extend(f"x{i} {numbers(q)}" for i, q in enumerate(quantiles[:-1]))
    lines.append("y " + numbers([*quantiles[-1], y.std()]))
    lines.append("Rows [x...,y]")
    ranks = np.rint(np.linspace(0, len(y) - 1, 6)).astype(int)
    lines.extend(numbers(rows[i]) for i in np.argsort(y, kind="stable")[ranks])
    return "\n".join(lines)
