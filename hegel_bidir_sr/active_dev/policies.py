"""Sequential queries on a frozen bank. Only the terminal rule reads selection labels."""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.spatial.distance import cdist

from .canonical_scope import assign_region, extract_canonical_scopes, extract_edit_scope


POLICIES = ("passive_val", "space_filling", "flat_qbc", "flat_local",
            "sham_hierarchy", "hegel_bidir_active")
BETA = 4.0
KAPPA = 2.0
SHAM_SEED = 2026


def _frozen(array):
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Split:
    """Predictions and population variances have one row per original proposal."""

    X: np.ndarray
    y: np.ndarray
    predictions: np.ndarray
    variances: np.ndarray

    def __post_init__(self):
        for name in ("X", "y", "predictions", "variances"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        if (self.X.ndim != 2 or self.y.shape != (len(self.X),) or not len(self.X)
                or self.predictions.ndim != 2 or self.predictions.shape[1] != len(self.X)
                or self.variances.shape != self.predictions.shape):
            raise ValueError("Mismatched or empty split")


def _deduplicate(bank):
    """Greedily retain the simplest representatives, then restore proposal order."""
    values = np.hstack((bank.feedback_val.predictions, bank.query_pool.predictions))
    finite = np.isfinite(values)
    values[~finite] = 0.0
    kept = []
    with np.errstate(over="ignore"):
        for i in sorted(range(len(values)), key=bank.tie_key):
            # All undefined predictions have the same acquisition semantics.
            if kept:
                same_domain = (finite[kept] == finite[i]).all(axis=1)
                close = (np.abs(values[kept] - values[i]) <= 1e-9).all(axis=1)
                if (same_domain & close).any():
                    continue
            kept.append(i)
    return tuple(sorted(kept))


@dataclass(frozen=True)
class CandidateBank:
    """One immutable episode shared by all policies. Winners use original indices."""

    name: str
    panel: str
    arm: str
    X_train: np.ndarray
    y_train: np.ndarray
    expressions: tuple[str, ...]
    feedback_val: Split
    selection_val: Split
    query_pool: Split
    eval_ood: Split
    obs_noise_var: float = 0.0
    representatives: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "X_train", _frozen(self.X_train))
        object.__setattr__(self, "y_train", _frozen(self.y_train))
        object.__setattr__(self, "expressions", tuple(self.expressions))
        if (self.X_train.ndim != 2 or self.y_train.shape != (len(self.X_train),)
                or not len(self.X_train) or not self.expressions
                or not np.isfinite(self.obs_noise_var) or self.obs_noise_var < 0):
            raise ValueError("Invalid training data, bank size or noise variance")
        for split in (self.feedback_val, self.selection_val, self.query_pool, self.eval_ood):
            if (split.predictions.shape[0] != len(self.expressions)
                    or split.X.shape[1] != self.X_train.shape[1]):
                raise ValueError("Inconsistent candidate or coordinate dimensions")
        object.__setattr__(self, "representatives", _deduplicate(self))

    @cached_property
    def train_var(self):
        return float(np.var(self.y_train) + 1e-12)

    @cached_property
    def scopes(self):
        return tuple(extract_canonical_scopes(expr, self.X_train.shape[1])
                     for expr in self.expressions)

    def tie_key(self, index):
        return self.scopes[index]["complexity_mdl"], index

    @cached_property
    def committee(self):
        return _Committee(self)


@dataclass(frozen=True)
class Result:
    queries: tuple[int, ...]
    winner: int


def clipped_loss(predictions, y, train_var):
    """Finite point losses for acquisition, including undefined predictions."""
    with np.errstate(all="ignore"):
        raw = np.square(np.subtract(predictions, y, dtype=float)) / train_var
    return np.where(np.isfinite(raw), np.minimum(10.0, raw), 10.0)


def _nmse(predictions, y, train_var):
    """Unclipped ranking error, with undefined or overflowing rows ranked last."""
    with np.errstate(all="ignore"):
        loss = np.mean(np.square(predictions - y), axis=1) / train_var
    return np.where(np.isfinite(loss), loss, np.inf)


def _best(bank, scores):
    return min(bank.representatives, key=lambda i: (scores[i], *bank.tie_key(i)))


def terminal_selector(bank, queries):
    """Use the same arithmetic order for any permutation of the same purchases."""
    selected = sorted(queries)
    val = bank.selection_val
    scores = _nmse(val.predictions, val.y, bank.train_var)
    if selected:
        pool = bank.query_pool
        scores = 0.5 * scores + 0.5 * _nmse(
            pool.predictions[:, selected], pool.y[selected], bank.train_var)
    return _best(bank, scores)


def _pair_terms(predictions, variances, train_var, obs_noise_var):
    """Precompute the label-independent terms for each unordered pair."""
    left, right = np.triu_indices(len(predictions), k=1)
    sigma2 = max(obs_noise_var, 1e-4 * train_var)
    valid = np.isfinite(predictions) & np.isfinite(variances) & (variances >= 0)
    with np.errstate(all="ignore"):
        delta2 = np.minimum(25.0 * train_var, np.square(predictions[left] - predictions[right]))
        denom = sigma2 + variances[left] + variances[right] + 1e-6 * train_var
        terms = np.where(valid[left] & valid[right], delta2 / denom, 0.0)
    return left, right, valid, terms


def _score(pairs, local_loss):
    left, right, valid, terms = pairs
    # Empty and singleton committees have zero pair mass.
    weights = np.where(valid, np.exp(-BETA * local_loss), 0.0)
    total = weights.sum(axis=0)
    weights /= np.where(total > 0, total, 1.0)
    return (weights[left] * weights[right] * terms).sum(axis=0)


def acquisition_scores(predictions, variances, local_loss, train_var, obs_noise_var):
    """Common weighted pair score. Exclude undefined predictions and instabilities."""
    return _score(_pair_terms(predictions, variances, train_var, obs_noise_var), local_loss)


def _members(labels):
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    return groups


def group_evidence(losses, labels):
    """Return (sum, count) per group for a matrix with one column per distinct point."""
    return {label: (losses[indices].mean(axis=0).sum(), losses.shape[1])
            for label, indices in _members(labels).items()}


def _shrink(parent, evidence):
    total, count = evidence
    return (total + KAPPA * parent) / (count + KAPPA)


def _hierarchy(losses, labels, global_loss):
    """Rebuild the nested region, motif, context and direct estimates each step."""
    n = losses.shape[1]
    region = _shrink(global_loss, (losses.mean(axis=0).sum(), n))
    motifs = [m for m, _ in labels]
    motif_stats = group_evidence(losses, motifs)
    result = np.empty_like(global_loss)
    for motif, indices in _members(motifs).items():
        prior = _shrink(region[indices], motif_stats[motif])
        contexts = [labels[i][1] for i in indices]
        context_stats = group_evidence(losses[indices], contexts)
        for j, i in enumerate(indices):
            fine = _shrink(prior[j], context_stats[contexts[j]])
            result[i] = _shrink(fine, (losses[i].sum(), n))
    return result


def _flat_table(losses, labels, global_loss):
    """Independently encode a region as a single table indexed by path prefixes."""
    paths = [(m, e, i) for i, (m, e) in enumerate(labels)]
    rows = defaultdict(list)
    for i, path in enumerate(paths):
        for depth in range(4):
            rows[path[:depth]].append(i)
    table = {key: (losses[indices].mean(axis=0).sum(), losses.shape[1])
             for key, indices in rows.items()}
    result = global_loss.copy()
    for i, path in enumerate(paths):
        for depth in range(4):
            result[i] = _shrink(result[i], table[path[:depth]])
    return result


def _distinct_points(X, losses):
    """Average repeated measurements at identical coordinates before local pooling."""
    points, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    if len(points) == len(X):
        return X, losses
    summed = np.zeros((len(points), len(losses)))
    np.add.at(summed, inverse.reshape(-1), losses.T)
    return points, summed.T / counts


def _jaccard(scopes, labels):
    """Two Jaccard matrices for matching and differing region tokens."""
    features = [
        {*s["operator_axis_pairs"], *(("singular", x) for x in s["singular_vars"]),
         ("motif", s["primary_motif"]), ("edit", m), ("context", e)}
        for s, (m, e) in zip(scopes, labels, strict=True)
    ]
    common = np.array([[len(a & b) for b in features] for a in features], dtype=float)
    sizes = np.array(list(map(len, features)))
    union = sizes[:, None] + sizes - common
    same, other = (common + 1) / (union + 1), common / (union + 2)
    # Normalize candidate mass so a point can contribute at most one observation.
    mass = same.sum(axis=1, keepdims=True)
    return same / mass, other / mass


class _Committee:
    """Cache common geometry and predictions. Never store hidden responses here."""

    def __init__(self, bank):
        ids = list(bank.representatives)
        feedback, pool = bank.feedback_val, bank.query_pool
        self.train = bank.X_train
        self.scale = self.train.std(axis=0)
        self.scale[self.scale == 0] = 1.0
        self.X = pool.X
        self.regions = assign_region(self.X, self.train)
        self.initial_dist = cdist(self.X / self.scale, self.train / self.scale,
                                  metric="sqeuclidean").min(axis=1)
        self.dist = cdist(self.X / self.scale, self.X / self.scale, metric="sqeuclidean")
        self.feedback_X = feedback.X
        self.feedback = clipped_loss(feedback.predictions[ids], feedback.y, bank.train_var)
        self.predictions = pool.predictions[ids]
        self.train_var = bank.train_var
        self.pairs = _pair_terms(self.predictions, pool.variances[ids], self.train_var,
                                 bank.obs_noise_var)
        # The only validation incumbent visible before terminal selection.
        ref = _best(bank, _nmse(feedback.predictions, feedback.y, bank.train_var))
        scopes = [bank.scopes[i] for i in ids]
        self.labels = [extract_edit_scope(s, bank.scopes[ref]) for s in scopes]
        perm = np.random.default_rng(SHAM_SEED).permutation(len(ids))
        self.sham = [self.labels[i] for i in perm]
        self.similarities = _jaccard(scopes, self.labels)

    def _flat_local(self, points, losses, regions, prior):
        distances = cdist(points / self.scale, self.X / self.scale, metric="sqeuclidean")
        kernel = np.exp(-0.5 * distances)
        match = regions[:, None] == self.regions
        numerator, mass = KAPPA * prior[:, None], KAPPA
        for similarity, mask in zip(self.similarities, (match, ~match), strict=True):
            weights = kernel * mask
            numerator = numerator + (similarity @ losses) @ weights
            mass = mass + similarity.sum(axis=1, keepdims=True) * weights.sum(axis=0)
        return numerator / mass

    def _estimate(self, policy, indices, responses, flat_table):
        prior = self.feedback.mean(axis=1)
        points, losses = self.feedback_X, self.feedback
        if indices:
            acquired = clipped_loss(self.predictions[:, indices], responses, self.train_var)
            prior = 0.5 * prior + 0.5 * acquired.mean(axis=1)
            points = np.vstack((points, self.X[indices]))
            losses = np.hstack((losses, acquired))
        if policy == "flat_qbc":
            return prior[:, None]
        points, losses = _distinct_points(points, losses)
        regions = assign_region(points, self.train)
        if policy == "flat_local":
            return self._flat_local(points, losses, regions, prior)
        labels = self.sham if policy == "sham_hierarchy" else self.labels
        pooling = _flat_table if flat_table else _hierarchy
        estimates = np.broadcast_to(prior[:, None], self.predictions.shape).copy()
        for region in np.intersect1d(regions, self.regions):
            observed = np.ascontiguousarray(losses[:, regions == region])
            estimates[:, self.regions == region] = pooling(observed, labels, prior)[:, None]
        return estimates

    def acquire(self, policy, budget, reveal, flat_table):
        distances = self.initial_dist.copy()
        indices, responses = [], []
        for _ in range(budget):
            scores = distances
            if policy != "space_filling":
                loss = self._estimate(policy, indices, responses, flat_table)
                disagreement = _score(self.pairs, loss)
                disagreement[indices] = -np.inf
                if disagreement.max() > 1e-12:
                    scores = disagreement
            choice = int(np.argmax(scores))
            indices.append(choice)
            responses.append(reveal(choice))
            distances = np.minimum(distances, self.dist[choice])
            distances[indices] = -np.inf
        return tuple(indices)


def run_policy(bank, policy, budget, *, flat_table=False):
    """Buy distinct rows without refitting and apply the shared terminal rule."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}")
    queries = ()
    if policy != "passive_val":
        if not 0 <= budget <= len(bank.query_pool.X):
            raise ValueError("Budget outside query pool")
        queries = bank.committee.acquire(policy, budget, bank.query_pool.y.__getitem__, flat_table)
    return Result(queries, terminal_selector(bank, queries))


def verify_equivalence(bank, budget=8):
    """Check exact integer query sequences and original winner IDs for both encodings."""
    return (run_policy(bank, "hegel_bidir_active", budget)
            == run_policy(bank, "hegel_bidir_active", budget, flat_table=True))
