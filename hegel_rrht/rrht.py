"""Online mixture filtering and retrospective selection of shallow context trees."""

from collections import deque
from dataclasses import dataclass
from itertools import product
from math import log

import numpy as np

from .env import GridSpec, PublicObservation


def geist_update(pi_prev, q, pi_prior, lambda_kl, lambda_prior, tau):
    """Solve the KL- and entropy-regularized simplex maximization."""
    scale = lambda_kl + lambda_prior + tau
    if min(lambda_kl, lambda_prior, tau) < 0 or scale <= 0:
        raise ValueError("Regularization weights must be nonnegative with positive sum")
    scores = np.asarray(q, dtype=float)
    # A positive KL coefficient restricts the solution to the reference's
    # support. A zero coefficient drops that term, including its zero cells.
    with np.errstate(divide="ignore", over="ignore", under="ignore"):
        log_base = np.zeros_like(scores)
        if lambda_kl:
            log_base += (lambda_kl / scale) * np.log(pi_prev)
        if lambda_prior:
            log_base += (lambda_prior / scale) * np.log(pi_prior)
        scores = np.where(np.isfinite(log_base), scores, -np.inf)
        peak = scores.max()
        if not np.isfinite(peak):
            raise ValueError("A finite score on the common support is required")
        # Center first so large common shifts in q leave the prior terms intact.
        logits = (scores - peak) / scale + log_base
        weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def prior_strength(t, contradiction, lambda_0=0.9, n_0=18.0, gamma_c=1.5):
    return lambda_0 / (1.0 + t / n_0) * np.exp(-gamma_c * contradiction)


def high_mass_support(p, mass=0.90):
    """Smallest descending probability prefix, breaking ties by cell index."""
    if not 0 < mass <= 1:
        raise ValueError("Mass must lie in (0, 1]")
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    order = order[p[order] > 0]
    if mass == 1:
        return order
    end = np.searchsorted(np.cumsum(p[order], dtype=np.longdouble), mass)
    return order[: end + 1]


def distance_to_support(grid, observation, support):
    delta = grid.xy[support] - grid.xy[observation]
    return float(np.sqrt(np.min(np.einsum("ij,ij->i", delta, delta))))


def branch_score(probability, distance, L_max=9.0, rho=0.3, d_max=5.0):
    return np.maximum(np.log(np.maximum(probability, 1e-12)), -L_max) - rho * np.minimum(
        distance, d_max
    )


def stakeout(grid, scores):
    """Top B feasible cells. The public feasible array is in row-major order."""
    order = np.argsort(-scores[grid.feasible], kind="stable")
    return grid.feasible[order[: grid.budget]]


# A path is a sequence of (public feature, observed bit) decisions.
Path = tuple[tuple[int, int], ...]
Children = tuple[int | None, int | None]
NO_CHILDREN = (None, None)


@dataclass
class Leaf:
    pi: np.ndarray
    # Unnormalized sum of recency-weighted kernel rows, excluding pseudo-counts.
    kde: np.ndarray | None = None


@dataclass
class HypothesisTree:
    root: int | None
    children: Children
    leaves: dict[Path, Leaf]

    @property
    def num_leaves(self):
        return len(self.leaves)

    def route(self, z):
        if self.root is None:
            return self.leaves[()]
        bit = z[self.root]
        path = ((self.root, bit),)
        feature = self.children[bit]
        if feature is not None:
            path += ((feature, z[feature]),)
        return self.leaves[path]


def _partitions(features, counts):
    """Enumerate every eligible partition, including asymmetric depth-two trees."""
    yield None, NO_CHILDREN, ((),)
    for root in features:
        branches = [((root, bit),) for bit in (0, 1)]
        if any(counts(path) == 0 for path in branches):
            continue
        options = []
        for branch in branches:
            splits = [(None, (branch,))]
            if counts(branch) >= 12:
                for feature in features:
                    if feature != root:
                        children = tuple(branch + ((feature, bit),) for bit in (0, 1))
                        if all(counts(path) >= 6 for path in children):
                            splits.append((feature, children))
            options.append(splits)
        for (left, a), (right, b) in product(*options):
            yield root, (left, right), a + b


@dataclass
class _Fit:
    leaf: Leaf
    mdl: float
    prediction: np.ndarray


def _mixture_fit(likelihoods, weights, prior, strength):
    """Weighted EM with prior pseudo-counts, using held-out KDE likelihoods."""
    pi = prior.copy()
    for _ in range(8):
        marginal = likelihoods @ pi
        pi = pi * ((weights / marginal) @ likelihoods) + strength * prior
        pi /= pi.sum()
    return pi, -float(weights @ np.log(likelihoods @ pi))


def _symmetric_kl(p, q):
    # Both distributions share the public obstacle mask.
    log_ratio = np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300))
    return 0.5 * float((p - q) @ log_ratio)


class RRHT:
    """The same filtering and structure search code serves all five tree variants."""

    gamma_rec = 0.97
    ema_decay = 0.8
    eta_disc = 1.0
    tau = 0.22
    period = 10
    cooldown = 3
    alarm_threshold = 6.0
    c_node = 1.4
    c_kde = 2.4
    kappa_mig = 0.35

    def __init__(self, *, lambda_kl=2.5, lambda_0=0.9, fixed_prior=False, refactor=True):
        self.lambda_kl = lambda_kl
        self.lambda_0 = lambda_0
        self.fixed_prior = fixed_prior
        self.refactor = refactor

    def reset(self, grid_spec: GridSpec, seed: int):
        self.grid = grid_spec
        self.kernel = grid_spec.kernel(1.35)
        self.archive = []
        self.events = []
        self.checks = []
        self.surprises = deque(maxlen=4)
        self.contradiction = 0.0
        # Seeded ordering avoids favoring a particular feature in an early tie.
        self.features = np.random.default_rng(seed).permutation(4).tolist()
        self.open_prior = grid_spec.pi_human if self.lambda_0 else np.full(4, 0.25)
        self.closed_prior = self.open_prior[:3] / self.open_prior[:3].sum()
        self.tree = HypothesisTree(None, NO_CHILDREN, {(): Leaf(self.closed_prior.copy())})
        self.spatial_prior = grid_spec.spatial_prior if self.lambda_0 else grid_spec.uniform
        human_mix = self.closed_prior @ grid_spec.templates * self.spatial_prior
        human_mix /= human_mix.sum()
        self.excess = np.maximum(-np.log(np.maximum(human_mix, 1e-12)) - 6.0, 0)
        self.closed_scores = np.empty_like(grid_spec.templates)
        for i, p in enumerate(grid_spec.templates):
            support = high_mass_support(p)
            delta = grid_spec.xy[:, None, :] - grid_spec.xy[support]
            distance = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min(axis=1))
            self.closed_scores[i] = branch_score(p, distance)

    def lambda_prior(self, t):
        if self.fixed_prior:
            return self.lambda_0
        return prior_strength(t, self.contradiction, self.lambda_0)

    def _loo_strengths(self, t, reports):
        """Omit each report's effect on the global contradiction EMA as well."""
        if self.fixed_prior or not self.lambda_0:
            return np.full(len(reports), self.lambda_0)
        decay = self.ema_decay
        powers = decay ** np.arange(len(reports) - 1, -1, -1)
        terms = (1 - decay) * powers * self.excess[reports]
        # Skipping an update also removes one decay factor from all older terms.
        older = np.cumsum(terms) - terms
        held_out = terms.sum() - terms + (1 / decay - 1) * older
        return prior_strength(t, held_out, self.lambda_0)

    def _spatial(self, counts, strength):
        """KL barycenter of smoothed empirical density and soft spatial prior.

        A small uniform pseudo-count keeps even a singleton's LOO fit defined.
        Normalization cancels the scale of counts in the geometric mean.
        """
        p = counts + 0.15 * self.grid.uniform
        if self.lambda_0:
            exponent = 1.0 / (1.0 + strength)
            p = p**exponent * self.spatial_prior ** (1.0 - exponent)
        return p / p.sum(axis=-1, keepdims=True)

    def _due(self, t):
        if t == self.period:
            return True
        if not self.refactor or t < self.period:
            return False
        # Reserve the periodic check if it is less than a cooldown away.
        return t % self.period == 0 or (
            self.checks and t - self.checks[-1] >= self.cooldown
            and self.period - t % self.period >= self.cooldown
            and sum(self.surprises) > self.alarm_threshold * self.surprises.maxlen
        )

    def act(self, t, z_t):
        if self._due(t):
            self.refactor_tree(t)
        leaf = self.tree.route(z_t)
        components = self.grid.templates
        if leaf.kde is not None:
            local = self._spatial(leaf.kde, self.lambda_prior(t))
            components = np.vstack((components, local))
        prediction = leaf.pi @ components
        variance = leaf.pi @ (components * components) - prediction * prediction
        self._components = components
        self._prediction = prediction
        return stakeout(self.grid, prediction + self.eta_disc * variance), prediction

    def observe(self, obs: PublicObservation):
        t, z, o = obs.t, obs.z_t, obs.o_t
        self.archive.append((t, z, o))
        self.surprises.append(-log(max(self._prediction[o], 1e-12)))
        decay = self.ema_decay
        self.contradiction = decay * self.contradiction + (1 - decay) * self.excess[o]
        leaf = self.tree.route(z)
        prior = self.closed_prior
        q = self.closed_scores[:, o]
        if leaf.kde is not None:
            p = self._components[-1]
            distance = distance_to_support(self.grid, o, high_mass_support(p))
            q = np.append(q, branch_score(p[o], distance))
            prior = self.open_prior
            leaf.kde += self.kernel[o]
        leaf.pi = geist_update(leaf.pi, q, prior, self.lambda_kl, self.lambda_prior(t), self.tau)
        for branch in self.tree.leaves.values():
            if branch.kde is not None:
                branch.kde *= self.gamma_rec

    def _fit(self, reports, weights, strength, loo_strengths=None):
        """Refit one historical partition. Each KDE score excludes its own report."""
        likelihoods = self.grid.templates[:, reports].T
        components = self.grid.templates
        prior = self.closed_prior
        counts = None
        if loo_strengths is not None:
            rows = weights[:, None] * self.kernel[reports]
            counts = rows.sum(axis=0)
            loo = self._spatial(np.maximum(counts - rows, 0), loo_strengths[:, None])
            likelihoods = np.column_stack((likelihoods, loo[np.arange(len(reports)), reports]))
            components = np.vstack((components, self._spatial(counts, strength)))
            prior = self.open_prior
        pi, loss = _mixture_fit(likelihoods, weights, prior, strength)
        mdl = loss + self.c_node + self.c_kde * (counts is not None)
        return _Fit(Leaf(pi, counts), mdl, pi @ components)

    def refactor_tree(self, t):
        """Compare the incumbent and counterfactuals on the same public prefix.

        Within a partition both MDL and context-averaged symmetric KL are
        additive over leaves. This permits exact independent activation choices
        without enumerating all subsets of KDE leaves.
        """
        if not self.refactor and t != self.period:
            return False
        if not self.archive or (self.checks and t - self.checks[-1] < self.cooldown):
            return False
        self.checks.append(t)
        times, contexts, reports = zip(*self.archive)
        z = np.asarray(contexts)
        reports = np.asarray(reports)
        weights = self.gamma_rec ** (t - np.asarray(times))
        total = weights.sum()
        strength = self.lambda_prior(t)
        loo_strengths = self._loo_strengths(t, reports)
        # Identical first search for both locked and refactorable trees.
        allow_local = self.refactor and t > self.period
        old = self.tree
        masks = {(): np.ones(len(reports), dtype=bool)}
        fits = {}
        choices = {}

        def mask(path):
            if path not in masks:
                f, bit = path[-1]
                masks[path] = mask(path[:-1]) & (z[:, f] == bit)
            return masks[path]

        def count(path):
            return weights[mask(path)].sum()

        def fit(path, local):
            key = (path, local)
            if key not in fits:
                idx = mask(path)
                loo = loo_strengths[idx] if local else None
                fits[key] = self._fit(reports[idx], weights[idx], strength, loo)
            return fits[key]

        incumbent = {path: fit(path, leaf.kde is not None) for path, leaf in old.leaves.items()}
        old_mdl = sum(item.mdl for item in incumbent.values())

        def choose(path):
            if path not in choices:
                overlap = [(item, weights[mask(path) & mask(prev)].sum() / total)
                           for prev, item in incumbent.items()]
                best = float("inf")
                for local in (False, True) if allow_local else (False,):
                    item = fit(path, local)
                    divergence = sum(mass * _symmetric_kl(item.prediction, prev.prediction)
                                     for prev, mass in overlap if mass and prev is not item)
                    objective = item.mdl + self.kappa_mig * divergence
                    if objective < best:
                        best = objective
                        choices[path] = (item, divergence)
            return choices[path]

        best = old_mdl
        winner = None
        for root, children, paths in _partitions(self.features, count):
            selected = [choose(path) for path in paths]
            mdl = sum(item.mdl for item, _ in selected)
            divergence = int(root != old.root) + sum(d for _, d in selected)
            cost = float(self.kappa_mig * divergence)
            if mdl + cost < best:
                best = mdl + cost
                winner = root, children, paths, mdl, cost
        if winner is None:
            return False
        root, children, paths, mdl, cost = winner
        leaves = {}
        for path in paths:
            leaf = choose(path)[0].leaf
            # Carry unchanged beliefs verbatim. For a split/merge, warm-start
            # with the refitted mixture and overlapping old posterior mass.
            prev = old.leaves.get(path)
            if prev is not None and prev.pi.size == leaf.pi.size:
                leaf.pi = prev.pi.copy()
            else:
                inherited = np.zeros_like(leaf.pi)
                for prev_path, prev in old.leaves.items():
                    mass = weights[mask(path) & mask(prev_path)].sum()
                    n = min(len(inherited), len(prev.pi))
                    inherited[:n] += mass * prev.pi[:n]
                leaf.pi = 0.75 * leaf.pi + 0.25 * inherited / inherited.sum()
            leaves[path] = leaf
        self.tree = HypothesisTree(root, children, leaves)
        self.events.append({
            "step": t, "old_root": old.root, "new_root": root,
            "mdl_gain": old_mdl - mdl, "migration_cost": cost,
            "old_mdl": old_mdl, "new_mdl": mdl,
            "new_open_world_leaves": sum(v.kde is not None for v in leaves.values()),
        })
        return True
