"""Online mixture filtering and retrospective selection of shallow context trees."""

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from math import log

import numpy as np

from .env import GridSpec, PublicObservation


def geist_update(pi_prev, q, pi_prior, base_measure, lambda_kl, lambda_prior, tau):
    """Maximize expected score minus KL penalties to the three references."""
    scale = lambda_kl + lambda_prior + tau
    if min(lambda_kl, lambda_prior, tau) < 0 or not 0 < scale < float("inf"):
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
        if tau:
            log_base += (tau / scale) * np.log(base_measure)
        scores = np.where(np.isfinite(log_base), scores, -np.inf)
        peak = scores.max()
        if not np.isfinite(peak):
            raise ValueError("A finite score on the common support is required")
        # Center first so large common shifts in q leave the prior terms intact.
        logits = (scores - peak) / scale + log_base
        weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def geist_update_counting_legacy(pi_prev, q, pi_prior, lambda_kl, lambda_prior, tau):
    """Regression reference for the old entropy bonus on labeled copies."""
    return geist_update(pi_prev, q, pi_prior, np.ones_like(q), lambda_kl, lambda_prior, tau)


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
    base_measure: np.ndarray = field(init=False)
    log_evidence: np.ndarray | None = None

    def __post_init__(self):
        # A leaf contains only distinct canonical hypotheses. Context splits
        # partition the routing probability, preserving each conditional base.
        self.base_measure = np.full(self.pi.size, 1 / self.pi.size)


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


def _mixture_fit(likelihoods, weights, initial, strength):
    """Weighted EM for a batch of training folds and context paths.

    The last two likelihood axes index reports and components. Zero-weight
    rows never contribute, and an empty branch retains its initialization.
    """
    pi = np.broadcast_to(initial, weights.shape[:-1] + initial.shape)
    pseudo = strength * initial
    for _ in range(8):
        marginal = (likelihoods @ pi[..., None])[..., 0]
        counts = ((weights / marginal)[..., None, :] @ likelihoods)[..., 0, :]
        pi = pi * counts + pseudo
        total = pi.sum(axis=-1, keepdims=True)
        pi = np.divide(pi, total, out=np.broadcast_to(initial, pi.shape).copy(), where=total > 0)
    return pi


@lru_cache(maxsize=8)
def _template_scores(grid):
    scores = np.empty_like(grid.templates)
    for i, p in enumerate(grid.templates):
        support = high_mass_support(p)
        delta = grid.xy[:, None, :] - grid.xy[support]
        distance = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta).min(axis=1))
        scores[i] = branch_score(p, distance)
    scores.flags.writeable = False
    return scores


def _symmetric_kl(p, q):
    # Both distributions share the public obstacle mask.
    log_ratio = np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300))
    return 0.5 * float((p - q) @ log_ratio)


class RRHT:
    """Shared filtering, structural validation and migration for the tree controls."""

    gamma_rec = 0.97
    ema_decay = 0.8
    eta_disc = 1.0
    default_tau = 0.22
    default_lambda_kl = 2.5
    period = 10
    cooldown = 3
    alarm_threshold = 6.0
    # One feature choice among four per extra leaf, in natural log units.
    c_node = log(4)
    c_kde = 2.4
    kappa_mig = 0.35
    alpha_birth = 0.25
    L_max = 9.0

    def __init__(self, *, lambda_kl=default_lambda_kl, lambda_0=0.9, tau=default_tau,
                 fixed_prior=False, frozen_topology=False, open_kde=True, ordinary_bayes=False):
        self.lambda_kl = lambda_kl
        self.lambda_0 = lambda_0
        self.tau = tau
        self.fixed_prior = fixed_prior
        self.frozen_topology = frozen_topology
        self.open_kde = open_kde
        self.ordinary_bayes = ordinary_bayes

    def reset(self, grid_spec: GridSpec, agent_seed: int):
        self.grid = grid_spec
        self.kernel = grid_spec.kernel(1.35)
        self.archive = []
        self.events = []
        self.checks = []
        self.surprises = deque(maxlen=4)
        self.contradiction = 0.0
        # Seeded ordering avoids favoring a particular feature in an early tie.
        self.features = np.random.default_rng(agent_seed).permutation(4).tolist()
        # Common initialization even when the prior coefficient is zero.
        self.open_prior = grid_spec.pi_human
        self.closed_prior = self.open_prior[:3] / self.open_prior[:3].sum()
        self.tree = HypothesisTree(None, NO_CHILDREN, {(): Leaf(self.closed_prior.copy())})
        self.spatial_prior = grid_spec.spatial_prior if self.lambda_0 else grid_spec.uniform
        human_mix = self.closed_prior @ grid_spec.templates * self.spatial_prior
        human_mix /= human_mix.sum()
        self.excess = np.maximum(-np.log(np.maximum(human_mix, 1e-12)) - 6.0, 0)
        self.closed_scores = _template_scores(grid_spec)

    def lambda_prior(self, t):
        if self.fixed_prior:
            return self.lambda_0
        return prior_strength(t, self.contradiction, self.lambda_0)

    def _spatial(self, counts, strength):
        """KL barycenter of smoothed empirical density and soft spatial prior.

        A small uniform pseudo-count keeps even an empty training fold defined.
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
        if t < self.period or (self.frozen_topology and not self.open_kde):
            return False
        # Reserve the periodic check if it is less than a cooldown away.
        return t % self.period == 0 or (
            self.checks and t - self.checks[-1] >= self.cooldown
            and self.period - t % self.period >= self.cooldown
            and sum(self.surprises) > self.alarm_threshold * self.surprises.maxlen
        )

    def _densities(self, leaf, t):
        if leaf.kde is None:
            return self.grid.templates
        local = self._spatial(leaf.kde, self.lambda_prior(t))
        return np.vstack((self.grid.templates, local))

    def act(self, t, z_t):
        if self._due(t):
            self.refactor_tree(t)
        leaf = self.tree.route(z_t)
        components = self._densities(leaf, t)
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
        if self.ordinary_bayes:
            # Accumulate the actual pre-report log likelihood at unit weight.
            # Keep the log state even if a displayed posterior underflows.
            if leaf.log_evidence is None:
                with np.errstate(divide="ignore"):
                    leaf.log_evidence = np.log(leaf.pi)
            leaf.log_evidence += np.log(self._components[:, o])
            posterior = np.exp(leaf.log_evidence - leaf.log_evidence.max())
            leaf.pi = posterior / posterior.sum()
        else:
            prior = self.closed_prior
            q = self.closed_scores[:, o]
            if leaf.kde is not None:
                p = self._components[-1]
                distance = distance_to_support(self.grid, o, high_mass_support(p))
                q = np.append(q, branch_score(p[o], distance))
                prior = self.open_prior
            leaf.pi = geist_update(leaf.pi, q, prior, leaf.base_measure, self.lambda_kl,
                                   self.lambda_prior(t), self.tau)
        if leaf.kde is not None:
            leaf.kde += self.kernel[o]
        for branch in self.tree.leaves.values():
            if branch.kde is not None:
                branch.kde *= self.gamma_rec

    def _fit(self, reports, weights, strength, local):
        """Fit on the nonzero training weights only, batched over folds and paths."""
        likelihoods = self.grid.templates[:, reports].T
        counts = None
        initial = self.closed_prior
        if local:
            counts = np.einsum("...n,nc->...c", weights, self.kernel[reports])
            density = self._spatial(counts, strength)
            values = np.empty(weights.shape + (4,))
            values[..., :3] = likelihoods
            values[..., 3] = density[..., reports]
            likelihoods = values
            initial = self.open_prior
        pi = _mixture_fit(likelihoods, weights, initial, strength)
        return pi, counts, (likelihoods @ pi[..., None])[..., 0]

    def _loss(self, probability):
        return -np.log(np.maximum(probability, np.exp(-self.L_max)))

    def _validation_losses(self, t, reports, path_weights, allow_local, omit=None):
        """Out-of-fold loss for each path, library and report in the observed prefix.

        Rotate two-row blocks through three folds to represent recent shifts in
        each one. Tiny closed checks use exact leave-one-out. Each fold omits
        its validation rows from the kernel, EM and contradiction EMA together.
        """
        n = len(reports)
        fold = np.arange(n) if n < 12 else np.arange(n) // 2 % 3
        train = fold != np.arange(fold.max() + 1)[:, None]
        if omit is not None:
            train[:, omit] = False
            path_weights = path_weights.copy()
            path_weights[:, omit] = 0
        if self.fixed_prior or not self.lambda_0:
            strength = self.lambda_0
        else:
            # Count only later *training* observations for the EMA exponent.
            powers = np.cumsum(train[:, ::-1], axis=1)[:, ::-1] - train
            ema = (1 - self.ema_decay) * ((train * self.ema_decay**powers) @ self.excess[reports])
            strength = prior_strength(t, ema, self.lambda_0)[:, None, None]
        weights = train[:, None, :] * path_weights
        losses = []
        for local in range(1 + allow_local):
            _, _, predictions = self._fit(reports, weights, strength, local)
            held_out = predictions[fold, :, np.arange(n)].T
            losses.append(path_weights * self._loss(held_out))
        return np.stack(losses, axis=1)

    def _transport(self, previous, fitted, same_context):
        """Move one source posterior to the destination library before blending."""
        local = fitted.size == 4
        existing = previous.pi[3] if previous.kde is not None else 0.0
        # Repartitioning an active KDE carries its conditional mass verbatim.
        # Dropping it transfers its entire share to the three canonical models.
        removed = 0.0 if local else existing
        birth = min(self.alpha_birth, fitted[3]) if local and previous.kde is None else 0.0
        kde_mass = existing - removed + birth
        closed = (previous.pi[:3] + removed * self.closed_prior) * (1 - birth)
        error = abs(closed.sum() + kde_mass - previous.pi.sum())
        if not same_context:
            # Only re-fit the relative proportions of surviving templates.
            total = fitted[:3].sum()
            ratios = fitted[:3] / total if total else self.closed_prior
            closed = 0.25 * closed + 0.75 * (1 - kde_mass) * ratios
        pi = np.append(closed, kde_mass) if local else closed
        return pi, birth, removed, error

    def _proposal(self, t, root, children, libraries, mask, reports, weights):
        """Build the exact deployable state without mutating the incumbent."""
        leaves = {}
        max_birth = max_error = removed_mass = 0.0
        strength = self.lambda_prior(t)
        for path, local in libraries.items():
            old = self.tree.leaves.get(path)
            if old is not None and (old.kde is not None) == local:
                leaves[path] = old
                continue
            w = weights * mask(path)
            fitted, counts, _ = self._fit(reports, w, strength, local)
            if local:
                density = self._spatial(counts, strength)
                # A copy of an existing hypothesis is not a new component.
                if np.any(np.all(np.isclose(self.grid.templates, density, rtol=1e-12,
                                            atol=1e-15), axis=1)):
                    return None
            pi = np.zeros_like(fitted)
            birth = 0.0
            mass = w.sum()
            for source, previous in self.tree.leaves.items():
                overlap = w[mask(source)].sum()
                fraction = overlap / mass
                if not fraction:
                    continue
                moved, added, removed, error = self._transport(previous, fitted, old is not None)
                pi += fraction * moved
                birth += fraction * added
                removed_mass += (overlap / weights.sum()) * removed
                max_error = max(max_error, error)
            max_birth = max(max_birth, birth)
            max_error = max(max_error, abs(pi.sum() - 1))
            leaves[path] = Leaf(pi, counts)
            if old is not None and old.log_evidence is not None and local:
                # A Bayes library extension scales all surviving masses equally.
                # Their log odds can still be finite when displayed pi is zero.
                logs = old.log_evidence - np.logaddexp.reduce(old.log_evidence)
                leaves[path].log_evidence = np.append(logs + np.log1p(-birth), log(birth))
        if max_error >= 1e-12 or max_birth > self.alpha_birth + 1e-12:
            raise ArithmeticError("Non-conserving belief migration")
        return HypothesisTree(root, children, leaves), {
            "max_birth_mass": float(max_birth), "removed_mass_redistributed": float(removed_mass),
            "mass_transported_error": float(max_error),
        }

    def _deployment_gate(self, t, proposed, mask, reports, weights):
        """A veto on the actual states, separate from out-of-fold selection.

        No fitting here. Score the two predictive distributions that act()
        would use right now, with the exact same archive and complexity costs.
        """
        def evaluate(tree):
            predictions = {}
            losses = np.empty_like(weights)
            penalty = 0.0
            for path, leaf in tree.leaves.items():
                p = leaf.pi @ self._densities(leaf, t)
                predictions[path] = p
                idx = mask(path)
                losses[idx] = self._loss(p[reports[idx]])
                penalty += self.c_node + self.c_kde * (leaf.kde is not None)
            return predictions, losses, float(weights @ losses) + penalty

        before, old_losses, old_mdl = evaluate(self.tree)
        after, new_losses, new_mdl = evaluate(proposed)
        # A refitted kernel can put mass back on its own extreme report. Require
        # the deployed improvement to survive removal of that single benefit.
        extreme = old_losses >= self.L_max
        outlier_gain = (weights * (old_losses - new_losses))[extreme].max(initial=0.0)
        divergence = int(proposed.root != self.tree.root)
        for source, p in before.items():
            for target, q in after.items():
                overlap = weights[mask(source) & mask(target)].sum()
                if overlap:
                    divergence += overlap / weights.sum() * _symmetric_kl(p, q)
        cost = float(self.kappa_mig * divergence)
        return {"old_loss": float(weights @ old_losses), "new_loss": float(weights @ new_losses),
                "migration_cost": cost, "outlier_gain": float(outlier_gain),
                "old_mdl": old_mdl, "new_mdl": new_mdl, "mdl_gain": old_mdl - new_mdl}

    def refactor_tree(self, t):
        """Select one challenger by validation, then veto any deployment reversal."""
        locked = self.frozen_topology and t != self.period
        if (not self.archive or (locked and not self.open_kde)
                or (self.checks and t - self.checks[-1] < self.cooldown)):
            return False
        self.checks.append(t)
        times, contexts, reports = zip(*self.archive)
        z, reports = np.asarray(contexts), np.asarray(reports)
        weights = self.gamma_rec ** (t - np.asarray(times))
        allow_local = self.open_kde and t > self.period and len(reports) >= 12
        old = self.tree
        masks = {(): np.ones(len(reports), dtype=bool)}

        def mask(path):
            if path not in masks:
                f, bit = path[-1]
                masks[path] = mask(path[:-1]) & (z[:, f] == bit)
            return masks[path]

        if locked:
            partitions = [(old.root, old.children, tuple(old.leaves))]
        else:
            partitions = list(_partitions(self.features, lambda p: weights[mask(p)].sum()))
        # Share a single batched fit across all uses of each path.
        paths = dict.fromkeys(path for _, _, group in partitions for path in group)
        paths.update(dict.fromkeys(old.leaves))
        index = {path: i for i, path in enumerate(paths)}
        path_weights = weights * np.array([mask(path) for path in paths])
        losses = self._validation_losses(t, reports, path_weights, allow_local)
        mdl = losses.sum(axis=-1) + self.c_node
        if allow_local:
            mdl[:, 1] += self.c_kde
        current = [(index[path], int(leaf.kde is not None)) for path, leaf in old.leaves.items()]
        old_cv = sum(mdl[i, j] for i, j in current)
        best = old_cv
        winner = None
        choices = mdl.argmin(axis=1)
        minima = mdl.min(axis=1)
        for root, children, group in partitions:
            score = sum(minima[index[path]] for path in group)
            if score < best:
                best = score
                winner = root, children, group
        if winner is None:
            return False
        root, children, group = winner
        libraries = {path: bool(choices[index[path]]) for path in group}
        selected = [(index[path], int(local)) for path, local in libraries.items()]
        # Require improvement even without the largest single validation win.
        before = sum(losses[i, j] for i, j in current)
        gains = before - sum(losses[i, j] for i, j in selected)
        robust_gain = old_cv - best - max(0.0, gains.max())
        # A clipped report can also distort EM or the prior in *other* folds.
        # Refit without the highest-weight saturated row, preserving fold IDs.
        saturated = np.flatnonzero(before >= weights * self.L_max)
        if robust_gain > 0 and saturated.size:
            trimmed = self._validation_losses(t, reports, path_weights, allow_local, saturated[-1])
            penalty = old_cv - best - gains.sum()
            trimmed_gain = (sum(trimmed[i, j].sum() for i, j in current)
                            - sum(trimmed[i, j].sum() for i, j in selected) + penalty)
            robust_gain = min(robust_gain, trimmed_gain)
        if robust_gain <= 0:
            return False
        proposal = self._proposal(t, root, children, libraries, mask, reports, weights)
        if proposal is None:
            return False
        proposed, transport = proposal
        gate = self._deployment_gate(t, proposed, mask, reports, weights)
        if min(robust_gain, gate["mdl_gain"] - gate["outlier_gain"]) <= gate["migration_cost"]:
            return False
        self.tree = proposed
        self.events.append({
            "step": t, "old_root": old.root, "new_root": root,
            "old_cv_mdl": float(old_cv), "new_cv_mdl": float(best),
            "robust_cv_gain": float(robust_gain),
            "new_open_world_leaves": sum(libraries.values()),
            **transport, **gate,
        })
        return True
