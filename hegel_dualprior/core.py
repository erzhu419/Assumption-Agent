"""Shared evidence, feasibility accounting and action regularization."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ReverseFeasibility:
    hard_feasible: bool
    cut_reason: str
    cut_cost: float
    support: np.ndarray | None = None

    def __post_init__(self):
        if not math.isfinite(self.cut_cost) or self.cut_cost < 0:
            raise ValueError("A reverse check must have finite nonnegative cost")
        if not self.hard_feasible and not self.cut_reason:
            raise ValueError("A hard exclusion requires a reason")


def _prior_vector(prior):
    h = np.array(prior, dtype=float, copy=True)
    if h.ndim != 1 or not h.size or not np.isfinite(h).all() or h.min() <= 0:
        raise ValueError("Expected a vector of strictly positive finite prior masses")
    return h


def _base_vector(h, base_prior, mode, parts=None, fraction=None):
    """Return one persistent mass per canonical hypothesis."""
    if base_prior is None:
        return np.ones_like(h)
    base = _prior_vector(base_prior)
    if parts is not None and base.shape == fraction.shape:
        canonical = np.empty_like(h)
        for group, indices in enumerate(parts):
            values, shares = base[indices], fraction[indices]
            total = math.fsum(values)
            if np.allclose(values, total * shares, rtol=1e-12, atol=0.0):
                canonical[group] = total
            elif np.all(values == values[0]):
                canonical[group] = values[0]
            else:
                raise ValueError("Clone base masses must share a value or follow prior fractions")
        base = canonical
    if base.shape != h.shape:
        raise ValueError("Expected a base mass per hypothesis or per clone")
    return np.ones_like(h) if mode == "no_prior" else base


def _normalize_logits(logits):
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


class ContradictionMonitor:
    """One score per canonical hypothesis, even when it has several clones.

    Repeated canonical_ids denote the same hypothesis. Their dogma masses
    add to h. Clones share all observations and split the canonical posterior
    in their original proportions, independently of the current alpha.

    Supply base_prior once per canonical ID in first-occurrence order, or
    split it in the same proportions as the dogma masses. Equal base entries
    with unequal shares denote a shared mass. For equal shares, equal entries
    are always summed, so use the canonical vector for undivided masses.
    The base term survives unloading and is disabled only in no_prior.

    The original contradiction mode compares the prior-weighted mean loss
    to the best active loss. In contradiction_group_best, the reference is
    the lowest loss among active hypotheses whose canonical dogma mass
    exceeds h_thresh. With no such hypothesis there is no comparison and
    alpha stays unchanged. contradiction_t records the excess over delta_0.
    """

    def __init__(
        self, prior, *, base_prior=None, prior_mode="contradiction", alpha_0=1.0, gamma=0.9,
        delta_0=0.5, kappa_c=1.0, surprise_threshold=np.inf, surprise_window=3,
        canonical_ids=None, h_thresh=1.0,
    ):
        if prior_mode not in {"no_prior", "mdl_only", "fixed", "time_decay", "contradiction",
                              "contradiction_group_best"}:
            raise ValueError(f"Unknown prior mode {prior_mode!r}")
        if any(x < 0 or not math.isfinite(x)
               for x in (alpha_0, delta_0, kappa_c, gamma, h_thresh)):
            raise ValueError("Prior parameters must be finite and nonnegative")
        if gamma > 1 or surprise_window < 1:
            raise ValueError("Require gamma <= 1 and a positive window size")
        self.prior_mode = prior_mode
        self.alpha_t = 0.0 if prior_mode in ("no_prior", "mdl_only") else float(alpha_0)
        self.h_thresh = h_thresh
        self.contradiction_t = 0.0
        self.gamma, self.delta_0, self.kappa_c = gamma, delta_0, kappa_c
        self.surprise_threshold = surprise_threshold
        self._window = deque(maxlen=surprise_window)
        self.alarm = False

        h = _prior_vector(prior)
        self._index = self._fraction = None
        parts = None
        if canonical_ids is not None:
            groups = {}
            index = np.array([groups.setdefault(key, len(groups)) for key in canonical_ids])
            if index.shape != h.shape:
                raise ValueError("Each prior entry needs a canonical ID")
            if len(groups) < h.size:
                # Avoid sequential rounding crossing a strict anchor threshold.
                parts = [[] for _ in groups]
                for i, group in enumerate(index):
                    parts[group].append(i)
                mass = np.array([math.fsum(h[indices]) for indices in parts])
                self._first = np.array([indices[0] for indices in parts])
                self._index, self._fraction = index, h / mass[index]
                h = mass
        self._h = h
        self._h_base = _base_vector(h, base_prior, prior_mode, parts, self._fraction)
        self.log_prior = np.log(h)
        self.log_base_prior = np.log(self._h_base)
        self.cum_score = np.zeros_like(h)

    def extend(self, prior, base_prior=None):
        """Append new canonical hypotheses, starting their evidence at zero."""
        h = _prior_vector(prior)
        base = _base_vector(h, base_prior, self.prior_mode)
        if self._index is not None:
            new = np.arange(h.size)
            self._first = np.r_[self._first, self._index.size + new]
            self._index = np.r_[self._index, self._h.size + new]
            self._fraction = np.r_[self._fraction, np.ones_like(h)]
        self._h = np.r_[self._h, h]
        self._h_base = np.r_[self._h_base, base]
        self.log_prior = np.log(self._h)
        self.log_base_prior = np.log(self._h_base)
        self.cum_score = np.r_[self.cum_score, np.zeros_like(h)]
        self._window.clear()
        self.alarm = False

    def _canonical(self, values, dtype=float):
        values = np.asarray(values, dtype=dtype)
        if self._index is None:
            if values.shape != self._h.shape:
                raise ValueError("Expected one entry per hypothesis")
            return values
        if values.shape != self._index.shape:
            raise ValueError("Expected one entry per clone")
        unique = values[self._first]
        if not np.array_equal(values, unique[self._index], equal_nan=True):
            raise ValueError("Clones must share evidence, loss and activity")
        return unique

    def _selection(self, active):
        if active is None:
            return slice(None)
        mask = self._canonical(active, bool)
        if not mask.any():
            raise ValueError("At least one hypothesis must be active")
        return mask

    def _posterior(self, selected):
        # Each prior enters once. Only the dogma term changes with alpha.
        scores = self.cum_score + self.log_base_prior + self.alpha_t * self.log_prior
        if not isinstance(selected, slice):
            scores[~selected] = -np.inf
        q = _normalize_logits(scores)
        return q if self._index is None else q[self._index] * self._fraction

    def posterior(self, active=None):
        """Normalize over the requested active set, defaulting to all models."""
        return self._posterior(self._selection(active))

    def update(self, losses, *, log_evidence=None, active=None):
        """Add evidence increments and update alpha on this round's active set.

        By default log evidence is negative loss. The optional separate
        increments allow a noise-normalized loss for the contradiction test.
        """
        selected = self._selection(active)
        loss = self._canonical(losses)[selected]
        if not np.isfinite(loss).all() or loss.min() < 0:
            raise ValueError("Active losses must be finite and nonnegative")
        increment = -loss if log_evidence is None else self._canonical(log_evidence)[selected]
        if not np.isfinite(increment).all():
            raise ValueError("Active log evidence must be finite")
        self.cum_score[selected] += increment
        if self.prior_mode in ("contradiction", "contradiction_group_best"):
            h = self._h[selected]
            best = loss.min()
            if self.prior_mode == "contradiction_group_best":
                anchors = h > self.h_thresh
                reference = loss[anchors].min() if anchors.any() else best
            else:
                reference = h @ loss / h.sum()
            self.contradiction_t = max(0.0, float(reference - best) - self.delta_0)
            self.alpha_t *= math.exp(-self.kappa_c * self.contradiction_t)
        elif self.prior_mode == "time_decay":
            self.alpha_t *= self.gamma

        if math.isfinite(self.surprise_threshold):
            row = np.full_like(self._h, np.inf)
            row[selected] = loss
            self._window.append(row)
            if len(self._window) == self._window.maxlen:
                best = np.mean(self._window, axis=0).min()
                self.alarm = bool(best > self.surprise_threshold)
        return self._posterior(selected)


def _action_vector(policy):
    p = np.asarray(policy, dtype=float)
    if (p.ndim != 1 or not p.size or not np.isfinite(p).all()
            or p.min() < 0 or p.max() <= 0):
        raise ValueError("Expected a nonnegative, nonempty action distribution")
    return p


def smooth_policy(target, previous=None, *, policy_kl_beta=0.0, policy_entropy_tau=0.0):
    """Mix target and previous action policies geometrically, then temper.

    The exponent is 1 / (1 + tau). A tiny floor on the previous action
    probability allows newly reachable actions after a support change.
    """
    beta, tau = policy_kl_beta, policy_entropy_tau
    if not 0 <= beta <= 1 or tau < 0 or not math.isfinite(tau):
        raise ValueError("Require beta in [0, 1] and finite nonnegative tau")
    target = _action_vector(target)
    if beta == tau == 0:
        return target
    previous = target if previous is None else _action_vector(previous)
    if previous.shape != target.shape:
        raise ValueError("Action distributions must have the same shape")
    with np.errstate(divide="ignore"):
        logits = np.log(previous) if beta == 1 else (1 - beta) * np.log(target)
    if 0 < beta < 1:
        logits += beta * np.log(np.maximum(previous, np.finfo(float).tiny))
    return _normalize_logits(logits / (1 + tau))


class DualPriorEngine:
    """Coordinate reverse checks, canonical inference and action selection."""

    def __init__(self, prior, **monitor_options):
        self.monitor = ContradictionMonitor(prior, **monitor_options)
        self.cuts = 0
        self.cut_cost = 0.0

    def reverse(self, check: ReverseFeasibility) -> ReverseFeasibility:
        self.cut_cost += check.cut_cost
        self.cuts += int(not check.hard_feasible)
        return check

    def reverse_mask(self, feasible, cut_reason, cut_cost):
        """Account for a batch of common-reason checks with one total cost."""
        mask = np.asarray(feasible, dtype=bool)
        excluded = mask.size - np.count_nonzero(mask)
        batch = ReverseFeasibility(excluded == 0, cut_reason, cut_cost, mask)
        self.cuts += excluded
        self.cut_cost += batch.cut_cost
        return mask

    def update(self, losses, *, log_evidence=None, active=None):
        return self.monitor.update(losses, log_evidence=log_evidence, active=active)

    def posterior(self, active=None):
        return self.monitor.posterior(active)

    def extend(self, prior, base_prior=None):
        self.monitor.extend(prior, base_prior=base_prior)

    policy = staticmethod(smooth_policy)
