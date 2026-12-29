"""Shared executable hypotheses, bounded trajectory fits and joint design utility."""

from dataclasses import dataclass
from functools import lru_cache
from math import log, pi

import numpy as np
from scipy.optimize import least_squares
from scipy.special import k1, logsumexp

from .simulator import TIMES, integrate_batch

DRAWS = 64
SEEDS = ("inv_r", "inv_r2")
PROPOSALS = {
    4: ("yukawa_k1", "power_law"),
    8: ("kk_image_sum", "exp_screened_inv_r2"),
    12: ("cos_mod_inv_r", "two_scale_radial"),
    16: ("cos_mod_inv_r2", "q_dependent_screen"),
}


@dataclass(frozen=True)
class Kernel:
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    starts: tuple[tuple[float, ...], tuple[float, ...]]

    @property
    def scale(self):
        return 0.5 * (np.array(self.upper) - self.lower)


_INVERSE = Kernel((0.001,), (1.5,), ((0.12,), (0.28,)))
_COSINE = Kernel((0.001, 0.2, -pi), (1.5, 4., pi),
                 ((0.62, 1.3, 0.3), (0.88, 2.1, -0.6)))
KERNELS = {
    "inv_r": _INVERSE, "inv_r2": _INVERSE,
    "yukawa_k1": Kernel((0.001, 0.3), (1.5, 8.), ((0.14, 1.3), (0.22, 4.5))),
    "power_law": Kernel((0.001, 0.3), (1.5, 3.5), ((0.14, 0.9), (0.22, 2.2))),
    "kk_image_sum": Kernel((0.001, 0.8), (1.5, 10.), ((0.2, 2.5), (0.32, 5.))),
    "exp_screened_inv_r2": Kernel((0.001, 0.3), (1.5, 10.), ((0.2, 1.4), (0.32, 6.))),
    "cos_mod_inv_r": _COSINE, "cos_mod_inv_r2": _COSINE,
    "two_scale_radial": Kernel((0.001, 0.), (1.5, 8.), ((0.13, 0.1), (0.04, 4.))),
    "q_dependent_screen": Kernel((0.001, 0.3, 0.), (1.5, 8., 8.),
                                 ((0.16, 1.3, 0.4), (0.24, 4., 2.))),
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class RolloutMeter:
    cap: float = 65_536
    used: float = 0

    def charge(self, count, duration=5.):
        cost = count * duration / 5.
        if not 0 <= cost <= self.cap - self.used:
            raise BudgetExceeded(f"Requested {cost} with {self.cap - self.used} left")
        self.used += cost


@dataclass(frozen=True, eq=False)
class Hypothesis:
    """A row per parameter-sharing group, each with its own Laplace covariance."""
    kernel: str
    sharing: str
    theta: np.ndarray
    covariance: np.ndarray
    fit_status: str = "ok"
    log_marginal: float = 0.

    def __post_init__(self):
        rows = {"pooled": 1, "split_q": 2}[self.sharing]
        p = len(KERNELS[self.kernel].lower)
        if self.theta.shape != (rows, p) or self.covariance.shape != (rows, p, p):
            raise ValueError("Expected one parameter vector and covariance per group")
        self.theta.flags.writeable = self.covariance.flags.writeable = False

    @property
    def key(self):
        return self.kernel, self.sharing

    def groups(self, designs):
        return np.array([int(self.sharing == "split_q" and d.q >= 1) for d in designs])

    def predict(self, designs, times, meter, t_start=0.):
        return _batch([(self.kernel, tuple(designs), self.theta[self.groups(designs)])],
                      times, meter, t_start)[0]


def initial(kernel, sharing):
    spec = KERNELS[kernel]
    n = 1 if sharing == "pooled" else 2
    theta = np.tile(np.mean(spec.starts, axis=0), (n, 1))
    return Hypothesis(kernel, sharing, theta, np.tile(np.diag(spec.scale**2), (n, 1, 1)))


def _force(kernel, theta, q):
    """Hoist the time-independent parts out of the 3,000 kick evaluations."""
    a, *rest = np.ascontiguousarray(theta.T)
    a = a * q
    if kernel == "inv_r":
        return lambda s, t: a / s
    if kernel == "inv_r2":
        return lambda s, t: a / (s * s)
    b = rest[0]
    if kernel == "yukawa_k1":
        scale = a / b
        return lambda s, t: scale * k1(s / b)
    if kernel == "power_law":
        return lambda s, t: a / s**b
    if kernel == "kk_image_sum":
        # Pair positive and negative images and separate the n=0 term.
        shifts = (np.arange(1, 9)[:, None] * b) ** 2

        def images(s, t):
            ss = s * s
            d = ss + shifts
            return a * (1 / ss + (2 * s) * np.sum(1 / (d * np.sqrt(d)), axis=0))

        return images
    if kernel == "exp_screened_inv_r2":
        return lambda s, t: a * np.exp(-s / b) / (s * s)
    if kernel == "two_scale_radial":
        return lambda s, t: (a / s) * (1 + b / s)
    c = rest[1]
    if kernel == "cos_mod_inv_r":
        return lambda s, t: a * np.cos(b * t + c) / s
    if kernel == "cos_mod_inv_r2":
        return lambda s, t: a * np.cos(b * t + c) / (s * s)
    if kernel == "q_dependent_screen":
        length = b + c * (q > 1)
        return lambda s, t: a * np.exp(-s / length) / s
    raise KeyError(kernel)


@lru_cache(maxsize=1024)
def _integrate(parts, times, t_start):
    """One vectorized integration for heterogeneous parameter/design pairs."""
    designs, slices = [], []
    for name, points, raw in parts:
        sl = slice(len(designs), len(designs) + len(points))
        designs.extend(points)
        theta = np.frombuffer(raw).reshape(len(points), -1)
        q = np.array([d.q for d in points])
        slices.append((sl, _force(name, theta, q)))
    if isinstance(t_start, tuple):
        t_start = np.asarray(t_start)

    scalar_time = np.isscalar(t_start)

    def force(s, t, q):
        out = np.empty_like(s)
        for sl, fn in slices:
            out[sl] = fn(s[sl], t if scalar_time else t[sl])
        return out

    if len(slices) == 1:
        fn = slices[0][1]
        def force(s, t, q):
            return fn(s, t)

    paths = integrate_batch(designs, force, times, t_start=t_start)
    paths.flags.writeable = False
    return paths


def _batch(requests, times, meter, t_start=0.):
    """Merge calls by kernel. Charge even on exact cross-arm memoization hits."""
    blocks = {}
    for i, (name, points, parameters) in enumerate(requests):
        blocks.setdefault(name, []).append((i, points, parameters))
    n = sum(len(points) for _, points, _ in requests)
    meter.charge(n, times[-1])
    parts, offsets = [], [None] * len(requests)
    start = 0
    for name, jobs in blocks.items():
        designs, arrays = [], []
        for i, points, parameters in jobs:
            designs.extend(points)
            arrays.append(parameters)
            offsets[i] = slice(start, start + len(points))
            start += len(points)
        parts.append((name, tuple(designs), np.concatenate(arrays, dtype=float).tobytes()))
    if not np.isscalar(t_start):
        # Callers supply one start time per requested trajectory in request order.
        reordered = np.empty(n)
        offset = 0
        for sl in offsets:
            size = sl.stop - sl.start
            reordered[sl] = t_start[offset:offset + size]
            offset += size
        t_start = tuple(reordered)
    paths = _integrate(tuple(parts), tuple(times), t_start)
    return [paths[sl] for sl in offsets]


def _perturb(theta, spec):
    """MAP plus a one-sided finite difference per coordinate, inside the box."""
    h = 1.e-5 * np.maximum(1., abs(theta))
    h = np.where(theta + h > spec.upper, -h, h)
    return np.vstack((theta, theta + np.diag(h))), h


def _jacobian(batch, h):
    y = batch.reshape(len(h) + 1, -1)
    return y[0], (y[1:] - y[0]).T / h


@dataclass
class _Fit:
    kernel: str
    indices: np.ndarray
    theta: np.ndarray
    best: float = np.inf
    damping: float = 0.01

    def update(self, batch, h, target, sigma, final):
        """One damped, box-constrained Gauss-Newton iteration for a single start."""
        y, jac = _jacobian(batch, h)
        spec = KERNELS[self.kernel]
        scale = spec.scale
        residual = np.r_[(y - target) / sigma, (self.theta - np.mean(spec.starts, axis=0)) / scale]
        matrix = np.vstack((jac / sigma, np.diag(1 / scale)))
        cost = residual @ residual
        if np.isfinite(cost) and np.isfinite(matrix).all() and cost < self.best:
            self.best, self.optimum = cost, self.theta
            self.matrix, self.residual = matrix, residual
            self.damping = max(1.e-5, self.damping / 3)
        else:
            self.damping *= 10
        if final or not np.isfinite(self.best):
            return
        # Each small bounded least-squares subproblem is independent. Its nonlinear
        # residual and Jacobian are recomputed by the next shared integration.
        damp = np.sqrt(self.damping) * np.linalg.norm(self.matrix, axis=0)
        a = np.vstack((self.matrix, np.diag(damp)))
        b = np.r_[self.residual, np.zeros(len(h))]
        x = self.optimum
        result = least_squares(lambda delta: a @ delta + b, np.zeros_like(x),
                               jac=lambda _: a, bounds=(spec.lower - x, spec.upper - x),
                               method="dogbox", max_nfev=5, x_scale="jac")
        self.theta = np.clip(x + result.x, spec.lower, spec.upper)

    def finish(self):
        p = len(self.theta)
        if not np.isfinite(self.best):
            return self.theta, np.eye(p), "fit_failed", -1.e100
        precision = self.matrix.T @ self.matrix
        eigvals = np.linalg.eigvalsh(precision)
        if eigvals[0] < 1.e-12 * eigvals[-1]:
            cov = np.diag(1 / np.maximum(np.diag(precision), 1.e-8))
        else:
            cov = np.linalg.inv(precision)
        weak = np.any(np.diag(cov) > (0.7 * KERNELS[self.kernel].scale)**2)
        # Laplace score for retrospective nomination only. No training score
        # is credited as prospective evidence.
        penalty = np.log(np.maximum(eigvals, 1.e-12)).sum() + 2 * np.log(
            KERNELS[self.kernel].scale).sum()
        return self.optimum, cov, "weak_identifiability" if weak else "ok", -0.5 * (self.best + penalty)


def _starts(key, row, previous, inherit):
    kernel, sharing = key
    defaults = KERNELS[kernel].starts
    old = previous.get(key)
    other = previous.get((kernel, "pooled" if sharing == "split_q" else "split_q"))
    if inherit and other is not None:
        # Transfer both side estimates when first collapsing a split. A new
        # split takes its parent's estimate and an independent start per side.
        if sharing == "pooled" and old is None:
            return tuple(other.theta)
        warm = other.theta[0] if sharing == "split_q" else other.theta.mean(axis=0)
        return (old.theta[row] if old else defaults[row]), warm
    if old is None:
        return defaults
    warm = old.theta[row]
    return warm, max(defaults, key=lambda x: np.linalg.norm(warm - x))


# Restricted to a single seed/world block. No latent state enters these keys.
# Even cache hits pay the complete counterfactual standalone rollout cost.
_FIT_CACHE = {}


def fit_models(keys, observations, sigma, previous, meter, *, inherit=True, steps=5):
    """Fit all eligible pooled and split groups to the complete stationary history."""
    keys = tuple(dict.fromkeys(keys))
    designs = tuple(o.design for o in observations)
    starts = np.array([o.t_start for o in observations])
    times = observations[0].times
    data = np.array([o.observed_positions for o in observations])
    high = np.array([d.q >= 1 for d in designs])
    jobs, groups = [], {}
    for key in keys:
        groups[key] = []
        for row in range(1 if key[1] == "pooled" else 2):
            idx = np.arange(len(designs)) if key[1] == "pooled" else np.flatnonzero(high == row)
            pair = [_Fit(key[0], idx, np.asarray(x, dtype=float))
                    for x in _starts(key, row, previous, inherit)]
            groups[key].append(pair)
            jobs.extend(pair)
    per_step = sum((len(job.theta) + 1) * len(job.indices) for job in jobs)
    steps = min(steps, int((meter.cap - meter.used) / (per_step * times[-1] / 5)))
    if not steps:
        return {key: previous[key] for key in keys if key in previous}
    # Pool identical optimization problems across arms. Different layouts,
    # data, start times or warm starts produce separate problems. A split side
    # only depends on observations routed to that side.
    inputs = tuple((d, t, y.tobytes()) for d, t, y in zip(designs, starts, data))
    cache_keys, missing = {}, {}
    for job in jobs:
        key = (job.kernel, tuple(job.theta), sigma, steps, tuple(times),
               tuple(inputs[i] for i in job.indices))
        cache_keys[id(job)] = key
        if key not in _FIT_CACHE:
            missing[key] = job

    # Repeated active designs have the same noiseless trajectory. Simulate it
    # once but keep every measurement (including its noise) in the likelihood.
    unique, reverse, t0, targets = [], [], [], []
    for job in missing.values():
        mapping, indices = {}, []
        for i in job.indices:
            indices.append(mapping.setdefault((designs[i], starts[i]), len(mapping)))
        unique.append(tuple(d for d, _ in mapping))
        reverse.append(np.array(indices))
        t0.extend([t for _, t in mapping] * (len(job.theta) + 1))
        targets.append(data[job.indices].ravel())
    meter.charge(steps * (per_step - len(t0)), times[-1])
    if not starts.any():
        t0 = 0.
    for iteration in range(steps if missing else 0):
        requests, diffs = [], []
        for job, ds in zip(missing.values(), unique):
            values, h = _perturb(job.theta, KERNELS[job.kernel])
            requests.append((job.kernel, ds * len(values), np.repeat(values, len(ds), axis=0)))
            diffs.append(h)
        paths = _batch(requests, times, meter, t0)
        for job, path, h, target, idx in zip(missing.values(), paths, diffs, targets, reverse):
            path = path.reshape(len(h) + 1, -1, len(times), 2)[:, idx]
            job.update(path, h, target, sigma, iteration + 1 == steps)
    for key, job in missing.items():
        _FIT_CACHE[key] = (job.best, job.finish())
    fitted = {}
    for key, pairs in groups.items():
        winners = [min((_FIT_CACHE[cache_keys[id(j)]] for j in pair), key=lambda x: x[0])[1]
                   for pair in pairs]
        theta, cov, statuses, scores = zip(*winners)
        status = max(statuses, key=("ok", "weak_identifiability", "fit_failed").index)
        fitted[key] = Hypothesis(*key, np.array(theta), np.array(cov), status, sum(scores))
    return fitted


def clear_caches():
    _integrate.cache_clear()
    _FIT_CACHE.clear()


def forecast_bank(laws, designs, meter, t_start=0.):
    """Precompute point and parameter sensitivities on the public design menu.

    A row is a Gaussian forecast with mean mu and covariance U U' + sigma^2 I.
    Only a single group is involved in any one trajectory.
    """
    requests, metadata = [], []
    for law in laws:
        group = law.groups(designs)
        for row, theta in enumerate(law.theta):
            ds = tuple(d for i, d in enumerate(designs) if group[i] == row)
            if not ds:
                continue
            values, h = _perturb(theta, KERNELS[law.kernel])
            requests.append((law.kernel, ds * len(values), np.repeat(values, len(ds), axis=0)))
            metadata.append((law, row, ds, h))
    predictions = _batch(requests, TIMES, meter, t_start)
    bank = {d: {} for d in designs}
    for (law, row, ds, h), paths in zip(metadata, predictions):
        y, jac = _jacobian(paths, h)
        factor = jac @ np.linalg.cholesky(law.covariance[row])
        for d, mu, u in zip(ds, y.reshape(len(ds), -1), factor.reshape(len(ds), -1, len(h))):
            bank[d][law.key] = mu, u
    return bank


def log_predictive(forecast, observation, sigma, clutter=False):
    """Whole-trajectory normalized predictive density via the determinant lemma."""
    mu, u = forecast
    delta = observation.ravel() - mu
    gram = u.T @ u
    proj = u.T @ delta

    def gaussian(sd):
        small = gram + sd**2 * np.eye(len(proj))
        logdet = np.linalg.slogdet(small)[1] + 2 * (len(mu) - len(proj)) * log(sd)
        quad = (delta @ delta - proj @ np.linalg.solve(small, proj)) / sd**2
        return -0.5 * (quad + logdet + len(mu) * log(2 * pi))

    main = gaussian(sigma)
    if clutter:
        return np.logaddexp(log(0.95) + main, log(0.05) + gaussian(10 * sigma))
    return main


def _canonical(posterior):
    # Split labels carry fractions of one measure. Merge before drawing so
    # permutation and cloning leave both the samples and their RNG coupling intact.
    groups = {}
    for law, mass in posterior:
        key = law.key + (law.theta.tobytes(), law.covariance.tobytes())
        groups[key] = (law, mass + groups.get(key, (None, 0.))[1])
    return [groups[k] for k in sorted(groups)]


def _sample_paths(posterior, designs, times, rng, meter, n):
    pairs = _canonical(posterior)
    mass = np.cumsum([w for _, w in pairs])
    # Stratification keeps the Monte Carlo mean stable for small mixture weights.
    ids = np.searchsorted(mass / mass[-1], (np.arange(n) + rng.random(n)) / n)
    z = rng.standard_normal((n, 2, 3))
    requests = []
    for i, (law, _) in enumerate(pairs):
        count = np.count_nonzero(ids == i)
        if not count:
            continue
        rows, p = law.theta.shape
        vals, vecs = np.linalg.eigh(law.covariance)
        root = vecs * np.sqrt(np.maximum(vals, 0.))[:, None, :]
        theta = law.theta + np.einsum("rij,nrj->nri", root, z[ids == i, :rows, :p])
        box = KERNELS[law.kernel]
        theta = np.clip(theta, box.lower, box.upper)
        params = theta[:, law.groups(designs)].reshape(-1, p)
        requests.append((law.kernel, tuple(designs) * count, params))
    paths = _batch(requests, times, meter)
    return np.concatenate(paths).reshape(n, len(designs), len(times), 2)


def predict_mean(posterior, designs, times, rng, meter):
    return _sample_paths(posterior, designs, times, rng, meter, DRAWS).mean(axis=0)


def eig(predictions, sigma, rng, clutter=False):
    """MC mutual information with the empirical joint law/parameter posterior.

    Every conditional likelihood and its mixture denominator use the same
    20-dimensional response. Common measurement noise couples design comparisons.
    """
    from scipy.spatial.distance import cdist

    n, m = predictions.shape[:2]
    noise = rng.standard_normal((n, predictions[0, 0].size))
    # Reserve the same random numbers in every arm, including ordinary Bayes.
    contaminated = rng.random((n, 1)) < 0.05
    if clutter:
        noise *= np.where(contaminated, 10., 1.)
    result = np.zeros(m)
    for j in range(m):
        paths = predictions[:, j].reshape(n, -1) / sigma
        if (paths == paths[0]).all():
            continue
        # The common Gaussian normalizer cancels in the log ratio.
        scores = -0.5 * cdist(paths + noise, paths, "sqeuclidean")
        if clutter:
            scores = np.logaddexp(log(0.95) + scores,
                                  log(0.05) - paths.shape[1] * log(10.) + scores / 100.)
        gain = scores.diagonal() - logsumexp(scores, axis=1) + log(n)
        result[j] = max(0., gain.mean())
    return result


def acquisition(posterior, designs, sigma, rng, meter, *, clutter=False):
    paths = _sample_paths(posterior, designs, TIMES, rng, meter, DRAWS)
    return eig(paths, sigma, rng, clutter)
