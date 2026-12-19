"""Only the public model, workload and released readings enter these policies.

The common receding-horizon solver optimizes the current scored action and a
Bayesian response at the next opportunity. Three-node Gaussian quadrature
integrates each possible state's release, including the joint two-read macro.
The gate prices the option of a subsequent eligible probe under that same
operating policy. Future level drift is held at the current filtered estimate
over the two decisions. This is a finite-lookahead approximation.

R (Trigger-Only) buys the shared diagnostic on every eligible opportunity.
G uses the same residual and uncertainty alarms, then checks prospective value.
G_no_renewal buys once at initialization and retains G's passive Bayesian
filter and scored dual-control actions throughout the episode.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .protocol import ARMS, BATCH_SIZES, FAULT_PRIOR, CalibratedModel, Task, validate_command


FORCED = ("ProbeNow", "DeferNow")
BENCHMARKS = ("Always-Probe", "Never-Probe")
MICRO_MOVES = (0.0, -1.0, 1.0, -2.0, 2.0, -5.0, 5.0)
_NODES = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
_WEIGHTS = np.array([1.0, 4.0, 1.0]) / 6.0
# Alarm if even the most probable state has at most 60% support.
UNCERTAINTY = 0.40


def validate_batch_sizes(batch_sizes):
    sizes = tuple(Task(k).k for k in batch_sizes)
    if len(sizes) < 2 or any(a >= b for a, b in zip(sizes, sizes[1:])):
        raise ValueError("Use at least two strictly increasing batch sizes")
    return sizes


def forced_workload(k: int, total_deliveries: int = 16) -> tuple[Task, ...]:
    """Return the work remaining after the proxy's one scored aligned check."""
    batch = Task(k)
    if type(total_deliveries) is not int or total_deliveries <= k:
        raise ValueError("The aligned check and committed batch must fit in the workload")
    return (batch,) + (Task(1),) * (total_deliveries - 1 - k)


def forced_crossover(execute: Callable[[int, str], float], rng: np.random.Generator,
                     batch_sizes=BATCH_SIZES) -> np.ndarray:
    """Randomize K and paired order, returning effects in ascending K order.

    Each call starts with the same assigned aligned check. Its observations
    can differ when the evaluator uses independent execution noise.
    """
    sizes = validate_batch_sizes(batch_sizes)
    effects = np.empty(len(sizes))
    for i in rng.permutation(len(sizes)):
        k = sizes[i]
        scores = {arm: execute(k, arm) for arm in rng.permutation(FORCED).tolist()}
        effects[i] = scores["DeferNow"] - scores["ProbeNow"]
    return effects


def optimize_period(evaluate: Callable[[int, int], float]) -> tuple[int, int]:
    """Minimize mean training score with a fixed search and deterministic ties.

    The evaluator supplies independent, repeated training episodes on the same
    schedules across candidates. The eight-request design has no other
    distinct periodic probe schedules. (9, 8) never acquires.
    """
    candidates = [(p, j) for p in range(1, 9) for j in range(p)] + [(9, 8)]
    scores = [evaluate(*pair) for pair in candidates]
    if not np.isfinite(scores).all():
        raise ValueError("Periodic training requires finite complete scores")
    return candidates[int(np.argmin(scores))]


def _normalize(weights):
    # A zero-prior state's synthetic nodes may have no density under the
    # supported mixture. Their integration weight is also exactly zero.
    mass = weights.sum(axis=-1, keepdims=True)
    return np.divide(weights, mass, out=np.zeros_like(weights), where=mass > 0)


def _quadrature(means, sd):
    """Return observation nodes, state-conditional likelihoods and weights.

    means has shape (actions, channels, states). For planning, forecast the
    K-read average only. The actual filter also uses within-batch variation
    because the calibrated detector modes may have different variances.
    """
    if means.shape[1] == 1:
        nodes, weights = _NODES[:, None], _WEIGHTS
    else:
        nodes = np.stack(np.meshgrid(_NODES, _NODES), axis=-1).reshape(-1, 2)
        weights = np.outer(_WEIGHTS, _WEIGHTS).ravel()
    y = means.transpose(0, 2, 1)[:, :, None, :] + sd[:, None, None] * nodes
    y = y.reshape(len(means), -1, means.shape[1])
    z = (y[..., None] - means[:, None, :, :]) / sd
    likelihood = np.exp(-0.5 * np.sum(z * z, axis=2)) / sd ** means.shape[1]
    return y, likelihood, weights


class Controller:
    """One arm in one episode. The controller never receives an environment."""

    def __init__(self, arm: str, model: CalibratedModel, kernel: np.ndarray,
                 seed: int, period: int = 4, phase: int = 0, prior: tuple = FAULT_PRIOR,
                 *, gate_initial_step: bool = False):
        if arm not in (*ARMS, *FORCED, *BENCHMARKS, "G_no_renewal") or not 0 <= phase < period:
            raise ValueError("Invalid arm or periodic schedule")
        self.arm, self.model = arm, model
        self.gate_initial_step = gate_initial_step
        self.kernel = np.array(kernel, dtype=float, copy=True)
        self.belief = np.array(prior, dtype=float, copy=True)
        if (self.kernel.shape != (4, 4) or self.belief.shape != (4,)
                or not (self.kernel >= 0).all() or not (self.belief >= 0).all()
                or not np.allclose(self.kernel.sum(axis=1), 1)
                or not np.isclose(self.belief.sum(), 1)):
            raise ValueError("Expected four-state probabilities")
        self.period, self.phase = period, phase
        self._offset = np.array([0.0, model.d_match, -model.d_match, 0.0])
        self._gain = np.array([1.0, 1.0, 1.0, model.alpha_hw])
        self._sd = np.array([model.sigma] * 3 + [model.sigma_b])
        self._limit = 90.0 - model.d_max
        phi = model.probe_angle_deg
        self._angles = np.array([phi] if model.primitive == "one_sided" else [phi, -phi])
        self._probe_response = self._flux(-self._angles) * self._gain
        self._step = int(np.random.default_rng(seed).choice([-2, 2]))
        self._local_value = -np.inf
        self._stage = "idle"
        self._prefixed = False
        self._index = 0
        self._theta = self.command = self.residual = 0.0
        self.level = 1.0
        self.eligible = False
        self.q0 = self.q1 = None

    def _flux(self, x):
        phase = np.deg2rad(np.asarray(x)[..., None] + self._offset)
        return self.model.k_ext + (1 - self.model.k_ext) * np.cos(phase) ** 2

    def _update(self, y, response, *, service: bool):
        """Process all readings in the release before the next command."""
        values = np.asarray(y, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite public reading")
        z = (values[:, None] - self.level * response) / self._sd
        if service:
            self.residual = float(abs(z[:, self.belief.argmax()].sum()) / np.sqrt(len(y)))
        if self.arm != "C" or not service:
            # Log-space update preserves the exact zero support of the design.
            log_prior = np.full(4, -np.inf)
            np.log(self.belief, out=log_prior, where=self.belief > 0)
            logp = log_prior - 0.5 * (z * z).sum(axis=0) - len(y) * np.log(self._sd)
            self.belief = _normalize(np.exp(logp - logp.max()))
        if service:
            # Robust scalar source tracking remains active with cached identity.
            predicted = float(response @ self.belief)
            if predicted > 0.1:
                innovation = float(values.mean()) / predicted - self.level
                self.level = min(1.06, max(0.94, self.level + 0.1 * np.clip(innovation, -0.04, 0.04)))

    def prefix(self, vis_3: float) -> None:
        """Condition on an already scored aligned check in a forced comparison."""
        if self._index or self._prefixed or self._stage != "idle":
            raise RuntimeError("An aligned prefix must precede all decisions")
        self._update((vis_3,), self._flux(0.0) * self._gain, service=True)
        self._prefixed = True

    def action_grid(self, task: Task, belief=None) -> np.ndarray:
        """Common domain, scored micro-moves, state remedies and Bayes direction."""
        b = self.belief if belief is None else belief
        # Maximum posterior mean transmission solves the unit-target problem
        # analytically at nominal source strength, before movement charges.
        resultant = b @ np.exp(2j * np.deg2rad(self._offset))
        bayes = task.theta - np.rad2deg(np.angle(resultant)) / 2
        centers = task.theta - self._offset
        angles = [*MICRO_MOVES, self.command, bayes, *centers]
        if task.target < self.level:
            c = (task.target / self.level - self.model.k_ext) / (1 - self.model.k_ext)
            radius = np.rad2deg(np.arccos(np.sqrt(max(0.0, c))))
            angles.extend(centers - radius)
            angles.extend(centers + radius)
        grid = np.concatenate((np.linspace(-self._limit, self._limit, 21), angles))
        return np.unique(grid[np.abs(grid) <= self._limit])

    def _diagnostic_cost(self, p, theta):
        m = self.model
        return m.gamma * (m.probe_seconds + 2 * m.motion * (abs(p) + abs(theta)))

    def _probe_nodes(self):
        return _quadrature(self.level * self._probe_response[None, :, :], self._sd)[1:]

    def _solve(self, b, *, future_probe=False):
        """Return the scored dual-control command and its rollout cost.

        All arms plan the same operating action. When evaluating a gate, the
        continuation also allows buying information after that action. Both
        branches receive the same option, eligibility test and horizon.
        """
        task = self._preview[0]
        m = self.model
        service = m.s0 if m.service_base_seconds is None else m.service_base_seconds
        grid = self.action_grid(task, b)
        physical = self.level * self._flux(grid - task.theta)
        move = np.abs(grid - self.command) + abs(task.theta - self._theta)
        costs = (task.k * (np.minimum(1.0, abs(physical - task.target)) @ b)
                 + m.gamma * (task.k * service + m.motion * move))
        if len(self._preview) == 1:
            best = int(costs.argmin())
            return float(grid[best]), float(costs[best])

        nxt = self._preview[1]
        means = physical * self._gain
        sd = self._sd / np.sqrt(task.k)
        y, likelihood, w = _quadrature(means[:, None, :], sd)
        probability = np.outer(b, w).ravel()
        predicted = _normalize(likelihood * b) @ self.kernel
        # Include staying at any current command in the next decision set.
        grid2 = np.union1d(grid, self.action_grid(nxt, b @ self.kernel))
        physical2 = self.level * self._flux(grid2 - nxt.theta)
        loss2 = nxt.k * np.minimum(1.0, abs(physical2 - nxt.target))
        movement = abs(grid[:, None] - grid2) + abs(nxt.theta - task.theta)
        charge = m.gamma * (nxt.k * service + m.motion * movement)
        passive = (predicted @ loss2.T + charge[:, None, :]).min(axis=-1)
        costs += passive @ probability
        best = int(costs.argmin())
        p, value = float(grid[best]), float(costs[best])
        if future_probe:
            # For each possible service release, integrate a fresh noisy
            # diagnostic and optimize the final scored remedy after its release.
            priors = predicted[best]
            mode = b.argmax()
            residual = abs(y[best, :, 0] - means[best, mode]) / sd[mode]
            eligible = self._alarm(residual, priors)
            if eligible.any():
                probe_like, probe_w = self._probe_nodes()
                posterior = _normalize(priors[:, None, :] * probe_like)
                after = (posterior @ loss2.T + charge[best]).min(axis=-1)
                weights = (priors[:, :, None] * probe_w).reshape(after.shape)
                paid = self._diagnostic_cost(p, task.theta) + (weights * after).sum(axis=-1)
                savings = np.maximum(passive[best] - paid, 0.0)
                value -= float(probability @ (eligible * savings))
        return p, value

    def _gate(self) -> bool:
        self._planned, self.q0 = self._solve(self.belief, future_probe=True)
        likelihood, w = self._probe_nodes()
        posterior = _normalize(likelihood[0] * self.belief)
        weights = np.outer(self.belief, w).ravel()
        self.q1 = self._diagnostic_cost(self.command, self._theta)
        # Aggregate numerically indistinguishable posteriors for bright probes.
        groups, ids = np.unique(posterior.round(12), axis=0, return_inverse=True)
        for b, probability in zip(groups, np.bincount(ids.ravel(), weights), strict=True):
            if probability > 0.0:
                _, value = self._solve(b / b.sum(), future_probe=True)
                self.q1 += float(probability * value)
        return bool(self.q0 > self.q1)

    def _alarm(self, residual, belief):
        return ((residual >= self.model.threshold)
                | (1 - belief.max(axis=-1) >= UNCERTAINTY))

    def begin(self, preview: tuple[Task, ...]) -> bool:
        """Decide before any reading from the newly assigned opportunity."""
        if self._stage != "idle" or not preview:
            raise RuntimeError("Expected a fresh opportunity with a public preview")
        self._stage = "acquiring"
        self._preview = preview
        self.q0 = self.q1 = self._planned = None
        if self._index:
            self.belief = self.belief @ self.kernel
        self.eligible = not self._index or bool(self._alarm(self.residual, self.belief))
        if self.arm in FORCED and not self._index:
            probe = self.arm == "ProbeNow"
        elif self.arm in ("G", *FORCED):
            legacy_initial = not self._index and not self.gate_initial_step
            probe = self.eligible and (legacy_initial or self._gate())
        elif self.arm == "R":
            probe = self.eligible
        elif self.arm in ("C", "G_no_renewal"):
            # Only C freezes its identity estimate in commit() and _update().
            probe = not self._index
        elif self.arm == "F":
            probe = self._index % self.period == self.phase
        else:
            probe = self.arm == "Always-Probe"
        self._probe = bool(probe)
        return self._probe

    def commit(self, readings: tuple[float, ...]) -> tuple[float, ...]:
        """Lock a single setting for every physical exposure in this batch."""
        if self._stage != "acquiring" or len(readings) != self._probe * len(self._angles):
            raise RuntimeError("Readings must match the declared diagnostic")
        if self._probe:
            self._update(readings, self._probe_response, service=False)
            if self.arm == "C":
                self.belief = np.eye(4)[self.belief.argmax()]
                self.kernel = np.eye(4)  # Freeze identity in filtering and planning.
        task = self._preview[0]
        if self.arm == "Never-Probe":
            p = self.command + self._step if self._index else 0.0
            if abs(p) > self._limit:
                self._step *= -1
                p = self.command
        elif self._planned is not None and not self._probe:
            p = self._planned
        else:
            p, _ = self._solve(self.belief)
        self.command = validate_command(p, self.model.d_max)
        self._theta = task.theta
        self._stage = "committed"
        return (self.command,) * task.k

    def observe(self, vis_3: tuple[float, ...]) -> None:
        """Assimilate a complete batch only after its deliveries have been scored."""
        if self._stage != "committed" or len(vis_3) != self._preview[0].k:
            raise RuntimeError("Expected the full committed batch")
        if self.arm == "Never-Probe":
            value = -abs(float(np.mean(vis_3)) - self._preview[0].target)
            if value < self._local_value:
                self._step *= -1
            self._local_value = value
        response = self._flux(self.command - self._theta) * self._gain
        self._update(vis_3, response, service=True)
        self._index += 1
        self._stage = "idle"
