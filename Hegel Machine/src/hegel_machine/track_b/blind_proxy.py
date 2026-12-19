"""In-process transcript whitelist for audited bundled controllers."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .controllers import FORCED, Controller
from .protocol import (
    ARMS, FAULT_PRIOR, STATES, FailureAccounting, Ledgers, Task,
    transition_matrix, validate_command,
)
from .simulator import LightTunnel, Pilot, transmission


ISOLATION_SCOPE = (
    "BlindChamberProxy enforces an in-process transcript whitelist for audited bundled "
    "controllers. Untrusted third-party controllers require OS-level subprocess isolation."
)


def audit_controller_no_clock_imports(source: str | Path | None = None) -> bool:
    """Check the bundled controller AST for clocks, introspection and private access.

    New dependencies require review. This is a regression check for trusted
    source code. Untrusted controllers need OS-level subprocess isolation.
    """
    if source is None:
        source = Path(__file__).with_name("controllers.py")
    if isinstance(source, Path):
        source = source.read_text(encoding="utf-8")
    imports = {
        "__future__": {"annotations"},
        "collections.abc": {"Callable"},
        ".protocol": {"ARMS", "BATCH_SIZES", "FAULT_PRIOR", "CalibratedModel",
                      "Task", "validate_command"},
    }
    forbidden = {
        "time", "timeit", "datetime", "datetime64", "now", "today", "utcnow",
        "time_ns", "perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns",
        "process_time", "process_time_ns", "clock", "clock_gettime", "clock_gettime_ns",
        "os", "sys", "inspect", "platform", "psutil", "getppid", "environb",
        "environ", "getenv", "getpid", "getcwd", "subprocess", "multiprocessing",
        "builtins", "open", "exec", "eval", "compile", "globals", "locals", "vars",
        "dir", "getattr", "setattr", "delattr", "hasattr", "breakpoint", "importlib",
    }
    # Permit the controller's own private solver state only on self.
    private = {
        "_alarm", "_angles", "_diagnostic_cost", "_flux", "_gain", "_gate", "_index",
        "_limit", "_local_value", "_offset", "_planned", "_prefixed", "_preview",
        "_probe", "_probe_nodes", "_probe_response", "_sd", "_solve", "_stage",
        "_step", "_theta", "_update",
    }
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            if any(alias.name != "numpy" for alias in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            allowed = imports.get("." * node.level + (node.module or ""), set())
            if any(alias.name not in allowed for alias in node.names):
                return False
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in forbidden:
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden:
                return False
            if node.attr.startswith("_") and not (
                node.attr in private and isinstance(node.value, ast.Name) and node.value.id == "self"
            ):
                return False
    return True


@dataclass(frozen=True, slots=True)
class PublicRecord:
    task: Task
    diagnostic: tuple[float, ...]
    commands: tuple[float, ...]
    vis_3: tuple[float, ...]


@dataclass(slots=True)
class Episode:
    """Private evaluator log. Controllers never receive an Episode."""

    time: Ledgers = field(default_factory=Ledgers)
    failures: FailureAccounting = field(default_factory=FailureAccounting)
    history: list[PublicRecord] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    eligible: list[bool] = field(default_factory=list)
    short_seconds: float = 0.
    long_loss: list[float] = field(default_factory=list)
    # Parallel to eligible, excluding the aligned check in forced comparisons.
    diagnostic_seconds_by_request: list[float] = field(default_factory=list)

    def score(self, gamma: float, *, diagnostic_only=False) -> float:
        clock = self.time.diagnostic if diagnostic_only else self.time.operational
        return (sum(self.losses) + gamma * clock.seconds) / len(self.losses)

    def coordinates(self):
        n = len(self.losses)
        return (sum(self.losses) / n, self.time.operational.seconds / n,
                self.time.diagnostic.seconds / n, self.time.billed.seconds / n)


class BlindChamberProxy:
    """Single-use, in-process transcript whitelist for audited bundled controllers.

    Untrusted third-party controllers require OS-level subprocess isolation.
    Bundled policies receive public inputs and no callbacks during a batch.
    A public safety intervention retires the policy before any further update.
    """

    def __init__(self, environment: LightTunnel, pilot: Pilot, tasks, states):
        self._env = environment
        self._model = pilot.model
        self._tasks = tuple(tasks)
        self._states = tuple(states)
        if not self._tasks or len(self._states) != len(self._tasks):
            raise ValueError("One preassigned state per request is required")
        if any(state not in STATES for state in self._states):
            raise ValueError("Invalid hidden schedule")
        self._used = False

    def run(self, arm, kernel, seed, period=4, phase=0, prior=FAULT_PRIOR, *,
            gate_initial_step=False, long_k=4) -> Episode:
        if self._used:
            raise RuntimeError("A new arm requires a fresh reset and controller")
        self._used = True
        self._long_k = long_k
        result = Episode()
        result.time.charge(administrative=self._env.reset_seconds)
        if self._env.outage:
            result.failures.outage(verified=True)
            return result

        policy = Controller(arm, self._model, np.array(kernel, copy=True), seed,
                            period=period, phase=phase, prior=prior,
                            gate_initial_step=gate_initial_step)
        retired = False
        if arm in FORCED:
            # The same scored aligned check precedes both forced interventions.
            prefix = self._deliver(result, self._states[0], Task(1), (), (0.,))
            retired = bool(prefix.failures)
            if not retired:
                policy.prefix(prefix.vis_3[0])

        for i, task in enumerate(self._tasks):
            state = self._states[i]
            diagnostic = ()
            seconds = 0.
            eligible = False
            reason = "retired" if retired else None
            if not retired:
                try:
                    acquire = policy.begin(self._tasks[i:])
                    eligible = bool(policy.eligible)
                    if acquire:
                        diagnostic, seconds = self._env.probe(state, self._model.primitive)
                        result.time.charge(diagnostic=seconds)
                        if task.k == 1:
                            result.short_seconds += seconds
                        if self._env.probe_failures:
                            reason = self._env.probe_failures[0]
                    if reason is None:
                        proposal = policy.commit(diagnostic)
                        try:
                            commands = tuple(validate_command(p, self._model.d_max)
                                             for p in proposal)
                            if len(commands) != task.k:
                                reason = "incomplete batch"
                        except (ValueError, TypeError, OverflowError):
                            reason = "inadmissible command"
                except TimeoutError:
                    reason = "controller timeout"
                    result.time.charge(service=6.)

            if reason is not None:
                commands = result.failures.fallback(reason, task.k)
                retired = True
            result.eligible.append(eligible)
            result.diagnostic_seconds_by_request.append(seconds)
            batch = self._deliver(result, state, task, diagnostic, commands, retired)
            retired = retired or bool(batch.failures)
            if not retired:
                try:
                    policy.observe(batch.vis_3)
                except TimeoutError:
                    result.failures.policy_failures.append("observation timeout")
                    result.time.charge(service=6.)
                    retired = True
        return result

    def _deliver(self, result, state, task, diagnostic, commands, failed=False):
        batch = self._env.deliver(state, task, commands)
        result.time.charge(service=batch.seconds, administrative=batch.overhead)
        result.failures.policy_failures.extend(batch.failures)
        result.failures.reference_failures.extend(batch.reference_failures)
        if not failed:
            result.failures.failed_deliveries += batch.failed_deliveries
        losses = (1.,) * task.k if failed else batch.losses
        result.losses.extend(losses)
        if task.k == self._long_k:
            result.long_loss.extend(losses)
        result.history.append(PublicRecord(task, diagnostic, batch.executed_commands, batch.vis_3))
        return batch


class _PairedReplay(LightTunnel):
    """Audit fixture only. Vary private physics while replaying public values."""

    def replay(self, history):
        self._history = history
        self._index = 0
        return self

    def probe(self, state, primitive):
        _, elapsed = super().probe(state, primitive)
        record = self._history[self._index]
        if not record.diagnostic:
            raise AssertionError("Different probe choices under identical public histories")
        return record.diagnostic, elapsed

    def deliver(self, state, task, commands):
        actual = super().deliver(state, task, commands)
        public = self._history[self._index]
        self._index += 1
        return replace(actual, vis_3=public.vis_3)


def verify_transcript_invariance(pilot: Pilot, seed: int = 31, *,
                                 gate_initial_step=False, long_k=4) -> bool:
    """Replay real public trajectories under a different hidden schedule and clock."""
    tasks = (Task(1), Task(2), Task(long_k), Task(1, 5.), Task(long_k))
    options = dict(gate_initial_step=gate_initial_step, long_k=long_k)
    kernel = transition_matrix()
    policy_seed = int(np.random.default_rng([seed, 99]).integers(2**62))
    for arm in (*ARMS, "G_no_renewal", *FORCED):
        a = LightTunnel(pilot, seed, seed + 1)
        left = BlindChamberProxy(a, pilot, tasks, STATES + ("A_minus",)).run(
            arm, kernel, policy_seed, **options)
        b = _PairedReplay(pilot, seed + 2, seed + 3, period=4).replay(left.history)
        other = ("B", "healthy", "A_plus", "A_minus", "B")
        right = BlindChamberProxy(b, pilot, tasks, other).run(arm, kernel, policy_seed, **options)
        if left.history != right.history or left.eligible != right.eligible:
            return False
        for x, y in zip(left.history, right.history, strict=True):
            if np.asarray(x.commands).tobytes() != np.asarray(y.commands).tobytes():
                return False
        if left.losses == right.losses and left.time == right.time:
            raise AssertionError("Replay failed to change private outcomes")
    return True


def _classifier_metrics(prob, labels, model):
    prediction = prob.argmax(axis=1)
    error = [float(np.mean(prediction[labels == i] != i)) for i in range(3)]
    signed = labels < 2
    # Convert balanced classifier scores to design-prior risks for a peak delivery.
    weights = prob * FAULT_PRIOR[1:]
    grid = np.linspace(model.d_max - 90, 90 - model.d_max, 201)
    offsets = np.array([model.d_match, -model.d_match, 0.])
    costs = 1 - transmission(grid[:, None] + offsets, model.k_ext)
    best = (weights @ costs.T).argmin(axis=1)
    regret = costs[best, labels] - costs.min(axis=0)[labels]
    return {
        "balanced_accuracy": 1 - sum(error) / 3,
        "class_error": dict(zip(STATES[1:], error)),
        "log_loss": float(-np.log(np.maximum(prob[np.arange(len(labels)), labels], 1e-300)).mean()),
        "signed_A_accuracy": float((prob[signed, :2].argmax(axis=1) == labels[signed]).mean()),
        "expected_excess_loss": float(np.dot(FAULT_PRIOR[1:],
                                             [regret[labels == i].mean() for i in range(3)])),
    }


def _qda(train, labels, test):
    """Regularized class-specific covariance, fitted on separate chamber runs."""
    scores = []
    for i in range(3):
        x = train[labels == i]
        cov = np.atleast_2d(np.cov(x.T))
        cov = .9 * cov + .1 * np.diag(cov.diagonal()) + 1e-8 * np.eye(len(cov))
        residual = test - x.mean(axis=0)
        scores.append(-.5 * (np.linalg.slogdet(cov)[1]
                             + ((residual @ np.linalg.inv(cov)) * residual).sum(axis=1)))
    return softmax(np.stack(scores, axis=1), axis=1)


def progressive_leakage_check(pilot: Pilot, seed: int, per_class=128):
    """Nested public prefixes, independent sessions for training and evaluation.

    Audit A+, A- and B conditional on a fault. All scored moves use the
    authentic environment. Separate evaluator-only IR sensors are a positive
    control and are never features of either public classifier.
    """
    model = pilot.model
    environment, preview = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    labels = np.tile(np.repeat(np.arange(3), per_class), 2)
    records, private = [], []
    commands = (0., 0., 0., 0., 2., -2.)
    for label in labels:
        state = STATES[label + 1]
        env = LightTunnel(pilot, *environment.integers(2**63, size=2))
        # The aligned and dual-control commands are fixed by this audit.
        # All nonconstant metadata is in the upcoming public service request.
        future = Task(int(preview.choice([1, 2, 4])), float(preview.choice([-5, 0, 5])))
        row = [future.k, future.theta]
        hidden = []
        for p in commands:
            batch = env.deliver(state, Task(1), (p,))
            row.extend(batch.vis_3)
            hidden.extend(batch.reference)
        readings, _ = env.probe(state, model.primitive)
        env.deliver(state, future, (future.theta,) * future.k)
        records.append(row + list(readings))
        private.append(hidden)
    x = np.array(records)
    n = len(x) // 2
    train, test, y = x[:n], x[n:], labels[n:]
    # Metadata is independent by design. Balanced class priors for both classifiers.
    offsets = np.array([model.d_match, -model.d_match, 0.])
    phi = model.probe_angle_deg
    angles = commands + ((-phi,) if model.primitive == "one_sided" else (-phi, phi))
    mu = transmission(np.array(angles)[:, None] + offsets, model.k_ext)
    mu[:, 2] *= model.alpha_hw
    sigma = np.array([model.sigma, model.sigma, model.sigma_b])
    stages = {}
    for name, end in (("metadata", 2), ("first_check", 3), ("passive_2", 4), ("passive_3", 5),
                      ("passive_history", 6), ("dual_plus_two", 7), ("dual_control", 8),
                      ("active_probe", x.shape[1])):
        z = (test[:, 2:end, None] - mu[:end - 2]) / sigma
        likelihood = (-.5 * z ** 2 - np.log(sigma)).sum(axis=1)
        stages[name] = {
            "calibrated": _classifier_metrics(softmax(likelihood, axis=1), y, model),
            "qda": _classifier_metrics(_qda(train[:, :end], labels[:n], test[:, :end]), y, model),
        }
    # Never substitute a clipped value or drop a public trial to fit the IR control.
    missing = sum(value is None for row in private for value in row)
    if missing:
        stages["private_positive_control"] = {"unavailable": True, "missing_references": missing}
    else:
        private = np.array(private)
        stages["private_positive_control"] = _classifier_metrics(
            _qda(private[:n], labels[:n], private[n:]), y, model)
    separation = {}
    for col, p in ((6, "+2"), (7, "-2")):
        groups = [test[y == i, col] for i in range(3)]
        means = np.array([g.mean() for g in groups])
        sd = np.array([g.std(ddof=1) for g in groups])
        separation[p] = {
            "mean_vis_3": dict(zip(STATES[1:], means.tolist())),
            "min_pairwise_pooled_sd": float(min(
                abs(means[i] - means[j]) / np.hypot(sd[i], sd[j]) * np.sqrt(2.)
                for i, j in ((0, 1), (0, 2), (1, 2)))),
            "predicted_B_tracking_loss": float(1 - transmission(2, model.k_ext)),
            "expected_move_seconds_from_zero": 2 * model.motion,
        }
    return {"held_out_sessions": n, "stages": stages, "dual_separation": separation}

