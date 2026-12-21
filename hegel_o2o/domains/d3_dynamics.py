"""D3. Resettable lagged dynamics, active interventions and a linear comparator."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from typing import Iterable

from ..manifest import EXTERNAL_OBLIGATIONS
from ..schema_lift import (
    BinOp, Field, SchemaAST, SchemaError, d3_schema_fixture as schema_fixture, eval_ast,
)
from ..types import EpistemicNode, EvidenceKind, exact
from .base import DomainAdapter, VerificationResult, redundant_support_nodes


@dataclass(frozen=True)
class Experiment:
    previous: F
    x: F
    action: F
    observed: F

    @property
    def lag(self):
        return self.x - self.previous

    @property
    def residual(self):
        return self.observed - self.x**2 - self.action


class NonlinearDynamics:
    """A sensor offset affects the reading but never the latent transition."""

    def __init__(self, beta: F = F(3, 4), sensor_bias: F = F(0)):
        self.beta = exact(beta)
        self.sensor_bias = exact(sensor_bias)
        self.reset(0, 0)

    def reset(self, previous: F, x: F) -> None:
        self.previous, self.x = exact(previous), exact(x)

    def step(self, action: F) -> F:
        updated = self.x**2 + exact(action) + self.beta * (self.x - self.previous)
        self.previous, self.x = self.x, updated
        return updated + self.sensor_bias

    def rollout(self, actions: Iterable[F]) -> tuple[F, ...]:
        return tuple(self.step(a) for a in actions)

    def intervene(self, previous: F, x: F, action: F) -> Experiment:
        self.reset(previous, x)
        return Experiment(self.previous, self.x, exact(action), self.step(action))


def diagnose(experiments: tuple[Experiment, ...]) -> str:
    """Identify slope and intercept in the residual using independent interventions."""
    by_lag = {}
    for trial in experiments:
        if by_lag.setdefault(trial.lag, trial.residual) != trial.residual:
            return "unidentifiable"
    if len(by_lag) < 2:
        return "unidentifiable"
    u, v = tuple(by_lag)[:2]
    beta = (by_lag[u] - by_lag[v]) / (u - v)
    bias = by_lag[u] - beta * u
    if any(r != beta * lag + bias for lag, r in by_lag.items()):
        return "unidentifiable"
    if beta:
        return "mixed" if bias else "mechanism"
    return "sensor" if bias else "stationary"


@dataclass(frozen=True)
class LinearRidge:
    """Exact ridge regression on [1, x, a, lag] with an unpenalized intercept."""

    coefficients: tuple[F, ...]

    @staticmethod
    def _features(t: Experiment):
        return F(1), t.x, t.action, t.lag

    @classmethod
    def fit(cls, trials: tuple[Experiment, ...], alpha: F = F(1, 100)) -> LinearRidge:
        if not trials or exact(alpha) <= 0:
            raise ValueError("Ridge needs positive regularization and at least one row")
        rows = [(*cls._features(t), t.observed) for t in trials]
        # Form the augmented normal equations, then eliminate the four pivots.
        system = [[sum(r[i] * r[j] for r in rows) + (alpha if i == j and i else 0)
                   for j in range(5)] for i in range(4)]
        for i in range(4):
            scale = system[i][i]
            system[i] = [v / scale for v in system[i]]
            for k in range(4):
                if k != i:
                    system[k] = [a - system[k][i] * b for a, b in zip(system[k], system[i])]
        return cls(tuple(row[-1] for row in system))

    def predict(self, trial: Experiment) -> F:
        return sum(w * x for w, x in zip(self.coefficients, self._features(trial)))


_LAW = "law.memoryless"
_SENSOR = "sensor.zero"
_JOINT = "joint.readout"
_MEMORYLESS = SchemaAST(BinOp("+", BinOp("*", Field("x"), Field("x")), Field("a")), ("x", "a"))


class StatePredictor:
    """Evaluate the installed transition with one overwrite-only history record."""

    def __init__(self, program: SchemaAST):
        self.program = program
        self.reset(0)

    def reset(self, x, previous=None):
        self.x = exact(x)
        self.history = {} if previous is None else {"prev_x": exact(previous)}

    def step(self, action):
        updated = eval_ast(self.program, {"x": self.x, "a": exact(action)}, self.history)
        self.history = {"prev_x": self.x}
        self.x = exact(updated)
        return self.x


class D3Dynamics(DomainAdapter):
    domain = "D3"
    probe_names = ("minus", "plus", "baseline")
    public_channels = ("x", "action")
    obligations = EXTERNAL_OBLIGATIONS[domain]

    def __init__(self, parent_id: str = "g0", *, shift: str = "mechanism", **kwargs):
        super().__init__(parent_id, **kwargs)
        settings = {
            "mechanism": (F(3, 4), F(0)),
            "sensor": (F(0), F(3, 8)),
            "stationary": (F(0), F(0)),
            "confounded": (F(3, 4), F(0)),
        }
        if shift not in settings:
            raise ValueError("Unknown dynamics configuration")
        self._model = NonlinearDynamics(*settings[shift])
        self._fixed_lag = shift == "confounded"
        self._paid_trials = {}

    def _nodes(self):
        yield EpistemicNode(_SENSOR, artifact=F(0))
        yield EpistemicNode(_LAW, artifact=_MEMORYLESS)
        yield EpistemicNode("reset")
        yield EpistemicNode("law.zero_lag", artifact=_MEMORYLESS, support_clauses=(("reset",),))
        yield EpistemicNode("joint.readout", support_clauses=(("sensor.zero", "law.memoryless"),))
        yield EpistemicNode("forecast", support_clauses=(("joint.readout",),))
        yield EpistemicNode("controller", support_clauses=(("forecast",),))
        yield from redundant_support_nodes("law.memoryless", "sensor.zero", "law.zero_lag")

    def _observables(self):
        return {"x": 1, "action": 0}

    def _measure(self, world, index):
        trial = NonlinearDynamics(beta=(world >> (1 - index)) & 1).intervene(0, 1, 0)
        return int(trial.residual != 0)

    def _intervention(self, name):
        lag = F(1, 2) if self._fixed_lag else {
            "minus": F(1, 2), "plus": F(-1, 2), "baseline": F(0)
        }[name]
        action = {"minus": -1, "plus": 1, "baseline": 0}[name] if self._fixed_lag else 0
        return 1 - lag, 1, action

    def _trial(self, name):
        return self._model.intervene(*self._intervention(name))

    def _read(self, name):
        nodes = dict(self.kernel.nodes)
        trial = self._trial(name)
        # Isolated measurements cannot distinguish an offset from a lag term.
        # Combine only paid interventions against the same deployed versions.
        key = tuple(nodes[k].binding for k in (_LAW, _SENSOR, _JOINT))
        trials = self._paid_trials.setdefault(key, {})
        with self.kernel.probe_case(nodes[_LAW], (trial,)):
            predicted = self._predict(nodes[_LAW].artifact, trial) + nodes[_SENSOR].artifact
            trials[name] = trial
            paid = tuple(trials[k] for k in self.probe_names if k in trials)
            complete = len(paid) == len(self.probe_names)
            if complete or len({t.lag for t in paid}) >= 2:
                self._assess(nodes, paid)
            elif predicted != trial.observed:
                pins = self.kernel.proof_bindings[_JOINT]
                if (pins.get(_LAW) == nodes[_LAW].version
                        and pins.get(_SENSOR) == nodes[_SENSOR].version):
                    self.kernel.suspend(_JOINT, trial)
            else:
                self.kernel.record_verdict(nodes[_JOINT], EvidenceKind.FINITE_WITNESS, trial)
            if complete:
                del self._paid_trials[key]
        return trial.observed

    def decode_witness(self, target, payload):
        if target not in (_LAW, _SENSOR, _JOINT) or set(payload) != {"trials"}:
            raise ValueError("Invalid D3 witness")
        trials = payload["trials"]
        if (type(trials) is not tuple or len(trials) != len(self.probe_names)
                or not all(type(row) is tuple and len(row) == 4 and all(
                    type(v) in (int, F) and max(v.numerator.bit_length(), v.denominator.bit_length()) <= 64
                    for v in row) for row in trials)):
            raise ValueError("Invalid intervention sequence")
        return tuple(Experiment(*map(exact, row)) for row in trials)

    @staticmethod
    def _predict(program, trial):
        predictor = StatePredictor(program)
        predictor.reset(trial.x, trial.previous)
        return predictor.step(trial.action)

    def _failure(self, nodes, trials):
        law, bias = nodes[_LAW].artifact, nodes[_SENSOR].artifact
        try:
            predictions = tuple(self._predict(law, t) + bias for t in trials)
        except SchemaError:
            return _LAW
        if all(y == t.observed for y, t in zip(predictions, trials)):
            return None
        return {"sensor": _SENSOR, "mechanism": _LAW}.get(diagnose(trials), _JOINT)

    def _check_witness(self, target, witness):
        # Scope depends on the hidden regime and must only be checked after billing.
        if len(witness) != len(self.probe_names):
            return False
        names = {self._intervention(name): name for name in self.probe_names}
        for t in witness:
            name = names.pop((t.previous, t.x, t.action), None)
            if name is None or self._trial(name) != t:
                return False
        return self._matches_failure(target, witness)

    def _matches_failure(self, target, witness):
        actual = self._failure(self.kernel.nodes, witness)
        if actual is not None and actual != target:
            self.kernel.record_verified_contradiction(self.kernel.nodes[actual], witness)
        return actual == target

    def _find_counterexample(self, node):
        if node.node_id == "law.zero_lag":
            sentinel = next(o for o in self.frozen_obligations if o.untouched_sentinel)
            actual, observed = self._client(sentinel, node.artifact, self.kernel.nodes)
            return sentinel.query if actual != observed else None
        trials = tuple(self._trial(name) for name in self.probe_names)
        return trials if self._matches_failure(node.node_id, trials) else None

    def _assess(self, nodes, trials):
        self.diagnosis = diagnose(trials)
        target = self._failure(nodes, trials)
        if target is not None:
            self.kernel.record_verdict(nodes[target], EvidenceKind.DISPROVED, trials)
            return ((target, trials),)
        kind = (EvidenceKind.BOUNDED_PASS if len(trials) == len(self.probe_names)
                else EvidenceKind.FINITE_WITNESS)
        self.kernel.record_verdict(nodes[_LAW], kind, trials)
        return ()

    def _client(self, obligation, program, nodes):
        trial = self._model.intervene(*obligation.query)
        if obligation.untouched_sentinel:
            # The reset sentinel is a latent-state check independent of the readout.
            return self._predict(nodes["law.zero_lag"].artifact, trial), self._model.x
        return self._predict(program, trial) + nodes[_SENSOR].artifact, trial.observed

    def _clients(self, obligations, program, nodes):
        results = {}
        for o in obligations:
            actual, observed = self._client(o, program, nodes)
            results[o.obligation_id] = actual == observed
        return results

    def _check(self):
        self.kernel.charge("verify", _JOINT)
        nodes = dict(self.kernel.nodes)
        failures = self._assess(nodes, tuple(self._trial(name) for name in self.probe_names))
        clients = self._clients(self.frozen_obligations, nodes[_LAW].artifact, nodes)
        for o in self.frozen_obligations:
            target = "law.zero_lag" if o.untouched_sentinel else "forecast"
            if clients[o.obligation_id]:
                self.kernel.record_verdict(nodes[target], EvidenceKind.FINITE_WITNESS, o.query)
            elif o.untouched_sentinel or not failures:
                self.kernel.record_verdict(nodes[target], EvidenceKind.DISPROVED, o.query)
                failures += ((target, o.query),)
        return clients, failures

    def check_clients(self):
        return self._check()[0]

    def verify(self) -> VerificationResult:
        _, failures = self._check()
        verdict = EvidenceKind.DISPROVED if failures else EvidenceKind.BOUNDED_PASS
        return self._result(verdict, failures, targets=(_LAW, _SENSOR, _JOINT))

    def _verify_lift(self, original, candidate, witnesses, obligations, probes):
        if original.node_id != _LAW:
            return False
        nodes = dict(self.kernel.nodes)
        sentinel = next(o for o in obligations if o.untouched_sentinel)
        node = nodes["law.zero_lag"]

        if not self._check_sentinel(node, sentinel.query):
            return False

        def inputs(trial):
            return {"x": trial.x, "a": trial.action, "prev_state": {"prev_x": trial.previous}}

        mandatory = tuple(self._trial(name) for name in self.probe_names)
        trials = tuple(t for witness in witnesses for t in witness)
        paid = tuple(t for case in probes for t in case)
        program = candidate.artifact
        if not isinstance(program, SchemaAST):
            return False
        if not schema_fixture().verify_live(program, tuple(map(inputs, trials)),
                                            previous=original.artifact, mode=candidate.mode,
                                            probes=tuple(map(inputs, paid))):
            return False
        if any(self._predict(program, t) + nodes[_SENSOR].artifact != t.observed for t in mandatory):
            return False
        clients = self._clients((o for o in obligations if not o.untouched_sentinel), program, nodes)
        if not all(clients.values()):
            return False
        # A one-step table can pass the initial pair while failing on its own history.
        prediction = StatePredictor(program)
        truth = NonlinearDynamics(self._model.beta, self._model.sensor_bias)
        for trial in dict.fromkeys(mandatory + trials + paid):
            prediction.reset(trial.x, trial.previous)
            truth.reset(trial.previous, trial.x)
            for action in (trial.action, 1, -1):
                if prediction.step(action) + nodes[_SENSOR].artifact != truth.step(action):
                    return False
        return True

    def _verify_delivery(self, node, delivery):
        for o in self.frozen_obligations:
            target = "law.zero_lag" if o.untouched_sentinel else "forecast"
            if delivery.obligation_id == o.obligation_id and node.node_id == target:
                nodes = dict(self.kernel.nodes)
                actual, observed = self._client(o, nodes[_LAW].artifact, nodes)
                if actual != observed:
                    if o.untouched_sentinel:
                        self.kernel.record_verdict(node, EvidenceKind.DISPROVED, o.query)
                    else:
                        self._assess(nodes, tuple(self._trial(name) for name in self.probe_names))
                return type(delivery.value) in (int, F) and actual == observed == delivery.value
        return False
