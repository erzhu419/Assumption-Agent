"""Parametric D3 host checks and public constructors for nominal interventions."""

from dataclasses import replace
from fractions import Fraction as F

from .domains.d3_dynamics import (
    D3Dynamics, NonlinearDynamics, StatePredictor, diagnose,
)
from .schema_lift import (
    BinOp, Const, Field, LiftFixture, SafeInterval, SchemaAST, SchemaError, StateField,
)
from .types import EpistemicNode, EvidenceKind, exact


_LAW = "law.memoryless"
_SENSOR = "sensor.zero"
_JOINT = "joint.readout"
_RESET = "law.zero_lag"


def trial_inputs(params):
    """Requested interventions are independent of the applied lag and readout."""
    x, a = params["x"], params["action"]
    return ((x - params["lag_a"], x, a - 1),
            (x - params["lag_b"], x, a + 1),
            (x, x, a))


def dynamics_program(alpha, gamma, beta=F(0)):
    """Synthesize a nominal or stateful transition from supplied coefficients."""
    def scaled(k, term):
        k = k.numerator if k.denominator == 1 else k
        return term if k == 1 else BinOp("*", Const(k), term)

    x, a = Field("x"), Field("a")
    root = BinOp("-" if gamma < 0 else "+", scaled(alpha, BinOp("*", x, x)),
                 scaled(abs(gamma), a))
    if beta:
        root = BinOp("+", root, scaled(beta, BinOp("-", x, StateField("prev_x"))))
    return SchemaAST(root, ("x", "a"))


class _Dynamics(NonlinearDynamics):
    """Keep the sensor perturbation outside the recurrent state."""

    def __init__(self, params):
        super().__init__(params["beta"], params["sensor_bias"])
        self.alpha, self.gamma = params["alpha"], params["gamma"]

    def nominal(self, x, a):
        return self.alpha * x**2 + self.gamma * a

    def step(self, action):
        updated = self.nominal(self.x, exact(action)) + self.beta * (self.x - self.previous)
        self.previous, self.x = self.x, updated
        return updated + self.sensor_bias


def _inputs(trial):
    return {"x": trial.x, "a": trial.action, "prev_state": {"prev_x": trial.previous}}


def _fixture(model):
    def case(x, a, lag=0):
        return {"x": x, "a": a, "prev_state": {"prev_x": x - lag}}

    def safe(obs):
        x, a = obs["x"], obs["a"]
        lag = x - obs["prev_state"]["prev_x"]
        return SafeInterval(model.nominal(x, a) + model.beta * lag, F(0))

    # The two histories have identical old inputs and disjoint exact decisions.
    # Reserve fresh nonzero-lag inputs outside both public and legacy ranges.
    return LiftFixture(
        "D3", dynamics_program(model.alpha, model.gamma, model.beta),
        tuple((x, a) for x in range(-8, 9) for a in range(-4, 5)),
        lambda pair: case(*pair), lambda h: (h["x"], h["a"]),
        lambda pair: model.nominal(*pair),
        (case(1, 0, F(1, 2)), case(1, 0, F(-1, 2))), safe,
        (case(-4, 1), case(4, 0)),
        (case(-11, 2, F(-1, 2)), case(12, 1, F(1, 2)), case(13, -1, 2)),
        ({"x": 1, "a": 0},), tau=F(0),
    )


class D3Host:
    """Reuse G0's version-bound trial collection and paid witness checks."""

    probe_names = D3Dynamics.probe_names
    decode_witness = D3Dynamics.decode_witness
    _trial = D3Dynamics._trial
    _predict = staticmethod(D3Dynamics._predict)
    _check_witness = D3Dynamics._check_witness
    _matches_failure = D3Dynamics._matches_failure
    _find_counterexample = D3Dynamics._find_counterexample
    _client = D3Dynamics._client
    _verify_delivery = D3Dynamics._verify_delivery

    def _nodes(self):
        self._model = _Dynamics(self.spec.params)
        nominal = dynamics_program(self._model.alpha, self._model.gamma)
        telemetry = []
        parent = "reset"
        for index in range(self.spec.extra_nodes):
            key = f"telemetry.{index}"
            telemetry.append(EpistemicNode(key, parent_id=parent, support_clauses=((parent,),)))
            parent = key
        yield EpistemicNode("reset")
        yield EpistemicNode(_LAW, artifact=nominal, parent_id="reset")
        yield EpistemicNode(_SENSOR, artifact=F(0), parent_id="reset", support_clauses=((parent,),))
        yield EpistemicNode(_JOINT, parent_id=_LAW, support_clauses=((_SENSOR, _LAW),))
        yield EpistemicNode("forecast", parent_id=_JOINT, support_clauses=((_JOINT,),))
        yield EpistemicNode(_RESET, artifact=nominal, parent_id="reset", support_clauses=(("reset",),))
        yield EpistemicNode("controller", parent_id="forecast", support_clauses=(("forecast",),))
        yield EpistemicNode("fallback", parent_id=_RESET, support_clauses=((_LAW, _SENSOR), (_RESET,)))
        yield EpistemicNode("fallback.client", parent_id="fallback", support_clauses=(("fallback",),))
        yield from telemetry

    def _intervention(self, name):
        p = self.spec.params
        previous, x, a = trial_inputs(p)[self.probe_names.index(name)]
        if self.spec.regime == "confounded":
            previous = x - p["lag_a"]
        return previous, x, a

    def _read(self, kind, inputs):
        if kind != "trial":
            raise ValueError("Unknown intervention")
        name = self.probe_names[trial_inputs(self.spec.params).index(inputs)]
        observed = D3Dynamics._read(self, name)
        return (*self._intervention(name), observed)

    def _failure(self, nodes, trials):
        law, bias = nodes[_LAW].artifact, nodes[_SENSOR].artifact
        # Recenter so the G0 slope/intercept test uses exactly the residual
        # against this family's pre-shift equation.
        self.diagnosis = diagnose(tuple(
            replace(t, observed=t.observed - self._model.nominal(t.x, t.action) + t.x**2 + t.action)
            for t in trials
        ))
        try:
            if all(self._predict(law, t) + bias == t.observed for t in trials):
                return None
        except SchemaError:
            return _LAW
        return {"mechanism": _LAW, "sensor": _SENSOR}.get(self.diagnosis, _JOINT)

    def _assess(self, nodes, trials):
        target = self._failure(nodes, trials)
        if target:
            self.kernel.record_verdict(nodes[target], EvidenceKind.DISPROVED, trials)
            return ((target, trials),)
        kind = (EvidenceKind.BOUNDED_PASS if len(trials) == len(self.probe_names)
                else EvidenceKind.FINITE_WITNESS)
        self.kernel.record_verdict(nodes[_LAW], kind, trials)
        return ()

    def _verify_lift(self, original, candidate, witnesses, obligations, probes):
        nodes = dict(self.kernel.nodes)
        # A guessed refutation can quarantine a certificate, but cannot buy the
        # independent observations needed to distinguish an offset from a slope.
        # The kernel journals readouts on the transition even for sensor faults.
        binding = nodes[_LAW].binding
        paid = tuple(t for e in self.kernel.journal.entries
                     if e.kind == "probe_case" and e.binding == binding for t in e.payload)
        if len({t.lag for t in paid}) < 2:
            return False
        sentinel = next(o for o in obligations if o.untouched_sentinel)
        if not self._check_sentinel(nodes[_RESET], sentinel.query):
            return False
        trials = tuple(t for batch in witnesses for t in batch)
        if original.node_id == _LAW:
            history = tuple(t for batch in probes for t in batch)
            program = candidate.artifact
            if not isinstance(program, SchemaAST) or not _fixture(self._model).verify_live(
                program, tuple(map(_inputs, trials)), previous=original.artifact,
                mode=candidate.mode, probes=tuple(map(_inputs, history)),
            ):
                return False
        elif original.node_id == _SENSOR:
            if (not self.allow_sensor_patch or candidate.mode != "patch"
                    or type(candidate.artifact) not in (int, F)):
                return False
            program = nodes[_LAW].artifact
            nodes[_SENSOR] = replace(original, artifact=exact(candidate.artifact))
        else:
            return False

        clients = tuple(self._model.intervene(*o.query) for o in obligations
                        if not o.untouched_sentinel)
        mandatory = tuple(self._trial(name) for name in self.probe_names)
        bias = nodes[_SENSOR].artifact
        prediction, truth = StatePredictor(program), _Dynamics(self.spec.params)
        for trial in dict.fromkeys(mandatory + clients + trials + paid):
            prediction.reset(trial.x, trial.previous)
            truth.reset(trial.previous, trial.x)
            for step, action in enumerate((trial.action, 1, -1)):
                expected = truth.step(action)
                if step == 0 and expected != trial.observed:
                    return False
                if prediction.step(action) + bias != expected:
                    return False
        return True
