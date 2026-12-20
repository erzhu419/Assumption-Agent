"""Shared physical calibration for the bridge, graph and runtime tests."""

import pytest

from hegel_machine.cognition.m13_calibration_graph import DecisionMarginCertificate
from hegel_machine.cognition.m13_contracts import (
    ContractLifecycle, DecoderContract, MeasurementReceipt,
)
from hegel_machine.cognition.m13_observation_design import (
    RiskLimits, RiskSnapshot, evaluate_prospective_risk_guard,
)
from hegel_drive_2d.bridges import DrivingBridgeVerifier, PairedEffect, WorldHypothesis
from hegel_drive_2d.predicate_dsl import DrivingPredicate
from hegel_drive_2d.runtime_policy import KnowledgeGuard, LocalSupport, Rule, RuntimePolicy
from hegel_drive_2d.theory_graph import DrivingAssumption, DrivingTheoryGraph


@pytest.fixture
def lane_sensor():
    decoder = DecoderContract("lane", 1, "odometry", {"gain": .01}, None,
                              {"z_hat": "raw.cm * cal.gain", "z_var": "0.0001",
                               "valid": "raw.cm >= 0"}, {}, ContractLifecycle.VALIDATED)

    def read(t, x):
        return MeasurementReceipt(f"read/{t}", "lane", "odometry", 1, 1, f"t/{t}", "reset",
                                  "approach", t, None, (), {"time": t}, {"cm": x * 100},
                                  None, .01, False)

    return decoder, read


@pytest.fixture
def released_bridge(lane_sensor):
    """Check a stationary obstacle in the declared constant-speed approach chart."""
    decoder, read = lane_sensor
    speed, gap, deceleration = 12., 15., 6.
    verifier = DrivingBridgeVerifier()
    approach = WorldHypothesis("w", "approach", "measured", 0., speed)
    obs = verifier.verify_obs(decoder, [approach], fit=[read(0., 0.)], held=[read(.5, 6.)],
                              required_charts={"approach"}, cutoff=.5)
    travel = speed**2 / (2 * deceleration)
    execution = verifier.verify_exec([(0., (gap - travel) / speed)], start=.1)
    impact = max(0., speed**2 - 2 * deceleration * (gap - speed * execution.start))**.5
    candidate = ((("ego", "lead"), impact),) if impact else ()
    pair = PairedEffect("static", speed**2 - impact**2, ((("ego", "lead"), speed),), candidate)
    bridge = verifier.verify_all(obs, [pair], execution, mandatory=("static",),
                                 lcb_pop=pair.gain, dual_anchor_pass=travel < gap)
    assert bridge.passed
    return bridge


@pytest.fixture
def make_policy(released_bridge):
    """Calibrate a two-lobe support and evaluate stopping-distance disagreement."""
    def risk(z_hat, scene):
        support = ((-2.2,), (-2.,), (-1.8,), (1.8,), (2.,), (2.2,))
        z = z_hat["z"]
        distances = tuple(scene.speed**2 / (2 * a) for a in (6., 6.1))
        snapshot = RiskSnapshot(support, (z,), tuple((1., x) for x, in support),
                                (1., z), distances, tuple((d, -d) for d in distances))
        return evaluate_prospective_risk_guard(snapshot, limits=RiskLimits(.4, 2., 1., 1.))

    def build(*, regime="A1", allowed=("brake",), extra=(), expansions=(), scores=None,
              sensor="lidar@1", decoder="range@1", bridge=released_bridge):
        graph = DrivingTheoryGraph()
        guard = KnowledgeGuard(("z",), tuple(LocalSupport((x,), (.5,)) for x in (-2., 2.)))
        predicate = DrivingPredicate("moving", "public.speed > 0", sensor=sensor)
        policy = predicate.compile_policy(scores or {"brake": "z.moving", "coast": "-z.moving"})
        graph.hybrid.register_contract(predicate.compile_scalar_contract())
        graph.hybrid.register_contract(policy)
        rules = []
        for i, names in enumerate((allowed, *extra)):
            key = f"decel{i}@1"
            chain = DrivingAssumption(sensor, decoder, "moving@1", f"braking{i}@1", key)
            certificate = DecisionMarginCertificate(
                key, names[0], 1., (sensor,), .1, {sensor: 1.}, 0., .2, .5,
                {sensor: "v1"}, guarantee="robust_bounded",
            )
            graph.register_assumption(chain, certificate)
            assert graph.authorize(key, bridge)
            rules.append(Rule(key, guard, frozenset(names), predicate, risk, policy))
        return RuntimePolicy(tuple(rules), graph=graph, regime=regime, expansions=expansions)

    return build
