"""Warm single-thread offline latency on one active moving-corridor scene."""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import json
from time import perf_counter_ns

import numpy as np

from hegel_contingency.lattice import (
    DELAYS, GRID, CorridorObstacle, KinematicEnvelope, RearFollowerState, SceneGeometry,
    build_nested_delay_library, evaluate_backward_library,
)
from hegel_contingency.triggers import TriggerInputs, evaluate_trigger


N = 500


def full_plan(scene):
    library = build_nested_delay_library(scene)
    inputs = TriggerInputs(2., .8, library, guard_active=True)
    return tuple(evaluate_trigger("G6", inputs, delay_s=d) for d in DELAYS[1:])


def summary(samples, target):
    ms = np.asarray(samples) / 1.e6
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return dict(p50_ms=p50, p95_ms=p95, p99_ms=p99, max_ms=ms.max(),
                target_ms=target, deadline_misses=int((ms >= target).sum()),
                passed=bool(p99 < target))


def main():
    scene = SceneGeometry(KinematicEnvelope(), CorridorObstacle(40., 43., -1., 1., 1.5, .5),
                          RearFollowerState(24., 14., 5., 1.3))
    for _ in range(40):
        rows = evaluate_backward_library(scene)
        decisions = full_plan(scene)
    if len(rows) != 97 or not any(d.activate for d in decisions):
        raise RuntimeError("benchmark requires all 97 policies and an active G6 decision")

    boundary_ns, plan_ns = [], []
    for _ in range(N):
        t0 = perf_counter_ns()
        evaluate_backward_library(scene)
        t1 = perf_counter_ns()
        full_plan(scene)
        t2 = perf_counter_ns()
        boundary_ns.append(t1 - t0)
        plan_ns.append(t2 - t1)
    boundary = summary(boundary_ns, 2.)
    plan = summary(plan_ns, 5.)
    print(json.dumps(dict(iterations=N, contracts=len(GRID), policies=len(rows),
                          delays_s=DELAYS, boundary=boundary, full_plan=plan,
                          targets_met=boundary["passed"] and plan["passed"],
                          scope="Hardware-dependent warm offline timing. One moving corridor, "
                                "one follower, no occluder. Full plan includes all three G6 delays."),
                     indent=2))


if __name__ == "__main__":
    main()
