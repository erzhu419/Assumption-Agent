"""Goland strip regressions. Run with OPENBLAS_NUM_THREADS=1."""

from dataclasses import asdict, replace
from fractions import Fraction
from itertools import combinations
from math import isclose, isfinite
from unittest.mock import patch

import numpy as np

from bound_and_lift.arenas.arena1b_wing import (
    TMD, WingArena, WingInstance, WingModel, _interval_pencil, audit_16el_halfstep,
    generate_instances,
)
from bound_and_lift.core import ARM_NAMES, CertStatus, ResourceCutRow, run_all_arms
from bound_and_lift.core.interval import S


def test_phase0_strip_fixtures():
    for ne, crossing, omega in ((8, 148.59583, 68.83464), (16, 148.18537, 68.82498)):
        model = WingModel(ne=ne)
        assert abs(model.static_tip() - 0.02318677) < 5e-9
        np.testing.assert_allclose(model.Me, model.Me.T, atol=1e-13)
        assert np.linalg.eigvalsh(model.Me).min() > 0
        A, E = model.pencil(100.)
        assert A.shape == E.shape == (8 * ne, 8 * ne)
        # The refined stiffness block is O(1e9). Scale the solve residual
        # by the magnitudes entering each dot product, including cancellations.
        state = model.state_matrix(100.)
        scale = np.maximum(1., abs(E) @ abs(state) + abs(A))
        assert np.max(abs(E @ state - A) / scale) < 1e-12
        # First detected zero crossing, distinct from the -0.02 acceptance grid.
        hi = next(v for v in range(10, 181, 5) if model.critical_root(v).real >= 0)
        lo = hi - 5
        for _ in range(22):
            mid = (lo + hi) / 2
            if model.critical_root(mid).real >= 0:
                hi = mid
            else:
                lo = mid
        assert abs(hi - crossing) < 5e-6
        assert abs(abs(model.critical_root(hi).imag) - omega) < 5e-6


def test_design_domain_and_generator():
    instances = generate_instances("dev", 64, 71)
    assert instances == generate_instances("dev", 64, 71)
    assert len({i.instance_id for i in instances}) == 64
    assert all(0.95 <= i.rho <= 1.10 for i in instances)
    assert {i.V_req for i in instances} == {125, 135, 145, 155, 165}
    arena = WingArena(instances[0])
    assert arena.candidate((1., 1., 1.)).box_id == "LLL"
    assert arena.candidate((1., 1.1, 1.)).box_id == "LHL"
    nodes = tuple(map(str, range(1, 9)))
    supports = {(), *((j,) for j in nodes), *combinations(nodes, 2)}
    rng = np.random.default_rng(8)
    for box in arena.get_boxes():
        assert len(box.supports) == 37 and set(box.supports) == supports
        for support in box.supports:
            c = arena.sample_candidate(box, support, rng)
            assert c.box_id == box.box_id and c.support == support
            assert len(c.z) == 3 * len(support)
            assert all(lo <= t <= hi for lo, t, hi in zip(
                box.metadata["lo"], c.x, box.metadata["hi"]))


def test_compliance_dual_both_partitions():
    rng = np.random.default_rng(189)
    # Independently solve the static minimum. Only the first zone ever
    # leaves its lower endpoint for the stock intervals in this benchmark.
    length = Fraction("6.096") / 8
    arms = [(8 - i) * length for i in range(9)]
    weights = [3000 * (a**3 - b**3) / (3 * 9770000) for a, b in zip(arms, arms[1:])]
    for union in (False, True):
        arena = WingArena(WingInstance(rho=0.97, V_req=125), continuous_union=union)
        boxes = arena.get_boxes()
        assert len(boxes) == (1 if union else 8)
        for box in boxes:
            if union:
                assert box.metadata["lo"] == (0.65,) * 3
                assert box.metadata["hi"] == (1.35,) * 3
            bound = arena.compute_box_bound(box, (), rng)
            assert bound.status == CertStatus.VERIFIED
            assert bound.rounding_enclosure[1] == bound.upper_bound
            root, mid, tip = (Fraction(str(x)) for x in box.metadata["lo"])
            remaining = Fraction("0.03") - sum(weights[3:6]) / mid - sum(weights[6:]) / tip
            root = max(root, sum(weights[:3]) / remaining)
            optimum = -Fraction("35.71") * length * (3 * root + 3 * mid + 2 * tip)
            assert 0 <= Fraction(bound.upper_bound) - optimum < 1e-10
            feasible = 0
            for support in ((), ("2",), ("4", "8"), (), ("7", "8")):
                candidate = arena.sample_candidate(box, support, rng)
                ev = arena.evaluate(candidate, extract_cert=False)
                t = np.repeat(candidate.x, (3, 3, 2))
                assert abs(ev.extra["tip"] - sum(float(a)/x for a, x in zip(weights, t))) < 1e-14
                expected = -35.71 * 6.096 / 8 * sum(t) - sum(
                    candidate.z[f"m_{j}"] for j in support)
                assert abs(expected - ev.objective) < 1e-12
                if ev.h_ok:  # Also test the superset with dynamics relaxed.
                    assert ev.objective <= bound.upper_bound
                feasible += ev.feasible
            assert feasible > 0


def test_absolute_tmd_static_invariance_and_pencil_gradient():
    x = np.array([1.05, 0.90, 1.15, 2., 68., 0.08, 1., 95., 0.15])

    def build(y, ne=8):
        return WingModel(y[:3], (TMD(3, *y[3:6]), TMD(8, *y[6:])), ne=ne)

    for ne in (8, 16):
        model = build(x, ne)
        assert model.state_matrix(155).shape == (8 * ne + 4,) * 2
        assert model.port(3) == (9 * ne // 8) - 3
        assert model.port(8) == 3 * ne - 3
        assert abs(model.static_tip() - WingModel(x[:3], ne=ne).static_tip()) < 1e-10
        for r, node, m, w, z in ((-2, 3, 2., 68., 0.08), (-1, 8, 1., 95., 0.15)):
            assert model.Me[r, r] == m
            assert model.K[r, r] == -model.K[r, model.port(node)] == m*w*w
            assert model.C[r, r] == -model.C[r, model.port(node)] == 2*m*z*w
    # Differencing the entire spectrum tests the mass derivative as well
    # as the changes in both stiffness and damping, including new states.
    eps = 1e-4
    difference = [(build(x+d).critical_root(155).real - build(x-d).critical_root(155).real)
                  / (2*eps) for d in eps * np.eye(len(x))]
    np.testing.assert_allclose(build(x).alpha_gradient(155), difference, atol=2e-5, rtol=2e-5)


def test_grid_includes_intermediate_real_instability_and_margin():
    arena = WingArena(WingInstance(V_req=135))
    candidate = arena.candidate((1.,) * 3)
    for bad in (0.1 + 0j, -0.019 + 65j):
        def pole(self, V):
            return bad if V == 75 else -0.02 + 20j

        with patch.object(WingModel, "critical_root", pole):
            ev = arena.evaluate(candidate, extract_cert=False)
        assert ev.extra["speeds"] == tuple(range(10, 136, 5))
        assert ev.extra["worst_speed"] == 75
        assert ev.extra["violations"] == (bad,)
        assert ev.h_ok and not ev.g_ok and not ev.feasible


def test_rational_contour_pencil_matches_numerical_model():
    instance = WingInstance(rho=1.04365785, V_req=165)
    gauges = (0.795, 1.11, 1.209)
    model = WingModel(gauges, rho=instance.rho)
    A, E, changes = _interval_pencil(instance, [Fraction(str(t)) for t in gauges])
    assert len(changes) == 3
    for enclosed, reference in zip((A, E), model.pencil(instance.V_req)):
        assert all(z.y == (0, 0) and z.x[0] <= z.x[1] for z in enclosed.flat)
        midpoint = np.vectorize(lambda z: sum(z.x) / (2*S))(enclosed)
        np.testing.assert_allclose(midpoint, reference, atol=3e-8, rtol=1e-12)


def test_ranking_is_not_a_proof_and_verified_rows_are_counted_once():
    arena = WingArena(WingInstance(V_req=155))
    candidate = arena.candidate((1.,) * 3)
    ev = arena.evaluate(candidate)
    cert = ev.violation_cert
    assert not ev.feasible and cert.mode == "flutter"
    assert cert.status == CertStatus.NUMERICAL
    assert cert.compatible_supports is None and cert.excluded_supports == ()
    assert len(cert.ranking_scores) == 8 and max(cert.ranking_scores, key=cert.ranking_scores.get) == "8"
    with patch.object(WingModel, "_simple_mode", return_value=None):
        scores = WingModel().rank_ports(155, ev.extra["critical_pole"])
    assert len(scores) == 8 and all(isfinite(v) for v in scores.values())
    rows = arena.prove_resource_rows(candidate, cert)
    assert all(r.status == CertStatus.UNKNOWN for r in rows)
    rng = np.random.default_rng(1)
    box = arena.get_boxes()[0]
    base = arena.compute_box_bound(box, (), rng)
    # Synthetic contract test only. No injected rows enter an arm run.
    row = ResourceCutRow("test", box.box_id, 0.25, {"8": 0.5}, 0.75,
                         CertStatus.VERIFIED, "test fixture", 0.)
    ignored = (*rows, replace(row, box_id="HHH"), replace(row, status=CertStatus.NUMERICAL))
    assert arena.compute_box_bound(box, ignored, rng) == base
    tighter = arena.compute_box_bound(box, [row, replace(row, row_id="duplicate")], rng)
    assert isclose(tighter.upper_bound, base.upper_bound - 1.5)


def test_repaired_witness_survives_halfstep_audit():
    arena = WingArena(WingInstance(V_req=155))
    candidate = arena.candidate((1.,) * 3, [TMD(8, 2., 70., 0.1)])
    ev = arena.evaluate(candidate)
    assert ev.feasible and ev.lift_cost == 2.
    audit = audit_16el_halfstep(arena.instance, candidate)
    assert audit["feasible"] and audit["ne"] == 16
    assert audit["speeds"] == tuple(np.arange(10., 156., 2.5))
    assert audit["status"] == CertStatus.NUMERICAL
    assert audit["margin"] == -0.02 - max(audit["alphas"]) > 0
    assert abs(audit["fe_tip"] - ev.extra["tip"]) < 1e-10

    # A solve at the compliance boundary can round past the exact limit.
    arena = WingArena(WingInstance(rho=0.95, V_req=125))
    candidate = arena.candidate((0.7728924351279429,) * 3)
    audit = audit_16el_halfstep(arena.instance, candidate)
    assert 0 <= 0.03 - audit["tip"] < 1e-15 and audit["feasible"]


def test_ten_arm_smoke():
    arena = WingArena(WingInstance(V_req=145))
    runs = run_all_arms(arena, instance_id="wing-smoke", seed=1234, cpu_deadline_sec=0.8)
    assert tuple(runs) == ARM_NAMES and len(runs) == 10
    bounds = {b.box_id: arena.compute_box_bound(b, (), np.random.default_rng(1)).upper_bound
              for b in arena.get_boxes()}
    for arm, result in runs.items():
        ledger = result.ledger
        assert all(isfinite(v) and v >= 0 for v in asdict(ledger).values())
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec == 0.8
        assert ledger.n_evals == ledger.n_base_evals + ledger.n_lift_evals == len(result.trace) > 0
        assert all(isfinite(row["objective"]) and 0 <= row["cpu_sec"] <= 0.8
                   for row in result.trace)
        assert isfinite(result.returned_value) and ledger.n_unknowns == 0
        assert ledger.n_false_cut_flags == ledger.n_cuts == 0
        assert result.best_verified_value is None and not result.pruned_box_ids
        assert len(result.cuts) == ledger.n_shadow_cuts
        for cut in result.cuts:
            assert cut.shadow_only and cut.status == CertStatus.NUMERICAL
            assert bounds[cut.box_id] == cut.upper_bound < cut.incumbent_value
            assert isfinite(cut.incumbent_value)
        if result.feasible:
            ev = arena.evaluate(result.best_numerical_candidate, extract_cert=False)
            assert ev.feasible and ev.objective == result.returned_value
        if arm in ("P_feasible_first", "D_domain_rival"):
            assert result.feasible and ledger.n_evals > 1
    assert runs["P_feasible_first"].ledger.n_lift_evals > 0
    assert runs["M_full"].ledger.cert_sec > 0
    assert runs["M_no_res_fb"].ledger.proof_sec == 0
