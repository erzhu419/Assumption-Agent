"""Fast open–open heater regressions and an exhaustive finite cut audit."""
import math
import time
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from unittest.mock import patch

import numpy as np

from bound_and_lift.arenas import arena1a_rijke as rijke
from bound_and_lift.arenas.arena1a_rijke import (
    RijkeArena, RijkeBox, RijkeInstance, audit_n16_and_kicks,
    certify_rijke_feasible, generate_instances, rijke_matrix, spectral_abscissa,
)
from bound_and_lift.core import interval
from bound_and_lift.core.engine import run_all_arms, verify_cuts_against_oracle
from bound_and_lift.core.types import ARM_NAMES, CertStatus

REFERENCE = RijkeInstance()
FIXED = RijkeBox(1., .06, (.7, .7), (.25, .25), max_ports=1,
                 omega_pi=(1., 1.), zeta=(.12, .12), b=(.1, .5))
BARE = FIXED.candidate(.7, .25)
KIT = FIXED.candidate(.7, .25, {"5": (1., .12, .5)})


def test_phase0_linearization_and_passive_energy():
    ports = [(.5, math.pi, .12, .5)]
    cases = [rijke_matrix(beta=0), rijke_matrix(), rijke_matrix(ports=ports),
             rijke_matrix(n=16, ports=ports)]
    assert [len(A) for A in cases] == [28, 28, 30, 46]
    np.testing.assert_allclose([spectral_abscissa(A) for A in cases],
                               [-.08, .1056506, -.0442385, -.0458877], atol=5e-8, rtol=0)
    A = rijke_matrix(beta=0, ports=ports + [(.3, 2*math.pi, .08, .25)])
    E = np.diag([1.]*16 + [0.]*12 + [math.pi**2, 1., (2*math.pi)**2, 1.])
    assert np.linalg.eigvalsh(A.T @ E + E @ A).max() < 1e-12
    assert np.allclose(A[16:28, 16:28], 60*(np.eye(12, k=-1) - np.eye(12)))


def test_witness_and_inconclusive_verification():
    arena = RijkeArena(REFERENCE, [FIXED])
    assert certify_rijke_feasible(REFERENCE, KIT) == CertStatus.VERIFIED
    assert certify_rijke_feasible(REFERENCE, BARE) == CertStatus.UNKNOWN
    for invalid in (replace(KIT, x=(.71, .25)), replace(KIT, support=("5", "5")),
                    replace(KIT, z={**KIT.z, "b_5": .51}), replace(KIT, z={})):
        assert not arena.evaluate(invalid).h_ok
        assert certify_rijke_feasible(REFERENCE, invalid) == CertStatus.UNKNOWN
    with patch.object(interval, "verify_lyapunov_interval", return_value=(False, -1.)):
        assert certify_rijke_feasible(REFERENCE, KIT) == CertStatus.NUMERICAL
    with patch.object(interval, "verify_lyapunov_interval", side_effect=TimeoutError):
        result = arena.evaluate(KIT)
        assert result.feasible and result.status == CertStatus.NUMERICAL

    # Only the heat-release column varies with beta. The hull of the endpoints
    # therefore encloses the full reference interval, including the shift.
    low, high = (rijke._shifted_matrix(REFERENCE, replace(KIT, x=(q, .25)))
                 for q in (.699, .701))
    hull = [[(min(x[0], y[0]), max(x[1], y[1])) for x, y in zip(a, b)]
            for a, b in zip(low, high)]
    certified, margin = interval.verify_lyapunov_interval(hull)
    assert certified and margin > .74


def test_phase0_directional_cut_scope_and_cache():
    rng = np.random.default_rng(1)
    full = RijkeBox(1., .06)
    pair = replace(FIXED, max_ports=2, omega_pi=(.7, 3.3), zeta=(.04, .2), b=(.1, .6))
    arena = RijkeArena(REFERENCE, [FIXED, full, pair])
    spec, wide, two = arena.get_boxes()
    assert math.isclose(spec.initial_upper_bound, 562.800)
    assert arena.evaluate(BARE, extract_cert=False).violation_cert is None
    ev = arena.evaluate(BARE)
    assert not ev.feasible and math.isclose(ev.extra["alpha"], .1056506, abs_tol=5e-8)
    cert = ev.violation_cert
    assert cert.status == CertStatus.NUMERICAL and cert.cert_sec > 0
    assert not cert.excluded_supports and not cert.resource_rows
    assert max(cert.ranking_scores, key=cert.ranking_scores.get) == "5"

    with patch.object(rijke, "_prove_contour", wraps=rijke._prove_contour) as prove:
        row, = arena.prove_resource_rows(BARE, cert)
        cached, = arena.prove_resource_rows(BARE, cert)
        assert prove.call_count == 1
    assert row.status == cert.status == CertStatus.VERIFIED
    assert row.proof_sec > 0 and 0 <= cached.proof_sec < row.proof_sec
    assert row.box_id == spec.box_id and row.rhs == 1 and row.a0 == 0
    assert "512 edge boxes" in row.notes and "squared ratio <= 0.457" in row.notes
    assert "modulus alone excludes ports ('1', '9')" in row.notes
    assert cert.excluded_supports == ((), ("1",), ("2",), ("8",), ("9",))
    assert [round(1000/row.coeffs[str(j)]) for j in range(1, 10)] == [
        1077, 254, 132, 94, 81, 90, 127, 267, 982,
    ]
    assert math.isclose(1/max(row.coeffs.values()), .081)
    bound = arena.compute_box_bound(spec, [row, cached], rng)
    assert bound.status == CertStatus.VERIFIED
    assert math.ceil(1000*bound.upper_bound) == 553984
    witness = arena.evaluate(KIT)
    assert witness.feasible and witness.status == CertStatus.VERIFIED
    assert math.floor(1000*witness.objective) == 536448
    assert witness.objective <= bound.upper_bound < spec.initial_upper_bound
    for invalid in (replace(row, status=CertStatus.NUMERICAL), replace(row, coeffs={"5": .01})):
        assert arena.compute_box_bound(spec, [invalid], rng).upper_bound == spec.initial_upper_bound

    # Even identical x, L and D cannot transfer a proof to a different family.
    for other in (wide, two):
        assert arena.compute_box_bound(other, [row], rng).upper_bound == other.initial_upper_bound
    c = full.candidate(.7, .25)
    cert = arena.evaluate(c).violation_cert
    assert arena.prove_resource_rows(c, cert) == ()
    assert cert.status == CertStatus.UNKNOWN and not cert.excluded_supports
    c = pair.candidate(.7, .25)
    cert = arena.evaluate(c).violation_cert
    joint, = arena.prove_resource_rows(c, cert)
    assert joint.status == CertStatus.VERIFIED and cert.excluded_supports == ((),)
    joint_bound = arena.compute_box_bound(two, [joint], rng).upper_bound
    repaired = pair.candidate(.7, .25, {"4": (1., .12, .3), "5": (1., .12, .5)})
    ev = arena.evaluate(repaired)
    assert ev.feasible and ev.status == CertStatus.VERIFIED
    assert ev.objective < joint_bound < two.initial_upper_bound
    assert bound.upper_bound < joint_bound


def test_nonpoint_box_and_inconclusive_proposal():
    region = RijkeBox(1., .06, (.689, .691), (.249, .251))
    # One contour covers both endpoints. An almost identical point outside
    # this region must not acquire a row even if its rounded coordinates agree.
    arena = RijkeArena(REFERENCE, [region])
    spec, = arena.get_boxes()
    left = region.candidate(.689, .249)
    right = region.candidate(.691, .251)
    cert = arena.evaluate(left).violation_cert
    row, = arena.prove_resource_rows(left, cert)
    assert row.status == CertStatus.VERIFIED
    with patch.object(rijke, "_prove_contour", side_effect=AssertionError):
        other, = arena.prove_resource_rows(right, arena.evaluate(right).violation_cert)
        assert other.coeffs == row.coeffs
        outside = region.candidate(.6910000000001, .251)
        assert arena.prove_resource_rows(outside, cert) == ()
    assert arena.compute_box_bound(spec, [row], np.random.default_rng(1)).upper_bound < (
        spec.initial_upper_bound)

    arena.get_boxes()  # a new arm has no access to the preceding proof
    cert = arena.evaluate(right).violation_cert
    with patch.object(rijke, "_prove_contour", side_effect=TimeoutError):
        assert arena.prove_resource_rows(right, cert) == ()
    assert cert.status == CertStatus.UNKNOWN and cert.excluded_supports == ()


def test_draws_classes_and_physical_bounds():
    draws = generate_instances("dev", 5, 42)
    assert draws == generate_instances("dev", 5, 42)
    assert [(d.tau_phys, d.Gamma) for d in draws] != [
        (d.tau_phys, d.Gamma) for d in generate_instances("eval", 5, 42)]
    assert all(.45e-3 <= d.tau_phys <= .75e-3 and .5 <= d.Gamma <= 2. for d in draws)
    arena = RijkeArena(draws[0])
    specs = arena.get_boxes()
    assert len(specs) == len({s.class_id for s in specs}) == 9
    rng = np.random.default_rng(199)
    feasible = 0
    for spec in specs:
        L, D = spec.metadata["L"], spec.metadata["D"]
        qmax = min(500., 1.2*2*math.pi*D**2*1005*60/4)
        mass = 2700*math.pi*D*L*.001
        assert len(set(spec.supports)) == 46 and () in spec.supports
        assert spec.upper_bound_status == CertStatus.VERIFIED
        assert math.isclose(spec.initial_upper_bound, qmax/mass)
        for idx in (0, 5, 19, 43, rng.integers(46)):
            c = arena.sample_candidate(spec, spec.supports[idx], rng)
            ev = arena.evaluate(c, extract_cert=False)
            added = sum(.1*c.z[f"b_{j}"]**2 for j in c.support)
            assert ev.h_ok and math.isclose(ev.objective, qmax*c.x[0]/(mass+added))
            assert 0 < ev.objective <= spec.initial_upper_bound
            assert ev.lift_cost >= 0
            feasible += int(ev.feasible)
    assert feasible > 0


def test_rational_boundary_and_cluster_fallback():
    box = RijkeBox(1., .06)
    c = box.candidate(Fraction(1, 5), Fraction(2, 5))
    assert certify_rijke_feasible(REFERENCE, c) == CertStatus.VERIFIED
    with patch.object(rijke, "_simple", return_value=False):
        cert = RijkeArena(REFERENCE, [FIXED]).evaluate(BARE).violation_cert
        assert len(cert.ranking_scores) == 9
        assert all(math.isfinite(v) for v in cert.ranking_scores.values())
        assert cert.status == CertStatus.NUMERICAL and cert.excluded_supports == ()


def test_adjoint_sqp_derivatives_and_deadlines():
    box = RijkeBox(.8, .06)
    x = np.array([.63, .31, 1.1, .13, .36, 1.8, .14, .24])
    support = ("3", "6")
    c = rijke._unpack(box, support, x)
    values, grad = rijke._pole_jacobian(REFERENCE, c, time.process_time()+1)
    for col in range(len(x)):
        step = np.zeros_like(x)
        step[col] = 1e-6
        poles = []
        for point in (x+step, x-step):
            A = rijke._matrix(REFERENCE, rijke._unpack(box, support, point))
            poles.append(np.sort(np.linalg.eigvals(A).real)[::-1][:len(values)])
        np.testing.assert_allclose(grad[:, col], (poles[0]-poles[1])/2e-6, atol=1e-6)
    arena = RijkeArena(REFERENCE, [box])
    rng = np.random.default_rng(1)
    assert not list(arena.run_feasible_first(0, rng))
    assert not list(arena.run_domain_rival(0, rng, {box.box_id: 1000.}))


def _finite_optimum(box):
    """Independent point-box enumeration with a block assembly of the linear ODE."""
    assert all(lo == hi for lo, hi in box.ranges)
    q, xi, w, zeta, b = [lo for lo, _ in box.ranges]
    omega = w*math.pi
    j = np.arange(1, 9)
    k = math.pi*j
    rate = 60*box.L
    A = np.zeros((28, 28))
    A[:8, 8:16], A[8:16, :8] = -np.diag(k), np.diag(k)
    A[8:16, 8:16] = np.diag(-.1*j*j - .06*np.sqrt(j))
    A[8:16, 27] = q*math.sqrt(1.5)*np.sin(k*xi)
    A[16, :8] = rate*math.sqrt(2)*np.cos(k*xi)
    A[16:, 16:] = -rate*np.diff(np.eye(13), axis=0)[:, 1:]
    # High precision avoids mistaking float summation error for an invalid bound.
    pi = Decimal("3.141592653589793238462643383279502884")
    L, D, q, b_dec = (Decimal(str(v)) for v in (box.L, box.D, q, b))
    heat = q*min(Decimal(500), Decimal("1.2")*2*pi*D**2*1005*60/4)
    mass = Decimal("2.7")*pi*D*L
    optimum = -math.inf
    for count in range(box.max_ports+1):
        for sites in combinations(range(1, 10), count):
            B = np.pad(A, ((0, 2*count), (0, 2*count)))
            for i, site in enumerate(sites):
                y = 29+2*i
                B[y, 8:16] = b*math.sqrt(2)*np.sin(k*site/10)
                B[8:16, y] = -B[y, 8:16]
                B[y-1, y], B[y, y-1], B[y, y] = 1, -omega**2, -2*zeta*omega
            alpha = np.linalg.eigvals(B).real.max()
            assert abs(alpha+.01) > 1e-7
            if alpha <= -.01:
                optimum = max(optimum, float(heat/(mass+count*b_dec**2/10)))
    return optimum


def test_ten_arm_finite_oracle_smoke():
    top = replace(FIXED, max_ports=2, b=(.5, .5))
    regions = [top, replace(top, L=.8, q_frac=(.2, .2), xi_f=(.4, .4)),
               replace(top, L=1.2, D=.04, q_frac=(.25, .25), xi_f=(.4, .4))]
    oracle = {b.box_id: _finite_optimum(b) for b in regions}
    assert all(math.isfinite(v) for v in oracle.values())
    runs = run_all_arms(RijkeArena(REFERENCE, regions), instance_id="finite",
                        seed=42, cpu_deadline_sec=.5)
    assert tuple(runs) == ARM_NAMES and len(runs) == 10
    for name, result in runs.items():
        ledger = result.ledger
        assert math.isfinite(result.returned_value)
        assert all(math.isfinite(v) and v >= 0 for v in vars(ledger).values())
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec == .5
        assert ledger.n_evals == ledger.n_base_evals + ledger.n_lift_evals == len(result.trace)
        assert ledger.n_evals > 0 and ledger.n_resource_rows == len(result.resource_rows)
        assert all(math.isfinite(t["objective"]) and 0 <= t["cpu_sec"] <= .5 for t in result.trace)
        assert all(math.isfinite(c.upper_bound) and math.isfinite(c.incumbent_value)
                   for c in result.cuts)
        audit = verify_cuts_against_oracle(result, oracle)
        assert audit["n_checked"] == ledger.n_cuts
        assert audit["n_invalid_bounds"] == audit["n_false_cuts"] == 0
        assert ledger.n_false_cut_flags == 0
        if name not in ("M_full", "M_frozen_inc"):
            assert ledger.proof_sec == ledger.n_resource_rows == 0
    full = runs["M_full"]
    assert full.ledger.n_cuts > 0 and full.ledger.n_resource_rows > 0
    assert full.ledger.proof_sec > 0 and full.best_verified_value is not None
    assert runs["B1_null_only"].ledger.n_lift_evals == 0
    for name in ("P_feasible_first", "D_domain_rival"):
        assert runs[name].feasible and runs[name].ledger.n_lift_evals > 0
        assert len({step["support"] for step in runs[name].trace}) == 46


def test_n16_and_nonlinear_kicks():
    audit = audit_n16_and_kicks(REFERENCE, KIT)
    assert audit["status"] == CertStatus.NUMERICAL and audit["passed"]
    assert math.isclose(audit["alpha_n16"], -.0458877, abs_tol=5e-8)
    ratios = np.array(audit["tail_energy_ratios"])
    assert ratios.shape == (2, 8) and np.all((0 <= ratios) & (ratios < .01))
    with patch.object(rijke, "solve_ivp") as solve:
        solve.return_value.success = False
        failed = audit_n16_and_kicks(REFERENCE, KIT)
        assert failed["status"] == CertStatus.UNKNOWN and not failed["passed"]
