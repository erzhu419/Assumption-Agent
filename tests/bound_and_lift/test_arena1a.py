"""Fast open–open heater regressions and an exhaustive finite cut audit."""
import math
import time
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from itertools import combinations, pairwise, product
from unittest.mock import patch

import numpy as np
import pytest

from bound_and_lift.arenas import arena1a_rijke as rijke
from bound_and_lift.arenas.arena1a_rijke import (
    RijkeArena, RijkeBox, RijkeInstance, audit_n16_and_kicks,
    certify_rijke_feasible, generate_instances, rijke_matrix, spectral_abscissa,
)
from bound_and_lift.core import interval
from bound_and_lift.core.engine import run_all_arms, run_arm, verify_cuts_against_oracle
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
    with patch.object(interval, "verify_lyapunov_interval",
                      wraps=interval.verify_lyapunov_interval) as verify:
        ev = arena.evaluate(KIT)
        assert ev.feasible and ev.status == CertStatus.NUMERICAL
        verify.assert_not_called()
        status, lower, seconds = arena.certify_witness(KIT, ev)
        verify.assert_called_once()
        assert status == CertStatus.VERIFIED and lower <= ev.objective and seconds > 0
    assert arena.certify_witness(BARE, ev)[:2] == (CertStatus.UNKNOWN, None)
    assert certify_rijke_feasible(REFERENCE, BARE) == CertStatus.UNKNOWN
    for invalid in (replace(KIT, x=(.71, .25)), replace(KIT, support=("5", "5")),
                    replace(KIT, z={**KIT.z, "b_5": .51}), replace(KIT, z={})):
        assert not arena.evaluate(invalid).h_ok
        assert certify_rijke_feasible(REFERENCE, invalid) == CertStatus.UNKNOWN
    with patch.object(interval, "verify_lyapunov_interval", return_value=(False, -1.)):
        assert certify_rijke_feasible(REFERENCE, KIT) == CertStatus.NUMERICAL
    with patch.object(interval, "verify_lyapunov_interval", side_effect=TimeoutError):
        with patch.object(rijke.time, "process_time", side_effect=[1., 1.125]):
            assert arena.certify_witness(KIT, replace(ev, cpu_sec=10.)) == (
                CertStatus.NUMERICAL, None, .125)

    # Only the heat-release column varies with beta. The hull of the endpoints
    # therefore encloses the full reference interval, including the shift.
    low, high = (rijke._shifted_matrix(REFERENCE, replace(KIT, x=(q, .25)))
                 for q in (.699, .701))
    hull = [[(min(x[0], y[0]), max(x[1], y[1])) for x, y in zip(a, b)]
            for a, b in zip(low, high)]
    certified, margin = interval.verify_lyapunov_interval(hull)
    assert certified and margin > .74


def test_float32_cannot_escape_the_certified_ceiling():
    instance = RijkeInstance(tau_phys=.00045, Gamma=.5)
    box = RijkeBox(1.2, .06, q_frac=(.2, .33399999))
    arena = RijkeArena(instance, [box])
    spec, = arena.get_boxes()
    bound = arena.compute_box_bound(spec, [], np.random.default_rng(0))
    q = np.float32(.334)
    assert float(q) > box.q_frac[1]
    endpoint = box.candidate(box.q_frac[1], .25)
    for c in (box.candidate(q, .25), replace(endpoint, x=(q, .25))):
        assert not box.contains(c)
        ev = arena.evaluate(c)
        assert not ev.h_ok and ev.status == CertStatus.UNKNOWN
        assert certify_rijke_feasible(instance, c) == CertStatus.UNKNOWN
        assert arena.certify_witness(c, ev)[:2] == (CertStatus.UNKNOWN, None)

    # At the legal endpoint the exact cap/mass ratio is 670 W/kg.
    ev = arena.evaluate(endpoint)
    status, lower, _ = arena.certify_witness(endpoint, ev)
    assert status == bound.status == CertStatus.VERIFIED
    assert lower <= ev.objective <= 670*Fraction(".33399999") <= bound.upper_bound
    assert bound.upper_bound == spec.initial_upper_bound


def test_instance_snapshots_mutable_physics_for_contour_and_bound():
    delay, g = np.array(.00075), np.array(2.)
    instance = RijkeInstance(delay, g)
    box = RijkeBox(1.2, .06, (.279, .281), (.25, .25), max_ports=0)
    arena = RijkeArena(instance, [box])
    spec, = arena.get_boxes()
    c = box.candidate(.279, .25)
    before = arena.evaluate(c)
    row, = arena.prove_resource_rows(c, before.violation_cert)
    bound = arena.compute_box_bound(spec, [row], None)
    assert bound.status == CertStatus.VERIFIED and bound.upper_bound == -math.inf

    g[...] = .915
    delay[...] = .00045
    assert type(instance.tau_phys) is type(instance.Gamma) is float
    assert (instance.tau_phys, instance.Gamma) == (.00075, 2.)
    assert instance == RijkeInstance(Fraction(3, 4000), Decimal("2.0"))
    after = arena.evaluate(c)
    assert not after.feasible and after.extra == before.extra
    assert after.violation_cert.scope_fingerprint == spec.scope_fingerprint
    assert arena.compute_box_bound(spec, [row], None) == bound
    arena.reset_proof_cache()
    fresh, = arena.prove_resource_rows(c, after.violation_cert)
    assert replace(fresh, proof_sec=row.proof_sec) == row
    assert arena.compute_box_bound(spec, [fresh], None) == bound


@pytest.mark.parametrize("name", ["tau_phys", "Gamma"])
def test_instance_rejects_non_scalar_boolean_and_nonfinite_inputs(name):
    for value in (np.array([getattr(REFERENCE, name)]), True, np.bool_(True),
                  np.array(True), math.inf, -math.inf, math.nan):
        with pytest.raises((TypeError, ValueError)):
            RijkeInstance(**{name: value})


def test_normalize_raw_candidate_and_port_coordinates_before_arithmetic():
    box = RijkeBox(1.2, .06)
    arena = RijkeArena(RijkeInstance(.00045, .5), [box])
    q, xi, w, zeta, b = map(np.float32, (.334, .27, 1.05, .12, .45))
    c = box.candidate(q, xi, {"5": (w, zeta, b)})
    assert all(type(v) is float for v in (*c.x, *c.z.values()))
    raw = replace(c, x=(q, xi), z={"omega_pi_5": w, "zeta_5": zeta, "b_5": b})
    expected, observed = arena.evaluate(c), arena.evaluate(raw)
    assert observed.feasible and observed.candidate_id == expected.candidate_id
    assert observed.extra == expected.extra and observed.objective == expected.objective
    assert arena.certify_witness(raw, observed)[:2] == (CertStatus.VERIFIED, expected.objective)
    for bad in (replace(raw, x=(q, np.float32(.4))),
                replace(raw, z={**raw.z, "omega_pi_5": np.float32(.7)}),
                replace(raw, z={**raw.z, "zeta_5": np.float32(.2)}),
                replace(raw, z={**raw.z, "b_5": np.float32(.6)})):
        assert not box.contains(bad) and not arena.evaluate(bad).h_ok
        assert certify_rijke_feasible(arena.instance, bad) == CertStatus.UNKNOWN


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
    assert cert.scope_fingerprint == spec.scope_fingerprint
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
    assert row.excluded_supports == cert.excluded_supports == ((), ("1",), ("2",), ("8",), ("9",))
    assert [round(1000/row.coeffs[str(j)]) for j in range(1, 10)] == [
        1077, 254, 132, 94, 81, 90, 127, 267, 982,
    ]
    assert math.isclose(1/max(row.coeffs.values()), .081)
    bound = arena.compute_box_bound(spec, [row, cached], rng)
    assert bound.status == CertStatus.VERIFIED
    assert math.ceil(1000*bound.upper_bound) == 553984
    witness = arena.evaluate(KIT)
    assert witness.feasible and witness.status == CertStatus.NUMERICAL
    status, lower, _ = arena.certify_witness(KIT, witness)
    assert status == CertStatus.VERIFIED and math.floor(1000*lower) == 536448
    assert lower <= witness.objective <= bound.upper_bound < spec.initial_upper_bound

    # A different gain inside the reference comparison interval produces the
    # same coefficients and box ID. Only the scope distinguishes these rows.
    foreign = RijkeArena(replace(REFERENCE, Gamma=1.00001), [FIXED])
    other_spec, = foreign.get_boxes()
    other_row, = foreign.prove_resource_rows(BARE, foreign.evaluate(BARE).violation_cert)
    assert other_row.box_id == row.box_id and other_row.coeffs == row.coeffs
    assert row.scope_fingerprint == spec.scope_fingerprint != other_row.scope_fingerprint
    assert len(bytes.fromhex(spec.scope_fingerprint)) == 32
    for record in (row, spec):
        with pytest.raises(AttributeError):
            record.scope_fingerprint = other_row.scope_fingerprint
    for invalid in (other_row, replace(row, scope_fingerprint=""),
                    replace(row, status=CertStatus.NUMERICAL), replace(row, coeffs={"5": .01})):
        assert arena.compute_box_bound(spec, [invalid], rng).upper_bound == spec.initial_upper_bound
    replay = arena.compute_box_bound(other_spec, [other_row], rng)
    assert replay.upper_bound == spec.initial_upper_bound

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
    assert ev.feasible and ev.status == CertStatus.NUMERICAL
    assert arena.certify_witness(repaired, ev)[0] == CertStatus.VERIFIED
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

    assert arena.get_boxes() == [spec]
    assert arena.evaluate(right).violation_cert.status == CertStatus.VERIFIED
    arena.reset_proof_cache()
    cert = arena.evaluate(right).violation_cert
    with patch.object(rijke, "_prove_contour", side_effect=TimeoutError):
        assert arena.prove_resource_rows(right, cert) == ()
    assert cert.status == CertStatus.UNKNOWN and cert.excluded_supports == ()


def test_proof_scope_distinguishes_adjacent_endpoints_and_device_limits():
    boxes = [FIXED, replace(FIXED, q_frac=(.7, math.nextafter(.7, 1.))),
             replace(FIXED, xi_f=(.25, math.nextafter(.25, 1.))),
             replace(FIXED, L=.8), replace(FIXED, D=.04), replace(FIXED, max_ports=2),
             replace(FIXED, omega_pi=(1., 1.1)), replace(FIXED, zeta=(.12, .13)),
             replace(FIXED, b=(.1, .6))]
    scopes = [s.scope_fingerprint for s in RijkeArena(REFERENCE, boxes).get_boxes()]
    assert len(set(scopes)) == len(boxes)
    same, = RijkeArena(REFERENCE, [FIXED]).get_boxes()
    other, = RijkeArena(replace(REFERENCE, tau_phys=.0006), [FIXED]).get_boxes()
    assert same.scope_fingerprint == scopes[0] != other.scope_fingerprint


def test_infeasibility_cannot_follow_a_change_of_instance():
    box = RijkeBox(1.2, .06, (.28, .28), (.25, .25), max_ports=0)
    c = box.candidate(.28, .25)
    rng = np.random.default_rng(0)
    source = RijkeArena(RijkeInstance(.00075, 2.), [box])
    spec, = source.get_boxes()
    row, = source.prove_resource_rows(c, source.evaluate(c).violation_cert)
    assert source.compute_box_bound(spec, [row], rng).upper_bound == -math.inf

    target = RijkeArena(RijkeInstance(.00045, .5), [box])
    with pytest.raises(AttributeError):
        source.instance = target.instance
    local, = target.get_boxes()
    ev = target.evaluate(c)
    assert ev.feasible and local.scope_fingerprint != row.scope_fingerprint
    assert target.compute_box_bound(local, [row], rng).upper_bound == local.initial_upper_bound
    assert ev.objective <= local.initial_upper_bound


@pytest.mark.parametrize("arm", ["M_full", "M_no_res_fb"])
def test_foreign_violation_certificate_cannot_close_a_live_box(monkeypatch, arm):
    box = RijkeBox(1.2, .06, (.279, .281), (.25, .25), max_ports=0)
    source = RijkeArena(RijkeInstance(.00075, 2.), [box])
    target = RijkeArena(RijkeInstance(.00075, .915), [box])
    first = box.candidate(.2807899454815797, .25)
    cert = source.evaluate(first).violation_cert
    source.prove_resource_rows(first, cert)
    assert cert.status == CertStatus.VERIFIED and cert.excluded_supports == ((),)
    assert cert.scope_fingerprint != target.get_boxes()[0].scope_fingerprint
    legal = box.candidate(.279, .25)
    assert target.certify_witness(legal, target.evaluate(legal))[0] == CertStatus.VERIFIED

    evaluate = target.evaluate
    now = 0.

    def replay(candidate, extract_cert=True):
        nonlocal now
        ev = evaluate(candidate, extract_cert)
        if now == 0.:
            assert candidate == first and not ev.feasible
            ev.violation_cert = cert
        now += .06  # Only the first observation completes within budget.
        return ev

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(target, "evaluate", replay)
    run = run_arm(target, arm, instance_id="replay", seed=0, cpu_deadline_sec=.1)
    assert run.ledger.n_evals == 1 and run.ledger.n_rejected_foreign_rows > 0
    assert not run.cuts and not run.pruned_box_ids and not run.resource_rows
    assert run.extra["frontier"] == {box.box_id: ((),)}


def test_diameter_dominance_at_both_mass_endpoints():
    specs = RijkeArena(REFERENCE, subdivide_q_xi=False).get_boxes()
    assert [(s.metadata["L"], s.metadata["D"]) for s in specs] == [
        (.8, .06), (1., .06), (1.2, .06)]
    # Q_max(.06)*(m0(D)+m) - Q_max(D)*(m0(.06)+m) is affine in m.
    # q_frac is positive and the same dynamics apply at every diameter.
    for length in (.8, 1., 1.2):
        heat, mass = rijke._physical(RijkeBox(length, .06))
        for diameter in (.04, .08):
            other_heat, other_mass = rijke._physical(RijkeBox(length, diameter))
            for added in (interval.Z(0), interval.Z(".072")):
                advantage = heat*(other_mass + added) - other_heat*(mass + added)
                assert advantage.x[0] > 0


def test_draws_classes_and_physical_bounds():
    draws = generate_instances("dev", 5, 42)
    assert draws == generate_instances("dev", 5, 42)
    assert {(d.tau_phys, d.Gamma) for d in draws}.isdisjoint(
        (d.tau_phys, d.Gamma) for d in generate_instances("dev_alt", 5, seed=42))
    assert all(.45e-3 <= d.tau_phys <= .75e-3 and .5 <= d.Gamma <= 2. for d in draws)
    arena = RijkeArena(draws[0], screen_dominated=False, subdivide_q_xi=False)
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


@pytest.mark.parametrize("completion", [.100, .105])
def test_rival_deadline_accounting_matches_null_arm(monkeypatch, completion):
    box = RijkeBox(1.2, .06, (.28, .28), (.25, .25), max_ports=0)
    arena = RijkeArena(RijkeInstance(.00045, .5), [box])
    c = box.candidate(.28, .25)
    evaluate = arena.evaluate

    def timed_evaluate(candidate, extract_cert=True):
        nonlocal now
        assert now == 0. and candidate == c
        ev = evaluate(candidate, extract_cert)
        assert ev.feasible
        now = ev.cpu_sec = completion
        return ev

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(arena, "evaluate", timed_evaluate)
    monkeypatch.setattr(rijke, "_sqp", lambda *args: c)
    for arm in ("B1_null_only", "P_feasible_first", "D_domain_rival"):
        now = 0.
        run = run_arm(arena, arm, instance_id="deadline", seed=1, cpu_deadline_sec=.1)
        assert run.ledger.eval_base_sec == .1 and run.ledger.opt_overhead_sec == 0
        assert run.ledger.overrun_cpu_sec == pytest.approx(completion - .1)
        if completion == .1:
            assert run.ledger.n_evals == 1 and run.first_feasible_cpu_sec == .1
            assert run.returned_candidate == c and run.returned_value == pytest.approx(187.6)
        else:
            assert run.ledger.n_evals == 0 and not run.feasible


def _finite_feasible(box, instance=REFERENCE):
    """Independent point-box enumeration with a block assembly of the linear ODE."""
    assert all(lo == hi for lo, hi in box.ranges)
    q, xi, w, zeta, b = [lo for lo, _ in box.ranges]
    omega = w*math.pi
    j = np.arange(1, 9)
    k = math.pi*j
    rate = 12*box.L/(343*float(instance.tau_phys))
    A = np.zeros((28, 28))
    A[:8, 8:16], A[8:16, :8] = -np.diag(k), np.diag(k)
    A[8:16, 8:16] = np.diag(-.1*j*j - .06*np.sqrt(j))
    A[8:16, 27] = instance.Gamma*q*math.sqrt(1.5)*np.sin(k*xi)
    A[16, :8] = rate*math.sqrt(2)*np.cos(k*xi)
    A[16:, 16:] = -rate*np.diff(np.eye(13), axis=0)[:, 1:]
    # High precision avoids mistaking float summation error for an invalid bound.
    pi = Decimal("3.141592653589793238462643383279502884")
    L, D, q, b_dec = (Decimal(str(v)) for v in (box.L, box.D, q, b))
    heat = q*min(Decimal(500), Decimal("1.2")*2*pi*D**2*1005*60/4)
    mass = Decimal("2.7")*pi*D*L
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
                yield tuple(map(str, sites)), heat/(mass+count*b_dec**2/10)


def test_default_dev_cover_and_verified_rows():
    instance, = generate_instances("dev", 1, 0)
    arena = RijkeArena(instance)
    specs = arena.get_boxes()
    assert len(specs) <= 36
    assert {s.metadata["D"] for s in specs} == {.06}
    assert {s.metadata["L"] for s in specs} == {.8, 1., 1.2}
    assert len({s.scope_fingerprint for s in specs}) == len(specs)
    # Every elementary rectangle between consecutive endpoints has one
    # owner. Closed tiles cover their common edges as well.
    for length in (.8, 1., 1.2):
        tiles = [s.metadata for s in specs if s.metadata["L"] == length]
        qs = sorted({q for t in tiles for q in t["q_frac"]})
        xis = sorted({xi for t in tiles for xi in t["xi_f"]})
        assert (qs[0], qs[-1], xis[0], xis[-1]) == (.2, 1., .15, .4)
        for (q0, q1), (x0, x1) in product(pairwise(qs), pairwise(xis)):
            assert sum(t["q_frac"][0] <= q0 < q1 <= t["q_frac"][1] and
                       t["xi_f"][0] <= x0 < x1 <= t["xi_f"][1] for t in tiles) == 1

    rng = np.random.default_rng(0)
    verified = 0
    for spec in specs:
        box = rijke._region(spec.box_id)
        assert box.ranges[2:] == ((.7, 3.3), (.04, .2), (.1, .6))
        assert spec.supports == rijke.SUPPORTS
        c = box.candidate(sum(box.q_frac)/2, sum(box.xi_f)/2)
        cert = arena.evaluate(c).violation_cert
        if cert is None:
            continue
        rows = arena.prove_resource_rows(c, cert)
        if not rows:
            assert cert.status == CertStatus.UNKNOWN and not cert.excluded_supports
        for row in rows:
            assert row.status == cert.status == CertStatus.VERIFIED
            assert row.scope_fingerprint == spec.scope_fingerprint
            assert row.excluded_supports == cert.excluded_supports and () in row.excluded_supports
            bound = arena.compute_box_bound(spec, [row], rng)
            assert bound.status == CertStatus.VERIFIED
            assert bound.upper_bound < spec.initial_upper_bound
            # Independently enumerate all 46 supports at each corner with
            # tuned devices. Every corner must have a surviving feasible lift.
            for q, xi in product(box.q_frac, box.xi_f):
                point = replace(box, q_frac=(q, q), xi_f=(xi, xi), omega_pi=(1.05, 1.05),
                                zeta=(.16, .16), b=(.6, .6))
                feasible = list(_finite_feasible(point, instance))
                assert feasible
                for support, objective in feasible:
                    assert support not in row.excluded_supports
                    lhs = sum(Fraction(row.coeffs[j])*Fraction(".6")**2 for j in support)
                    assert lhs >= row.rhs and objective <= Decimal.from_float(bound.upper_bound)
            verified += 1
    assert verified >= 1


def test_ten_arm_finite_oracle_smoke():
    top = replace(FIXED, max_ports=2, b=(.5, .5))
    regions = [top, replace(top, L=.8, q_frac=(.2, .2), xi_f=(.4, .4)),
               replace(top, L=1.2, D=.04, q_frac=(.25, .25), xi_f=(.4, .4))]
    oracle = {b.box_id: max((float(v) for _, v in _finite_feasible(b)), default=-math.inf)
              for b in regions}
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
        assert ledger.n_rejected_foreign_rows == 0
        assert all(t["status"] == CertStatus.NUMERICAL for t in result.trace)
        assert all(math.isfinite(t["objective"]) and 0 <= t["cpu_sec"] <= .5 for t in result.trace)
        assert all(math.isfinite(c.upper_bound) and math.isfinite(c.incumbent_value)
                   for c in result.cuts)
        audit = verify_cuts_against_oracle(result, oracle)
        assert audit["n_checked"] == ledger.n_cuts
        assert audit["n_invalid_bounds"] == audit["n_false_cuts"] == 0
        assert ledger.n_false_cut_flags == 0
        if name in ("A1_bound_only", "M_full", "M_no_res_fb", "M_frozen_inc"):
            assert ledger.proof_sec > 0 and result.best_verified_value is not None
            assert result.best_verified_value <= result.returned_value
        else:
            assert ledger.proof_sec == 0 and result.best_verified_value is None
        if name not in ("M_full", "M_frozen_inc"):
            assert ledger.n_resource_rows == 0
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
