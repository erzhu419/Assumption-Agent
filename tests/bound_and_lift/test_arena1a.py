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
from bound_and_lift.core.types import (
    ARM_NAMES, BoxBound, CertStatus, CutLogEntry, DelegateEvent, RefinementResult,
)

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

    with (patch.object(rijke, "_prove_contour", wraps=rijke._prove_contour) as prove,
          patch.object(arena, "_contour_row", wraps=arena._contour_row) as build):
        row, = arena.prove_resource_rows(BARE, cert)
        cached, = arena.prove_resource_rows(BARE, cert)
        assert cached.proof_sec == 0. and cached == replace(row, proof_sec=0.)
        cached.coeffs.clear()
        cached.scope_meta["bad"] = 1
        cached.status = CertStatus.UNKNOWN
        cached, = arena.prove_resource_rows(BARE, cert)
        assert cached == replace(row, proof_sec=0.) and cached.coeffs is not row.coeffs
        assert prove.call_count == build.call_count == 1
    assert row.status == cert.status == CertStatus.VERIFIED
    assert row.proof_sec > 0 and 0 <= cached.proof_sec < row.proof_sec
    assert row.box_id == spec.box_id and row.rhs == 1 and row.a0 == 0
    assert "512 edge boxes" in row.notes and "squared ratio <= 0.457" in row.notes
    assert "modulus alone excludes ports ('1', '9')" in row.notes
    assert row.excluded_supports == cert.excluded_supports == ((), ("1",), ("2",), ("8",), ("9",))
    proof = arena._proofs[spec.scope_fingerprint]
    assert proof.exclusions(FIXED) is proof.exclusions(FIXED) is row.excluded_supports
    for support in row.excluded_supports:
        excluded = arena.support_bound(spec, support, [row])
        assert excluded.status == CertStatus.VERIFIED and excluded.upper_bound == -math.inf
    assert arena.support_bound(spec, (), []).upper_bound == spec.initial_upper_bound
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
    floor = arena.support_bound(spec, ("1",), [])
    assert math.isfinite(floor.upper_bound) and floor.upper_bound < spec.initial_upper_bound
    for invalid in (other_row, replace(row, scope_fingerprint=""), replace(row, box_id=wide.box_id),
                    replace(row, rhs=2.), replace(row, a0=1.),
                    replace(row, status=CertStatus.NUMERICAL), replace(row, coeffs={"5": .01})):
        assert arena.compute_box_bound(spec, [invalid], rng).upper_bound == spec.initial_upper_bound
        assert arena.support_bound(spec, ("1",), [invalid]) == floor
    assert arena.support_bound(other_spec, ("1",), [other_row]) == floor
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
    assert arena.support_bound(spec, (), [row]).upper_bound == spec.initial_upper_bound
    with patch.object(rijke, "_prove_contour", side_effect=TimeoutError) as prove:
        assert arena.prove_resource_rows(right, cert) == ()
        assert arena.prove_resource_rows(left, arena.evaluate(left).violation_cert) == ()
        prove.assert_called_once()
        arena.reset_proof_cache()
        assert arena.prove_resource_rows(right, cert) == ()
        assert prove.call_count == 2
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

    def replay(spec, support, *args, **kwargs):
        nonlocal now
        assert spec.box_id == first.box_id and support == first.support
        ev = evaluate(first, extract_cert=False)
        if now == 0.:
            assert not ev.feasible
            ev.violation_cert = cert
        now += .06  # Only the first observation completes within budget.
        return RefinementResult(first, ev)

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(target, "refine", replay)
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
    assert not list(arena.run_static_rival(0, rng, {box.box_id: 1000.}))
    spec, = arena.get_boxes()
    assert arena.refine(spec, support, c, 0., rng=rng) is None


def test_refine_reuses_endpoint_eigenpairs_and_defers_contour():
    arena = RijkeArena(REFERENCE, [FIXED])
    spec, = arena.get_boxes()
    with (patch.object(rijke, "_sqp", wraps=rijke._sqp) as solve,
          patch.object(rijke, "_pole_jacobian", wraps=rijke._pole_jacobian) as adjoint,
          patch.object(rijke, "_rank_ports", side_effect=AssertionError)):
        start = time.process_time()
        result = arena.refine(spec, (), BARE, .1)
        elapsed = time.process_time()-start
    solve.assert_called_once()
    assert adjoint.called and isinstance(result, RefinementResult)
    assert 0 < result.cpu_sec <= elapsed <= .1
    assert result.candidate == BARE and result.best_feasible_candidate is None
    ev, cache = result.eval_result, result.derivative_cache
    assert result.observations == ((BARE, ev),)
    offset, = result.observation_cpu_offsets
    assert 0 < offset <= result.cpu_sec
    assert not ev.feasible and ev.violation_cert is None
    assert result.failure_signature == (FIXED.box_id, (), (1.1,), "alpha")
    assert {"A", "values", "left", "right"} <= cache.keys()
    np.testing.assert_array_equal(cache["A"], rijke._matrix(REFERENCE, BARE))
    np.testing.assert_allclose(cache["A"] @ cache["right"], cache["right"]*cache["values"],
                               atol=1e-10)
    with (patch.object(rijke, "_prove_contour", side_effect=AssertionError),
          patch.object(rijke, "_matrix", side_effect=AssertionError),
          patch.object(rijke.linalg, "eig", side_effect=AssertionError),
          patch.object(np.linalg, "eigvals", side_effect=AssertionError)):
        cert = arena.extract_violation_cert(BARE, ev, cache)
    assert cert.status == CertStatus.NUMERICAL and cert.excluded_supports == ()
    assert max(cert.ranking_scores, key=cert.ranking_scores.get) == "5"
    row, = arena.prove_resource_rows(BARE, cert)
    with (patch.object(rijke, "_prove_contour", side_effect=AssertionError),
          patch.object(rijke.linalg, "eig", wraps=rijke.linalg.eig) as eig):
        fresh = arena.extract_violation_cert(BARE, ev)
        eig.assert_called_once()
        cached = arena.extract_violation_cert(BARE, ev, cache)
        eig.assert_called_once()
    assert fresh.ranking_scores == cached.ranking_scores == cert.ranking_scores
    assert cached.status == CertStatus.VERIFIED and cached.excluded_supports == row.excluded_supports


def test_refine_rejects_foreign_or_unidentified_derivative_cache():
    source = RijkeArena(REFERENCE, [FIXED])
    target = RijkeArena(replace(REFERENCE, Gamma=1.2), [FIXED])
    src, = source.get_boxes()
    dst, = target.get_boxes()
    cache = source.refine(src, (), BARE, .1).derivative_cache
    ev = target.evaluate(BARE, extract_cert=False)
    # The default instance ID and all design coordinates coincide across gains.
    assert cache["candidate_id"] == ev.candidate_id
    assert cache["scope_fingerprint"] == src.scope_fingerprint != dst.scope_fingerprint
    assert cache["values"].real.max() == pytest.approx(.105650626, abs=1e-9)
    assert ev.extra["alpha"] == pytest.approx(.144282647, abs=1e-9)
    unscoped = {k: v for k, v in cache.items() if k != "scope_fingerprint"}
    unidentified = {k: v for k, v in cache.items() if k != "candidate_id"}
    unidentified["scope_fingerprint"] = dst.scope_fingerprint
    for foreign in (cache, unscoped, unidentified, dict(unidentified, candidate_id="other")):
        with (patch.object(rijke, "_matrix", wraps=rijke._matrix) as matrix,
              patch.object(rijke.linalg, "eig", wraps=rijke.linalg.eig) as eig):
            cert = target.extract_violation_cert(BARE, ev, foreign)
        matrix.assert_called_once_with(target.instance, BARE)
        eig.assert_called_once()
        assert cert.scope_fingerprint == dst.scope_fingerprint
        assert max(v.real for v in cert.unstable_values) == pytest.approx(.144282647, abs=1e-9)
    assert cache["scope_fingerprint"] == src.scope_fingerprint


def test_refine_retains_feasible_seed_when_sqp_returns_a_different_unstable_endpoint(monkeypatch):
    arena = RijkeArena(REFERENCE, [FIXED])
    spec, = arena.get_boxes()
    weak = FIXED.candidate(.7, .25, {"5": (1., .12, .1)})
    now = 1.
    evaluate = arena._evaluate

    def timed_evaluate(*args, **kwargs):
        nonlocal now
        now += 1/64
        return evaluate(*args, **kwargs)

    def finish_at_weak_device(fun, x, **kwargs):
        assert x[:-1] == [.7, .25, 1., .12, .5]
        x[4] = .1  # The last adjoint evaluation was at the feasible seed.
        return rijke.optimize.OptimizeResult(x=x)

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(arena, "_evaluate", timed_evaluate)
    with patch.object(rijke.optimize, "minimize", side_effect=finish_at_weak_device):
        result = arena.refine(spec, KIT.support, KIT, .1, extract_cert=True)
    assert result.best_feasible_candidate == KIT and result.best_feasible_eval.feasible
    assert result.candidate == weak and not result.eval_result.feasible
    assert result.eval_result.violation_cert.unstable_values
    assert result.observations == ((weak, result.eval_result), (KIT, result.best_feasible_eval))
    assert result.observation_cpu_offsets == (1/64, 2/64)
    np.testing.assert_array_equal(result.derivative_cache["A"], rijke._matrix(REFERENCE, weak))


def test_refine_short_quantum_scores_seed_with_modes_before_cert_extraction(monkeypatch):
    arena = RijkeArena(REFERENCE, [FIXED])
    spec, = arena.get_boxes()
    # Only the reserved scoring time remains. The foreign support must also
    # be replaced by a start on the requested (here, singleton) design domain.
    monkeypatch.setattr(time, "process_time", lambda: 1.)
    with (patch.object(rijke.optimize, "minimize", side_effect=AssertionError),
          patch.object(rijke.linalg, "eig", wraps=rijke.linalg.eig) as eig):
        result = arena.refine(spec, (), KIT, .002, rng=np.random.default_rng(4), extract_cert=True)
        eig.assert_called_once()
    assert result.candidate == BARE
    assert result.failure_signature == (spec.box_id, (), (1.1,), "alpha")
    assert result.eval_result.violation_cert.unstable_values


def test_static_rival_charges_fresh_contour_and_skips_excluded_support():
    box = RijkeBox(1., .06, (.998, 1.), (.2499, .2501), max_ports=0)
    arena = RijkeArena(REFERENCE, [box])
    spec, = arena.get_boxes()
    bounds = {box.box_id: spec.initial_upper_bound}
    rng = np.random.default_rng(1)
    with (patch.object(rijke, "_prove_contour", wraps=rijke._prove_contour) as prove,
          patch.object(rijke, "_sqp", side_effect=AssertionError)):
        for _ in range(2):
            start = time.process_time()
            events = list(arena.run_static_rival(.25, rng, bounds))
            assert 0 < time.process_time()-start <= .25
            assert all(isinstance(event, DelegateEvent) for event in events)
            proof, = [event for event in events if event.proof_sec]
            row, = proof.resource_rows
            assert proof.proof_sec >= row.proof_sec > 0
            assert proof.excluded_supports == {box.box_id: ((),)}
            support_cut, = [cut for event in events for cut in event.support_cuts]
            box_cut, = [cut for event in events for cut in event.box_cuts]
            for cut in (support_cut, box_cut):
                assert isinstance(cut, CutLogEntry) and cut.status == CertStatus.VERIFIED
                assert cut.upper_bound == cut.incumbent_value == -math.inf
                assert cut.incumbent_witness_id is None and cut.proof_method
                assert cut.scope_fingerprint == spec.scope_fingerprint
                assert cut.proof_refs == (row.row_id,) and 0 < cut.timestamp_cpu_sec <= .25
            assert arena._proofs[spec.scope_fingerprint].exclusions(box) == ((),)
        assert prove.call_count == 2
    arena.reset_proof_cache()
    assert not arena._proofs and not arena._rows


def test_static_arm_reports_proof_witness_and_reduced_frontier():
    box = replace(FIXED, max_ports=2, b=(.5, .5))
    arena = RijkeArena(REFERENCE, [box])
    run = run_arm(arena, "D_static", instance_id=REFERENCE.instance_id, seed=0, cpu_deadline_sec=.6)
    assert run.ledger.n_rejected_foreign_rows == 0
    assert run.ledger.n_resource_rows == len(run.resource_rows) == 1
    row, = run.resource_rows
    assert run.ledger.proof_sec > row.proof_sec > 0
    assert run.best_verified_candidate is not None
    witness = arena.evaluate(run.best_verified_candidate)
    assert witness.feasible and run.best_verified_witness_id == witness.candidate_id
    assert run.best_verified_value == witness.objective == run.returned_value
    assert run.ledger.n_evals == len(run.trace) > 0
    # The contour excludes the null. The certified singleton beats every pair.
    assert row.excluded_supports == ((),)
    live = tuple(s for s in box.supports if len(s) == 1)
    assert run.extra["frontier"] == {box.box_id: live}
    assert run.ledger.n_support_cuts == len(box.supports) - len(live)
    assert {cut.support for cut in run.support_cuts} == set(box.supports) - set(live)
    assert all(cut.scope_fingerprint == row.scope_fingerprint for cut in run.support_cuts)


def test_static_arm_rejects_foreign_exclusions_and_witness():
    source = RijkeArena(REFERENCE, [FIXED])
    spec, = source.get_boxes()
    bounds = {spec.box_id: spec.initial_upper_bound}
    with patch.object(source, "_exchange", return_value=[(KIT, source.evaluate(KIT))]):
        events = [item for item in source.run_static_rival(3., np.random.default_rng(0), bounds)
                  if isinstance(item, DelegateEvent)]
    proof, = [event for event in events if event.excluded_supports]
    witness, = [event for event in events if event.witness_verified_value is not None]
    assert spec.scope_fingerprint and proof.box_scopes == {spec.box_id: spec.scope_fingerprint}
    assert witness.witness_scope_fingerprint == spec.scope_fingerprint
    assert proof.excluded_supports[spec.box_id] and witness.witness_candidate == KIT

    target = RijkeArena(replace(REFERENCE, Gamma=1.00001), [FIXED])
    local, = target.get_boxes()
    assert local.box_id == spec.box_id and local.scope_fingerprint != spec.scope_fingerprint
    # Replay standalone exclusions so no resource row can authorize them independently.
    replay = (replace(proof, resource_rows=()), witness)
    with patch.object(target, "run_static_rival", return_value=replay):
        run = run_arm(target, "D_static", instance_id="replay", seed=0, cpu_deadline_sec=.1)
    assert run.ledger.n_rejected_foreign_rows == len(proof.excluded_supports[spec.box_id]) + 1
    assert run.extra["frontier"] == {spec.box_id: FIXED.supports}
    assert not run.support_cuts and not run.feasible and run.best_verified_value is None


def test_invalid_contour_row_leaves_event_and_certificates_empty():
    arena = RijkeArena(RijkeInstance(Gamma=.5), [FIXED])
    spec, = arena.get_boxes()
    bounds = {spec.box_id: spec.initial_upper_bound}
    cert = arena.evaluate(BARE).violation_cert
    row, = arena.prove_resource_rows(BARE, cert)
    assert cert.excluded_supports == row.excluded_supports == ((),)

    for invalid in (replace(row, status=CertStatus.NUMERICAL), replace(row, box_id="other"),
                    replace(row, scope_fingerprint="")):
        with patch.object(arena, "_contour_row", return_value=invalid):
            event = next(arena.run_static_rival(1., np.random.default_rng(0), bounds))
        assert event.excluded_supports == {}
        # The same cached row must also fail both certificate paths.
        assert arena.evaluate(BARE).violation_cert.excluded_supports == ()
        previous = replace(cert)
        arena.prove_resource_rows(BARE, previous)
        assert previous.status == CertStatus.UNKNOWN and previous.excluded_supports == ()


def test_static_rival_aborts_partial_contour_at_deadline(monkeypatch):
    arena = RijkeArena(REFERENCE, [FIXED])
    spec, = arena.get_boxes()
    now = 0.
    edges = rijke._edge_offsets

    def slow_edges(width, n):
        nonlocal now
        for offset in edges(width, n):
            now += .025
            yield offset

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(rijke, "_edge_offsets", slow_edges)
    with patch.object(rijke, "_sqp", side_effect=AssertionError):
        event, = arena.run_static_rival(.1, np.random.default_rng(1),
                                        {spec.box_id: spec.initial_upper_bound})
    assert event == DelegateEvent(proof_sec=.1, excluded_supports={spec.box_id: ()},
                                  box_scopes={spec.box_id: spec.scope_fingerprint})
    assert now == .1 and arena._proofs[spec.scope_fingerprint] is None
    assert arena._rows[spec.scope_fingerprint] == ()


@pytest.mark.parametrize("status", [CertStatus.NUMERICAL, CertStatus.VERIFIED])
def test_static_rival_prunes_strictly_below_verified_incumbent_only(monkeypatch, status):
    box = RijkeBox(1.2, .06, (.2, .2), (.4, .4), max_ports=1)
    arena = RijkeArena(REFERENCE, [box])
    spec, = arena.get_boxes()
    best = arena.evaluate(box.candidate(.2, .4)).objective
    support_bound = arena.support_bound
    now = 0.
    certifications = []

    def bound(spec, support, rows):
        if support == ("1",):
            return BoxBound(best, CertStatus.VERIFIED)  # a tie must remain live
        if support == ("2",):
            return BoxBound(-math.inf, CertStatus.NUMERICAL)
        return support_bound(spec, support, rows)

    def solve(instance, region, support, start, bounds, stop):
        nonlocal now
        now += 1/64
        return rijke._unpack(region, support, start)

    def certify(c, ev):
        nonlocal now
        now += 1/64
        certifications.append(c)
        return status, ev.objective, 1/64

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(rijke, "_sqp", solve)
    monkeypatch.setattr(arena, "support_bound", bound)
    monkeypatch.setattr(arena, "certify_witness", certify)
    stream = list(arena.run_static_rival(.5, np.random.default_rng(0),
                                         {box.box_id: spec.initial_upper_bound}))
    runs = [item for item in stream if not isinstance(item, DelegateEvent)]
    assert now == .5 and runs[0][0].is_null and runs[0][1].feasible
    seen = {c.support for c, _ in runs}
    assert seen == ({(), ("1",), ("2",)} if status == CertStatus.VERIFIED else set(box.supports))
    events = [item for item in stream if isinstance(item, DelegateEvent)]
    assert certifications
    assert [event.proof_sec for event in events if event.proof_sec] == [1/64]*len(certifications)
    cuts = [cut for event in events for cut in event.support_cuts]
    assert len(cuts) == len(box.supports) - len(seen)
    assert {cut.support for cut in cuts} == set(box.supports) - seen
    assert all(cut.upper_bound < cut.incumbent_value == best
               and cut.incumbent_witness_id == runs[0][1].candidate_id for cut in cuts)
    witnesses = [event for event in events if event.witness_candidate is not None]
    assert len(witnesses) == int(status == CertStatus.VERIFIED)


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


@pytest.mark.parametrize("arm", ["D_static", "M_full"])
def test_foreign_contour_row_cannot_exclude_local_supports(arm):
    box = replace(FIXED, b=(.5, .5))
    bare = box.candidate(.7, .25)
    source = RijkeArena(RijkeInstance(Gamma=2.), [box])
    target = RijkeArena(RijkeInstance(Gamma=.5), [box])
    foreign, = source.prove_resource_rows(bare, source.evaluate(bare).violation_cert)
    spec, = target.get_boxes()
    assert foreign.status == CertStatus.VERIFIED and foreign.box_id == spec.box_id
    assert foreign.scope_fingerprint != spec.scope_fingerprint
    assert foreign.excluded_supports == ((), ("1",), ("2",), ("8",), ("9",))

    feasible = dict(_finite_feasible(box, target.instance))
    assert len(box.supports) == 10 and set(feasible) == set(box.supports) - {()}
    oracle = {box.box_id: float(max(feasible.values()))}
    support_oracle = {(box.box_id, s): float(feasible.get(s, -math.inf)) for s in box.supports}
    with patch.object(target, "_contour_row", return_value=foreign):
        run = run_arm(target, arm, instance_id="replay", seed=0, cpu_deadline_sec=.4)
    assert run.ledger.n_rejected_foreign_rows == 1 and not run.resource_rows
    audit = verify_cuts_against_oracle(run, oracle, support_oracle)
    assert audit["n_false_cuts"] == audit["n_invalid_bounds"] == run.ledger.n_false_cut_flags == 0
    assert run.ledger.n_support_cuts == 0 and not run.support_cuts
    assert run.extra["frontier"] == {box.box_id: box.supports}
    assert target.evaluate(bare).violation_cert.excluded_supports == ()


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


def _minimum_mass_at_vertex(coeffs, lo, hi):
    """Enumerate corners and intersections of the row plane with every box edge."""
    costs = []
    for vertex in product((lo, hi), repeat=len(coeffs)):
        lhs = sum((k*x for k, x in zip(coeffs, vertex)), Fraction())
        if lhs >= 1:
            costs.append(sum(vertex))
        for k, x in zip(coeffs, vertex):
            if k:
                delta = (1-lhs)/k
                if lo <= x+delta <= hi:
                    costs.append(sum(vertex)+delta)
    return min(costs)/10 if costs else None


def test_fractional_knapsack_dev_ceilings_match_exact_lp_vertices():
    reductions = []
    for instance in generate_instances("dev", 4, 0):
        arena = RijkeArena(instance)
        for spec in arena.get_boxes():
            region = rijke._region(spec.box_id)
            if region.q_frac[0] < .997:
                continue
            c = region.candidate(sum(region.q_frac)/2, sum(region.xi_f)/2)
            row, = arena.prove_resource_rows(c, arena.evaluate(c).violation_cert)
            lo, hi = (Fraction(str(v))**2 for v in region.b)
            for support in spec.supports:
                if not support:
                    continue
                coeffs = [Fraction(row.coeffs[j]) for j in support]
                mass = _minimum_mass_at_vertex(coeffs, lo, hi)
                assert mass is not None
                enclosure = rijke._objective_interval(region, region.q_frac[1], interval.Z(mass))
                tightened = arena.support_bound(spec, support, [row])
                assert tightened.status == CertStatus.VERIFIED
                assert tightened.rounding_enclosure == enclosure
                assert tightened.upper_bound == enclosure[1] and tightened.relaxation_residual == 0.
                floor = arena.support_bound(spec, support, [])
                assert floor.upper_bound == rijke._objective_interval(
                    region, region.q_frac[1], interval.Z(lo*len(support)/10))[1]
                reductions.append(floor.upper_bound - tightened.upper_bound)
    assert len(reductions) == 540 and sum(d > 0 for d in reductions) == 257
    assert max(reductions) == pytest.approx(10.7389, abs=.0001)


def test_ten_arm_finite_oracle_smoke():
    top = replace(FIXED, max_ports=2, b=(.5, .5))
    regions = [top, replace(top, L=.8, q_frac=(.2, .2), xi_f=(.4, .4)),
               replace(top, L=1.2, D=.04, q_frac=(.25, .25), xi_f=(.4, .4))]
    oracle, support_oracle = {}, {}
    for box in regions:
        feasible = dict(_finite_feasible(box))
        oracle[box.box_id] = max(map(float, feasible.values()), default=-math.inf)
        for support in box.supports:
            support_oracle[box.box_id, support] = float(feasible.get(support, -math.inf))
    assert all(math.isfinite(v) for v in oracle.values())
    runs = run_all_arms(RijkeArena(REFERENCE, regions), instance_id="finite",
                        seed=42, cpu_deadline_sec=3.0)
    assert tuple(runs) == ARM_NAMES and len(runs) == 16 and "D_static" in runs and "D_static_routed" in runs
    for name, result in runs.items():
        ledger = result.ledger
        assert math.isfinite(result.returned_value)
        assert all(math.isfinite(v) and v >= 0 for v in vars(ledger).values())
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec == 3.0
        assert ledger.n_evals == ledger.n_base_evals + ledger.n_lift_evals == len(result.trace)
        assert ledger.n_evals > 0 and ledger.n_resource_rows == len(result.resource_rows)
        assert ledger.n_rejected_foreign_rows == 0
        assert all(t["status"] == CertStatus.NUMERICAL for t in result.trace)
        assert all(math.isfinite(t["objective"]) and 0 <= t["cpu_sec"] <= 3.0 for t in result.trace)
        assert all(math.isfinite(c.upper_bound) and math.isfinite(c.incumbent_value)
                   for c in result.cuts)
        audit = verify_cuts_against_oracle(result, oracle, support_oracle)
        assert audit["n_checked"] == ledger.n_cuts
        assert audit["n_support_checked"] == ledger.n_support_cuts
        assert audit["n_invalid_bounds"] == audit["n_false_cuts"] == 0
        assert ledger.n_false_cut_flags == 0
        if name in ("A1_bound_only", "A1_bound_cuts", "M_full", "M_no_res_fb", "M_frozen_inc", "D_static", "D_static_routed"):
            assert ledger.proof_sec > 0 and result.best_verified_value is not None
            assert result.best_verified_value <= result.returned_value
        elif name in ("A0_cuts_only", "A2_routing_cuts"):
            assert ledger.proof_sec > 0 and result.best_verified_value is None
        else:
            assert ledger.proof_sec == 0 and result.best_verified_value is None
        if name not in ("A0_cuts_only", "A1_bound_cuts", "A2_routing_cuts", "M_full", "M_frozen_inc", "D_static", "D_static_routed"):
            assert ledger.n_resource_rows == 0
    full = runs["M_full"]
    assert full.ledger.n_cuts > 0 and full.ledger.n_resource_rows > 0
    assert full.ledger.proof_sec > 0 and full.best_verified_value is not None
    assert runs["B1_null_only"].ledger.n_lift_evals == 0
    assert runs["D_static"].feasible and runs["D_static"].ledger.n_lift_evals > 0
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
