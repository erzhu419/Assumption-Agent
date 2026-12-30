"""Small-signal regressions against the Phase 0 OTA and three-stage fixtures."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from fractions import Fraction
import math
import time

import numpy as np
import pytest

from bound_and_lift.arenas.arena2_opamp import (
    CATALOG, Arena2Adapter, Arena2Instance, _GRID, _positive_roots,
    analyze_corner, audit_step_response, transfer_polynomials,
    generate_instance, generate_instances, make_candidate, rayleigh_bound_mhz, rayleigh_majorant,
)
from bound_and_lift.core import ARM_NAMES, CertStatus
from bound_and_lift.core.engine import run_all_arms, run_arm, verify_cuts_against_oracle


def test_two_stage_fixture_and_fixed_bias_ceiling():
    bare = make_candidate((10, 100))
    comp = make_candidate((10, 100), edges=((1, 2, .8, 0),))
    a, b = (analyze_corner(c, 2.) for c in (bare, comp))
    for result in (a, b):
        assert result.status == CertStatus.VERIFIED
        assert result.open_stable and result.closed_stable
    assert not a.margins_ok and b.margins_ok
    assert (a.fu_mhz, a.pm_deg) == pytest.approx((164.7222, 1.6343), abs=5e-5)
    assert a.gm_db == math.inf
    assert (b.fu_mhz, b.pm_deg, b.gm_db) == pytest.approx(
        (28.2616, 68.6473, 20.1706), abs=5e-5
    )
    ceiling = rayleigh_bound_mhz(bare, 2.)
    assert ceiling == pytest.approx(286.5263, abs=5e-5)
    assert ceiling > max(a.fu_mhz, b.fu_mhz)
    assert rayleigh_bound_mhz(comp, 2.) == ceiling


def test_three_stage_worst_first_crossing():
    candidate = make_candidate((5, 30, 150), edges=((1, 3, 1.6, 0), (2, 3, .8, 0)))
    for load, freq, pm, gm in (
        (1, 7.47445, 84.78301, 21.20039),
        (2, 7.48995, 84.74489, 18.64901),
        (5, 7.53761, 84.62787, 13.94364),
    ):
        result = analyze_corner(candidate, load)
        assert result.open_stable and result.closed_stable and result.margins_ok
        assert (result.fu_mhz, result.pm_deg, result.gm_db) == pytest.approx(
            (freq, pm, gm), abs=5e-6
        )
    ev = Arena2Adapter(Arena2Instance()).evaluate(candidate)
    assert ev.feasible and ev.status == CertStatus.VERIFIED
    assert ev.objective == pytest.approx(7.47445, abs=5e-6)


def test_active_rc_multiple_crossings_and_last_crossing_phase_margin():
    candidate = make_candidate((9, 121), edges=((1, 2, 2.7, 4.9),), feedforward_ua=47)
    result = analyze_corner(candidate, 1.)
    assert result.unity_mhz == pytest.approx((33.6557112, 117.5724112, 172.4239117), abs=1e-6)
    assert result.fu_mhz == pytest.approx(result.unity_mhz[0])
    assert result.pm_deg == pytest.approx(140.6471109, abs=1e-6)
    assert result.gm_db == math.inf and result.margins_ok
    # Independent direct complex stamps include the branch pole and active input.
    for freq in result.unity_mhz:
        s = 2j * math.pi * freq / 1000
        y = s * 2.7 / (1 + s * 2.7 * 4.9)
        matrix = [[.0018 + s * .1 + y, -y], [1.815 - y, .0242 + s * 1.1 + y]]
        output = np.linalg.solve(matrix, [-.135, .705])[-1]
        assert abs(output) == pytest.approx(1., abs=1e-10)


def test_second_crossing_alone_invalidates_otherwise_stable_design():
    candidate = make_candidate(
        (7, 47, 44), edges=((1, 3, 1.8, 0), (2, 3, 1.5, 0)), feedforward_ua=43
    )
    result = analyze_corner(candidate, 5.)
    assert result.open_stable and result.closed_stable and result.gm_db > 11.5
    assert result.unity_mhz == pytest.approx((8.88418628, 33.06687980, 41.71020349), abs=1e-6)
    # The first and last angular distances are 82.17 and 119.77 degrees.
    assert result.pm_deg == pytest.approx(58.88913629, abs=1e-6)
    assert not result.margins_ok
    assert not Arena2Adapter(Arena2Instance()).evaluate(candidate).feasible


def test_tangency_zero_endpoint_and_exact_imaginary_axis_poles():
    # x(x-1)^2(x-2) has a repeated positive root with no sign change.
    assert _positive_roots((0, -2, 5, -4, 1)) == [
        (_GRID, _GRID), (2 * _GRID, 2 * _GRID)
    ]
    c = make_candidate((13, 12), edges=((1, 2, .57, 0),))
    # D+N = .03510624 + 1.464 s². A strict stability check must reject it.
    result = analyze_corner(c, 2.)
    assert result.status == CertStatus.VERIFIED and result.open_stable
    assert not result.closed_stable and not result.margins_ok
    assert (result.pm_deg, result.gm_db) == pytest.approx((0., 0.))


def test_unresolved_margin_cannot_supply_an_incumbent_or_cut():
    # The interval for 2 Re(N conj(D)) + |D|² straddles zero at unity.
    cap = Decimal("0.491798778843143895749779710304")
    c = make_candidate((10, 100), edges=((1, 2, cap, 0),))
    arena = Arena2Adapter(Arena2Instance(load_corners_pf=(2.,)))
    ev = arena.evaluate(c)
    assert ev.h_ok and not ev.feasible and ev.status == CertStatus.UNKNOWN
    assert ev.violation_cert is None


def test_nested_numpy_rationals_match_python_integer_circuit():
    arena = Arena2Adapter()

    def circuit(integer):
        resistance = Fraction(integer(2**61), integer(2**61 + 1))
        return make_candidate((Fraction(integer(5)), Fraction(integer(145))),
                              edges=((1, 2, Fraction(integer(1), integer(5)), resistance),),
                              feedforward_ua=Fraction(integer(50)))

    expected = arena.evaluate(circuit(int))
    actual = arena.evaluate(circuit(np.int64))
    assert actual.feasible and actual.status == expected.status == CertStatus.VERIFIED
    assert actual.objective == expected.objective == pytest.approx(45.140364, abs=1e-6)
    assert actual.extra == expected.extra


def test_series_rc_restores_state_and_moves_zero_through_infinity():
    # Cell 0 gives gm2=1 mS, hence cancellation at R12=1 kOhm.
    for resistance, sign in ((.5, -1), (1., 0), (1.5, 1)):
        c = make_candidate((10, 100), cell=0, edges=((1, 2, .8, resistance),))
        num, den = transfer_polynomials(c, 2.)
        assert den.degree() == 3
        assert np.sign(num.deriv()(0.)) == sign
    # The nominal cell with binary64 R very near 1/gm2 has a tiny but
    # nonzero linear coefficient that must not cause BadCoefficients.
    near = make_candidate((10, 100), edges=((1, 2, .8, 2 / 3),))
    assert audit_step_response(Arena2Instance(load_corners_pf=(2.,)), near)["passed"]


def test_salted_instance_stream_and_prewarm():
    draws = generate_instances("dev", 4, 41)
    rng = np.random.default_rng([41, *b"arena2_opamp", *b"dev"])
    assert draws == [generate_instance(rng) for _ in draws]
    assert draws == generate_instances("dev", 4, 41)
    assert draws != generate_instances("synthetic", 4, 41)
    arena = Arena2Adapter(draws[0])
    before = arena.get_boxes()
    arena.prewarm()
    assert arena.get_boxes() == before
    assert len({b.scope_fingerprint for b in before}) == len(before)
    assert all(len(bytes.fromhex(b.scope_fingerprint)) == 32 for b in before)


def test_class_gain_cuts_and_support_library():
    instance = generate_instance(41)
    assert instance == generate_instance(41)
    assert .8 <= instance.load_scale <= 1.2 and instance.gain_floor_db in (35, 55, 70)
    assert instance.loads_pf == pytest.approx(np.array([1., 2., 5.]) * instance.load_scale)
    rng = np.random.default_rng(1)
    arena = Arena2Adapter(Arena2Instance(gain_floor_db=70))
    boxes = arena.get_boxes()
    assert len(boxes) == len({box.box_id for box in boxes}) == 9
    for box in boxes:
        n = box.metadata["n"]
        assert () in box.supports
        assert len(set(box.supports)) == {1: 2, 2: 14, 3: 44}[n]
        bound = arena.compute_box_bound(box, (), rng)
        assert bound.status == CertStatus.VERIFIED
        if n == 1:
            assert bound.upper_bound == -math.inf
        else:
            assert math.isfinite(bound.upper_bound)
        if (n, box.metadata["cell"]) == (2, 1):
            assert bound.upper_bound > 286.5263
    # Each scalar gain gm/go is below 100 even before any passive loading.
    empty = {b.box_id: -math.inf for b in boxes if b.metadata["n"] == 1}
    run = run_arm(arena, "A1_bound_only", instance_id="high-gain", seed=1, cpu_deadline_sec=.1)
    audit = verify_cuts_against_oracle(run, empty)
    assert audit["n_checked"] == 3
    assert audit["n_invalid_bounds"] == audit["n_false_cuts"] == 0


def test_rayleigh_majorant_covers_sampled_feasible_designs_and_active_lifts():
    arena = Arena2Adapter(Arena2Instance(gain_floor_db=35))
    rng = np.random.default_rng(317)
    active = make_candidate((10, 100), edges=((1, 2, 1.2, .1),), feedforward_ua=1)
    assert arena.evaluate(active).feasible
    assert rayleigh_majorant(active, 2.)[-1, -1] == pytest.approx(.015 / 2.1)
    for box in arena.get_boxes():
        bound = arena.compute_box_bound(box, (), rng)
        refined = bound
        n, cell = box.metadata["n"], box.metadata["cell"]
        if n > 1:
            bare = make_candidate((10, 100) if n == 2 else (5, 30, 150), cell=cell)
            rows = arena.prove_resource_rows(bare, arena.evaluate(bare).violation_cert)
            refined = arena.compute_box_bound(box, rows, rng)
            assert refined.status == CertStatus.VERIFIED
            # A full-budget bare vertex still attains a larger Rayleigh
            # quotient. The additional tightening requires compensation.
            vertex = make_candidate((150, 100) if n == 2 else (95, 150, 5), cell=cell)
            assert refined.upper_bound < rayleigh_bound_mhz(vertex, 5.) < bound.upper_bound
            assert refined.notes == f"{len(box.supports) - 1} supports after cover, If <= 50 uA"
            # The smallest row-covering If can be tiny. Its full-budget
            # vertex must still be covered without any RC capacitance.
            floor = Fraction(rows[0].rhs) / Fraction(rows[0].coeffs["If"])
            currents = (150, 100 - floor) if n == 2 else (95 - floor, 150, 5)
            active_only = make_candidate(currents, cell=cell, feedforward_ua=floor)
            assert rayleigh_bound_mhz(active_only, 5.) <= refined.upper_bound
        samples = [arena.sample_candidate(box, support, rng) for support in box.supports]
        if box.box_id == active.box_id:
            samples.append(active)
        if n > 1:
            # Saturate the shared budget with active feed-forward alone.
            samples.append(make_candidate((150, 50) if n == 2 else (5, 150, 45),
                                          cell=cell, feedforward_ua=50))
        for candidate in samples:
            ev = arena.evaluate(candidate, extract_cert=False)
            assert ev.h_ok
            rho_mhz = min(
                np.linalg.eigvalsh(rayleigh_majorant(candidate, load))[-1] * 1000 / (2 * math.pi)
                for load in (1., 2., 5.)
            )
            assert rho_mhz <= bound.upper_bound + 1e-10
            if ev.feasible:
                assert ev.objective <= rho_mhz + 1e-10
                assert ev.objective <= refined.upper_bound


def test_inconclusive_rc_enclosure_keeps_original_ceiling_and_null_cut(monkeypatch):
    arena = Arena2Adapter()
    rng = np.random.default_rng(0)
    bare = make_candidate((10, 100))
    box = next(b for b in arena.get_boxes() if b.box_id == bare.box_id)
    rows = arena.prove_resource_rows(bare, arena.evaluate(bare).violation_cert)
    original = arena.compute_box_bound(box, (), rng)
    monkeypatch.setattr("bound_and_lift.arenas.arena2_opamp._positive_definite", lambda _: False)
    result = arena.compute_box_bound(box, rows, rng)
    assert result.upper_bound == original.upper_bound
    assert result.notes.startswith("13 supports")


def test_deferred_rows_and_hard_caps():
    arena = Arena2Adapter(Arena2Instance())
    bare = make_candidate((10, 100))
    assert arena.evaluate(bare, extract_cert=False).violation_cert is None
    cert = arena.evaluate(bare).violation_cert
    assert cert is not None and not cert.resource_rows
    box = next(b for b in arena.get_boxes() if b.box_id == bare.box_id)
    assert cert.scope_fingerprint == box.scope_fingerprint
    rows = arena.prove_resource_rows(bare, cert)
    assert rows and all(row.status == CertStatus.VERIFIED for row in rows)
    repair = make_candidate((5, 145), edges=((1, 2, .2, 1),), feedforward_ua=50)
    assert arena.evaluate(repair).feasible
    for row in rows:
        assert row.box_id == repair.box_id and row.rhs > 0
        assert sum(a * repair.z.get(j, 0.) for j, a in row.coeffs.items()) >= row.rhs
    assert not arena.evaluate(replace(repair, x=(100., 145.))).h_ok
    assert not arena.evaluate(replace(repair, z={**repair.z, "R12": 5.1})).h_ok
    assert not arena.evaluate(make_candidate((5, 145), feedforward_ua=51)).h_ok
    over = make_candidate((10, 100), edges=((1, 2, 2.5, 0), (1, 0, 1.6, 0)))
    assert not arena.evaluate(over).h_ok


def test_one_pf_verified_contour_cannot_be_replayed_at_six_pf():
    rng = np.random.default_rng(0)
    light = Arena2Adapter(Arena2Instance(load_corners_pf=(1.,)))
    heavy = Arena2Adapter(Arena2Instance(load_scale=1.2, load_corners_pf=(5.,)))
    bare = make_candidate((10, 100), cell=0)
    source, target = (next(b for b in a.get_boxes() if b.box_id == bare.box_id)
                      for a in (light, heavy))
    row, = light.prove_resource_rows(bare, light.evaluate(bare).violation_cert)
    assert row.row_id == "n2-c0/contour/1" and row.status == CertStatus.VERIFIED
    assert row.scope_fingerprint == source.scope_fingerprint != target.scope_fingerprint
    assert row.excluded_supports == ((),)
    assert light.compute_box_bound(source, (row,), rng).notes.startswith("13 supports")
    for record in (row, source):
        with pytest.raises(FrozenInstanceError):
            record.scope_fingerprint = target.scope_fingerprint

    # The heavy-load point violation cannot establish a uniform contour gap.
    local, = heavy.prove_resource_rows(bare, heavy.evaluate(bare).violation_cert)
    assert local.status == CertStatus.UNKNOWN and local.excluded_supports == ()
    assert local.scope_fingerprint == target.scope_fingerprint
    baseline = heavy.compute_box_bound(target, (), rng)
    assert baseline.notes.startswith("14 supports") and math.isfinite(baseline.upper_bound)
    assert heavy.compute_box_bound(target, (row,), rng) == baseline
    assert heavy.compute_box_bound(source, (row,), rng) == baseline
    original = light.compute_box_bound(source, (), rng)
    changed = replace(source, supports=source.supports[:-1])
    assert light.compute_box_bound(changed, (row,), rng) == light.compute_box_bound(changed, (), rng)
    for invalid in (replace(row, status=CertStatus.UNKNOWN), replace(row, scope_fingerprint=""),
                    replace(row, box_id="n2-c1")):
        assert light.compute_box_bound(source, (invalid,), rng) == original


def test_step_audit_uses_the_specified_loads():
    comp = make_candidate((10, 100), edges=((1, 2, .8, 0),))
    fixture = audit_step_response(Arena2Instance(load_corners_pf=(2.,)), comp)
    assert fixture["passed"] and fixture["corners"][0]["settled"]
    assert fixture["corners"][0]["overshoot_pct"] == pytest.approx(.964, abs=.02)
    full = audit_step_response(Arena2Instance(), comp)
    assert not full["passed"]
    assert full["corners"][-1]["overshoot_pct"] == pytest.approx(13.317, abs=.02)


def test_domain_rival_keeps_verified_prefix_when_last_evaluation_overruns(monkeypatch):
    arena = Arena2Adapter(Arena2Instance(gain_floor_db=35))
    evaluate = arena.evaluate
    completed = []
    now = 0.

    def timed_evaluate(candidate, extract_cert=True):
        nonlocal now
        ev = evaluate(candidate, extract_cert)
        ev.cpu_sec = .021
        now += ev.cpu_sec
        completed.append((candidate, ev))
        return ev

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(arena, "evaluate", timed_evaluate)
    run = run_arm(arena, "D_domain_rival", instance_id="prefix", seed=8, cpu_deadline_sec=.100)
    assert run.extra["timed_out"] and len(completed) == 5
    assert run.ledger.n_evals == run.ledger.n_base_evals == 4
    assert [t["cpu_sec"] for t in run.trace] == pytest.approx([.021, .042, .063, .084])
    assert run.first_feasible_cpu_sec == pytest.approx(.021)
    best, ev = completed[2]
    assert run.returned_candidate == run.best_verified_candidate == best
    assert run.best_verified_witness_id == ev.candidate_id
    assert run.returned_value == run.best_verified_value == pytest.approx(92.162878, abs=1e-6)
    assert completed[-1][1].feasible and run.ledger.n_lift_evals == 0
    assert run.ledger.eval_base_sec == pytest.approx(.084)
    assert run.ledger.eval_lift_sec == pytest.approx(.016)
    assert run.ledger.overrun_cpu_sec == pytest.approx(.005)


def test_domain_rival_streams_each_simplex_trial(monkeypatch):
    arena = Arena2Adapter()
    evaluate = arena.evaluate
    completed = []

    def observe(candidate, extract_cert=True):
        ev = evaluate(candidate, extract_cert)
        completed.append((candidate, ev))
        return ev

    monkeypatch.setattr(arena, "evaluate", observe)
    bounds = {b.box_id: math.inf if b.box_id == "n2-c1" else -math.inf for b in arena.get_boxes()}
    stream = arena.run_domain_rival(1., np.random.default_rng(8), bounds)
    assert iter(stream) is stream and not completed
    # Two seeds, the first simplex, then a second start.
    for i in range(36):
        pair = next(stream)
        assert len(completed) == i + 1 and pair == completed[-1]
    assert len({ev.candidate_id for _, ev in completed}) > 3


def test_ten_arm_smoke_and_cut_replay():
    arena = Arena2Adapter(Arena2Instance(gain_floor_db=35))
    runs = run_all_arms(arena, instance_id="ota", seed=8, cpu_deadline_sec=.5)
    assert tuple(runs) == ARM_NAMES
    assert runs["M_full"].ledger.n_resource_rows > 0
    assert runs["M_no_res_fb"].ledger.proof_sec == runs["A2_cert_routing"].ledger.proof_sec == 0
    for arm in ("P_feasible_first", "D_domain_rival"):
        assert runs[arm].best_verified_value is not None and runs[arm].ledger.n_lift_evals > 0
    boxes = {b.box_id: b for b in arena.get_boxes()}
    for row in runs["M_full"].resource_rows:
        key = row.box_id
        assert row.excluded_supports == ((),)
        assert row.scope_fingerprint == boxes[key].scope_fingerprint
        assert runs["M_full"].extra["frontier"][key] == tuple(s for s in boxes[key].supports if s)
        assert () in runs["M_no_res_fb"].extra["frontier"][key]
        visits = [t for t in runs["M_full"].trace if t["box_id"] == key]
        assert visits[0]["support"] == () and visits[0]["excluded_supports"] == ((),)
        assert all(t["support"] for t in visits[1:])
    for run in runs.values():
        ledger = run.ledger
        assert all(math.isfinite(x) and x >= 0 for x in vars(ledger).values())
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec == .5
        assert 0 < ledger.n_evals == ledger.n_base_evals + ledger.n_lift_evals == len(run.trace)
        assert ledger.n_false_cut_flags == 0 and math.isfinite(run.returned_value)
        assert all(math.isfinite(t["objective"]) and t["cpu_sec"] <= .5 for t in run.trace)
        for cut in run.cuts:
            # At 35 dB every class clears DC. Only scalar controls can lose here.
            box = boxes[cut.box_id]
            assert box.metadata["n"] == 1
            gm, go, c = CATALOG[box.metadata["cell"]]
            # Passive ground branches can only reduce the scalar first crossing.
            optimum = 150 * math.sqrt(gm**2 - go**2) / (2 * math.pi * (c + 5))
            assert optimum <= cut.upper_bound < cut.incumbent_value
