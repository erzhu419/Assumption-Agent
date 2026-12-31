"""Small-signal regressions against the Phase 0 OTA and three-stage fixtures."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from fractions import Fraction
from itertools import groupby, islice, permutations, takewhile
import math
import time

import numpy as np
import pytest

from bound_and_lift.arenas import arena2_opamp as opamp
from bound_and_lift.arenas.arena2_opamp import (
    CATALOG, Arena2Adapter, Arena2Instance, _GRID, _positive_roots,
    analyze_corner, audit_step_response, transfer_polynomials,
    generate_instance, generate_instances, make_candidate, rayleigh_bound_mhz, rayleigh_majorant,
)
from bound_and_lift.core import ARM_NAMES, CertStatus
from bound_and_lift.core.engine import _keyed_rng, run_all_arms, run_arm, verify_cuts_against_oracle
from bound_and_lift.core.interval import S, frac, root
from bound_and_lift.core.types import (
    DelegateEvent, RefinementAdapter, StaticRivalAdapter, ViolationCertAdapter,
)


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
    assert not result.pm_ok and not result.gm_ok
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


def _reference_vertex(currents, cell, ff, load, pm):
    # Independent transcription of BoundAndLift_DEV_recheck.py, starting
    # from the public fixed-bias rule's *unscaled* rational matrix.
    matrix = opamp._majorant(currents, cell, ff, load)
    if len(currents) == 2 and pm:
        a, b = currents
        scale = Fraction(root(frac(a*a + b*b + a*b))[1], S * (a + b))
        matrix[0][1] = matrix[1][0] = matrix[0][1] * scale
    return opamp._ceiling(matrix)


def test_dev_vertex_ceiling_is_universal_before_any_feedback():
    reductions = []
    rng = np.random.default_rng(8)
    for instance in generate_instances("dev", 4, 0):
        arena = Arena2Adapter(instance)
        load = max(instance.exact_loads)
        for box in arena.get_boxes():
            n, cell = box.metadata["n"], box.metadata["cell"]
            if n == 1:
                continue
            vertices = [(currents, ff) for ff in (0, 50) for currents in permutations(
                (150, 100 - ff) if n == 2 else (150, 95 - ff, 5))]
            cap = max(_reference_vertex(x, cell, ff, load, False) for x, ff in vertices)
            phase = max(_reference_vertex(x, cell, ff, load, True) for x, ff in vertices)
            assert cap == opamp._budget_ceiling(n, cell, 50, load, phase_aware=False)
            assert cap < opamp._ceiling(opamp._majorant((150,) * n, cell, 50, load))
            bound = arena.compute_box_bound(box, (), rng)
            assert bound.status == CertStatus.VERIFIED and bound.upper_bound == phase
            passive = replace(box, supports=tuple(s for s in box.supports if "If" not in s))
            restricted = arena.compute_box_bound(passive, (), rng)
            assert restricted.notes.endswith("If <= 0 uA")
            assert restricted.upper_bound == max(
                _reference_vertex(x, cell, 0, load, True) for x, ff in vertices if ff == 0)
            if n == 2:
                reductions.append(cap - phase)
            else:
                assert cap == phase
    assert len(reductions) == 12
    assert (min(reductions), np.mean(reductions), max(reductions)) == pytest.approx(
        (39.57, 49.50, 59.42), abs=.005)


def test_random_feasible_designs_respect_all_crossing_ceilings():
    arena = Arena2Adapter()
    rng = np.random.default_rng(42)
    boxes = {b.box_id: b for b in arena.get_boxes() if b.metadata["n"] > 1}
    ceilings, refined = {}, {}
    for key, box in boxes.items():
        n, cell = box.metadata["n"], box.metadata["cell"]
        row = arena._contour_row(key)
        assert row.status == CertStatus.VERIFIED
        ceilings[key] = [(opamp._budget_ceiling(n, cell, 50, load),
                          opamp._budget_ceiling(n, cell, 0, load))
                         for load in arena.instance.exact_loads]
        assert ceilings[key][-1][0] == arena.compute_box_bound(box, (), rng).upper_bound
        refined[key] = arena.compute_box_bound(box, (row,), rng).upper_bound
        assert refined[key] < ceilings[key][-1][0]

    # Include grounded and interstage RC, both If endpoints and interior
    # currents. Exercise the exact all-corner tests on every accepted sample.
    for n, count in ((2, 1200), (3, 120)):
        for i in range(count):
            cell = i % 3
            key = f"n{n}-c{cell}"
            active = i % 2 == 1
            if n == 2 and i % 4 < 2:
                # Exactly saturate the shared budget, including If=0
                # vertices and intermediate splits with the same total.
                ff = int(rng.integers(1, 51)) if active else 0
                currents = [100 - ff, 150]
                support = ("C12",)
                rc = [rng.uniform(1.5, 2.7), rng.uniform(21, 24) / CATALOG[cell][0]]
            elif n == 2:
                ff = 50
                currents = [rng.uniform(5, 13), rng.uniform(105, 150)]
                support = ("C12", "C20")
                rc = [rng.uniform(1.3, 2.7), rng.uniform(0, .7),
                      rng.uniform(.1, .4), rng.uniform(0, 5)]
            else:
                ff = rng.uniform(0, 50)
                currents = [rng.uniform(5, 7), rng.uniform(28, 36), rng.uniform(135, 150)]
                support = ("C13", "C23")
                rc = [rng.uniform(1.5, 2), rng.uniform(0, .1),
                      rng.uniform(.7, .9), rng.uniform(0, .1)]
            if active:
                currents.append(ff)
                support += ("If",)
            c = opamp._sizes(key, support, currents + rc)
            ev = arena.evaluate(c, extract_cert=False)
            assert ev.feasible and ev.status == CertStatus.VERIFIED
            assert ev.objective <= refined[key]
            for corner, (universal, passive) in zip(ev.extra["corners"], ceilings[key]):
                assert corner.pm_deg >= 60
                assert max(corner.unity_mhz) <= universal
                if not active:
                    assert max(corner.unity_mhz) <= passive


def test_phase_boundary_and_multiple_crossings_with_active_rc():
    # Adjacent projected capacitances on either side of PM=60 degrees.
    for cap, ok in ((.491798, False), (.491799, True)):
        c = make_candidate((10, 100), edges=((1, 2, cap, 0),))
        corner = analyze_corner(c, 2.)
        assert abs(corner.pm_deg - 60) < .00004 and corner.margins_ok == ok
        if ok:
            assert corner.fu_mhz <= opamp._budget_ceiling(2, 1, 0, 2)
    c = make_candidate((9, 121), edges=((1, 2, 2.7, 4.9),), feedforward_ua=47)
    corner = analyze_corner(c, 1.)
    assert corner.margins_ok and len(corner.unity_mhz) == 3
    assert max(corner.unity_mhz) <= opamp._budget_ceiling(2, 1, 50, 1)


def test_exact_phase_failure_despite_rounded_passing_angle(monkeypatch):
    arena = Arena2Adapter(Arena2Instance(load_corners_pf=(1.,)))
    c = make_candidate((31.185252950892487, 150), cell=1, edges=[(1, 2, 3, 5)],
                       feedforward_ua=50)
    ev = arena.evaluate(c)
    corner, = ev.extra["corners"]
    assert ev.status == CertStatus.VERIFIED and not ev.feasible
    assert corner.pm_deg >= 60 and corner.gm_db == math.inf
    assert not corner.pm_ok and corner.gm_ok and not corner.margins_ok
    assert ev.violation_cert.mode == "phase margin"

    # Keep the exact boundary point through the optimizer's six-decimal projection.
    monkeypatch.setattr(opamp, "_sizes", lambda *_: c)
    box = next(b for b in arena.get_boxes() if b.box_id == c.box_id)
    result = arena.refine(box, c.support, c, .3)
    assert result.failure_signature[-3:] == (False, True, True)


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
            # The fixed-bias API also covers crossings that fail PM. For
            # two stages its maximum exceeds the new feasible-only bound.
            vertex = make_candidate((150, 100) if n == 2 else (95, 150, 5), cell=cell)
            assert refined.upper_bound < bound.upper_bound <= rayleigh_bound_mhz(vertex, 5.)
            assert bound.upper_bound == _reference_vertex(vertex.x, cell, 0, 5, True)
            assert refined.notes == f"{len(box.supports) - 1} supports after cover, If <= 50 uA"
            # The smallest row-covering If can be tiny. Its full-budget
            # vertex must still be covered without any RC capacitance.
            floor = Fraction(rows[0].rhs) / Fraction(rows[0].coeffs["If"])
            currents = (150, 100 - floor) if n == 2 else (95 - floor, 150, 5)
            active_only = make_candidate(currents, cell=cell, feedforward_ua=floor)
            assert _reference_vertex(active_only.x, cell, floor, 5, True) <= refined.upper_bound
        unscaled = opamp._budget_ceiling(n, cell, 50, 5, phase_aware=False)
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
            assert rho_mhz <= unscaled + 1e-10
            if ev.feasible:
                assert ev.objective <= rho_mhz + 1e-10
                assert ev.objective <= refined.upper_bound <= bound.upper_bound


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


def test_static_cut_mask_rebuilds_verified_local_contours(monkeypatch):
    arena = Arena2Adapter()
    boxes = arena.get_boxes()
    calls = []
    contour = arena._contour_row

    def fresh(box_id):
        calls.append(box_id)
        return contour(box_id)

    monkeypatch.setattr(arena, "_contour_row", fresh)
    state = vars(arena).copy()
    for _ in range(2):
        for box in boxes:
            expected = frozenset({()}) if box.metadata["n"] > 1 else frozenset()
            assert arena.static_cut_mask(box) == expected
    assert calls == [box.box_id for box in boxes] * 2
    assert vars(arena) == state

    # Require actual cover, including non-null exclusions absent from the row list.
    box = boxes[-1]
    row = replace(contour(box.box_id), coeffs={"If": 1.}, rhs=1.)
    monkeypatch.setattr(arena, "_contour_row", lambda _: row)
    assert arena.static_cut_mask(box) == frozenset(s for s in box.supports if "If" not in s)
    foreign = Arena2Adapter(Arena2Instance(load_scale=1.2)).get_boxes()[-1]
    with pytest.raises(ValueError, match="foreign"):
        arena.static_cut_mask(foreign)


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


def test_refinement_polishes_unrounded_branch_and_exactly_rescores(monkeypatch):
    arena = Arena2Adapter()
    assert isinstance(arena, RefinementAdapter) and isinstance(arena, ViolationCertAdapter)
    start = make_candidate((10, 140), edges=((1, 2, 1.6, 0),), feedforward_ua=10)
    box = next(b for b in arena.get_boxes() if b.box_id == start.box_id)
    minimize = opamp.optimize.minimize
    calls = []

    def inspect_branch(fun, x0, **options):
        calls.append(options["method"])
        unity = options["constraints"][0]["fun"]
        assert unity(x0) == pytest.approx(np.zeros(3), abs=1e-10)
        shifted = x0.copy()
        shifted[3] += 1e-9  # Capacitance change far below one projection tick.
        assert np.max(abs(unity(shifted) - unity(x0))) > 1e-12
        return minimize(fun, x0, **options)

    monkeypatch.setattr(opamp.optimize, "minimize", inspect_branch)
    t0 = time.process_time()
    result = arena.refine(box, start.support, start, .3)
    assert 0 < result.cpu_sec <= time.process_time() - t0 < .3
    assert calls == ["SLSQP"] and len(result.observations) > 32
    offsets = result.observation_cpu_offsets
    assert len(offsets) == len(result.observations)
    assert 0 < offsets[0] < offsets[-1] <= result.cpu_sec
    assert offsets == tuple(sorted(offsets))
    assert result.observations[0][0] == start
    assert (result.candidate, result.eval_result) in result.observations
    for c, ev in result.observations:
        assert c.support == start.support and c.box_id == box.box_id
        assert opamp._legal(c) and all(v == round(v, 6) for v in opamp._values(c))
        exact = arena.evaluate(c, extract_cert=False)
        assert (exact.status, exact.feasible, exact.objective, exact.extra) == (
            ev.status, ev.feasible, ev.objective, ev.extra)
        assert ev.violation_cert is None
    best = max(((c, ev) for c, ev in result.observations if ev.feasible),
               key=lambda pair: pair[1].objective)
    assert (result.best_feasible_candidate, result.best_feasible_eval) == best


def test_refinement_eager_and_deferred_endpoint_diagnostic(monkeypatch):
    arena = Arena2Adapter()
    start = make_candidate((10, 140))
    box = next(b for b in arena.get_boxes() if b.box_id == start.box_id)
    eager = arena.refine(box, (), start, .3, extract_cert=True)
    lazy = arena.refine(box, (), start, .3)
    assert lazy.best_feasible_candidate is lazy.best_feasible_eval is None
    assert lazy.candidate == eager.candidate
    assert lazy.failure_signature == eager.failure_signature
    assert lazy.failure_signature[:2] == (box.box_id, ())
    assert lazy.failure_signature[-3:] == (False, True, True)
    assert lazy.eval_result.violation_cert is None
    assert eager.eval_result.violation_cert.mode == "phase margin"
    monkeypatch.setattr(opamp, "_corner", lambda *_: pytest.fail("recomputed cached corner"))
    cert = arena.extract_violation_cert(lazy.candidate, lazy.eval_result, lazy.derivative_cache)
    assert cert.ranking_scores == eager.eval_result.violation_cert.ranking_scores
    assert cert.scope_fingerprint == box.scope_fingerprint
    unknown = replace(lazy.eval_result, status=CertStatus.UNKNOWN)
    assert arena.extract_violation_cert(lazy.candidate, unknown) is None


def test_refinement_stops_before_next_exact_evaluation(monkeypatch):
    arena = Arena2Adapter()
    box = next(b for b in arena.get_boxes() if b.box_id == "n2-c1")
    support = ("C12",)
    expected = arena.sample_candidate(box, support, np.random.default_rng(7))
    evaluate = arena.evaluate
    now = start_time = 1.

    def timed(c, extract_cert=True):
        nonlocal now
        now += .004
        return evaluate(c, extract_cert)

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(arena, "evaluate", timed)
    assert arena.refine(box, support, None, 0.) is None and now == start_time
    result = arena.refine(box, support, None, .02, rng=np.random.default_rng(7))
    assert result.observations[0][0] == expected
    assert .01 < result.cpu_sec == now - start_time < .02
    assert result.cpu_sec == pytest.approx(.004 * len(result.observations))
    assert result.observation_cpu_offsets == pytest.approx(
        [.004 * (i + 1) for i in range(len(result.observations))])


def test_static_rival_uses_keyed_start_on_first_non_null_visit(monkeypatch):
    arena = Arena2Adapter()
    box = next(b for b in arena.get_boxes() if b.box_id == "n2-c1")
    monkeypatch.setattr(arena, "get_boxes", lambda: [box])
    instance_id, seed = "opamp-keyed", 17
    run = run_arm(arena, "D_static", instance_id=instance_id, seed=seed, cpu_deadline_sec=.3)
    first = next(t for t in run.trace if t["support"])
    support = first["support"]
    keyed = _keyed_rng(instance_id, seed, box.box_id, support, 0)
    expected = arena.sample_candidate(box, support, keyed)
    assert first["candidate_id"] == arena.evaluate(expected, extract_cert=False).candidate_id

    stream = arena.run_static_rival(1., np.random.default_rng(8), {})
    candidate, _ = next(item for item in stream if not isinstance(item, DelegateEvent))
    fallback_seed = int(np.random.default_rng(8).integers(0, 2**31))
    keyed = _keyed_rng(arena.arena_id, fallback_seed, box.box_id, support, 0)
    assert candidate == arena.sample_candidate(box, support, keyed)


def test_static_rival_charges_contours_and_filters_before_refinement(monkeypatch):
    arena = Arena2Adapter(Arena2Instance(gain_floor_db=70))
    assert isinstance(arena, StaticRivalAdapter)
    contour, seen = opamp._contour, []

    def logged(n, cell, load):
        seen.append((n, cell, load))
        return contour(n, cell, load)

    monkeypatch.setattr(opamp, "_contour", logged)
    monkeypatch.setattr(opamp, "_diagnostic", lambda *_: pytest.fail("failure feedback"))
    rng = np.random.default_rng(8)
    stream = arena.run_static_rival(.3, rng, {"n2-c0": -math.inf})
    assert not seen
    t0 = time.process_time()
    for box in arena.get_boxes():
        proof = next(stream)
        assert isinstance(proof, DelegateEvent) and proof.proof_sec > 0
        assert proof.box_scopes == {box.box_id: box.scope_fingerprint}
        if box.metadata["n"] == 1:
            assert not proof.resource_rows and not proof.excluded_supports
        else:
            row, = proof.resource_rows
            assert row.box_id == box.box_id and row.status == CertStatus.VERIFIED
            assert row.scope_fingerprint == box.scope_fingerprint
            assert proof.excluded_supports == {box.box_id: ((),)}
        bound = next(stream)
        assert isinstance(bound, DelegateEvent) and bound.relaxation_sec > 0
        assert bound.box_scopes == proof.box_scopes
        if box.metadata["n"] == 1:
            cut, = bound.box_cuts
            assert cut.box_id == box.box_id and cut.scope_fingerprint == box.scope_fingerprint
            assert cut.status == CertStatus.VERIFIED and not cut.shadow_only
            assert cut.proof_method == "exact DC gain ceiling"
            assert cut.upper_bound == cut.incumbent_value == -math.inf
            assert cut.incumbent_witness_id is None
            assert 0 < cut.timestamp_cpu_sec <= time.process_time() - t0
        else:
            assert not bound.box_cuts
    first = next(stream)
    assert set(seen) == {(n, k, 1) for n in (1, 2, 3) for k in range(3)}
    trials = [first, *stream]
    assert time.process_time() - t0 <= .3
    assert len(seen) == 9
    assert any(ev.feasible and ev.status == CertStatus.VERIFIED for c, ev in trials)
    assert all(c.support and not c.box_id.startswith("n1") and c.box_id != "n2-c0"
               for c, ev in trials)
    assert first[0].support == ("C10", "C12", "If")
    assert len({c.box_id for c, _ in trials}) >= 2


def _scalar_optimum(instance, box):
    # Passive ground branches can only reduce the scalar first crossing.
    gm, go, c = CATALOG[box.metadata["cell"]]
    if 20 * math.log10(gm / go) < instance.gain_floor_db:
        return -math.inf
    return 150 * math.sqrt(gm**2 - go**2) / (2 * math.pi * (c + max(instance.loads_pf)))


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_static_rival_reports_contour_proofs_and_shrinks_frontier(index):
    arena = Arena2Adapter(generate_instances("dev", 4, 0)[index])
    run = run_arm(arena, "D_static", instance_id=f"opamp-dev-0-{index}", seed=0,
                  cpu_deadline_sec=.5)
    assert run.ledger.proof_sec > 0
    assert run.ledger.n_resource_rows == len(run.resource_rows) == 6
    assert run.ledger.n_support_cuts == 6 and run.ledger.n_rejected_foreign_rows == 0
    assert all(row.status == CertStatus.VERIFIED for row in run.resource_rows)
    pruned = {"n1-c0", "n1-c1", "n1-c2"}
    assert set(run.pruned_box_ids) == {cut.box_id for cut in run.cuts} == pruned
    assert run.ledger.n_cuts == len(run.cuts) == len(pruned)
    boxes = {b.box_id: b for b in arena.get_boxes()}
    for cut in run.cuts:
        box = boxes[cut.box_id]
        assert cut.scope_fingerprint == box.scope_fingerprint
        assert cut.status == CertStatus.VERIFIED and not cut.shadow_only
        if index in (1, 3):
            assert cut.proof_method == "exact DC gain ceiling" and cut.upper_bound == -math.inf
        else:
            bound = arena.compute_box_bound(box, (), np.random.default_rng(0))
            assert math.isfinite(cut.upper_bound) and cut.upper_bound < cut.incumbent_value
            assert cut.upper_bound == bound.upper_bound and cut.proof_method == bound.proof_method
            assert cut.rounding_enclosure == bound.rounding_enclosure
            assert cut.relaxation_residual == bound.relaxation_residual and cut.notes == bound.notes
            witness = max((t for t in run.trace if t["cpu_sec"] <= cut.timestamp_cpu_sec
                           and t["status"] == CertStatus.VERIFIED and t["h_ok"] and t["g_ok"]),
                          key=lambda t: t["objective"])
            assert cut.incumbent_witness_id == witness["candidate_id"]
            assert cut.incumbent_value == witness["objective"]
    oracle = {key: _scalar_optimum(arena.instance, boxes[key]) for key in pruned}
    audit = verify_cuts_against_oracle(run, oracle)
    assert audit["n_invalid_bounds"] == audit["n_false_cuts"] == 0
    frontier = run.extra["frontier"]
    assert sum(map(len, frontier.values())) == 168
    assert frontier == {
        key: tuple(s for s in box.supports if s or box.metadata["n"] == 1)
        for key, box in boxes.items() if key not in pruned
    }


def test_static_rival_audits_implicit_cover_exclusion(monkeypatch):
    arena = Arena2Adapter(Arena2Instance(gain_floor_db=35))
    box = next(b for b in arena.get_boxes() if b.box_id == "n1-c1")
    row = replace(arena._contour_row(box.box_id), status=CertStatus.VERIFIED,
                  coeffs={"C10": 1.0}, rhs=1.0, excluded_supports=())
    monkeypatch.setattr(arena, "get_boxes", lambda: [box])
    monkeypatch.setattr(arena, "_contour_row", lambda box_id: row)
    run = run_arm(arena, "D_static", instance_id="faulty-cover", seed=0, cpu_deadline_sec=.1)
    assert run.ledger.n_support_cuts == 1
    cut, = run.support_cuts
    assert (cut.box_id, cut.support) == (box.box_id, ())
    assert cut.scope_fingerprint == box.scope_fingerprint
    assert run.extra["frontier"] == {box.box_id: (("C10",),)}
    oracle = {(box.box_id, ()): _scalar_optimum(arena.instance, box)}
    audit = verify_cuts_against_oracle(run, {}, oracle)
    assert audit["n_false_cuts"] == 1 and audit["false_support_cuts"] == [cut.cut_id]


def test_static_rival_audits_faulty_finite_box_bound(monkeypatch):
    arena = Arena2Adapter(Arena2Instance(gain_floor_db=35))
    boxes = [b for b in arena.get_boxes() if b.box_id in ("n1-c0", "n1-c1")]
    monkeypatch.setattr(arena, "get_boxes", lambda: boxes)
    compute = arena.compute_box_bound

    def faulty_bound(box, resource_rows, rng):
        bound = compute(box, resource_rows, rng)
        if box.box_id == "n1-c1":
            return replace(bound, upper_bound=40.0, rounding_enclosure=(40.0, 40.0))
        return bound

    monkeypatch.setattr(arena, "compute_box_bound", faulty_bound)
    run = run_arm(arena, "D_static", instance_id="faulty-bound", seed=0, cpu_deadline_sec=.1)
    cut, = run.cuts
    assert cut.box_id == "n1-c1" and cut.upper_bound == 40.0
    assert cut.incumbent_witness_id == run.best_verified_witness_id
    assert run.pruned_box_ids == ["n1-c1"] and set(run.extra["frontier"]) == {"n1-c0"}
    assert all(t["box_id"] == "n1-c0" for t in run.trace)
    audit = verify_cuts_against_oracle(run, {"n1-c1": _scalar_optimum(arena.instance, boxes[1])})
    assert audit["n_false_cuts"] == 1 and audit["false_cuts"] == [cut.cut_id]


def test_static_rival_does_not_apply_foreign_contour_exclusions(monkeypatch):
    local, foreign = map(Arena2Adapter, generate_instances("dev", 2, 0))
    monkeypatch.setattr(local, "_contour_row", foreign._contour_row)
    run = run_arm(local, "D_static", instance_id="foreign", seed=0, cpu_deadline_sec=.3)
    assert not run.resource_rows and not run.support_cuts
    assert set(run.pruned_box_ids) <= {"n1-c0", "n1-c1", "n1-c2"}
    assert run.extra["frontier"] == {
        b.box_id: b.supports for b in local.get_boxes() if b.box_id not in run.pruned_box_ids
    }


def test_static_rival_charges_measured_evaluation_cpu(monkeypatch):
    arena = Arena2Adapter(generate_instances("dev", 1, 0)[0])
    evaluate = arena.evaluate
    base, lift = [], []

    def measured(candidate, extract_cert=True):
        ev = evaluate(candidate, extract_cert)
        (base if candidate.is_null else lift).append(ev.cpu_sec)
        return ev

    monkeypatch.setattr(arena, "evaluate", measured)
    run = run_arm(arena, "D_static", instance_id="opamp-dev-0-0", seed=0, cpu_deadline_sec=.6)
    assert base and lift
    # The engine clips an indivisible final evaluation at the deadline.
    ledger = run.ledger
    for charged, costs in ((ledger.eval_base_sec, base), (ledger.eval_lift_sec, lift)):
        assert charged == pytest.approx(math.fsum(costs), abs=ledger.overrun_cpu_sec + 1e-9)


def test_static_rival_bills_each_evaluation_at_completion(monkeypatch):
    arena = Arena2Adapter(generate_instances("dev", 2, 0)[1])
    evaluate = arena.evaluate
    completed = []
    now = 0.

    def timed_evaluate(candidate, extract_cert=True):
        nonlocal now
        ev = evaluate(candidate, extract_cert)
        ev.cpu_sec = 1 / 128
        now += ev.cpu_sec
        completed.append((now, ev))
        return ev

    monkeypatch.setattr(time, "process_time", lambda: now)
    monkeypatch.setattr(arena, "evaluate", timed_evaluate)
    run = run_arm(arena, "D_static", instance_id="timed", seed=0, cpu_deadline_sec=.5)
    assert run.ledger.n_evals == len(completed) > 32
    assert [(t["cpu_sec"], t["candidate_id"]) for t in run.trace] == [
        (stamp, ev.candidate_id) for stamp, ev in completed]
    assert run.first_feasible_cpu_sec == next(stamp for stamp, ev in completed if ev.feasible)
    assert run.ledger.eval_base_sec + run.ledger.eval_lift_sec == sum(
        ev.cpu_sec for _, ev in completed)


def test_static_pruning_requires_strict_verified_improvement(monkeypatch):
    arena = Arena2Adapter()
    rng = np.random.default_rng(8)
    bounds = {b.box_id: -math.inf for b in arena.get_boxes()}
    bounds.update({"n2-c0": math.inf, "n2-c1": 20., "n2-c2": 20.,
                   "n3-c0": math.nextafter(20., 0.)})
    evaluate = arena.evaluate

    def scripted(candidate, extract_cert=True):
        ev = evaluate(candidate, extract_cert)
        if candidate.box_id == "n2-c0":
            return replace(ev, status=CertStatus.NUMERICAL, objective=50.)
        return replace(ev, objective=20.)

    monkeypatch.setattr(arena, "evaluate", scripted)
    cuts = []

    def trial_boxes():
        for item in arena.run_static_rival(1., rng, bounds):
            if isinstance(item, DelegateEvent):
                cuts.extend(item.box_cuts)
            else:
                yield item[0].box_id

    visited = [key for key, _ in islice(groupby(trial_boxes()), 4)]
    # The numerical 50 cannot prune, the verified 20 preserves its tie,
    # and the next class is one binary64 step below the verified incumbent.
    assert visited == ["n2-c0", "n2-c1", "n2-c2", "n2-c0"]
    cut, = cuts
    assert cut.box_id == "n3-c0" and cut.upper_bound == bounds["n3-c0"]
    assert cut.incumbent_value == 20. and cut.incumbent_witness_id.startswith("n2-c1/")


def test_eleven_arm_smoke_and_cut_replay():
    # The engine also retires a support when the remaining quantum cannot
    # fit one exact observation. Distinguish these from verified exclusions.
    exhausted = {}

    class ReplayArena(Arena2Adapter):
        def reset_proof_cache(self):
            self.expired = exhausted[ARM_NAMES[len(exhausted)]] = set()

        def refine(self, box, support, start, deadline_sec, **kwargs):
            result = super().refine(box, support, start, deadline_sec, **kwargs)
            if result is None:
                assert deadline_sec < .01
                self.expired.add((box.box_id, support))
            return result

    arena = ReplayArena(Arena2Instance(gain_floor_db=35))
    runs = run_all_arms(arena, instance_id="ota", seed=8, cpu_deadline_sec=.5)
    assert tuple(runs) == ARM_NAMES
    assert runs["M_full"].ledger.n_resource_rows > 0
    assert runs["M_no_res_fb"].ledger.proof_sec == runs["A2_cert_routing"].ledger.proof_sec == 0
    for arm in ("P_feasible_first", "D_domain_rival", "D_static"):
        assert runs[arm].best_verified_value is not None and runs[arm].ledger.n_lift_evals > 0
    boxes = {b.box_id: b for b in arena.get_boxes()}
    for row in runs["M_full"].resource_rows:
        key = row.box_id
        assert row.excluded_supports == ((),)
        assert row.scope_fingerprint == boxes[key].scope_fingerprint
        for arm in ("M_full", "M_no_res_fb"):
            frontier = runs[arm].extra["frontier"].get(key, ())
            expected = tuple(s for s in boxes[key].supports if s or arm == "M_no_res_fb")
            assert set(frontier) <= set(expected)
            assert all((key, s) in exhausted[arm] for s in set(expected) - set(frontier))
        visits = [t for t in runs["M_full"].trace if t["box_id"] == key]
        first_batch = list(takewhile(lambda t: t["support"] == (), visits))
        assert [t["excluded_supports"] for t in first_batch if "excluded_supports" in t] == [((),)]
        assert all(t["support"] for t in visits[len(first_batch):])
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
            assert _scalar_optimum(arena.instance, box) <= cut.upper_bound < cut.incumbent_value
