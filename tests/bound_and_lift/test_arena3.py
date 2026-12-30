"""Fast IEEE14 regressions. The ten-arm run uses the native simulator."""

import sys
from dataclasses import replace
from fractions import Fraction
from math import inf, isfinite, nextafter
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigvals, matrix_balance

from bound_and_lift.arenas import arena3_grid as grid
from bound_and_lift.core import ARM_NAMES, CertStatus, engine


def native(**kwargs):
    return grid.GridArena(backend="native", **kwargs)


def test_invalid_relaxations():
    dc, ac = grid.dc_ac_maxima_counterexample()
    assert dc < .53 < ac
    assert (dc, ac) == pytest.approx((.5235988, .5408000), abs=5e-8)
    single, forced = grid.parallel_line_counterexample()
    assert (single, forced) == pytest.approx((.51764, .25), abs=5e-6)
    assert single < .6 and forced > .1


def test_case_and_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "andes", None)
    a = grid.GridArena()
    assert a.model_version == "native_ieee14_5gen_dae"
    # Even an importable package needs both pinned files.
    monkeypatch.setitem(sys.modules, "andes", SimpleNamespace(get_case=lambda _: __file__))
    assert grid.GridArena().model_version == a.model_version
    with pytest.raises(ValueError):
        grid.GridArena(backend="andes")
    # A matched pair on the host must not silently change the default.
    monkeypatch.setattr(grid, "_matched_case", lambda: ("ieee14.raw", "ieee14.dyr"))
    assert grid.GridArena().backend == "native"
    matched = grid.GridArena(backend="andes")
    assert matched.backend == "andes" and matched.table is grid._RAW
    assert matched.model_version == "andes_ieee14_raw_dyr"
    assert a.demand.real.sum() == pytest.approx(2.59)
    assert grid.GEN_BUSES == (1, 2, 3, 6, 8)
    assert grid.H == (4, 6.5, 5, 5, 5)
    assert len(grid.OUTAGES) == 16
    boxes = a.get_boxes()
    assert {(b.metadata["p2"], b.metadata["p3"]) for b in boxes} == {
        (25, 25), (25, 45), (45, 25), (45, 45)
    }
    assert all(b.supports == a.supports for b in boxes)
    assert len(set(a.supports)) == len(a.supports) == 8*9*17
    assert () in a.supports
    rng = np.random.default_rng(14)
    for support in a.supports:
        c = a.sample_candidate(boxes[0], support, rng)
        assert c.support == support
        a._check(c)
        assert sum(k in grid.COPY for k in support) <= 1
        assert sum(k in grid.CAP.values() for k in support) <= 1
    instances = grid.generate_instances("dev", 24, 32)
    assert instances == grid.generate_instances("dev", 24, 32)
    assert len({i.load_scale for i in instances if .9 <= i.load_scale <= 1.1}) == 24
    salted = np.random.default_rng([32, *b"arena3_grid", *b"dev"])
    np.testing.assert_array_equal([i.load_scale for i in instances], salted.uniform(.9, 1.1, 24))
    assert instances[0].load_scale != np.random.default_rng([32, *b"dev"]).uniform(.9, 1.1)
    for kwargs in (dict(shunt=(7, 5)), dict(parallel=16), dict(pss=(.25, 1., 1.)),
                   dict(p6=51), dict(p2=35), dict(vset=(1.06,)*5)):
        with pytest.raises(ValueError):
            a.candidate(**kwargs)


def test_prewarm_initializes_solver_and_immutable_contingencies(monkeypatch):
    calls = []
    solve = grid.linprog

    def record(*args, **kwargs):
        calls.append(kwargs["method"])
        return solve(*args, **kwargs)

    monkeypatch.setattr(grid, "linprog", record)
    grid._init_highs.cache_clear()
    a = native()
    a.prewarm()
    misses = grid._network_template.cache_info().misses
    a.prewarm()
    assert calls == ["highs"]
    for line in (None, *grid.OUTAGES):
        for outage in (None, *grid.OUTAGES, *((16,) if line is not None else ())):
            net = grid._network(a.table, line, None, outage)
            assert all(not m.flags.writeable for m in
                       (net.ybus, net.ends, net.stamps, net.ratings))
    assert grid._network_template.cache_info().misses == misses
    assert all(not m.flags.writeable for m in grid._cut_matrices(a.table))
    assert not a._separation_cache
    base = grid._network(a.table, 10, None, 16)
    shunted = grid._network(a.table, 10, (14, 10), 16)
    assert shunted.ybus[13, 13] == pytest.approx(base.ybus[13, 13] + .1j)
    assert shunted.stamps is base.stamps
    with pytest.raises(ValueError):
        base.ybus.setflags(write=True)


def test_ac_balance_switching_and_pencil():
    a = native()
    c = a.candidate(parallel=10, shunt=(14, 10))
    pf = a.power_flow(c)
    v = pf.voltage
    assert pf.mismatch < 1e-8
    assert np.isfinite(v).all() and np.isfinite(pf.flows).all()
    np.testing.assert_allclose(pf.pg, [77.75916298, 45, 45, 50, 44], atol=1e-7)
    # Independently sum both terminal powers and shunt injections.
    balance = a.demand.copy()
    np.add.at(balance, pf.network.ends, pf.flows/100)
    balance[[8, 13]] -= 1j * np.array([.19, .1]) * abs(v[[8, 13]])**2
    balance[grid.GEN] -= (pf.pg + 1j*pf.qg) / 100
    assert max(abs(balance)) < 1e-8
    assert v[0].imag == 0 and abs(v[0]) > c.x[2]
    assert pf.limits[0] == pf.limits[3] == -1
    np.testing.assert_allclose(pf.qg[[0, 3]], [0, -6], atol=1e-8)
    assert pf.network.ybus[3, 6] == pytest.approx(1j / (.20912 * .978))
    assert np.all(abs(pf.flows) <= pf.network.ratings[:, None])

    p = a.linearize(c, pf)
    d = a.damping(c, pf)
    assert np.linalg.cond(p.gy) < 200
    balanced, _ = matrix_balance(p.reduced())
    assert np.linalg.cond(np.linalg.eig(balanced)[1]) < 1000
    assert np.isfinite(d.modes).all() and d.stable
    assert d.min_zeta == pytest.approx(.05935486, abs=1e-7)
    # QZ on the full pencil must recover all the reduced physical roots.
    roots = eigvals(np.block([[p.fx, p.fy], [p.gx, p.gy]]),
                    np.diag(np.r_[p.mass, np.zeros(28)]))
    finite = roots[np.isfinite(roots)]
    assert len(finite) == len(d.modes) == 25
    assert max(min(abs(finite - s)) for s in d.modes) < 1e-8
    assert native(constant_pq_dynamics=True).damping(c, pf).min_zeta != pytest.approx(d.min_zeta)
    off = a.candidate(parallel=10, shunt=(14, 10), pss=(0, 0, 0))
    assert a.damping(off, pf).min_zeta < .05


def test_raw_stock_equilibrium():
    # Stock 40/40 MW is a data check outside the four search classes.
    t = grid._RAW
    net = grid._network(t, None, None, None)
    demand = (np.array(t.pd) + 1j*np.array(t.qd)) / 100
    pf = grid._PowerEquations(t, net, demand, np.array([1.03, 1.03, 1.01, 1.03, 1.03]),
                              np.array([0., 40, 40, 30, 35]), np.eye(5)[0]).solve()
    # Published RAW bus voltages and the four Q-limited PV machines.
    np.testing.assert_allclose(abs(pf.voltage), [
        1.03, 1.01970, 1.00042, .99858, 1.00443, .99871, 1.00682,
        1.01895, 1.00193, .99351, .99245, .98639, .98403, .99063,
    ], rtol=0, atol=1.3e-5)
    np.testing.assert_allclose(pf.qg[1:], [15, 15, 10, 10], atol=1e-8)
    if paths := grid._matched_case():
        modes = grid._andes_modes(paths, pf, 1., grid.STOCK, False)
        assert len(modes) > 25 and np.isfinite(modes).all()


def test_security_and_continuation():
    a = native()
    c = a.candidate(parallel=10, shunt=(14, 10))
    ev = a.evaluate(c)
    assert ev.feasible and ev.status is CertStatus.NUMERICAL
    assert ev.lift_cost == 56 and ev.objective == pytest.approx(-7059.471482)
    assert [s["outage"] for s in ev.extra["cases"]] == [None, *range(17)]
    for s in ev.extra["cases"]:
        assert s["mu"] == .05 and s["first_limit"] is s["fold_mu"] is None
        assert s["alpha"] < 0 and s["min_zeta"] >= .05 and s["peak_mva_ratio"] <= 1
    original, copy = a.power_flow(c, 10), a.power_flow(c, 16)
    np.testing.assert_allclose(original.voltage, copy.voltage)
    assert not original.flows[10].any() and not copy.flows[-1].any()
    np.testing.assert_allclose(original.flows[-1], copy.flows[10])
    np.testing.assert_allclose(copy.pg[1:], [45, 45, 50, 44])
    failure = a.evaluate(a.candidate(shunt=(14, 10)))
    assert not failure.feasible and len(failure.extra["cases"]) == 17
    assert failure.extra["cases"][11]["first_limit"] == "MVA branch 16"

    # An operational endpoint inside the arc is distinct from a nose.
    early = a.continuation(a.power_flow(a.candidate(p8=30, parallel=10, shunt=(14, 10)), 0))
    assert not early.secure and early.fold_mu is None
    assert early.first_limit == "MVA branch 1" and .032 < early.point.mu < .033
    assert max(abs(early.point.flows[1])) == pytest.approx(100., abs=1e-4)
    switched = a.candidate(p6=35, p8=46, vset=(1.034, .996, 1.001, 1.041, .98))
    pf = a.power_flow(switched)
    loaded = a.continuation(pf).point
    assert loaded.mu == .05 and any(mu > 0 for mu, _, _ in loaded.switches)
    fractions = (loaded.pg - pf.pg) / (a.table.pmax - pf.pg)
    np.testing.assert_allclose(fractions, fractions[0])
    assert sum(loaded.pg - pf.pg) > .05 * 259


def test_unsolved_is_unknown(monkeypatch):
    a = native()
    solve = a.power_flow

    def fail_one(c, outage=None):
        if outage == 3:
            raise np.linalg.LinAlgError("singular")
        return solve(c, outage)

    monkeypatch.setattr(a, "power_flow", fail_one)
    ev = a.evaluate(a.candidate(parallel=10, shunt=(14, 10)))
    assert ev.status is ev.violation_cert.status is CertStatus.UNKNOWN
    assert not ev.feasible and isfinite(ev.objective) and ev.extra["errors"] == [(3, "singular")]
    assert not ev.violation_cert.excluded_supports and ev.violation_cert.compatible_supports is None


def test_price_sensitivities_and_no_manufactured_pss():
    fixed = native(stock_controls_fixed=True)
    free = native(stock_controls_fixed=True, zero_existing_charge=True)
    assert len(fixed.supports) == 9*17
    assert fixed.candidate().is_null
    with pytest.raises(ValueError):
        fixed.candidate(pss=(0, 1, 1))
    c = fixed.candidate(parallel=10, shunt=(14, 10))
    ev, ev0 = fixed.evaluate(c), free.evaluate(c)
    assert ev.feasible and ev0.feasible and ev0.objective - ev.objective == pytest.approx(6)
    assert ev0.lift_cost == 50 and ev0.gross_f == ev.gross_f
    box = fixed.get_boxes()[-1]
    gap = (free.compute_box_bound(box, [], None).upper_bound -
           fixed.compute_box_bound(box, [], None).upper_bound)
    assert gap == pytest.approx(6)


def test_all_layouts_and_exact_passive_rows():
    a = native()
    for b in a.get_boxes():
        p2, p3 = b.metadata["p2"], b.metadata["p3"]
        c = a.candidate(p2, p3, pss=(0.,)*3)
        ev = a.evaluate(c)
        assert not ev.feasible and ev.violation_cert.status != CertStatus.VERIFIED
        assert ev.violation_cert.scope_fingerprint == b.scope_fingerprint
        rows = a.prove_resource_rows(c, ev.violation_cert)
        assert len(rows) == 17
        assert all(r.status == CertStatus.VERIFIED and r.box_id == b.box_id for r in rows)
        assert all(r.scope_fingerprint == b.scope_fingerprint for r in rows)
        plain = a.compute_box_bound(b, [], None)
        bound = a.compute_box_bound(b, rows, None)
        assert plain.status is bound.status is CertStatus.VERIFIED
        # Independent exact copper-plate optimum by merit order. The most
        # expensive slack marginal is cheaper than either free generator.
        dispatch = (259 - p2 - p3 - 20, p2, p3, 10, 10)
        cost = sum(Fraction(p*p, 100) + k*p for p, k in zip(dispatch, (16, 24, 30, 32, 36)))
        assert -cost <= plain.upper_bound < -cost + 1e-8
        deficit = 259 - p2 - p3 - 50 - 50 - 100
        if deficit > 0:
            assert rows[0].rhs == rows[1].rhs == 9
            assert rows[0].coeffs == rows[1].coeffs == {"line1-2": 100, "line1-5": 100}
            assert bound.upper_bound == pytest.approx(plain.upper_bound - 40)
        else:
            assert max(r.rhs for r in rows) <= 0
        for support in b.supports:
            covers = all(sum(row.coeffs.get(k, 0) for k in support) >= row.rhs for row in rows)
            assert covers == (deficit <= 0 or bool(set(support) & set(grid.COPY[:2])))
            if covers:
                kit = sum(40 if k in grid.COPY else 2 if k in grid.PSS else 5 for k in support)
                assert -cost - kit <= bound.upper_bound
    for p8, shunt in ((44, (14, 10)), (35, (14, 10)), (44, None)):
        c = a.candidate(p8=p8, parallel=10, shunt=shunt)
        ev = a.evaluate(c)
        assert ev.feasible and ev.objective <= bound.upper_bound


def test_proof_scope_rejects_replay_and_protects_cached_rows(monkeypatch):
    a = native()
    box = a.get_boxes()[0]
    scope = box.scope_fingerprint
    assert len(bytes.fromhex(scope)) == 32
    assert len({b.scope_fingerprint for b in a.get_boxes()}) == 4
    assert native().get_boxes()[0].scope_fingerprint == scope
    c = a.candidate(25, 25, pss=(0.,)*3)
    cert = a.evaluate(c).violation_cert
    rows = a.prove_resource_rows(c, cert)
    row = rows[0]
    assert row.scope_fingerprint == scope and row.rhs > 0
    for record in (box, row):
        with pytest.raises(AttributeError):
            record.scope_fingerprint = "foreign"

    plain = a.compute_box_bound(box, [], None)
    assert a.compute_box_bound(box, [row], None).upper_bound < plain.upper_bound
    for foreign in (replace(row, scope_fingerprint=""), replace(row, scope_fingerprint="bad"),
                    replace(row, box_id=a.get_boxes()[1].box_id)):
        assert a.compute_box_bound(box, [foreign], None) == plain
    for stale in (replace(box, supports=box.supports[:17]),
                  replace(box, metadata={**box.metadata, "p2": 45})):
        assert a.compute_box_bound(stale, rows, None) == a.compute_box_bound(stale, [], None)
    for other in (native(zero_existing_charge=True), native(stock_controls_fixed=True),
                  native(instance=grid.GridInstance(nextafter(1., inf)))):
        target = other.get_boxes()[0]
        assert target.scope_fingerprint != scope
        assert other.compute_box_bound(target, rows, None) == other.compute_box_bound(target, [], None)
        # Even replaying the matching source box with its rows cannot bypass the arena.
        assert other.compute_box_bound(box, rows, None) == other.compute_box_bound(box, [], None)

    def unexpected_scan(box_id):
        pytest.fail(f"repeated the subset scan for {box_id}")

    monkeypatch.setattr(a, "_separate", unexpected_scan)
    row.coeffs.clear()
    row.excluded_supports = ()
    other_failure = a.candidate(25, 25, shunt=(14, 10))
    replay = a.prove_resource_rows(other_failure, a.evaluate(other_failure).violation_cert)
    assert len(replay) == 17 and all(r.proof_sec == 0 for r in replay)
    assert replay[0].coeffs == {"line1-2": 100, "line1-5": 100}
    assert replay[0].excluded_supports == rows[1].excluded_supports != ()


def test_tightened_dev_cut_sets_reduce_live_frontier():
    instance, = grid.generate_instances("dev", 1, 0)
    a = native(instance=instance)
    a.prewarm()
    box = a.get_boxes()[0]
    run = engine.run_arm(a, "M_full", instance_id=instance.instance_id, seed=14,
                         cpu_deadline_sec=.35)
    rows = [r for r in run.resource_rows if r.box_id == box.box_id]
    assert len(rows) == 17 and run.ledger.n_rejected_foreign_rows == 0

    # Independent cut around buses 2..14. All load is on this side, with at
    # most 150 MW local generation. Tripping either bus 1 line leaves a
    # 100 MVA import path plus any installed copy across this same cut.
    demand = 259 * Fraction(instance.load_scale)
    local = 25 + 25 + 50 + 50
    infeasible = {s for s in box.supports
                  if local + 100 + 100 * len({"line1-2", "line1-5"}.intersection(s)) < demand}
    assert len(infeasible) == 1080 and () in infeasible
    for row in rows:
        expected = infeasible if row.scope_meta["outage"] in (0, 1) else set()
        assert set(row.excluded_supports) == expected
    live = run.extra["frontier"][box.box_id]
    assert 0 < len(live) < len(box.supports)
    assert set(live) == set(box.supports) - infeasible
    assert run.trace[0]["box_id"] == box.box_id and run.trace[0]["support"] == ()
    assert all(t["support"] in live for t in run.trace[1:] if t["box_id"] == box.box_id)


def test_lp_proposal_cannot_certify_its_own_objective(monkeypatch):
    a = native()
    b = a.get_boxes()[-1]
    optimum = a.compute_box_bound(b, [], None)
    # Even a wildly nonstationary proposal must pay the box correction.
    bogus = SimpleNamespace(success=True, fun=1e10, ineqlin=SimpleNamespace(marginals=[-200.]))
    monkeypatch.setattr(grid, "linprog", lambda *args, **kwargs: bogus)
    loose = a.compute_box_bound(b, [], None)
    assert loose.status is CertStatus.VERIFIED and loose.upper_bound > optimum.upper_bound


@pytest.mark.parametrize(("scale", "expected_45"), [
    (Fraction(np.int64(2**52 - 1639), np.int64(2**52)), -5758.50999999821),
    # Separate tangent-square overflow probe, previously -7901780.348486021.
    (Fraction(np.int64(4303557231), np.int64(2**32 + 1)), -5768.344322559764),
])
def test_nested_numpy_load_matches_float_cuts_and_copper_plate(scale, expected_45):
    actual = native(instance=grid.GridInstance(scale))
    reference = native(instance=grid.GridInstance(float(scale)))
    assert type(actual.instance.load_scale) is float
    assert actual.instance == reference.instance
    for box, ref_box in zip(actual.get_boxes(), reference.get_boxes()):
        assert box.scope_fingerprint == ref_box.scope_fingerprint
        rows = actual._separate(box.box_id)
        ref_rows = reference._separate(ref_box.box_id)
        # Compare every outage, including RHS, coefficients and excluded supports.
        assert [replace(r, proof_sec=0.) for r in rows] == [
            replace(r, proof_sec=0.) for r in ref_rows]
        bound = actual.compute_box_bound(box, rows, None)
        assert bound == reference.compute_box_bound(ref_box, ref_rows, None)
        if box.box_id == "P2=45,P3=45":
            assert bound.status is CertStatus.VERIFIED
            assert bound.upper_bound == pytest.approx(expected_45, abs=1e-8)


def test_copper_plate_rebuilds_nested_numpy_inputs_before_tangent_arithmetic():
    lo, hi = native()._bounds("P2=45,P3=45")
    # This rational would round to 259.0 as binary64. Preserve the exact dual.
    demand = Fraction(259 * 2**54 + 1, 2**54)
    expected = grid._copper_plate(lo, hi, demand, 0)

    def nested(x, dtype):
        return Fraction(dtype(x.numerator), dtype(x.denominator))

    actual = grid._copper_plate([nested(x, np.int32) for x in lo],
                                [nested(x, np.int32) for x in hi],
                                nested(demand, np.int64), np.int32(0))
    assert actual == expected
    assert actual.notes != grid._copper_plate(lo, hi, float(demand), 0).notes


def test_grid_cover_compares_nested_numpy_row_values_exactly():
    a = native()
    box = a.get_boxes()[0]
    row = a._separate(box.box_id)[0]
    # Weaken the 9 MW RHS by 2**-58. The same 100 MW copies still cover it.
    nested = replace(row, rhs=Fraction(np.int64(9 * 2**58 - 1), np.int64(2**58)),
                     coeffs={k: Fraction(np.int32(v), np.int32(1))
                             for k, v in row.coeffs.items()})
    assert a.compute_box_bound(box, [nested], None) == a.compute_box_bound(box, [row], None)


def test_noninteger_load_outward_rounding_and_feasible_unreinforced_layout():
    high = native(instance=grid.GridInstance(1.099999))
    c = high.candidate(25, 25)
    rows = high.prove_resource_rows(c, high.evaluate(c).violation_cert)
    exact = 259 * Fraction(high.instance.load_scale) - 250
    assert rows[0].rhs <= exact < nextafter(rows[0].rhs, inf)

    low = native(instance=grid.GridInstance(.9))
    # Matching schedule IDs alone do not suffice to reuse a proof.
    first = low.get_boxes()[0]
    assert low.compute_box_bound(first, rows, None) == low.compute_box_bound(first, [], None)
    b = low.get_boxes()[-1]
    failed = low.candidate(pss=(0, 0, 0))
    rows = low.prove_resource_rows(failed, low.evaluate(failed).violation_cert)
    assert max(r.rhs for r in rows) <= 0
    bound = low.compute_box_bound(b, rows, None)
    for parallel, shunt in ((None, None), (None, (9, 10)), (0, None), (12, (9, 10))):
        c = low.candidate(p8=12, vset=(1.011, 1.015, 1.019, 1.05, 1.035),
                          parallel=parallel, shunt=shunt)
        ev = low.evaluate(c)
        assert ev.feasible and ev.objective <= bound.upper_bound


def test_all_ten_arms():
    a = native()
    a.prewarm()
    fixed_data = (grid._init_highs, grid._network_template, grid._cut_matrices)
    misses = [f.cache_info().misses for f in fixed_data]
    runs = engine.run_all_arms(a, instance_id=a.instance.instance_id, seed=14, cpu_deadline_sec=1.0)
    assert tuple(runs) == ARM_NAMES
    assert [f.cache_info().misses for f in fixed_data] == misses
    # The same separation must be paid for in both arms. Ledger proof CPU
    # alone includes time spent copying cached rows even on a cache hit.
    full = runs["M_full"].resource_rows
    frozen = runs["M_frozen_inc"].resource_rows
    assert full[0].scope_fingerprint == frozen[0].scope_fingerprint
    assert full[0].proof_sec > 0 and frozen[0].proof_sec > 0
    for arm, run in runs.items():
        ledger = run.ledger
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec + 1e-12
        assert all(isfinite(v) and v >= 0 for v in vars(ledger).values())
        assert ledger.n_evals == len(run.trace) == ledger.n_base_evals + ledger.n_lift_evals > 0
        assert all(isfinite(t["objective"]) and t["cpu_sec"] <= 1 for t in run.trace)
        assert isfinite(run.returned_value) and run.best_verified_value is None
        # Numerical witnesses cannot close a continuous box. No oracle
        # labels are assumed for these boxes.
        assert not run.pruned_box_ids and all(c.shadow_only for c in run.cuts)
        assert ledger.n_false_cut_flags == ledger.n_cuts == 0
        if arm in ("M_full", "M_frozen_inc"):
            assert ledger.n_resource_rows > 0 and ledger.proof_sec > 0
        else:
            assert ledger.n_resource_rows == 0
        if arm in ("P_feasible_first", "D_domain_rival"):
            assert run.feasible and run.best_numerical_candidate is not None
            assert a.evaluate(run.best_numerical_candidate, False).objective == run.returned_value
