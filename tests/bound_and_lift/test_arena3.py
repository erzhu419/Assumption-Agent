"""IEEE14 regressions. All eleven arms use the native simulator."""

import sys
from dataclasses import replace
from fractions import Fraction
from math import inf, isfinite, nextafter
from time import process_time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigvals, matrix_balance

from bound_and_lift.arenas import arena3_grid as grid
from bound_and_lift.core import ARM_NAMES, CertStatus, engine
from bound_and_lift.core.types import (
    DelegateEvent, RefinementAdapter, StaticRivalAdapter, SupportBoundAdapter, WarmStartAdapter,
)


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
    for box in matched.get_boxes():
        assert matched._cross_contingency_excluded(box.box_id) == ()
        assert len(matched._separate(box.box_id)) == 17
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
    c = a.candidate(parallel=10, shunt=(14, 10))
    ev = a.evaluate(c)
    assert ev.status is ev.violation_cert.status is CertStatus.UNKNOWN
    assert not ev.feasible and isfinite(ev.objective) and ev.extra["errors"] == [(3, "singular")]
    assert not ev.violation_cert.excluded_supports and ev.violation_cert.compatible_supports is None
    result = a.refine(a.get_boxes()[-1], c.support, c, .5, extract_cert=True)
    assert result.failure_signature == (c.box_id, c.support, ev.extra["worst_outage"], "unsolved")
    assert result.eval_result.violation_cert.status is CertStatus.UNKNOWN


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
        *rows, preventive = a.prove_resource_rows(c, ev.violation_cert)
        assert len(rows) == 17 and preventive.scope_meta["outages"] == (0, 10)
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


def test_native_preventive_dispatch_preconditions():
    a = native()
    edges = [line[:2] for line in (*grid.LINES, *a.table.transformers)]
    assert [edge for edge in edges if 1 in edge] == [(1, 2), (1, 5)]
    assert grid.LINES[1][:3] == (1, 5, .05403)
    assert grid.LINES[10][:3] == (7, 9, 0)
    assert [e for e in edges if len({7, 8}.intersection(e)) == 1] == [(7, 9), (4, 7)]
    assert grid.RATINGS[16] == 20 and a.table.transformers[0][:2] == (4, 7)
    assert a.table.pd[6:8] == (0, 0) and grid.GEN_BUSES == (1, 2, 3, 6, 8)
    assert tuple(grid._HI[:2]) == (50, 50) and 20 + 30 == grid._HI[1]
    assert grid.BASE == 100 and grid.VMAX == 1.10
    loss_factor = Fraction(5403, 100000) / (100 * Fraction(11, 10)**2)
    assert 2 * loss_factor * 100 < 1
    assert 100 - loss_factor * 100**2 < 96
    without_shunts = grid._network(replace(a.table, shunts=()), None, None, None)
    for bus in grid.CAP:
        shunted = grid._network(a.table, None, (bus, 10), None)
        np.testing.assert_array_equal(shunted.ybus.real, without_shunts.ybus.real)
    for i in (0, 1):
        net = grid._network(a.table, i, None, 0)
        assert net.ratings[1] + net.ratings[-1] == 96 + 104
    # Removing every PSS changes damping, leaving equilibrium dispatch intact.
    np.testing.assert_array_equal(a.power_flow(a.candidate(), 0).pg,
                                  a.power_flow(a.candidate(pss=(0.,)*3), 0).pg)


@pytest.mark.parametrize("line", [0, 1, 10])
def test_outage_16_trips_only_the_copy(line):
    a = native()
    c = a.candidate(parallel=line, shunt=(14, 10))
    tripped = a.power_flow(c, 16)
    original = a.power_flow(a.candidate(shunt=(14, 10)))
    assert not tripped.network.stamps[-1].any()
    np.testing.assert_array_equal(tripped.network.stamps[:-1], original.network.stamps)
    np.testing.assert_array_equal(tripped.network.ybus, original.network.ybus)
    np.testing.assert_allclose(tripped.flows[:-1], original.flows)
    assert all(tripped.flows[e].any() for e in (0, 1, 10))
    for outage in (0, 10):
        net = grid._network(a.table, line, None, outage)
        assert not net.stamps[outage].any() and net.stamps[-1].any()
    assert c.support not in a._cross_contingency_excluded(c.box_id)


def test_combined_dev_screen_matches_exact_preventive_dispatch():
    passive = combined = total = 0
    for instance in grid.generate_instances("dev", 4, 0):
        a = native(instance=instance)
        demand = 259 * Fraction(instance.load_scale)
        assert sum(map(grid._exact, a._mw)) == demand
        assert a.demand.real.sum() * grid.BASE == pytest.approx(float(demand), abs=1e-12)
        for box in a.get_boxes():
            *rows, row = a._separate(box.box_id)
            assert row.status is CertStatus.VERIFIED and row.scope_fingerprint == box.scope_fingerprint
            assert row.coeffs == {"line1-2": 104, "line1-5": 104, "line7-9": 30}
            assert "Outage 16" in row.notes
            rhs = demand - 166 - box.metadata["p2"] - box.metadata["p3"]
            assert row.rhs <= rhs < nextafter(row.rhs, inf)
            expected = {s for s in box.supports
                        if 104 * len({"line1-2", "line1-5"}.intersection(s))
                        + 30 * ("line7-9" in s) < rhs}
            assert set(row.excluded_supports) == expected
            old = {s for r in rows for s in r.excluded_supports}
            passive += len(old)
            combined += len(old | expected)
            total += len(box.supports)
    assert (passive, combined, total) == (5400, 14472, 19584)
    assert f"{combined / total:.2%}" == "73.90%"


def test_preventive_screen_resolves_sub_ulp_demand():
    scale = 256 / 259
    above = native(instance=grid.GridInstance(scale))
    below = native(instance=grid.GridInstance(nextafter(scale, 0.)))
    assert float(sum(above._mw)) == 256 and sum(above._mw) > 256 > sum(below._mw)
    assert () in above._cross_contingency_excluded("P2=45,P3=45")
    assert () not in below._cross_contingency_excluded("P2=45,P3=45")


def test_sampled_exclusions_fail_complete_ac_security_checks():
    a = native()
    for c in (a.candidate(), a.candidate(p8=20, shunt=(14, 10)),
              a.candidate(25, 25, parallel=10, shunt=(14, 10)),
              a.candidate(parallel=2, pss=(.5, 1.5, 0.), shunt=(4, 5)),
              a.candidate(25, 45, pss=(0.,)*3, parallel=15)):
        assert c.support in a._cross_contingency_excluded(c.box_id)
        ev = a.evaluate(c, extract_cert=False)
        assert not ev.feasible and ev.status is CertStatus.NUMERICAL and not ev.extra["errors"]
        cases = {s["outage"]: s for s in ev.extra["cases"]}
        copy = any(k in grid.COPY for k in c.support)
        assert set(cases) == {None, *range(17 if copy else 16)}
        assert all(s["n_modes"] == 25 and "mu" in s for s in cases.values())
        assert min(cases[e]["min_slack"] for e in (0, 10)) < -1e-9
    warm = a._start()
    assert a.evaluate(warm).feasible and warm.support not in a._cross_contingency_excluded(warm.box_id)


def test_support_bound_uses_only_supplied_verified_rows_and_minimum_kit():
    a = native()
    box = a.get_boxes()[-1]
    c = a.candidate()
    rows = a.prove_resource_rows(c, a.evaluate(c).violation_cert)
    row = rows[-1]
    plain = a.compute_box_bound(box, (), None)
    assert a.support_bound(box, (), ()) == a.compute_box_bound(box, rows[:-1], None) == plain
    assert a.compute_box_bound(box, rows, None).upper_bound == pytest.approx(plain.upper_bound - 40)
    for proof in (row, replace(row, excluded_supports=()), replace(row, rhs=0., coeffs={})):
        cut = a.support_bound(box, c.support, (proof,))
        assert cut.status is CertStatus.VERIFIED and cut.upper_bound == -inf
    for foreign in (replace(row, scope_fingerprint="bad"), replace(row, box_id="bad"),
                    replace(row, status=CertStatus.NUMERICAL)):
        assert a.support_bound(box, (), (foreign,)) == plain
    assert a.support_bound(replace(box, scope_fingerprint="bad"), (), rows) is None
    warm = a._start()
    assert a._charge(warm.support, warm.z) == 56
    assert a.support_bound(box, warm.support, rows) == grid._copper_plate(
        *a._bounds(box.box_id), sum(a._mw), 51)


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
    assert len(replay) == 18 and all(r.proof_sec == 0 for r in replay)
    assert replay[0].coeffs == {"line1-2": 100, "line1-5": 100}
    assert replay[0].excluded_supports == rows[1].excluded_supports != ()


def test_tightened_dev_cut_sets_reduce_live_frontier():
    instance, = grid.generate_instances("dev", 1, 0)
    a = native(instance=instance)
    a.prewarm()
    box = a.get_boxes()[0]
    run = engine.run_arm(a, "M_full", instance_id=instance.instance_id, seed=14,
                         cpu_deadline_sec=1.)
    rows = [r for r in run.resource_rows if r.box_id == box.box_id]
    assert len(rows) == 18 and run.ledger.n_rejected_foreign_rows == 0

    # Independent cut around buses 2..14. All load is on this side, with at
    # most 150 MW local generation. Tripping either bus 1 line leaves a
    # 100 MVA import path plus any installed copy across this same cut.
    demand = 259 * Fraction(instance.load_scale)
    local = 25 + 25 + 50 + 50
    infeasible = {s for s in box.supports
                  if local + 100 + 100 * len({"line1-2", "line1-5"}.intersection(s)) < demand}
    assert len(infeasible) == 1080 and () in infeasible
    for row in rows[:-1]:
        expected = infeasible if row.scope_meta["outage"] in (0, 1) else set()
        assert set(row.excluded_supports) == expected
    assert set(rows[-1].excluded_supports) == infeasible
    live = run.extra["frontier"][box.box_id]
    assert 0 < len(live) < len(box.supports)
    assert set(live) == set(box.supports) - infeasible
    assert run.trace[0]["support"] == a._start().support
    assert run.trace[1]["box_id"] == box.box_id and run.trace[1]["support"] == ()
    # Feedback is applied after all observations from the first refinement.
    routed = next(i for i, t in enumerate(run.trace) if "excluded_supports" in t)
    assert set(run.trace[routed]["excluded_supports"]) == infeasible
    assert all(t["support"] in live for t in run.trace[routed+1:] if t["box_id"] == box.box_id)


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
            passive = actual.compute_box_bound(box, rows[:-1], None)
            assert passive.upper_bound == pytest.approx(expected_45, abs=1e-8)
            assert bound.upper_bound == pytest.approx(expected_45 - 40, abs=1e-8)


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


def test_grid_adapters_and_random_delegate_starts(monkeypatch):
    warm, cold = native(), native(cold_start=True)
    for protocol in (WarmStartAdapter, RefinementAdapter, SupportBoundAdapter, StaticRivalAdapter):
        assert isinstance(warm, protocol)
    assert warm.warm_start_candidate() == warm._start()
    assert cold.warm_start_candidate() is None
    assert warm.get_boxes() == cold.get_boxes()
    bounds = dict.fromkeys(grid._CLASSES, 0.)
    starts = []
    for a in (warm, cold):
        monkeypatch.setattr(a, "_start", lambda: pytest.fail("delegate re-injected the warm start"))
        first, _ = next(iter(a.run_feasible_first(.5, np.random.default_rng(14))))
        domain, _ = next(iter(a.run_domain_rival(.5, np.random.default_rng(14), bounds)))
        for c in (first, domain):
            a._check(c)
        starts.append((first, domain))
    assert starts[0] == starts[1]
    run = engine.run_arm(cold, "P_feasible_first", instance_id=cold.instance.instance_id,
                         seed=14, cpu_deadline_sec=.3)
    assert run.trace and not run.extra.get("warm_start_evaluated")


def test_static_exchange_cannot_reinject_charged_start(monkeypatch):
    a = native()
    warm = a._start()
    neighbor = a.candidate(parallel=10, shunt=(14, 5))
    moves = iter((neighbor, warm))
    monkeypatch.setattr(a, "_exchange", lambda c, rng: next(moves))
    # Make the first neighbor the center and force the second exchange to undo it.
    def single_trial(c, active, end):
        yield c, a.evaluate(c, extract_cert=False)

    monkeypatch.setattr(a, "_active_search", single_trial)
    stream = (item for item in a.run_static_rival(2., np.random.default_rng(5), {})
              if not isinstance(item, DelegateEvent))
    first, ev = next(stream)
    assert first == neighbor and ev.feasible
    assert next(stream)[0] != warm
    assert next(stream)[0] != warm


def test_refinement_sqp_full_rescoring_and_best_feasible(monkeypatch):
    a = native()
    a.prewarm()
    box, start = a.get_boxes()[-1], a._start()
    calls = []
    solve = a._sqp

    def record(c, active, reserve, end):
        calls.append(tuple(active))
        return solve(c, active, reserve, end)

    monkeypatch.setattr(a, "_sqp", record)
    result = a.refine(box, start.support, start, 1.5, active_constraints=("outage=10",))
    assert 0 < result.cpu_sec <= 1.5 and 1 <= len(calls) <= 4
    assert calls[0][:2] == (None, 10) and "outage=10" in result.active_constraints
    assert 2 <= len(result.observations) <= 5
    assert result.observations[0][0] == start
    assert result.observations[0][1].feasible
    offsets = result.observation_cpu_offsets
    assert len(offsets) == len(result.observations)
    assert 0 < offsets[0] < offsets[-1] <= result.cpu_sec
    assert all(earlier < later for earlier, later in zip(offsets, offsets[1:]))
    assert result.observations[-1] == (result.candidate, result.eval_result)
    for c, ev in result.observations:
        assert c.support == start.support and ev.violation_cert is None
        assert [s["outage"] for s in ev.extra["cases"]] == [None, *range(17)]
        assert all("mu" in s and s["n_modes"] == 25 for s in ev.extra["cases"])
    best = max((ev.objective for _, ev in result.observations if ev.feasible))
    assert result.best_feasible_eval.objective == best
    assert a.evaluate(result.best_feasible_candidate, False).objective == best
    assert a.refine(box, start.support, start, 0.) is None


def test_refinement_deadline_preserves_endpoint_and_routes_once(monkeypatch):
    a = native()
    box = a.get_boxes()[0]
    support = ("pss1",)
    start = a.sample_candidate(box, support, np.random.default_rng(7))
    attempted = []

    def interrupt(c, active, reserve, end):
        attempted.append(c.support)
        raise grid._Deadline

    monkeypatch.setattr(a, "_sqp", interrupt)
    result = a.refine(box, support, None, .5, rng=np.random.default_rng(7), extract_cert=True)
    assert attempted == [support] and result.candidate == start
    ev = result.eval_result
    assert result.observations == ((start, ev),) and not ev.feasible
    assert result.best_feasible_eval is result.best_feasible_candidate is None
    assert result.failure_signature == (box.box_id, support, ev.extra["worst_outage"],
                                        ev.violation_cert.mode)
    assert ev.violation_cert.scope_fingerprint == box.scope_fingerprint
    assert ev.violation_cert.ranking_scores == a.evaluate(start).violation_cert.ranking_scores


@pytest.mark.parametrize("cold_start", [False, True])
def test_static_rival_preprocesses_every_box_and_only_searches_survivors(monkeypatch, cold_start):
    a = native(cold_start=cold_start)
    a.prewarm()
    exclusions = {}
    bounds = dict.fromkeys(grid._CLASSES, 0.)
    separate, evaluate = a._separate, a.evaluate
    warm = a._start()

    def record(box_id):
        assert box_id not in exclusions
        rows = separate(box_id)
        exclusions[box_id] = {s for r in rows for s in r.excluded_supports}
        return rows

    def check(c, *args, **kwargs):
        assert exclusions.keys() == bounds.keys()
        assert c != warm and c.support not in exclusions[c.box_id]
        return evaluate(c, *args, **kwargs)

    monkeypatch.setattr(a, "_separate", record)
    monkeypatch.setattr(a, "evaluate", check)
    if cold_start:
        monkeypatch.setattr(a, "_start", lambda: pytest.fail("cold rival used warm center"))
    # This exchange loses the 7-9 copy, so the rival must fall back to a survivor.
    monkeypatch.setattr(a, "_exchange", lambda c, rng: a.candidate())
    t0 = process_time()
    stream = iter(a.run_static_rival(.65, np.random.default_rng(14), bounds))
    for box in a.get_boxes():
        box_id = box.box_id
        event = next(stream)
        assert isinstance(event, DelegateEvent) and event.proof_sec > 0
        assert event.box_scopes == {box_id: box.scope_fingerprint}
        assert len(event.resource_rows) == 18
        assert all(row.scope_fingerprint == box.scope_fingerprint for row in event.resource_rows)
        assert event.excluded_supports == {box_id: tuple(sorted(exclusions[box_id]))}
    observations = list(stream)
    assert process_time() - t0 <= .65
    assert observations and all(exclusions.values()) and not a._separation_cache


def test_static_rival_reports_dev_proofs_and_frontier():
    dev1 = grid.generate_instances("dev", 4, 0)[1]
    a = grid.GridArena(dev1)
    a.prewarm()
    result = engine.run_arm(a, "D_static", instance_id=dev1.instance_id, seed=0,
                            cpu_deadline_sec=.5)
    assert result.ledger.proof_sec > 0
    assert result.ledger.n_resource_rows == len(result.resource_rows) == 72
    assert result.ledger.n_rejected_foreign_rows == 0
    assert result.ledger.n_support_cuts == len(result.support_cuts) == 4104
    assert all(cut.proof_refs for cut in result.support_cuts)
    assert sum(len(v) for v in result.extra["frontier"].values()) == 792


def test_static_rival_rejects_foreign_grid_rows_and_exclusions(monkeypatch):
    dev0, _, _, dev3 = grid.generate_instances("dev", 4, 0)
    source, target = grid.GridArena(dev0), grid.GridArena(dev3)
    target.prewarm()
    monkeypatch.setattr(target, "_separate", source._separate)
    result = engine.run_arm(target, "D_static", instance_id=dev3.instance_id, seed=0,
                            cpu_deadline_sec=.5)
    assert result.ledger.n_rejected_foreign_rows == 72
    assert result.ledger.n_resource_rows == len(result.resource_rows) == 0
    assert result.ledger.n_support_cuts == len(result.support_cuts) == 0
    frontier = result.extra["frontier"]
    assert sum(len(v) for v in frontier.values()) == 4896
    assert frontier == {box.box_id: box.supports for box in target.get_boxes()}


def test_all_eleven_arms():
    a = native()
    a.prewarm()
    fixed_data = (grid._init_highs, grid._network_template, grid._cut_matrices)
    misses = [f.cache_info().misses for f in fixed_data]
    runs = engine.run_all_arms(a, instance_id=a.instance.instance_id, seed=14, cpu_deadline_sec=1.0)
    assert tuple(runs) == ARM_NAMES and len(runs) == 16 and "D_static" in runs and "D_static_routed" in runs
    warm = a.evaluate(a._start(), False)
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
        if arm in ("A0_cuts_only", "A1_bound_cuts", "A2_routing_cuts", "M_full", "M_frozen_inc", "D_static", "D_static_routed"):
            assert ledger.n_resource_rows > 0 and ledger.proof_sec > 0
        else:
            assert ledger.n_resource_rows == 0
        if arm == "B1_null_only":
            assert not run.extra.get("warm_start_evaluated") and ledger.n_lift_evals == 0
        else:
            assert run.extra["warm_start_evaluated"] and run.extra["warm_start_feasible"]
            assert run.trace[0]["candidate_id"] == warm.candidate_id
            assert sum(t["candidate_id"] == warm.candidate_id for t in run.trace) == 1
            assert ledger.eval_lift_sec > 0
            assert run.feasible and run.best_numerical_candidate is not None
            assert a.evaluate(run.best_numerical_candidate, False).objective == run.returned_value
