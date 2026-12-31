"""Exact transfer cuts, physical witnesses and Phase 1 grid integration."""

import json
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import combinations
from math import inf, isfinite, lcm, nextafter
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from bound_and_lift import runner
from bound_and_lift.arenas import arena3_grid as native
from bound_and_lift.arenas import arena3_multitopology as multi
from bound_and_lift.core import engine
from bound_and_lift.core.types import CertStatus, PHASE1_ARM_NAMES

ARENAS = ("3_14s", "3_30_1", "3_30_2")

# Independent case30 reference in original MATPOWER circuit order. The net
# demands subtract nameplate generation and are expressed in tenths of MW.
NET10 = (
    -800, -583, 24, 76, 0, 0, 228, 300, 0, 58, 0, 112, -400, 62, 82,
    35, 90, 32, 95, 22, 175, -500, -268, 87, 0, 35, -550, 0, 24, 106,
)
BRANCHES = (
    (1, 2, 130), (1, 3, 130), (2, 4, 65), (3, 4, 130),
    (2, 5, 130), (2, 6, 65), (4, 6, 90), (5, 7, 70),
    (6, 7, 130), (6, 8, 32), (6, 9, 65), (6, 10, 32),
    (9, 11, 65), (9, 10, 65), (4, 12, 65), (12, 13, 65),
    (12, 14, 32), (12, 15, 32), (12, 16, 32), (14, 15, 16),
    (16, 17, 16), (15, 18, 16), (18, 19, 16), (19, 20, 32),
    (10, 20, 32), (10, 17, 32), (10, 21, 32), (10, 22, 32),
    (21, 22, 32), (15, 23, 16), (22, 24, 16), (23, 24, 16),
    (24, 25, 16), (25, 26, 16), (25, 27, 16), (28, 27, 65),
    (27, 29, 16), (27, 30, 16), (29, 30, 16), (8, 28, 32),
    (6, 28, 32),
)


def _anchor_net_demand(two_pockets):
    w = {i: Fraction(v, 10) for i, v in enumerate(NET10, 1)}
    w[8] += 3
    if two_pockets:
        for bus in (29, 30):
            w[bus] *= Fraction(5, 4)
    else:
        w[10] += Fraction(13, 4)
    return w


def test_exact_rational_parallel_circuits_and_trivial_partitions():
    # The reverse-oriented parallel pair must add. Scaling these capacities
    # together with the bus deficits also exceeds the range of int64.
    w = {1: Fraction(7, 3) + Fraction(1, 2**80), 2: -5, 3: Fraction(4, 7), 4: -1}
    edges = ((1, 2, Fraction(1, 5)), (2, 1, Fraction(1, 2)), (1, 3, Fraction(2, 13)),
             (2, 4, Fraction(1, 17)), (3, 4, Fraction(1, 19)))
    for e in (None, *range(len(edges))):
        deficits = {}
        for n in range(len(w) + 1):
            for region in combinations(w, n):
                imports = sum(c for k, (u, v, c) in enumerate(edges)
                              if k != e and (u in region) != (v in region))
                deficits[frozenset(region)] = sum(w[i] for i in region) - imports
        value, buses = multi.exact_mincut_deficit(w, edges, e)
        assert value == deficits[buses] == max(deficits.values())
    assert multi.exact_mincut_deficit({1: -2, 2: -1}, ()) == (0, frozenset())
    assert multi.exact_mincut_deficit({1: 2, 2: 1}, ()) == (3, {1, 2})


def test_union_rejects_internal_copy_even_when_both_singletons_pass():
    w, edges = {1: 1, 2: 1, 3: -2}, ((1, 2, 2),)
    supports = ((), ("copy",))
    assert multi.exact_mincut_deficit(w, edges, 0) == (2, {1, 2})
    rows = multi.separate_mincut(w, edges, (0,), ("copy",), 1, supports, "box", "scope")
    base, = (r for r in rows if r.scope_meta["outage"] is None)
    assert base.coeffs == {} and base.excluded_supports == supports
    cuts = {r.scope_meta["buses"]: r for r in rows if r.scope_meta["outage"] == 0}
    assert set(cuts) == {(1,), (2,), (1, 2)}
    assert cuts[1, 2].coeffs == {} and cuts[1, 2].excluded_supports == supports
    for region in ((1,), (2,)):
        assert cuts[region].coeffs == {"copy": 2}
        assert cuts[region].excluded_supports == ((),)


def test_binary_row_matches_every_single_copy_trip():
    # The first eligible line is internal to the supply side, hence u=0.
    capacities = {"internal": 0, "a": Fraction(1, 3), "b": 1, "c": 2, "d": 5}
    edges = ((2, 3, 12), *((1, 2, c) for c in capacities.values() if c))
    supports = tuple(s for n in range(3) for s in combinations(capacities, n))
    for d in (Fraction(1, 3), Fraction(1, 2), 1, 2):
        w = {1: sum(capacities.values()) + d + multi.TOL_MW, 2: -100, 3: -100}
        rows = multi.separate_mincut(w, edges, range(5), tuple(capacities), 2,
                                     supports, "box", "scope")
        base, = (r for r in rows if r.scope_meta["outage"] is None)
        assert base.rhs == 2
        assert base.coeffs == {k: 1 for k, c in capacities.items() if c >= d}
        for s in supports:
            total = sum(capacities[k] for k in s)
            explicit = total >= d and all(total - capacities[k] >= d for k in s)
            linear = sum(base.coeffs.get(k, 0) for k in s) >= base.rhs
            assert explicit == linear == (s not in base.excluded_supports)
        assert all(("c", "d") not in row.excluded_supports for row in rows)


def test_tolerance_precedes_positivity_and_exact_exclusion_precedes_rounding():
    tol, eps = Fraction(1, 1000), Fraction(1, 2**80)

    def outage_rows(demand):
        rows = multi.separate_mincut({1: demand, 2: -10}, ((1, 2, 1),), (0,), ("copy",),
                                     1, ((), ("copy",)), "box", "scope")
        return [r for r in rows if r.scope_meta["outage"] == 0]

    assert not outage_rows(tol - eps) and not outage_rows(tol)
    assert outage_rows(tol + eps)[0].rhs == eps
    assert outage_rows(1 + tol)[0].excluded_supports == ((),)
    row, = outage_rows(1 + tol + eps)
    assert row.rhs == 1 < 1 + eps < nextafter(row.rhs, inf)
    assert row.excluded_supports == ((), ("copy",))


def test_170_spatial_mincuts_equal_full_integer_enumeration():
    sets, crossing, capacity = native._cut_matrices(native._NATIVE)
    assert len(sets) == 2**14 - 2
    # Include empty and full sets, which the Phase 0 matrix omits.
    sets = np.vstack((sets, np.zeros(14, bool), np.ones(14, bool)))
    crossing = np.vstack((crossing, np.zeros((2, len(native.RATINGS)), bool)))
    capacity = np.r_[capacity, 0, 0].astype(object)
    for j, draw in enumerate(multi.generate_instances("phase1_dev", 10, 814, arena="3_14s")):
        a = multi.Arena3MultiTopology(draw)
        assert 238 <= sum(a._mw) <= 264
        assert {i for i, p in enumerate(a._mw, 1) if not p} == {1, 7, 8}
        assert len({a._mw[i] / Fraction(str(a.table.pd[i])) for i in (1, 5, 12)}) == 3
        assert a.eligible == native.OUTAGES and len(a.table.edges) == 20
        assert len(a.supports) == len(set(a.supports)) == 1224
        box = a.get_boxes()[j % 4]
        w = a._net_mw(box.box_id)
        scale = lcm(*(p.denominator for p in w.values()))
        mw = np.array([int(w[i]*scale) for i in range(1, 15)], dtype=object)
        gap = sets @ mw - capacity * scale
        for e in (None, *native.OUTAGES):
            exact, region = multi.exact_mincut_deficit(w, a.table.edges, e)
            values = gap.copy()
            if e is not None:
                values[crossing[:, e]] += native.RATINGS[e] * scale
            assert exact == Fraction(max(values), scale), (j, e, region)


def test_matpower_integrity_and_lazy_templates():
    a = multi.Arena3MultiTopology("3_30_1")
    t = a.table
    assert len(t.pd) == 30 and len(t.branches) == 41
    assert t.gen_buses == (1, 2, 22, 27, 23, 13)
    assert t.costs == ((.02, 2), (.0175, 1.75), (.0625, 1), (.00834, 3.25),
                       (.025, 3), (.025, 3))
    assert t.pmax == (80, 80, 50, 55, 30, 40) and sum(t.pmax) == 335
    assert t.qmax == (150, 60, 62.5, 48.7, 40, 44.7)
    assert t.qmin == (-20, -20, -15, -15, -10, -15)
    assert sum(t.pd) == pytest.approx(189.2) and sum(t.qd) == pytest.approx(107.2)
    assert all(gs == 0 for _, _, gs, _, _ in multi.BUS30)
    assert all(r >= 0 and c > 0 and tap == 0 for _, _, r, _, _, c, tap in t.branches)
    graph = nx.Graph((i, j) for i, j, _ in t.edges)
    bridges = {frozenset(edge) for edge in nx.bridges(graph)}
    assert {i for i, e in enumerate(t.edges) if frozenset(e[:2]) in bridges} == {12, 15, 33}
    assert multi.ZERO_R == {10, 11, 12, 13, 14, 15, 35}
    assert set(a.eligible) == set(range(41)) - multi.ZERO_R - {12, 15, 33}
    assert len(a.eligible) == 33
    multi._network_template.cache_clear()
    a.prewarm()
    info = multi._network_template.cache_info()
    assert info.maxsize == 256 and info.currsize == 0
    net = multi._network_template(t, (), None)
    assert net.ybus.shape == (30, 30) and len(net.ends) == 41
    assert np.all(net.stamps[:, 0, 1] != 0)
    for array in (net.stamps, net.ybus, net.ends, net.ratings):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    assert info.maxsize * sum(x.nbytes for x in (net.stamps, net.ybus, net.ends, net.ratings)) < 5e6
    other = multi.Arena3MultiTopology("3_30_2")
    other.prewarm()
    assert multi._network_template.cache_info().currsize == 1
    other.reset_proof_cache()
    assert multi._network_template.cache_info() == info
    for lines in ((12,), (35,), (9, 9), (9, 36, 37)):
        with pytest.raises(ValueError):
            a.candidate(copies=lines)
    with pytest.raises(ValueError):
        a.candidate(shunt=(8, 20))


def _area_totals(arena):
    return tuple(sum(values[i] for i, row in enumerate(multi.BUS30) if row[-1] == area)
                 for area in (1, 2, 3) for values in (arena._mw, arena._mvar))


def test_matched_anchors():
    one, two = (multi.Arena3MultiTopology(k) for k in ARENAS[1:])
    assert one.table.edges == BRANCHES
    assert one.supports == two.supports and len(set(one.supports)) == 562
    assert one.classes == two.classes and set(one.classes.values()) == {
        (40, 20), (40, 35), (60, 20), (60, 35)}
    assert one.table is two.table and one.table.pss_indices == (1, 2, 3)
    assert one.table.shunts == ((5, .19), (24, .04), (8, 20.), (19, 5.5))
    assert one._pss(one.candidate()) == two._pss(two.candidate()) == (1.,)*3
    assert _area_totals(one) == _area_totals(two)
    assert sum(one._mw) == sum(two._mw) == Fraction("195.45")
    assert sum(one._mvar) == sum(two._mvar) == Fraction("110.9")
    assert one._mw[7] == two._mw[7] == 33 and one._mw[9] == Fraction("9.05")
    assert two._mw[-2:] == (3, Fraction("13.25"))
    assert two._mvar[-2:] == (Fraction("1.125"), Fraction("2.375"))
    for a, count in ((one, 65), (two, 4)):
        w = dict(enumerate(a._mw, 1))
        for bus, p in zip(a.table.gen_buses, a.table.pmax):
            w[bus] -= p
        assert w == _anchor_net_demand(a is two)
        null = a.evaluate(a.candidate(), extract_cert=False)
        assert not null.h_ok and not null.feasible and not null.extra["errors"]
        assert {9, 39} <= {r["outage"] for r in null.extra["cases"] if r["min_slack"] < 0}
        for box in a.get_boxes():
            rows = a._separate_mincut(box.box_id, tol_mw=Fraction(0))
            excluded = {s for row in rows for s in row.excluded_supports}
            assert excluded == a.static_cut_mask(box)
            live = set(a.supports) - excluded
            assert len(live) == count
            assert all(a.copy[9] in s or a.copy[39] in s for s in live)
            if a is two:
                assert live == {tuple(a.copy[k] for k in sorted((i, j)))
                                for i in (9, 39) for j in (36, 37)}


@pytest.mark.parametrize("split,n", [("phase1_dev", 8), ("phase1_eval", 24)])
def test_all_paired_draws_activate_the_intended_cut_pockets(split, n):
    paired = [runner._instances(k, split, n) for k in ARENAS[1:]]
    assert all(len(draws) == n for draws in paired)
    for left, right in zip(*paired, strict=True):
        assert left == replace(right, arena="3_30_1")
        assert 1.08 <= left.m1 <= 1.14 and 3.12 <= left.dp2 <= 3.90
        a, b = map(multi.Arena3MultiTopology, (left, right))
        assert _area_totals(a) == _area_totals(b)
        assert {i for i, (p, q) in enumerate(zip(a._mw, b._mw), 1) if p != q} == {10, 29, 30}
        for arena, count in ((a, 65), (b, 4)):
            for box in arena.get_boxes():
                assert len(box.supports) == 562
                assert len(set(box.supports) - arena.static_cut_mask(box)) == count


@pytest.mark.parametrize("key", ARENAS[1:])
@pytest.mark.parametrize("m1", [1.08, 1.14])
@pytest.mark.parametrize("dp2", [3.12, 3.90])
def test_case30_corner_ac_cpf_dae_witness(key, m1, dp2):
    a = multi.Arena3MultiTopology(multi.GridInstance(key, m1=m1, dp2=dp2))
    # Supply more of bus 8 via 27-28 at high demand. This fixed witness
    # changes only P27 from the anchor and is never passed to the search.
    x = (44., 35., 12., 37., 1.078, 1.074, 1.055, 1.070, 1.090, 1.090)
    ev = a.evaluate(a.candidate(copies=(9, 37), x=x))
    assert ev.status is CertStatus.NUMERICAL and ev.feasible and not ev.extra["errors"]
    assert len(ev.extra["cases"]) == 36
    assert all(not case["violated"] and case["mu"] >= .05 and case["min_zeta"] >= .05
               and case["alpha"] < 0 for case in ev.extra["cases"])


@pytest.mark.parametrize("key", ARENAS)
def test_ac_cpf_dae_witness_and_bound(key):
    instance = (multi.GridInstance(key, north=1.01, mid=.97, south=.98)
                if key == "3_14s" else multi.GridInstance(key))
    a = multi.Arena3MultiTopology(instance)
    c = a._start() if key == "3_14s" else a.candidate(copies=(9, 37))
    box = next(b for b in a.get_boxes() if b.box_id == c.box_id)
    assert box.metadata["voltage_bounds"] == (.90, 1.10)
    ev = a.evaluate(c)
    assert ev.status is CertStatus.NUMERICAL and ev.feasible and isfinite(ev.objective)
    assert ev.violation_cert is None and not ev.extra["errors"]
    cases = ev.extra["cases"]
    assert len(cases) == (18 if key == "3_14s" else 36)
    assert [s["outage"] for s in cases] == [None, *a._outages(c)]
    assert all(not s["violated"] and s["mu"] >= .05 and s["min_zeta"] >= .05
               and s["alpha"] < 0 and s["mismatch"] < 2e-11 and s["min_slack"] >= -1e-9
               and s["n_modes"] == (25 if key == "3_14s" else 29) for s in cases)
    rows = a._separate_mincut(c.box_id)
    assert all(c.support not in row.excluded_supports for row in rows)
    assert ev.objective <= a.support_bound(box, c.support, rows).upper_bound
    assert ev.objective <= a.compute_box_bound(box, rows, None).upper_bound
    pf = a.power_flow(c)
    cost = sum((u*p + v)*p for (u, v), p in zip(a.table.costs, pf.pg))
    assert -ev.gross_f == pytest.approx(cost)
    assert ev.lift_cost == (56 if key == "3_14s" else 86)
    assert len(c.x) == (7 if key == "3_14s" else 10)
    serialized = json.loads(json.dumps(asdict(c)))
    assert runner._valid_candidate(serialized, ev.objective, key, {box.box_id: box})
    serialized["x"].pop()
    assert not runner._valid_candidate(serialized, ev.objective, key, {box.box_id: box})
    # Independently solve each copy outage. Its terminal labels differ from
    # those of the original circuit even though the equilibrium is identical.
    for i, original in enumerate(a._copies(c)):
        outage = len(a.table.branches) + i
        direct = a.power_flow(c, outage)
        same = a.power_flow(c, original)
        np.testing.assert_allclose(direct.voltage, same.voltage, atol=1e-10)
        assert np.all(direct.flows[outage] == 0) and np.all(same.flows[original] == 0)
        loading = abs(direct.flows).max(axis=1) / direct.network.ratings
        j = next(j for j, case in enumerate(cases) if case["outage"] == outage)
        np.testing.assert_allclose(ev.extra["loading_by_outage"][j], loading, atol=1e-8)


@pytest.mark.parametrize("key,low,high", [
    ("3_30_1", 16.10986, 16.10987), ("3_30_2", 17.14821, 17.14823)])
def test_bus8_compensation_for_fixed_witness(key, low, high, monkeypatch):
    # At 5 MVAr increments the first common feasible size is 20. Bracket
    # the continuous threshold for this specific dispatch and support.
    for size in (0, 5, 10, 15, low, high):
        table = replace(multi.CASE30, shunts=((5, .19), (24, .04), (8, size), (19, 5.5)))
        monkeypatch.setattr(multi, "CASE30", table)
        a = multi.Arena3MultiTopology(key)
        c = a.candidate(copies=(9, 37))
        margin = a.continuation(a.power_flow(c, 9))
        if size < high:
            assert not margin.secure and margin.first_limit == "MVA branch 41"
        else:
            assert margin.secure and a.evaluate(c).feasible
    # No amount of bus-8 compensation addresses the isolated 18-20 pocket.
    assert abs(1.05 * (14.9 + 5j)) > 16
    monkeypatch.setattr(multi, "CASE30", replace(table, shunts=((5, .19), (24, .04), (8, 20))))
    a = multi.Arena3MultiTopology(key)
    assert not a.continuation(a.power_flow(c, 24)).secure


def test_native_equations_match_frozen_case14():
    a = multi.Arena3MultiTopology("3_14s")
    old = native.GridArena()
    c = a._start()
    assert c == old._start()
    for e in (None, 0, 10):
        actual, expected = a.power_flow(c, e), old.power_flow(c, e)
        np.testing.assert_allclose(actual.voltage, expected.voltage, atol=1e-12)
        np.testing.assert_allclose(a.linearize(c, actual).reduced(),
                                   old.linearize(c, expected).reduced(), atol=1e-11)
        assert a.continuation(actual).secure == old.continuation(expected).secure


def test_null_and_multi_outage_scores_and_scoped_proofs():
    a = multi.Arena3MultiTopology("3_30_2", coverage_ranking=True)
    c = a.candidate()
    box = next(b for b in a.get_boxes() if b.box_id == c.box_id)
    ev = a.evaluate(c, extract_cert=False)
    assert not ev.feasible and not ev.h_ok and ev.status is CertStatus.NUMERICAL
    assert ev.violation_cert is None and ev.extra["errors"] == []
    cert = a.extract_violation_cert(c, ev)
    assert not cert.excluded_supports and not cert.resource_rows
    assert cert.scope_fingerprint == box.scope_fingerprint
    data = ev.extra
    assert len(data["loading_by_outage"]) == len(data["cases"]) == 34
    assert {9, 39, 36, 37} <= {r["outage"] for r in data["cases"] if r["violated"]}
    scores = cert.ranking_scores
    for k, name in a.copy.items():
        total = 0.
        for case, loading in zip(data["cases"], data["loading_by_outage"]):
            assert len(loading) == 41
            e = case["outage"]
            value = max(0., loading[k] - .9) + (e == k) if case["violated"] else 0.
            assert scores[f"__cov__:{e}:{name}"] == value
            total += value
        assert scores[name] == pytest.approx(total)
    plain = multi.Arena3MultiTopology("3_30_2")
    additive = plain.extract_violation_cert(c, ev).ranking_scores
    assert additive == {k: scores[k] for k in a.copy.values()}
    rows = a.prove_resource_rows(c, cert)
    assert len(rows) == 4 and () in a.static_cut_mask(box)
    assert a.support_bound(box, (), rows).upper_bound == -inf
    other = multi.Arena3MultiTopology("3_30_1")
    foreign = next(b for b in other.get_boxes() if b.box_id == box.box_id)
    assert other.support_bound(foreign, (), rows) == other.support_bound(foreign, (), ())
    with pytest.raises(ValueError):
        other.static_cut_mask(box)
    rows[0].coeffs.clear()
    replay = a.prove_resource_rows(c, cert)
    assert replay[0].coeffs and all(r.proof_sec == 0. for r in replay)


def test_score_hook_routes_both_schedulers_and_respects_empty_scores():
    a = multi.Arena3MultiTopology("3_30_2", coverage_ranking=True)
    spec = a.get_boxes()[0]
    k, j, m = (a.copy[i] for i in (9, 36, 39))
    redundant, diverse = (k, m), (k, j)
    scores = {k: 3., m: 2., j: 1., f"__cov__:9:{k}": 3., f"__cov__:9:{m}": 2.,
              f"__cov__:36:{j}": 1.}
    supports = [redundant, diverse]
    assert a.score_support(spec, redundant, scores) == 3.
    assert a.score_support(spec, diverse, scores) == 4.
    for adapter, expected in ((None, redundant), (a, diverse)):
        box = engine._Box(spec, supports.copy(), scores=scores)
        group = engine._ClassState([box], class_id=spec.class_id)
        assert group.next_pair("finite", 19, adapter)[1] == expected
        routing = engine._StaticRouting(a.extract_violation_cert, {spec.box_id: scores})
        assert routing.choose(spec.box_id, supports, redundant, arena=adapter, box_spec=spec) == expected
    guard = SimpleNamespace(score_support=lambda *args: pytest.fail("scored empty history"))
    box = engine._Box(spec, supports.copy())
    assert engine._ClassState([box]).next_pair("finite", 19, guard)[1] in supports
    assert engine._StaticRouting(a.extract_violation_cert).choose(
        spec.box_id, supports, redundant, arena=guard, box_spec=spec) == redundant


def test_refinement_rescores_complete_contingency_sets(monkeypatch):
    a = multi.Arena3MultiTopology("3_30_2")
    c = a.candidate(copies=(9, 37))
    box = next(b for b in a.get_boxes() if b.box_id == c.box_id)
    calls = []
    solve = a._sqp

    def record(point, active, reserve, end):
        calls.append(tuple(active))
        return solve(point, active, reserve, end)

    monkeypatch.setattr(a, "_sqp", record)
    result = a.refine(box, c.support, c, 3., active_constraints=("outage=39", "outage=42"))
    assert calls and calls[0][:3] == (None, 39, 42)
    assert result.best_feasible_eval.feasible
    assert result.observations[0][0] == c
    assert result.cpu_sec <= 3. and len(result.observations) <= 5
    assert all(p.support == c.support and len(ev.extra["cases"]) == 36
               for p, ev in result.observations if ev.status == CertStatus.NUMERICAL)
    assert a.refine(box, c.support, c, 0.) is None


def test_cli_options_reach_tasks(tmp_path, monkeypatch):
    tasks = []

    def collect(args):
        tasks.extend(runner._tasks(args))
        return 0

    monkeypatch.setattr(runner, "_run", collect)
    argv = ["run", "--arena", "3_30_2", "--split", "phase1_dev", "--n-instances", "1",
            "--out-dir", str(tmp_path), "--arms", "A2_cert_routing"]
    assert runner.main(argv) == runner.main([*argv, "--cold-start", "--coverage-ranking"]) == 0
    assert [task.options for task in tasks] == [
        {"cold_start": False, "coverage_ranking": False},
        {"cold_start": True, "coverage_ranking": True},
    ]
    assert all(t.deadline == 120 for t in tasks)


@pytest.mark.parametrize("key", ARENAS)
def test_runner_options_and_rival_hooks(key):
    args = SimpleNamespace(arena=key, cold_start=True, coverage_ranking=True)
    assert runner._options(args) == {"cold_start": True, "coverage_ranking": True}
    assert runner.DEADLINES[key] == (90 if key == "3_14s" else 120)
    assert runner.NORMALIZATION[key] == ((-20000., -1000.) if key == "3_14s" else (-2000., -400.))
    cls, generate = runner._adapter(key)
    draw, = generate("phase1_dev", 1, 4)
    a = cls(draw, **runner._options(args))
    assert a.warm_start_candidate() is None
    rng = np.random.default_rng(18)
    for stream in (a.run_feasible_first(3., rng), a.run_domain_rival(3., rng, {})):
        c, ev = next(iter(stream))
        a._check(c)
        assert ev.cpu_sec > 0 and isfinite(ev.objective)


@pytest.mark.parametrize("key", ARENAS)
@pytest.mark.parametrize("arm", PHASE1_ARM_NAMES)
def test_full_phase1_runner_and_cut_isolation(key, arm, tmp_path, monkeypatch):
    assert len(PHASE1_ARM_NAMES) == 11
    index = 0 if key == "3_14s" else 1
    instance = runner._instances(key, "phase1_dev", index + 1)[index]
    options = {"cold_start": False, "coverage_ranking": False}
    task = runner._Task(key, "phase1_dev", instance, instance.instance_id, index, 0, arm, 3.,
                        options, {"n_instances": index + 1, "arms": list(PHASE1_ARM_NAMES), "seeds": [0]},
                        tmp_path / "runs" / "smoke.json")
    if arm == "A0_cuts_only":
        def unexpected(*args):
            pytest.fail("cuts-only attempted to score a support")

        monkeypatch.setattr(multi.Arena3MultiTopology, "score_support", unexpected)
        run = engine._Search.run

        def inspect(search):
            result = run(search)
            assert search.boxes and all(box.scores == {} for box in search.boxes)
            return result

        monkeypatch.setattr(engine._Search, "run", inspect)
    runner._run_one(task)
    record = runner._read_record(task.path)
    assert runner._resumable(task) and record["schema_version"] == 7
    assert record["model_version"] == f"native_{multi.MODES[key]}_dae"
    ledger = record["ledger"]
    assert 0 < ledger["total_cpu_sec"] <= 3. + 1e-12
    assert ledger["n_evals"] > 0 and ledger["n_false_cut_flags"] == 0
    assert ledger["n_rejected_foreign_rows"] == 0
    assert "pre_dispatch_avoidable" in record
    if arm in ("D_static", "D_static_routed"):
        assert ledger["proof_sec"] > 0 and ledger["n_support_cuts"] > 0
        if key != "3_14s":
            assert ledger["n_support_cuts"] == 4 * (562 - (65 if key == "3_30_1" else 4))
        assert (ledger["cert_sec"] > 0) == (arm == "D_static_routed")
    if arm == "A0_cuts_only":
        assert ledger["relaxation_sec"] == 0 and ledger["proof_sec"] > 0
    if key != "3_14s":
        assert task.path.stat().st_size < 3_000_000
