"""Goland strip regressions. Run with OPENBLAS_NUM_THREADS=1."""

from dataclasses import asdict, replace
from fractions import Fraction
from itertools import combinations
from math import isclose, isfinite
from unittest.mock import patch

import numpy as np
import pytest

from bound_and_lift.arenas import arena1b_wing as wing
from bound_and_lift.arenas.arena1b_wing import (
    TMD, WingArena, WingInstance, WingModel, _interval_pencil, audit_16el_halfstep,
    generate_instances,
)
from bound_and_lift.core import ARM_NAMES, Candidate, CertStatus, ResourceCutRow, run_all_arms
from bound_and_lift.core.interval import S, Z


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
    expected = np.random.default_rng([71, *b"arena1b_wing", *b"dev"])
    assert instances[0].rho == expected.uniform(0.95, 1.10)
    for salt in (b"", b"arena2_opamp", b"arena3_grid"):
        other = np.random.default_rng([71, *salt, *b"dev"])
        assert instances[0].rho != other.uniform(0.95, 1.10)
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


def test_binary64_gauge_membership_precedes_evaluation():
    below = np.float32(0.65)
    assert float(below) < 0.65
    gauges = (below,) * 3
    with pytest.raises(ValueError, match="gauges"):
        WingModel(gauges)
    for union in (False, True):
        arena = WingArena(WingInstance(), continuous_union=union)
        raw = Candidate("union" if union else "LLL", (), gauges, {})
        with pytest.raises(ValueError, match="gauges"):
            arena.candidate(gauges)
        with pytest.raises(ValueError, match="gauges"):
            arena.evaluate(raw)
        with pytest.raises(ValueError, match="gauges"):
            audit_16el_halfstep(arena.instance, raw)


def test_binary64_tmd_limits_and_raw_candidate_scoring():
    arena = WingArena(WingInstance())
    gauges = (np.float32(0.9),) * 3
    params = tuple(map(np.float32, (1.1, 68.2, 0.1)))
    device = TMD(8, *params)
    model = WingModel(gauges, [device])
    assert all(type(x) is float for x in (*model.gauges, *device.parameters))
    raw = Candidate("LLL", ("8",), gauges, dict(zip(("m_8", "omega_8", "zeta_8"), params)))
    ev = arena.evaluate(raw, extract_cert=False)
    canonical = arena.evaluate(arena.candidate(gauges, [device]), extract_cert=False)
    assert ev.candidate_id == canonical.candidate_id
    assert ev.lift_cost == float(params[0])
    assert ev.objective == canonical.objective and ev.extra == canonical.extra
    for zeta in (np.float32(0.03), np.float32(0.20)):
        with pytest.raises(ValueError, match="TMD parameters"):
            TMD(8, 1., 68., zeta)
        with pytest.raises(ValueError, match="TMD parameters"):
            arena.evaluate(replace(raw, z={**raw.z, "zeta_8": zeta}))


def test_prewarm_populates_read_only_screen_audit_and_contour_bases():
    arena = WingArena(WingInstance())
    wing._mesh.cache_clear()
    arena.prewarm()
    cold = wing._mesh.cache_info()
    assert cold.misses == cold.currsize == 3
    arena.prewarm()
    for mesh in (wing._mesh(8), wing._mesh(16), wing._mesh(8, exact=True)):
        assert all(not matrix.flags.writeable for matrix in mesh)
    WingModel()
    WingModel(ne=16)
    assert wing._mesh.cache_info().misses == cold.misses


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
            root, mid, tip = map(Fraction, box.metadata["lo"])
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
    A, E, changes = _interval_pencil(instance, list(map(Fraction, gauges)))
    assert len(changes) == 3
    for enclosed, reference in zip((A, E), model.pencil(instance.V_req)):
        assert all(z.y == (0, 0) and z.x[0] <= z.x[1] for z in enclosed.flat)
        midpoint = np.vectorize(lambda z: sum(z.x) / (2*S))(enclosed)
        np.testing.assert_allclose(midpoint, reference, atol=3e-8, rtol=1e-12)


def test_sparse_projection_retains_intervals_that_contain_zero():
    left = np.array([[Z(1), Z(2), Z(0, 3)]])
    right = np.array([[Z(-1, 1)], [Z(2)]])
    basis = np.array([[Z(), Z((-1, 1))], [Z(), Z()], [Z(0, (0, 1)), Z()]])
    for matrix in (basis, np.full_like(basis, Z())):
        expected = (left @ (matrix @ right)).item()
        actual = wing._project(left, matrix, right).item()
        assert (actual.x, actual.y) == (expected.x, expected.y)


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
                         CertStatus.VERIFIED, "test fixture", 0.,
                         scope_fingerprint=box.scope_fingerprint)
    ignored = (*rows, replace(row, box_id="HHH"), replace(row, status=CertStatus.NUMERICAL),
               replace(row, scope_fingerprint=""), replace(row, scope_fingerprint="foreign"))
    assert arena.compute_box_bound(box, ignored, rng) == base
    tighter = arena.compute_box_bound(box, [row, replace(row, row_id="duplicate")], rng)
    assert isclose(tighter.upper_bound, base.upper_bound - 1.5)


def test_contour_subboxes_verified_floor_cannot_be_replayed_in_wide_lll():
    arena = WingArena(WingInstance(rho=0.95, V_req=135))
    rng = np.random.default_rng(1)
    wide = arena.get_boxes()[0]
    candidate = arena.candidate((0.65,) * 3)
    cert = arena.evaluate(candidate).violation_cert
    assert cert is not None and cert.scope_fingerprint == wide.scope_fingerprint
    with patch.object(wing, "_contour_cover", wraps=wing._contour_cover) as cover:
        for _ in range(2):
            unknown, = arena.prove_resource_rows(candidate, cert)
            assert unknown.status == CertStatus.UNKNOWN and not unknown.coeffs
            assert unknown.scope_fingerprint == wide.scope_fingerprint
        assert cover.call_count == 1
        assert unknown.proof_sec == 0.
        mesh = wing._mesh(8)
        arena.reset_proof_cache()
        assert wing._mesh(8) is mesh
        retry, = arena.prove_resource_rows(candidate, cert)
        assert cover.call_count == 2 and retry.proof_sec > 0.
        # Same ID and physics. Only the three upper endpoints change.
        (narrow, row), = arena.contour_subboxes(wide, [((0.65,) * 3, (0.650001,) * 3)])
        assert cover.call_count == 3

    assert row.box_id == narrow.box_id == wide.box_id == "LLL"
    assert row.status == CertStatus.VERIFIED and row.rhs > 0
    assert row.scope_fingerprint == narrow.scope_fingerprint != wide.scope_fingerprint
    assert len(bytes.fromhex(row.scope_fingerprint)) == 32
    for scoped in (narrow, row):
        with pytest.raises(AttributeError):
            scoped.scope_fingerprint = wide.scope_fingerprint
    before = arena.compute_box_bound(narrow, (), rng)
    after = arena.compute_box_bound(narrow, (row,), rng)
    assert after.status == CertStatus.VERIFIED
    assert after.upper_bound == before.upper_bound - 0.5

    base = arena.compute_box_bound(wide, (), rng)
    assert arena.compute_box_bound(wide, (row,), rng) == base
    assert base.upper_bound == pytest.approx(-155.6329576552423, abs=1e-12)
    null = arena.evaluate(arena.candidate((0.8231608941696618, 0.65, 0.65)))
    assert null.feasible and null.status == CertStatus.NUMERICAL
    assert null.objective == pytest.approx(-155.63295766340565, abs=1e-12)
    assert base.upper_bound - 0.5 < null.objective <= base.upper_bound

    # Even a stale copy carrying the narrow digest must fail closed.
    stale = replace(narrow, metadata=wide.metadata)
    assert arena.compute_box_bound(stale, (row,), rng) == base
    changed = replace(narrow, supports=narrow.supports[:-1])
    assert arena.compute_box_bound(changed, (row,), rng) == before
    adjacent = replace(narrow, metadata={**narrow.metadata,
                                         "hi": (np.nextafter(0.650001, 1.),) * 3})
    assert (arena.compute_box_bound(adjacent, (row,), rng)
            == arena.compute_box_bound(adjacent, (), rng))
    for foreign in (WingInstance(rho=0.951, V_req=135), WingInstance(rho=0.95, V_req=145)):
        other = WingArena(foreign)
        assert other.compute_box_bound(narrow, (row,), rng) == before
    union = WingArena(arena.instance, continuous_union=True)
    assert union.compute_box_bound(narrow, (row,), rng) == before


def test_wide_contours_remain_inconclusive_in_both_partitions():
    for union in (False, True):
        arena = WingArena(WingInstance(rho=0.95, V_req=135), continuous_union=union)
        for box in arena.get_boxes():
            row = arena._contour_row(box)
            assert row.status == CertStatus.UNKNOWN and row.rhs == 0
            assert row.scope_fingerprint == box.scope_fingerprint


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
    from bound_and_lift.core import run_arm

    arena = WingArena(WingInstance(V_req=145))
    arena.prewarm()
    deadline = 3.0
    # Arena 1B wide-box screen is archived and predates D_static and D_static_routed.
    legacy_arms = tuple(a for a in ARM_NAMES if a not in ("D_static", "D_static_routed"))
    runs = {
        arm: run_arm(arena, arm, instance_id="wing-smoke", seed=1234,
                     cpu_deadline_sec=deadline, reset_caches=True)
        for arm in legacy_arms
    }
    assert tuple(runs) == legacy_arms and len(runs) == 14
    bounds = {b.box_id: arena.compute_box_bound(b, (), np.random.default_rng(1)).upper_bound
              for b in arena.get_boxes()}
    for arm, result in runs.items():
        ledger = result.ledger
        assert all(isfinite(v) and v >= 0 for v in asdict(ledger).values())
        assert 0 < ledger.total_cpu_sec <= ledger.cpu_deadline_sec == deadline
        assert ledger.n_evals == ledger.n_base_evals + ledger.n_lift_evals == len(result.trace) > 0
        assert all(isfinite(row["objective"]) and 0 <= row["cpu_sec"] <= deadline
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
