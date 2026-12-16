"""Offline checks on matched sweeps, actual receipts, and frozen-prefix replays."""
from dataclasses import replace
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hegel_machine.cognition.m13_calibration_graph import IncrementalRecertificationIndex
from hegel_machine.cognition import m13_observation_design
import run_m13_m2a_sweeps as sweep


@pytest.fixture(scope="module")
def noisy():
    # Every matching, horizon and fault rate at the highest noise level.
    data, _ = sweep.run_sweep(full=False, workers=8)
    assert len(sweep.streams()) == 108
    assert data["primary"]["generous"]["streams"] == 36
    assert data["safety"] == {"llm_calls": 0, "budget_violations": 0}
    json.dumps(data, sort_keys=True, allow_nan=False)
    return data


def test_m2a_sweep_generous_budget_exact_parity_and_work_reduction(noisy):
    for row in noisy["paired_streams"]:
        if row["budget"] == "generous":
            totals = row["totals"]
            assert totals["G_11"] == pytest.approx(totals["F_01_scan_laplacian"], abs=1e-12)
    generous = noisy["primary"]["generous"]
    assert generous["paired"]["F_01_scan_laplacian"]["G"]["ties"] == 36
    for metric in ("verification_ops", "matrix_rebuilds"):
        fractions = []
        for horizon in ("12", "24", "48"):
            arms = generous["strata"]["T"][horizon]["arms"]
            fractions.append(arms["G_11"][metric] / arms["F_01_scan_laplacian"][metric])
        assert max(fractions) < 1 and fractions[-1] < fractions[0]


def test_m2a_sweep_restricted_budget_graph_dominates_even_scan_laplacian(noisy):
    restricted = noisy["primary"]["restricted"]
    assert restricted["I_HV_scan"]["mean"] > 0
    for comparator in ("F_01_scan_laplacian", "F_01_scan", "F_01_bundle"):
        paired = restricted["paired"][comparator]
        assert paired["G"]["mean"] > 0 and paired["C"]["mean"] <= 0
        if comparator != "F_01_bundle":
            assert paired["U"]["mean"] > 0
    assert restricted["arms"]["G_11"]["fail_closed"] == 0
    spec = sweep.Stream(0, 48, .12, .4)
    world = sweep.World(spec)
    for name in ("G_11", "F_01_scan_laplacian"):
        agent = sweep.execute(world, sweep.Controller(spec, name, "restricted"))
        failures = [r for r in agent.log if r["failed"]]
        assert bool(failures) == (name == "F_01_scan_laplacian")
        assert all(r["ops"] <= agent.cap for r in agent.log)
        for r, cell in zip(agent.log, world.cells, strict=True):
            if r["failed"]:
                assert r["ops"] == agent.cap
                assert not r["measured"] or (r["edge"] == cell and r["reads"] >= 3)
        assert sum(r["ops"] for r in agent.log) == agent.finish()["verification_ops"]


def test_six_levels_and_matched_interactions(noisy):
    assert sweep.HIERARCHY == (
        ("F_00_bundle", "F_01_bundle"), ("F_00_scan", "F_01_scan", "F_01_scan_laplacian"),
        ("F_01_key",), ("F_01_suff",), ("F_00_inc", "F_01_inc_local", "F_01_inc_laplacian"),
        ("H_10", "G_11"))
    assert sweep.ARMS == sum(sweep.HIERARCHY, ())
    generous = noisy["primary"]["generous"]
    assert generous["nonlocal"] > 0 and generous["cycle_complete"] > 0
    assert generous["arms"]["G_11"]["N_cal_only"] > 0
    assert generous["arms"]["G_11"]["N_adaptive_early_stops"] > 0
    for budget, group in noisy["primary"].items():
        a = group["arms"]
        for k in ("U", "C", "G", "verification_ops", "matrix_rebuilds", *sweep.FIRST_VISIT):
            assert a["F_01_inc_laplacian"][k] == a["G_11"][k]
        assert a["F_01_inc_local"]["nonlocal"] == 0
        assert a["F_01_inc_local"]["two_stage_plans"] > 0
        assert a["F_01_key"]["bindings_scanned"] == a["F_01_suff"]["archive_scans"] == 0
        assert a["F_01_key"]["archive_scans"] > 0
        assert a["F_01_suff"]["matrix_rebuilds"] > a["F_01_inc_laplacian"]["matrix_rebuilds"]
        assert group["I_HV_inc"]["ties"] == group["streams"]
        for kind in ("scan", "inc"):
            effects = []
            for row in noisy["paired_streams"]:
                if row["budget"] != budget:
                    continue
                arms = row["totals"]
                assert arms["G_11"] == arms["F_01_inc_laplacian"]
                assert row["first_visit"]["held_out_at_prefix"] == 3
                effects.append((arms["G_11"][2] - arms["H_10"][2]
                                - arms[f"F_01_{kind}_laplacian"][2] + arms[f"F_00_{kind}"][2])
                               / int(row["stream"].split("/")[2]))
            assert group[f"I_HV_{kind}"]["mean"] == pytest.approx(math.fsum(effects) / len(effects))
        assert a["G_11"]["genuine_zero_target_reference_transfer"] > 0


def test_m2a_sweep_misspecification_guard_and_tariff_adaptation():
    specs = sweep.streams(quick=True)
    with sweep.ProcessPoolExecutor(max_workers=4) as pool:
        audit = sweep._diagnostics(specs, pool)
    exact, moderate, severe = (audit[k] for k in sweep.BIASES)
    assert exact["crossed"] < exact["local"]
    assert moderate["bias"] == pytest.approx(moderate["mse_boundary"])
    assert moderate["predicted_ratio"] == 1
    assert moderate["crossed"] == pytest.approx(moderate["local"], rel=.15)
    assert exact["rejected"] < moderate["rejected"] < severe["rejected"]
    assert severe["rejected"] == 36
    assert severe["guarded"] == severe["local"] < severe["crossed"] / 10
    assert all(d["reads"] == 36 * 2 * (6 * 3 + 3) for d in audit.values())

    # Adaptive purchases need not close a cycle in any particular matching.
    # Use the full balanced slice, as in the archived guard audit.
    with sweep.ProcessPoolExecutor(max_workers=8) as pool:
        def total(**changes):
            results = pool.map(_active_run, [replace(s, **changes) for s in specs])
            return sum((sweep.Counter({m: r[m] for m in ("guard", "abstain", "N_read")})
                        for r in results), sweep.Counter())

        assert total(misspec="severe")["guard"] > 0
        low, mid, high = (total(tariff=c) for c in sweep.TARIFFS)
    assert low["abstain"] < mid["abstain"] < high["abstain"]
    assert low["N_read"] > mid["N_read"] > high["N_read"]


def _active_run(spec):
    return sweep.run_stream(spec, arms=("G_11",))["arms"]["G_11"]


def test_m2a_sweep_exogenous_matching_and_causal_interventions():
    for spec in sweep.streams(quick=True):
        cells = spec.schedule()
        assert set(cells[:spec.T//2]) == set(spec.observed)
        assert set(cells[spec.T//2:]) == set(spec.targets)
        assert len(set(spec.targets)) == 3 and len(set(spec.observed)) == 6
        assert {f for _, f in spec.targets} == set(sweep.FAMILIES)
    spec = sweep.Stream(4, 24, .12, .4)
    a, b = sweep.World(spec), sweep.World(replace(spec, tariff=.06))
    assert a.fingerprint == b.fingerprint
    for t, cell in enumerate(a.cells):
        read_a, act_a = a.episode(t)
        read_b, act_b = b.episode(t)
        for k in range(4):
            reference = a.reference(t, cell, k)
            reference(0.)
            reference(1.)
        assert read_a(0) == read_b(0)
        read_a(1)
        assert act_a(t % 3) == act_b(t % 3)

    for sensor in sweep.SENSORS:
        world = sweep.World(replace(spec, sensor=sensor))
        agent = sweep.execute(world, sweep.Controller(world.spec, "G_11", "restricted"))
        out = agent.finish()
        assert out["llm_calls"] == out["budget_violations"] == 0
        assert out["N_read"] == len(agent.meter.trials.receipts)
        assert out["C"] == pytest.approx(sum(r.probe_cost for r in agent.meter.trials.receipts)
                                          + sweep.SYNTHESIS * len(agent.index))
        if sensor == "Inst_A":
            assert out["direct_pool"] > 0
        if sensor == "Inst_C":
            assert out["quarantines"] > 0 and out["depth2"] > 0
            assert out["depth2"] == sum(r.public_view.get("depth") == 2
                                        for r in agent.meter.trials.receipts)
    forks = sweep.interventions(spec)
    assert forks == sweep.interventions(spec)
    assert forks["world"] == a.fingerprint and forks["cut"] == spec.T // 2
    assert set(forks["effects"]) == set(sweep.DELETIONS)
    assert forks["effects"]["dependency_deletion"]["fail_closed"] > 0
    inc = forks["effects"]["dependency_deletion_inc"]
    assert inc["delta_G_tr"] == inc["decisions_changed"] == inc["fail_closed"] == 0
    for e in forks["effects"].values():
        assert e["budget_violations"] == e["llm_calls"] == 0
        assert e["max_ops"] <= forks["cap"]
        assert e["delta_G_tr"] == pytest.approx(e["delta_U_tr"] - e["delta_C_tr"])
        assert 0 <= e["decisions_changed"] <= spec.T - forks["cut"]
        assert math.isfinite(e["variance_increase"]) and isinstance(e["extra_reads"], int)


@pytest.mark.parametrize("price", sweep.TARIFFS)
def test_nonlinear_posterior_and_budget_at_active_epoch(price, monkeypatch):
    meter = sweep.Meter(price)
    cell = sweep.CELLS[0]
    original = sweep.run_depth2_nonlinear_investigation

    def checked(*args, **kwargs):
        assert kwargs["max_cost"] == 3 * Fraction(str(price))
        assert kwargs["read_cost"] == price
        assert kwargs["calibration_generation"] == kwargs["measurement_epoch"]
        return original(*args, max_reads=limit, **kwargs)

    monkeypatch.setattr(sweep, "run_depth2_nonlinear_investigation", checked)
    limit = 3
    obs, mode = meter.calibrate(0, cell, 7, lambda x: .8 - 1.4*sweep.warp(x, .999), .06, True)
    assert mode == .999 and obs.version == 7 and obs.slope_estimate == pytest.approx(-1.4)
    assert meter.calibrate(1, cell, 8, float, .12, True) == (None, None)
    assert meter.depth2 == 2 and meter.unresolved_inst_c == 1
    for limit in range(3):
        before = len(meter.trials.receipts)
        assert meter.calibrate(2 + limit, cell, 9, float, .06, True) == (None, None)
        assert len(meter.trials.receipts) == before + limit
    assert meter.exhausted_inst_c == 3 and meter.depth2 == 2
    for r, epoch in zip(meter.trials.receipts, [7]*3 + [8]*3 + [9]*3, strict=True):
        assert r.instrument_version == r.calibration_version == epoch
        assert r.probe_cost == price
    assert meter.credit.payoff().C == pytest.approx(9 * price)


def test_unresolved_nonlinear_round_cannot_deploy_or_admit(monkeypatch):
    spec = sweep.Stream(0, 12, .12, .1, sensor="Inst_C")
    agent = sweep.Controller(spec, "G_11", "generous")
    monkeypatch.setattr(agent, "_sweep_plan", lambda t, cell, *args, **kw: (cell, "local"))
    agent.run_round(sweep.Notice(agent.cells[0], 4, False),
                    lambda _: pytest.fail("Uncertified decoder"), lambda _: float, lambda a: 0.)
    assert agent.finish()["unresolved_inst_c"] == 1
    assert not agent.graph.live and not agent.shapes
    assert not agent.log[0]["measured"] and agent.log[0]["reads"] == 3


def test_batched_rollout_equals_scalar_bayesian_rollout_with_waiting(monkeypatch):
    monkeypatch.setattr(m13_observation_design, "quad_vec",
                        lambda *args, **kw: pytest.fail("Unexpected adaptive integral"))
    spec = sweep.Stream(2, 24, .12, .1, field_span=.5)
    agent = sweep.execute(sweep.World(spec), sweep.Controller(spec, "G_11", "generous"), 4)
    mu, P = sweep.slope_state(agent.graph)
    for cell, j in sweep._CELL_INDEX.items():
        v = agent.graph.variance(*cell)
        if math.isfinite(v):
            assert P[j, j] == pytest.approx(v, abs=1e-12)
    batched = sweep.DecoderRollout(mu, P, sweep.Counter(agent.cells[4:]), spec.sigma, spec.tariff)

    def task(j):
        def moments(mean, cov):
            q, best = batched.value_fn(mean, cov)
            return q[j], best[j]
        return moments

    scalar = sweep.TwoStageBayesianExperimentPlanner(
        mu, P, [(1., task(j)) for j in range(9)], n_quad=7)
    first, second = [sweep.calibration_offer(c, spec.sigma, agent.spans[c], spec.tariff)
                     for c in agent.cells[4:6]]
    later = (first, second, None)
    assert batched.v1(mu, P, later) >= batched.v0(mu, P)
    assert batched.envoi(first, later) == pytest.approx(scalar.envoi(first, later), abs=1e-12)
    assert batched.v1(mu, P, later) == pytest.approx(scalar.v1(mu, P, later), abs=1e-12)
    assert batched.envoi(None, later) == 0
    np.testing.assert_array_equal(batched.mu, mu)


def test_precision_boundary_and_paired_statistics():
    with sweep.ProcessPoolExecutor(max_workers=8) as pool:
        data = sweep.precision_sweep(pool)
    assert data["threshold"] == pytest.approx(1 / math.sqrt(3))
    assert tuple(map(float, data["levels"])) == (1., .75, .58, .50, .25)
    seeds = None
    for ratio, level in data["levels"].items():
        rows = level["paired_streams"]
        assert level["streams"] == len(rows) == 36 and level["off_cell"] > 0
        assert level["gls_variance_ratio"] == pytest.approx(3 * float(ratio)**2)
        assert (level["gls_variance_ratio"] < 1) == (float(ratio) < data["threshold"])
        assert len({r["world"] for r in rows}) == 36
        addresses = {r["stream"] for r in rows}
        assert len(addresses) == 36 and (seeds is None or seeds == addresses)
        seeds = addresses
        for arm in ("F_01_inc_local", "F_00_inc"):
            for j, metric in enumerate("UCG"):
                effect = level["paired"][arm][metric]
                deltas = [r["totals"]["G_11"][j] - r["totals"][arm][j] for r in rows]
                assert effect["mean"] == pytest.approx(math.fsum(deltas) / (24*36))
                assert effect["wins"] + effect["ties"] + effect["losses"] == 36
                assert 0 <= effect["t_p_one"] <= 1
                assert effect["t_ci95"][0] <= effect["mean"] <= effect["t_ci95"][1]


def test_dependency_frontier_full_grid_and_certified_parity():
    with sweep.ProcessPoolExecutor(max_workers=4) as pool:
        data, timing = sweep.dependency_sweep(pool)
    assert data["streams_per_level"] == 24 and data["T"] == 36 and data["K_deps"] == 12
    assert set(data["levels"]) == {"16", "32", "64"}
    for size, levels in data["levels"].items():
        assert set(levels) == {"4", "8", "12", "16", "24", "32", "inf"}
        tasks = sweep._dependency_tasks(0, int(size))
        assert {len(t.weights) for t in tasks.values()} == {2, 3}
        assert len(set().union(*(t.weights for t in tasks.values()))) == 12
        for cap, g in levels.items():
            a = g["arms"]
            full, coarse = a["G_11_margin_cert"], a["F_01_inc_coarse"]
            assert set(a) == set(sweep.DEP_ARMS)
            for name, scores in a.items():
                if cap != "inf":
                    assert scores["max_ops"] <= int(cap)
                assert scores["C"] == pytest.approx(.04 * scores["full_recertifications"])
                assert scores["G"] == pytest.approx(scores["U"] - scores["C"])
                assert all(x > 0 for x in timing[size][cap][name].values())
                if name != "F_01_inc_stale_ignore":
                    assert scores["stale_action_flips"] == scores["stale_deployments"] == 0
                if name != "F_scan_dep":
                    assert scores["verification_ops"] == (scores["scalar_margin_checks"]
                                                          + 4 * scores["full_recertifications"])
            assert full["scalar_margin_checks"] >= full["renewals_saved"] > 0
            assert a["F_01_inc_stale_ignore"]["stale_action_flips"] > 0
            assert a["F_01_inc_stale_ignore"]["stale_action_regret"] > 0
            assert a["G_11_no_margin_renewal"]["scalar_margin_checks"] == 0
            assert full["priority_violations"] == a["G_11_no_margin_renewal"]["priority_violations"] == 0
            for other in ("F_01_inc_coarse", "F_01_inc_stale_ignore", "G_11_no_margin_renewal"):
                for m in "UCG":
                    assert g["paired"][other][m]["mean"] == pytest.approx(
                        (full[m] - a[other][m]) / (24*36))
            assert g["I_HV_inc"]["mean"] == pytest.approx(
                (full["G"] - a["H_10_dep"]["G"] - coarse["G"] + a["F_00_inc_dep"]["G"]) / (24*36))
            if cap == "inf":
                assert full["U"] == coarse["U"]
                assert full["fail_closed_decisions"] == coarse["fail_closed_decisions"] == 0
                assert g["paired"]["F_01_inc_coarse"]["U"]["ties"] == 24
                assert full["verification_ops"] < coarse["verification_ops"] / 2
                assert full["C"] < coarse["C"] / 4
                assert full["priority_comparisons"] > 0
            if cap in {"8", "12", "16", "24"}:
                assert full["U"] > coarse["U"] and full["C"] < coarse["C"]
                assert full["G"] > coarse["G"] and g["I_HV_inc"]["mean"] > 0
                assert g["paired"]["G_11_no_margin_renewal"]["G"]["mean"] > 0


def test_priority_queue_drains_highest_risk_first(monkeypatch):
    original = IncrementalRecertificationIndex.drain_priority_queue
    partial = []

    def audit(index, revalidator_fn, *, budget_ops=None):
        queue = sorted((-c.priority, k) for k, c in index.certificates.items()
                       if c.status == "NEEDS_RECERTIFICATION")
        done = original(index, revalidator_fn, budget_ops=budget_ops)
        assert done == tuple(k for _, k in queue[:budget_ops])
        if 0 < len(done) < len(queue):
            partial.append(done)
        return done

    monkeypatch.setattr(IncrementalRecertificationIndex, "drain_priority_queue", audit)
    records, _ = sweep._dependency_stream((0, 16))
    assert partial
    assert records == sweep._dependency_stream((0, 16))[0]


def test_multistep_traffic_conservation_and_value():
    data = sweep.traffic_sweep()
    assert data["witness"] == dict(passive="11/18", revealed="13/18", voi="1/9",
                                   net_voi="23/450", actions=[3, 2, 1])
    assert data["horizon"] == 3 and data["conservation_violations"] == 0
    assert data["conservation_checks"] == 6 * data["episodes"]
    assert data["active"]["C"] == pytest.approx(
        data["active"]["reads"] * data["read_cost"] / data["episodes"])
    assert all(data["active"]["reads_by_step"]) and data["passive"]["reads"] == 0
    assert data["passive"]["G"] == pytest.approx(77/60)
    assert data["active"]["G"] == pytest.approx(6011/4500)
    assert data["delta_G"] == pytest.approx(59/1125)


def test_byte_identical_json_across_workers(noisy):
    expected = sweep.serialize(noisy).encode()
    for workers in (1, 2):
        data, _ = sweep.run_sweep(full=False, workers=workers)
        assert sweep.serialize(data).encode() == expected
    archive = (Path(sweep.__file__).resolve().parents[1] / "docs/evidence/m13_m2a_zero_llm_sweeps"
               / f"{sweep.STEM}_summary.json").read_bytes()
    assert len(archive) < 2_000_000
    assert sweep.serialize(json.loads(archive)).encode() == archive
