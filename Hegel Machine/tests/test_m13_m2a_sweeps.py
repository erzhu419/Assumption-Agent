"""Offline checks on matched sweeps, actual receipts, and frozen-prefix replays."""
from dataclasses import replace
import json
import math

import pytest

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
    assert restricted["interaction"]["mean"] > 0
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


def test_m2a_sweep_endogenous_laplacian_positive_interaction(noisy):
    generous = noisy["primary"]["generous"]
    assert generous["nonlocal"] > 0 and generous["cycle_complete"] > 0
    assert generous["arms"]["G_11"]["N_cal_only"] > 0
    assert generous["arms"]["G_11"]["N_adaptive_early_stops"] > 0
    effects = []
    for row in noisy["paired_streams"]:
        if row["budget"] == "generous":
            arms = row["totals"]
            effects.append((arms["G_11"][2] - arms["H_10"][2] - arms["F_01_scan"][2]
                            + arms["F_00_scan"][2]) / int(row["stream"].split("/")[2]))
    assert math.fsum(effects) / len(effects) == pytest.approx(generous["interaction"]["mean"])
    assert generous["paired"]["F_01_scan"]["G"]["total"] > 0
    assert generous["interaction"]["mean"] > 0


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

    def total(**changes):
        rows = [sweep.run_stream(replace(s, **changes), arms=("G_11",))["arms"]["G_11"]
                for s in specs if s.T == 24 and s.p_fault == .10]
        return {m: sum(r[m] for r in rows) for m in ("guard", "abstain", "N_read")}

    assert total(misspec="severe")["guard"] > 0
    low, mid, high = (total(tariff=c) for c in sweep.TARIFFS)
    assert low["abstain"] < mid["abstain"] < high["abstain"]
    assert low["N_read"] > mid["N_read"] > high["N_read"]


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
    for e in forks["effects"].values():
        assert e["budget_violations"] == e["llm_calls"] == 0
        assert e["max_ops"] <= forks["cap"]
        assert e["delta_G_tr"] == pytest.approx(e["delta_U_tr"] - e["delta_C_tr"])
        assert 0 <= e["decisions_changed"] <= spec.T - forks["cut"]
        assert math.isfinite(e["variance_increase"]) and isinstance(e["extra_reads"], int)
