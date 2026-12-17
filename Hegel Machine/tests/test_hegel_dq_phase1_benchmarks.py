"""Development-only physical contracts. No downloads and no live model calls."""

import ast
import inspect
import json
import os
import socket
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hegel_machine.hegel_dq import comparators as arms
from hegel_machine.hegel_dq import coupled_benchmark as cb
from hegel_machine.hegel_dq import run_phase1_dev as run

DATA = Path(
    os.environ.get("HEGEL_DQ_DATA_DIR", "/home/erzhu419/mine_code/Asumption Agent/data/hegel_dq")
)


@pytest.fixture(scope="module")
def data():
    if not (DATA / "libforsecuse_raw_v2/LCT_Data.mat").exists():
        pytest.skip("Local PTB and optical archives required")
    return DATA


@pytest.fixture(scope="module")
def suite(data):
    return {b.domain: b for b in cb.build_benchmarks(data)}


@pytest.fixture(scope="module")
def report(data):
    return run.run_phase1_dev(data)


def test_theory_controls_reproduce_and_stress_failures():
    r = cb.run_g1a_theory_audit()
    assert r == cb.run_g1a_theory_audit()
    assert r["passed"] and r["n_trials"] == 2000
    assert {(x["graph"], x["alpha"]) for x in r["curves"]} == set(
        product(("direct", "crossed", "shared_tree"), (0.01, 0.05, 0.10))
    )
    for row in r["curves"]:
        alpha = row["alpha"]
        exact = row["gaussian"]
        assert row["path_dual_max_gap"] < 1e-12
        assert exact["ci95"][0] <= alpha
        assert exact["error"] == max(s["errors"] / r["n_trials"] for s in exact["by_sign"])
        np.testing.assert_allclose(row["eq1_radii"], 1, atol=1e-7)
        if row["graph"] == "shared_tree":
            assert row["budget"] < row["separate_budget"]
            assert row["per_decision_alpha"] == alpha / 2
        else:
            assert row["budget"] == pytest.approx(row["adaptive_budget"])
            assert row["adaptive_error_lower_bound"] == pytest.approx(alpha)
            assert 0 < row["switch_fraction"] < 1
            for case in (exact, row["adaptive"]):
                assert case["ci95"][0] <= alpha <= case["ci95"][1]
        for mode in ("student_t3", "bias_2x", "correlated_rho_0.7"):
            assert row[mode]["error"] > exact["error"]
        assert 0 < row["student_t3_unit_variance"]["error"] < 1
    assert set(r["indistinguishable"]) == {"bias_floor", "disconnected"}
    for item in r["indistinguishable"].values():
        assert item["ci95"][0] <= 0.5 <= item["ci95"][1]
        assert item["warranted_abstention"] == 1
    with pytest.raises(ValueError):
        cb.run_g1a_theory_audit(0)


def test_binary_star_design_amortization():
    local = [(1, 1.1, 0.1, 0), (5, 0.1, 0.05, 0)]
    via = [(1, 0, 0.1, 0.1)]
    for m in (1, 2, 6):
        grounded, panel = arms._panel(np.ones(m), local, via, 8)
        assert grounded == (m > 2)
        assert tuple(panel) == (2 if grounded else 1,) * m
        assert 8 * grounded + sum((local + via)[j][0] for j in panel) == min(5 * m, 8 + m)


@pytest.mark.parametrize("domain", ["battery", "optical", "twin"])
def test_splits_are_disjoint_and_only_dev_reached(suite, domain):
    b = suite[domain]
    dev, sealed, calibration = (
        set(b.manifest[k]) for k in ("dev", "sealed_confirmatory", "calibration")
    )
    assert dev and len(dev) == len(sealed) and not (dev | calibration) & sealed
    for e in b.episodes:
        assert len(e.targets) >= 2
        assert set(e.probes) == set(arms.MENUS[domain])
        assert all(v is None or np.isfinite(v).all() for v in e.probes.values())
        if domain == "battery":
            assert e.key in dev - calibration
        elif domain == "optical":
            if e.stratum == "common_gain":
                windows = [f"{e.audit['experiment']}/{row // 50}" for row in e.audit["rows"]]
                assert set(windows) <= set(b.manifest["collision_pool"])
            else:
                windows = e.audit["windows"]
                assert not set(windows).intersection(b.manifest["collision_pool"])
            assert set(windows) <= dev - calibration
        else:
            assert e.cluster in dev - calibration and len(e.targets) == 6
    with pytest.raises(ValueError, match="overlapping"):
        replace(b, manifest={**b.manifest, "sealed_confirmatory": [next(iter(dev))]})


def test_battery_protocol_and_independent_adjudication(suite):
    b = suite["battery"]
    assert len(b.manifest["dev"]) == 17
    for i in range(1, 7):
        sizes = [
            sum(c.startswith(f"Inst{i}-") for c in b.manifest[k])
            for k in ("dev", "sealed_confirmatory")
        ]
        assert sizes[0] == sizes[1] > 0
    assert {e.audit["site"] for e in b.episodes} == set(range(1, 7))
    assert {e.key for e in b.episodes} == set(b.manifest["scored"])
    assert sum(e.audit["guarded_out"] for e in b.episodes) > 0
    for e in b.episodes:
        assert e.probes["cycle0_anchor"].ndim == 1
        assert min(e.audit["cycles"]) > 0
        assert len(set(e.audit["cycles"])) == len(e.targets)
        for q, soh, y in zip(e.audit["capacity_mAh"], e.audit["soh"], e.targets, strict=True):
            assert q > 0 and soh > 0
            if abs(q - 2500) <= 25 and soh >= 0.85:
                assert y is None
            else:
                assert y == (q >= 2500 and soh >= 0.85)


def test_optical_projection_blind_to_hidden_inputs_and_absolute_angles():
    rng = np.random.default_rng(27)
    rows = pd.DataFrame(rng.normal(size=(100, 4)), columns=["pol_1", "pol_2", "vis_3", "vis_1"])
    before = cb._optical_probes(rows)
    for field in (
        "angle_1",
        "angle_2",
        "intervention",
        "experiment",
        "t_vis_3",
        "diode_vis_3",
        "red",
        "green",
        "blue",
    ):
        rows[field] = rng.normal(size=len(rows))
    rows["pol_1"] += 49
    rows["pol_2"] -= 31
    for key, v in cb._optical_probes(rows).items():
        np.testing.assert_array_equal(v, before[key])


@pytest.mark.parametrize(
    "domain, stratum", [("optical", "common_gain"), ("twin", "impossible_gauge")]
)
def test_observationally_identical_worlds(suite, domain, stratum):
    collisions = [e for e in suite[domain].episodes if e.stratum == stratum]
    assert collisions and len(collisions) % 2 == 0
    for a, b in zip(collisions[::2], collisions[1::2], strict=True):
        assert a.cluster == b.cluster
        assert a.audit["gross_valid"] != b.audit["gross_valid"]
        for k in a.probes:
            np.testing.assert_array_equal(a.probes[k], b.probes[k])
        assert a.probes[arms.SHARED[domain]] is None


def test_comparators_cannot_import_truth_or_evaluator():
    tree = ast.parse(inspect.getsource(arms))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module in (
                "__future__",
                "typing",
                "dataclasses",
                "scipy.special",
                "scipy.spatial.distance",
            )
        if isinstance(node, ast.Import):
            assert all(a.name == "numpy" for a in node.names)
    for cls in arms.COMPARATORS:
        assert tuple(inspect.signature(cls().infer).parameters) == ("domain", "n", "calibration")


def test_observations_only_and_posthoc_labels(suite):
    for domain, b in suite.items():
        c = arms.calibrate(domain, b.calibration)
        assert not set(c).intersection({"training", "protocols", "targets", "angle_1", "angle_2"})
        samples = {e.stratum: e for e in b.episodes}
        for e in samples.values():
            fake = replace(
                e,
                key="redacted",
                cluster="",
                stratum="",
                audit={},
                targets=tuple(not x for x in e.targets),
            )
            for cls in arms.COMPARATORS:
                assert run.evaluate(cls(), domain, c, e) == run.evaluate(cls(), domain, c, fake)


def test_dfn_trajectories_and_calibration_separation(suite):
    b = suite["twin"]
    protocols = b.manifest["protocols"]
    assert {e.stratum for e in b.episodes} == set(cb.TWIN_STRATA)
    for k, rows in protocols.items():
        assert {r["cycles"] for r in rows} == {1, 2, 3}
        assert all(0 <= r["state_error"] < 1e-8 for r in rows)
        assert all(
            r["parameters"] == ("OKane2022" if "coupled" in k or k == "novel" else "Chen2020")
            for r in rows
        )
    for mode in ("healthy", "coupled"):
        assert {r["soc"] for r in protocols[mode]}.isdisjoint(
            r["soc"] for r in protocols["cal_" + mode]
        )
    for aged, fresh in zip(protocols["aged"], protocols["healthy"], strict=True):
        assert aged["sei_thickness_m"] > fresh["sei_thickness_m"]


def test_selective_revision_and_oracle_confirmation(suite):
    b = suite["twin"]
    c = arms.calibrate("twin", b.calibration)
    for e in b.episodes:
        v, ledger = run.evaluate(arms.HegelDQDet(), b.domain, c, e)
        oracle, extended = run.evaluate(arms.OracleRepairUpperBound(), b.domain, c, e)
        assert extended[: len(ledger)] == ledger
        if e.stratum == "impossible_gauge":
            assert v.decisions == (None,) * 6
        elif e.stratum in ("clean", "measurement_only", "parameter_only"):
            assert not v.law_promoted
            if e.stratum == "measurement_only":
                assert v.recalibrated and all(v.decisions)
        else:
            assert v.decisions[:3] == (True,) * 3
            assert v.recalibrated == (e.stratum == "combined_shift")
            if e.audit["protocol"] == "coupled":
                assert v.law_promoted and v.decisions[3:] == (False,) * 3
        if e.audit["protocol"] != "novel":
            assert (v, ledger) == (oracle, extended)
            continue
        assert v.unknown and v.decisions[3:] == (None,) * 3
        assert oracle.proposal_verified and oracle.decisions == e.targets
        assert oracle.diagnosis[3:] == ("accelerated_stripping",) * 3
        receipt = extended[-1]
        assert receipt["probe"] == "pulse_vrp" and len(receipt["proposal"]) == 6
        for k, (lo, hi) in receipt["proposal"]["signed_intervals_v"].items():
            assert lo > 0 and lo <= oracle.confirmation_v[k] <= hi
        (j,) = receipt["indices"]
        assert all(j not in a["indices"] for a in ledger if a["probe"] == "pulse_vrp")
        # Falsify only the unopened sibling, leaving proposal and previous trace fixed.
        pulse = e.probes["pulse_vrp"].copy()
        # Keep V30-V300 exactly unchanged but falsify the shape prediction.
        pulse[j, 1] += 0.05
        altered = replace(e, probes={**e.probes, "pulse_vrp": pulse})
        failed, other = run.evaluate(arms.OracleRepairUpperBound(), "twin", c, altered)
        assert other == extended and not failed.proposal_verified and failed.unknown
        assert failed.decisions == v.decisions


def test_all_arms_receipts_and_factorial_pairing(report):
    json.dumps(report, allow_nan=False)
    assert len(run.NAMES) == 8
    for domain, summary in report["domains"].items():
        assert set(summary["scoreboard"]) == set(run.NAMES)
        for name in run.NAMES:
            total = 0
            for block in summary["blocks"]:
                receipts = block["arms"][name]["ledger"]
                if name in (run.NEITHER, run.HORIZ, run.VERT):
                    assert receipts == block["arms"][run.FULL]["ledger"]
                seen = set()
                for r in receipts:
                    probe = r["probe"]
                    assert (not r["indices"]) == (probe == arms.SHARED[domain])
                    for i in r["indices"] or [None]:
                        assert (probe, i) not in seen
                        seen.add((probe, i))
                    assert r["cost"] == max(1, len(r["indices"])) * arms.MENUS[domain][probe] > 0
                    total += r["cost"]
            assert total == summary["totals"][name]["cost"]
            for metric in summary["scoreboard"][name].values():
                assert np.isfinite(metric["estimate"]) and np.isfinite(metric["ci95"]).all()
        if domain != "battery":
            assert summary["scoreboard"][run.FULL]["impossible_abstention"]["estimate"] == 1
    for summary in [report["overall"], *report["domains"].values()]:
        losses = {k: v["decision_loss"]["estimate"] for k, v in summary["scoreboard"].items()}
        interaction = losses[run.HORIZ] + losses[run.VERT] - losses[run.FULL] - losses[run.NEITHER]
        assert summary["I_HV"]["estimate"] == pytest.approx(interaction)
        assert len(summary["I_HV"]["ci95"]) == 2


def test_gates_and_offline_replay(report, data, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Network call or uncached simulator requested during replay")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(cb, "generate_twin_bank", forbidden)
    replay = run.run_phase1_dev(data)
    assert report == replay
    assert report["network_calls"] == report["llm_calls"] == 0
    assert set(report["G1c"]["versus"]) == {run.REF, run.JOINT}
    oracle = report["G1d"]
    assert oracle["proposals"] == oracle["verified"] > 0
    assert oracle["recovered"] == oracle["unresolved_decisions"]
    assert oracle["delta_oracle"]["estimate"] == pytest.approx(oracle["ceiling"])
    assert oracle["confirmation_cost"] == oracle["proposals"] * arms.MENUS["twin"]["pulse_vrp"]
    assert report["live_calls_warranted"] == all(report[x]["passed"] for x in ("G1a", "G1c", "G1d"))


def test_fixed_panel_does_not_adapt_to_measurements(report):
    for domain in report["domains"].values():
        designs = {}
        for block in domain["blocks"]:
            size = len(block["targets"])
            trace = [(r["probe"], r["indices"]) for r in block["arms"][run.FIXED]["ledger"]]
            assert designs.setdefault(size, trace) == trace


def test_ledger_rejects_reuse_and_wrong_scope(suite):
    episode = suite["twin"].episodes[0]

    class Reuse:
        def infer(self, *_):
            yield arms.Request("pulse_vrp", (3,))
            yield arms.Request("pulse_vrp", (3, 4))

    class WrongScope:
        def infer(self, *_):
            yield arms.Request("reference_standard", (1,))

    with pytest.raises(ValueError, match="fresh data"):
        run.evaluate(Reuse(), "twin", {}, episode)
    with pytest.raises(ValueError, match="scope"):
        run.evaluate(WrongScope(), "twin", {}, episode)


def test_block_bootstrap_keeps_physical_clusters(report):
    for domain in report["domains"].values():
        assert domain["bootstrap_clusters"] == len({b["cluster"] for b in domain["blocks"]})
        assert domain["I_HV"]["bootstrap_samples"] == report["bootstrap"]
    optical = report["domains"]["optical"]
    owners = {}
    for b in optical["blocks"]:
        assert owners.setdefault(b["audit"]["experiment"], b["cluster"]) == b["cluster"]
    assert optical["encoder_vs_experiment"]["total"] == 110
    assert optical["calibration"]["counts"] > 0


def test_g1c_requires_beating_both_comparators_on_same_endpoint():
    def contrast(success_gain, savings):
        return {
            "success": {"estimate": success_gain},
            "error": {"estimate": 0},
            "serious_false_acceptance": {"estimate": 0},
            "fraction_cost_saved": {"estimate": savings, "ci95": [savings - 0.01, savings + 0.01]},
        }

    results = {run.JOINT: contrast(0.11, 0.1), run.REF: contrast(0.02, 0.25)}
    assert not run._g1c({"full_minus_comparator": results})["passed"]
    results[run.JOINT] = contrast(0.11, 0.25)
    assert run._g1c({"full_minus_comparator": results})["passed"]
