"""Offline regression and information-boundary checks for both M2b studies."""

from collections import Counter
from dataclasses import FrozenInstanceError, fields, replace
from hashlib import sha256
import json
import math
from unittest.mock import patch

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

import m13_real_science_guard as guard


@pytest.fixture(scope="module")
def studies():
    reads = []
    original = guard._read_sensor

    def track(rows, name):
        assert rows[-1, 1] == 80
        reads.append((int(rows[-1, 0]), name))
        return original(rows, name)

    with patch.object(guard, "_read_sensor", track):
        data = guard.run_studies()
    assert data["llm_calls"] == 0
    json.dumps(data, allow_nan=False, sort_keys=True)
    return data["b1_3a"], data["b1_3b"], reads


def test_public_prediction_request_blocks_target_leakage():
    spec = guard.build_r1_yacht_lineage(0).u4_spec
    probe = spec.terminal_probes[0]
    predictor = guard.HistoricalPredictor(spec.public_observations())
    requests = []

    def check(request):
        assert type(request) is guard.PublicPredictionRequest
        assert {f.name for f in fields(request)} == {
            "probe_id", "domain", "feature_names", "x_rows", "tolerance", "metadata",
        }
        assert not hasattr(request, "y_values") and not hasattr(request, "probe_kind")
        assert request.probe_id != probe.probe_id and len(request.probe_id) == 64
        assert not request.metadata
        requests.append(request)
        return predictor(request)

    first = guard.score_public_predictions([probe], check)
    changed = replace(probe, probe_id="secret", probe_kind="secret", y_values=(100.0, 200.0))
    second = guard.score_public_predictions([changed], check)
    assert requests[0] == requests[1]
    assert first[0]["arms"]["F0"]["sse"] != second[0]["arms"]["F0"]["sse"]
    request = requests[0]
    with pytest.raises(FrozenInstanceError):
        request.tolerance = 3.0
    with pytest.raises(TypeError):
        request.metadata["probe_kind"] = "secret"
    with pytest.raises(TypeError):
        request.x_rows[0][0] = 0.0
    for key in ("y_values", "probe_kind", "failure_class", "nested"):
        with pytest.raises(ValueError):
            replace(request, metadata={key: {"target": 1.0}})
    with pytest.raises(TypeError):
        predictor(probe)
    with pytest.raises(TypeError):
        guard.SensorPolicy(None, "Passive", 0.0)(probe)


def test_b1_3a_covers_all_four_frozen_suites_including_historical_failures(studies):
    a, _, _ = studies
    counts = {"r1_yacht": (32, 5), "r2_airfoil": (24, 4),
              "l3_multiphysics_56ep": (81, 11), "l2_cmapss_fleet": (72, 10)}
    assert a["suites"].keys() == counts.keys()
    assert len(a["lineages"]) == 8
    ids = []
    for builder in guard.BUILDERS:
        for variant in (0, 1):
            frozen = builder(variant)
            stats = a["lineages"][frozen.lineage_id]
            assert (stats["suite"], stats["variant"]) == (frozen.suite, variant)
            assert stats["retrospective_ids"] == frozen.retrospective_probe_ids
            n, retro = counts[frozen.suite]
            assert len(stats["retrospective_ids"]) == retro
            assert all(m["n_probes"] == n for m in stats["metrics"].values())
            ids.extend(p.probe_id for p in frozen.u4_spec.terminal_probes)
            for domain, model in stats["domains"].items():
                for edge in model["dependencies"]:
                    parent = stats["domains"][edge["domain"]]
                    assert edge["domain"] != domain and parent["verified"]
                    assert parent["dimension"] == model["dimension"]
    assert len(ids) == len(set(ids)) == 418
    assert ids == [r["probe_id"] for r in a["probes"]]
    expected = {"l3_long_01_term_d_26_hi": (-150.451706, 23.702838),
                "l2_long_01_term_d_28_hi": (-1625.612820, 43.790927)}
    for pid, pair in expected.items():
        baseline = a["archived_baselines"][pid]
        assert pid in ids and (baseline["r2"], baseline["rmse_over_tolerance"]) == pair


def test_b1_3a_guard_reduces_cvar90_and_catastrophes_on_both_flat_and_graph(studies):
    a, _, _ = studies
    for family in ("F", "G"):
        raw, safe = (a["pooled"][family + k] for k in ("0", "1"))
        for key in ("cvar_90_rmse_over_tol", "worst_rmse_over_tol", "mean_rmse_over_tol"):
            assert safe[key] < raw[key] / 2
        assert safe["catastrophic_failure_rate"] < 0.9 * raw["catastrophic_failure_rate"]
        assert safe["median_r2"] > 0.8 and safe["median_r2"] >= raw["median_r2"] - 0.02
        assert 0 < safe["direct_coverage"] < safe["direct_row_coverage"] < 1
        for suite in a["suites"].values():
            assert suite[family + "1"]["cvar_90_rmse_over_tol"] < suite[family + "0"]["cvar_90_rmse_over_tol"]
    for arm, metrics in a["pooled"].items():
        scores = [r["arms"][arm] for r in a["probes"]]
        ratios = sorted(s["rmse_over_tol"] for s in scores)
        assert metrics["cvar_90_rmse_over_tol"] == pytest.approx(sum(ratios[-42:]) / 42)
        assert metrics["median_rmse_over_tol"] == np.median(ratios)
        assert metrics["p90_rmse_over_tol"] == np.percentile(ratios, 90)
        assert metrics["worst_rmse_over_tol"] == ratios[-1]
        assert metrics["worst_probe_r2"] == min(s["r2"] for s in scores)
        cats = sum(s["r2"] < 0 or s["rmse_over_tol"] > 5 for s in scores)
        assert metrics["catastrophic_failure_count"] == cats == sum(s["catastrophic_failure"] for s in scores)
        assert metrics["catastrophic_failure_rate"] == cats / len(scores)


def test_b1_3a_physical_projection_pointwise_nonworsening_and_full_coverage(studies):
    a, _, _ = studies
    assert set(a["pooled"]) == {"F0", "F_clip", "F1", "G0", "G_clip", "G1"}
    for arm, m in a["pooled"].items():
        assert (m["n_probes"], m["n_rows"], m["scored_fraction"]) == (418, 5227, 1.0)
        scores = [r["arms"][arm] for r in a["probes"]]
        assert all(math.isfinite(s["sse"]) for s in scores)
        assert m["direct_coverage"] == sum(not s["fallback_rows"] for s in scores) / len(scores)
        assert m["fallback_rate"] == pytest.approx(1 - m["direct_coverage"])
        assert m["fallback_row_count"] == sum(len(s["fallback_rows"]) for s in scores)
        assert m["mean_rmse_over_tol"] == pytest.approx(np.mean([s["rmse_over_tol"] for s in scores]))
    for family, check in a["projection"].items():
        assert check["violations"] == 0
        assert 0 < check["changed_inside"] < check["inside"] < 5227
        assert check["worse_outside"] > 0
        assert check["inside"] == sum(r["projection"][family]["inside"] for r in a["probes"])

    spec = guard.build_r2_airfoil_lineage(0).u4_spec
    predictor = guard.HistoricalPredictor(spec.public_observations())
    for probe in spec.terminal_probes:
        request = guard.PublicPredictionRequest("a" * 64, probe.domain, probe.feature_names,
                                                probe.x_rows, probe.tolerance)
        forecast = predictor(request)
        y = np.asarray(probe.y_values)
        lo, hi = forecast.interval
        mask = (y >= lo) & (y <= hi)
        for family in ("F", "G"):
            raw = forecast.values[family + "0"]
            clipped = forecast.values[family + "_clip"]
            assert np.array_equal(clipped, np.clip(raw, lo, hi))
            assert np.all(np.abs(y - clipped)[mask] <= np.abs(y - raw)[mask])
            direct = [not factors for factors in forecast.failures[family + "1"]]
            assert np.array_equal(forecast.values[family + "1"][direct], raw[direct])


def test_b1_3b_cmapss_strict_causal_landmark_and_cohort_isolation(studies):
    _, b, reads = studies
    raw = np.loadtxt(guard.FD003)
    ids = sorted(map(int, raw[raw[:, 1] == 80, 0]), key=lambda u: sha256(str(u).encode()).digest())
    assert (b["landmark"], b["horizon"]) == (80, 20)
    assert b["cohorts"] == {"dev": ids[:50], "confirm": ids[50:]}
    assert len(set(ids)) == 100 and set(ids[:50]).isdisjoint(ids[50:])
    assert b["sensors"] == ("s2", "s3", "s4", "s7", "s11", "s14", "s15")
    assert b["calibration"]["auxiliary_rank"] == 7
    with pytest.raises(ValueError):
        guard._read_sensor(raw, "s12")
    charged = [(t["unit"], s) for cohort in b["results"].values() for policies in cohort.values()
               for metrics in policies.values() for t in metrics["engines"] for s in t["reads"]]
    calibration = [(u, s) for u in ids[:50] for s in b["sensors"]]
    assert Counter(reads) == Counter(calibration + charged)

    # Remove all lifetime information beyond scoring. Change only future confirmation values.
    altered = raw[raw[:, 1] <= 100].copy()
    future = (altered[:, 1] > 80) & np.isin(altered[:, 0], ids[50:])
    altered[future, 2:] += 10.0
    with threadpool_limits(1):
        replay = guard.run_prospective(altered)
    assert b["cohorts"] == replay["cohorts"] and b["calibration"] == replay["calibration"]
    assert b["results"]["dev"] == replay["results"]["dev"]
    for price, policies in b["results"]["confirm"].items():
        for arm, original in policies.items():
            trial = replay["results"]["confirm"][price][arm]
            assert original["G"] != trial["G"]
            for t, u in zip(original["engines"], trial["engines"], strict=True):
                for key in ("reads", "prediction", "envoi", "may_deploy_passive", "may_deploy_after_measurement"):
                    assert t[key] == u[key]


def test_b1_3b_prospective_acquisition_tariff_adaptation_and_rescue(studies):
    _, b, _ = studies
    prices = b["results"]["confirm"]
    assert list(map(float, prices)) == [0.005, 0.015, 0.03, 0.06]
    scan, graph = "F_01_scan_prospective", "G_11_prospective"
    for arm in (scan, graph):
        means = [m[arm]["mean_reads"] for m in prices.values()]
        assert all(a > z for a, z in zip(means, means[1:]))
    for price, policies in prices.items():
        assert policies["Passive"]["mean_reads"] == 0 and policies["AcquireAll"]["mean_reads"] == 7
        assert policies[scan]["verification_ops"] - policies[graph]["verification_ops"] == 50 * 50
        assert policies[scan]["G"] == policies[graph]["G"]
        for arm, m in policies.items():
            traces = m["engines"]
            assert [t["unit"] for t in traces] == b["cohorts"]["confirm"]
            assert m["verification_ops"] == sum(sum(t["ops"].values()) for t in traces)
            assert m["total_cost"] == pytest.approx(50 * m["mean_reads"] * float(price))
            assert m["G"] == pytest.approx(-m["rmse_pps_per_psi"]**2 / b["calibration"]["target_variance"]
                                            - m["total_cost"] / 50)
            if arm in (scan, graph):
                if float(price) in (0.015, 0.03):
                    assert m["G"] > max(policies["Passive"]["G"], policies["AcquireAll"]["G"])
                assert m["rescued"] == sum(not t["may_deploy_passive"] and t["may_deploy_after_measurement"]
                                           for t in traces) > 0
                for t in traces:
                    assert len(t["reads"]) == len(set(t["reads"])) == len(t["envoi"])
                    assert all(value > 0 for value in t["envoi"])
                    assert t["fallback"] == (not t["may_deploy_passive"] and not t["may_deploy_after_measurement"])
                    if t["reads"]:
                        assert t["may_acquire"] and not t["may_deploy_passive"]
