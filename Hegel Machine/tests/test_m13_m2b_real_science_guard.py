"""Offline regression and information-boundary checks for both M2b studies."""

from collections import Counter
from dataclasses import FrozenInstanceError, fields, replace
from hashlib import sha256
import json
import math
from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm, t as student_t
from threadpoolctl import threadpool_limits

import m13_real_science_guard as guard


HISTORICAL = {
    "F0", "F_clip", "F_always_fallback", "F1", "F_always_fallback_crossfit", "F1_crossfit",
    "G0", "G_clip", "G_always_fallback", "G1", "G_always_fallback_crossfit", "G1_crossfit",
    "G0_matched_blend", "G_always_fallback_matched", "G1_matched_blend",
}
SCAN, CACHED, GRAPH = "F_01_scan_prospective", "F_01_inc_prospective", "G_11_prospective"
CONTROLS = {"Passive", "AcquireAll", "Fixed_1_Sensor", "Fixed_2_Sensor"}
POLICIES = CONTROLS | {SCAN, CACHED, GRAPH}


@pytest.fixture(scope="module")
def recording():
    reads = []
    committed = Counter()
    read, acquire, responses = guard._read_sensor, guard._acquire, guard._responses
    confirm = set(sorted(range(1, 101), key=lambda u: sha256(str(u).encode()).digest())[50:])

    def track(rows, name):
        assert rows[-1, 1] == 80
        reads.append((int(rows[-1, 0]), name))
        return read(rows, name)

    def commit(dev, arm, price, unit, rows):
        trace = acquire(dev, arm, price, unit, rows)
        if unit in confirm:
            assert math.isfinite(trace["prediction"])
            committed[unit, price, arm] += 1
        return trace

    def open_endpoints(raw, units):
        if confirm.intersection(units):
            assert committed == Counter((u, p, a) for u in confirm for p in guard.TARIFFS for a in POLICIES)
        return responses(raw, units)

    with (patch.object(guard, "_read_sensor", track), patch.object(guard, "_acquire", commit),
          patch.object(guard, "_responses", open_endpoints)):
        data = guard.run_studies()
    assert data["llm_calls"] == 0
    return data, reads


@pytest.fixture(scope="module")
def studies(recording):
    data, reads = recording
    return data["b1_3a"], data["b1_3b"], reads


def test_summary_json_byte_identical_across_independent_runs(recording):
    def encode(data):
        return (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8")

    first, _ = recording
    assert encode(first) == encode(guard.run_studies())


def test_public_prediction_request_blocks_target_leakage():
    spec = guard.build_r1_yacht_lineage(0).u4_spec
    probe = spec.terminal_probes[0]
    predictor = guard.HistoricalPredictor(spec.public_observations())
    requests, forecasts = [], []

    class SealedProbe:
        probe_id, domain = probe.probe_id, probe.domain
        feature_names, x_rows, tolerance = probe.feature_names, probe.x_rows, probe.tolerance

        @property
        def y_values(self):
            assert len(forecasts) == 2
            return probe.y_values

    def check(request):
        assert type(request) is guard.PublicPredictionRequest
        assert {f.name for f in fields(request)} == {
            "probe_id", "domain", "feature_names", "x_rows", "tolerance", "metadata",
        }
        assert not hasattr(request, "y_values") and not hasattr(request, "probe_kind")
        assert request.probe_id != probe.probe_id and len(request.probe_id) == 64
        assert not request.metadata
        requests.append(request)
        forecasts.append(predictor(request))
        return forecasts[-1]

    first = guard.score_public_predictions([SealedProbe(), SealedProbe()], check)
    changed = replace(probe, probe_id="secret", probe_kind="secret", y_values=(100.0, 200.0))
    second = guard.score_public_predictions([changed], check)
    assert requests[0] == requests[2]
    for arm in HISTORICAL:
        assert np.array_equal(forecasts[0].values[arm], forecasts[2].values[arm])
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
    forecasts[0].values["G1_crossfit"][0] = np.nan
    with pytest.raises(ValueError, match="Unevaluated catastrophe"):
        guard.score_public_predictions([probe], lambda _: forecasts[0])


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
            observations = frozen.u4_spec.public_observations()
            temporal = {o.domain for o in observations if "ctx_t" in o.feature_names}
            for domain, model in stats["domains"].items():
                for edge in model["dependencies"]:
                    parent = stats["domains"][edge["domain"]]
                    assert edge["domain"] != domain and parent["verified"]
                    assert parent["dimension"] == model["dimension"]
                fit = model["crossfit"]
                blocked = frozen.suite == "l2_cmapss_fleet" or domain in temporal
                assert fit["fold_type"] == ("contiguous_block" if blocked else "kfold")
                folds = fit["folds"]
                assert len(folds) >= 2 and all(len(f) > 0 for f in folds)
                indices = [i for f in folds for i in f]
                assert sorted(indices) == list(range(model["n_rows"]))
                if blocked:
                    times = np.array([row[-1] for o in observations if o.evidence_id in model["sources"]
                                      for row in o.x_rows])
                    assert np.all(np.diff(times[indices]) >= 0)
                assert fit["variance_floor"] > 0
                assert set(fit["risk_features"]) == {
                    "leverage", "support_distance", "expert_disagreement", "local_residual_scale",
                    "effective_sample_size",
                }
                flat = {"f_anchor", "f_local", "f_trend", "f_ridge"}
                for family, experts in (("F", flat), ("G", flat | {"f_consensus"})):
                    calibration = fit[family]
                    assert set(calibration["experts"]) == experts
                    weights = np.asarray(calibration["weights"])
                    assert weights.shape[1] == len(experts)
                    assert np.all(weights >= 0) and np.allclose(weights.sum(axis=1), 1.0)
                    assert calibration["objective"] <= calibration["prior_objective"] + 1e-10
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


def test_b1_3a_oof_experts_and_risk_features_exclude_their_validation_targets():
    observations = list(guard.build_r1_yacht_lineage(0).u4_spec.public_observations())
    first = observations[0]
    original = guard._DomainFit.experts

    def capture(rows):
        outputs = []

        def record(model, x, local, consensus):
            for family, predictions, risk in original(model, x, local, consensus):
                if model.sources[0] == first.evidence_id:
                    outputs.append((predictions, risk))
                yield family, predictions, risk

        with patch.object(guard._DomainFit, "experts", record):
            fit = guard.HistoricalPredictor(rows).fits[first.domain]
        return fit.crossfit["folds"][0], outputs

    validation, before = capture(observations)
    y = np.array(first.y_values)
    y[validation] += 1000.0
    observations[0] = replace(first, y_values=tuple(y))
    same, after = capture(observations)
    assert same == validation and len(before) == len(after) >= 2
    # First two calls are F and G on the same validation block.
    for i in (0, 1):
        for old, new in zip(before[i], after[i], strict=True):
            assert np.array_equal(old, new)


def test_b1_3a_exact_catastrophe_decomposition(studies):
    a, _, _ = studies
    keys = ("negative_r2_count", "nrmse_gt_5_count", "composite_catastrophes")
    for arm in HISTORICAL:
        for record in a["probes"]:
            s = record["arms"][arm]
            negative, large = s["r2"] is not None and s["r2"] < 0, s["rmse_over_tol"] > 5.0
            assert tuple(s[k] for k in keys) == (negative, large, negative or large)
            assert s["catastrophic_failure"] == s["composite_catastrophes"]
            assert s["pooled_r2"] == s["r2"]
            assert s["direct_coverage"] == (not s["fallback_rows"])
            assert s["fallback_rate"] == bool(s["fallback_rows"])
            for prefix in ("mean", "worst", "cvar_90"):
                assert s[prefix + "_rmse_over_tol"] == s["rmse_over_tol"]
        for k in keys:
            total = sum(r["arms"][arm][k] for r in a["probes"])
            assert a["pooled"][arm][k] == total
            assert sum(suite[arm][k] for suite in a["suites"].values()) == total
            assert sum(lineage["metrics"][arm][k] for lineage in a["lineages"].values()) == total
    fleet = a["suites"]["l2_cmapss_fleet"]
    strata = a["fleet_by_target_sd"]
    assert strata.keys() == {"below_tolerance", "at_least_tolerance"}
    for arm in HISTORICAL:
        for k in ("n_probes", *keys):
            assert sum(group[arm][k] for group in strata.values()) == fleet[arm][k]
    assert tuple(fleet["G0"][k] for k in keys) == (30, 7, 32)
    assert tuple(fleet["G1"][k] for k in keys) == (38, 2, 39)
    always, routed = a["pooled"]["G_always_fallback"], a["pooled"]["G1"]
    assert always["cvar_90_rmse_over_tol"] < routed["cvar_90_rmse_over_tol"]
    assert always["mean_rmse_over_tol"] > routed["mean_rmse_over_tol"]
    assert (always["composite_catastrophes"], routed["composite_catastrophes"]) == (57, 50)


def test_b1_3a_constant_targets_and_strict_unrounded_threshold():
    probe = guard.build_r1_yacht_lineage(0).u4_spec.terminal_probes[0]
    probe = replace(probe, tolerance=1.0, y_values=(0.0, 0.0))
    for value in (5.0, 5.0000001):
        predictions = {arm: np.full(2, value) for arm in HISTORICAL}
        forecast = guard._Forecast(predictions, {}, (-10.0, 10.0))
        records = guard.score_public_predictions([probe], lambda _: forecast)
        for metrics in guard._historical_summary(records).values():
            assert metrics["pooled_r2"] is None and metrics["negative_r2_count"] == 0
            assert metrics["mean_rmse_over_tol"] == 5.0
            assert metrics["composite_catastrophes"] == metrics["nrmse_gt_5_count"] == int(value > 5)


def test_b1_3a_physical_projection_pointwise_nonworsening_and_full_coverage(studies):
    a, _, _ = studies
    assert set(a["pooled"]) == HISTORICAL
    for arm, m in a["pooled"].items():
        assert (m["n_probes"], m["n_rows"], m["scored_fraction"]) == (418, 5227, 1.0)
        scores = [r["arms"][arm] for r in a["probes"]]
        assert all(math.isfinite(s["sse"]) for s in scores)
        assert m["direct_coverage"] == sum(not s["fallback_rows"] for s in scores) / len(scores)
        assert m["fallback_rate"] == pytest.approx(1 - m["direct_coverage"])
        assert m["fallback_row_count"] == sum(len(s["fallback_rows"]) for s in scores)
        if "_always_fallback" in arm:
            assert m["fallback_row_count"] == m["n_rows"] and m["fallback_rate"] == 1.0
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
        values = forecast.values
        local = values["F_always_fallback"]
        consensus = (values["G_always_fallback"] - 0.25 * local) / 0.75
        assert np.allclose(values["G_always_fallback_matched"], 0.75 * local + 0.25 * consensus)
        assert np.array_equal(values["G0"], values["G0_matched_blend"])
        for selective, direct, fallback in (
            ("F1", "F0", "F_always_fallback"),
            ("G1", "G0", "G_always_fallback"),
            ("F1_crossfit", "F0", "F_always_fallback_crossfit"),
            ("G1_crossfit", "G0", "G_always_fallback_crossfit"),
            ("G1_matched_blend", "G0_matched_blend", "G_always_fallback_matched"),
        ):
            rejected = [bool(factors) for factors in forecast.failures[selective]]
            assert np.array_equal(values[selective], np.where(rejected, values[fallback], values[direct]))


def test_b1_3b_cmapss_strict_causal_landmark_and_cohort_isolation(studies):
    _, b, reads = studies
    raw = np.loadtxt(guard.FD003)
    ids = sorted(map(int, raw[raw[:, 1] == 80, 0]), key=lambda u: sha256(str(u).encode()).digest())
    assert (b["landmark"], b["horizon"]) == (80, 20)
    assert b["cohorts"]["dev"] == ids[:50] and b["cohorts"]["confirm"] == ids[50:]
    assert len(set(ids)) == 100 and set(ids[:50]).isdisjoint(ids[50:])
    assert b["sensors"] == ("s2", "s3", "s4", "s7", "s11", "s14", "s15")
    assert b["calibration"]["auxiliary_rank"] == 7
    with pytest.raises(ValueError):
        guard._read_sensor(raw, "s12")
    charged = [(t["unit"], s) for cohort in ("dev", "confirm") for policies in b["results"][cohort].values()
               for metrics in policies.values() for t in metrics["engines"] for s in t["reads"]]
    calibration = [(u, s) for u in ids[:50] for s in b["sensors"]]
    assert Counter(reads) == Counter(calibration + charged)

    # Remove lifetime information and perturb every future confirmation measurement.
    altered = raw[raw[:, 1] <= 100].copy()
    future = (altered[:, 1] > 80) & np.isin(altered[:, 0], ids[50:])
    altered[future, 2:] += 10.0
    with threadpool_limits(1):
        replay = guard.run_prospective(altered)
    for key in ("cohorts", "calibration", "overlap"):
        assert b[key] == replay[key]
    assert b["results"]["dev"] == replay["results"]["dev"]
    for price, policies in b["results"]["confirm"].items():
        assert policies.keys() == POLICIES
        for arm, original in policies.items():
            trial = replay["results"]["confirm"][price][arm]
            assert original["G"] != trial["G"]
            for t, u in zip(original["engines"], trial["engines"], strict=True):
                for key in t.keys() - {"G", "absolute_error"}:
                    assert t[key] == u[key]


def test_b1_3b_report_limits_unseen_claim_to_historical_l2(recording):
    data, _ = recording
    report = guard.render_report(data)
    assert "project-unseen" not in report
    assert "partial prior project-level exposure" not in report
    assert ("### L2-unseen subset (excluded from all historical L2 records; "
            "note all 50 confirmation engines were previously scored in the M2b ledger at c2cecadec) "
            "(13 engines)") in report


def test_b1_3b_historical_overlap_exact_subsets_and_paired_intervals(studies):
    _, b, _ = studies
    seen = set()
    for variant in (0, 1):
        lineage = guard.build_l2_cmapss_fleet_lineage(variant)
        for row_id in lineage.train_source_row_ids | lineage.eval_source_row_ids:
            seen.add(int(row_id.split("_")[1][1:]))
    overlap = b["overlap"]
    assert set(overlap["historical_ids"]) == seen
    assert set(overlap["online_ids"]) <= seen
    assert (overlap["online_overlap_count"], overlap["historical_overlap_count"]) == (29, 37)
    assert sorted(overlap["training_endpoint_units"]) == [6, 25, 95, 97]
    cohorts = b["cohorts"]
    assert cohorts["online_unseen"] == [
        7, 71, 92, 14, 34, 72, 99, 48, 82, 77, 100, 87, 24, 69, 57, 89, 2, 32, 31, 74, 76,
    ]
    assert cohorts["online_unseen"] == [u for u in cohorts["confirm"] if u not in overlap["online_ids"]]
    assert cohorts["project_unseen"] == [u for u in cohorts["confirm"] if u not in seen]
    for cohort in ("confirm", "online_unseen", "project_unseen"):
        n = len(cohorts[cohort])
        assert set(b["results"][cohort]) == set(map(str, guard.TARIFFS))
        for price, policies in b["results"][cohort].items():
            assert policies.keys() == POLICIES
            for arm, m in policies.items():
                full = b["results"]["confirm"][price][arm]["engines"]
                assert m["n_engines"] == n and m["scored_fraction"] == 1.0
                assert m["engines"] == [t for t in full if t["unit"] in cohorts[cohort]]
                assert m["G"] == pytest.approx(np.mean([t["G"] for t in m["engines"]]))
            paired = b["paired"][cohort][price]
            for arm in CONTROLS | {CACHED}:
                result = paired[arm]
                differences = np.array([g["G"] - ref["G"] for g, ref in zip(
                    policies[GRAPH]["engines"], policies[arm]["engines"], strict=True)])
                half = student_t.ppf(0.975, n - 1) * differences.std(ddof=1) / math.sqrt(n)
                assert result["n"] == n
                assert result["mean_difference"] == pytest.approx(differences.mean())
                assert result["ci95"] == pytest.approx((differences.mean() - half, differences.mean() + half))


def test_b1_3b_fixed_controls_cache_parity_and_per_engine_selection(studies):
    _, b, _ = studies
    prices = b["results"]["confirm"]
    assert list(map(float, prices)) == [0.005, 0.015, 0.03, 0.06]
    ranking = b["calibration"]["sensor_ranking"]
    assert set(ranking) == set(b["sensors"]) and ranking[:2] == ["s15", "s14"]
    for price, policies in prices.items():
        assert policies.keys() == POLICIES
        for arm, m in policies.items():
            traces = m["engines"]
            assert [t["unit"] for t in traces] == b["cohorts"]["confirm"]
            assert m["verification_ops"] == sum(sum(t["ops"].values()) for t in traces)
            assert m["total_cost"] == pytest.approx(50 * m["mean_reads"] * float(price))
            assert m["G"] == pytest.approx(-m["rmse_pps_per_psi"]**2 / b["calibration"]["target_variance"]
                                            - m["total_cost"] / 50)
            assert all(math.isfinite(t["prediction"]) for t in traces)
            assert all(len(t["reads"]) == len(set(t["reads"])) for t in traces)
            paths = {tuple(t["reads"]) for t in traces}
            assert m["distinct_sensor_paths"] == len(paths)
            assert m["distinct_first_sensors"] == len({p[0] for p in paths if p})
            assert m["distinct_first_two"] == len({p[:2] for p in paths if len(p) >= 2})
            if arm == "AcquireAll":
                assert all(set(t["reads"]) == set(b["sensors"]) for t in traces)
            elif arm in CONTROLS:
                count = {"Passive": 0, "Fixed_1_Sensor": 1, "Fixed_2_Sensor": 2}[arm]
                assert paths == {tuple(ranking[:count])}

        assert policies[SCAN]["verification_ops"] - policies[CACHED]["verification_ops"] == 50 * 50
        assert policies[CACHED]["verification_ops"] == policies[GRAPH]["verification_ops"]
        for scan, cached, graph in zip(*(policies[a]["engines"] for a in (SCAN, CACHED, GRAPH)), strict=True):
            assert scan["ops"]["archive_rows"] == 50
            assert cached["ops"].get("archive_rows", 0) == graph["ops"].get("archive_rows", 0) == 0
            for key in ("prediction", "reads", "envoi", "fallback", "G"):
                assert scan[key] == cached[key] == graph[key]
    # Different path lengths alone would still permit one fixed sensor ranking.
    assert any(p[GRAPH]["distinct_first_sensors"] >= 2 and p[GRAPH]["distinct_first_two"] >= 2
               for p in prices.values())


def test_b1_3b_optimal_stopping_tariff_monotonicity_and_safe_buys(studies):
    _, b, _ = studies
    prices = b["results"]["confirm"]
    means = [p[GRAPH]["mean_reads"] for p in prices.values()]
    assert all(a >= z for a, z in zip(means, means[1:])) and means[0] > means[-1]
    previous = {}
    bought_while_safe = stopped_immediately = False
    for policies in prices.values():
        m = policies[GRAPH]
        assert m["rescued"] == sum(not t["may_deploy_passive"] and t["may_deploy_after_measurement"]
                                   for t in m["engines"])
        for t in m["engines"]:
            decisions, reads = t["decisions"], t["reads"]
            assert len(reads) == len(t["envoi"]) == len(decisions) - 1
            stopped_immediately |= not reads
            bought_while_safe |= bool(reads and t["may_deploy_passive"])
            allowed = t["may_deploy_after_measurement"] if reads else t["may_deploy_passive"]
            assert t["fallback"] == (not allowed)
            for i, step in enumerate(decisions):
                stop, v1, v2 = step["stop_loss"], step["value_1"], step["value_2"]
                one, two = step["costs_1"], step["costs_2"]
                assert one.keys() == two.keys() == set(b["sensors"]) - set(reads[:i])
                assert v1 == pytest.approx(min([stop, *one.values()]))
                assert v2 == pytest.approx(min([stop, *two.values()]))
                assert 0 <= v2 <= v1 + 1e-12 and v1 <= stop + 1e-12
                assert all(two[s] <= one[s] + 1e-12 for s in one)
                if i == len(reads):
                    assert step["read"] is None and v2 == stop
                else:
                    assert step["may_acquire"] and step["read"] == reads[i]
                    assert two[reads[i]] == v2 < stop
                    assert t["envoi"][i] == pytest.approx(stop - v2)
            # The root state is the same for a given unit at every price.
            root = decisions[0]
            if t["unit"] in previous:
                lower = previous[t["unit"]]
                assert lower["stop_loss"] == root["stop_loss"]
                for key in ("value_1", "value_2"):
                    assert lower[key] <= root[key] + 1e-12
            previous[t["unit"]] = root
    assert bought_while_safe and stopped_immediately


@pytest.fixture(scope="module")
def development():
    raw = np.loadtxt(guard.FD003)
    cohorts, history = guard._landmarks(raw)
    units = cohorts["dev"]
    training = np.array([(*guard._passive(history[u]),
                          *(guard._read_sensor(history[u], s) for s in guard.SENSORS)) for u in units])
    endpoints = guard._responses(raw, units)
    change = np.array([endpoints[u] for u in units]) - training[:, 3]
    return guard._DevArchive(training, change), [history[u] for u in cohorts["confirm"]]


def test_b1_3b_paid_sensor_boundary_and_acquisition_refusal(development):
    dev, histories = development
    request = guard.PublicPredictionRequest("e" * 64, "FD003", guard.PASSIVE,
                                            (guard._passive(histories[0]),), dev.target_sd)
    policy = guard.SensorPolicy(dev, GRAPH, 0.005)
    with pytest.raises(ValueError):
        policy(replace(request, feature_names=guard.PASSIVE + ("s15",),
                       x_rows=(request.x_rows[0] + (1.0,),)))
    permitted = policy(request)
    assert permitted.read is not None and permitted.envoi > 0
    wrong_sensor = next(s for s in guard.SENSORS if s != permitted.read)
    for name in ("s12", wrong_sensor):
        with pytest.raises(ValueError):
            policy(replace(request, feature_names=guard.PASSIVE + (name,),
                           x_rows=(request.x_rows[0] + (1.0,),)))
    with patch.object(guard, "evaluate_prospective_risk_guard", return_value=replace(
            permitted.risk, may_acquire=False)):
        denied = guard.SensorPolicy(dev, GRAPH, 0.005)(request)
    assert denied.read is None and math.isfinite(denied.prediction)


def test_b1_3b_soft_component_conditioning_and_shared_forecasts(development, studies):
    dev, histories = development
    _, b, _ = studies
    assert np.all(np.linalg.eigvalsh(dev.index.joint) > 0)
    assert np.all(np.linalg.cond(dev.index.joint) < 1e3)
    p = guard.P
    covariances = []
    policies = b["results"]["confirm"]["0.015"]
    for i, rows in enumerate(histories):
        x = guard._coordinates(guard._passive(rows))
        z = (x - dev.mean[:p]) / dev.scale[:p]
        state = guard._condition(dev.index, z)
        covariances.append(state.covariance)
        # Both passive-median components contain exactly half the development engines.
        likelihood = np.array([multivariate_normal.pdf(z, mu[:p], cov[:p, :p]) for mu, cov in
                               zip(dev.index.centers, dev.index.joint, strict=True)])
        np.testing.assert_allclose(state.weights, likelihood / likelihood.sum())
        for policy in policies.values():
            trace = policy["engines"][i]
            posterior = state
            for name in trace["reads"]:
                j = guard.SENSORS.index(name)
                value = (guard._read_sensor(rows, name) - dev.mean[p + j]) / dev.scale[p + j]
                density = norm.pdf(value, posterior.means[:, j], np.sqrt(posterior.covariances[:, j, j]))
                expected = density * posterior.weights
                posterior = posterior.update(j, value)
                np.testing.assert_allclose(posterior.weights, expected / expected.sum())
            if not trace["fallback"]:
                assert trace["prediction"] == pytest.approx(-x[3] + dev.offset + dev.target_sd * posterior.mean[-1])
    assert np.ptp(np.array(covariances)[:, :-1, -1], axis=0).max() > 1e-4


def test_b1_3b_two_remaining_sensors_match_scalar_bellman_recursion(development):
    dev, histories = development
    rows, price = histories[0], 0.015
    features = (*guard._passive(rows), *(guard._read_sensor(rows, name) for name in guard.SENSORS[:-2]))
    n = len(features)
    point = (guard._coordinates(features) - dev.mean[:n]) / dev.scale[:n]
    posterior = guard._condition(dev.index, point[:guard.P])
    for j, value in enumerate(point[guard.P:]):
        posterior = posterior.update(j, value)
    nodes, weights = np.polynomial.hermite.hermgauss(5)

    def stop(state, indices, z):
        # Independently evaluate the public guard at each node, including shrinkage.
        support = dev.rows[:, indices]
        mean, var = state.mean[-1], state.covariance[-1, -1]
        snapshot = guard.RiskSnapshot(
            support, z, np.column_stack([np.ones(len(support)), support]), np.r_[1.0, z],
            (mean, mean - math.sqrt(var), mean + math.sqrt(var)), action_scores=((0.0,),),
        )
        risk = guard.evaluate_prospective_risk_guard(snapshot, limits=dev.limits).pre
        weight = float(risk.safe)
        if risk.failed_factors == {"disagreement"}:
            weight = dev.limits.max_disagreement / risk.disagreement
        correction = dev.offset + dev.target_sd * mean
        return var + ((1 - weight) * correction / dev.target_sd)**2

    def buy(state, indices, z, j, next_sensor=None):
        expected = price
        for k, mass in enumerate(state.weights):
            for node, w in zip(nodes, weights, strict=True):
                value = state.means[k, j] + math.sqrt(2 * state.covariances[k, j, j]) * node
                child = state.update(j, value), (*indices, guard.P + j), np.r_[z, value]
                loss = stop(*child)
                if next_sensor is not None:
                    loss = min(loss, buy(*child, next_sensor))
                expected += mass * w * loss / math.sqrt(math.pi)
        return expected

    root = posterior, tuple(range(n)), point
    outside = dev.support(tuple(range(n))).outside(point, dev.limits)
    _, loss = guard._stop_action(dev, *posterior.target_moments(), outside)
    one, two = guard._lookahead(dev, *root, [5, 6], price, Counter())
    assert loss == pytest.approx(stop(*root))
    for j, k in ((5, 6), (6, 5)):
        assert one[guard.SENSORS[j]] == pytest.approx(buy(*root, j))
        assert two[guard.SENSORS[j]] == pytest.approx(buy(*root, j, k))
