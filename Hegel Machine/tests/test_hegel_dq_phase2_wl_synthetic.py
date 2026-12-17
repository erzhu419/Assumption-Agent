"""Pre-release W/L replay. All measurements and CSV streams are generated here."""

import csv
from copy import deepcopy
from fractions import Fraction
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
from scipy.special import logit
from threadpoolctl import threadpool_limits

# Run directly from a clean worktree, including when the venv has no editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from hegel_machine.hegel_dq import phase2_common as common
    from hegel_machine.hegel_dq import phase2_track_l as light
    from hegel_machine.hegel_dq import phase2_track_w as wind
    from hegel_machine.hegel_dq.v2_boundaries import cost_sensitive_panel
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module", autouse=True)
def _one_blas_thread():
    with threadpool_limits(limits=1, user_api="blas"):
        yield


def test_locked_actions_ties_and_unadjudicated_requests():
    assert common.STUDY_SEED == 20261218 and common.MENU_SCALE == 24.0
    p = [0.249, 0.25, 0.5, 0.75, 0.751]
    actions = [common.decide(x) for x in p]
    assert actions == [0, "defer", "defer", "defer", 1]
    assert [common.decide(x, forced=True) for x in p] == [0, 0, 1, 1, 1]
    assert [common.loss(a, 0) for a in actions] == [0, 0.25, 0.25, 0.25, 1]
    assert np.isnan(common.loss(1, np.nan))
    scored = common.score_predictions(p, [1, 0, np.nan, 1, 0])
    assert (scored["n"], scored["adjudicated"], scored["missing"]) == (5, 4, 1)
    assert scored["loss"] == 2.5 / 4
    assert scored["false_positives"] == scored["false_negatives"] == 1
    assert scored["brier"] == pytest.approx((0.751**2 + 0.25**2) / 2)
    assert scored["calibration_curve"] and scored["risk_coverage"]


def test_training_only_scale_constant_drop_and_setting_weights():
    x = np.array([[0, 4], [1, 4], [2, 4]])
    transform = common.Standardizer.fit(x)
    np.testing.assert_allclose(transform.mean, [1, 4])
    np.testing.assert_allclose(transform.scale, [np.sqrt(2 / 3), 1])
    np.testing.assert_allclose(transform.transform([[3, 100]]), [[np.sqrt(6)]])
    weights = common.equal_setting_weights([(2, 5)] * 4 + [(1, 3)] + [(2, 1)] * 2)
    np.testing.assert_allclose(np.asarray(weights) / weights[4], [0.25] * 4 + [1, 0.5, 0.5])


@pytest.mark.parametrize("model", ["binary", "multinomial", "linear"])
def test_mean_loss_and_unpenalized_intercept_by_stationarity(model):
    # Recover coefficients from predictions instead of relying on solver internals.
    x = np.array([[-3, 1], [-2, 2], [-1, 3], [0, 0], [1, 2], [2, 1], [3, 0]], dtype=float)
    y = np.array([2, 0, 1, 0, 2, 1, 1])
    w = np.array([2, 1, 1, 4, 3, 2, 1], dtype=float)
    if model == "binary":
        y = (y == 1).astype(int)
        fitted = common.fit_ridge_logistic(x, y, weights=w)
        p = fitted.predict(x)
        scores = logit(p)
        residuals = p - y
    elif model == "multinomial":
        fitted = common.fit_multinomial_logistic(x, y, weights=w)
        p = fitted.predict(x)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        scores = np.log(p) - np.log(p).mean(axis=1, keepdims=True)
        residuals = p - np.eye(3)[y]
    else:
        fitted = common.fit_ridge_linear(x, y, weights=w)
        p = scores = fitted.predict(x)
        residuals = 2 * (p - y)
    assert fitted.report["converged"] and not fitted.report["fallback"]
    assert p.dtype == np.float64
    z = fitted.standardizer.transform(x)
    design = np.column_stack([np.ones(len(z)), z])
    beta = np.linalg.lstsq(design, scores, rcond=None)[0]
    np.testing.assert_allclose(design @ beta, scores, atol=1e-10)
    beta[0] = 0  # intercept excluded from the ridge term
    gradient = (design.T * (w / w.sum())) @ residuals + 1e-3 * beta
    np.testing.assert_allclose(gradient, 0, atol=2e-7)


def test_single_class_smoothing_and_missing_required_feature():
    x = np.arange(6).reshape(3, 2)
    for y, expected in [([1] * 3, 4 / 5), ([0] * 3, 1 / 5)]:
        fitted = common.fit_ridge_logistic(x, y)
        np.testing.assert_allclose(fitted.predict(x), expected)
        assert fitted.predict([[1, np.nan]])[0] == 0.5
        multiclass = common.fit_multinomial_logistic(x, y)
        np.testing.assert_allclose(multiclass.predict(x)[:, 1], expected)


def test_intercept_only_fit_uses_equal_total_setting_weight():
    # One configuration is replicated seven times. There is no signal after
    # dropping constants, so a weighted fit must give both classes equal mass.
    x = np.full((8, 3), 0.1)
    y = [0] * 7 + [1]
    weights = common.equal_setting_weights(y)
    fitted = common.fit_ridge_logistic(x, y, weights)
    assert fitted.report["dropped"] == 3
    assert fitted.report["converged"]
    np.testing.assert_allclose(fitted.predict(x), 0.5)


def test_worst_case_keeps_paired_targets_and_fees():
    bounds = common.worst_case_paired_bounds(
        [0.25, np.nan, np.nan],
        [False, True, True],
        [0, -1.125, -0.375],
        [0, 0.875, 0.625],
    )
    assert bounds["missing"] == 2 and bounds["inconclusive"]
    assert bounds["lower"] == pytest.approx(-1.25 / 3)
    assert bounds["upper"] == pytest.approx(1.75 / 3)


def test_equal_setting_risk_and_calibration_including_confidence_ties():
    rows = [
        dict(
            setting=s, session=0, targets=[s], actions={"pooled": 0}, probabilities={"pooled": 0.1}
        )
        for s in [0] * 9 + [1]
    ]
    scores = light._summary(rows, lambda rs: light._warning_scores(rs, "pooled"))
    assert scores["error"] == scores["forced_error"] == Fraction(1, 2)
    assert scores["calibration_curve"][0]["rate"] == Fraction(1, 2)
    assert all(p["risk"] == Fraction(1, 2) for p in scores["risk_coverage"])


def test_bootstrap_exact_zero_with_uneven_counts_and_tiny_positive_offset():
    # Every physical session has the same three settings, with paired contrasts
    # (1/3, -1/2, 1/6). The change in the second column is much less than a float ulp.
    rows = []
    delta = Fraction(1, 10**22)
    for session in range(20):
        for s, n in enumerate((3, 2, 6)):
            for i in range(n):
                value = Fraction((1, -1, 1)[s] if not i else 0)
                rows.append((session, s, [value, value + delta]))
    sessions, settings, values = zip(*rows)
    result = common.stratified_paired_cluster_bootstrap(
        values, sessions, ["L"] * len(rows), settings, independent=True
    )
    assert result["lower_exact"] == result["upper_exact"] == [Fraction(), delta]


def test_bootstrap_keeps_shared_sessions_whole_and_reweights_families():
    # A shared session's two opposite contrasts cancel only when resampled together.
    sessions = list(range(20)) * 2
    families = ["load"] * 20 + ["osr"] * 20
    values = np.r_[np.arange(20), -np.arange(20)]
    paired = np.column_stack([values, values + 2])
    args = (paired, sessions, families, families)
    bootstrap = common.stratified_paired_cluster_bootstrap
    assert bootstrap(*args)["status"] == "withheld"
    report = bootstrap(*args, independent=True)
    assert report["status"] == "ok"
    assert report["draws"] == 10_000 and report["failures"] == 0
    np.testing.assert_allclose(report["lower"], [0, 2])
    np.testing.assert_allclose(report["upper"], [0, 2])


@pytest.mark.parametrize("a, b", [(9, 10), (16, 4), (20, 20)])
def test_bootstrap_withholds_for_clusters_or_missing_setting(a, b):
    families = ["load"] * a + ["osr"] * b
    settings = ["rare"] + families[1:]
    report = common.stratified_paired_cluster_bootstrap(
        np.arange(a + b),
        list(range(a + b)),
        families,
        settings,
        independent=True,
    )
    assert report["status"] == "withheld"
    if a == b == 20:
        assert report["failures"] > 100


def test_independent_enumeration_prices_and_explicit_tie():
    # One of three routes must be ignored even if the shared option is purchased.
    skip = [(1, 0), (0, 4), (1, 2)]
    via = [(1, 2), (1, 1), (0, Fraction(3, 2))]
    tie = Fraction(7, 2)
    for price in [0.5, 1, 2, tie, 4, 8, 16]:
        oracle = common.enumerate_two_routes(skip, via, price)
        plan = cost_sensitive_panel(skip, via, price)
        assert oracle["buy"] == plan.buy_reference == (price < tie)
        assert oracle["use_via"] == plan.use_reference == (False, price < tie, price < tie)
        assert oracle["objective"] == plan.objective == min(8, 4.5 + price)
    assert not common.enumerate_two_routes(0.75, 0.625, 0.125)["buy"]


def test_nonconvergence_is_recorded_and_smoothed(monkeypatch):
    def unsuccessful(*args, **kwargs):
        result = minimize(*args, **kwargs)
        result.success = False
        result.message = "synthetic nonconvergence"
        return result

    minimize = common.minimize
    monkeypatch.setattr(common, "minimize", unsuccessful)
    x = np.arange(6).reshape(3, 2)
    model = common.fit_ridge_logistic(x, [1, 1, 0])
    assert model.report["fallback"] and not model.report["converged"]
    np.testing.assert_allclose(model.predict(x), 3 / 5)


def test_hash_ledger_freezes_every_channel_and_detects_tampering():
    ledger = common.CommitmentLedger()
    posterior = [0.2, 0.8]
    first = ledger.append(1, 0.8, posterior, 0.2, True, "four", 4, ["skip", "query"])
    posterior[0] = 0.4
    ledger.append("defer", 0.5, [], None, False, "expired", 0, "skip")
    entries = ledger.entries
    assert entries[0]["explanation_dist"][0] == 0.2
    assert entries[1]["previous"] == first
    assert len(bytes.fromhex(ledger.head)) == 32 and ledger.verify()
    for field in (
        "action",
        "p",
        "explanation_dist",
        "predicted_future_benefit",
        "diagnostic_request",
        "scope",
        "expiry",
        "decision_fn_id",
    ):
        corrupted = deepcopy(entries)
        corrupted[0][field] = None
        assert not common.CommitmentLedger.verify_entries(corrupted, ledger.head)
    assert not common.CommitmentLedger.verify_entries(entries[:-1], ledger.head)


def _csv_directory(monkeypatch, files):
    """Expose synthetic CSV text via Path only, without reading or creating files."""
    directory = Path("/synthetic-phase2")
    streams = {}
    for name, rows in files.items():
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        streams[directory / name] = stream.getvalue()

    def glob(root, pattern):
        assert root == directory and pattern == "*.csv"
        return iter(streams)

    def open_csv(path, **kwargs):
        return StringIO(streams[path])

    monkeypatch.setattr(Path, "glob", glob)
    monkeypatch.setattr(Path, "open", open_csv)
    return directory


def test_bootstrap_averages_settings_then_families_equally():
    # Uneven within-session repeat counts cannot increase a setting's weight.
    rows = [(s, "load", "low", 0) for s in range(10)] * 4
    rows += [(s, "load", "high", 1) for s in range(10)]
    rows += [(s, "osr", "coarse", 1) for s in range(10, 20)]
    sessions, families, settings, contrasts = zip(*rows)
    result = common.stratified_paired_cluster_bootstrap(
        contrasts, sessions, families, settings, independent=True
    )
    assert result["status"] == "ok" and result["lower"] == result["upper"] == 0.75


def _wind_experiments(groups=80):
    # Opposite responses at the two loads. Pilot pressure identifies the family
    # and RPM separates the two physical responses.
    settings = [(0.25, 4), (0.75, 4), (0.5, 2), (0.5, 8), (0.5, 4), (0.75, 8)]
    experiments = []
    for i, (load, osr) in enumerate(settings):
        impulses = []
        for g in range(groups):
            for j in range(5):
                sign = (-1) ** (g + j)
                curve = np.zeros(50)
                curve[:16] = -3 if i < 2 else 3
                if j == 0:
                    curve[16:26] = sign
                else:
                    curve[26:46] = -sign if i == 0 else sign
                if i in (2, 3):
                    curve[46:] = np.array([0, 1, 0, -1]) * sign / osr
                rpm = np.full(50, 1000.0)
                rpm[8 * i : 8 * i + 8] += 100
                impulses.append(
                    dict(
                        hatch=45 if sign > 0 else 0,
                        pressure_downwind=curve + 100,
                        pressure_ambient=np.full(50, 100.0),
                        rpm_out=rpm,
                        group_id=g,
                    )
                )
        experiments.append(
            dict(
                experiment_id=f"e{i}",
                session_id=f"s{i}",
                filename=f"{i}.csv",
                load_out=load,
                osr_downwind=osr,
                impulses=impulses,
            )
        )
    return experiments


@pytest.fixture(scope="module")
def wind_report():
    return wind.run_track_w(_wind_experiments())


def test_w_group_before_missingness_and_log_tails():
    experiments = _wind_experiments(7)
    for exp in experiments:
        impulses = exp["impulses"]
        impulses[2]["pressure_downwind"][0] = np.nan
        impulses.append(impulses[0].copy())
        impulses.append(
            {
                key: value[:49] if isinstance(value, np.ndarray) else value
                for key, value in impulses[0].items()
            }
        )
    report = wind.run_track_w(experiments)
    partition = report["partition"]
    assert [partition[key] for key in ("fit", "cal", "test")] == [18, 12, 12]
    assert partition["incomplete"] == partition["tails"] == 6
    assert not report["support"]["adequate"]


def test_w_exact_zero_gamma_cannot_pass():
    settings = [(0.3, 4), (0.7, 4), (0.5, 2), (0.5, 8)]
    campaigns = []
    targets = (0, 1, 0, 1)
    impulses = tuple(dict(hatch=45 * y) for y in (1, *targets))
    for i, count in enumerate((20, 21, 20, 20)):
        for j in range(count):
            buy = (i == 0 and j < 10) or i == 1
            # Five gains of 1/4 and five of 1/2, followed by zero gains.
            deferrals = 1 + int(j >= 5) if i == 0 and buy else 0
            predictions = []
            for lag, y in enumerate(targets):
                skip = 0.5 if lag < deferrals else y
                p = dict(
                    never=skip,
                    always=y,
                    adaptive_predictive=y if buy else skip,
                    sham=1 - y,
                    expired=skip,
                    direct_discriminative=y,
                )
                predictions.append((p, dict(never=0, always=0)))
            group = wind._Group(i, settings[i], i, impulses)
            out = dict(
                pilot_p=0.8 if i == 1 else 1,
                pilot_action=1,
                w0=None,
                w1=None,
                forecast=None,
                predicted_benefit=None,
                buy=buy,
                outputs=predictions,
                prefix_invariant=True,
                expired_citations=0,
                fees=dict(
                    never=False,
                    always=True,
                    adaptive_predictive=buy,
                    sham=True,
                    expired=True,
                    direct_discriminative=True,
                ),
            )
            campaigns.append(wind._score(group, settings, out))
    report = wind._report(campaigns, SimpleNamespace(median=None), False)
    assert report["buys"] == 31 and report["support"]["adequate"]
    # The 21-pilot setting has the same weight as each 20-pilot setting.
    assert report["pilot"]["brier"] == pytest.approx(0.2**2 / 4)
    assert report["pilot"]["calibration_curve"][0]["mass"] == Fraction(1, 4)
    assert report["gamma"] == report["bounds"]["never"]["lower"] == 0
    assert report["initially_correct_bounds"]["never"]["lower"] == 0
    assert {k for k, v in report["passes"].items() if not v} == {"static", "initially_correct"}
    assert report["passed"] is False


def test_w_tied_neighbors_keep_first_50_in_calibration_order_and_exclude_omitted_pilot():
    rows = [
        dict(
            x0=np.array([0]),
            D=gain,
            changes=int(gain),
            family="load",
            setting=(0.3, 4),
            branches={"never": {"loss": gain}, "always": {"loss": 0}},
        )
        for gain in [0] * 50 + [1] * 50
    ]
    scaler = common.Standardizer.fit([[0], [1]])
    library = wind._Calibration(rows, scaler)
    forecast = library.forecast(np.array([0]))
    assert forecast.benefit == forecast.changes == 0 and not forecast.buy
    assert library._nearest(library.pilots[0], omit=0).benefit == Fraction(1, 50)
    assert library._nearest(library.pilots[0], omit=50).benefit == 0
    reverse = wind._Calibration(rows[::-1], scaler)
    forecast = reverse.forecast(np.array([0]))
    assert forecast.benefit == forecast.changes == 1 and forecast.buy
    assert reverse._nearest(reverse.pilots[0], omit=0).benefit == Fraction(49, 50)


def test_w_missing_rpm_retains_fee_and_session_break_resets_reuse():
    experiments = _wind_experiments(8)
    # Two test blocks. Lose the first RPM trace at one setting and change
    # sessions between blocks at another, keeping the last session unchanged.
    experiments[0]["impulses"][-10]["rpm_out"][0] = np.nan
    for impulse in experiments[1]["impulses"][-5:]:
        impulse["session_id"] = "other"
    report = wind.run_track_w(experiments)
    rows = report["campaigns"]
    ledger = report["ledger"].entries
    scopes = [
        event["scope"]
        for event in ledger
        if isinstance(event["scope"], dict) and event["scope"].get("lag") == 1
        and "session_epoch" in event["scope"]
    ]
    assert scopes[0]["session_trace_index"] is None
    assert scopes[1]["session_trace_index"] == scopes[0]["session_epoch"] + 7
    assert scopes[2]["session_epoch"] != scopes[3]["session_epoch"]
    assert scopes[4]["session_trace_index"] == scopes[5]["session_trace_index"]
    failed = rows[0]["branches"]["always"]
    assert failed["probabilities"] == [0.5] * 4
    assert failed["actions"] == ["defer"] * 4 and failed["J"] == 1.125
    for name in ("continuous_session", "cumulative_updating_session"):
        assert [r["branches"][name]["fee"] for r in rows[:6]] == [0.125, 0, 0.125, 0.125, 0.125, 0]
        assert rows[0]["branches"][name]["J"] == 1.125
    assert rows[1]["branches"]["continuous_session"]["probabilities"] == (
        rows[1]["branches"]["always"]["probabilities"]
    )


def test_w_locked_arms_families_and_primary_endpoint(wind_report):
    report = wind_report
    assert report["enumeration_match"] and report["prefix_invariant"]
    assert {
        "always",
        "never",
        "calibration_selected_static",
        "fixed_horizon",
        "adaptive_predictive",
        "repeated_updating",
        "direct_discriminative",
        "pooled",
        "leave_one_setting_out_pooled",
        "continuous_session",
        "cumulative_updating_session",
        "unpriced_full_disclosure_ceiling",
    } <= set(report["policies"])
    rows = report["campaigns"]
    assert len(rows) == 120
    assert {r["family"] for r in rows} == {"load", "osr", "mixed", "null"}
    primary = [r for r in rows if r["family"] in ("load", "osr")]
    assert sum(r["buy"] for r in primary) == 40
    assert all(r["stratum"] == "correct" for r in primary)
    # Each physical neighborhood contains 40 load blocks (4 changed actions,
    # one unit saved per block) and 10 controls; OSR neighborhoods contain none.
    for r in primary:
        assert r["predicted_benefit"] == (0.8 if r["family"] == "load" else 0)
        assert r["predicted_changes"] == (3.2 if r["family"] == "load" else 0)
    for r in rows:
        assert r["buy"] == (r["predicted_benefit"] > 0.125)
        b = r["branches"]
        assert r["D"] == b["never"]["loss"] - b["always"]["loss"]
        assert b["always"]["J"] == b["always"]["loss"] + 0.125
        assert b["always"]["fee"] == b["direct_discriminative"]["fee"] == 0.125
        chosen = b["always" if r["buy"] else "never"]
        assert b["adaptive_predictive"]["actions"] == chosen["actions"]
        assert b["adaptive_predictive"]["J"] == chosen["J"]
        assert r["sham_setting"] != r["setting"]
    # Balanced primary settings permit a direct recomputation with no null/mixed rows.
    gain = min(
        np.mean(
            [
                r["branches"][static]["J"] - r["branches"]["adaptive_predictive"]["J"]
                for r in primary
            ]
        )
        for static in ("always", "never")
    )
    assert report["gamma"] == pytest.approx(gain)
    assert gain == 0.0625
    assert report["passed"] and all(report["passes"].values())
    assert report["by_pilot"]["correct"]["gamma"] == pytest.approx(gain)
    assert report["bootstrap"]["status"] == "withheld"
    pivotality = report["pivotality"]
    assert pivotality["median"] == 0
    assert pivotality["high"]["D"] == 1 and pivotality["low"]["D"] == 0
    assert report["support"]["adequate"]
    assert report["mechanism"]["improved_explanation"]
    assert report["mechanism"]["always"]["hatch_mae"] < report["mechanism"]["never"]["hatch_mae"]
    assert np.mean([r["D"] for r in primary if r["family"] == "load"]) > np.mean(
        [r["D"] for r in primary if r["family"] == "osr"]
    )
    assert report["ledger"].verify()


def test_w_expiry_sham_and_once_per_session(wind_report):
    expiry = wind_report["expiry"]
    assert expiry["valid"] and expiry["citations"] == 0 and expiry["net_gain"] == -0.125
    rows = wind_report["campaigns"]
    assert all(
        r["branches"]["expired"]["actions"] == r["branches"]["never"]["actions"] for r in rows
    )
    assert sum(r["branches"]["sham"]["loss"] for r in rows) > sum(
        r["branches"]["always"]["loss"] for r in rows
    )
    for setting in wind_report["by_setting"]:
        matching = [r for r in rows if r["setting"] == setting]
        alternatives = sorted(set(wind_report["by_setting"]) - {setting})
        assert [r["sham_setting"] for r in matching] == [
            alternatives[i % len(alternatives)] for i in range(len(matching))
        ]
        session = [r["branches"] for r in matching]
        for arm in ["continuous_session", "cumulative_updating_session"]:
            assert [b[arm]["fee"] for b in session] == [0.125] + [0.0] * 19


def test_w_hidden_hatch_permutation_and_opaque_identifiers(wind_report):
    experiments = _wind_experiments()
    for i, exp in enumerate(experiments):
        exp["filename"] = f"{5-i}.csv"
        for index, impulse in enumerate(exp["impulses"]):
            impulse["group_id"] = (index // 5 * 13 + 3) % 80
            if index >= 60 * 5:
                impulse["hatch"] = 45 - impulse["hatch"]
    replay = wind.run_track_w(experiments)
    assert replay["ledger"].head == wind_report["ledger"].head
    assert replay["ledger"].verify()
    for original, altered in zip(wind_report["campaigns"], replay["campaigns"], strict=True):
        assert original["buy"] == altered["buy"]
        assert original["pilot_p"] == altered["pilot_p"]
        for name, branch in original["branches"].items():
            assert branch["probabilities"] == altered["branches"][name]["probabilities"]
    assert replay["gamma"] != wind_report["gamma"]
    assert replay["by_pilot"]["incorrect"]["n"] == 80
    assert not replay["passes"]["initially_correct"] and not replay["passed"]


def test_w_missing_target_bounds_and_no_future_pressure_leakage(wind_report):
    experiments = _wind_experiments()
    experiments[0]["impulses"][-2]["hatch"] = np.nan
    experiments[0]["impulses"][-1]["pressure_downwind"][17] = np.nan
    replay = wind.run_track_w(experiments)
    bounds = replay["bounds"]["never"]
    assert bounds["missing"] == 1 and bounds["lower"] < bounds["upper"]
    for original, altered in zip(wind_report["campaigns"], replay["campaigns"], strict=True):
        assert original["buy"] == altered["buy"]
        assert original["pilot_p"] == altered["pilot_p"]
        assert original["predicted_benefit"] == altered["predicted_benefit"]
        for name in ("always", "never", "direct_discriminative"):
            old = original["branches"][name]
            new = altered["branches"][name]
            assert old["probabilities"][:3] == new["probabilities"][:3]
    last = [r for r in replay["campaigns"] if r["setting"] == (0.25, 4)][-1]
    query = last["branches"]["always"]
    assert query["fee"] == 0.125
    assert query["actions"][-1] == "defer" and query["probabilities"][-1] == 0.5


def test_w_explicit_invalidation_on_intake_change():
    records = [
        dict(load_in=u, pressure_downwind=pressure)
        for u, pressure in [(0, 0), (0, 0), (1, 0), (1, 10), (1, 10), (0, 0)]
    ]
    result = wind.run_ancillary_wt_changepoints(records)
    assert result["cross_boundary_citations"] == 0
    assert len(result["receipts"]) == 2
    assert result["detection_delays"][0] == 1
    shifted = wind.run_ancillary_wt_changepoints(
        [dict(r, load_in=i % 2) for i, r in enumerate(records)]
    )
    assert shifted["pressure_alerts"] == result["pressure_alerts"]
    assert not wind.run_ancillary_wt_changepoints(records[:2])["passed"]


def test_w_csv_loader_custodian_boundaries_and_filename_order(monkeypatch):
    rows = [
        dict(
            experiment_id="b",
            session_id="u",
            impulse_id=0,
            sample_index=j,
            load_out=0.5,
            osr_downwind=4,
            hatch=22.5,
            pressure_downwind=j,
            pressure_ambient=0,
            rpm_out=1234,
        )
        for j in range(50)
    ]
    other = [dict(r, experiment_id="a", session_id="v", pressure_ambient=1) for r in rows]
    first = _csv_directory(monkeypatch, {"1.csv": rows, "2.csv": other})
    result = wind.load_wind_tunnel_impulse_records(first)
    assert result["status"] == "ok"
    assert result["experiments"][0]["impulses"][0]["pressure_downwind"] == list(range(50))
    second = _csv_directory(monkeypatch, {"1.csv": other, "2.csv": rows})
    assert result == wind.load_wind_tunnel_impulse_records(second)
    # Neither a command, a pilot RPM trace nor a later pressure can resolve a tie.
    tied = [dict(r, experiment_id="a", session_id="v") for r in rows]
    for changed in (
        [dict(r, hatch=0) for r in tied],
        [dict(r, rpm_out=999) for r in tied],
        tied + [dict(r, impulse_id=1, pressure_downwind=100) for r in tied],
    ):
        files = _csv_directory(monkeypatch, {"1.csv": rows, "other.csv": changed})
        assert "order ambiguous" in wind.load_wind_tunnel_impulse_records(files)["reason"]
    duplicate = [dict(r, experiment_id="different", session_id="renamed") for r in rows]
    files = _csv_directory(monkeypatch, {"1.csv": rows, "other.csv": duplicate})
    assert "Duplicate impulse" in wind.load_wind_tunnel_impulse_records(files)["reason"]
    timed = [dict(r, time=j) for j, r in enumerate(rows)]
    for overlap, reason in (
        ([dict(r, time=j, session_id="u") for j, r in enumerate(other)], "Overlapping timestamps"),
        (
            [dict(r, time=j, rpm_out=999 if j else 1234) for j, r in enumerate(duplicate)],
            "Duplicate wind",
        ),
    ):
        files = _csv_directory(monkeypatch, {"1.csv": timed, "other.csv": overlap})
        assert reason in wind.load_wind_tunnel_impulse_records(files)["reason"]
    no_boundary = [{k: v for k, v in r.items() if k != "impulse_id"} for r in rows]
    for invalid in (no_boundary, rows[1:], [*rows[:-1], dict(rows[-1], hatch=10)]):
        directory = _csv_directory(monkeypatch, {"bad.csv": invalid})
        assert wind.load_wind_tunnel_impulse_records(directory)["status"] == "unsupported"


def test_w_timestamped_experiments_keep_intervening_setting_even_if_unscored():
    # Input experiment order A, A, B. Even a one-impulse B tail invalidates A.
    source = _wind_experiments(4)
    experiments = []
    for name, i, start, n in [("first", 0, 0, 20), ("last", 0, 30, 20), ("middle", 1, 20, 1)]:
        impulses = [
            dict(row, start_timestamp=start + j, end_timestamp=start + j + 0.5)
            for j, row in enumerate(source[i]["impulses"][:n])
        ]
        experiments.append(dict(source[i], session_id="S", experiment_id=name, impulses=impulses))
    split, audit = wind._partition(experiments)
    assert [row["experiment_id"] for row in audit["experiments"]] == ["first", "middle", "last"]
    left, right = split["test"]
    assert left.session == right.session and left.setting == right.setting
    assert left.epoch != right.epoch


def _light_dwells(step=3):
    rows = []
    # On the dimmer detectors an intercept shift contaminates slope-only inversion.
    for i, (slope, intercept) in enumerate([(1, 0), (0.25, 25), (0.2, 28)], start=1):
        for red in range(0, 256, step):
            rows.append(
                dict(
                    session=f"run{i}",
                    photodiode_size=i,
                    integration_time=1,
                    red=red,
                    blue=0,
                    green=0,
                    ir_1=intercept + slope * red,
                    current=red / 255,
                )
            )
    return rows


def test_l1_common_command_ranks_repeats_medians_and_saturation():
    dwells = _light_dwells()
    rows = [dict(r, reference_voltage=1, osr=4) for r in dwells]
    for discarded in dwells:
        rows.append(dict(discarded, reference_voltage=2, osr=1, ir_1=10000))
    # Red 9 is a held-out command. Separate repeats must not merge with this dwell.
    rows[3:4] = [dict(rows[3], ir_1=value, saturated=(value == 15)) for value in (15, 7, 9)]
    rows.append(dict(rows[3], ir_1=10, saturated=False))
    report = light.run_track_l1(rows)
    assert report["reference_pair"] == (1, 4)
    assert report["partitions"] == {
        red: ("fit", "cal", "fit", "test", "test")[i % 5] for i, red in enumerate(range(0, 256, 3))
    }
    assert report["split_counts"] == dict(fit=105, cal=51, test=103)
    same = [r for r in report["rows"] if r["setting"] == (1, 1) and r["red"] == 9]
    assert [r["ir_1"] for r in same] == [9, 10]
    assert same[0]["saturated"] and same[0]["actions"]["guarded_gain"] == "defer"
    assert report["saturation_frequency"] == pytest.approx(1 / (len(dwells) + 1))


def test_l1_gain_only_concealment_warning_and_guarded_comparison():
    report = light.run_track_l1(_light_dwells())
    metrics = report["metrics"]
    assert {
        "raw",
        "gain",
        "affine",
        "guarded_gain",
        "setting_logistic",
        "current_augmented",
        "pooled",
    } <= set(metrics)
    count = high = 0
    for row in report["rows"]:
        actions = row["actions"]
        expected = row["red"] < 128 and actions["raw"] == 0 and actions["gain"] == 1
        assert row["concealment"] == expected
        assert row["warning"] == (
            actions["gain"] == 1 and row["probabilities"]["setting_logistic"] <= 0.75
        )
        count += expected
        high += row["red"] >= 128 and actions["gain"] == 1
    assert report["concealments"] == count >= 5
    assert report["high_accepts"] == high >= 5
    assert report["sensitivity"] >= 0.80 and report["false_warning_rate"] <= 0.20
    assert metrics["current_augmented"]["loss"] < metrics["guarded_gain"]["loss"]
    assert metrics["current_augmented"]["coverage"] >= metrics["guarded_gain"]["coverage"] - 0.02
    assert metrics["affine"]["error"] < metrics["gain"]["error"]
    assert report["ledger"].verify() and report["passed"]


def test_l1_warning_blind_to_current_and_score_labels():
    records = _light_dwells()
    nominal = light.run_track_l1(records)
    for r in records:
        if nominal["partitions"][r["red"]] == "test":
            r["current"] = 1 - r["current"]
    changed = light.run_track_l1(records)
    assert [r["warning"] for r in changed["rows"]] == [r["warning"] for r in nominal["rows"]]
    assert (
        changed["metrics"]["current_augmented"]["loss"]
        > nominal["metrics"]["current_augmented"]["loss"]
    )
    for r in records:
        if r["red"] == 9:
            r["adjudicated"] = False
    masked = light.run_track_l1(records)
    assert masked["ledger"].head == changed["ledger"].head
    assert masked["metrics"]["setting_logistic"]["missing"] == 3


def test_l1_declines_without_crossed_support_or_independent_current():
    rows = _light_dwells()
    assert light.run_track_l1(rows[:86])["status"] == "unsupported"
    assert light.run_track_l1([dict(r, current=np.nan) for r in rows])["status"] == "unsupported"


def test_l1_zero_slope_deferral_and_upper_empirical_guard():
    rows = _light_dwells()
    for r in rows:
        if r["photodiode_size"] == 3:
            r["ir_1"] = 0
    report = light.run_track_l1(rows)
    assert report["gain"][(3, 1)][1] == 0
    assert all(r["actions"]["gain"] == "defer" for r in report["rows"] if r["setting"] == (3, 1))
    errors = []
    for r in rows:
        if report["partitions"][r["red"]] == "cal" and r["photodiode_size"] != 3:
            intercept, slope = report["gain"][(r["photodiode_size"], 1)]
            estimate = np.clip((r["ir_1"] - intercept) / slope, 0, 255)
            errors.append(abs(estimate - r["red"]))
    assert report["guard_radius"] == sorted(errors)[int(np.ceil(0.95 * (len(errors) - 1)))]


def test_l1_all_low_commands_defer_with_no_evaluated_negative_support():
    rows = _light_dwells()
    for row in rows:
        if row["red"] < 128 and (row["red"] // 3) % 5 in (3, 4):
            row["ir_1"] = np.nan
    result = light.run_track_l1(rows)
    assert result["true_low"] == 48 and result["evaluated_low"] == 0
    assert result["high_accepts"] == 54
    assert result["status"] == "insufficient_support"
    assert result["occurrence_falsified"] is False


@pytest.mark.parametrize(
    "settings,correct,sufficient",
    [
        ([1, 2, 1, 2, 1], 0, False),
        ([1, 2, 1, 2, 1], 4, False),
        ([1, 1, 1, 1, 1], 5, False),
        ([1, 2, 1, 2, 1], 5, True),
    ],
)
def test_l1_occurrence_requires_five_raw_correct_low_opportunities_across_settings(
    settings, correct, sufficient
):
    rows = [dict(r, ir_1=r["red"]) for r in _light_dwells()]
    for row in rows:
        if row["red"] < 128 and (row["red"] // 3) % 5 in (3, 4):
            row["ir_1"] = np.nan
    # Five separately adjudicated repeats of the same held-out low command.
    for index, setting in enumerate(settings):
        rows.append(
            dict(
                rows[3],
                session=f"repeat{index}",
                photodiode_size=setting,
                ir_1=9 if index < correct else 200,
            )
        )
    result = light.run_track_l1(rows)
    assert result["evaluated_low"] == 5 and result["raw_correct_low"] == correct
    assert not result["concealments"] and result["high_accepts"] >= 5
    assert result["status"] == ("ok" if sufficient else "insufficient_support")
    assert result["negative_support"] is result["occurrence_falsified"] is sufficient


@pytest.mark.parametrize(
    "key,value",
    [
        ("photodiode_size", -1),
        ("integration_time", -1),
        ("osr", 0),
        ("osr", -1),
        ("osr_current", 0),
        ("osr_current", -1),
    ],
)
def test_l_rejects_negative_registers_and_nonpositive_osr(key, value):
    rows = _light_dwells()
    rows[0][key] = value
    for track in (light.run_track_l1, light.run_track_l2):
        result = track(rows)
        assert result["status"] == "unsupported"
        assert result["reason"] == (
            "photodiode size and integration time must be nonnegative, and OSR must be positive"
        )


def test_l1_zero_concealments_with_adequate_negative_support_falsifies_occurrence():
    rows = [dict(r, ir_1=r["red"]) for r in _light_dwells()]
    result = light.run_track_l1(rows)
    assert result["high_accepts"] >= 5 and not result["concealments"]
    assert result["occurrence_falsified"] and not result["passed"]


@pytest.fixture(scope="module")
def light_grid():
    return light.run_track_l2(_light_dwells())


def test_l2_all_tariffs_with_complete_panels_and_exact_accounting(light_grid):
    cells = light_grid["cells"]
    assert len(cells) == 24
    assert {(cell["K"], cell["rho"]) for cell in cells} == {
        (k, rho) for k in (1, 2, 4, 8) for rho in (0.5, 1, 2, 4, 8, 16)
    }
    assert (light_grid["focal"]["K"], light_grid["focal"]["rho"]) == (4, 2)
    assert light_grid["ledger"].verify()
    for cell in cells:
        k, rho = cell["K"], cell["rho"]
        assert cell["enumeration_match"] and cell["joint_supported"]
        assert len(cell["panels"]) == 3 * (34 // k)
        assert {
            "adaptive",
            "pooled",
            "always",
            "never",
            "calibration_optimized_fixed",
            "myopic_with_free_reuse",
            "empirical_whole_panel_joint_selector",
            "enumerated_best_fixed_local_masks",
            "full_session_cache",
        } <= set(cell["metrics"])
        for panel in cell["panels"]:
            assert panel["buy"] == (panel["S_hat"] > rho)
            choices = panel["choices"]
            always, never = choices["always"], choices["never"]
            assert always["buy"] and not never["buy"]
            assert choices["adaptive"]["actions"] == (always if panel["buy"] else never)["actions"]
            masks = cell["fixed_masks"]
            shared = masks[True][0] + rho < masks[False][0]
            fixed = choices["enumerated_best_fixed_local_masks"]
            assert fixed["buy"] == shared
            assert tuple(route & 1 for route in fixed["routes"]) == masks[shared][1]
            assert choices["calibration_optimized_fixed"]["buy"] == (cell["fixed_estimate"] > rho)
            assert choices["myopic_with_free_reuse"]["buy"] == (max(panel["signed_savings"]) > rho)
            assert choices["matched_numerical_selector"] == choices["adaptive"]
            assert choices["pooled"]["routes"] == (0,) * k
            expected = 24 * (never["J"] - always["loss"] - always["local_fee"])
            assert panel["S_obs"] == pytest.approx(expected)
            for name, branch in choices.items():
                assert len(branch["actions"]) == k
                assert branch["local_fee"] == pytest.approx(
                    sum(r & 1 for r in branch["routes"]) / 24
                )
                if name != "full_session_cache":
                    assert branch["shared_fee"] == pytest.approx(rho * branch["buy"] / 24)
                    assert branch["buy"] or all(route < 2 for route in branch["routes"])
                assert branch["J"] == pytest.approx(
                    branch["loss"] + branch["local_fee"] + branch["shared_fee"]
                )


def test_l2_exact_zero_savings_against_never_cannot_pass():
    panels = []
    for setting, count in enumerate((4, 3, 6)):
        for j in range(count):
            buy = (setting == 0 and j < 2) or setting == 1
            choices = {}
            for name, paid in (("always", True), ("never", False), ("adaptive", buy)):
                # The first two bought panels gain six gross ticks. Every other
                # panel gains zero. The once-per-panel tariff is two ticks.
                p = (0.5 if setting == 0 and j < 2 and not paid else 0, 1, 0, 1)
                choices[name] = dict(
                    buy=paid,
                    routes=(2 if paid else 0,) * 4,
                    probabilities=p,
                    actions=tuple(map(common.decide, p)),
                    local_fee=0,
                    shared_fee=Fraction(2 * paid, 24),
                    fee_units=2 * paid,
                )
            row = dict(setting=setting, session=setting, buy=buy, choices=choices)
            light._score_panel(row, [0, 1, 0, 1], 2)
            panels.append(row)
    cell = dict(K=4, rho=2, joint_supported=True, panels=panels)
    light._evaluate_cell(cell, False)
    assert cell["support"] and all(s["sign"] for s in cell["strata"].values())
    assert cell["contrasts"]["always"]["passed"]
    assert cell["contrasts"]["never"]["savings"]["lower"] == 0
    assert cell["passed"] is False


def test_l2_focal_reversal_and_unadjudicated_grid(light_grid):
    focal = light_grid["focal"]
    assert focal["support"] and not light_grid["passed"]
    assert focal["strata"]["buy"]["mean_net"] < 0 < focal["strata"]["skip"]["mean_net"]
    rows = _light_dwells()
    for row in rows:
        if light_grid["partitions"][row["red"]] == "test":
            row["adjudicated"] = False
    masked = light.run_track_l2(rows)
    assert masked["ledger"].head == light_grid["ledger"].head
    assert masked["focal"]["status"] == "inconclusive"
    assert not masked["focal"]["policy_superiority_permitted"]
    bounds = masked["focal"]["strata"]["buy"]["bounds"]
    assert bounds["lower"] < 0 < bounds["upper"]


@pytest.fixture(scope="module")
def sparse_grid():
    return light.run_track_l2(_light_dwells(step=9))


def test_l2_no_joint_selector_without_two_calibration_panels(sparse_grid):
    sparse = [c for c in sparse_grid["cells"] if c["K"] == 8]
    assert len(sparse) == 6 and all(not cell["joint_supported"] for cell in sparse)
    assert not any(c["policy_superiority_permitted"] for c in sparse)


def test_l2_leave_whole_panel_out_and_break_ir_ties_by_input_order():
    # The left-out dwell and its sibling both have large costs. Holding out
    # just one would bias the branch quote used to train the joint selector.
    rows = [SimpleNamespace(session=1, setting=(1, 1)) for _ in range(4)]
    cal_ir = np.arange(4, dtype=float)
    panels, _ = light._panels(rows, 2)
    assert np.array_equal(np.ravel(panels), np.random.default_rng(20261218).permutation(4))
    costs = np.zeros((4, 4), dtype=int)
    costs[list(panels[0]), 0] = 24
    observed, _, _, _ = light._calibrate_panels(rows, 2, cal_ir, costs, np.sort)
    assert all(r[0] == 0 for r in observed[0]["quote"].risks)
    assert all(r[0] == 24 for r in observed[1]["quote"].risks)
    tied = np.zeros((11, 4), dtype=int)
    tied[-1, 0] = 24
    assert light._quote([0], np.ones(11), tied).risks[0][0] == 0
    assert light._quote([0], np.ones(11), tied[::-1]).risks[0][0] == Fraction(24, 10)


def test_l2_may_ignore_shared_setting_and_must_skip_setup_tie():
    quote = light._Quote(((6, 0, 6, 6), (6, 6, 0, 6)))
    assert quote.skip == (1, 0)
    assert quote.grounded == (1, 2)
    assert light._check_plan(quote, 4) and not light._check_plan(quote, 6)


def test_l2_cache_charged_once_and_empirical_joint_selector_uses_own_quote(light_grid):
    reused = purchases = differences = 0
    for cell in light_grid["cells"]:
        assert sum(t["count"] for t in cell["tails"]["test"]) == 3 * (34 % cell["K"])
        purchased = set()
        for panel in cell["panels"]:
            choices = panel["choices"]
            cache = choices["full_session_cache"]
            setting = panel["setting"]
            if setting in purchased:
                assert not cache["buy"] and cache["shared_fee"] == 0
                assert cache["routes"] == choices["always"]["routes"]
                reused += 1
            elif panel["buy"]:
                assert cache["buy"] and cache["shared_fee"] == Fraction(cell["rho"]) / 24
                purchased.add(setting)
                purchases += 1
            joint = choices["empirical_whole_panel_joint_selector"]
            assert joint["buy"] == (panel["joint_estimate"] > cell["rho"])
            differences += panel["S_hat"] != panel["joint_estimate"]
    assert purchases and reused and differences


def test_l2_masked_targets_and_missing_paid_current_do_not_change_pricing(sparse_grid):
    rows = _light_dwells(step=9)
    for row in rows:
        if row["red"] == 72:
            row["current"] = np.nan
        if row["red"] == 171:
            row["adjudicated"] = False
    masked = light.run_track_l2(rows)
    for before, after in zip(sparse_grid["cells"], masked["cells"], strict=True):
        for a, b in zip(before["panels"], after["panels"], strict=True):
            assert a["S_hat"] == b["S_hat"] and a["buy"] == b["buy"]
            assert a["joint_estimate"] == b["joint_estimate"]
            assert a["choices"]["adaptive"]["routes"] == b["choices"]["adaptive"]["routes"]
    single = masked["cells"][0]
    assert single["contrasts"]["never"]["savings"]["missing"] == 3
    paid = [
        r["choices"]["never"]
        for r in single["panels"]
        if r["choices"]["never"]["probabilities"][0] == 0.5
    ]
    assert len(paid) == 3
    for branch in paid:
        assert branch["actions"][0] == "defer" and branch["J"] == Fraction(7, 24)


@pytest.mark.parametrize("change", [{"green": 1}, {"blue": 1}, {"fixed_actuators": {"p": 2}}])
def test_l_walks_scope_rejected_after_invalidation(change):
    base = dict(green=0, blue=0, fixed_actuators={"p": 1})
    report = light.run_ancillary_lt_walks([base, base, {**base, **change}, base], fixed_scope=base)
    assert report["receipts"] and report["post_invalidation_citations"] == 0
    assert report["passed"]
    assert [d["transfer"] for d in report["decisions"]] == [True, True, False, False]


def test_l_walks_declines_out_of_scope_transfer_from_first_row():
    rows = [dict(r, polarizer_1=30, polarizer_2=60) for r in _light_dwells()]
    scope = light.run_track_l1(rows)["fixed_scope"]
    walk = [dict(green=g, blue=0, polarizer_1=90, polarizer_2=60) for g in (0, 0, 1)]
    report = light.run_ancillary_lt_walks(walk, fixed_scope=scope)
    assert report["receipts"][0]["index"] == 0
    assert all(not d["transfer"] for d in report["decisions"])
    assert light.run_ancillary_lt_walks(walk)["status"] == "unsupported"


def test_l_csv_loader_closed_schedule_and_schema(monkeypatch):
    rows = [
        dict(
            r,
            time=i,
            osr=4,
            reference_voltage=1,
            angle_1=10,
            angle_2=20,
            osr_current=1,
            vref_current=5,
        )
        for i, r in enumerate(_light_dwells())
    ]
    directory = _csv_directory(monkeypatch, {"ir_sensors.csv": rows})
    loaded = light.load_light_tunnel_ir_records(directory)
    assert loaded["status"] == "ok"
    assert light.run_track_l1(loaded)["concealments"] >= 5
    no_osr = [{k: v for k, v in r.items() if k != "osr"} for r in rows]
    for invalid in (
        no_osr,
        [*rows[:-1], dict(rows[-1], blue=1)],
        [*rows[:-1], dict(rows[-1], vref_current=6)],
    ):
        directory = _csv_directory(monkeypatch, {"ir_sensors.csv": invalid})
        assert light.load_light_tunnel_ir_records(directory)["status"] == "unsupported"
