"""Light-tunnel warning and acquisition replays for preregistration §5.

The custodian supplies ordered records and, for file input, a directory staged
by the release runner. This module never fetches data or discovers releases.
Structured rows may omit invariant hardware metadata already verified by the
custodian. CSVs must establish those invariants themselves.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby, product
from math import isfinite
from pathlib import Path

import numpy as np

from .phase2_common import (
    DEFER,
    MENU_SCALE,
    STUDY_SEED,
    CommitmentLedger,
    decide,
    enumerate_two_routes,
    equal_setting_weights,
    fit_ridge_logistic,
    loss,
    score_predictions,
    stratified_paired_cluster_bootstrap,
    worst_case_paired_bounds,
)
from .v2_boundaries import cost_sensitive_panel

K_GRID = (1, 2, 4, 8)
RHO_GRID = (0.5, 1, 2, 4, 8, 16)
_PREDICTORS = ("pooled", "ir_current", "setting_logistic", "current_augmented")
# Bit 0 requests current, bit 1 uses the shared setting.
_FIXED = {
    "polarizer_1": ("angle_1", "polarizer_1"),
    "polarizer_2": ("angle_2", "polarizer_2"),
    "vref_current": ("vref_current", "reference_voltage_current", "current_vref"),
    "osr_current": ("osr_current", "current_osr"),
}
_PAIR = {
    "reference_voltage": ("reference_voltage", "vref", "vref_ir"),
    "osr": ("osr", "osr_ir"),
}
_NAN = float("nan")


def _unsupported(reason):
    return dict(status="unsupported", reason=str(reason), passed=False)


def _number(value):
    value = float(value)
    if not isfinite(value):
        raise ValueError("nonfinite schedule metadata")
    return value


def _sensor(value):
    value = _NAN if value is None or value == "" else float(value)
    if np.isinf(value):
        raise ValueError("infinite reading")
    return value


def _flag(value):
    flag = _number(value)
    if flag not in (0, 1):
        raise ValueError("invalid binary flag")
    return bool(flag)


def _metadata(row, columns, strict):
    values = []
    for key, aliases in columns.items():
        found = {_number(row[a]) for a in aliases if a in row}
        if len(found) > 1 or (strict and not found):
            raise ValueError(f"ambiguous or absent {key}")
        values.append(next(iter(found), None))
    return tuple(values)


def _fixed(row, strict=False):
    return (_metadata(row, _FIXED, strict), tuple(sorted(row.get("fixed_actuators", {}).items())))


@dataclass(frozen=True)
class _Dwell:
    session: object
    setting: tuple
    episode: int
    red: int
    ir: float
    current: float
    saturated: bool
    adjudicated: bool

    @property
    def y(self):
        return int(self.red >= 128) if self.adjudicated else _NAN


def _collapse(rows, *, strict=False):
    """Resolve the schedule before selecting counts. Never merge across gaps."""
    samples = []
    fixed, clock = None, {}
    previous, episode = None, 0
    for row in rows:
        if row.get("experiment", "ir_sensors") != "ir_sensors":
            raise ValueError("unexpected experiment")
        session = row.get("session", row.get("session_id", 0))
        if session is None or session == "" or isinstance(session, float) and not isfinite(session):
            raise ValueError("missing session")
        if strict or "time" in row:
            t = _number(row["time"])
            if session in clock and t <= clock[session]:
                raise ValueError("non-increasing session time")
            clock[session] = t
        if _number(row.get("green", None if strict else 0)) or _number(
            row.get("blue", None if strict else 0)
        ):
            raise ValueError("green and blue must be off")
        current_fixed = _fixed(row, strict)
        if fixed is not None and fixed != current_fixed:
            raise ValueError("other actuators or current-sensor settings vary")
        fixed = current_fixed
        pair = _metadata(row, _PAIR, strict)
        setting = tuple(_number(row[k]) for k in ("photodiode_size", "integration_time"))
        if min(setting) < 0 or any(v is not None and v <= 0 for v in (pair[1], fixed[0][3])):
            raise ValueError("photodiode size and integration time must be nonnegative, and OSR must be positive")
        red = _number(row["red"])
        if not red.is_integer() or not 0 <= red <= 255:
            raise ValueError("invalid source command")
        ir, current = _sensor(row["ir_1"]), _sensor(row["current"])
        saturated = _flag(row.get("saturated", 0)) or ir >= _number(row.get("ir_max", 65535))
        if previous != (session, setting):
            episode += 1
            previous = session, setting
        key = session, setting, int(red), pair, episode
        samples.append((key, ir, current, saturated, _flag(row.get("adjudicated", 1))))
    if not samples:
        raise ValueError("empty IR experiment")
    pairs = {r[0][3] for r in samples}
    if len(pairs) > 1 and any(None in pair for pair in pairs):
        raise ValueError("incomplete reference voltage/OSR schedule")
    reference = min(pairs)
    dwells = []
    for (session, setting, red, pair, episode), group in groupby(samples, key=lambda r: r[0]):
        if pair != reference:
            continue
        readings = list(group)
        ir, current = np.median([r[1:3] for r in readings], axis=0)
        dwells.append(
            _Dwell(
                session,
                setting,
                episode,
                red,
                float(ir),
                float(current),
                any(r[3] for r in readings),
                all(r[4] for r in readings),
            )
        )
    if {d.setting for d in dwells} != {r[0][1] for r in samples}:
        raise ValueError("reference voltage/OSR not common to all settings")
    # Export the declared schedule only after validating all training rows.
    scope = {k: v for k, v in zip(_FIXED, fixed[0], strict=True) if v is not None}
    scope.update(green=0, blue=0, fixed_actuators=dict(fixed[1]))
    return dwells, dict(
        fixed_scope=scope,
        reference_pair=reference,
        samples=len(samples),
        excluded_samples=sum(r[0][3] != reference for r in samples),
    )


def load_light_tunnel_ir_records(dataset_dir):
    """Read only the custodian-staged ir_sensors.csv with logged chronology."""
    try:
        with (Path(dataset_dir) / "ir_sensors.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            reader = csv.DictReader(stream, strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("absent or duplicate column")
            rows = list(reader)
            if any(None in row or None in row.values() for row in rows):
                raise ValueError("ragged CSV")
            _collapse(rows, strict=True)
        return dict(status="ok", records=rows)
    except (OSError, csv.Error, KeyError, ValueError, TypeError, AttributeError) as exc:
        return _unsupported(exc)


def _split(records):
    if isinstance(records, dict):
        if records.get("status") != "ok":
            raise ValueError(records.get("reason", "unsupported experiment"))
        records = records["records"]
    dwells, info = _collapse(records)
    settings = sorted({d.setting for d in dwells})
    levels = sorted(
        set.intersection(*({d.red for d in dwells if d.setting == s} for s in settings))
    )
    partition = {
        level: ("fit", "cal", "fit", "test", "test")[i % 5] for i, level in enumerate(levels)
    }
    fit, cal, test = folds = [
        [d for d in dwells if partition.get(d.red) == fold] for fold in ("fit", "cal", "test")
    ]
    held = [level for level in levels if partition[level] == "test"]
    if len(settings) < 2 or any(sum((r >= 128) == c for r in held) < 2 for c in (0, 1)):
        raise ValueError("need two settings and two held-out levels per class")
    for s in settings:
        if {d.y for d in fit if d.setting == s and d.adjudicated and isfinite(d.ir)} != {0, 1}:
            raise ValueError("need both classes in fitting")
        for fold in (fit, cal):
            if not any(
                d.setting == s and d.adjudicated and isfinite(d.current) and isfinite(d.ir)
                for d in fold
            ):
                raise ValueError("insufficient independent current or sensor support")
    retained = fit + cal + test
    training_support = {}
    for s in settings:
        available = [d for d in fit if d.setting == s and d.adjudicated and isfinite(d.ir)]
        training_support[s] = dict(
            scheduled=sum(d.setting == s for d in fit),
            ir_by_class=[sum(d.y == y for d in available) for y in (0, 1)],
            both_by_class=[
                sum(d.y == y and isfinite(d.current) for d in available) for y in (0, 1)
            ],
        )
    info.update(
        partitions=partition,
        settings=settings,
        training_support=training_support,
        excluded_dwells=len(dwells) - len(retained),
        split_counts=dict(zip(("fit", "cal", "test"), map(len, folds))),
        saturation_frequency=sum(d.saturated for d in retained) / len(retained),
        saturation_count=sum(d.saturated for d in retained),
    )
    return settings, fit, cal, test, info


def _features(route, ir, current, setting, settings):
    x = [ir]
    if route & 1:
        x.append(current)
    if route & 2:
        x.extend(float(s == setting) for s in settings)
        x.extend(ir * (s == setting) for s in settings)
    return x


def _train(fit, settings):
    models = []
    for route in range(4):
        rows = [
            d
            for d in fit
            if d.adjudicated and isfinite(d.ir) and (not route & 1 or isfinite(d.current))
        ]
        x = [_features(route, d.ir, d.current, d.setting, settings) for d in rows]
        mask = [True] * (1 + (route & 1))
        if route & 2:
            mask += [False] * len(settings) + [True] * len(settings)
        weights = equal_setting_weights([d.setting for d in rows])
        models.append(fit_ridge_logistic(x, [d.y for d in rows], weights, continuous=mask))
    return models


def _probability(models, route, ir, settings, *, current=None, setting=None):
    x = _features(route, ir, current, setting, settings)
    return float(models[route].predict([x])[0])


def _mean(values):
    finite = [v for v in values if v is not None and isfinite(v)]
    return sum(finite) / len(finite) if finite else _NAN


def _groups(rows, key):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r[key]].append(r)
    return grouped


def _balanced(rows, value):
    return _mean(_mean(value(r) for r in subset) for subset in _groups(rows, "setting").values())


def _summary(rows, scores):
    """Means within settings first. Absolute denominators remain unweighted."""
    result = scores(rows)
    by_setting = {s: scores(rs) for s, rs in _groups(rows, "setting").items()}
    result["by_setting"] = by_setting
    result["by_session"] = {s: scores(rs) for s, rs in _groups(rows, "session").items()}
    result["leave_one_setting_out"] = {
        s: {
            f: _mean(v[f] for t, v in by_setting.items() if t != s)
            for f in ("loss", "coverage", "error", "J")
            if f in result
        }
        for s in by_setting
    }
    return result


def _bootstrap(rows, contrasts, independent):
    return stratified_paired_cluster_bootstrap(
        contrasts,
        [r["session"] for r in rows],
        ["light"] * len(rows),
        [r["setting"] for r in rows],
        independent=independent,
    )


def _bounds(rows, diff):
    """Each block contributes equally within its setting, including missing labels."""
    counts = Counter(r["setting"] for r in rows)
    low, high, missing, weights = [], [], [], []
    for row in rows:
        for j, y in enumerate(row["targets"]):
            a, b = (diff(row, j, label) for label in ((y, y) if isfinite(y) else (0, 1)))
            low.append(min(a, b))
            high.append(max(a, b))
            missing.append(not isfinite(y))
            weights.append(Fraction(1, len(row["targets"]) * counts[row["setting"]]))
    return worst_case_paired_bounds(low, missing, low, high, weights=weights)


# L1 -------------------------------------------------------------------------


def _intensity_laws(fit, settings):
    affine, gain = {}, {}
    for s in settings:
        x, y = np.asarray(
            [(d.red, d.ir) for d in fit if d.setting == s and d.adjudicated and isfinite(d.ir)]
        ).T
        centered = x - x.mean()
        slope = float(centered @ (y - y.mean()) / (centered @ centered))
        affine[s] = (float(y.mean() - slope * x.mean()), slope)
        intercept = affine[settings[0]][0]
        gain[s] = (intercept, max(0.0, float(x @ (y - intercept) / (x @ x))))
    return affine, gain


def _inverse(ir, law):
    intercept, slope = law
    if not slope or not isfinite(ir):
        return None
    return float(np.clip((ir - intercept) / slope, 0, 255))


def _warning(ir, setting, saturated, *, settings, models, affine, gain, radius):
    estimates = {
        "raw": _inverse(ir, affine[settings[0]]),
        "gain": _inverse(ir, gain[setting]),
        "affine": _inverse(ir, affine[setting]),
    }
    actions = {k: DEFER if value is None else int(value >= 128) for k, value in estimates.items()}
    actions["guarded_gain"] = (
        DEFER
        if saturated or estimates["gain"] is None or abs(estimates["gain"] - 128) <= radius
        else actions["gain"]
    )
    p = {
        "pooled": _probability(models, 0, ir, settings),
        "setting_logistic": _probability(models, 2, ir, settings, setting=setting),
    }
    actions.update({k: decide(v) for k, v in p.items()})
    warning = actions["gain"] == 1 and 1 - p["setting_logistic"] >= 0.25
    return dict(estimates=estimates, actions=actions, probabilities=p, warning=warning)


def _warning_scores(rows, policy):
    p = [r["probabilities"][policy] for r in rows] if policy in _PREDICTORS else None
    return score_predictions(
        p,
        [r["targets"][0] for r in rows],
        actions=[r["actions"][policy] for r in rows],
        settings=[r["setting"] for r in rows],
    )


def _warning_bounds(rows, event):
    """Sharp setting-balanced warning rates under either label for each missing target."""
    lower, upper = [], []
    for group in _groups(rows, "setting").values():
        cases = [r for r in group if r[event]]
        possible = [
            r
            for r in group
            if not isfinite(r["targets"][0])
            and r["actions"]["gain"] == 1
            and (event == "high_accept" or r["actions"]["raw"] == 0)
        ]
        hits = sum(r["warning"] for r in cases)
        warnings = sum(r["warning"] for r in possible)
        quiet = len(possible) - warnings
        # A setting with no known cases need enter the mean only if it
        # can move the bound outwards (a rate of zero or one).
        if cases or quiet:
            lower.append(hits / (len(cases) + quiet))
        if cases or warnings:
            upper.append((hits + warnings) / (len(cases) + warnings))
    return dict(lower=_mean(lower), upper=_mean(upper))


def run_track_l1(dwells, *, independent_sessions=False):
    """Precommit concealment warnings, then acquire current and adjudicate."""
    try:
        settings, fit, cal, test, info = _split(dwells)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        return _unsupported(exc)
    models = _train(fit, settings)
    affine, gain = _intensity_laws(fit, settings)
    errors = [
        abs(x - d.red)
        for d in cal
        if d.adjudicated and (x := _inverse(d.ir, gain[d.setting])) is not None
    ]
    radius = float(np.quantile(errors, 0.95, method="higher")) if errors else 255.0
    frozen = dict(settings=settings, affine=affine, gain=gain, models=models, radius=radius)
    fn = dict(
        predictors=[m.digest for m in models],
        guard=radius,
        affine=list(affine.items()),
        gain=list(gain.items()),
    )
    ledger = CommitmentLedger()
    rows = []
    for d in test:
        row = _warning(d.ir, d.setting, d.saturated, **frozen)
        row["warning_commitment"] = ledger.append(
            row["actions"],
            row["probabilities"],
            dict(warning=row["warning"]),
            None,
            "current",
            "L1 warning",
            "dwell end",
            fn,
        )
        # The current channel opens only after the warning and alternatives are sealed.
        p = _probability(models, 3, d.ir, settings, current=d.current, setting=d.setting)
        row["probabilities"]["current_augmented"] = p
        row["actions"]["current_augmented"] = decide(p)
        ledger.append(
            row["actions"],
            row["probabilities"],
            dict(warning=row["warning"]),
            None,
            "none",
            "L1 augmented",
            "dwell end",
            fn,
        )
        rows.append(row)
    for d, r in zip(test, rows, strict=True):
        check = _warning(d.ir, d.setting, d.saturated, **frozen)
        if check["warning"] != r["warning"] or any(
            r["actions"][key] != value for key, value in check["actions"].items()
        ):
            raise RuntimeError("warning changed after disclosure")
        y = d.y
        raw, adjusted = r["actions"]["raw"], r["actions"]["gain"]
        r.update(
            setting=d.setting,
            session=d.session,
            red=d.red,
            ir_1=d.ir,
            saturated=d.saturated,
            targets=[y],
            concealment=y == 0 and raw == 0 and adjusted == 1,
            high_accept=y == 1 and adjusted == 1,
            post_error=isfinite(y) and adjusted != DEFER and adjusted != y,
            induced_error=raw == y and adjusted != DEFER and adjusted != y,
            recovery=adjusted == y and raw != DEFER and raw != y,
        )
    metrics = {
        name: _summary(rows, lambda subset: _warning_scores(subset, name))
        for name in rows[0]["actions"]
    }
    concealed = [r for r in rows if r["concealment"]]
    high = [r for r in rows if r["high_accept"]]
    sensitivity = _balanced(concealed, lambda r: r["warning"])
    false_warning = _balanced(high, lambda r: r["warning"])
    sensitivity_bounds = _warning_bounds(rows, "concealment")
    false_warning_bounds = _warning_bounds(rows, "high_accept")
    evaluated_low = [
        r
        for r in rows
        if r["targets"][0] == 0
        and r["actions"]["raw"] != DEFER
        and r["actions"]["gain"] != DEFER
    ]
    # Only a raw-correct low can become a gain-induced concealment.
    raw_correct_low = [r for r in evaluated_low if r["actions"]["raw"] == 0]
    negative_support = len(raw_correct_low) >= 5 and len(_groups(raw_correct_low, "setting")) >= 2
    high_support = len(high) >= 5 and len(_groups(high, "setting")) >= 2
    support = high_support and len(concealed) >= 5 and len(_groups(concealed, "setting")) >= 2
    contrasts = {}
    for name in ("setting_logistic", "current_augmented"):
        bounds = _bounds(
            rows,
            lambda r, j, y: loss(r["actions"]["guarded_gain"], y) - loss(r["actions"][name], y),
        )
        gap = metrics[name]["coverage"] - metrics["guarded_gain"]["coverage"]
        contrasts[name] = dict(
            loss_savings=bounds,
            coverage_difference=gap,
            passed=bounds["lower"] > 0 and gap >= -Fraction(1, 50),
        )
    missing = sum(not d.adjudicated for d in test)
    uncertain = bool(missing) and (
        contrasts["current_augmented"]["loss_savings"]["inconclusive"]
        or sensitivity_bounds["lower"] < 0.8 <= sensitivity_bounds["upper"]
        or false_warning_bounds["lower"] <= 0.2 < false_warning_bounds["upper"]
    )
    passed = (
        support
        and sensitivity_bounds["lower"] >= 0.8
        and false_warning_bounds["upper"] <= 0.2
        and contrasts["current_augmented"]["passed"]
    )
    bootstrap = _bootstrap(
        rows,
        [
            [
                loss(r["actions"]["guarded_gain"], r["targets"][0])
                - loss(r["actions"]["current_augmented"], r["targets"][0])
            ]
            for r in rows
        ],
        independent_sessions,
    )
    return dict(
        info,
        status=(
            "insufficient_support"
            if not negative_support
            else "inconclusive" if uncertain else "ok"
        ),
        rows=rows,
        metrics=metrics,
        affine=affine,
        gain=gain,
        models=dict(zip(_PREDICTORS, [m.report for m in models])),
        guard_radius=radius,
        guard_calibration_n=len(errors),
        concealments=len(concealed),
        high_accepts=len(high),
        true_low=sum(d.y == 0 for d in test),
        true_high=sum(d.y == 1 for d in test),
        missing=missing,
        false_rejections=sum(
            d.y == 1 and r["actions"]["gain"] == 0 for d, r in zip(test, rows, strict=True)
        ),
        post_errors=sum(r["post_error"] for r in rows),
        induced_errors=sum(r["induced_error"] for r in rows),
        recoveries=sum(r["recovery"] for r in rows),
        net_error_reduction=sum(
            d.y != r["actions"]["raw"] and d.adjudicated and r["actions"]["raw"] != DEFER
            for d, r in zip(test, rows)
        )
        - sum(r["post_error"] for r in rows),
        sensitivity_bounds=sensitivity_bounds,
        false_warning_bounds=false_warning_bounds,
        sensitivity=sensitivity,
        false_warning_rate=false_warning,
        support=support,
        evaluated_low=len(evaluated_low),
        raw_correct_low=len(raw_correct_low),
        negative_support=negative_support,
        occurrence_falsified=negative_support and high_support and not concealed and not missing,
        guarded_contrasts=contrasts,
        bootstrap=bootstrap,
        passed=passed,
        prefix_verified=True,
        ledger=ledger,
        commitment_hash=ledger.head,
    )


# L2 -------------------------------------------------------------------------


def _panels(rows, k):
    """Indices only. Calibration and test use the same seeded design."""
    scopes = defaultdict(list)
    for i, d in enumerate(rows):
        scopes[d.session, d.setting].append(i)
    rng = np.random.default_rng(STUDY_SEED)
    panels, tails = [], []
    for scope, indices in scopes.items():
        order = rng.permutation(indices).tolist()
        n = len(order) // k * k
        panels.extend(tuple(order[i : i + k]) for i in range(0, n, k))
        tails.append(dict(session=scope[0], setting=scope[1], count=len(order) - n))
    return panels, tails


def _routes(models, settings, records, routes):
    """Execute an immutable branch. No target, order or identifier enters a predictor."""
    probabilities = []
    for d, route in zip(records, routes, strict=True):
        probabilities.append(
            _probability(
                models,
                route,
                d.ir,
                settings,
                current=d.current if route & 1 else None,
                setting=d.setting if route & 2 else None,
            )
        )
    return tuple(probabilities)


def _calibration_library(models, settings, cal, ledger):
    # Release calibration auxiliary channels only after committing the IR-only arm.
    fn = [m.digest for m in models]
    p = _routes(models, settings, cal, [0] * len(cal))
    ledger.append(
        tuple(map(decide, p)),
        p,
        None,
        None,
        "all forced alternatives",
        "L2 calibration",
        "calibration end",
        fn,
    )
    forecasts = [p] + [_routes(models, settings, cal, [r] * len(cal)) for r in (1, 2, 3)]
    actions = [tuple(map(decide, probs)) for probs in forecasts]
    ledger.append(actions, forecasts, None, None, "none", "L2 calibration", "calibration end", fn)
    # Integer menu losses are exact (0/6/24). Local access itself costs one.
    return np.array(
        [
            [int(MENU_SCALE * loss(a[i], d.y)) for a in actions] if d.adjudicated else [-1] * 4
            for i, d in enumerate(cal)
        ]
    )


@dataclass(frozen=True)
class _Quote:
    """Conditional action risks in menu units, with local access charged separately."""

    risks: tuple

    @property
    def skip(self):
        return tuple(int(r[1] + 1 < r[0]) for r in self.risks)

    @property
    def via(self):
        return tuple(2 + int(r[3] + 1 < r[2]) for r in self.risks)

    def retain(self, skip, via):
        return tuple(
            b if r[b] + (b & 1) < r[a] + (a & 1) else a
            for r, a, b in zip(self.risks, skip, via, strict=True)
        )

    @property
    def grounded(self):
        return self.retain(self.skip, self.via)

    def priced(self, routes):
        return tuple((a & 1, r[a]) for a, r in zip(routes, self.risks, strict=True))

    @property
    def savings(self):
        return tuple(
            sum(a) - sum(b)
            for a, b in zip(self.priced(self.skip), self.priced(self.grounded), strict=True)
        )


def _quote(infrared, cal_ir, costs, leave_out=()):
    eligible = np.isfinite(cal_ir) & (costs[:, 0] >= 0)
    if leave_out:
        eligible[list(leave_out)] = False
    indices = np.flatnonzero(eligible)
    risks = []
    for ir in infrared:
        if not isfinite(ir) or not indices.size:
            # All alternatives need IR, and unestimable savings cannot justify purchase.
            risks.append((Fraction(6),) * 4)
            continue
        order = np.argsort(np.abs(cal_ir[indices] - ir), kind="stable")[:10]
        totals = costs[indices[order]].sum(axis=0)
        risks.append(tuple(Fraction(int(n), len(order)) for n in totals))
    return _Quote(tuple(risks))


def _check_plan(quote, price):
    local, via = quote.priced(quote.skip), quote.priced(quote.via)
    pinned = cost_sensitive_panel(local, via, price)
    brute = enumerate_two_routes(local, via, price)
    if (
        pinned.buy_reference != brute["buy"]
        or pinned.use_reference != brute["use_via"]
        or pinned.objective != brute["objective"]
        or pinned.buy_reference != (sum(quote.savings) > price)
    ):
        raise RuntimeError("L2 enumeration mismatch")
    return pinned.buy_reference


def _observed_menu(costs, routes):
    return sum(int(r[a]) + (a & 1) for r, a in zip(costs, routes, strict=True))


def _menu_mean(groups, value):
    """Average integer menu units without moving a tariff tie by one ulp."""
    return sum(Fraction(sum(value(r) for r in group), len(group)) for group in groups) / len(groups)


def _calibrate_panels(cal, k, cal_ir, costs, standardize):
    """Leave the whole panel out, including when pricing a candidate fixed mask."""
    panels, tails = _panels(cal, k)
    observed = []
    for indices in panels:
        values = cal_ir[list(indices)]
        outcomes = costs[list(indices)]
        if not np.isfinite(values).all() or np.any(outcomes < 0):
            continue
        quote = _quote(values, cal_ir, costs, leave_out=indices)
        diff = _observed_menu(outcomes, quote.skip) - _observed_menu(outcomes, quote.grounded)
        observed.append(
            dict(
                setting=cal[indices[0]].setting,
                diff=diff,
                quote=quote,
                outcomes=outcomes,
                vector=standardize(values),
            )
        )
    if not observed:
        return observed, tails, None, {}
    groups = list(_groups(observed, "setting").values())
    fixed = _menu_mean(groups, lambda r: r["diff"])
    # Enumerate all 2^K masks under each fixed shared choice. The setup fee is
    # constant within a branch, so its minimum can be reused at every tariff.
    masks = {}
    for buy in (False, True):

        def cost(row, mask):
            routes = row["quote"].retain(mask, tuple(2 + m for m in mask)) if buy else mask
            return _observed_menu(row["outcomes"], routes)

        masks[buy] = min(
            (_menu_mean(groups, lambda r: cost(r, mask)), mask)
            for mask in product((0, 1), repeat=k)
        )
    return observed, tails, fixed, masks


def _joint_estimate(values, calibration, standardize):
    if len(calibration) < 2 or not np.isfinite(values).all():
        return None
    vector = standardize(values)
    nearest = sorted(calibration, key=lambda r: np.linalg.norm(r["vector"] - vector))[:10]
    return Fraction(sum(r["diff"] for r in nearest), len(nearest))


def _plan(quote, rho, fixed, masks, joint, cached, supported):
    buy = _check_plan(quote, rho)
    saved = sum(quote.savings)
    # All IR readings are visible together. The myopic policy can serve the
    # largest individual saving first and then reuse a purchased setting.
    requests = dict(
        adaptive=buy,
        always=True,
        never=False,
        matched_numerical_selector=saved > rho,
        myopic_with_free_reuse=max(quote.savings) > rho,
    )
    if fixed is not None:
        requests["calibration_optimized_fixed"] = fixed > rho
    if supported:
        requests["empirical_whole_panel_joint_selector"] = joint is not None and joint > rho
    choices = {
        key: (request, quote.grounded if request else quote.skip)
        for key, request in requests.items()
    }
    choices["pooled"] = False, (0,) * len(quote.risks)
    choices["full_session_cache"] = (
        buy and not cached,
        quote.grounded if cached or buy else quote.skip,
    )
    if masks:
        shared = masks[True][0] + Fraction(rho) < masks[False][0]
        mask = masks[shared][1]
        routes = quote.retain(mask, tuple(2 + i for i in mask)) if shared else mask
        choices["enumerated_best_fixed_local_masks"] = shared, routes
    return choices


def _commit_panel(ledger, models, settings, panel, quote, joint, rho, choices, cached, ids):
    """Seal access plans for all sibling policies before either auxiliary reveal."""
    k = len(panel)
    p = _routes(models, settings, panel, [0] * k)
    estimate = dict(
        additive=float(sum(quote.savings)), joint=None if joint is None else float(joint)
    )
    scope = dict(K=k, rho=rho, cached=cached)
    initial = ledger.append(
        tuple(map(decide, p)),
        p,
        quote.risks,
        estimate,
        choices,
        scope,
        "panel end; cache expires at session/setting change",
        ids,
    )
    branches = {}
    for policy, (buy, routes) in choices.items():
        probs = _routes(models, settings, panel, routes)
        local_units = sum(a & 1 for a in routes)
        setup = Fraction(rho) * int(buy)
        branches[policy] = dict(
            buy=buy,
            routes=routes,
            probabilities=probs,
            actions=tuple(map(decide, probs)),
            fee_units=local_units + setup,
            local_fee=Fraction(local_units, MENU_SCALE),
            shared_fee=setup / MENU_SCALE,
        )
    sealed = ledger.append(
        {n: b["actions"] for n, b in branches.items()},
        {n: b["probabilities"] for n, b in branches.items()},
        quote.risks,
        estimate,
        "none",
        scope,
        "panel end",
        ids,
    )
    return dict(
        choices=branches,
        S_hat=estimate["additive"],
        joint_estimate=estimate["joint"],
        buy=branches["adaptive"]["buy"],
        tie=sum(quote.savings) == rho,
        local_risks=[[float(v) for v in row] for row in quote.risks],
        signed_savings=[
            float(sum(a) - sum(b))
            for a, b in zip(quote.priced(quote.skip), quote.priced(quote.via), strict=True)
        ],
        predicted_net=sum(quote.savings) - Fraction(rho),
        cached=cached,
        access_commitment=initial,
        prediction_commitment=sealed,
    )


def _score_panel(r, targets, rho):
    r["targets"] = targets
    for b in r["choices"].values():
        b["loss"] = sum(loss(a, y) for a, y in zip(b["actions"], targets, strict=True))
        b["J"] = b["loss"] + Fraction(b["fee_units"]) / MENU_SCALE
        b["errors"] = sum(
            a != DEFER and isfinite(y) and a != y
            for a, y in zip(b["actions"], targets, strict=True)
        )
        b["coverage"] = Fraction(sum(a != DEFER for a in b["actions"]), len(targets))
    skip, via = r["choices"]["never"], r["choices"]["always"]
    r["changes"] = tuple(a != b for a, b in zip(skip["actions"], via["actions"], strict=True))
    r["S_obs"] = MENU_SCALE * (skip["loss"] - via["loss"]) + sum(
        (a & 1) - (b & 1) for a, b in zip(skip["routes"], via["routes"], strict=True)
    )
    r["observed_net"] = r["S_obs"] - Fraction(rho)


def _panel_scores(rows, name):
    arms = [r["choices"][name] for r in rows]
    metrics = score_predictions(
        [p for b in arms for p in b["probabilities"]],
        [y for r in rows for y in r["targets"]],
        actions=[a for b in arms for a in b["actions"]],
        settings=[r["setting"] for r in rows for _ in r["targets"]],
    )
    metrics.update(
        {
            field: _balanced(rows, lambda r: r["choices"][name][field])
            for field in ("J", "local_fee", "shared_fee")
        }
    )
    metrics.update(panels=len(arms), purchases=sum(b["buy"] for b in arms))
    return metrics


def _menu_savings(r, j, y, left, right):
    # Subtract before conversion to loss units. All fees are multiples of
    # half a menu unit, so an observed cost tie is represented exactly.
    def charge(b):
        return len(r["targets"]) * MENU_SCALE * loss(b["actions"][j], y) + Fraction(b["fee_units"])

    return charge(r["choices"][left]) - charge(r["choices"][right])


def _error_gap(row, j, y, name):
    def error(b):
        action = row["choices"][b]["actions"][j]
        return int(action != DEFER and action != y)

    return error("adaptive") - error(name)


def _evaluate_cell(cell, independent):
    panels = cell["panels"]
    if not panels:
        cell.update(
            status="unsupported",
            reason="no complete test panels",
            metrics={},
            passed=False,
            policy_superiority_permitted=False,
        )
        return
    metrics = {
        name: _summary(panels, lambda subset: _panel_scores(subset, name))
        for name in panels[0]["choices"]
    }
    contrasts = {}
    for name in ("always", "never"):
        bounds = _bounds(panels, lambda r, j, y: _menu_savings(r, j, y, name, "adaptive"))
        for key in ("lower", "upper"):
            bounds[key] /= MENU_SCALE
        errors = _bounds(panels, lambda r, j, y: _error_gap(r, j, y, name))
        coverage = metrics["adaptive"]["coverage"] - metrics[name]["coverage"]
        contrasts[name] = dict(
            savings=bounds,
            error_gap=errors,
            coverage_gap=coverage,
            passed=bounds["lower"] > 0
            and errors["upper"] <= Fraction(1, 100)
            and coverage >= -Fraction(1, 50),
        )
    strata = {}
    for buy in (False, True):
        rows = [r for r in panels if r["buy"] == buy]
        bounds = _bounds(rows, lambda r, j, y: _menu_savings(r, j, y, "never", "always"))
        n_settings = len(_groups(rows, "setting"))
        strata["buy" if buy else "skip"] = dict(
            panels=len(rows),
            settings=n_settings,
            support=len(rows) >= 5 and n_settings >= 2,
            mean_net=_balanced(rows, lambda r: r["observed_net"]),
            bounds=bounds,
            sign=bool(rows) and (bounds["lower"] > 0 if buy else bounds["upper"] < 0),
        )
    support = all(s["support"] for s in strata.values())
    uncertain = any(
        c["savings"]["inconclusive"]
        or c["error_gap"]["lower"] <= Fraction(1, 100) < c["error_gap"]["upper"]
        for c in contrasts.values()
    ) or any(s["bounds"]["inconclusive"] for s in strata.values() if s["panels"])
    passed = (
        support
        and all(s["sign"] for s in strata.values())
        and all(c["passed"] for c in contrasts.values())
    )
    paired = []
    for r in panels:
        adaptive = r["choices"]["adaptive"]
        paired.append(
            [
                v
                for name in ("always", "never")
                for v in (
                    r["choices"][name]["J"] - adaptive["J"],
                    Fraction(adaptive["errors"] - r["choices"][name]["errors"], cell["K"]),
                    r["choices"][name]["coverage"] - adaptive["coverage"],
                )
            ]
        )
    status = "unsupported" if not support else "inconclusive" if uncertain else "ok"
    cell.update(
        status=status,
        support=support,
        passed=passed,
        metrics=metrics,
        contrasts=contrasts,
        strata=strata,
        bootstrap=_bootstrap(panels, paired, independent),
        policy_superiority_permitted=status == "ok" and cell["joint_supported"],
    )


def _cache_scope(panel, rho):
    # A batch may include revisits to a setting. The full-session challenger
    # can reuse a receipt only within one uninterrupted physical episode.
    episode = panel[0].episode
    if all(d.episode == episode for d in panel):
        return episode, rho
    return None


def run_track_l2(dwells, *, independent_sessions=False):
    """Report the fixed 24-cell design. Each price replays the same test panels."""
    try:
        settings, fit, cal, test, info = _split(dwells)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        return _unsupported(exc)
    models = _train(fit, settings)
    ledger = CommitmentLedger()
    costs = _calibration_library(models, settings, cal, ledger)
    cal_ir = np.array([d.ir for d in cal])
    fit_ir = np.array([d.ir for d in fit if isfinite(d.ir) and d.adjudicated])
    center, scale = fit_ir.mean(), fit_ir.std() or 1.0

    def standardize(values):
        return np.sort((values - center) / scale)

    cells, scoring = [], []
    for k in K_GRID:
        calibration, cal_tails, fixed, masks = _calibrate_panels(cal, k, cal_ir, costs, standardize)
        indices, test_tails = _panels(test, k)
        supported = len(calibration) >= 2
        library = hashlib.sha256(cal_ir.tobytes() + costs.tobytes())
        for entry in calibration:
            library.update(entry["vector"].tobytes())
            library.update(str(entry["diff"]).encode())
        ids = dict(
            models=[m.digest for m in models],
            calibration=library.hexdigest(),
            settings=settings,
            standardization=(center, scale),
            fixed=fixed,
            masks=list(masks.items()),
            K=k,
            design_seed=STUDY_SEED,
        )
        by_price = {}
        for rho in RHO_GRID:
            cell = dict(
                K=k,
                rho=rho,
                panels=[],
                tails=dict(test=test_tails, cal=cal_tails),
                calibration_panels=len(calibration),
                joint_supported=supported,
                joint_status="ok" if supported else "unsupported",
                fixed_estimate=None if fixed is None else float(fixed),
                fixed_masks={b: (float(v), mask) for b, (v, mask) in masks.items()},
                fixed_status="ok" if masks else "unsupported",
                enumeration_match=True,
            )
            cells.append(cell)
            by_price[rho] = cell
        cache = set()
        for group in indices:
            panel = tuple(test[i] for i in group)
            session, setting = panel[0].session, panel[0].setting
            ir = np.array([d.ir for d in panel])
            quote = _quote(ir, cal_ir, costs)
            joint = _joint_estimate(ir, calibration, standardize)
            if _check_plan(quote, sum(quote.savings)):
                raise RuntimeError("setup tie must skip")
            for rho, cell in by_price.items():
                key = _cache_scope(panel, rho)
                cached = key in cache
                choices = _plan(quote, rho, fixed, masks, joint, cached, supported)
                r = _commit_panel(
                    ledger, models, settings, panel, quote, joint, rho, choices, cached, ids
                )
                if key is not None and choices["full_session_cache"][0]:
                    cache.add(key)
                r.update(setting=setting, session=session)
                cell["panels"].append(r)
                scoring.append((r, panel, rho))
        # Replay each disclosure prefix with the public IR panel and a fresh cache.
        check = set()
        for pos, group in enumerate(indices):
            ir = np.array([test[i].ir for i in group])
            quote = _quote(ir, cal_ir, costs)
            joint = _joint_estimate(ir, calibration, standardize)
            for rho, cell in by_price.items():
                r = cell["panels"][pos]
                key = _cache_scope([test[i] for i in group], rho)
                choices = _plan(quote, rho, fixed, masks, joint, key in check, supported)
                if choices != {p: (b["buy"], b["routes"]) for p, b in r["choices"].items()}:
                    raise RuntimeError("panel plan changed after disclosure")
                if key is not None and choices["full_session_cache"][0]:
                    check.add(key)
    # No score labels are released until all tariffs and forced copies are committed.
    for row, panel, rho in scoring:
        _score_panel(row, [d.y for d in panel], rho)
    for cell in cells:
        _evaluate_cell(cell, independent_sessions)
    focal = next(c for c in cells if (c["K"], c["rho"]) == (4, 2))
    return dict(
        info,
        status="ok",
        models=dict(zip(_PREDICTORS, [m.report for m in models])),
        cells=cells,
        focal=focal,
        passed=focal["passed"],
        ledger=ledger,
        commitment_hash=ledger.head,
        prefix_verified=True,
        enumeration_match=True,
    )


def run_ancillary_lt_walks(records, *, fixed_scope=None):
    """Deliver an explicit invalidation before a red-only scope could be cited."""
    receipts, decisions = [], []
    valid = True
    try:
        if not fixed_scope or _number(fixed_scope["green"]) or _number(fixed_scope["blue"]):
            raise ValueError("missing or invalid L1 red-only fixed-actuator scope")
        baseline = _fixed(fixed_scope)
        for index, row in enumerate(records):
            if row.get("experiment", "actuators_white") != "actuators_white":
                raise ValueError("expected actuators_white")
            fixed = _fixed(row)
            in_scope = _number(row["green"]) == _number(row["blue"]) == 0 and fixed == baseline
            if valid and not in_scope:
                receipts.append(dict(index=index, scope="red-only", invalidated=True))
                valid = False
            decisions.append(
                dict(index=index, citation="red-only" if valid else None, transfer=valid)
            )
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        return _unsupported(exc)
    citations = sum(
        d["citation"] is not None and d["index"] >= r["index"] for d in decisions for r in receipts
    )
    return dict(
        status="ok" if receipts else "unsupported",
        receipts=receipts,
        decisions=decisions,
        post_invalidation_citations=citations,
        passed=bool(receipts) and citations == 0,
    )
