"""Held-out B255 evaluator replay. No fitting, session, or acquisition interface."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from types import MappingProxyType

from .bridge_b255 import B, D, HOLDS, SCALE, crossed, deg, digest, finite, loss, plans, strictly_below, validate_request


CALIBRATION_SHA256 = "d83719566d5dd9c0d937dbd466f3b9abb8bd01d16554715065df4f89690738ae"
PHASE = 2.004950287602298
_SUPPORT = {"pos": (0.0, 718.2446712001276), "neg": (3.0, 716.1279864099595)}
# State -> starting position, readout mode, intended action and population weight.
_STATES = {"A+": (D, "N", -B, .25), "A-": (-D, "N", B, .25), "B": (0, "R", 0, .5)}
_SWEEPS = (1, -1)
DAY_FIELDS = frozenset((*HOLDS, "block", "complete", "passed", "failures", "rows", "cells", "roles",
                        "D_lock", "raw_sha256", "plan_sha256"))


@dataclass(frozen=True)
class _Curve:
    ir_3: tuple[float, ...]
    nominal_vis_3: tuple[float, ...]
    ir_support: tuple[float, float]


def _curve(branch, data):
    x, y = tuple(data["ir_3"]), tuple(data["nominal_vis_3"])
    support = tuple(data["ir_support"])
    if (data["monotone"] is not True or data["extrapolate"] is not False
            or len(x) != len(y) or len(x) < 2 or support != _SUPPORT[branch]
            or (x[0], x[-1]) != support or not all(map(finite, x + y + support))
            or any(a >= b for a, b in zip(x, x[1:])) or any(a > b for a, b in zip(y, y[1:]))):
        raise ValueError("Invalid B255 branch calibration")
    return _Curve(x, y, support)


def load_knots(path: Path):
    """Bind both candidate curves to the original failed L2 calibration bytes."""
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("Missing or invalid sealed L2 calibration")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CALIBRATION_SHA256:
        raise ValueError("L2 calibration SHA-256 mismatch")
    l2 = json.loads(data)["L2"]
    branches = l2["f_cal_by_branch"]["B255"]
    if (set(branches) != set(_SUPPORT) or l2["qualified_reference"] is not None
            or l2["theta_0_ir_deg_by_level"]["B255"] != PHASE):
        raise ValueError("L2 scope or phase mismatch")
    return MappingProxyType({k: _curve(k, v) for k, v in branches.items()})


def _branch(row):
    a, b = row.get("angle_1_digital"), row.get("angle_2_digital")
    if not finite(a) or not finite(b) or not math.isfinite(b - a):
        raise ValueError("Missing or invalid B255 digital encoder")
    return "pos" if b - a - PHASE >= 0 else "neg"


def _interpolate(v, x, y):
    if not finite(v) or not x[0] <= v <= x[-1]:
        raise ValueError("Outside interpolation knots")
    if v == x[-1]:
        return y[-1]
    i = bisect_right(x, v) - 1
    return y[i] + (v - x[i]) / (x[i+1] - x[i]) * (y[i+1] - y[i])


def predict(row, knots) -> float:
    """One IR observation and two encoders only. No VIS or mode input."""
    curve = knots[_branch(row)]
    v = row.get("ir_3")
    lo, hi = curve.ir_support
    if not finite(v) or not lo <= v <= hi:
        raise ValueError("Unsupported B255 IR observation")
    return _interpolate(v, curve.ir_3, curve.nominal_vis_3)


def inverse_fixture_ir(row, nominal_vis_3, knots):
    """Only for constructing synthetic rehearsal inputs. Never used by the evaluator."""
    curve = knots[_branch(row)]
    return _interpolate(nominal_vis_3, curve.nominal_vis_3, curve.ir_3)


def _blind(row, knots):
    try:
        return _branch(row), predict(row, knots)
    except ValueError:
        return None, None


def _difference(a, b):
    return [a[0] - b[1], a[1] - b[0]]


def _scored_row(row, f, branch, ref, f_ref):
    v = ref["vis_3"]
    low = row["ir_3"] <= 5 or row["vis_3"] <= 2
    # The geometry guard in validate_request has already checked both encoders
    # and commands. A supported crossed censor only admits a count diagnostic.
    resolved = f is not None and not low
    pred = [loss(f)] * 2 if resolved else [0., 1.]
    truth = [loss(v)] * 2 if resolved else [0., 1.]
    e = residual = None
    if f is not None:
        e = (f - v) / SCALE
        residual = max(abs(f), abs(f - max(2, v))) / SCALE if low else abs(e)
    result = dict(label=row["label"], local=row["local"], index=row["index"], request=row["request"],
                  branch=branch, f=f, V=v, e=e, r=pred[0]-truth[0] if resolved else None,
                  censored=low, worst_count_residual=residual, loss_interval=pred,
                  nominal_loss_interval=truth, error_interval=_difference(pred, truth))
    if row is not ref:
        result.update(partner_index=ref["index"], paired_dt_s=row["timestamp"]-ref["timestamp"],
                      paired_ir_3=row["ir_3"]-ref["ir_3"],
                      prediction_diff=(f-f_ref)/SCALE if f is not None and f_ref is not None else None)
    return result


def _join(rows, predictions, failures):
    # A validated wire map fixes each (block, request, label, local) identity.
    # Mode replacement preserves the sweep sign, position, and role verbatim.
    observed = {(r["block"], r["request"], r["label"], r["local"]): (r, p)
                for r, p in zip(rows, predictions, strict=True)}
    if len(observed) != len(rows):
        raise ValueError("Duplicate evaluator row")
    groups = defaultdict(list)
    used = set()
    for (block, q, label, local), (row, (branch, f)) in observed.items():
        nominal = label.replace("/R/", "/N/")
        key = (block, q, nominal, local)
        if key not in observed or (label != nominal and key in used):
            raise ValueError("Missing or reused nominal partner")
        if label != nominal:
            used.add(key)
        ref, (_, f_ref) = observed[key]
        score = _scored_row(row, f, branch, ref, f_ref)
        if f is None:
            failures.append(f"{q}/{label}/{local}: unsupported IR")
        elif score["censored"] and not crossed(row):
            failures.append(f"{q}/{label}/{local}: unexpected floor")
        elif not strictly_below(score["worst_count_residual"], .040):
            failures.append(f"{q}/{label}/{local}: individual count error")
        groups[q, label].append(score)
    return groups


def _mean(rows, field):
    values = [r[field] for r in rows]
    return None if None in values else math.fsum(values) / len(values)


def _screen_groups(block, groups, failures, complete):
    cells = {}
    roles = defaultdict(list)
    state_at = {f"{deg(x):+.4f}/{mode}": state for state, (x, mode, _, _) in _STATES.items()}
    for (q, label), scores in groups.items():
        sweep = (1 if block == "B2" else -1) * (1 if q == 0 else -1)
        # Match within each sweep, position and role. A centered probe or
        # restoration is a singleton cell, so its own difference is its mean.
        diff = None
        if "/R/" in label:
            diff = _mean(scores, "prediction_diff")
            if diff is None or not strictly_below(diff, .010):
                failures.append(f"{label}: matched mean")
            if any(s["prediction_diff"] is None or not strictly_below(s["prediction_diff"], .040)
                   for s in scores):
                failures.append(f"{label}: matched individual")
        if label.endswith(("/probe", "/restore")):
            roles[label.split("/", 1)[1]].append((sweep, scores[0]))
            continue
        key = f"{sweep:+d}/{label}" if label in ("open", "close") else label
        mean = _mean(scores, "e")
        first, tail = scores[0]["e"], _mean(scores[-4:], "e")
        delta = None if first is None or tail is None else first - tail
        cell = cells[key] = dict(first=first, last_four_mean=tail, first_minus_last_four=delta, mean=mean)
        if label.endswith("/cell"):
            # The two sweeps repeat the same physical outward motion at each extreme.
            angle = label.split("/")[1]
            cell["approach"] = (1 if angle.startswith("+") else -1) if angle[1:] == f"{deg(D+B):.4f}" else sweep
            if mean is None or not strictly_below(mean, .010):
                failures.append(f"{key}: cell mean")
            if "/R/" in label:
                cell["mean_prediction_diff"] = diff
        if label in ("open", "close") or "/+0.0000/" in label:
            if tail is None or not strictly_below(tail, .010):
                failures.append(f"{key}: centered tail")
    paired = {}
    if complete:
        for key, readings in roles.items():
            errors = {f"{a:+d}": s["e"] for a, s in readings}
            mean = _mean([s for _, s in readings], "e")
            state = state_at.get(key.rsplit("/", 1)[0], "center_N")
            paired[key] = dict(state=state, signed_by_sweep=errors, mean=mean)
            if "/R/" in key:
                paired[key]["matched_mean_by_sweep"] = {f"{a:+d}": s["prediction_diff"] for a, s in readings}
            if len(errors) != 2 or mean is None or not strictly_below(mean, .010):
                failures.append(f"{key}: role mean")
    return cells, paired


def _path(prefix, services, k, field):
    return [math.fsum([prefix[field][i], *(row[field][i] for row in services[:k])]) / 16
            for i in (0, 1)]


def _bounds(combinations):
    bounds = {field: [min(c[field][0] for c in combinations), max(c[field][1] for c in combinations)]
              for field in ("error_interval", "loss_interval", "nominal_loss_interval")}
    return dict(**bounds, worst=max(map(abs, bounds["error_interval"])))


def _contrast(cells, x, mode, p, k, pa, pp, sa, sp, field):
    def service(a, ticks):
        return cells[f"{a:+d}/{deg(ticks):+.4f}/{mode}/cell"]

    align = _path(service(pa, x)[0], service(sa, x), k, field)
    probe = _path(service(pp, x)[0], service(sp, x+p), k, field)
    return _difference(align, probe)


def _decision(cells, x, mode, p, k):
    combinations = []
    for pa, pp, sa, sp in product(_SWEEPS, repeat=4):
        entry = dict(prefix_align=pa, prefix_probe=pp, service_align=sa, service_probe=sp)
        for field in ("error_interval", "loss_interval", "nominal_loss_interval"):
            entry[field] = _contrast(cells, x, mode, p, k, pa, pp, sa, sp, field)
        combinations.append(entry)
    shared = {f"{a:+d}": _bounds([c for c in combinations if c["service_align"] == c["service_probe"] == a])
              for a in _SWEEPS}
    return dict(shared=shared, unshared=_bounds(combinations), combinations=combinations)


def _objective(groups, k, failures):
    """Keep proxy dependence explicit. In particular, B may share or vary its service sweep."""
    cells = {label: values for (_, label), values in groups.items() if label.endswith("/cell")}
    states = {}
    weighted = defaultdict(list)
    for state, (x, mode, remedy, weight) in _STATES.items():
        decisions = states[state] = {str(p): _decision(cells, x, mode, p, k) for p in (-B, 0, B)}
        intended = decisions[str(remedy)]
        for p, decision in decisions.items():
            decision["intended"] = p == str(remedy)
            decision["worst_change_vs_intended"] = (decision["unshared"]["worst"]
                                                      - intended["unshared"]["worst"])
        for sweep, bounds in intended["shared"].items():
            if not strictly_below(bounds["worst"], .010):
                failures.append(f"K={k}/{sweep}/{state}: objective error")
            weighted[sweep].append((weight, bounds))
        weighted["unshared"].append((weight, intended["unshared"]))
    # Also retain the sum of the statewise worst magnitudes. No cancellation
    # between signed extremes can rescue the unshared gate.
    totals = {key: dict(error_interval=[math.fsum(w*b["error_interval"][i] for w, b in rows)
                                       for i in (0, 1)],
                        worst=math.fsum(w*b["worst"] for w, b in rows))
              for key, rows in weighted.items()}
    if not strictly_below(totals["unshared"]["worst"], .010):
        failures.append(f"K={k}: weighted unshared objective error")
    return dict(states=states, weighted=totals)


def _partial_objective(groups, sweep, k, failures):
    """This same-sweep combination remains mandatory in every completed day."""
    cells = {label: values for (_, label), values in groups.items() if label.endswith("/cell")}
    states, weighted = {}, []
    for state, (x, mode, remedy, weight) in _STATES.items():
        interval = _contrast(cells, x, mode, remedy, k, sweep, sweep, sweep, sweep, "error_interval")
        worst = max(map(abs, interval))
        states[state] = dict(error_interval=interval, worst=worst)
        weighted.append(weight * worst)
        if not strictly_below(worst, .010):
            failures.append(f"K={k}/{sweep:+d}/{state}: objective error")
    weighted_worst = math.fsum(weighted)
    if not strictly_below(weighted_worst, .010):
        failures.append(f"K={k}/{sweep:+d}: weighted objective error")
    return dict(sweep=sweep, states=states, weighted_worst=weighted_worst)


def _evaluate(block, rows, knots, complete, opening=None):
    if block not in ("B2", "B3"):
        raise ValueError("Held-out B255 day required")
    failures = []
    report = dict(**HOLDS, block=block, complete=complete, passed=False, failures=failures)
    illuminated = [r for r in rows if r.get("label") != "blank"]
    # Freeze the entire prediction vector before consulting even one VIS outcome.
    predictions = tuple(_blind(row, knots) for row in illuminated)
    try:
        if not rows:
            raise ValueError("No evaluator rows")
        requests = (0, 1) if complete else (rows[0]["request"],)
        if len(rows) != sum((176, 160)[q] for q in requests):
            raise ValueError("Incomplete evaluator request")
        start = 0
        for q in requests:
            end = start + (176, 160)[q]
            opening = validate_request(block, q, rows[start:end], opening)
            start = end
        groups = _join(illuminated, predictions, failures)
    except (ValueError, KeyError, IndexError, TypeError):
        failures.append("Invalid evaluator request or missing nominal partner")
        return dict(report, loss_interval=[0., 1.])
    report["rows"] = [r for scores in groups.values() for r in scores]
    report["cells"], report["roles"] = _screen_groups(block, groups, failures, complete)
    if complete:
        report["D_lock"] = {str(k): _objective(groups, k, failures) for k in (1, 12)}
    else:
        sweep = (1 if block == "B2" else -1) * (1 if requests[0] == 0 else -1)
        report["D_lock_partial"] = {str(k): _partial_objective(groups, sweep, k, failures) for k in (1, 12)}
        report["missing_sweeps"] = [f"{-sweep:+d}"]
    report["passed"] = not failures
    return report


def evaluate_sweep(block: str, rows: list[dict], knots, *, opening=None) -> dict:
    """A passing request permits continuation only. Cross-sweep checks remain open."""
    return _evaluate(block, rows, knots, False, opening)


def evaluate_day(block: str, rows: list[dict], knots) -> dict:
    report = _evaluate(block, rows, knots, True)
    if report["passed"]:
        report.update(raw_sha256=digest(rows), plan_sha256=digest(plans()[block]))
    return report


def day_digest(report):
    """Bind the evaluator output independently of any additional replay diagnostics."""
    return digest({key: report[key] for key in DAY_FIELDS})


def _day_changes(b2, b3):
    def delta(a, b):
        return b - a if a is not None and b is not None else None

    changes = {field: {key: delta(value["mean"], b3[field][key]["mean"])
                       for key, value in b2[field].items()} for field in ("cells", "roles")}
    objectives = {}
    for k in ("1", "12"):
        first, second = b2["D_lock"][k], b3["D_lock"][k]
        objectives[k] = by_state = {}
        for state, (_, _, remedy, _) in _STATES.items():
            a, b = (day["states"][state][str(remedy)] for day in (first, second))
            by_state[state] = {s: b["shared"][s]["worst"] - item["worst"] for s, item in a["shared"].items()}
        by_state["weighted_unshared"] = (second["weighted"]["unshared"]["worst"]
                                         - first["weighted"]["unshared"]["worst"])
    return dict(changes, worst_error=objectives)


def evaluate_days(b2_result, b3_result, *, receipts=None) -> dict:
    """Issue a two-day flag only for separately reconciled observations in one journal."""
    from .bridge_ledger import verify_day_receipts

    failures = {}
    complete = True
    for name, result in (("B2", b2_result), ("B3", b3_result)):
        if (result.get("block") != name or result.get("complete") is not True
                or len(result.get("cells", {})) != 28 or len(result.get("roles", {})) != 8
                or set(result.get("D_lock", {})) != {"1", "12"}):
            complete = False
            failures[name] = result.get("failures") or ["Incomplete day screen"]
        elif result.get("passed") is not True or result.get("failures") != []:
            failures[name] = result.get("failures") or ["Failed day screen"]
    if not failures:
        try:
            verify_day_receipts(receipts, b2_result, b3_result)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            failures["provenance"] = ["Missing or inconsistent B1/B2/B3 receipts"]
    report = dict(**HOLDS, passed=not failures, failures=failures)
    if complete and "provenance" not in failures:
        try:
            report["B3_minus_B2"] = _day_changes(b2_result, b3_result)
        except (KeyError, TypeError, AttributeError, IndexError):
            failures["comparison"] = ["Incomplete day contrasts"]
            report["passed"] = False
    if not failures:
        report.update(b255_evaluator_screen_passed=True,
                      receipts_sha256={block: receipts[block]["receipt_sha256"] for block in ("B1", "B2", "B3")})
    return report
