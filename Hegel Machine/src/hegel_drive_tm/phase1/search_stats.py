"""Phase 1C paired inference. Schedules are repeated measurements on donors.

Every allocated opportunity, including an unsuccessful search, contributes
to rate denominators and cost. The paired bootstrap resamples parent trips
and preserves all their blocks and arm outcomes together.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from ..blocks import STRATA
from ..verifier import TOLERANCES
from .search_compare import ADDRESS_ARMS, ARMS, GROUPS, SCALES, SCHEDULES

ENDPOINTS = ("W_collision", "B_collision", "W_task", "B_task")
CONTROLS = ("F_chart", "F_template")
LOCK = dict(
    seed=20261221, draws=10000, alpha=.05,
    unit="paired parent trip, opportunity-weighted rate delta H minus control",
    family="two contrasts vs F_chart and F_template per schedule, panel, mode and endpoint",
    inference="two-sided centered bootstrap, Holm step-down tests at zero",
    holm_ci95="invert each Holm test with the other contrast tested at zero",
    simultaneous_ci95="conservative joint rectangle using both first-step bounds",
    matched_calls="completed rows in allocation order through cheapest arm's total dynamics + geometry",
    cpu="all arm process time including failed attempts, refined audit and scored probes",
)


def _ratio(value, denominator):
    return float(value / denominator) if denominator else None


def _paired_rows(rows, arms):
    grouped = {arm: [] for arm in arms}
    for row in rows:
        grouped[row["arm"]].append(row)
    reference = [(r["token"], r["parent"], r["stratum"]) for r in grouped[arms[0]]]
    if len({key[0] for key in reference}) != len(reference):
        raise ValueError("duplicate donor in paired search")
    for sample in grouped.values():
        if [(r["token"], r["parent"], r["stratum"]) for r in sample] != reference:
            raise ValueError("unpaired or reordered search opportunities")
    return grouped


def _costs(rows):
    calls = {key: sum(r["calls"][key] for r in rows) for key in ("dynamics", "geometry")}
    return dict(cpu_s=sum(r["cpu_s"] for r in rows), calls=calls,
                simulator_calls=sum(calls.values()), invalid=sum(r["invalid"] for r in rows),
                generation_cpu_s=sum(r["generation_cpu_s"] for r in rows),
                audit_cpu_s=sum(r["audit_cpu_s"] for r in rows),
                planner_evaluations=sum(r["planner_evaluations"] for r in rows),
                statuses=dict(Counter(a["status"] for r in rows for a in r["attempts"])))


def _address_rates(rows):
    n = sum(r["n"] for r in rows)
    return dict(requests=len(rows), n=n, rate=_ratio(n, len(rows)),
                cpu_per_verified_ms=_ratio(1000*sum(r["cpu_s"] for r in rows), n))


def _address(rows):
    def requested(row):
        attempt = next(iter(row["attempts"]), {})
        return attempt.get("query", {}).get("chart", "unknown")

    verified = [r for r in rows if r["n"]]
    residuals = {}
    for key in TOLERANCES:
        values = [r["residual"][key] for r in verified]
        residuals[key] = (dict(mean=float(np.mean(values)), p95=float(np.percentile(values, 95)),
                               maximum=float(max(values))) if values else None)
    return dict(**_address_rates(rows), **_costs(rows), verified_residuals=residuals,
                by_mechanism={name: _address_rates([r for r in rows if r["stratum"] == i])
                              for i, name in enumerate(STRATA)},
                by_chart={c: _address_rates([r for r in rows if requested(r) == c])
                          for c in sorted({requested(r) for r in rows})})


def _counts(rows, keys=ENDPOINTS):
    return {key: sum(int(r[key]) for r in rows) for key in keys}


def _yields(rows):
    return dict(blocks=len(rows), n=sum(r["n"] for r in rows), **_counts(rows))


def _matched(rows, budget):
    """No credit for partial blocks, no skipping expensive failures."""
    spent = 0
    for i, row in enumerate(rows):
        cost = sum(row["calls"].values())
        if spent + cost > budget:
            rows = rows[:i]
            break
        spent += cost
    return dict(budget=budget, spent=spent, **_yields(rows))


def _scales(rows):
    keys = ("B_collision", "B_task")
    output = {}
    for scale in map(str, SCALES):
        entries = [r["by_scale"][scale] for r in rows]
        by_mode = {m: _counts([r["by_mode"][m] for r in entries], keys) for m in GROUPS}
        output[scale] = dict(**_counts(entries, keys), by_mode=by_mode,
                             probe_cpu_s=sum(r["probe_cpu_s"] for r in entries))
    return output


def _discovery(rows, budget):
    result = _costs(rows)
    verified = [r for r in rows if r["n"]]
    result.update(_yields(rows))
    result.update(
        unique_histories=len({r["history_hash"] for r in verified}),
        chart_counts=dict(Counter(r["chart"] for r in verified)),
        hit_patterns={p: _yields([r for r in verified if r["hit_pattern"] == p])
                      for p in ("B0_only", "B1_only", "B0+B1", "none")},
        by_mechanism={name: _yields([r for r in rows if r["stratum"] == i])
                      for i, name in enumerate(STRATA)},
        by_mode={m: _counts([r["by_mode"][m] for r in rows]) for m in GROUPS},
        by_scale=_scales(rows), matched_calls=_matched(rows, budget),
        minimum_scale={k: dict(Counter(str(r["minimum_scale_" + k]) for r in rows
                                      if r["minimum_scale_" + k] is not None))
                       for k in ("collision", "task")},
        downstream_cpu_s=sum(r["downstream_cpu_s"] for r in rows),
    )
    for key in ("n", *ENDPOINTS):
        result[key + "_rate"] = _ratio(result[key], len(rows))
        result[key + "_per_cpu_s"] = _ratio(result[key], result["cpu_s"])
        result[key + "_parents"] = len({r["parent"] for r in rows if r[key]})
        result[key + "_mechanisms"] = len({r["stratum"] for r in rows if r[key]})
    return result


def _interval(delta, errors, alpha):
    # Invert the finite-sample corrected, absolute centered bootstrap test.
    rank = math.ceil((len(errors)+1)*(1-alpha)) - 1
    radius = float(np.partition(errors, rank)[rank])
    return [max(-1., delta-radius), min(1., delta+radius)]


def _holm(differences, weights, draws):
    """Two contrasts, shared draws, and a separate simultaneous rectangle.

    For a candidate value of contrast i, Holm rejects at alpha/2, or at
    alpha if the other zero-null already passes alpha/2. The latter bounds
    have a pointwise interpretation. Use the rectangle for joint coverage.
    """
    alpha = LOCK["alpha"]
    denominator = weights[draws].sum(axis=1)
    tests, errors = {}, {}
    for arm, counts in differences.items():
        delta = float(counts.sum() / weights.sum())
        absolute = np.abs(counts[draws].sum(axis=1) / denominator - delta)
        p = (1 + int(np.count_nonzero(absolute >= abs(delta)))) / (len(draws) + 1)
        errors[arm] = absolute
        tests[arm] = dict(count_delta=int(counts.sum()), rate_delta=delta, p=p,
                          simultaneous_ci95=_interval(delta, absolute, alpha/2))
    for arm, other in (CONTROLS, CONTROLS[::-1]):
        test = tests[arm]
        p, q = test["p"], tests[other]["p"]
        test["holm_p"] = min(1., max(p, 2*min(p, q)))
        level = alpha if q <= alpha/2 else alpha/2
        test["holm_ci95"] = _interval(test["rate_delta"], errors[arm], level)
    return {"H-" + arm: result for arm, result in tests.items()}


def _bootstrap(records):
    counts = Counter(r["parent"] for r in records["H"])
    parents = sorted(counts)
    output = dict(parents=len(parents), blocks=len(records["H"]))
    if len(parents) < 2:
        return dict(output, unavailable="fewer than two independent parents")
    weights = np.array([counts[p] for p in parents])
    draws = np.random.default_rng(LOCK["seed"]).integers(
        len(parents), size=(LOCK["draws"], len(parents)))
    for mode in ("joint", *GROUPS):
        output[mode] = {}
        for key in ENDPOINTS:
            totals = {}
            for arm in ("H", *CONTROLS):
                by_parent = Counter(r["parent"] for r in records[arm]
                                    if (r if mode == "joint" else r["by_mode"][mode])[key])
                totals[arm] = np.array([by_parent[p] for p in parents])
            differences = {arm: totals["H"] - totals[arm] for arm in CONTROLS}
            output[mode][key] = _holm(differences, weights, draws)
    return output


def summarize(address_rows, discovery_rows):
    """Aggregate flat block records in the frozen allocation order."""
    requests = _paired_rows(address_rows, ADDRESS_ARMS)
    for group in zip(*requests.values()):
        queries = [a["query"] for r in group for a in r["attempts"] if "query" in a]
        if any(z != queries[0] for z in queries[1:]):
            raise ValueError("unpaired addressability targets")
    addressability = {arm: _address(rows) for arm, rows in requests.items()}
    discovery = {}
    for schedule in SCHEDULES:
        rows = [r for r in discovery_rows if r["schedule"] == schedule]
        panels = discovery[schedule] = {"bootstrap": {}}
        for name, selected in (("all", rows),
                               ("excluding_straight", [r for r in rows if r["stratum"] != 0])):
            records = _paired_rows(selected, ARMS)
            budget = min(sum(sum(r["calls"].values()) for r in sample) for sample in records.values())
            panels[name] = {arm: _discovery(sample, budget) for arm, sample in records.items()}
            panels["bootstrap"][name] = _bootstrap(records)
    return dict(addressability=addressability, discovery=discovery)
