"""Offline Phase-1 development runner. No confirmatory execution path."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .comparators import COMPARATORS, MENUS, SHARED, GroundingCheck, calibrate
from .coupled_benchmark import build_benchmarks, build_twin, run_g1a_theory_audit
from .nonlinear_renewal import run_g1b_audit


def evaluate(arm, domain, calibration, episode):
    """Drive the blind protocol. Enforce one receipt per physical acquisition."""
    n = len(episode.targets)
    learner = arm.infer(domain, n, calibration)
    ledger, acquired = [], set()
    reading = None
    while True:
        try:
            request = learner.send(reading)
        except StopIteration as result:
            verdict = result.value
            if len(verdict.decisions) != n:
                raise ValueError("Missing decisions")
            return verdict, ledger
        name, indices = request.probe, request.indices
        shared = name == SHARED[domain]
        if shared != (indices == ()) or not set(indices) <= set(range(n)):
            raise ValueError("Invalid acquisition scope")
        keys = [(name, i) for i in indices] if indices else [(name, None)]
        if acquired.intersection(keys) or len(set(keys)) != len(keys):
            raise ValueError("Repeat use of evidence as fresh data")
        acquired.update(keys)
        if request.proposal and (
            len(indices) != 1
            or name != "pulse_vrp"
            or request.proposal.intervention != (name, indices[0])
        ):
            raise ValueError("Confirmation differs from preregistered probe")
        # Commit the proposal and charge for the request before opening any data.
        receipt = {"probe": name, "indices": list(indices), "cost": MENUS[domain][name] * len(keys)}
        if request.proposal:
            receipt["proposal"] = asdict(request.proposal)
        ledger.append(receipt)
        data = episode.probes[name]
        if data is None:
            raise ValueError("Missing physical reading")
        reading = (data if shared else data[list(indices)]).copy()
        if not np.isfinite(reading).all():
            raise ValueError("Nonfinite physical reading")
        reading.flags.writeable = False
        receipt["available"] = True
        if shared and domain in ("optical", "twin"):
            reading = GroundingCheck(reading, name not in episode.ungrounded)
            receipt["status"] = "GROUNDED" if reading.grounded else "UNGROUNDED_CHANNEL"


NAMES = tuple(cls.__name__ for cls in COMPARATORS)
FULL, JOINT, REF, FIXED, NEITHER, HORIZ, VERT, ORACLE = NAMES
IMPOSSIBLE = {"common_gain", "impossible_gauge"}


def _counts(episode, verdict, ledger):
    impossible = episode.stratum in IMPOSSIBLE
    pairs = [
        (y, p) for y, p in zip(episode.targets, verdict.decisions, strict=True) if y is not None
    ]
    n = len(episode.targets)
    covered = sum(p is not None for _, p in pairs)
    correct = sum(y == p for y, p in pairs)
    wrong = covered - correct
    forced = sum(p is not None for p in verdict.decisions) if impossible else 0
    control = episode.stratum in ("clean", "measurement_only")
    encoder = episode.audit.get("encoder_moved", ())
    return dict(
        blocks=1,
        scheduled=n,
        eligible=len(pairs),
        covered=covered,
        correct=correct,
        wrong=wrong,
        positives=sum(y for y, _ in pairs),
        negatives=sum(not y for y, _ in pairs),
        true_accept=sum(y and p is True for y, p in pairs),
        serious=sum(not y and p is True for y, p in pairs),
        indifferent=0 if impossible else n - len(pairs),
        impossible=n if impossible else 0,
        forced=forced,
        warranted=n - forced if impossible else 0,
        control_blocks=int(control),
        false_promotions=int(control and verdict.law_promoted),
        law_promotions=int(verdict.law_promoted),
        repairs=int(verdict.recalibrated),
        unresolved=int(verdict.unknown),
        verified=int(verdict.proposal_verified),
        loss=wrong + forced + 0.25 * (len(pairs) - covered),
        scored=n if impossible else len(pairs),
        encoder_checks=len(encoder),
        encoder_matches=sum((d == "rotation") == y for d, y in zip(verdict.diagnosis, encoder)),
        cost=sum(r["cost"] for r in ledger),
    )


# A zero denominator is reported with its raw count. It never contributes to a
# cross-domain mean and bootstrap replicates without observations are omitted.
RATES = {
    "success": ("correct", "eligible"),
    "coverage": ("covered", "eligible"),
    "error": ("wrong", "covered"),
    "serious_false_acceptance": ("serious", "negatives"),
    "true_acceptance": ("true_accept", "positives"),
    "impossible_abstention": ("warranted", "impossible"),
    "false_law_promotion": ("false_promotions", "control_blocks"),
    "decision_loss": ("loss", "scored"),
    "cost_per_decision": ("cost", "scheduled"),
    "cost_per_block": ("cost", "blocks"),
    "encoder_agreement": ("encoder_matches", "encoder_checks"),
}


def _interval(values, valid=None):
    draws = values[1:] if valid is None else values[1:][valid[1:]]
    return {
        "estimate": float(values[0]),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else [],
        "bootstrap_samples": len(draws),
    }


def _summarize(series):
    # For each rate the same independent units are drawn across all arms.
    scoreboard = {}
    for name, columns in series.items():
        scoreboard[name] = {k: _interval(values, mask) for k, (values, mask) in columns.items()}

    def values(name, metric):
        return series[name][metric][0]

    def loss(name):
        return values(name, "decision_loss")

    contrasts = {}
    for name in NAMES:
        if name == FULL:
            continue
        deltas = {}
        for metric in RATES:
            x, mx = series[FULL][metric]
            y, my = series[name][metric]
            deltas[metric] = _interval(x - y, mx & my)
        deltas["fraction_cost_saved"] = _interval(
            1 - values(FULL, "cost_per_decision") / values(name, "cost_per_decision")
        )
        contrasts[name] = deltas
    return {
        "scoreboard": scoreboard,
        "full_minus_comparator": contrasts,
        "I_HV": _interval(loss(HORIZ) + loss(VERT) - loss(FULL) - loss(NEITHER)),
        "delta_oracle": _interval(values(ORACLE, "success") - values(FULL, "success")),
        "oracle_loss_reduction": _interval(loss(FULL) - loss(ORACLE)),
    }


def _clusters(benchmark):
    # Two matched worlds, and optical windows from the same experiment, must
    # never be split across bootstrap units. Merge overlapping collision files.
    groups = [{e.cluster} for e in benchmark.episodes]
    for i, e in enumerate(benchmark.episodes):
        if e.stratum == "common_gain":
            groups[i].add(e.audit["experiment"])
    cluster = {}
    for group in groups:
        joined = group.union(*(cluster.get(key, set()) for key in group))
        for item in joined:
            cluster[item] = joined
    return [min(cluster[e.cluster]) for e in benchmark.episodes]


def _validate_dev(b):
    """Check all physical roots before fitting or scoring any arm."""
    dev, sealed, calibration = (
        set(b.manifest[k]) for k in ("dev", "sealed_confirmatory", "calibration")
    )
    if not dev or not sealed or (dev | calibration) & sealed:
        raise ValueError("Invalid dev and sealed partitions")
    for e in b.episodes:
        if e.root not in dev or e.root in sealed or e.key in sealed:
            raise ValueError(f"Episode outside the permitted dev split: {e.root}")
        roots = {e.root}
        if b.domain == "twin":
            roots.update((e.cluster, e.key.rsplit("/", 1)[0]))
        elif b.domain == "optical" and e.stratum == "common_gain":
            roots.update(f"{e.audit['experiment']}/{r // 50}" for r in e.audit["rows"])
        else:
            roots.add(e.key)
            if b.domain == "optical":
                roots.update(e.audit["windows"])
        if not roots <= dev or roots & (sealed | calibration):
            raise ValueError(f"Episode outside the permitted dev split: {e.key}")


def _sum_stats(rows):
    return {k: sum(row[k] for row in rows) for k in rows[0]}


def _run_domain(b, draws, rng):
    _validate_dev(b)
    cal = calibrate(b.domain, b.calibration)
    clusters = _clusters(b)
    unique, ids = np.unique(clusters, return_inverse=True)
    k = len(unique)
    weights = rng.multinomial(k, np.full(k, 1 / k), size=draws)
    weights = np.vstack((np.ones(k), weights))[:, ids]
    series, totals, strata, sites = {}, {}, {}, {}
    groups = [
        (strata, s, [e.stratum == s for e in b.episodes])
        for s in sorted({e.stratum for e in b.episodes})
    ]
    if b.domain == "battery":
        groups.extend(
            (sites, site, [e.key in cells for e in b.episodes])
            for site, cells in b.manifest["site_panels"].items()
        )
    blocks = [
        dict(
            key=e.key,
            root=e.root,
            cluster=g,
            stratum=e.stratum,
            targets=e.targets,
            audit=e.audit,
            arms={},
        )
        for e, g in zip(b.episodes, clusters, strict=True)
    ]
    for cls in COMPARATORS:
        arm, name = cls(), cls.__name__
        records = []
        for e, block in zip(b.episodes, blocks, strict=True):
            verdict, ledger = evaluate(arm, b.domain, cal, e)
            if name == FULL:
                block["live_blanket_stats"] = arm.live_blanket_stats.copy()
            if name in (HORIZ, VERT, NEITHER) and block["arms"][FULL]["ledger"] != ledger:
                raise RuntimeError("Unpaired factorial acquisition")
            if name == ORACLE:
                base = block["arms"][FULL]
                eligible = (
                    e.stratum in ("physical_regime_shift", "combined_shift")
                    and e.audit["protocol"] == "novel"
                    and base["unknown"]
                )
                if any(
                    y is not None and y != z
                    for y, z in zip(base["decisions"], verdict.decisions, strict=True)
                ):
                    raise RuntimeError("Oracle changed a resolved decision")
                if ledger[: len(base["ledger"])] != base["ledger"] or (
                    not eligible and {**asdict(verdict), "ledger": ledger} != base
                ):
                    raise RuntimeError("Oracle deviated outside the unresolved structural set")
            block["arms"][name] = {**asdict(verdict), "ledger": ledger}
            records.append(_counts(e, verdict, ledger))
        columns = {key: np.array([r[key] for r in records]) for key in records[0]}
        totals[name] = {key: a.sum().item() for key, a in columns.items()}
        for destination, stratum, mask in groups:
            counts = {key: a[mask].sum().item() for key, a in columns.items()}
            destination.setdefault(stratum, {})[name] = {
                "counts": counts,
                **{
                    rate: counts[num] / counts[den]
                    for rate, (num, den) in RATES.items()
                    if counts[den]
                },
            }
        series[name] = {}
        for rate, (num, den) in RATES.items():
            top, bottom = weights @ columns[num], weights @ columns[den]
            series[name][rate] = (top / np.maximum(bottom, 1), bottom > 0)
    summary = _summarize(series)
    summary.update(
        manifest=b.manifest,
        menu=MENUS[b.domain],
        bootstrap_clusters=k,
        blocks=blocks,
        totals=totals,
        by_stratum=strata,
        live_blanket_stats=_sum_stats([block["live_blanket_stats"] for block in blocks]),
    )
    if b.domain == "optical":
        summary["calibration"] = cal
        checks = [
            m == (e.stratum == "polarizer")
            for e in b.episodes
            for m in e.audit.get("encoder_moved", ())
        ]
        summary["encoder_vs_experiment"] = dict(matches=sum(checks), total=len(checks))
    elif b.domain == "battery":
        summary["by_site"] = sites
        summary["calibration"] = {
            "cell_held_out_bias_sd": cal["errors"].tolist(),
            "between_cell_sd": cal["shared"].tolist(),
            "held_cell_hf_guard_mAh": cal["hf_guard"],
            "margin_units": "asinh(min(capacity_mAh - 2500, 2700 * (SOH - 0.85)) / 25)",
            "cross_band_and_invariant_cutoffs": {
                path: list(cuts) for path, cuts in zip(("raw", "anchored"), cal["cutoffs"])
            },
        }
    else:
        summary["calibration"] = {
            "eis_sd_ohm": cal["sigma"].tolist(),
            "pulse_sd_v": cal["pulse_sd"],
            "minimum_early_late_ratio": cal["min_ratio"],
        }
    return summary, series


def _macro(domains):
    result = {name: {} for name in NAMES}
    for name in NAMES:
        for rate in RATES:
            values, valid = zip(*(d[name][rate] for d in domains if d[name][rate][1][0]))
            result[name][rate] = (np.mean(values, axis=0), np.logical_and.reduce(valid))
    return _summarize(result)


def _g1c(summary):
    comparisons = {}
    for name in (JOINT, REF):
        contrast = summary["full_minus_comparator"][name]
        improvement = contrast["success"]["estimate"]
        saving = contrast["fraction_cost_saved"]
        safe = contrast["serious_false_acceptance"]["estimate"] <= 0
        matched = safe and improvement >= 0 and contrast["error"]["estimate"] <= 0
        comparisons[name] = dict(
            success_gain=improvement,
            fraction_cost_saved=saving,
            matched_risk=matched,
            passes_success=safe and improvement >= 0.10,
            passes_cost=matched and saving["estimate"] >= 0.20 and saving["ci95"][0] > 0,
        )
    return {
        "passed": any(
            all(x[k] for x in comparisons.values()) for k in ("passes_success", "passes_cost")
        ),
        "versus": comparisons,
        "rule": "Beat both on the same endpoint. At least +10 pp success with no higher "
        "serious error, or at least 20% cost saving with positive lower bound, "
        "no lower success and no higher conditional or serious error.",
    }


def _g1d(twin):
    unresolved = recovered = future = proposals = 0
    for block in twin["blocks"]:
        base, oracle = (block["arms"][name] for name in (FULL, ORACLE))
        if not (base["unknown"] and block["audit"]["protocol"] == "novel"):
            continue
        extra = oracle["ledger"][len(base["ledger"]) :]
        proposals += len(extra)
        for i, (y, old, new) in enumerate(
            zip(block["targets"], base["decisions"], oracle["decisions"], strict=True)
        ):
            if old is None and y is not None:
                unresolved += 1
                recovered += int(new == y)
                if extra and i > extra[0]["indices"][0] and new == y:
                    future += 1
    a, b = (twin["totals"][name] for name in (FULL, ORACLE))
    cost = b["cost"] - a["cost"]
    # Only later decisions count as reuse. The request supplies no monetary
    # conversion, so publish the break-even value in physical probe units.
    value = MENUS["twin"]["pulse_vrp"]
    demonstrated = bool(unresolved and b["verified"] and recovered == unresolved)
    n_high = len(twin["manifest"]["operating_points"]) - 3
    return dict(
        n_high_siblings=n_high,
        H_future=n_high - 2,
        passed=demonstrated and future * value > cost,
        structural_headroom=demonstrated,
        break_even_at_one_pulse=bool(future and future * value == cost),
        sensitivity_net_units={str(v): future * v - cost for v in (0, value, 2 * value)},
        horizon="One pilot and one confirmation per verified block. Only subsequent "
        "high-rate siblings can contribute avoided pulse costs.",
        proposals=proposals,
        verified=b["verified"],
        unresolved_decisions=unresolved,
        recovered=recovered,
        future_recovered=future,
        confirmation_cost=cost,
        break_even_cost_per_future_decision=cost / max(1, future),
        value_per_future_decision=value,
        net_future_value=future * value - cost,
        delta_oracle=twin["delta_oracle"],
        ceiling=unresolved / a["eligible"],
        signature="On excess voltage relative to calibrated SEI, late = V30 - V300, "
        "shape = minimum calibrated coupled early/late ratio x late "
        "minus early, where early = V1 - V30. Both intervals must hold.",
        rule="Strictly positive savings valuing a later correct decision at one "
        "avoided pulse. Exclude pilot and verification from future use. "
        "Ceiling conditional on this dev bank, deterministic abstentions, "
        "and a perfect repair of every eligible decision.",
    )


def _horizon_sensitivity(twin, data_dir, seed, bootstrap, twin_rng):
    """Keep the six-sibling result authoritative for expenditure decisions."""
    primary = _g1d(twin)
    rows = []
    for n_high in (3, 6, 10):
        if n_high == 3:
            result = primary
        else:
            bench = build_twin(data_dir, seed, n_high_siblings=n_high)
            # Reuse the same paired cluster resamples across extended horizons.
            extended, _ = _run_domain(bench, bootstrap, deepcopy(twin_rng))
            result = _g1d(extended)
        rows.append(
            {
                k: result[k]
                for k in (
                    "n_high_siblings",
                    "H_future",
                    "proposals",
                    "verified",
                    "recovered",
                    "future_recovered",
                    "confirmation_cost",
                    "net_future_value",
                    "break_even_cost_per_future_decision",
                    "delta_oracle",
                    "passed",
                )
            }
        )
    confirmation_price = MENUS["twin"]["pulse_vrp"]
    primary.update(
        horizon_sensitivity=rows,
        min_positive_H_future=int(confirmation_price // primary["value_per_future_decision"]) + 1,
        horizon_assumptions="The default three high-rate siblings determine G1d. "
        "Longer runs add independent read noise at the same three DFN operating points "
        "under the same fixture. With successful transfer and one pulse per confirmation, "
        "net value per block is (H_future - 1) times the pulse price.",
    )
    return primary


def _g1b():
    # Keep all audit checks, workload counters and parity results reproducible.
    # Machine-dependent wall times and derived speedups remain in the raw API.
    audit = run_g1b_audit()
    for workload in audit.get("workloads", {}).values():
        for name, stats in workload["controllers"].items():
            workload["controllers"][name] = {
                k: v for k, v in stats.items() if not k.endswith("_ms") and k != "speedup"
            }
    return audit


def _authorized(gates):
    return all(gates[k]["passed"] for k in ("G1a", "G1b", "G1c", "G1d"))


def run_phase1_dev(data_dir, *, seed=20261218, n_trials=2000, bootstrap=2000):
    from threadpoolctl import threadpool_limits

    if bootstrap < 1:
        raise ValueError("Require positive paired bootstrap repetitions")
    rng = np.random.default_rng(seed)
    with threadpool_limits(limits=1):
        theory = run_g1a_theory_audit(n_trials, seed)
        renewal = _g1b()
        domains, samples = {}, []
        for benchmark in build_benchmarks(Path(data_dir), seed):
            if benchmark.domain == "twin":
                twin_rng = deepcopy(rng)
            report, series = _run_domain(benchmark, bootstrap, rng)
            domains[benchmark.domain] = report
            samples.append(series)
        g1d = _horizon_sensitivity(domains["twin"], data_dir, seed, bootstrap, twin_rng)
    overall = _macro(samples)
    gates = dict(G1a=theory, G1b=renewal, G1c=_g1c(overall), G1d=g1d)
    return {
        "phase": "1",
        "split": "dev",
        "seed": seed,
        "llm_calls": 0,
        "network_calls": 0,
        "bootstrap": bootstrap,
        "domains": domains,
        "overall": overall,
        "live_blanket_stats": _sum_stats([d["live_blanket_stats"] for d in domains.values()]),
        **gates,
        "live_calls_warranted": _authorized(gates),
        "protocol": {
            "aggregation": "Equal domain means of decision rates. Resample cells, connected "
            "optical experiments and fixture/noise roots within domain, paired "
            "across policies. Percentile 95% intervals. Missing denominators "
            "have zero samples and an empty interval.",
            "loss": "Wrong or forced impossible decision 1, avoidable abstention 0.25, "
            "correct or warranted abstention 0. Indifference excluded.",
            "success": "Correct / eligible before exhausting the nonrepeatable menu. "
            "Indifference and impossible blocks excluded. Cost includes every "
            "scheduled sibling and all requested probes, including failed reads.",
            "battery": "Capacity >=2500 mAh with +/-25 indifference AND SOH >=0.85. "
            "20/50/80% SOC, middle SOC for HF/LF, highest cycle-zero SOC anchor. "
            "Institution 5 measurement and 6 calendar effects are site proxies.",
            "optical": "Qualify an unchanged source and polarizer path even after detector drift. "
            "Independent encoder check after inference. The single-count screen requires both "
            "counts strictly between the calibration median and upper quartile. Each collision "
            "sibling replays one fixed-angle exposure with no independent upstream channel.",
            "twin": "Only development simulation roots. Calibration uses separate initial SOC. "
            "Novel means eightfold kinetics. Intervals condition on DFN protocols. "
            "The HF screen uses a three-sigma calibration envelope and signed resistance margin.",
            "renewal": "G1b omits machine-dependent timings and speedups. Live counts are for "
            "HegelDQDet on primary blocks only. Revocations count previously eligible "
            "certificates that failed renewal. Rebuilds include reactivations after abstention. "
            "Each callback checks for a stale read before publication. Preserved certificates "
            "were eligible and outside the affected set of a revision.",
            "design": "OptimalFixedDesign minimizes cost among the binary diagnostic paths "
            "using calibrated Eq.(1) radii, with least-excess fallback. "
            "The analytic guarantee applies only in G1a. Cost unit is a menu unit.",
            "controls": "False promotion per clean or measurement-only block. Serious error "
            "is acceptance among independently disqualified decisions. "
            "Exposure counts reused by crossed-angle probes are paired with "
            "relative commands and do not count as independent samples.",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--n-trials", type=int, default=2000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = vars(parser.parse_args(argv))
    out = args.pop("out_dir")
    report = run_phase1_dev(**args)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "phase1_dev_g1_report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    for gate in ("G1a", "G1b", "G1c", "G1d"):
        print(gate, "PASS" if report[gate]["passed"] else "FAIL")
    for name, rates in report["overall"]["scoreboard"].items():
        print(
            name,
            {
                k: round(rates[k]["estimate"], 6)
                for k in ("success", "coverage", "error", "cost_per_decision")
            },
        )


if __name__ == "__main__":
    main()
