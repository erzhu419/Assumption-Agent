"""M1 paired inference and evidence tables. Only source streams are independent."""

from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from functools import lru_cache
from itertools import product
from math import fsum, sqrt
from statistics import fmean

import numpy as np
from scipy.special import stdtrit

from .m14_m1_comparators import ABLATION_K_ARMS, NEGATIVE_CONTROL_ARMS, SOUND_K_ARMS
from .m14_m1_streams import MAIN_STREAM_IDS, SCALES, ZERO_DEMAND_IDS


_TREATMENT = "G_11_formal"
_PRIMARY = ("Flat-CAS", "Lazy_demand_only")
_SOUND = SOUND_K_ARMS + ABLATION_K_ARMS
_CONTROLS = _PRIMARY + tuple(a for a in _SOUND if a not in (*_PRIMARY, _TREATMENT))
_STRATA = ("overall", "historical", "interventional", "constructed")
_BUDGETS = (2, 4, 8, 16, None)
_WALL = (2., 4., 8., 16.)
_FRACTIONS = (.5, .75, 1.)
_UTILITY = "normalized_utility_u_tilde"
_TIMINGS = ("extract_sec", "index_build_sec", "invalidate_or_scan_sec", "schedule_sec",
            "lean_verify_sec", "journal_sec", "in_memory_publish_sec", "total_e2e_sec",
            "cpu_sec", "lean_cpu_sec", "peak_rss_kb", "lean_peak_rss_kb", "preprocess_sec",
            "cold_e2e_sec", "amortized_e2e_sec")
_COUNTS = ("total_ops", "demand_ops", "completeness_drain_ops", "failed_ops",
           "blocked_jobs", "unstarted_jobs", "quarantined_jobs", "blocked_or_skipped_jobs",
           "cas_cache_hits", "unsafe_publication_count")
_TOL = 1e-12


@lru_cache(maxsize=16)
def _draws(n):
    # Reuse the same deterministic cluster draws for every contrast of this size.
    sample = np.random.default_rng(20261217).integers(n, size=(10_000, n))
    bits = np.arange(1 << n)[:, None] >> np.arange(n)
    return sample, 1 - 2 * (bits & 1)


def paired_inference(diffs, cell_diffs=None, *, lower_is_better=False) -> dict:
    """Differences are treatment minus control, one per independent stream.

    The raw paired cells are used only for descriptive counts. For costs the
    favorable direction reverses, while the signed estimate keeps its units.
    """
    x = np.asarray(list(diffs), dtype=float)
    cells = x if cell_diffs is None else np.asarray(list(cell_diffs), dtype=float)
    n = len(x)
    if n > 16 or not np.isfinite(x).all() or not np.isfinite(cells).all():
        raise ValueError("M1 requires finite differences and at most 16 streams")
    result = dict(n_streams=n, n_cells=len(cells), mean_diff=None, sd_diff=None,
                  paired_t_ci_95=None, bootstrap_ci_95=None, exact_sign_flip_p_value=None,
                  lower_is_better=lower_is_better, verdict="NULL_OR_INCONCLUSIVE")
    for level, values in (("stream", x), ("cell", cells)):
        signed = -values if lower_is_better else values
        result[level + "_wins"] = int((signed > _TOL).sum())
        result[level + "_ties"] = int((abs(signed) <= _TOL).sum())
        result[level + "_losses"] = int((signed < -_TOL).sum())
    if not n:
        return result
    sample, signs = _draws(n)
    mean = fmean(x)
    boot = np.quantile(x[sample].mean(axis=1), [.025, .975]).tolist()
    # Allow summation roundoff at the observed boundary, including both signs.
    threshold = abs(fsum(x)) - n * np.finfo(float).eps * fsum(abs(x))
    p = float(np.mean(abs((signs * x).sum(axis=1)) >= threshold))
    result.update(mean_diff=mean, bootstrap_ci_95=boot, exact_sign_flip_p_value=p)
    if n > 1:
        sd = float(x.std(ddof=1))
        margin = float(stdtrit(n - 1, .975)) * sd / sqrt(n)
        result.update(sd_diff=sd, paired_t_ci_95=[mean - margin, mean + margin])
        if p <= .05 and (min(mean - margin, boot[0]) > 0 or max(mean + margin, boot[1]) < 0):
            result["verdict"] = "WIN" if (mean < 0) == lower_is_better else "LOSS"
    if result["stream_ties"] == n:
        result["verdict"] = "TIE"
    return result


def _row(row):
    return asdict(row) if is_dataclass(row) else row


def _key(row):
    return row["stream_id"], row["scale_m"], row["budget"]


def _lookup(mapping, key):
    # JSON serializes float keys as strings.
    return mapping.get(key, mapping.get(str(key), mapping.get(f"{key:g}")))


def _hit(row, target):
    """Only a recorded publication can establish a positive first crossing."""
    for ops, _, seconds, value in row.get("op_trace", ()):
        if value >= target - _TOL:
            return ops, seconds
    return None


def _times(row):
    times = dict(row.get("stage_timings", {}))
    if "total_e2e_sec" in times and "preprocess_sec" in times:
        times["cold_e2e_sec"] = times["total_e2e_sec"] + times["preprocess_sec"]
        times["amortized_e2e_sec"] = times["total_e2e_sec"] + times["preprocess_sec"] / len(_BUDGETS)
    return times


def _measures(left, right):
    yield _UTILITY, left[_UTILITY], right[_UTILITY]
    for t in _WALL:
        yield (f"fixed_wall_u_tilde_{t:g}s",
               _lookup(left.get("fixed_wall_u_tilde", {}), t),
               _lookup(right.get("fixed_wall_u_tilde", {}), t))
    common = min(left[_UTILITY], right[_UTILITY])
    for f in _FRACTIONS:
        hits = [_hit(r, f * common) if common > 0 else None for r in (left, right)]
        for j, quantity in enumerate(("ops", "e2e_wall_sec")):
            metric = f"{quantity}_at_matched_utility_{f:.2f}"
            costs = tuple(h[j] if h else None for h in hits)
            yield metric, *costs
            # A zero target is already reached at time zero before any work.
            # A missing positive crossing must never become a zero-cost tie.
            yield metric + "_complete_grid", *((0, 0) if common == 0 else costs)
    a, b = _times(left), _times(right)
    for metric in _TIMINGS:
        yield metric, a.get(metric), b.get(metric)
    yield "total_ops", left.get("total_ops"), right.get("total_ops")


def _contrasts(index, keys):
    """Cluster after matching on stream, query count and budget."""
    samples = defaultdict(lambda: defaultdict(list))
    n_zero_common = 0
    for key in keys:
        n_zero_common += min(r[_UTILITY] for r in index[key]) == 0
        for name, a, b in _measures(*index[key]):
            group = samples[name]
            if a is not None and b is not None:
                group[key[0]].append((a, b))
    result = {}
    for name, groups in samples.items():
        pairs = list(groups.values())
        cell_diffs = [a - b for group in pairs for a, b in group]
        costs = name != _UTILITY and not name.startswith("fixed_wall")

        def record(metric, values):
            result[metric] = paired_inference(
                (a - b for a, b in values), cell_diffs, lower_is_better=costs)
            result[metric].update(n_excluded=len(keys) - len(cell_diffs),
                                  treatment_mean=fmean(a for a, _ in values) if values else None,
                                  control_mean=fmean(b for _, b in values) if values else None)

        record(name, [(fmean(a), fmean(b)) for a, b in (zip(*g) for g in pairs)])
        if "_at_matched_utility_" in name:
            zero_exclusions = 0 if name.endswith("_complete_grid") else n_zero_common
            result[name].update(n_zero_common=n_zero_common,
                                n_missing_crossings=result[name]["n_excluded"] - zero_exclusions)
        if name in ("total_e2e_sec", "cold_e2e_sec"):
            quantiles = [np.quantile(group, [.5, .95], axis=0) for group in pairs]
            for i, label in enumerate(("median", "p95")):
                record(f"{name}_{label}", [q[i] for q in quantiles])
    return result


def _distribution(values):
    if not values:
        return dict(median=None, p95=None)
    median, p95 = np.quantile(values, [.5, .95]).tolist()
    return dict(median=median, p95=p95)


def _costs(rows):
    times = [_times(row) for row in rows]
    return dict(cells=len(rows), **{k: sum(r.get(k, 0) for r in rows) for k in _COUNTS},
                timings={k: _distribution([t[k] for t in times if k in t]) for k in _TIMINGS})


def _lake_table(layouts):
    builds = defaultdict(list)
    for row in layouts:
        strata = [row["population"]]
        if row["population"] != "zero_demand":
            strata.append("overall")
        for epoch in row["epochs"]:
            for state in ("cold", "warm"):
                if epoch.get(state):
                    for group in strata:
                        builds[group, state, epoch["epoch_index"]].append(epoch[state])
    return [
        dict(population=pop, arm="Lake_" + state, epoch=epoch, n=len(rows),
             failed=sum(not r["ok"] for r in rows),
             modules=sum(r["built_modules_count"] for r in rows),
             **{k: _distribution([r[k] for r in rows])
                for k in ("wall_sec", "cpu_sec", "peak_rss_kb")})
        for (pop, state, epoch), rows in sorted(builds.items())
    ]


def _exact_table(exact, index):
    rows = []
    for ref in exact:
        key = _key(ref)
        u = ref["exact_u_tilde"]
        values = {arm: index[arm][key][_UTILITY] for arm in _SOUND if key in index[arm]}
        greedy = values.get(_TREATMENT)
        pending = ref.get("initial_e1_pending_count")
        strict = ref.get("in_strict_v20_subset")
        if type(pending) is not int or pending < 0 or strict is not (pending <= 20):
            # Preserve partial evidence while withholding eligibility and G1.
            strict = None
        rows.append(dict(stream_id=key[0], scale_m=key[1], budget=key[2], exact_u_tilde=u,
                         initial_e1_pending_count=pending, in_strict_v20_subset=strict,
                         greedy_u_tilde=greedy, opportunity_loss=u - greedy if greedy is not None else None,
                         violations=[a for a, v in values.items() if v > u + _TOL]))
    return rows


def _exact_summary(rows):
    """Use identical cells for both means and the loss within each subset."""
    def summarize(group):
        paired = [r for r in group if r["opportunity_loss"] is not None]
        return dict(cells=len(group), compared_cells=len(paired),
                    violation_cells=sum(bool(r["violations"]) for r in group),
                    **{"mean_" + k: fmean(r[k] for r in paired) if paired else None
                       for k in ("exact_u_tilde", "greedy_u_tilde", "opportunity_loss")})

    full = [r for r in rows if r["scale_m"] == 16 and r["budget"] in _BUDGETS[:-1]]
    return dict(strict_v20=summarize([r for r in full if r["in_strict_v20_subset"]]),
                full_m16=summarize(full))


def _audit_table(audit, index):
    """Compare like-for-like cells under contention and isolated execution."""
    ratios = defaultdict(list)
    checks = {(r["arm"], _key(r)): r for r in audit}
    for arm, key in checks:
        if arm not in _CONTROLS:
            continue
        pair = [checks.get((a, key)) for a in (_TREATMENT, arm)]
        parallel = [index[a].get(key) for a in (_TREATMENT, arm)]
        if all(pair) and all(parallel):
            elapsed = [(a["stage_timings"]["total_e2e_sec"], c["stage_timings"]["total_e2e_sec"])
                       for a, c in (pair, parallel)]
            if all(c > 0 for _, c in elapsed):
                for population in ("overall", pair[0]["population"]):
                    ratios[population, arm, key[1], key[2]].append([a / c for a, c in elapsed])
    return [dict(population=population, control=control, scale_m=m, budget=b, pairs=len(values),
                 isolated=_distribution([a for a, _ in values]),
                 parallel=_distribution([a for _, a in values]))
            for (population, control, m, b), values in ratios.items()]


def _unlimited_row_passes(row):
    # Zero missing declarations alone cannot establish route equality.
    missing = row.get("unlimited_missing_by_epoch", {})
    return (bool(row.get("unlimited_oracle_pass"))
            and _lookup(missing, 1) == 0 and _lookup(missing, 2) == 0)


def _safety(index):
    grid = set(product(MAIN_STREAM_IDS, SCALES, _BUDGETS))
    unlimited = {key for key in grid if key[2] is None}
    passed, table = {}, {}
    for arm in _SOUND:
        rows = index[arm]
        passed[arm] = {key for key in unlimited if key in rows and _unlimited_row_passes(rows[key])}
        missing = {}
        for epoch in (1, 2):
            counts = [_lookup(rows[key].get("unlimited_missing_by_epoch", {}), epoch)
                      for key in unlimited if key in rows]
            missing[f"E{epoch}"] = sum(counts) if counts and None not in counts else None
        table[arm] = dict(cells=len(rows), grid_complete=rows.keys() == grid,
                          containment_failures=sum(not r["finite_oracle_pass"] for r in rows.values()),
                          unsafe=sum(r["unsafe_publication_count"] for r in rows.values()),
                          unlimited_missing_by_epoch=missing,
                          parity=f"{len(passed[arm])}/{len(unlimited)}")

    def total(arms):
        return f"{sum(len(passed[a]) for a in arms)}/{len(arms) * len(unlimited)}"

    shared = set.intersection(*(passed[a] for a in SOUND_K_ARMS))
    gates = dict(
        sound_k_unsafe_publications=sum(r["unsafe"] for r in table.values()),
        sound_k_unlimited_parity=f"{len(shared)}/{len(unlimited)}",
        sound_k_unlimited_total=total(SOUND_K_ARMS),
        ablation_unlimited_total=total(ABLATION_K_ARMS),
        sound_k_grid_complete=all(r["grid_complete"] for r in table.values()),
        sound_k_containment_failures=sum(r["containment_failures"] for r in table.values()),
        negative_control_exposed_faults=sum(r["unsafe_publication_count"]
                                            for a in NEGATIVE_CONTROL_ARMS for r in index[a].values()),
    )
    gates["k_pass"] = (gates["sound_k_grid_complete"]
                       and not gates["sound_k_unsafe_publications"]
                       and not gates["sound_k_containment_failures"]
                       and all(passed[a] == unlimited for a in _SOUND)
                       and gates["negative_control_exposed_faults"] > 0)
    return table, gates


def _within(rows, population):
    return [r for r in rows if population == "overall" or r["population"] == population]


def _negative_table(rows):
    by_stream = defaultdict(list)
    for row in rows:
        by_stream[row["stream_id"]].append(row)
    return {sid: dict(cells=len(group),
                      unsafe=sum(r["unsafe_publication_count"] for r in group),
                      containment_failures=sum(not r["finite_oracle_pass"] for r in group),
                      faults=dict(Counter(msg for r in group for msg in r.get("oracle_fault_messages", []))))
            for sid, group in sorted(by_stream.items())}


def _primary_verdicts(contrasts):
    outcomes = {}
    for control in _PRIMARY:
        overall = contrasts[control]["overall"]

        def verdict(metric):
            return overall.get(metric, {}).get("verdict", "NULL_OR_INCONCLUSIVE")

        outcomes[control] = {
            _UTILITY: verdict(_UTILITY),
            "e2e_wall_sec_at_matched_utility": {
                str(f): verdict(f"e2e_wall_sec_at_matched_utility_{f:.2f}") for f in _FRACTIONS},
            "ops_at_matched_utility": {
                str(f): verdict(f"ops_at_matched_utility_{f:.2f}") for f in _FRACTIONS},
            "fixed_wall_utility": {str(t): verdict(f"fixed_wall_u_tilde_{t:g}s") for t in _WALL},
        }
    return outcomes


def summarize_m1_campaign(cell_results, lake_results, exact_results, zero_demand_results,
                          single_thread_audit=None) -> dict:
    """Summarize full or partial evidence without imputing absent comparisons."""
    main, lake, exact, zero, audit = ([_row(r) for r in group] for group in (
        cell_results, lake_results, exact_results, zero_demand_results, single_thread_audit or ()))
    index = {a: {} for a in (*_SOUND, *NEGATIVE_CONTROL_ARMS)}
    sizes = {}
    streams = defaultdict(lambda: defaultdict(list))
    for r in main:
        arm = r["arm"]
        sid, m, b = key = _key(r)
        if sid in ZERO_DEMAND_IDS or r["population"] not in _STRATA[1:]:
            raise ValueError("Only main-grid populations enter paired inference")
        if key in index[arm]:
            raise ValueError(f"Duplicate cell for {arm} at {key}")
        index[arm][key] = r
        sizes[sid, m] = dict(stream_id=sid, population=r["population"], scale_m=m,
                             supporting=r.get("supporting_decl_count"), e2=r.get("workspace_decl_count_e2"))
        if b is not None and arm in _SOUND:
            streams[sid][arm].append(r[_UTILITY])
    means = {s: {a: fmean(v) for a, v in streams[s].items()} for s in sorted(streams)}
    contrasts = {}
    for control in _CONTROLS:
        keys = sorted(k for k in index[_TREATMENT].keys() & index[control].keys() if k[2] is not None)
        matched = {k: (index[_TREATMENT][k], index[control][k]) for k in keys}
        contrasts[control] = {
            p: _contrasts(matched, [k for k in keys if p == "overall" or matched[k][0]["population"] == p])
            for p in _STRATA
        }
    costs, curves = {}, []
    for pop in _STRATA:
        for scale, budget in product(SCALES, _BUDGETS[:-1]):
            by_arm = {}
            for arm in _SOUND:
                group = [r[_UTILITY] for r in _within(index[arm].values(), pop)
                         if r["scale_m"] == scale and r["budget"] == budget]
                if group:
                    by_arm[arm] = fmean(group)
            if by_arm:
                curves.append(dict(population=pop, scale_m=scale, budget=budget, utility=by_arm))
        costs[pop] = {}
        for arm in _SOUND:
            rows = _within(index[arm].values(), pop)
            if rows:
                costs[pop][arm] = _costs(rows)
    verdicts = _primary_verdicts(contrasts)
    adverse = any(
        verdict != "WIN" for outcomes in verdicts.values() for measure in outcomes.values()
        for verdict in (measure.values() if isinstance(measure, dict) else [measure])
    )
    safety, g1 = _safety(index)
    opportunities = _exact_table(exact, index)
    layouts = set(product(MAIN_STREAM_IDS, SCALES)) | {(ZERO_DEMAND_IDS[0], 0), (ZERO_DEMAND_IDS[1], 16)}
    audit_arms = (_TREATMENT, *_PRIMARY, "F_01_inc_coarse", "M3_full_wipe")
    audit_keys = set(product(audit_arms, MAIN_STREAM_IDS, [64], (4, None)))
    zero_keys = set(product(index, ZERO_DEMAND_IDS, _BUDGETS))
    auxiliary = [r for r in zero + audit if r["arm"] in _SOUND]
    g1["k_pass"] = g1["k_pass"] and all(
        _unlimited_row_passes(r) for r in auxiliary if r["budget"] is None
    )
    g1.update(
        negative_grid_complete=all(index[a].keys() == set(product(MAIN_STREAM_IDS, SCALES, _BUDGETS))
                                   for a in NEGATIVE_CONTROL_ARMS),
        lake_pass=(len(lake) == len(layouts)
                   and {(r["stream_id"], r["scale_m"]) for r in lake if r["ok"]} == layouts),
        exact_pass=(len(exact) == 48 and {_key(r) for r in exact} ==
                    set(product(MAIN_STREAM_IDS, [16], _BUDGETS[:-1]))
                    and all(not r["violations"] and r["opportunity_loss"] is not None
                            and r["in_strict_v20_subset"] is not None
                            for r in opportunities)),
        zero_grid_complete=(len(zero) == len(zero_keys)
                            and {(r["arm"], r["stream_id"], r["budget"]) for r in zero} == zero_keys),
        single_thread_audit_complete=(len(audit) == len(audit_keys)
                                      and {(r["arm"], *_key(r)) for r in audit} == audit_keys),
        auxiliary_unsafe_publications=sum(r["unsafe_publication_count"] for r in auxiliary),
        primary_adverse_or_null=adverse,
    )
    expected_pairs = len(MAIN_STREAM_IDS) * len(SCALES) * (len(_BUDGETS) - 1)
    g1["matched_utility_complete"] = all(
        strata["overall"].get(f"{quantity}_at_matched_utility_{f:.2f}_complete_grid", {})
        .get("n_cells") == expected_pairs
        for strata in contrasts.values() for quantity in ("ops", "e2e_wall_sec") for f in _FRACTIONS
    )
    g1["cost_accounting_complete"] = g1["sound_k_grid_complete"] and all(
        set(_COUNTS) <= r.keys() and set(_TIMINGS) <= _times(r).keys()
        and all(_lookup(r.get("fixed_wall_u_tilde", {}), t) is not None for t in _WALL)
        and r.get("op_trace") and r["total_ops"] == r["demand_ops"] + r["completeness_drain_ops"]
        and r["blocked_or_skipped_jobs"] == r["blocked_jobs"] + r["unstarted_jobs"] + r["quarantined_jobs"]
        and r["stage_timings"]["in_memory_publish_sec"] == r["stage_timings"]["journal_sec"]
        for r in main + zero + audit
    )
    g1["offline_checks_pass"] = (
        all(g1[k] for k in ("k_pass", "negative_grid_complete", "lake_pass", "exact_pass",
                             "zero_grid_complete", "single_thread_audit_complete",
                             "cost_accounting_complete", "matched_utility_complete"))
        and not g1["auxiliary_unsafe_publications"]
        and all(r["finite_oracle_pass"] for r in auxiliary)
    )
    if not g1["offline_checks_pass"]:
        release = "HOLD_INCOMPLETE_OR_FAILED_OFFLINE_CHECKS"
    elif adverse:
        release = "HOLD_PENDING_SCOPE_RULING"
    else:
        release = "HOLD_PENDING_EXPLICIT_AUTHORIZATION"
    return dict(
        g1=g1, primary_verdicts=verdicts, m2b_live_release_status=release,
        stream_means=means, budget_curves=curves, contrasts=contrasts, resources=costs, safety=safety,
        layouts=[sizes[k] for k in sorted(sizes)], lake=_lake_table(lake),
        exact=opportunities, exact_summary=_exact_summary(opportunities),
        zero_demand=zero, single_thread_audit=_audit_table(audit, index),
        negative_control=_negative_table([r for r in main if r["arm"] in NEGATIVE_CONTROL_ARMS]),
    )


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(map(_fmt, value)) + "]"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _percentiles(data):
    return f"{_fmt(data['median'])} / {_fmt(data['p95'])}"


def _counts(data, level):
    return "/".join(str(data[level + "_" + k]) for k in ("wins", "ties", "losses"))


def render_m1_markdown_report(summary: dict) -> str:
    """Render the report directly from the JSON-serializable summary."""
    s, gates = summary, summary["g1"]
    lines = ["# M1 · Multi-theorem recertification", "",
             f"**M2-B live release — {s['m2b_live_release_status']}**", "",
             "Offline only. M14_ALLOW_LIVE_LLM=0. Experimental model dispatches = 0.", ""]
    if not gates["sound_k_grid_complete"]:
        lines.extend(["**Partial evidence. The registered 180 cells per arm are incomplete. "
                      "These observations cannot establish G1.**", ""])

    def section(title, note=""):
        lines.extend([title, ""])
        if note:
            lines.extend([note, ""])

    def table(header, rows):
        rows = list(rows)
        if not rows:
            lines.extend(["No observations.", ""])
            return
        lines.extend(["| " + header + " |", "|" + "---|" * (header.count("|") + 1)])
        lines.extend("| " + " | ".join(map(_fmt, row)) + " |" for row in rows)
        lines.append("")

    section("## Primary contrasts and G1",
            "G_11_formal is compared with both equal-service controls. Flat-CAS scans full "
            "manifests. Lazy_demand_only omits future demand. Failed or incomplete offline "
            "checks take precedence over all verdicts. A tie, null, loss or inconclusive "
            "primary comparison keeps live M2-B on hold pending a documented scope ruling. "
            "Any release still requires dual review, scale-safety checks, a mock repair preflight, "
            "a pinned account and explicit budget approval.")
    table("Control | Measure | Threshold | Verdict", (
        (control, measure, key, outcome)
        for control, measures in s["primary_verdicts"].items() for measure, values in measures.items()
        for key, outcome in (values.items() if isinstance(values, dict) else [("All finite", values)])))
    table("Check | Result", gates.items())
    section("### K publication safety",
            "All seven main arms and three ablations face independent cold containment checks "
            "at every publication. An unlimited layout passes only if its final manifests match "
            "the cold oracle separately at E1 and E2. Shared parity counts layouts passing for "
            "all seven main arms. The unsafe total includes all ablations. G_11_no_cas_history "
            "disables historical CAS restoration alone. G_11_conservative_reuse also widens "
            "invalidation to modules. G_11_no_quarantine exposes the raw jobs. Lake, the offline "
            "optimum and the negative control have separate scopes.")
    table("Arm | Cells | Unsafe | Containment failures | Missing at E1 (∞) | Missing at E2 (∞) | "
          "Unlimited parity", (
        (arm, r["cells"], r["unsafe"], r["containment_failures"],
         r["unlimited_missing_by_epoch"]["E1"], r["unlimited_missing_by_epoch"]["E2"], r["parity"])
        for arm, r in s["safety"].items()))
    section("### M0_unchecked_stale · negative control",
            "Type-only reuse intentionally ignores changed proof bodies and environments.")
    table("Stream | Cells | Unsafe | Containment failures | Oracle messages × count", (
        (sid, r["cells"], r["unsafe"], r["containment_failures"],
         ", ".join(f"{msg} × {n}" for msg, n in r["faults"].items()))
        for sid, r in s["negative_control"].items()))

    section("## Registered streams and normalized utility",
            "The full grid uses four historical, four interventional and four constructed streams. "
            "The historical K workloads specialize selected upstream changes to monomorphic "
            "cones. Interventions combine Mathlib laws with controlled mutation probes. "
            "Overall estimates describe this design. They do not estimate a natural failure rate. "
            "M counts active queries. Each edit receives 2, 4, 8, 16 or unlimited checks. "
            "Utility is delivered external value divided by scheduled value. Stream means give "
            "equal weight to the twelve finite scale and budget combinations when complete.")
    table("Population | Stream | M | E0 supporting declarations | E2 workspace size", (
        (r["population"], r["stream_id"], r["scale_m"], r["supporting"], r["e2"])
        for r in s["layouts"]))
    table("Stream | " + " | ".join(_SOUND),
          ((sid, *(values.get(a) for a in _SOUND)) for sid, values in s["stream_means"].items()))

    section("### Utility by per-epoch verification budget",
            "Each entry averages normalized utility across the observed streams at this scale and budget.")
    table("Population | M | Budget | " + " | ".join(_SOUND), (
        (r["population"], r["scale_m"], r["budget"], *(r["utility"].get(a) for a in _SOUND))
        for r in s["budget_curves"]))

    section("## Paired inference on finite cells",
            "Δ is treatment minus control. Higher utility and lower costs are favorable. "
            "For each pair, common = min(treatment utility, control utility). At 50%, 75% and "
            "100% of common, use each arm’s first publication reaching the target within 1e-12. "
            "Conditional matched costs (primary) include only common > 0. Complete-grid "
            "sensitivity rows (suffix `_complete_grid`) count common = 0 as an exact tie at "
            "0 operations and 0.0 seconds before the first publication. Complete evidence gives "
            "144/144 overall pairs and 48/48 per population in each sensitivity row. Missing "
            "positive crossings are excluded from both estimates and fail the offline checks. "
            "Excluded counts refer to observed pairs. Wall horizons are 2, 4, 8 and 16 seconds.\n\n"
            "N counts independent streams. Average paired cells within stream before inference. "
            "For median and p95 contrasts, compute the quantile within each stream first. "
            "Raw cell wins/ties/losses remain descriptive. The tie tolerance is 1e-12. "
            "Intervals use paired Student t with N−1 degrees of freedom and 10,000 percentile "
            "bootstrap samples of streams with seed 20261217. The two-sided p-value enumerates "
            "all 2^N sign flips. Missing estimates are marked —.\n\n"
            "A TIE means all stream differences are within tolerance. WIN or LOSS requires both "
            "95% intervals strictly on the same side of zero and p ≤ 0.05. Other outcomes are "
            "NULL_OR_INCONCLUSIVE. With four streams the smallest possible two-sided p is 0.125.")
    for pop in _STRATA:
        section("### " + pop.capitalize())
        table("Control | Metric | N | Pairs | Excluded | Zero common | Missing crossings | "
              "Treatment | Control mean | Δ | SD | "
              "t 95% | Bootstrap 95% | p | Stream W/T/L | Cell W/T/L | Verdict", (
                  (control, metric, r["n_streams"], r["n_cells"], r["n_excluded"],
                   r.get("n_zero_common"), r.get("n_missing_crossings"),
                   r["treatment_mean"], r["control_mean"], r["mean_diff"], r["sd_diff"],
                   r["paired_t_ci_95"], r["bootstrap_ci_95"], r["exact_sign_flip_p_value"],
                   _counts(r, "stream"), _counts(r, "cell"), r["verdict"])
                  for control, strata in s["contrasts"].items()
                  for metric, r in strata[pop].items()))

    section("## Operations and resources across all K budgets",
            "One operation is one attempted pinned Lean 4.15.0 declaration check, including failures. "
            "Cache restorations cost zero checks. Demand counts all checks outside the E1 and E2 "
            "completeness drains, including blind work for structural controls. At each edit, "
            "combined jobs sum those blocked by prerequisites, ready but unstarted, and quarantined. "
            "Each arm starts with its own E0 state. Arm positions rotate in a cyclic Latin square. "
            "After all oracle workers exit, one worker measures extraction serially across layouts "
            "before comparators start. Reported elapsed time adds the measured extraction cost "
            "to each arm at each edit. The single-worker audit remeasures extraction in isolation. "
            "`journal_sec` and `in_memory_publish_sec` are identical measurements of in-memory "
            "publication, delivery and trace creation, counted once. Durable checkpoint persistence "
            "occurs after the cell, outside arm timers. Resource pairs are median / p95. Times "
            "are in seconds and RSS in KiB. The worker’s own high-water mark `peak_rss_kb` can "
            "reflect earlier activity. `lean_cpu_sec` and `lean_peak_rss_kb` give the summed CPU "
            "time and maximum child RSS across that arm’s verification invocations, or zero if none ran. "
            "Warm elapsed time starts at the edit. Cold adds measured E0 preparation and amortized "
            "adds one fifth of E0 for the five-budget scenario. Cold oracle work is excluded.")
    counters = "Ops | Demand | Drain | Failed | Blocked | Unstarted | Quarantined | Combined | CAS hits"
    table("Population | Arm | Cells | " + counters, (
        (p, a, r["cells"], *(r[k] for k in _COUNTS[:-1]))
        for p, group in s["resources"].items() for a, r in group.items()))
    table("Population | Arm | " + " | ".join(_TIMINGS), (
        (p, a, *(_percentiles(r["timings"][k]) for k in _TIMINGS))
        for p, group in s["resources"].items() for a, r in group.items()))
    section("### Single-worker timing audit",
            "Matched ratios divide G_11_formal elapsed time by the control time. "
            "Values below one favor G_11_formal. Full audit scope is M = 64 at b = 4 and ∞.")
    table("Population | Control | M | Budget | Pairs | Isolated median / p95 | Parallel median / p95", (
        (r["population"], r["control"], r["scale_m"], r["budget"] or "∞", r["pairs"],
         _percentiles(r["isolated"]), _percentiles(r["parallel"])) for r in s["single_thread_audit"]))
    section("## Lake_cold and Lake_warm · B-service references",
            "Pinned Lake 5.0.0-1165156 builds measure deployable module products separately "
            "from K checks. Cold builds use fresh endpoint layouts. Warm E0 measures a no-op.")
    table("Population | Arm | Epoch | Builds | Failed | Modules built | Wall s median / p95 | "
          "CPU s median / p95 | Peak KiB median / p95", (
              (r["population"], r["arm"], r["epoch"], r["n"], r["failed"], r["modules"],
               *(_percentiles(r[k]) for k in ("wall_sec", "cpu_sec", "peak_rss_kb"))) for r in s["lake"]))
    section("## Exact_small_DAG_ref · offline opportunity loss",
            "The offline scheduler knows both epochs. It enumerates closed helper sets with "
            "carryover and assigns sink queries to available checks in either epoch, paying each "
            "query once across all alternate routes. Loss is its normalized optimum minus "
            "G_11_formal utility. Any sound arm exceeding that bound is listed as a violation. "
            "The strict subset has at most 20 pending declarations at the start of E1. "
            "The full M = 16 analysis includes that subset and covers 48 finite cells when complete. "
            "Means use cells with both exact and greedy measurements.")
    table("Subset | Cells | Compared | Mean optimal | Mean greedy | Mean loss | Violation cells", (
        (label, r["cells"], r["compared_cells"], r["mean_exact_u_tilde"], r["mean_greedy_u_tilde"],
         r["mean_opportunity_loss"], r["violation_cells"])
        for label, r in (("Strict (E1 pending ≤ 20)", s["exact_summary"]["strict_v20"]),
                         ("Full M = 16", s["exact_summary"]["full_m16"]))))
    table("Stream | M | Budget | E1 pending | Strict | Optimal | Greedy | Loss | Violations", (
        (r["stream_id"], r["scale_m"], r["budget"], r["initial_e1_pending_count"],
         r["in_strict_v20_subset"], r["exact_u_tilde"], r["greedy_u_tilde"], r["opportunity_loss"],
         ", ".join(r["violations"]) or "None") for r in s["exact"]))
    section("## Z1 and Z2 · separate zero-demand controls",
            "Z1 has no obligations. Z2 deadlines have already elapsed. Neither enters utility inference.")
    table("Stream | Budget | Arm | " + counters + " | Unsafe | Elapsed s", (
              (r["stream_id"], r["budget"] or "∞", r["arm"], *(r.get(k) for k in _COUNTS),
               r["stage_timings"]["total_e2e_sec"]) for r in s["zero_demand"]))
    return "\n".join(lines)
