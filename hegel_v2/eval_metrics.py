"""Evaluator-only scoring for §5.4. No fitting or policy calls occur here.

One row represents one episode, including all its holds and probes. Infinite
all-request widths and scores stay infinite. None means a denominator was
empty, a full 20-tick window did not exist, or a metric was inapplicable.
"""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from math import ceil, fsum, inf, isfinite, log, sqrt, ulp

import numpy as np
from scipy.stats import beta

from .contracts import (BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EventLog, HOLD_COST, PROBE_COST,
                        SOURCE_ROLES, TAU_Z, certified_actions)
from .env import response
from .ledger import (WHOLE_SPACE, FeasibleHistoryLedger, OneSidedGroupLedger,
                     verify_interval_invariant)


MAIN = ("R1", "R2", "R3", "R4")
REAL = ("NOAA", "Airfoil", "Yacht", "FD003")
ARMS = tuple(f"A{i}" for i in range(1, 9))
EXPECTED = {"R0": "NONE", "R1": "V", "R2": "V", "R3": "H", "R4": "BOTH",
            "R3_excursion": "NONE", "R3_split": "H", "R4_silent": "BOTH"}
GROUPS = ("bin0", "bin1", *SOURCE_ROLES)


def _mean(values):
    values = list(values)
    return fsum(values) / len(values) if values else None


def cvar90(losses):
    """Mean of the largest ceil(n/10) event losses, including ties by count."""
    losses = sorted(losses, reverse=True)
    return _mean(losses[:ceil(len(losses) / 10)])


def a_law_forgetting(at128, at256, xi):
    """Increase in clean A grid MSE. Accept frozen callables or slope values."""
    def mse(law):
        return _mean(((law(x) if callable(law) else response(x, xi=law))
                      - response(x, xi=xi))**2 for x in np.linspace(0., 1., 101))

    return mse(at256) - mse(at128)


def common_delay_streams(jitter=False):
    """Count singleton issues in the initial 20 ticks with no returned labels.

    Every proper issue resolves the .75 decision. The other three thresholds
    are served even by the full support hull, so report both denominators.
    """
    from .controllers import IndependentSupportLedger
    from .contracts import MAIN_THRESHOLDS
    result = {}
    for name, pair in (("always_0.6", (.6,.6)), ("alt_0.6_1.2", (.6,1.2))):
        counts = {}
        for arm, ledger in (("A7",IndependentSupportLedger(jitter)),
                            ("A8",FeasibleHistoryLedger.delay_alt10(jitter=jitter))):
            served = singleton = 0
            for i in range(20):
                z = pair[i % 2]
                band = ledger.issue(i+1,(z,z))
                singleton += band[0] == band[1]
                served += sum(a is not None for a in certified_actions(*band,MAIN_THRESHOLDS))
            if not ledger.verify_invariant():
                raise ValueError("common proposal violated a feasible trajectory")
            counts[arm] = dict(singletons=singleton, ticks=20,
                               service=served/(20*len(MAIN_THRESHOLDS)))
        result[name] = counts
    return result


def _delay_comparison(logbook, targets, jitter):
    """Replay identical base proposals with three coverage rules.

    The independent reserve may record a known support cover as a guaranteed
    hit. The scored band remains the finite hull. No audit arrives early.
    """
    dp = FeasibleHistoryLedger.delay_alt10(jitter=jitter)
    reserve = OneSidedGroupLedger(global_only=True)
    served, hits = defaultdict(list), defaultdict(list)
    for e, z in zip(logbook, targets, strict=True):
        for audit in e.audits:
            dp.audit(audit.tick, audit.z_clean)
            reserve.audit(audit.tick, audit.z_clean)
        t, base = e.view.tick, (e.report.base_low, e.report.base_high)
        support = dp.support(t)
        if not support or z not in support:
            raise ValueError("true delay path excluded by finite model")
        lo, hi = min(support), max(support)
        band = reserve.preview(t, base)
        if band == WHOLE_SPACE:
            band = min(base[0], lo), max(base[1], hi)
        full = band[0] <= lo and hi <= band[1]
        reserve.issue(t, WHOLE_SPACE if full else band)
        for name, interval in (("common_joint", dp.issue(t, base)),
                               ("common_reserve", band), ("hull", (lo, hi))):
            actions = certified_actions(*interval, e.view.thresholds)
            served[name].append(1 - actions.count(None) / len(actions))
            hits[name].append(int(interval[0] <= z <= interval[1]))
    result = {}
    for name in served:
        if not verify_interval_invariant(1 - hit for hit in hits[name]):
            raise ValueError("counterfactual delay comparison violated the ledger")
        for key, values in (("service", served[name]), ("coverage", hits[name])):
            result[f"{name}_{key}"] = _mean(values)
            result[f"{name}_{key}_first20"] = _mean(values[:20])
    return result


def raw_replay(log, targets):
    """Score the original base proposals with neither safety override.

    Replay the immutable paid transcript and forecasts. No refit is allowed
    and this counterfactual never supplies feedback to either policy.
    """
    raw, issued = EventLog(), {}
    for event, z in zip(log, targets, strict=True):
        r, v = event.report, event.view
        band = r.base_low, r.base_high
        report = replace(r, band_low=band[0], band_high=band[1], override_bit=False,
                         is_full_cover=band==WHOLE_SPACE, actions=certified_actions(*band,v.thresholds))
        view = replace(v, new_audits=tuple(issued.pop(a.tick) for a in v.new_audits))
        issued[v.tick] = raw.append(view,event.probes,report,z)
    return raw


def score_episode(log, targets, *, onset, scenario, scale=TAU_Z, second_onset=None,
                  expected=None, forgetting=None, ledger=None, subtype=None, probe_cap=None):
    """Independently rescore an immutable transcript from evaluator targets.

    The deadline is onset+19, including the onset issue. Action-only coverage
    uses requests with any action, while wrong_per_action counts individual
    acted thresholds. Narrow means non-full and within a two-tolerance width.
    """
    n = len(log)
    if not n or not 1 <= onset <= n or not 0 < scale < inf:
        raise ValueError("invalid episode length, onset or scoring scale")
    if second_onset is not None and not onset <= second_onset <= n:
        raise ValueError("invalid second onset")
    z = ([targets[t] for t in range(1, n + 1)] if isinstance(targets, Mapping)
         else list(targets))
    if len(z) != n or not all(map(isfinite, z)):
        raise ValueError("one finite clean target required at every issue")
    real = scenario in REAL
    delayed = scenario.startswith("delay_alt10")
    expected = EXPECTED.get(scenario) if expected is None else expected
    start = onset - 1
    stop = min(start + 20, n)
    window = slice(start, stop)
    size = stop - start
    quiet = n if expected == "NONE" else start
    counts, group_misses = Counter(), Counter()
    group_errors = defaultdict(list)
    losses, paid, services, misses, errors, calls, wide = [], [], [], [], [], [], []
    proper_scores, proper_widths, finite_widths, finite_scores = [], [], [], []
    raw_width = all_width = all_score = wrong = hold = acted_width = 0.
    acted = wrong_count = action_misses = action_ticks = 0
    proper_misses = finite_misses = covers = narrow = overrides = raw_misses = escapes = 0
    reads = standards = 0
    issued = ledger.history if ledger is not None else None
    if issued is not None and len(issued) != n:
        raise ValueError("ledger missing issued requests")
    for i, (e, target) in enumerate(zip(log, z, strict=True)):
        v, r = e.view, e.report
        if r.tick != i + 1 or v.tick != r.tick or not isfinite(r.z_hat):
            raise ValueError("invalid public issue sequence")
        if any(not 1 <= a.tick <= i or a.z_clean != z[a.tick - 1] for a in v.new_audits):
            raise ValueError("non-retrospective or incorrect audit")
        band = r.band_low, r.band_high
        if issued is not None and (issued[i].tick != r.tick or issued[i].band != band):
            raise ValueError("issued interval differs from immutable ledger")
        eligible = certified_actions(*band, v.thresholds)
        if any(a is not None and a != b for a, b in zip(r.actions, eligible, strict=True)):
            raise ValueError("uncertified action")
        j = len(v.thresholds)
        held = r.actions.count(None)
        err = sum(a is not None and a != (target > c) for a, c in zip(r.actions, v.thresholds))
        if len(e.probes) > 2 or any(p.cost != PROBE_COST for p in e.probes):
            raise ValueError("invalid probe charge")
        reads += len(e.probes)
        standards += sum(p.probe_id in ("std_0", "std_1") for p in e.probes)
        charge = PROBE_COST * len(e.probes)
        gap = max(0., r.band_low - target, target - r.band_high)
        miss = int(gap > 0.)
        width = r.band_high - r.band_low
        score = width + 20 * gap
        service = (j - held) / j
        cost = err / j + HOLD_COST * held / j + charge
        if (e.loss.total != cost or e.loss.miss != miss or e.loss.service != service
                or e.loss.interval_score != score or e.loss.paid != charge):
            raise ValueError("event loss differs from independent replay")
        raw_misses += int(not r.base_low <= target <= r.base_high)
        raw_width += r.base_high - r.base_low
        all_width += width
        all_score += score
        covers += r.is_full_cover
        overrides += r.override_bit
        escapes += r.model_escape
        if isfinite(width):
            finite_widths.append(width)
            finite_scores.append(score)
            finite_misses += miss
            if not r.is_full_cover:
                narrow += width <= 2 * scale
                proper_scores.append(score)
                proper_widths.append(width)
                proper_misses += miss
        for group in (f"bin{v.demand_bin}", r.source_role):
            counts[group] += 1
            group_misses[group] += miss
            if not delayed:
                group_errors[group].append(miss)
        acted += j - held
        wrong_count += err
        if held < j:
            action_ticks += 1
            action_misses += miss
            acted_width += width * (j - held)
        wrong += err / j
        hold += HOLD_COST * held / j
        losses.append(cost)
        paid.append(charge)
        services.append(service)
        misses.append(miss)
        errors.append((target - r.z_hat)**2)
        calls.append(r.alarm_class)
        wide.append(width >= .6 or held == j)
    if probe_cap is not None and reads > probe_cap:
        raise ValueError("episode probe cap exceeded")
    if ledger is not None and not ledger.verify_invariant(dict(enumerate(z, 1))):
        raise ValueError("ledger breach on the realized target path")
    breach = not all(verify_interval_invariant(stream) for stream in
                     (misses, *group_errors.values()))
    if breach and ledger is not None:
        raise ValueError("realized suffix error budget exceeded")

    group_rates = {key: 1 - group_misses[key] / counts[key] for key in counts}
    events = calls[window]
    complete = size == 20
    correct = int(events[-1] == expected) if complete and expected and not real else None
    null = expected == "NONE"
    def r20(t):
        return fsum(losses[t-1:t+19]) if t and t+19 <= n else None

    n_proper = len(proper_scores)
    coverage = 1 - sum(misses) / n
    result = dict(
        ticks=n, utility=-fsum(losses) / n, service=_mean(services),
        narrow=narrow / n, full_cover=covers / n, override=overrides / n,
        coverage=coverage, raw_coverage=1 - raw_misses / n,
        proper_coverage=1 - proper_misses / n_proper if n_proper else None,
        finite_coverage=1 - finite_misses / len(finite_widths) if finite_widths else None,
        action_coverage=1 - action_misses / action_ticks if action_ticks else None,
        wrong_per_action=wrong_count / acted if acted else None,
        action_width=acted_width / acted if acted else None,
        global_only=delayed, worst_group=coverage if delayed else min(group_rates.values()),
        event_coverage=1 - sum(misses[window]) / size,
        coverage20=1 - sum(misses[window]) / 20 if complete else None,
        event_all_covered=int(not any(misses[window])) if complete else None,
        service_first20=_mean(services[:20]), coverage_first20=1 - _mean(misses[:20]),
        raw_width=raw_width / n, width=all_width / n,
        finite_width=_mean(finite_widths), proper_width=_mean(proper_widths),
        interval_score=all_score / n, proper_interval_score=_mean(proper_scores),
        finite_interval_score=_mean(finite_scores),
        rmse=sqrt(_mean(errors)), event_loss=sqrt(_mean(errors[window])) / scale,
        event_size=size, r20=r20(onset), r20_second=r20(second_onset),
        probes=reads, standards=standards, paid_before=fsum(paid[:start]),
        paid_within=fsum(paid[window]), paid_after=fsum(paid[stop:]),
        accuracy=correct, both_recall=correct if expected == "BOTH" else None,
        null_call=int(any(a != "NONE" for a in events)) if null and complete else None,
        quiet_per_1000=1000 * sum(a != "NONE" for a in calls[:quiet]) / quiet if quiet else None,
        quiet_ticks=quiet, subtype_accuracy=(int(subtype == ("drift" if scenario == "R1" else "jump"))
                                            if subtype and scenario in ("R1", "R2") else None),
        forgetting=forgetting, model_escape=int(escapes > 0), ledger_breach=breach,
        proper_ticks=n_proper, action_ticks=action_ticks, acted=acted,
        finite_ticks=len(finite_widths), wrong=wrong / n, hold=hold / n, paid=fsum(paid) / n)
    for key in GROUPS:
        result[f"{key}_ticks"] = counts[key]
        result[f"{key}_coverage"] = group_rates.get(key)
    for factor, label in ((.5, "half"), (2., "double")):
        result[f"utility_{label}_tariffs"] = -(wrong + factor * (hold + fsum(paid))) / n
        result[f"utility_{label}_probe"] = -(wrong + hold + factor * fsum(paid)) / n
        result[f"utility_{label}_hold"] = -(wrong + factor * hold + fsum(paid)) / n
    if scenario == "R5":
        result.update(return_r20=r20(257),
                      return_loss=_mean(losses[256:276]) if n >= 276 else None,
                      return_all_loss=_mean(losses[256:]))
    if second_onset is not None:
        later = second_onset - 1
        result.update(paid_before_second=fsum(paid[:later]),
                      paid_within_second=fsum(paid[later:later+20]),
                      paid_after_second=fsum(paid[later+20:]))
    if scenario == "R4_silent":
        # Under the coupling, the paired traces must be identical through
        # the deadline whenever no distinguishing standard was bought.
        prefix = [(e.probes, e.report.z_hat, e.report.band_low, e.report.band_high,
                   e.report.actions, e.report.alarm_class, sorted(e.report.write_mask))
                  for e in log[:stop]]
        result.update(silent_null=null, both_call=int("BOTH" in events),
                      prefix_hash=sha256(repr(prefix).encode()).hexdigest(),
                      wide_or_hold=_mean(wide[window]),
                      separating_window=sum(p.probe_id != "boundary_1"
                                            for event in log[window] for p in event.probes))
    if delayed:
        result.update(_delay_comparison(log, z, scenario.endswith("placebo")))
    if real:
        detected = int(any(a in ("V", "BOTH") for a in events))
        result.update(v_detected=detected if expected == "V" else None,
                      v_false_call=detected if null else None)
    return result


# Most rates use requests as denominator. Conditional rates, event and
# episode means have separate denominators. Never average per-group minima.
_WEIGHT = dict.fromkeys((
    "utility service narrow full_cover override coverage raw_coverage raw_width width "
    "interval_score wrong hold paid"
).split(), "ticks")
_WEIGHT.update(proper_coverage="proper_ticks", proper_interval_score="proper_ticks",
               proper_width="proper_ticks", finite_width="finite_ticks",
               finite_coverage="finite_ticks", finite_interval_score="finite_ticks",
               action_coverage="action_ticks", wrong_per_action="acted", action_width="acted",
               quiet_per_1000="quiet_ticks")
_WEIGHT.update({f"{g}_coverage": f"{g}_ticks" for g in GROUPS})
_EPISODE = set((
    "event_coverage event_all_covered coverage20 event_loss event_size r20 r20_second "
    "service_first20 coverage_first20 probes standards paid_before paid_within paid_after "
    "paid_before_second paid_within_second paid_after_second "
    "accuracy both_recall subtype_accuracy null_call both_call wide_or_hold separating_window "
    "forgetting model_escape return_r20 return_loss return_all_loss v_detected v_false_call "
    "failed_reactivations"
).split())


def _weighted(rows, key):
    pairs = [(r[key], r.get(_WEIGHT.get(key), 1)) for r in rows if r.get(key) is not None]
    total = fsum(n for _, n in pairs)
    return fsum(x * n for x, n in pairs if n) / total if total else None


def aggregate(rows):
    """Pool request denominators, while retaining whole events for the tail."""
    rows = list(rows)
    if not rows:
        raise ValueError("empty score stratum")
    keys = set().union(*(row.keys() for row in rows))
    extra = {k for k in keys if k.startswith(("utility_", "common_", "hull_"))}
    result = {key: _weighted(rows, key) for key in sorted(_EPISODE | set(_WEIGHT) | extra)}
    group_rates = [result[f"{g}_coverage"] for g in GROUPS if result[f"{g}_coverage"] is not None]
    result.update(episodes=len(rows), ticks=sum(r.get("ticks", 1) for r in rows),
                  ledger_breach=any(r.get("ledger_breach") for r in rows),
                  worst_group=min(group_rates, default=_weighted(rows, "worst_group")),
                  cvar90=cvar90(r["event_loss"] for r in rows if r.get("event_loss") is not None))
    if all(r.get("global_only") for r in rows):
        result["worst_group"] = result["coverage"]
    for name in ("rmse", "rmse75"):
        if all(r.get(name) is not None for r in rows):
            result[name] = sqrt(fsum(r[name]**2 * r.get("ticks", 1) for r in rows)
                                / result["ticks"])
    return result


def _bounds(point, samples):
    # A bootstrap sample with a zero denominator does not have a defined
    # ratio. Withhold ratio bounds in this case instead of deleting draws.
    valid = np.isfinite(samples)
    if point is not None and valid.all():
        lo, hi = np.quantile(samples, (.05, .95))
        return dict(point=float(point), lower95=float(lo), upper95=float(hi))
    return dict(point=point, lower95=None, upper95=None, undefined=int((~valid).sum()))


def timing_bootstrap(ratios, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Sample workloads, keeping the counterbalanced repetitions together."""
    data = np.asarray(ratios, dtype=float)
    if data.ndim not in (1, 2) or not data.size or not np.isfinite(data).all():
        raise ValueError("expected paired timing ratios by workload")
    idx = np.random.default_rng(seed).integers(len(data), size=(draws, len(data)))
    medians = np.median(data[idx].reshape(draws, -1), axis=1)
    return _bounds(np.median(data), medians)


def _tail_draws(groups, counts):
    """Exact tail after resampling possibly unequal, multi-event clusters."""
    ordered = sorted(((r["event_loss"], i) for i, g in enumerate(groups) for r in g),
                     reverse=True)
    values, idx = zip(*ordered)
    # Count copies of each ordered event, taking a partial run at the cutoff.
    # Block by memory so many injected replicas cannot inflate working memory.
    result = np.empty(len(counts))
    step = max(1, 500_000 // len(values))
    for start in range(0, len(counts), step):
        weights = counts[start:start + step, idx]
        prefix = np.cumsum(weights, axis=1)
        n = (prefix[:, -1] + 9) // 10
        np.minimum(prefix, n[:, None], out=prefix)
        prefix[:, 1:] -= prefix[:, :-1]
        result[start:start + step] = (prefix * values).sum(axis=1) / n
    return result


def _macro(group, metric):
    """Equal cell weight, with every schedule inside a cell equally weighted."""
    cells = defaultdict(list)
    for row in group:
        cells[row.get("scenario")].append(row[metric])
    return _mean(_mean(values) for values in cells.values())


def paired_bootstrap(rows, baseline="A3", *, cluster="bundle", draws=BOOTSTRAP_DRAWS,
                     seed=BOOTSTRAP_SEED):
    """Paired, one-sided percentile limits. Means, ratios and tails are refit.

    Supply one homogeneous comparison (e.g. active fast R1–R4). The first
    weight row contains the point sample. Every draw after it uses the same
    cluster multiplicities on both sides and for every statistic. All raw
    differences use A8 minus baseline except recovery_gain (loss saved).
    """
    groups = {"A8": defaultdict(list), baseline: defaultdict(list)}
    for r in rows:
        if r["arm"] in groups:
            groups[r["arm"]][r[cluster]].append(r)
    units = sorted(groups["A8"])
    if not units or set(units) != set(groups[baseline]) or baseline == "A8":
        raise ValueError("paired bootstrap requires matching nonempty sampling units")
    fields = ("scenario", "delay", "policy", "variant", "task", "landmark", "pair", "ticks",
              "cap", "null", "reference_noise")
    def keys(group):
        return Counter(tuple(str(r.get(k)) for k in fields) for r in group)

    if any(keys(groups["A8"][i]) != keys(groups[baseline][i]) for i in units):
        raise ValueError("unpaired schedules or injected twins")
    n = len(units)
    idx = np.random.default_rng(seed).integers(n, size=(draws, n))
    copies = np.bincount((idx + np.arange(draws)[:, None] * n).ravel(),
                         minlength=draws*n).reshape(draws, n)
    copies = np.vstack((np.ones(n, dtype=int), copies))
    result = dict(baseline=baseline, units=n, seed=seed, draws=draws)
    all_rows = [r for arm in groups.values() for group in arm.values() for r in group]
    def available(key):
        return all(r.get(key) is not None for r in all_rows)

    def samples(arm):
        batches = [groups[arm][i] for i in units]
        out = {}
        for metric in ("utility", "r20", "service", "coverage", "accuracy", "full_cover",
                       "both_recall", "null_call", "return_loss", "forgetting", "service_first20"):
            if not available(metric):
                continue
            if cluster == "bundle":
                means = [_macro(g, metric) for g in batches]
                out[metric] = (copies * means).sum(axis=1) / n
            else:
                sizes = [sum(r.get(_WEIGHT.get(metric), 1) for r in g) for g in batches]
                totals = [_weighted(g, metric) * size for g, size in zip(batches, sizes)]
                out[metric] = (copies * totals).sum(axis=1) / (copies * sizes).sum(axis=1)
        if available("event_loss"):
            out["tail"] = _tail_draws(batches, copies)
        return out

    def store(key, values):
        point = float(values[0]) if isfinite(values[0]) else None
        result[key] = _bounds(point, values[1:])

    a, b = samples("A8"), samples(baseline)
    for key in ("utility", "coverage", "service", "accuracy", "full_cover",
                "both_recall", "null_call", "return_loss", "forgetting", "service_first20"):
        if key in a:
            store(f"{key}_gain", a[key] - b[key])
            store(f"{key}_a8", a[key])
    if "r20" in a:
        store("recovery_gain", b["r20"] - a["r20"])
        if cluster == "bundle":
            residuals = [_macro(groups["A8"][i], "r20") - .70 * _macro(groups[baseline][i], "r20")
                         for i in units]
            store("r20_threshold", (copies * residuals).sum(axis=1) / n)
        else:
            store("r20_threshold", a["r20"] - .70 * b["r20"])
        store("r20_ratio", np.divide(a["r20"], b["r20"], out=np.full(draws + 1, np.nan),
                                     where=b["r20"] != 0.))
    if "tail" in a:
        store("cvar90_a8", a["tail"])
        store("cvar90_delta", a["tail"] - b["tail"])
    return result


def clustered_bootstrap(rows, baseline="A3", *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Cluster by hull, chord/speed, engine or station, including all replicas."""
    rows = list(rows)
    result = paired_bootstrap(rows, baseline, cluster="cluster", draws=draws, seed=seed)
    if rows[0]["scenario"] == "NOAA":
        def summary(batch):
            return {arm: aggregate(r for r in batch if r["arm"] == arm)
                    for arm in ("A8", baseline)}
        sites = sorted({r["cluster"] for r in rows})
        result["sites"] = {s: summary([r for r in rows if r["cluster"] == s]) for s in sites}
        if len(sites) > 1:
            result["leave_one_site_out"] = {
                s: summary([r for r in rows if r["cluster"] != s]) for s in sites}
    return result


def _recall_bound(a, cap, sigma):
    """Combine the theorem C counting ceiling and binary KL inversion."""
    count = min(1., a + 20 * cap / 1981)
    if cap == 0 or a == 1.:
        return a
    budget = 20 * cap / 1981 * .5 * (.6 / sigma)**2
    lo, hi = a, count
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid == hi or mid == lo:
            break
        kl = (a * log(a / mid) if a else 0.) + (1-a) * log((1-a) / (1-mid))
        if kl <= budget:
            lo = mid
        else:
            hi = mid
    return hi


def silent_bounds(rows):
    """Compare matched BOTH calls to Theorem C. No label from age 21 is used.

    Point discrepancies are displayed, not declared impossible. Review is
    triggered only outside simultaneous one-sided binomial and bounded-mean
    limits across the inspected cells. A pathwise mismatch is an exact error.
    """
    cells = defaultdict(dict)
    for r in rows:
        if r["scenario"] != "R4_silent":
            continue
        key = r["arm"], r.get("policy", "active"), r["cap"], r["reference_noise"]
        twin = (r["bundle"], r.get("null", r.get("silent_null")))
        if twin in cells[key]:
            raise ValueError("duplicate silent twin")
        cells[key][twin] = r
    result = {}
    for (arm, policy, cap, sigma), twins in cells.items():
        ids = {i for i, _ in twins}
        if len(twins) != 2*len(ids):
            raise ValueError("missing silent twin")
        null, changed = ([twins[i, b] for i in ids] for b in (True, False))
        for a, b in zip(null, changed, strict=True):
            if a["separating_window"] == 0 and a["prefix_hash"] != b["prefix_hash"]:
                raise ValueError("silent worlds distinguished before an informative reading")
        n = len(ids)
        fp, tp = (sum(r["both_call"] for r in batch) for batch in (null, changed))
        a, recall = fp/n, tp/n
        # Six simultaneous one-sided limits per cell (four bounded means).
        delta = .05 / (6 * len(cells))
        a_hi = 1. if fp == n else float(beta.ppf(1-delta, fp+1, n-fp))
        r_lo = 0. if not tp else float(beta.ppf(delta, tp, n-tp+1))
        margin = sqrt(-log(delta) / (2*n))
        avg_hit = _mean(min(1., age*cap/1981) for age in range(1, 21))
        coverage, wide = ([_mean(r[k] for r in batch) for batch in (null, changed)]
                          for k in ("event_coverage", "wide_or_hold"))
        floor = max(0., sum(coverage) - 1 - avg_hit)
        review = r_lo > _recall_bound(a_hi, cap, sigma) or min(wide) + 3*margin < floor
        # Balanced binary accuracy via the count bound and Pinsker's inequality.
        tv = min(1., 20 * cap / 1981, sqrt(5 * cap / 1981) * (.6 / sigma))
        result[f"{arm}/{policy}/{cap}/{sigma}"] = dict(
            pairs=n, null_both=a, recall=recall, null_checks=_mean(r["standards"] for r in null),
            count_ceiling=min(1., a + 20 * cap / 1981), ceiling=_recall_bound(a, cap, sigma),
            ceiling_at_05=_recall_bound(.05, cap, sigma), binary_accuracy_ceiling=.5*(1 + tv),
            binary_accuracy=.5*(1 - a + recall), coverage_null=coverage[0],
            coverage_changed=coverage[1], wide_null=wide[0], wide_changed=wide[1],
            wide_floor=floor, wide_floor_at_90=max(0., .8 - avg_hit), review=review)
    return result


def _by_arm(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    return {arm: aggregate(batch) for arm, batch in groups.items()}


def _main_points(rows):
    """Main point gates weight scenarios equally, even with multiple schedules."""
    result = _by_arm(rows)
    for arm, summary in result.items():
        selected = [r for r in rows if r["arm"] == arm]
        for metric in ("accuracy", "utility", "r20", "service", "coverage", "full_cover"):
            if all(r.get(metric) is not None for r in selected):
                summary[metric] = _macro(selected, metric)
    return result


def _efficiency(points):
    a = points["A8"]
    return {b: a["utility"] > points[b]["utility"] and a["cvar90"] < points[b]["cvar90"]
            for b in ("A1", "A2")}


def _matched_widths(points):
    """Uniform random thinning of issued actions leaves mean width unchanged.

    No model or interval is refit. Width is conditional on an action, not an
    all-request average. Report no estimate where common service is zero.
    """
    minimum = min(p["service"] for p in points.values())
    return dict(service=minimum,
                width={arm: p.get("action_width") if minimum else None for arm, p in points.items()})


def _verdict(checks):
    """A missing measurement can never satisfy a gate."""
    if any(value is not None and not value for value in checks):
        return False
    return None if None in checks else True


def _le(x, y):
    """Include equality when pooling has rounded a boundary by a few ulps."""
    return x <= y or (isfinite(x) and isfinite(y) and x - y <= 4 * max(ulp(x), ulp(y)))


def _speed(timing):
    if not timing or timing.get("workloads", 12) != 12 or timing.get("reps", 10) != 10:
        return None
    return (timing["a8_a1"] <= 1.30 and timing["utility8"] >= timing["utility1"]
            and timing["a8_a6"] < 1. and timing["equivalent"])


def _uncertain(bs, replays):
    """Point passes touching a threshold are not population guarantees."""
    limits = []
    for name, key, threshold in (("coverage_a8", "lower95", .90),
                                 ("service_a8", "lower95", .80),
                                 ("service_gain", "lower95", -.02),
                                 ("full_cover_a8", "upper95", .05),
                                 ("accuracy_a8", "lower95", .85)):
        value = bs["A3"][name][key]
        if value is None or (value <= threshold if key == "lower95" else value >= threshold):
            limits.append(name)
    for name, stats in replays.items():
        if stats["coverage_a8"]["lower95"] <= .90:
            limits.append(name + "_coverage")
    for rival in ("A1", "A2"):
        if bs[rival]["utility_gain"]["lower95"] <= 0:
            limits.append("utility_vs_" + rival)
        if bs[rival]["cvar90_delta"]["upper95"] >= 0:
            limits.append("tail_vs_" + rival)
    return limits


def evaluate_gates(rows, *, timing=None, pulse=None, integrity=True, expected_bundles=None,
                   draws=BOOTSTRAP_DRAWS):
    """Evaluate §5.4 point gates separately from one-sided screening evidence.

    Missing denominators or workloads leave gates open. The caller supplies
    integrity attestations for the visibility boundary and protected edits,
    which cannot be inferred from the numeric point scores alone.
    """
    rows = list(rows)
    active = [r for r in rows if r.get("policy", "active") == "active"]
    fast = [r for r in active if r.get("delay", 2) == 2]
    main = [r for r in fast if r["scenario"] in MAIN]
    slow = [r for r in active if r.get("delay") == 20 and r["scenario"] in MAIN]
    expected = set(expected_bundles) if expected_bundles is not None else {r["bundle"] for r in main}
    by_cell = defaultdict(set)
    for r in fast + slow:
        if r["scenario"] in (*MAIN, "R0", "R5"):
            by_cell[r["arm"], r["scenario"], r.get("delay", 2)].add(r["bundle"])
    missing = {}
    for delay, cells in [(2, (*MAIN, "R0", "R5")), (20, MAIN if slow else ())]:
        for name in cells:
            for arm in ARMS:
                actual = by_cell[arm, name, delay]
                if actual != expected:
                    missing[f"{arm}/{name}/{delay}"] = sorted(actual ^ expected)
    silent = silent_bounds(rows)
    attested = all(integrity.values()) if isinstance(integrity, Mapping) else bool(integrity)
    passed = (bool(expected) and not missing and attested
              and not any(r.get("ledger_breach") or r.get("failed") or
                          r.get("integrity") is False for r in rows)
              and not any(group["review"] for group in silent.values()))
    verdict = {"Integrity": passed, "G1": None, "G2": None, "G3": _speed(timing),
               "Added Mechanism": None, "screen": False, "missing": missing,
               "expected_bundles": len(expected), "checks": {}, "silent": silent,
               "bootstrap": {}, "slow_bootstrap": None, "clustered": {}}
    if not passed:
        return verdict
    p = _main_points(main)
    a = p["A8"]
    null = _by_arm(r for r in fast if r["scenario"] == "R0")
    ret = _by_arm(r for r in fast if r["scenario"] == "R5")
    delay = _by_arm(r for r in active if r["scenario"] == "delay_alt10")
    replay = {}
    matched = {"main": _matched_widths(p)}
    for family in REAL:
        batch = [r for r in active if r["scenario"] == family]
        if batch:
            replay[family] = _by_arm(batch)
            matched[family] = _matched_widths(replay[family])
            verdict["clustered"][family] = clustered_bootstrap(batch, draws=draws)
    points = dict(main=p, slow=_main_points(slow) if slow else None, null=null,
                  r5=ret, delay=delay, replay=replay,
                  matched_action_widths=matched)
    # Record both tasks and all rolling landmark strata separately from the
    # primary cycle-80 descriptive replay, never as 20-step FD003 windows.
    fd = [r for r in rows if r["scenario"] == "FD003" and r.get("landmark") is not None]
    points["fd003_landmarks"] = {
        f"{mark}/{task}": _by_arm(r for r in fd if r["landmark"] == mark and r["task"] == task)
        for mark, task in sorted({(r["landmark"], r["task"]) for r in fd})}
    points["all_cell_accuracy"] = {}
    for arm in ARMS:
        labelled = [r for r in active if r["arm"] == arm and r.get("accuracy") is not None
                    and r["scenario"] not in REAL]
        if labelled:
            points["all_cell_accuracy"][arm] = _macro(labelled, "accuracy")
    verdict["points"] = points
    bs = verdict["bootstrap"]
    for b in ("A1", "A2", "A3", "A4", "A5"):
        bs[b] = paired_bootstrap(main, b, draws=draws)
    if slow:
        verdict["slow_bootstrap"] = paired_bootstrap(slow, draws=draws)
    paired = {}
    for name, baselines in (("R0", ("A3",)), ("R4", ("A3",)),
                            ("R5", ("A3", "A4", "A5")), ("delay_alt10", ("A7",))):
        batch = [r for r in (active if name == "delay_alt10" else fast) if r["scenario"] == name]
        if batch:
            paired[name] = {b: paired_bootstrap(batch, b, draws=draws) for b in baselines}
    for policy in ("fixed", "masked"):
        for lag in (2, 20):
            batch = [r for r in rows if r.get("policy") == policy and r["scenario"] in MAIN
                     and r["delay"] == lag]
            if batch:
                paired[f"{policy}_t-{lag}"] = paired_bootstrap(batch, draws=draws)
    verdict["paired_cells"] = paired
    coverage = {"main": _le(.90, a["coverage"])}
    coverage.update({name: _le(.90, data["A8"]["coverage"]) for name, data in replay.items()})
    efficient = {"main": _efficiency(p)}
    efficient.update({name: _efficiency(data) for name, data in replay.items()})
    service = _le(max(.80, p["A3"]["service"] - .02), a["service"])
    covers = _le(a["full_cover"], .05)
    verdict["G1"] = _verdict([*coverage.values(), service, covers,
                               *(v for data in efficient.values() for v in data.values())])
    recovery = {b: p[b]["r20"] > 0 and _le(a["r20"], .70 * p[b]["r20"])
                for b in ("A3", "A4", "A5")}
    both = a["both_recall"]
    forget = ret["A8"]["forgetting"]
    retention = {
        "first20_A4": ret["A8"]["return_r20"] < ret["A4"]["return_r20"],
        "first20_A5": ret["A8"]["return_r20"] < ret["A5"]["return_r20"],
        "mean_A3": _le(ret["A8"]["return_loss"], ret["A3"]["return_loss"] + .01),
        "forgetting_A5": None if forget is None or ret["A5"]["forgetting"] is None
        else forget < ret["A5"]["forgetting"]}
    diagnosis = dict(macro=_le(.85, a["accuracy"]), both=None if both is None else _le(.85, both),
                     null=_le(null["A8"]["null_call"], .05))
    utility = a["utility"] > p["A3"]["utility"]
    verdict["G2"] = _verdict([*diagnosis.values(), *recovery.values(), utility,
                              *retention.values()])
    mechanism = {"pulse": pulse, "same_risk_budget": None, "service_gain": None}
    if "A8" in delay and "A7" in delay:
        # Both guards have the same global alpha=.1,beta=2 envelope. Keep the
        # separate empirical coverage screen even if both pathwise tests pass.
        mechanism["same_risk_budget"] = all(_le(.90, delay[b]["coverage"])
                                            and not delay[b]["ledger_breach"] for b in ("A7", "A8"))
        mechanism["service_gain"] = delay["A8"]["service"] > delay["A7"]["service"]
    verdict["Added Mechanism"] = _verdict(list(mechanism.values()))
    direction = all(bs["A3"][k]["lower95"] > 0 for k in ("utility_gain", "recovery_gain"))
    slow_margin = verdict["slow_bootstrap"]
    verdict["checks"] = dict(
        coverage=coverage, efficiency=efficient, service=service, full_covers=covers,
        diagnosis=diagnosis, recovery=recovery, utility=utility, retention=retention,
        mechanism=mechanism, positive_direction_A3=direction,
        active_diagnosis_direction=None if not slow else slow_margin["recovery_gain"]["lower95"] > 0,
        uncertain_thresholds=_uncertain(bs, verdict["clustered"]),
        recovery_uncertain=[b for b in recovery if bs[b]["r20_threshold"]["upper95"] >= 0])
    verdict["screen"] = (direction and len(replay) == len(REAL)
                         and all(verdict[k] for k in ("G1", "G2", "G3", "Added Mechanism")))
    return verdict
