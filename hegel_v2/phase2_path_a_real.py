"""Path A2. Matched real replays and the smooth/abrupt interaction.

Only episode construction and scoring see the intervention, split or onset.
A2 and the signed A8 variants use separate train-only prefixes for their
respective acquisition schedules. No fitted value is chosen on a test trace.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import real_replays as real
from .contracts import ALPHA, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from .controllers import A8, make_controller, retro_adj
from .ledger import verify_interval_invariant

DETREND = "NOAA_detrended_2sided"
STREAM_TRAIN = tuple(range(51900, 51916))
STREAM_DEV = tuple(range(51916, 51932))
STREAM_EVAL = tuple(range(52000, 52064))
STREAM_VARIANTS = ("null", "smooth_drift", "abrupt_offset", "abrupt_polarity_flip")
STREAM_SCALE = .30
BASELINES = ("A1", "A2", "A3_orig", "A8_orig")
CANDIDATE = "A8_signed_cal"
ABLATION = (*BASELINES, "A8_orig_single", "A8_signed_hull", CANDIDATE)
METRICS = ("utility", "coverage", "service")
ACI_STEP = .01


def archive_counts():
    """Rejoin the three disjoint calendar ranges, counting each month once."""
    parts = [real.noaa_pairs(split) for split in ("train", "dev", "eval")]
    counts = {site: len(set().union(*(p[site] for p in parts))) for site in parts[0]}
    if counts != real.NOAA_ARCHIVE_COUNTS or sum(counts.values()) != 1225:
        raise ValueError(f"NOAA archive join mismatch {counts}")
    return counts


def _peers(train, site):
    peers = defaultdict(list)
    for other, archive in train.items():
        if other != site:
            for date, values in archive.items():
                peers[date].append(values)
    return {date: np.mean(values, axis=0) for date, values in peers.items()}


def _residuals(archive, baseline):
    return [z - baseline(real._month(d)) for d, (z, _) in archive.items()]


def _residual_cuts(train):
    """Pool the same out-of-station residuals used as clean training targets."""
    rows = []
    for site, records in train.items():
        baseline, _, _ = real._noaa_fit(_peers(train, site))
        rows.extend(_residuals(records, baseline))
    return real._quartiles(rows)


def noaa_detrended_episodes(split):
    """Use the frozen NOAA wire (including calendar gaps and credit release).

    The task, residual units and thresholds distinguish these episodes from the
    original ppm replay. Only the previous observed residual can enter x_t.
    """
    train = real.noaa_pairs("train")
    cuts = _residual_cuts(train)
    selected = train if split == "train" else real.noaa_pairs(split)
    for site, records in selected.items():
        fit = _peers(train, site) if split == "train" else train[site]
        baseline, discrepancy, _ = real._noaa_fit(fit)
        months = {real._month(d): pair for d, pair in records.items()}
        start = sorted(months)[len(months)//3] + int(real._rng(site).integers(-3, 4))
        onset = next(i for i, m in enumerate(months, 1) if m >= start)
        variants = [("null", 0)]
        if split != "train":
            variants.extend((v, k) for v in ("offset", "ramp") for k in real.OFFSETS)
            variants.append(("polarity_flip", 1))
        for name, k in variants:
            points, targets = [], []
            last, prediction, paid = None, 0., 0.
            for month, (clean, flask) in months.items():
                offers = ()
                if last is not None and month - last == real.NOAA_FLASK_LAG:
                    offers = (("std_0", "lagged flask discrepancy", float(paid)),)
                base = baseline(month)
                residual = clean - base
                observed = clean
                if month >= start:
                    fraction = min(1., (month-start+1)/12) if name == "ramp" else 1.
                    observed = (base - residual if name == "polarity_flip"
                                else clean + k * real.SCALES["NOAA"] * fraction)
                points.append(real._Point(month, (month % 12 + 1.,), prediction,
                                          observed - base, offers))
                targets.append(residual)
                last, prediction = month, observed - base
                paid = observed - flask - discrepancy[month % 12]
            yield real.RealEpisode("NOAA", site, f"{name}/{k:+d}", tuple(targets),
                                   tuple(points), cuts, onset, bool(k), task="detrended_2sided")


class _Stream(real.RealEpisode):
    @property
    def scale(self):
        return STREAM_SCALE


def _signal(seed):
    rng = np.random.default_rng(seed)
    onset = int(rng.integers(35, 56))
    t = np.arange(1, 121)
    x = np.sin(2*np.pi*t/24 + rng.uniform(0., 2*np.pi)) + .004 * (t - 60)
    mean = x + .15 * x**3
    return onset, x, mean, mean + rng.normal(0., .05, len(t)), rng.normal(0., .08, len(t))


@lru_cache(maxsize=1)
def _stream_cuts():
    return real._quartiles(np.concatenate([_signal(i)[3] for i in STREAM_TRAIN]))


def continuous_episodes(seed):
    """120 requests, shared clean innovations and reference noise within seed.

    Public coordinates carry the exogenous covariate. The native forecast
    propagates the last sensor reading by the known smooth increment, as in
    the calendar replay. A standard at tick t measures the bias of reading
    t-1 (a zero-bias warm-up at tick 1), never the current clean target.
    """
    onset, x, mean, clean, noise = _signal(seed)
    ticks = np.arange(1, 121)
    for name in STREAM_VARIANTS:
        if seed in STREAM_TRAIN + STREAM_DEV and name != "null":
            continue
        bias = np.zeros(len(clean))
        if name == "smooth_drift":
            bias = 1.5 * np.maximum(0., ticks-onset) / (120-onset)
        elif name == "abrupt_offset":
            bias[ticks >= onset] = 1.5
        gain = np.where((name == "abrupt_polarity_flip") & (ticks >= onset), -1., 1.)
        observed = gain * clean + bias
        points = []
        for i, u in enumerate(x):
            prediction = mean[i] + (observed[i-1] - mean[i-1] if i else 0.)
            offers = ()
            if i % 6 == 0:
                value = (bias[i-1] if i else 0.) + noise[i]
                offers = (("std_0", "lagged bias", float(value)),)
            points.append(real._Point(i+1, (float(u),), float(prediction),
                                      float(observed[i]), offers))
        yield _Stream("continuous", str(seed), name, tuple(map(float, clean)),
                      tuple(points), _stream_cuts(), onset, name != "null")


def _scheduled(tick, first_paid):
    return (tick-1) % 6 == 0 or (tick == 2 and not first_paid)


def _shift(value, previous, bias, threshold):
    # A large paid jump is applied immediately. Smaller fluctuations use a
    # fixed exponential smoother to limit reference noise.
    if previous is None or abs(value-previous) > threshold:
        return value
    return .5 * (bias + value)


def _paid_trace(episode, *, scheduled):
    spent = 0
    first_paid = False
    for tick, point in enumerate(episode.points, 1):
        read = None
        if (point.offers and spent < episode._allowance(tick)
                and (not scheduled or _scheduled(tick, first_paid))):
            read = point.offers[0][2]
            spent += 1
            first_paid |= tick == 1
        yield read


def _jump_threshold(traces):
    # Only the acquired scalar sequences enter this dev-null order statistic.
    gaps = [abs(b-a) for reads in traces for a, b in zip(reads, reads[1:])]
    # Singleton tasks have no difference to calibrate and never smooth a read.
    return float(np.quantile(gaps, .95, method="higher")) if gaps else 0.


def _prefix(train, *, scheduled, threshold=0.):
    rows = []
    for ep in train:
        previous, bias = None, 0.
        for p, z, read in zip(ep.points, ep.targets, _paid_trace(ep, scheduled=scheduled),
                              strict=True):
            if read is not None:
                bias = _shift(read, previous, bias, threshold) if scheduled else read
                previous = read
            rows.append(((1., bias/ep.scale), z - (p.prediction - bias)))
    return tuple(rows)


def train_detrended_retro_prefixes(*, scheduled=False, threshold=0.):
    return _prefix(noaa_detrended_episodes("train"), scheduled=scheduled, threshold=threshold)


class _A8Replay(A8):
    """Frozen A8 acquisition and shadow IMM, with an explicit final proposal."""

    signed = True
    hull = False

    def reset(self, *, retro_prefix=(), jump_threshold=0., **kwargs):
        if kwargs.get("scenario") in (DETREND, "continuous"):
            kwargs["scenario"] = "NOAA"
        super().reset(**kwargs)
        if not self.real:
            raise ValueError("expected a real replay wire")
        self.prefix = list(retro_prefix)
        self.jump_threshold = jump_threshold
        self.alpha, self.pending = ALPHA, {}
        self.previous_paid, self.bias = None, 0.
        return self

    def _native(self, view, buy):
        t, s = view.tick, self.scale/.30
        probes = ()
        if view.legal_probes and _scheduled(t, t > 1 and self.origins[1][1]):
            p = buy(view.legal_probes[0])
            if p.value is not None:
                self.correction = p.value
                self.bias = _shift(p.value, self.previous_paid, self.bias, self.jump_threshold)
                self.previous_paid = p.value
                probes = (replace(p, value=p.value/s, probe_id="std_0", level_or_mode=0.),)
        # Keep the legacy latent filter on its original moving origin across
        # all four cells, independent of the final readout and guard.
        origin = view.x_t - self.correction
        self.origins[t] = origin, bool(probes)

        def latent(old, value):
            return .6 + (value - self.origins[old][0])/s

        audits = []
        for a in view.new_audits:
            self.ledger.audit(a.tick, a.z_clean)
            if self.signed:
                features, anchor, raw = self.pending.pop(a.tick)
                self.prefix.append((features, a.z_clean-anchor))
                miss = not raw[0] <= a.z_clean <= raw[1]
                self.alpha = min(.49, max(.001, self.alpha + ACI_STEP*(ALPHA-miss)))
            else:
                self.proposer.audit(a.tick, a.z_clean)
            audits.append(replace(a, z_clean=latent(a.tick, a.z_clean)))
        y = None if view.prev_y_obs is None else latent(t-1, view.prev_y_obs)
        inner = replace(view, new_audits=tuple(audits), x_t=1., legal_probes=(),
                        prev_y_obs=y, thresholds=tuple(latent(t,c) for c in view.thresholds))
        self.engine.forced = probes
        r = self.engine(inner, buy)
        if self.signed:
            anchor = view.x_t - self.bias
            features = (1., self.bias/self.scale)
            design, labels = zip(*self.prefix)
            delta, interval, _, _ = retro_adj(design, labels, features, alpha=self.alpha)
            point = anchor + delta
            base = (anchor + interval[0], anchor + interval[1])
            # ACI scores the same pre-hull signed proposal in both cells.
            self.pending[t] = features, anchor, base
            if self.hull:
                base = (min(base[0], origin+s*(r.base_low-.6)),
                        max(base[1], origin+s*(r.base_high-.6)))
        else:
            point = origin + s*(r.z_hat-.6)
            base = self.proposer.propose(point, self.scale, r.source_role, view.demand_bin)
            self.proposer.register(t, point, self.scale, r.source_role, view.demand_bin)
        return self._issue(view, point, base, r.source_role, r.alarm_class, r.write_mask)


class A8SignedCal(_A8Replay):
    """One signed RetroAdj interval, followed only by the delayed guard."""


class A8SignedHull(_A8Replay):
    hull = True


class A8OrigSingle(_A8Replay):
    signed = False


@dataclass(frozen=True)
class _Fit:
    quantile: float
    a2: tuple
    signed: tuple
    jump: float


def _key(ep):
    if ep.family == "FD003":
        return f"FD003/{ep.task}"
    if ep.task == "detrended_2sided":
        return DETREND
    return ep.family


def _streams(seeds):
    for seed in seeds:
        yield from continuous_episodes(seed)


def _clean_examples(split):
    """Load only the designated clean twins, without exposing eval data."""
    seeds = {"train": STREAM_TRAIN, "dev": STREAM_DEV}[split]
    for loader in (real.noaa_episodes, real.airfoil_episodes, real.yacht_episodes,
                   real.fd003_episodes, noaa_detrended_episodes):
        yield from (ep for ep in loader(split) if not ep.injected)
    yield from _streams(seeds)


def _fit():
    """Complete all fitting and freeze settings before constructing test episodes."""
    q, a2 = real.train_quantiles(), real.train_retro_prefixes()
    train, dev = defaultdict(list), defaultdict(list)
    for ep in _clean_examples("train"):
        train[_key(ep)].append(ep)
    for ep in _clean_examples("dev"):
        trace = tuple(v for v in _paid_trace(ep, scheduled=True) if v is not None)
        dev[_key(ep)].append(trace)

    fits = {}
    for key, examples in train.items():
        jump = _jump_threshold(dev[key])
        signed = _prefix(examples, scheduled=True, threshold=jump)
        if key in (DETREND, "continuous"):
            prefix = (train_detrended_retro_prefixes() if key == DETREND
                      else _prefix(examples, scheduled=False))
            # Same conservative native cold start as the archived static tasks.
            errors = [max(abs(z - p.prediction),
                          *(abs(z - (p.prediction-v)) for _, _, v in p.offers), 0.) / ep.scale
                      for ep in examples for p, z in zip(ep.points, ep.targets, strict=True)]
            quantile = real._conformal_quantile(errors)
        else:
            prefix = real.training_value(a2, examples[0])
            quantile = real.training_value(q, examples[0])
        fits[key] = _Fit(quantile, prefix, signed, jump)
    return fits


def _policy(ep, arm, fit):
    scenario = "NOAA" if ep.family == "continuous" else ep.family
    options = dict(scenario=scenario, scale=ep.scale, train_quantile=fit.quantile)
    if arm == "A2":
        return make_controller(arm, scenario=scenario, scale=ep.scale, retro_prefix=fit.a2)
    if arm in BASELINES:
        return make_controller(arm.removesuffix("_orig"), **options)
    if arm == "A8_orig_single":
        return A8OrigSingle(**options)
    cls = {CANDIDATE: A8SignedCal, "A8_signed_hull": A8SignedHull}[arm]
    return cls(**options, retro_prefix=fit.signed, jump_threshold=fit.jump)


def _oracle(ep, cuts):
    actions = np.array(ep.targets)[:, None] > np.array(cuts)
    ones = int(actions.sum())
    return {"0": int(actions.size - ones), "1": ones,
            "ones_by_cut": actions.sum(axis=0).tolist(), "months": ep.horizon}


def _episodes(fast):
    for ep in real.real_episodes("eval"):
        if not fast:
            yield ep
        elif ep.family == "FD003" and ep.variant.split("/", 1)[1] in ("null/+0", "offset/+1"):
            yield ep
        elif ep.family == "Yacht" and ep.variant in ("reference/1", "no_reference/1"):
            yield ep
        elif ep.family == "Airfoil" and ep.variant in ("high/+0", "shape_ambiguity/+0"):
            yield ep
        elif ep.family == "NOAA" and ep.variant in ("null/+0", "offset/+1"):
            yield ep
    for ep in noaa_detrended_episodes("eval"):
        if not fast or ep.variant in ("null/+0", "polarity_flip/+1"):
            yield ep
    yield from _streams(STREAM_EVAL[:2] if fast else STREAM_EVAL)


def _jobs(fits, fast):
    sweeps = defaultdict(list)
    for ep in _episodes(fast):
        # As in the phase-1 runner, only the independent short-task clusters
        # share a cohort. A new variant, task or station starts a fresh guard.
        local = ep.family not in ("FD003", "Yacht")
        sweeps[_key(ep), ep.variant, ep.cluster if local else None].append(ep)
    return [(group, fits[key]) for (key, _, _), group in sweeps.items()]


def _sweep(job):
    group, fit = job
    key = _key(group[0])
    arms = (*BASELINES, CANDIDATE) if key in (DETREND, "continuous") else ABLATION
    if len({e.cluster for e in group}) != len(group):
        raise ValueError("repeated cluster in a matched sweep")
    cohorts = {arm: real.ReplayCohort() for arm in arms}
    rows = []
    for ep in group:
        reference = None
        scores, features = {}, []
        for arm in arms:
            def factory():
                return _policy(ep, arm, fit)
            controller = factory()

            def issue(view, buy):
                if arm == "A1":
                    features.append((view.x_t, view.clock, view.request_id, *view.coordinates))
                return controller(view, buy)

            log = ep.run(issue, cohort=cohorts[arm])
            if ep.probes_spent > ep.probe_cap:
                raise ValueError("probe cap exceeded")
            if arm.startswith("A8"):
                trace = tuple(event.probes for event in log)
                if arm == "A8_orig":
                    reference = trace
                elif trace != reference:
                    raise ValueError("A8 acquisition mismatch")
            invariant = controller.ledger.verify_invariant(dict(enumerate(ep.targets, 1)))
            suffix = verify_interval_invariant(e.loss.miss for e in log)
            rekey = real.rekey_invariance_check(ep, factory, original=ep.log)
            if not rekey:
                raise RuntimeError(
                    f"rekey invariance failed for {key} {ep.cluster} {ep.variant} {arm}")
            scores[arm] = dict(
                values=(-sum(e.loss.total for e in log), sum(not e.loss.miss for e in log),
                        sum(e.loss.service for e in log)),
                reads=ep.probes_spent, breaches=int(not invariant or not suffix), rekey=rekey)
        rows.append(dict(cluster=ep.cluster, variant=ep.variant, ticks=ep.horizon, scores=scores,
                         passive=features[:ep.onset-1] if ep.family in ("NOAA", "continuous")
                         else features))
    for arm, cohort in cohorts.items():
        if not cohort.ledger.verify_invariant():
            rows[-1]["scores"][arm]["breaches"] += 1
    return key, rows


def _twin_check(key, rows):
    """Compare pre-purchase public wires selected by design, without matching on ID.

    For FD003 the fault already acts on s12 at the only request. Test IDs and
    the three exogenous settings, excluding the fault-exposed s12 features and
    their prediction. The full wire is not an indistinguishable twin there.
    """
    passive = {(r["cluster"], r["variant"]): r["passive"] for r in rows}
    features = []
    fields = "passive wire before onset"
    for row in rows:
        variant = row["variant"]
        if key == "Airfoil":
            if not variant.startswith("shape_ambiguity/"):
                continue
            control = "high/+0"
            fields = "full passive high and shape-ambiguity wires"
        elif key == "Yacht":
            if not variant.startswith("no_reference/"):
                continue
            control = variant.removeprefix("no_")
            fields = "full passive same-gain wires with and without reference"
        elif key.startswith("FD003/"):
            control = key.split("/")[1] + "/null/+0"
            fields = "request ID, clock and operating settings only"
        else:
            control = "null" if key == "continuous" else "null/+0"
        if variant == control:
            continue
        for pair in zip(passive[row["cluster"], control], row["passive"], strict=True):
            for wire in pair:
                if key.startswith("FD003/"):
                    _, clock, request, a, b, c, *_ = wire
                    wire = (a, clock, request, b, c)
                features.append(wire)
    auc = real.twin_id_classifier_auc(features, [0, 1] * (len(features)//2))
    if auc != .5 or features[::2] != features[1::2]:
        raise ValueError(f"public twin mismatch in {key}")
    return dict(twin_id_classifier_auc=auc, twin_pairs=len(features)//2, twin_features=fields)


def _draw_weights(n):
    # Reuse the same cluster multiplicities for every arm and every variant.
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))
    result = np.zeros(indices.shape, dtype=float)
    np.add.at(result, (np.arange(len(indices))[:, None], indices), 1.)
    return result


def _estimate(point, draws):
    result = dict(zip(METRICS, map(float, point)))
    if draws is not None:
        bounds = np.quantile(draws, (.025, .975), axis=0).T
        result["ci95"] = dict(zip(METRICS, bounds.tolist()))
    return result


def _summary(rows):
    clusters = sorted({r["cluster"] for r in rows})
    index = {key: i for i, key in enumerate(clusters)}
    arms = tuple(rows[0]["scores"])
    totals = np.zeros((len(clusters), len(arms), len(METRICS)))
    counts = np.zeros(len(clusters))
    checks = []
    for row in rows:
        c = index[row["cluster"]]
        counts[c] += row["ticks"]
        for i, name in enumerate(arms):
            score = row["scores"][name]
            totals[c, i] += score["values"]
            checks.append(score["rekey"])
    rekey_ok = all(checks)
    if not rekey_ok:
        raise RuntimeError("Cannot summarize a failed rekey invariance check")
    point = totals.sum(axis=0) / counts.sum()
    samples = None
    if len(clusters) > 1:
        weights = _draw_weights(len(clusters))
        weighted = np.einsum("dc,cam->dam", weights, totals)
        samples = weighted / np.einsum("dc,c->d", weights, counts)[:, None, None]
    estimates, paired = {}, {}
    for i, name in enumerate(arms):
        estimates[name] = dict(
            _estimate(point[i], None if samples is None else samples[:, i]),
            reads=sum(row["scores"][name]["reads"] for row in rows),
            ledger_breaches=sum(row["scores"][name]["breaches"] for row in rows))
    # Candidate versus every alternative and all remaining edges of the 2x2.
    contrasts = [(CANDIDATE, ref) for ref in arms if ref != CANDIDATE]
    if "A8_orig_single" in arms:
        contrasts.extend([("A8_orig_single", "A8_orig"), ("A8_signed_hull", "A8_orig")])
    for left, right in contrasts:
        i, j = arms.index(left), arms.index(right)
        paired[f"{left} - {right}"] = _estimate(
            point[i] - point[j], None if samples is None else samples[:, i] - samples[:, j])
    if "A8_orig_single" in arms:
        i, j, k, l = map(arms.index, (CANDIDATE, "A8_signed_hull", "A8_orig_single", "A8_orig"))
        paired["single minus hull, signed minus original"] = _estimate(
            (point[i]-point[j]) - (point[k]-point[l]), None if samples is None else
            (samples[:, i]-samples[:, j]) - (samples[:, k]-samples[:, l]))
    return dict(clusters=len(clusters), episodes=len(rows), ticks=int(counts.sum()), arms=estimates,
                paired=paired, rekey_invariance_check=float(rekey_ok),
                rekey_checks=len(checks), ledger_breaches=sum(v["ledger_breaches"]
                                                              for v in estimates.values()))


def _interaction(rows):
    differences = {}
    for row in rows:
        delta = np.subtract(row["scores"][CANDIDATE]["values"], row["scores"]["A2"]["values"])
        differences[row["cluster"], row["variant"]] = delta / row["ticks"]
    clusters = sorted({r["cluster"] for r in rows})
    weights = _draw_weights(len(clusters))
    result = {}
    for key, variants in (("pooled_abrupt", STREAM_VARIANTS[2:]),
                          *((v, (v,)) for v in STREAM_VARIANTS[2:])):
        data = np.array([np.mean([differences[c, v] for v in variants], axis=0)
                         - differences[c, "smooth_drift"] for c in clusters])
        draws = np.einsum("dc,cm->dm", weights, data) / len(clusters)
        result[key] = _estimate(data.mean(axis=0), draws)
    return result


def _lineage(key, rows, fit, episodes):
    output = _summary(rows)
    output.update(_twin_check(key, rows))
    output["fit"] = dict(quantile=fit.quantile, jump_threshold=fit.jump,
                         a2_prefix_rows=len(fit.a2), signed_prefix_rows=len(fit.signed))
    if key in ("NOAA", DETREND):
        controls = {ep.cluster: ep for ep in episodes if not ep.injected}
        output["oracle_actions"] = {s: _oracle(ep, ep.thresholds) for s, ep in controls.items()}
        output["per_station"] = {s: _summary([r for r in rows if r["cluster"] == s])
                                 for s in controls}
        output["leave_one_station_out"] = {s: _summary([r for r in rows if r["cluster"] != s])
                                           for s in controls}
        if key == DETREND:
            output["thresholds"] = episodes[0].thresholds
            output["two_sided"] = all(
                any(0 < ones < d["months"] for ones in d["ones_by_cut"])
                for d in output["oracle_actions"].values())
            # Distinguish cross-fitted training targets from in-sample residuals.
            diagnostic = {}
            for s, archive in real.noaa_pairs("train").items():
                baseline, _, _ = real._noaa_fit(archive)
                cuts = real._quartiles(_residuals(archive, baseline))
                diagnostic[s] = dict(_oracle(controls[s], cuts), thresholds=cuts)
            output["station_in_sample_cut_diagnostic"] = diagnostic
    if key == "continuous":
        output["variants"] = {v: _summary([r for r in rows if r["variant"] == v])
                              for v in STREAM_VARIANTS}
        output["interaction"] = _interaction(rows)
    return output


def _markdown(result):
    def interval(est, metric):
        lo, hi = est["ci95"][metric]
        return f"{est[metric]:+.5f} [{lo:+.5f}, {hi:+.5f}]"

    data = result["lineages"]
    mode = "smoke" if result["fast_smoke"] else "confirmatory"
    lines = [
        f"# Path A2 signed residual calibration ({mode})", "",
        "Utility is negative loss per request including paid reads. Coverage and service "
        "use issued bands after the delayed guard. Paired 95% percentile intervals resample "
        "whole clusters with replacement, retaining all variants and all arms together. "
        "For FD003 and Yacht, cluster-bootstrap intervals are conditional on the observed "
        "cohort guard trajectory.",
        "", f"Across all lineages the guards recorded {result['ledger_breaches']} breaches.",
        "", "| Task | Arm | Utility | Coverage | Service | Reads |",
        "|---|---|---:|---:|---:|---:|"]
    for key, cell in data.items():
        for arm, m in cell["arms"].items():
            lines.append(f"| {key} | {arm} | {m['utility']:.5f} | {m['coverage']:.2%} | "
                         f"{m['service']:.2%} | {m['reads']} |")
    lines.extend(["", "## Signed single interval minus A2", "",
                  "| Task | Clusters | Utility gain [95% CI] | Rekey | Twin AUC |",
                  "|---|---:|---:|---:|---:|"])
    for key, cell in data.items():
        gain = interval(cell["paired"][f"{CANDIDATE} - A2"], "utility")
        lines.append(f"| {key} | {cell['clusters']} | {gain} | "
                     f"{cell['rekey_invariance_check']:.2%} | {cell['twin_id_classifier_auc']:.4f} |")
    lines.extend(["", "FD003 uses cycle 80 and tests twin IDs, clocks and operating settings. "
                  "The sensor features already contain the intervention at the only request.",
                  "", "## NOAA oracle decisions", "",
                  "Quartiles use pooled leave-one-station-out training residuals. "
                  "The final station baselines use only 1998–2010. Counts cover each evaluation "
                  "month once, before duplicating the targets across interventions.",
                  "", "| Station | Archive months | Detrended zeros | Detrended ones | "
                  "Zeros with station in-sample cuts |",
                  "|---|---:|---:|---:|---:|"])
    for site, count in result["archive_counts"].items():
        actions = data[DETREND]["oracle_actions"][site]
        diagnostic = data[DETREND]["station_in_sample_cut_diagnostic"][site]
        lines.append(f"| {site} | {count} | {actions['0']} | {actions['1']} | {diagnostic['0']} |")
    stream = data["continuous"]
    lines.extend(["", "## Continuous streams", "",
                  "The contrast subtracts the smooth-drift gain over A2 from the abrupt gain "
                  "over A2. Pooled abrupt gives equal weight to the offset and polarity variants.",
                  "", "| Contrast | Utility [95% CI] | Coverage [95% CI] | Service [95% CI] |",
                  "|---|---:|---:|---:|"])
    for key, value in stream["interaction"].items():
        lines.append("| " + " | ".join([key, *(interval(value, m) for m in METRICS)]) + " |")
    lines.extend(["", "The JSON includes all paired contrasts, individual stations, "
                  "leave-one-station-out estimates and each continuous variant.", ""])
    return "\n".join(lines)


def run(out, workers=1, fast_smoke=False):
    if workers < 1:
        raise ValueError("expected at least one worker")
    fits = _fit()
    counts = archive_counts()
    jobs = _jobs(fits, fast_smoke)
    episodes, scores = defaultdict(list), defaultdict(list)
    for group, _ in jobs:
        episodes[_key(group[0])].extend(group)
    if workers == 1:
        for job in jobs:
            key, rows = _sweep(job)
            scores[key].extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, rows in pool.map(_sweep, jobs):
                scores[key].extend(rows)
    cells = {k: _lineage(k, scores[k], fits[k], episodes[k]) for k in fits}
    if not fast_smoke and not cells[DETREND]["two_sided"]:
        raise RuntimeError(f"{DETREND} requires both oracle actions at a fixed cut per station")
    level, change = [cells[f"FD003/{task}"]["arms"][CANDIDATE] for task in ("level", "change")]
    result = dict(
        fast_smoke=fast_smoke, archive_counts=counts, archive_total=sum(counts.values()),
        lineages=cells, ledger_breaches=sum(v["ledger_breaches"] for v in cells.values()),
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, level=.95,
                       unit="engine, hull, chord-velocity group, station or stream",
                       estimator="request-weighted paired percentile"),
        design=dict(aci_step=ACI_STEP, alpha_clip=[.001, .49], fd003_landmark=80,
                    jump_rule="dev clean 95th higher quantile of absolute paid differences",
                    small_shift_weight=.5, stream_train=STREAM_TRAIN, stream_dev=STREAM_DEV,
                    stream_eval=STREAM_EVAL[:2] if fast_smoke else STREAM_EVAL,
                    residual_thresholds="pooled train targets, leave one station out",
                    interaction="(signed - A2) abrupt minus (signed - A2) smooth"),
        fd003_targets=dict(level_service=level["service"] >= .25,
                           change_service=change["service"] > 0,
                           coverage=min(level["coverage"], change["coverage"]) >= .90))
    output = Path(out)
    output.mkdir(exist_ok=True, parents=True)
    (output / "a2_metrics.json").write_text(json.dumps(result, allow_nan=False) + "\n",
                                           encoding="utf8")
    (output / "a2_summary.md").write_text(_markdown(result), encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fast-smoke", action="store_true")
    args = parser.parse_args()
    result = run(args.out, args.workers, args.fast_smoke)
    print(f"A2 wrote {len(result['lineages'])} task summaries to {args.out}, "
          f"{result['ledger_breaches']} ledger breaches")


if __name__ == "__main__":
    main()
