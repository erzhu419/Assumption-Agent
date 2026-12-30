"""Path A1. Reversible diagnoses and clean, post-fork repair validation.

Run with python3 -m hegel_v2.phase2_path_a_diagnosis --workers 16 --out DIR.
The controller sees only the public prefix. The evaluator owns the clock
window, truth, outcome labels and comparisons between arms.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np

from . import eval_metrics, imm_a3
from .contracts import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED
from .controllers import A8, _Factored, make_controller
from .env import Environment
from .phase2_adaptive_silent import cp
from .runner import _null_maxima, _safe


DEV_A1 = tuple(range(50000, 50032))
EVAL_A1 = tuple(range(51000, 51128))
MARGINAL = "A8_decoupled_marginal"
PERSIST = "A8_decoupled_persist"
SHAM = "A8_sham_no_repair"
ARMS = ("A3", "A4", "A8_orig", MARGINAL, PERSIST, SHAM)
SCENARIOS = ("R0", *eval_metrics.MAIN, "R5")
DELAYS = (2, 20)
WRONG = {"R1": "H", "R2": "H", "R3": "V"}
COUNTS = ("writes_proposed", "writes_committed", "writes_rejected_insufficient",
          "writes_rejected_sse", "wrong_axis_write_events")


def _marginal(masses, tau_m):
    p0, h, v, both = masses
    oh = (h + both) / max(1.e-300, p0 + v)
    ov = (v + both) / max(1.e-300, p0 + h)
    label = ("BOTH" if ov > tau_m else "H") if oh > tau_m else (
        "V" if ov > tau_m else "NONE")
    return label, float(max(oh, ov))


class _Validated(_Factored):
    """Acquisition and shadow inference use A8's joint odds in both arms."""

    def __init__(self, owner):
        super().__init__(owner)
        self.mode, self.tau_m = owner.mode, owner.tau_m
        self._latch_tick = self._latched_law = None
        self._contrary = 0
        self._previous_raw = "NONE"
        self.validation = dict.fromkeys(COUNTS, 0)
        self._released = ()

    def _ingest(self, view):
        pair = super()._ingest(view)
        self._released = tuple(self.frames[a.tick - view.tick] for a in view.new_audits)
        return pair

    def _persist(self, tick, alarm_raw, law, released=()):
        """Count only fresh crossings. A continuing BOTH cannot extend its latch."""
        crossing = alarm_raw == "BOTH" and self._previous_raw != "BOTH"
        self._previous_raw = alarm_raw
        if self._latch_tick is not None:
            self._contrary = self._contrary + 1 if alarm_raw in ("H", "V") else 0
            incompatible = any(
                f.audit is not None and
                (f.audit - f.atoms[0])**2 <= (2 * self.clean_sd)**2 and
                (f.audit - f.atoms[self._latched_law])**2 > (3 * self.clean_sd)**2
                for f in released)
            if incompatible and law == self._latched_law:
                crossing = False  # The raw call stands, but cannot renew the vetoed law.
            if tick - self._latch_tick >= 20 or self._contrary >= 2 or incompatible:
                self._latch_tick = self._latched_law = None
        if crossing and self._latch_tick is None:
            self._latch_tick, self._latched_law = tick, law
            self._contrary = 0
            self._latch_odds = self.odds
        return "BOTH" if self._latch_tick is not None else alarm_raw

    def _diagnose(self):
        raw, mask = super()._diagnose()
        self.alarm_raw = raw
        alert, self.marginal_odds = _marginal(self.alarm_masses, self.tau_m)
        if mask:
            p = self._alarm_weights.reshape(-1, self._nv)
            self._candidate = {"H": int(p.sum(1).argmax()), "V": int(p.sum(0).argmax())}
        if self.mode == "persist":
            law = self._candidate["H"] if raw == "BOTH" else None
            alert = self._persist(self.frames[-1].tick, raw, law, self._released)
        # No alert, including a latched BOTH, can add a bit to this mask.
        return alert, mask

    @staticmethod
    def _passes(n, candidate_sse, unchanged_sse):
        return n >= 2 and candidate_sse < unchanged_sse - 1.e-9

    def _validate(self, axis, frames, candidate):
        """Replay from the fork without touching the shadow IMM.

        Count individually corroborating points. Include ties and adverse
        evidence in the aggregate SSE. Score both sensor continuations
        before updating either on that frame. Only standards and released
        (audit, ordinary) pairs participate in the V replay.
        """
        n = 0
        proposed = unchanged = 0.
        sensor = None
        if axis == "H":
            for f in frames:
                if f.audit is None:
                    continue
                new_error = float(f.audit - f.atoms[candidate])**2
                old_error = float(f.audit - f.atoms[self.law])**2
                n += new_error < old_error
                proposed += new_error
                unchanged += old_error
        elif axis == "V":
            m = self.model
            b, g = m.reset_mean[candidate]
            cov = m.reset_cov[candidate]
            sensor = (b, g, cov[0, 0], 0., cov[1, 1])
            baseline = frames[0].sensor
            drift = m.drift[candidate]
            for f in frames:
                if drift and abs(sensor[0]) < .4:
                    sensor = (sensor[0] + drift, *sensor[1:])
                reads = [(float(p.probe_id == "std_1"), p.value) for p in f.probes
                         if p.probe_id in ("std_0", "std_1") and p.value is not None]
                if f.audit is not None and f.y is not None:
                    reads.append((f.audit, f.y))
                for z, y in reads:
                    new_error = float(y - sensor[0] - sensor[1]*z)**2
                    old_error = float(y - baseline[0] - baseline[1]*z)**2
                    n += new_error < old_error
                    proposed += new_error
                    unchanged += old_error
                sensor = self._sensor_update(sensor, f)
                baseline = self._sensor_update(baseline, f)
        else:
            raise ValueError("Unknown write axis")
        return n, proposed, unchanged, sensor

    def _repair(self, view, alarm, mask):
        if self.frozen or self.mode == "sham" or not mask:
            self.forks.clear()
            return frozenset()
        t = view.tick
        accepted = set()
        for axis in "HV":
            if axis not in mask:
                self.forks.pop(axis, None)
                continue
            candidate = self._candidate[axis]
            last = self._last.get(axis)
            if last and last[0] == candidate and t - last[1] <= 20:
                self.forks.pop(axis, None)
                continue
            # Keep an uncommitted proposal alive only while the joint rule
            # still permits this same candidate. Never borrow a pre-fork audit.
            pending = self.forks.get(axis)
            if not pending or pending[0] != candidate or pending[1] < self.frames[0].tick:
                self.forks[axis] = candidate, t
            start = self.forks[axis][1]
            block = [f for f in self.frames if f.tick >= start]
            self.validation["writes_proposed"] += 1
            n, new, old, sensor = self._validate(axis, block, candidate)
            if not self._passes(n, new, old):
                key = "writes_rejected_insufficient" if n < 2 else "writes_rejected_sse"
                self.validation[key] += 1
                continue
            if axis == "H":
                self.law = candidate
                self.confirmed[axis] = (t, self.model.laws[candidate], self.xi_A)
            else:
                self.sensor = sensor
                self.confirmed[axis] = (t, self.model.sensors[candidate], sensor)
            self._last[axis] = candidate, t
            del self.forks[axis]
            self.validation["writes_committed"] += 1
            self.repairs.append(dict(tick=t, checkpoint=start, axis=axis, candidate=candidate,
                                     corroborating=n, candidate_sse=new, unchanged_sse=old))
            accepted.add(axis)
        return frozenset(accepted)


class DecoupledA8(A8):
    """A8 with a reversible reporting policy and independent write gate."""

    def __init__(self, *, mode="marginal", tau_m=math.inf, **kwargs):
        if mode not in ("persist", "marginal", "sham"):
            raise ValueError("Unknown alert mode")
        self.mode, self.tau_m = mode, tau_m
        super().__init__(**kwargs)

    def _reset(self):
        self.engine = _Validated(self)
        self.dispatch, self.scope = self.engine.dispatch, self.engine.scope
        self._init_native()


def _controller(arm, phase, thresholds, trace=None):
    common = dict(scenario="main", probe_phase=phase, dev_pool=imm_a3.clean_dev_pool())
    if arm in ARMS[:3]:
        name = "A8" if arm == "A8_orig" else arm
        return make_controller(name, alarm_threshold=thresholds[name], **common)
    mode = {MARGINAL: "marginal", PERSIST: "persist", SHAM: "sham"}[arm]
    return DecoupledA8(mode=mode, tau_m=thresholds["tau_m"],
                       alarm_threshold=thresholds["tau_j"], fixed_trace=trace, **common)


def _null(job):
    """Evaluate the public policies on the paired R0 quiet windows only."""
    bundle, pending, thresholds = job
    frozen = {a: thresholds[a] for a in pending if a in ("A3", "A4", "A8")}
    result = _null_maxima((bundle, frozen))
    if "tau_j" in pending or "tau_m" in pending:
        # Neither reporting map feeds acquisition, dispatch, or repair.
        # Observe both odds series on the same decoupled shadow trajectory.
        for delay in DELAYS:
            env = Environment(bundle, "R0", delay=delay)
            policy = _controller(PERSIST, env.probe_phase, thresholds)
            read = env.reader()
            joint = marginal = 0.
            for tick in range(1, env.onset + 20):
                env.commit(policy(env.start_tick(), read))
                if tick >= env.onset:
                    e = policy.engine
                    joint = max(joint, e.odds)
                    if e._latch_tick is not None:
                        joint = max(joint, e._latch_odds)
                    marginal = max(marginal, e.marginal_odds)
            result["tau_j", delay] = joint
            result["tau_m", delay] = marginal
    return result


def _calibrate(pool, dev):
    """Phase-1 increasing fixed point, ceiling to hundredths after pairing."""
    dev = tuple(dev)
    if set(dev) - set(DEV_A1):
        raise ValueError("Calibration requires bundle IDs from DEV_A1")
    thresholds = dict.fromkeys(("A3", "A4", "A8", "tau_j", "tau_m"), math.inf)
    pending = set(thresholds)
    history = {a: [] for a in thresholds}
    while pending:
        maxima = list(pool.map(_null, [(b, pending, thresholds) for b in dev]))
        updated = set()
        for a in sorted(pending):
            values = sorted(max(m[a, 2], m[a, 20]) for m in maxima)
            q = values[math.ceil(.95*len(values)) - 1]
            proposed = math.ceil(100*q) / 100
            if not math.isfinite(thresholds[a]) or proposed > thresholds[a]:
                thresholds[a] = proposed
                updated.add(a)
            history[a].append(dict(quantile=q, cutoff=thresholds[a]))
        if "tau_j" in updated:
            updated.add("tau_m")
        pending = updated
    return thresholds, history


def _dev_check(job):
    """After freezing thresholds, measure actual calls, including latch carry-in."""
    bundle, scenario, delay, thresholds = job
    rates = {}
    trace = None
    for arm in ARMS:
        env = Environment(bundle, scenario, delay=delay)
        p = _controller(arm, env.probe_phase, thresholds, trace if arm == SHAM else None)
        read = env.reader()
        for _ in range(env.onset + 19):
            env.commit(p(env.start_tick(), read))
        if arm == MARGINAL:
            trace = _trace(env.log)
        if arm == SHAM and _trace(env.log) != trace:
            raise RuntimeError("Sham probe trace mismatch on development replay")
        calls = [e.report.alarm_class for e in env.log[-20:]]
        rates[arm] = (any(a != "NONE" for a in calls) if scenario == "R0"
                      else calls[-1] == "BOTH")
    return rates


def _dev_rates(pool, dev, thresholds):
    jobs = [(b, s, d, thresholds) for b in dev for s in ("R0", "R4") for d in DELAYS]
    rates = {(b, s, d): result for (b, s, d, _), result in
             zip(jobs, pool.map(_dev_check, jobs), strict=True)}
    out = {}
    for arm in ARMS:
        joint = sum(any(rates[b, "R0", d][arm] for d in DELAYS) for b in dev) / len(dev)
        out[arm] = dict(paired_null=joint)
        for d in DELAYS:
            out[arm][f"d{d}"] = {
                s: sum(rates[b, s, d][arm] for b in dev) / len(dev) for s in ("R0", "R4")}
        if joint > .05:
            raise RuntimeError(f"R0 calibration failed for {arm} on the frozen dev replay")
    return out


def _trace(log):
    return {e.view.tick: tuple(p.probe_id for p in e.probes) for e in log if e.probes}


def _sample(env, arm, row, policy):
    """One compact line per episode, with aligned tick columns and sparse reads."""
    log = env.log
    record = dict(bundle=env.bundle_id, scenario=env.scenario, delay=env.delay,
                  onset=env.onset, arm=arm, metrics=row, probes={}, ticks=[],
                  columns=["x", "previous_y", "released_audits", "target", "alarm",
                           "writes", "z_hat", "band_low", "band_high", "role",
                           "actions", "loss"])
    for event in log:
        r, v = event.report, event.view
        if event.probes:
            record["probes"][v.tick] = [(p.probe_id, p.value, p.cost) for p in event.probes]
        record["ticks"].append([
            v.x_t, v.prev_y_obs, [(a.tick, a.z_clean) for a in v.new_audits],
            env.truth(v.tick).z_clean, r.alarm_class, sorted(r.write_mask), r.z_hat,
            r.band_low, r.band_high, r.source_role, r.actions, event.loss.total])
    if isinstance(policy, DecoupledA8):
        record["repairs"] = policy.engine.repairs
    return json.dumps(_safe(record), separators=(",", ":"), allow_nan=False)


def _episode(env, policy):
    memory = {}

    def issue(view, buy):
        report = policy(view, buy)
        if view.tick in (128, 256):
            memory[view.tick] = policy.xi_A
        return report

    log = env.run(issue)
    targets = [env.truth(t).z_clean for t in range(1, env.horizon + 1)]
    scenario = env.scenario
    forgetting = (eval_metrics.a_law_forgetting(memory[128], memory[256], env.xi_A)
                  if scenario == "R5" else None)
    score = eval_metrics.score_episode(log, targets, onset=env.onset, scenario=scenario,
                                       forgetting=forgetting, ledger=policy.ledger,
                                       probe_cap=env.probe_cap)
    window = log[env.onset - 1:env.onset + 19]
    calls = [event.report.alarm_class for event in window]
    label = eval_metrics.EXPECTED.get(scenario)
    first = calls.index(label) if label in calls and scenario in eval_metrics.MAIN else None
    axis = WRONG.get(scenario)
    wrong = sum(axis in event.report.write_mask for event in window)
    committed = sum(len(event.report.write_mask) for event in log)
    counts = dict.fromkeys(COUNTS, 0)
    if isinstance(policy, DecoupledA8):
        counts.update(policy.engine.validation)
        if counts["writes_committed"] != committed:
            raise RuntimeError("Reported write count differs from the commit log")
    else:
        counts["writes_proposed"] = counts["writes_committed"] = committed
    counts["wrong_axis_write_events"] = sum(axis in e.report.write_mask for e in log)
    row = {k: score[k] for k in ("accuracy", "null_call", "r20", "coverage", "ledger_breach",
                                 "probes", "forgetting")}
    row.update(first=first, wrong_write=int(wrong > 0), validation=counts,
               false_declaration=int(axis is not None and any(a in (axis, "BOTH") for a in calls)),
               wrong_write_full=int(counts["wrong_axis_write_events"] > 0),
               false_declaration_full=int(axis is not None and any(
                   e.report.alarm_class in (axis, "BOTH") for e in log)))
    if scenario == "R5":
        row.update(return_r20=score["return_r20"], return_loss=score["return_loss"],
                   failed_reactivations=int(abs(memory[256] - env.xi_A) > 1.e-9))
    return row


def _paired(job):
    bundle, scenario, delay, thresholds, sample = job
    rows, logs = {}, []
    trace = paid = None
    for arm in ARMS:
        env = Environment(bundle, scenario, delay=delay)
        p = _controller(arm, env.probe_phase, thresholds, trace if arm == SHAM else None)
        rows[arm] = _episode(env, p)
        if arm == MARGINAL:
            trace = _trace(env.log)
            paid = [e.probes for e in env.log]
        if arm == SHAM:
            if (trace != _trace(env.log) or paid != [e.probes for e in env.log] or
                    p.engine.forks or rows[arm]["validation"]["writes_committed"]):
                raise RuntimeError("Sham must replay every read and disable every write")
            rows[arm]["trace_matched"] = True
        if sample:
            logs.append(_sample(env, arm, rows[arm], p))
    return rows, logs


def _contrast(left, right, indices, unit=1):
    """Resample paired bundle differences, retaining all four main cells together."""
    gap = np.asarray(left) - np.asarray(right)
    boot = gap[indices].mean(axis=1) / unit
    lo, hi = np.quantile(boot, [.025, .975])
    return dict(difference=float(gap.mean()) / unit, ci95=[float(lo), float(hi)])


def _timing(rows):
    times = [r["first"] for r in rows if r["first"] is not None]
    held = sum(r["accuracy"] for r in rows)
    return dict(episodes=len(rows), ever_correct=len(times), correct_at_deadline=held,
                mean_first_correct_ticks=sum(times)/len(times) if times else None,
                survival_to_deadline=held/len(rows),
                survival_given_correct_call=held/len(times) if times else None)


def _cents(loss):
    value = round(100 * loss)
    if abs(value / 100 - loss) > 1.e-10:
        raise ValueError("R20 loss off the Phase-1 cent grid")
    return value


def _summarize(data, indices):
    n = len(data["A3"]["R0"])
    recalls = {a: [r["accuracy"] for r in rows["R4"]] for a, rows in data.items()}
    losses = {a: [sum(_cents(r["r20"]) for r in cluster)
                  for cluster in zip(*(rows[s] for s in eval_metrics.MAIN), strict=True)]
              for a, rows in data.items()}
    return_cents = {a: sum(_cents(r["return_r20"]) for r in rows["R5"])
                    for a, rows in data.items()}
    unit = 100 * len(eval_metrics.MAIN)
    arms = {}
    for a, cells in data.items():
        all_rows = [r for group in cells.values() for r in group]
        main = [r for s in eval_metrics.MAIN for r in cells[s]]
        timing = {s: _timing(cells[s]) for s in eval_metrics.MAIN}
        timing["pooled"] = _timing(main)
        k = sum(recalls[a])
        paired = {b: _contrast(recalls[a], recalls[b], indices) for b in ("A8_orig", "A4")}
        comparisons = {b: _contrast(losses[a], losses[b], indices, unit)
                       for b in (SHAM, "A8_orig", "A4", "A3")}
        ratio = Fraction(sum(losses[a]), sum(losses["A3"])) if sum(losses["A3"]) else None
        pure = {}
        for s, axis in WRONG.items():
            pure[s] = dict(wrong_axis=axis)
            for suffix in ("", "_full"):
                key = "wrong_write" + suffix
                v = [r[key] for r in cells[s]]
                control = [r[key] for r in data["A4"][s]]
                pure[s][key] = sum(v) / n
                pure[s][key + "_vs_A4"] = _contrast(v, control, indices)
                decl = "false_declaration" + suffix
                pure[s][decl] = sum(r[decl] for r in cells[s]) / n
        coverage = {s: math.fsum(r["coverage"] for r in rows)/n for s, rows in cells.items()}
        r5_return = return_cents[a] / (100 * n)
        arms[a] = dict(
            r4_both_recall=k/n, r4_both_count=k, r4_cp95_lower=cp(k, n, .05)[0],
            r4_vs=paired, macro_accuracy=sum(r["accuracy"] for r in main)/len(main),
            timing=timing, r0_false_calls=sum(r["null_call"] for r in cells["R0"])/n,
            pure_axis=pure, r20=sum(losses[a])/(unit*n), r20_vs=comparisons,
            r20_ratio_A3=float(ratio) if ratio is not None else None,
            r20_ratio_A3_exact=str(ratio) if ratio is not None else None,
            r5_return_r20=r5_return, r5_return_loss=r5_return / 20,
            r5_return_sum_strict_001=return_cents[a] <= return_cents["A3"] + n,
            r5_forgetting=math.fsum(r["forgetting"] for r in cells["R5"])/n,
            failed_reactivations=sum(r["failed_reactivations"] for r in cells["R5"]),
            coverage=coverage, min_coverage=min(coverage.values()),
            min_episode_coverage=min(r["coverage"] for r in all_rows),
            ledger_breaches=sum(r["ledger_breach"] for r in all_rows),
            mean_reads=math.fsum(r["probes"] for r in all_rows)/len(all_rows),
            validation={key: sum(r["validation"][key] for r in all_rows) for key in COUNTS},
            episode_validation={s: [[r["validation"][key] for key in COUNTS] for r in group]
                                for s, group in cells.items()})
    checks = {}
    for a in (MARGINAL, PERSIST):
        r = arms[a]
        pure = r["pure_axis"]
        checks[a] = dict(
            r4_both=r["r4_both_recall"] >= .85,
            r0_null=r["r0_false_calls"] <= .05,
            **{f"{s}_{axis}_writes": pure[s]["wrong_write"] <= .05 for s, axis in WRONG.items()},
            r3_vs_A4=pure["R3"]["wrong_write_vs_A4"]["ci95"][1] < 0,
            r5_return=return_cents[a] <= return_cents["A3"] + 20 * n,
            reactivation=r["failed_reactivations"] == 0,
            coverage=r["min_coverage"] >= .90, ledger=r["ledger_breaches"] == 0)
    passing = [a for a, flags in checks.items() if all(flags.values())]
    matched = sum(r["trace_matched"] for group in data[SHAM].values() for r in group)
    return dict(arms=arms, checks=checks, passing_arms=passing,
                gate="PASS" if passing else "FAIL", sham_trace_matches=matched,
                ledger_breaches=sum(arm["ledger_breaches"] for arm in arms.values()))


def _interval(result):
    lo, hi = result["ci95"]
    return f"{result['difference']:+.5f} [{lo:+.5f}, {hi:+.5f}]"


def _summary(report):
    heading = "Smoke run" if report["fast_smoke"] else "Confirmatory run"
    lines = ["# Path A1 | Decoupled diagnosis and validated repair", "",
             f"{heading} with {len(report['dev_bundles'])} dev and "
             f"{len(report['eval_bundles'])} evaluation bundles. Primary d2 gate "
             f"**{report['gate']}**.", "",
             "Joint and marginal cutoffs use the paired R0 maximum across both delays. "
             "R4 was scored after freezing all cutoffs.", "",
             " | ".join(f"{a} = {t:.2f}" for a, t in report["thresholds"].items()), "",
             "| Dev arm | Paired R0 | R0 d2 | R0 d20 | R4 d2 | R4 d20 |",
             "|---|---:|---:|---:|---:|---:|"]
    for a, r in report["dev_rates"].items():
        lines.append(f"| {a} | {r['paired_null']:.4f} | {r['d2']['R0']:.4f} | "
                     f"{r['d20']['R0']:.4f} | {r['d2']['R4']:.4f} | {r['d20']['R4']:.4f} |")
    for delay, result in report["delays"].items():
        lines.extend(["", f"## {delay} | {result['gate']}", "",
                      "| Arm | R4 BOTH | CP lower | R0 | Macro | First correct | Survival | "
                      "R20 | R20/A3 | R5 return | R5 return_loss | r5_return_sum_strict_001 | "
                      "Forgetting | Failed | Min coverage | Breaches |",
                      "|---|" + "---:|" * 15])
        for a, r in result["arms"].items():
            timing = r["timing"]["pooled"]
            first = timing["mean_first_correct_ticks"]
            first_text = f"{first:.3f}" if first is not None else "n/a"
            lines.append(
                f"| {a} | {r['r4_both_recall']:.4f} | {r['r4_cp95_lower']:.4f} | "
                f"{r['r0_false_calls']:.4f} | {r['macro_accuracy']:.4f} | {first_text} | "
                f"{timing['survival_to_deadline']:.4f} | {r['r20']:.5f} | "
                f"{r['r20_ratio_A3_exact']} | {r['r5_return_r20']:.5f} | "
                f"{r['r5_return_loss']:.6f} | {r['r5_return_sum_strict_001']} | "
                f"{r['r5_forgetting']:.4g} | {r['failed_reactivations']} | "
                f"{r['min_coverage']:.4f} | {r['ledger_breaches']} |")
        lines.extend(["", "| Arm | Cell | False declaration | Wrong write | Write difference vs A4 [95% CI] |",
                      "|---|---|---:|---:|---:|"])
        for a, r in result["arms"].items():
            for s, q in r["pure_axis"].items():
                lines.append(f"| {a} | {s} | {q['false_declaration']:.4f} | "
                             f"{q['wrong_write']:.4f} | {_interval(q['wrong_write_vs_A4'])} |")
        lines.extend(["", "| Arm | Outcome | Comparator | Difference [95% CI] |",
                      "|---|---|---|---:|"])
        for a, r in result["arms"].items():
            for measure in ("r4_vs", "r20_vs"):
                for b, gap in r[measure].items():
                    if a != b:
                        lines.append(f"| {a} | {measure.split('_')[0].upper()} | {b} | {_interval(gap)} |")
        lines.append("")
        for a, flags in result["checks"].items():
            failures = [k for k, ok in flags.items() if not ok]
            lines.append(f"- {a} failed {', '.join(failures)}." if failures else f"- {a} passed.")
    lines.extend(["", "## Reading the results", "", *report["definitions"].values(), ""])
    return "\n".join(lines)


def run(out, workers=1, fast_smoke=False):
    start = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = DEV_A1[:2] if fast_smoke else DEV_A1
    evaluation = EVAL_A1[:2] if fast_smoke else EVAL_A1
    imm_a3.clean_dev_pool()
    data = {d: {a: {s: [] for s in SCENARIOS} for a in ARMS} for d in DELAYS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        thresholds, history = _calibrate(pool, dev)
        rates = _dev_rates(pool, dev, thresholds)
        frozen = perf_counter()
        jobs = [(b, s, d, thresholds, b in evaluation[:8])
                for b in evaluation for s in SCENARIOS for d in DELAYS]
        with gzip.open(out / "a1_raw_sample.jsonl.gz", "wt", compresslevel=2) as stream:
            for (_, s, d, _, _), (rows, logs) in zip(jobs, pool.map(_paired, jobs), strict=True):
                for a, row in rows.items():
                    data[d][a][s].append(row)
                for line in logs:
                    stream.write(line + "\n")
    n = len(evaluation)
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))
    delays = {f"d{d}": _summarize(data[d], indices) for d in DELAYS}
    definitions = dict(
        checkpoint="Each axis forks at its first joint permission for the candidate. A change "
                   "of candidate or loss of permission resets it. Only released evidence with "
                   "issue tick at or after this fork counts. Two points must individually "
                   "favor the candidate and aggregate SSE must improve by more than 1e-9.",
        validation="Per-episode count rows follow eval bundle order. Counts cover the whole "
                   "episode. Each gated axis attempt is a proposal. Frozen policies count "
                   "their actual write bits as proposals. Wrong-axis counts use pure cells only.",
        latch="The persistent arm latches on a fresh raw BOTH crossing. Audit vetoes use "
              "audits released after the latch, including those issued earlier.",
        r5_return="R5 return sums loss over 20 ticks. The primary r5_return gate follows "
                  "Phase 1 and allows mean per-tick return_loss up to A3 + 0.01, equivalent "
                  "to A3 + 0.20 over 20 ticks. The secondary diagnostic r5_return_sum_strict_001 "
                  "checks A3 + 0.01 over 20 ticks and does not affect the gate.",
        timing="First correct call is a mean tick offset from onset among episodes with a "
               "correct call by onset + 19. Survival requires a correct call by then and "
               "the exact label at the deadline. The JSON also gives conditional survival.",
        wrong_axis="False declarations and wrong writes count any occurrence during the "
                   "20-tick window. Fields ending in _full use the entire episode.",
        uncertainty=f"CP is the one-sided 95% Clopper-Pearson lower limit. Differences use "
                    f"{BOOTSTRAP_DRAWS:,} paired bundle draws with seed {BOOTSTRAP_SEED} "
                    "and percentile 95% intervals. R20 averages R1–R4 within each bundle.")
    result = _safe(dict(
        fast_smoke=fast_smoke, dev_bundles=dev, eval_bundles=evaluation,
        sample_bundles=evaluation[:8], thresholds=thresholds, calibration=history,
        dev_rates=rates, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        episode_validation_columns=COUNTS, definitions=definitions,
        delays=delays, primary="d2", gate=delays["d2"]["gate"],
        ledger_breaches=sum(d["ledger_breaches"] for d in delays.values()),
        sham_trace_matches=sum(d["sham_trace_matches"] for d in delays.values()),
        seconds=dict(dev=frozen - start, eval_and_summary=perf_counter() - frozen)))
    (out / "a1_metrics.json").write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    (out / "a1_summary.md").write_text(_summary(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fast-smoke", action="store_true")
    result = run(**vars(parser.parse_args(argv)))
    print(json.dumps({k: result[k] for k in ("fast_smoke", "thresholds", "gate",
                                              "ledger_breaches", "sham_trace_matches", "seconds")}))


if __name__ == "__main__":
    main()
