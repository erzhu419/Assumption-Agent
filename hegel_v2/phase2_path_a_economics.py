"""Path A3. Paired decision-value frontiers for Path C and its routing variants.

Only delayed clean evidence can commit a repair. The evaluator prices the
same issued paths at every wrong cost and read price, including exact crossings.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from itertools import count, product, repeat
from pathlib import Path
from time import perf_counter

import numpy as np

from . import imm_a3
from .contracts import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, MAIN_THRESHOLDS, PROBE_COST, ProbeResult
from .ledger import WHOLE_SPACE, OneSidedGroupLedger, verify_interval_invariant
from .phase2_adaptive_silent import (
    BURST, DE, DELAY, DEV, FIXED, SIGMA_REF, SLOTS, SUPPORT, T, W, WORLDS, Episode,
    Trace, _Continuation, _Frame, _decusum, _matched, _noise, _uniform, adaptive,
    burst, calibrate, confirmations, cp, lattice, make_episode, window_lr, write_ticks,
)

ECON_BUNDLES = tuple(range(53000, 53256))
CAP = 320
SCALE = 10_000
PROBE_MICRO = (5, 10, 20, 50, 100, 200)
EXPOSED = (.70, .85, 1., 1.15)
E3 = "E3_defensive_high_miss"
E4 = "E4_lifetime_calibrated_active"
LIFETIME_CAP = 600
DEV_LIMIT = Fraction(42, 1000)
WRONG_COSTS = {E3: (1, 5, 10, 20), E4: (1, 5, 10)}
REGIMES = {
    "E0_frozen_ref": (MAIN_THRESHOLDS, DELAY, 2000),
    "E1_exposed_thresholds_d20": (EXPOSED, DELAY, 2000),
    "E1_exposed_thresholds_d100": (EXPOSED, 100, 2000),
    "E2_high_stakes": (EXPOSED, DELAY, 5000),
    E3: (EXPOSED, DELAY, 2000),
    E4: (EXPOSED, DELAY, 2000),
}
DETECTORS = (FIXED, BURST, DE)
PAID = tuple(f"{m}/{a}" for m in DETECTORS for a in ("A3", "A8"))
FREE = ("Audit-Only", "Zero-Probe")
ARMS = PAID + ("Audit-Only", "No-Repair", "Zero-Probe")


def utility_micro(wrong, holds, reads, hold_micro, probe_micro, wrong_micro=SCALE):
    """Negative episode cost before per-tick normalization. Accept counts or arrays."""
    if hold_micro % 4 or wrong_micro % 4:
        raise ValueError("hold and wrong costs must divide exactly across four decisions")
    return -(wrong * (wrong_micro // 4) + holds * (hold_micro // 4) + reads * probe_micro)


def _delay(public, delay):
    if not DELAY <= delay < T - 1:
        raise ValueError("invalid audit delay")
    if delay == DELAY:
        return public
    audit = np.full_like(public.audit, np.nan)
    audit[:, delay:] = public.audit[:, DELAY:DELAY + T - delay]
    return Episode(public.reference, public.ordinary, audit)


def delayed_episode(ids, world, delay):
    """Evaluator only. Shift the frozen release tape without changing any noise."""
    original, tau = make_episode(ids, world)
    return _delay(original, delay), tau


def delayed_write_ticks(public, delay):
    """Independent evaluator check using Path C's aligned pairs on a shifted tape."""
    if delay == DELAY:
        return write_ticks(public)
    audit = np.full_like(public.audit, np.nan)
    audit[:, DELAY:DELAY + T - delay] = public.audit[:, delay:]
    first = write_ticks(Episode(public.reference, public.ordinary, audit))
    return np.where(first, first + delay - DELAY, 0)


# The frozen native kernel batches factored replay only. A flat replay at
# d=100 otherwise invokes tens of thousands of small NumPy calls per path.
# Fuse JointIMM.predict/read over the exact same suffix, reusing advance and
# condition from the frozen kernel. The state layout is 7n weights, 2n means,
# 4n covariance entries. A reference-only run uses _Continuation._flat.
_FLAT = r"""
static void flat_predict(int h, int v, double hazard, const double *reset,
        const double *cov, const double *drift, const double *Q,
        const double *prior, double *out) {
    int n = h*v;
    advance(h, v, hazard, prior, out);
    const double *m = prior+7*n, *P = m+2*n;
    double *mean = out+7*n, *C = mean+2*n;
    double mass[n], same[n], stats[n][7], moved[n][7], sums[v][7];
    marginal(n, out, mass);
    memset(sums, 0, sizeof sums);
    for (int i=0; i<n; ++i) {
        same[i] = (1-hazard)*prior[i]+prior[2*n+i]+prior[3*n+i]
                + prior[5*n+i]+prior[6*n+i];
        double change = prior[n+i] + (7*hazard/16)*prior[i];
        stats[i][0] = 1.;
        stats[i][1] = m[2*i];
        stats[i][2] = m[2*i+1];
        for (int k=0; k<4; ++k)
            stats[i][3+k] = P[4*i+k]+m[2*i+k/2]*m[2*i+k%2];
        for (int k=0; k<7; ++k)
            sums[i%v][k] += (moved[i][k] = change*stats[i][k]);
    }
    for (int i=0; i<n; ++i) {
        double kept[7];
        for (int k=0; k<7; ++k)
            kept[k] = (same[i]*stats[i][k]+(sums[i%v][k]-moved[i][k])/(h-1))
                     / (mass[i]>0 ? mass[i] : 1.);
        double b = 1.-kept[0];
        for (int k=0; k<2; ++k) mean[2*i+k] = kept[k+1]+b*reset[2*i+k];
        for (int k=0; k<4; ++k) {
            int a = 2*i+k/2, j = 2*i+k%2;
            C[4*i+k] = kept[3+k]+b*(cov[4*i+k]+reset[a]*reset[j])
                     + (Q[k]-mean[a]*mean[j]);
        }
        if (fabs(mean[2*i]) < .4) mean[2*i] += drift[i];
    }
}

static void flat_read(int n, double *w, double y, double z, const double *design,
                      double noise) {
    double *m = w+7*n, *P = m+2*n, ll[n];
    for (int i=0; i<n; ++i, m+=2, P+=4) {
        if (design) z = design[i];
        double e = y-(m[0]+m[1]*z);
        double a = P[0]+P[1]*z, b = P[2]+P[3]*z, s = a+b*z+noise;
        double gain[2] = {a/s, b/s};
        m[0] += gain[0]*e;
        m[1] += gain[1]*e;
        ll[i] = -.5*(e*e/s+log(s));
        /* Joseph covariance update from imm_a3._kalman. */
        double A[4] = {1.-gain[0], -gain[0]*z, -gain[1], 1.-gain[1]*z};
        double AP[4];
        for (int k=0; k<4; ++k)
            AP[k] = A[2*(k/2)]*P[k%2]+A[2*(k/2)+1]*P[2+k%2];
        for (int k=0; k<4; ++k)
            P[k] = AP[2*(k/2)]*A[2*(k%2)]+AP[2*(k/2)+1]*A[2*(k%2)+1]
                 + noise*gain[k/2]*gain[k%2];
    }
    condition(n, w, ll);
}

void flat_replay(int h, int v, double hazard, int steps, int finalized,
        const double *reset, const double *cov, const double *drift, const double *Q,
        const double *design, const double *tape, double sd, double ref, double obs,
        double *checkpoint, double *forecast_out) {
    int n = h*v;
    double scratch[13*n], ll[n], *state = checkpoint;
    for (int t=0; t<steps; ++t, tape+=4) {
        double *next = state == scratch ? forecast_out : scratch;
        flat_predict(h, v, hazard, reset, cov, drift, Q, state, next);
        state = next;
        for (int i=2; i<4; ++i)
            if (!isnan(tape[i])) flat_read(n, state, tape[i], 0., NULL, ref);
        if (!isnan(tape[1])) {
            for (int i=0; i<n; ++i) {
                double d = (design[i]-tape[1])/sd;
                ll[i] = -.5*d*d;
            }
            condition(n, state, ll);
        }
        flat_read(n, state, tape[0], tape[1], isnan(tape[1]) ? design : NULL, obs);
        if (t+1 == finalized) memcpy(checkpoint, state, 13*n*sizeof(double));
    }
    double *dest = state == forecast_out ? scratch : forecast_out;
    flat_predict(h, v, hazard, reset, cov, drift, Q, state, dest);
    if (dest != forecast_out) memcpy(forecast_out, dest, 13*n*sizeof(double));
}
"""


@lru_cache(None)
def _flat_kernel():
    """Same in-memory build as the frozen kernel, with a distinct loader path."""
    try:
        fd = os.memfd_create("hegel-flat")
        try:
            subprocess.run(
                ["cc", "-std=c99", "-O3", "-march=native", "-fPIC", "-pipe", "-shared",
                 "-ffp-contract=off", "-x", "c", "-", "-lm", "-o", f"/proc/self/fd/{fd}"],
                input=(imm_a3._KERNEL + _FLAT).encode(), check=True, pass_fds=(fd,),
                capture_output=True)
            kernel = ctypes.CDLL(f"/proc/{os.getpid()}/fd/{fd}").flat_replay
        finally:
            os.close(fd)
    except (OSError, AttributeError, subprocess.CalledProcessError):
        return None
    i, d, p = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    kernel.argtypes = [i, i, d, i, i] + [p]*6 + [d]*3 + [p]*2
    kernel.restype = None
    return kernel


class _DelayedContinuation(_Continuation):
    """Preserve Path C's posterior checkpoint and replay the unresolved suffix."""
    def __init__(self, arm, delay):
        super().__init__(arm)
        self.delay = delay

    def ingest(self, probes, ordinary, audit):
        if self.delay == DELAY:
            return super().ingest(probes, ordinary, audit)
        if self.pending:
            self.pending[-1].y = ordinary
        if audit is not None:
            self.pending[-self.delay].audit = audit
        self.pending.append(_Frame(probes, self.atoms))

    def _flat(self, history, finalized):
        if imm_a3._native is None or _flat_kernel() is None:
            return super()._flat(history, finalized)
        m, s = self.model, self.checkpoint
        tape = np.full((len(history), 4), np.nan)
        for row, frame in zip(tape, history):
            row[0], row[1] = frame.y, frame.audit
            for i, probe in enumerate(frame.probes):
                if probe.probe_id != "std_0":
                    return super()._flat(history, finalized)
                row[i + 2] = probe.value
        check = np.concatenate((s.weights, s.mean.ravel(), s.cov.ravel()))
        forecast = np.empty_like(check)
        _flat_kernel()(m.nh, m.nv, m.hazard, len(history), finalized, *m._reset_ptrs,
                       imm_a3.Q.ctypes.data, self.design.ctypes.data, tape.ctypes.data,
                       self.engine.clean_sd, SIGMA_REF**2, imm_a3.R,
                       check.ctypes.data, forecast.ctypes.data)

        def unpack(a):
            return imm_a3._State(a[:7*m.n], a[7*m.n:9*m.n].reshape(m.n, 2),
                                 a[9*m.n:].reshape(m.n, 2, 2))

        if finalized:
            self.checkpoint = unpack(check)
        return unpack(forecast)

    def proposal(self):
        if self.delay == DELAY:
            return super().proposal()
        history = self.pending[:-1]
        finalized = max(0, len(self.pending) - self.delay)
        m = self.model
        if not self.factored:
            state = self._flat(history, finalized)
        elif history:
            _, _, state = m.replay_factored(self.checkpoint, history, sd=self.engine.clean_sd,
                                             reference_noise=SIGMA_REF, forecast_next=True)
            if finalized:
                self.checkpoint = history[finalized].prior
        else:
            state = m.predict_factored(self.checkpoint)
        del self.pending[:finalized]
        for probe in self.pending[-1].probes:
            state = self.engine._assimilate(state, probe)
        p = m.marginal(state).reshape(m.nh, m.nv).sum(axis=1)
        return imm_a3._single_band(p, self.atoms, 0.)[2:]


def _traces(ids, reference, params, cap):
    """Path C phase coins and paid observations only. No audit or onset tape."""
    slots = lattice(ids, cap, FIXED)
    if cap == LIFETIME_CAP:
        h, d = params[BURST]["h"], params[BURST]["d"]
        adaptive_trace = burst(reference, cap, h, d, (_uniform(ids, 4)*d).astype(int))
    else:
        adaptive_trace = adaptive(ids, reference, cap)
    return {
        FIXED: Trace(slots, window_lr(reference, slots) >= params[FIXED]),
        BURST: adaptive_trace,
        DE: _decusum(reference, cap, **params[DE]),
    }


def _detection_rates(false_calls, hits, n):
    return dict(n=n, null_false_both_count=false_calls, null_false_both_rate=false_calls/n,
                matched_both_count=hits, matched_both_recall=hits/n,
                within_five_percent=20*false_calls <= n)


@lru_cache(maxsize=1)
def calibrate_lifetime():
    """Freeze E4 on DEV. Scan whole-episode confirmed calls before scoring recall."""
    cap = LIFETIME_CAP
    start = calibrate(cap)
    null, _ = make_episode(DEV, "null")
    allowed = int(DEV_LIMIT * len(DEV))

    # Fixed-LR uses >=. Only exits with an in-horizon confirming observation
    # can contribute to a call. Exclude ties at the first disallowed maximum.
    slots = lattice(DEV, cap, FIXED)
    lr = window_lr(null.reference, slots)
    release = slots//2 + 1
    y = np.take_along_axis(null.ordinary, np.minimum(release, T-1), axis=1)
    valid = (release < T) & (np.abs(y-.6) <= .3)
    peaks = np.where(valid, lr, -np.inf).max(axis=1)
    k = len(DEV)-allowed-1
    cutoff = max(start[FIXED], float(np.nextafter(np.partition(peaks, k)[k], np.inf)))

    # The frozen recursions jump between purchases, vectorized over all DEV
    # paths. Continue the same grid past its nominal end if necessary.
    def admissible(trace):
        return np.count_nonzero(confirmations(trace, null.ordinary).any(axis=1)) <= allowed

    d = 10
    wait = (_uniform(DEV, 4)*d).astype(int)
    for h in count(13):
        if admissible(burst(null.reference, cap, h, d, wait)):
            break
    de = start[DE].copy()
    for tenth in count(round(10*de["A"]), 2):
        de["A"] = tenth/10
        if admissible(_decusum(null.reference, cap, **de)):
            break

    params = {FIXED: cutoff, BURST: dict(h=h, d=d), DE: de}
    changed, tau = make_episode(DEV, "BOTH")
    quiet = _traces(DEV, null.reference, params, cap)
    signal = _traces(DEV, changed.reference, params, cap)
    dev = {}
    for method in DETECTORS:
        false_calls = int(confirmations(quiet[method], null.ordinary).any(axis=1).sum())
        hits = int(_matched(confirmations(signal[method], changed.ordinary), tau).sum())
        if false_calls > allowed:
            raise RuntimeError(f"{method} exceeded the DEV lifetime limit")
        dev[method] = _detection_rates(false_calls, hits, len(DEV))
    return dict(probe_cap=cap, dev_ids=[DEV[0], DEV[-1]], dev_limit=float(DEV_LIMIT),
                max_false_calls=allowed, params=params, dev=dev,
                initial={FIXED: start[FIXED], BURST: dict(h=13, d=d), DE: start[DE]},
                grid_extended={BURST: h > 40, DE: de["A"] > 12.0})


def _decide(public, paid, engine, writes, delay, *, defensive=False):
    """Causal decision layer. Only the release column and past columns are read."""
    probes, provisional, calls = paid
    continuation = _DelayedContinuation(engine, delay) if engine else None
    ledger = OneSidedGroupLedger(global_only=True)
    output = np.empty((T, 2))
    last_clean = SUPPORT[0]
    expires = write = 0
    for i in range(T):
        audit = None
        if i >= delay:
            audit = last_clean = float(public.audit[0, i])
            ledger.audit(i+1-delay, audit)
            if writes and not write and i > delay:
                z = public.audit[0, i-1:i+1]
                y = public.ordinary[0, i-delay:i-delay+2]
                if z[0] == z[1] == 1.2 and y[0]-z[0] < -.3 and y[1]-z[1] < -.3:
                    write = i+1
        ordinary = float(public.ordinary[0, i]) if i else None
        if continuation and not write:
            continuation.ingest(probes[i], ordinary, audit)
        if calls[i]:
            expires = i+delay-1
        elif i < expires and abs(ordinary-.6) > .3:
            expires = i
        if defensive and not write and (provisional[i] or i < expires):
            # A finite SUPPORT issue would reserve a possible miss until audit.
            # Record full cover and serve SUPPORT, just as for a reserve veto.
            base = WHOLE_SPACE
        elif ledger.preview(i+1, SUPPORT, 1) == WHOLE_SPACE:
            base = SUPPORT
        elif write or i < expires:
            base = (1.2, 1.2)
        elif provisional[i]:
            base = SUPPORT
        elif continuation:
            base = continuation.proposal()
        else:
            base = (last_clean, last_clean)
        issued = ledger.issue(i+1, base, 1)
        output[i] = SUPPORT if issued == WHOLE_SPACE else issued
    return output, write, ledger


def _purchases(reference, trace, cap=CAP):
    """Materialize one path as in Path C, with the regime's hard read cap."""
    probes = [() for _ in range(T)]
    provisional = np.zeros(T, bool)
    for slot, alarm in zip(trace.slots[0], trace.exits[0], strict=True):
        if slot == SLOTS:
            break
        tick = slot//2
        probes[tick] += (ProbeResult("std_0", 0., float(reference[slot]), PROBE_COST),)
        provisional[tick] |= alarm
    if sum(map(len, probes)) > cap or any(len(p) > 2 for p in probes):
        raise ValueError("paid trace exceeds the episode or per-tick cap")
    return probes, provisional


def _inputs(ids, public, params, cap=CAP):
    reference = public.reference
    traces = _traces(ids, reference, params, cap)
    free = np.zeros(T, bool)
    inputs = {None: ([()]*T, free, free)}
    for detector, trace in traces.items():
        inputs[detector] = (*_purchases(reference[0], trace, cap),
                            confirmations(trace, public.ordinary)[0])
    return inputs


# All entries are exact integer totals, including the two monetary columns.
_UNITS = dict(coverage=T, service=4*T, event_service=4*W, non_probe_loss=SCALE,
              event_loss_non_probe=SCALE, reads=1, event_reads=1, pre_reads=1,
              wrong=1, holds=1, proper_issues=1, writes=1, ledger_breaches=1)


def _score(output, write, ledger, probes, target, onset, delay, names=None):
    """Evaluator only. A veto is served on the declared support, as in Path C."""
    lo, hi = output.T
    misses = (target < lo) | (target > hi)
    guard_ok = ledger.verify_invariant(dict(enumerate(target, 1)))
    interval_ok = verify_interval_invariant(misses.tolist())
    proper = sum(issue.band != WHOLE_SPACE for issue in ledger.history)
    counts = np.fromiter(map(len, probes), dtype=np.int64, count=T)
    event = slice(onset-1, onset-1+W)
    result = {}
    if names is None:
        names = (name for name in REGIMES if name not in WRONG_COSTS)
    for name in names:
        thresholds, d, hold_micro = REGIMES[name]
        if d != delay:
            continue
        cuts = np.asarray(thresholds)
        yes = lo[:, None] > cuts
        no = hi[:, None] <= cuts
        truth = target[:, None] > cuts
        wrong = ((yes & ~truth) | (no & truth)).sum(axis=1)
        holds = (~(yes | no)).sum(axis=1)
        loss = -utility_micro(wrong, holds, 0, hold_micro, 0)
        result[name] = dict(
            coverage=T-int(misses.sum()), service=T*4-int(holds.sum()),
            event_service=W*4-int(holds[event].sum()), non_probe_loss=int(loss.sum()),
            event_loss_non_probe=int(loss[event].sum()), reads=int(counts.sum()),
            event_reads=int(counts[event].sum()), pre_reads=int(counts[:onset-1].sum()),
            wrong=int(wrong.sum()), event_wrong=int(wrong[event].sum()),
            event_holds=int(holds[event].sum()),
            holds=int(holds.sum()), proper_issues=proper,
            writes=int(bool(write)), ledger_breaches=int(not (guard_ok and interval_ok)))
    return result


def run_bundle(bundle, params, lifetime_params=None):
    """Replay each distinct policy once. Tariffs never enter the decision layer."""
    if lifetime_params is None:
        lifetime_params = calibrate_lifetime()["params"]
    ids = [bundle]
    noise = _noise(ids, 0), _noise(ids, 1)
    result = {name: {a: {} for a in ARMS} for name in REGIMES}
    result["detection"] = {m: {} for m in DETECTORS}
    for world in WORLDS:
        original, tau = make_episode(ids, world, noise=noise)
        inputs = _inputs(ids, original, params)
        lifetime = _inputs(ids, original, lifetime_params, LIFETIME_CAP)
        # Score the actual E4 confirmations, including calls after a write.
        # Only this evaluator uses the private world and matched window.
        for method in DETECTORS:
            calls = lifetime[method][2]
            if world == "null":
                result["detection"][method]["false_call"] = int(calls.any())
            elif world == "BOTH":
                result["detection"][method]["hit"] = int(_matched(calls[None, :], tau)[0])
        target = np.where((np.arange(1, T+1) >= tau[0]) & (world in ("H", "BOTH")), 1.2, .6)
        for delay, variant, paid in (
                (DELAY, None, inputs), (100, None, inputs),
                (DELAY, E3, inputs), (DELAY, E4, lifetime)):
            public = _delay(original, delay)
            expected = delayed_write_ticks(public, delay)[0]
            names = (variant,) if variant else None
            for arm in ARMS:
                if variant and arm in FREE:
                    # Identical no-alarm tapes, delay, cuts and hold cost.
                    result[variant][arm][world] = result["E1_exposed_thresholds_d20"][arm][world]
                    continue
                if variant and arm == "No-Repair":
                    # Disabling writes changes nothing if the gate never fired.
                    burst_row = result[variant][f"{BURST}/A8"][world]
                    if not burst_row["writes"]:
                        result[variant][arm][world] = burst_row
                        continue
                if "/" in arm:
                    method, engine = arm.split("/")
                else:
                    method = BURST if arm == "No-Repair" else None
                    engine = None if arm == "Audit-Only" else "A8"
                writes = arm not in ("No-Repair", "Zero-Probe")
                output, tick, ledger = _decide(public, paid[method], engine, writes, delay,
                                               defensive=variant == E3)
                if tick != (expected if writes else 0):
                    raise RuntimeError("misaligned write")
                for name, row in _score(output, tick, ledger, paid[method][0],
                                        target, tau[0], delay, names).items():
                    result[name][arm][world] = row
    return result


def _multiplicities(n, draws=BOOTSTRAP_DRAWS):
    """Row zero is the actual sample. Subsequent rows resample whole bundles."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.ones((draws+1, n), dtype=np.int64)
    for i in range(1, len(weights), 128):
        rows = weights[i:i+128]
        picks = rng.integers(n, size=rows.shape)
        for row, draw in zip(rows, picks):
            row[:] = np.bincount(draw, minlength=n)
    return weights


def _ci(values, divisor):
    """Resample in integers. Convert to reported units after interpolation."""
    lo, hi = np.quantile(values[1:], [.025, .975])
    return dict(estimate=int(values[0])/divisor, lower95=float(lo)/divisor,
                upper95=float(hi)/divisor)


def _break_even(saved_micro, extra_reads):
    ratio = Fraction(saved_micro, SCALE*extra_reads) if extra_reads else None
    return dict(saved_micro=saved_micro, incremental_reads=extra_reads,
                price=float(ratio) if ratio is not None else None,
                exact=str(ratio) if ratio is not None else None)


def _frontier(samples, episodes):
    loss, reads = samples["non_probe_loss"], samples["reads"]
    event, paid = samples["event_loss_non_probe"], samples["event_reads"]
    return dict(
        utility=[_ci(-loss-price*reads, SCALE*T*episodes) for price in PROBE_MICRO],
        event_loss=[_ci(event+price*paid, SCALE*episodes) for price in PROBE_MICRO],
    )


def _resample(name, bundles, weights):
    """Stack per-world totals, observed macro total, then paired bootstrap totals."""
    keys = (*_UNITS, "event_wrong", "event_holds")
    totals = {}
    for arm in ARMS:
        data = np.array([[[bundle[name][arm][world][k] for k in keys]
                          for world in WORLDS] for bundle in bundles], dtype=np.int64)
        rows = np.vstack((data.sum(axis=0), weights @ data.sum(axis=1)))
        totals[arm] = dict(zip(keys, rows.T))
    return totals


def _summarize(name, n, totals_by_arm, wrong_cost):
    thresholds, delay, hold = REGIMES[name]
    episodes = n*len(WORLDS)
    arms, contrasts, samples = {}, {}, {}
    frontier = dict(arms={}, contrasts={})
    wrong_micro = wrong_cost*SCALE
    for arm, counts in totals_by_arm.items():
        rows = counts.copy()
        if wrong_cost != 1:
            for prefix, key in (("", "non_probe_loss"), ("event_", "event_loss_non_probe")):
                rows[key] = -utility_micro(rows[prefix+"wrong"], rows[prefix+"holds"],
                                           0, hold, 0, wrong_micro)
        fields = samples[arm] = {k: rows[k][len(WORLDS):] for k in _UNITS}
        macro = {k: _ci(fields[k], episodes*unit) for k, unit in _UNITS.items()}
        worlds = {}
        for i, world in enumerate(WORLDS):
            totals = {k: int(rows[k][i]) for k in _UNITS}
            worlds[world] = dict(
                totals=totals, **{k: totals[k]/(n*unit) for k, unit in _UNITS.items()},
                write_rate_cp95=cp(totals["writes"], n, .025))
        priced = frontier["arms"][arm] = _frontier(fields, episodes)
        macro.update(utility=priced["utility"][-1], event_loss=priced["event_loss"][-1])
        arms[arm] = dict(macro=macro, worlds=worlds,
                         minimum_world_coverage=min(r["coverage"] for r in worlds.values()),
                         ledger_breaches=int(fields["ledger_breaches"][0]))

    # Both free controls are always reported. Their empirical ranking is
    # evaluator-only, and cannot alter a detector, forecast or issued band.
    best = min(FREE, key=lambda a: samples[a]["non_probe_loss"][0])
    pairs = list(product(PAID, (*FREE, "No-Repair")))
    pairs += [(f"{m}/A8", f"{m}/A3") for m in DETECTORS]
    pairs += [(f"{m}/{a}", f"{FIXED}/{a}") for m, a in product((BURST, DE), ("A3", "A8"))]
    pairs += [("No-Repair", b) for b in FREE] + [("Zero-Probe", "Audit-Only")]
    # Include the fixed A8 comparator even for A3 arms. Self-contrasts give
    # an exact zero interval and an undefined (zero-read-difference) crossing.
    pairs += list(product(ARMS, (best, f"{FIXED}/A8")))
    for arm, comparator in dict.fromkeys(pairs):
        key = f"{arm} - {comparator}"
        diff = {k: samples[arm][k] - samples[comparator][k] for k in _UNITS}
        be = _break_even(-int(diff["non_probe_loss"][0]), int(diff["reads"][0]))
        priced = frontier["contrasts"][key] = _frontier(diff, episodes)
        macro = {k: _ci(diff[k], episodes*_UNITS[k]) for k in
                 ("service", "event_service", "coverage", "non_probe_loss", "reads")}
        macro.update(utility=priced["utility"][-1], event_loss=priced["event_loss"][-1])
        contrasts[key] = dict(break_even=be, macro=macro)
    frontier["best_arm"] = [
        min(ARMS, key=lambda a: samples[a]["non_probe_loss"][0] + p*samples[a]["reads"][0])
        for p in PROBE_MICRO]
    summary = dict(delay=delay, thresholds=thresholds, hold_cost=hold/SCALE, hold_micro=hold,
                   probe_cap=LIFETIME_CAP if name == E4 else CAP,
                   wrong_cost=wrong_cost, wrong_micro=wrong_micro,
                   arms=arms, best_free_control=best, contrasts=contrasts,
                   ledger_breaches=sum(a["ledger_breaches"] for a in arms.values()),
                   minimum_world_coverage=min(a["minimum_world_coverage"] for a in arms.values()))
    return summary, frontier


def _price_grid(name, cell, frontier):
    """Compact plot coordinates and pointwise paired gate tests on the same draws."""
    best, fixed = cell["best_free_control"], f"{FIXED}/A8"
    coordinates, tests = {}, {}
    for arm, row in cell["arms"].items():
        key = f"{arm} - {best}"
        be = cell["contrasts"][key]["break_even"]
        utility = frontier["arms"][arm]["utility"]
        vs_free = frontier["contrasts"][key]["utility"]
        vs_fixed = frontier["contrasts"][f"{arm} - {fixed}"]["utility"]
        coordinates[arm] = dict(
            regime=name, wrong_cost=cell["wrong_cost"], arm=arm,
            break_even_price=be["price"], break_even_exact=be["exact"],
            utility_at_price_grid=[u["estimate"] for u in utility],
            ci_vs_best_free=[[u["lower95"], u["upper95"]] for u in vs_free],
            ci_vs_fixed=[[u["lower95"], u["upper95"]] for u in vs_fixed])
        if name not in WRONG_COSTS or arm in FREE:
            continue
        positive_be = be["incremental_reads"] > 0 and be["saved_micro"] > 0
        covered = row["minimum_world_coverage"] >= .90
        safe = row["ledger_breaches"] == 0
        points = []
        for i, price in enumerate(PROBE_MICRO):
            beats_free = vs_free[i]["lower95"] > 0
            beats_fixed = vs_fixed[i]["lower95"] > 0
            below = price*be["incremental_reads"] < be["saved_micro"]
            points.append(dict(
                probe_cost=price/SCALE, utility=utility[i], vs_best_free=vs_free[i],
                vs_fixed=vs_fixed[i], below_break_even=below,
                positive_lower95_vs_best_free=beats_free, positive_lower95_vs_fixed=beats_fixed,
                passed=positive_be and below and beats_free and beats_fixed and covered and safe))
        tests[arm] = dict(break_even=be, positive_break_even=positive_be,
                          coverage_ok=covered, zero_ledger_breaches=safe, points=points)
    if tests:
        cell["grid"] = tests
    return dict(best_free_control=best, best_arm=frontier["best_arm"], arms=coordinates)


def _summarize_regime(name, bundles, weights):
    totals = _resample(name, bundles, weights)
    tables, curves = {}, {}
    for cost in WRONG_COSTS.get(name, (1,)):
        cell, grid = _summarize(name, len(bundles), totals, cost)
        curves[str(cost)] = _price_grid(name, cell, grid)
        tables[str(cost)] = cell
        if cost == 1:
            # Preserve the existing one-dollar arms and contrasts interface.
            reference = cell.copy()
            frontier = grid
    if name in WRONG_COSTS:
        reference.pop("grid")
        reference["by_wrong_cost"] = tables
    frontier["by_wrong_cost"] = curves
    return reference, frontier


def _gates(regimes, frontiers):
    """Apply the registered tests without extrapolating beyond grid points."""
    reference = regimes["E0_frozen_ref"]
    negative = {}
    for arm, control in product(PAID, FREE):
        key = f"{arm} - {control}"
        row = reference["contrasts"][key]
        negative[key] = (row["break_even"]["price"] < 0
                         and row["macro"]["utility"]["estimate"] < 0)
    tests = {}
    for name in ("E1_exposed_thresholds_d100", "E2_high_stakes"):
        cell = regimes[name]
        free = cell["best_free_control"]
        contrasts = frontiers[name]["contrasts"]
        tests[name] = {}
        for arm in (f"{BURST}/A8", f"{DE}/A8"):
            base = cell["arms"][arm]
            be = cell["contrasts"][f"{arm} - {free}"]["break_even"]
            below = [i for i, p in enumerate(PROBE_MICRO)
                     if p*be["incremental_reads"] < be["saved_micro"]]
            positive = {b: [contrasts[f"{arm} - {b}"]["utility"][i]["lower95"] > 0
                            for i in below] for b in (free, f"{FIXED}/A8")}
            passed = (base["minimum_world_coverage"] >= .90 and base["ledger_breaches"] == 0
                      and be["price"] > 0 and bool(below) and all(map(all, positive.values())))
            tests[name][arm] = dict(passed=passed, price=be["price"],
                                    grid_below=[PROBE_MICRO[i]/SCALE for i in below],
                                    positive_lower95=positive)
    # The original registered verdict remains separate from the E3/E4 grid.
    grid = {}
    for name in WRONG_COSTS:
        grid[name] = {}
        for cost, table in regimes[name]["by_wrong_cost"].items():
            grid[name][cost] = {
                arm: [p["probe_cost"] for p in test["points"] if p["passed"]]
                for arm, test in table["grid"].items()}
    return dict(negative_reference=negative, reproduced_negative_reference=all(negative.values()),
                passing_prices=grid,
                tests=tests, passed=all(negative.values()) and
                all(t["passed"] for cell in tests.values() for t in cell.values()))


def _format(stat):
    return f'{stat["estimate"]:.7f} [{stat["lower95"]:.7f}, {stat["upper95"]:.7f}]'


def _lifetime_markdown(cell):
    fit, evaluation = cell["calibration"], cell["evaluation"]
    lines = [
        "", "### Confirmed BOTH calls", "",
        f'Only DEV {fit["dev_ids"][0]}–{fit["dev_ids"][1]} set the thresholds. '
        f'The full-episode null limit was {fit["dev_limit"]:.1%} '
        f'({fit["max_false_calls"]} episodes at most). Recall counts calls in the '
        f'{W}-tick matched BOTH window. Evaluation used the frozen thresholds.',
        "",
        "| Detector | Initial parameters | Frozen parameters | DEV false calls | DEV ≤5% | "
        "DEV recall | Eval false calls | Eval ≤5% | Eval recall |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for method in DETECTORS:
        row = [method, str(fit["initial"][method]), str(fit["params"][method])]
        for rates in (fit["dev"][method], evaluation[method]):
            row.extend([f'{rates["null_false_both_count"]}/{rates["n"]} '
                        f'({rates["null_false_both_rate"]:.3%})',
                        "yes" if rates["within_five_percent"] else "no",
                        f'{rates["matched_both_recall"]:.3%}'])
        lines.append("| " + " | ".join(row) + " |")
    extended = [m for m, used in fit["grid_extended"].items() if used]
    lines.extend(["", "The burst scan increments h by 1 and DE increments A by 0.2. "
                  "Fixed-LR excludes ties at the first disallowed confirmable maximum. "
                  f'Extended searches beyond h = 40 or A = 12 included {", ".join(extended) or "none"}.'])
    return lines


def _grid_markdown(name, cell):
    lines = [
        "", f"## {name}", "",
        f'Cap {cell["probe_cap"]}, delay {cell["delay"]}, hold cost {cell["hold_cost"]:.2f}, '
        f'cutoffs {list(cell["thresholds"])}. Minimum world coverage '
        f'{cell["minimum_world_coverage"]:.5%}, {cell["ledger_breaches"]} ledger breaches.',
    ]
    if name == E3:
        lines.extend(["", "Provisional and confirmed alarms serve [0.6, 1.2] as full cover. "
                      "These holds cost service but reserve no miss. Only two consecutive high "
                      "audits with aligned negative residuals commit the high point. "
                      "No-Repair applies the same holds with writes disabled."])
    else:
        lines.extend(["", "A provisional exit holds pending the ordinary observation. "
                      "Confirmation routes to the high point under the reserve until expiry "
                      "or contrary evidence. The delayed write gate is unchanged."])
        lines.extend(_lifetime_markdown(cell))
    lines.extend([
        "", "Each wrong cost reuses the same issued paths and selects the best free control "
        "again. Every paid arm is paired against that control and Fixed-LR/A8. "
        "Break-even is relative to the best free control. A point passes when its price is "
        "strictly below positive break-even, both lower 95% limits exceed zero, minimum "
        "world coverage reaches 90% and the ledger has zero breaches. The fixed arm's "
        "self-comparison is zero.",
    ])
    for cost, table in cell["by_wrong_cost"].items():
        lines.extend([
            "", f'### Wrong cost {cost} with {table["best_free_control"]} as best free control', "",
            "| Arm | Service | Wrong decisions | Holds | Reads | Minimum coverage | Breaches | "
            "Break-even (exact) | Positive |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for arm, row in table["arms"].items():
            values = [f'{row["macro"][k]["estimate"]:.6f}' for k in
                      ("service", "wrong", "holds", "reads")]
            values.extend([f'{row["minimum_world_coverage"]:.4%}', str(row["ledger_breaches"])])
            test = table["grid"].get(arm)
            if test and test["break_even"]["price"] is not None:
                be = test["break_even"]
                values.extend([f'{be["price"]:.8f} ({be["exact"]})',
                               "yes" if test["positive_break_even"] else "no"])
            else:
                values.extend(["–", "–"])
            lines.append(f"| {arm} | " + " | ".join(values) + " |")
        lines.extend([
            "", "#### Paired A8 minus A3 differences", "",
            "The two engines share reads, so these differences hold at every price.", "",
            "| Detector | Utility (95% CI) | Service (95% CI) |", "|---|---|---|",
        ])
        for method in DETECTORS:
            pair = table["contrasts"][f"{method}/A8 - {method}/A3"]["macro"]
            lines.append(f'| {method} | {_format(pair["utility"])} | {_format(pair["service"])} |')
        lines.extend([
            "", "#### Paired utility contrasts by read price", "",
            "| Arm | Price | Utility | vs best free (95% CI) | LB > 0 | "
            "vs Fixed-LR/A8 (95% CI) | LB > 0 | Gate |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for arm, test in table["grid"].items():
            for p in test["points"]:
                flags = ["yes" if p[k] else "no" for k in
                         ("positive_lower95_vs_best_free", "positive_lower95_vs_fixed", "passed")]
                lines.append(f'| {arm} | {p["probe_cost"]} | {p["utility"]["estimate"]:.7f} | '
                             f'{_format(p["vs_best_free"])} | {flags[0]} | '
                             f'{_format(p["vs_fixed"])} | {flags[1]} | {flags[2]} |')
    return lines


def _markdown(report, frontier):
    gate = report["gate"]
    mode = "Smoke check" if report["fast_smoke"] else "Confirmatory run"
    lines = [
        "# Path A3 decision value", "",
        f'{mode} with {report["n"]} paired four-world bundles. Each episode spans {T} ticks. '
        f'The event window spans {W} ticks. The original E0–E2 gate '
        f'{"passed" if gate["passed"] else "failed"}. E3 and E4 have separate pointwise gates.',
        "",
        "Utility is negative total loss divided by the full horizon. The macro average "
        "weights each world equally. Event loss sums the matched window. Whole-space "
        "vetoes serve the declared support [0.6, 1.2]. Proper issues count bands that "
        "passed the reserve before this substitution. Audit-Only follows released labels. "
        "No-Repair uses paid Adaptive-Burst/A8 and Zero-Probe uses unpaid A8. Both disable writes.",
        "",
        f'Paired percentile intervals use {report["bootstrap"]["draws"]:,} draws of whole bundles '
        f"with seed {BOOTSTRAP_SEED}. Integer loss totals include every paid read. "
        "The best free control has the smaller observed non-probe loss. Intervals for "
        "each comparator are pointwise. A negative break-even price against a free "
        "control means sensing loses even with free reads.",
        "",
        f'E0 negative break-even and negative utility contrasts at 0.02 against both '
        f'free controls {"reproduced" if gate["reproduced_negative_reference"] else "did not reproduce"} '
        "across the six detector arms.",
    ]
    for name, cell in report["regimes"].items():
        if name in WRONG_COSTS:
            lines.extend(_grid_markdown(name, cell))
            continue
        best = cell["best_free_control"]
        grid = frontier["regimes"][name]
        lines.extend([
            "", f"## {name}", "",
            f'Delay {cell["delay"]}, hold cost {cell["hold_cost"]:.2f}, cutoffs '
            f'{list(cell["thresholds"])}. Minimum world coverage {cell["minimum_world_coverage"]:.5%}, '
            f'{cell["ledger_breaches"]} ledger breaches. Best free control was {best}.',
            "", "| Arm | Proper issues | Event service | Full service | Non-probe loss | "
            "Reads | Utility at 0.02 | Break-even vs best free |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for arm, row in cell["arms"].items():
            values = [f'{row["macro"][k]["estimate"]:.7f}' for k in
                      ("proper_issues", "event_service", "service", "non_probe_loss",
                       "reads", "utility")]
            be = cell["contrasts"].get(f"{arm} - {best}", {}).get("break_even")
            label = f'{be["price"]:.8f} ({be["exact"]})' if be and be["exact"] else "–"
            lines.append(f'| {arm} | ' + " | ".join(values + [label]) + " |")
        lines.extend([
            "", "### Paired A8 minus A3 differences", "",
            "Detector pairs share each read, so these contrasts apply throughout the grid.",
            "", "| Detector | Utility (95% CI) | Service (95% CI) |", "|---|---|---|",
        ])
        for m in DETECTORS:
            diff = cell["contrasts"][f"{m}/A8 - {m}/A3"]["macro"]
            lines.append(f'| {m} | {_format(diff["utility"])} | {_format(diff["service"])} |')
        lines.extend([
            "", f"### Paired A8 utility differences against {best} and {FIXED}/A8", "",
            "| Price | Best arm | Detector | vs best free (95% CI) | vs fixed (95% CI) |",
            "|---|---|---|---|---|",
        ])
        for i, price in enumerate(frontier["prices"]):
            for m in (BURST, DE):
                diffs = [_format(grid["contrasts"][f"{m}/A8 - {b}"]["utility"][i])
                         for b in (best, f"{FIXED}/A8")]
                lines.append(f'| {price} | {grid["best_arm"][i]} | {m} | '
                             f'{diffs[0]} | {diffs[1]} |')
        for arm, test in gate["tests"].get(name, {}).items():
            verdict = "PASS" if test["passed"] else "FAIL"
            lines.extend(["", f'{arm} **{verdict}**. Grid prices strictly below break-even '
                          f'were {test["grid_below"] or "absent"}.'])
    return "\n".join(lines) + "\n"


def run(out: Path, workers=16, fast_smoke=False):
    if workers < 1:
        raise ValueError("workers must be positive")
    start = perf_counter()
    native = imm_a3._native is not None
    fast_flat = native and _flat_kernel() is not None
    ids = ECON_BUNDLES[:2] if fast_smoke else ECON_BUNDLES
    bundles = []
    with ProcessPoolExecutor(max_workers=min(workers, len(ids))) as pool:
        # The two frozen Path C grid searches are independent. Complete both
        # before dispatching any evaluation bundle, including in smoke mode.
        baseline = pool.submit(calibrate, CAP) if workers > 1 else None
        lifetime = calibrate_lifetime()
        params = baseline.result() if baseline else calibrate(CAP)
        calibrated = perf_counter()
        print(f"Froze Path C and E4 calibration on {len(DEV)} dev bundles", flush=True)
        for result in pool.map(run_bundle, ids, repeat(params), repeat(lifetime["params"])):
            bundles.append(result)
            if len(bundles) % 32 == 0:
                print(f"Economics {len(bundles)}/{len(ids)} bundles", flush=True)
    simulated = perf_counter()
    draws = 256 if fast_smoke else BOOTSTRAP_DRAWS
    weights = _multiplicities(len(ids), draws)
    regimes, frontiers = {}, {}
    for name in REGIMES:
        regimes[name], frontiers[name] = _summarize_regime(name, bundles, weights)
    regimes[E4]["calibration"] = lifetime
    regimes[E4]["evaluation"] = {
        m: _detection_rates(sum(b["detection"][m]["false_call"] for b in bundles),
                            sum(b["detection"][m]["hit"] for b in bundles), len(ids))
        for m in DETECTORS}
    metadata = dict(
        n=len(ids), fast_smoke=fast_smoke, eval=[ids[0], ids[-1]], dev=[DEV[0], DEV[-1]],
        T=T, W=W, support=SUPPORT, worlds=WORLDS, probe_cap=CAP, scale=SCALE,
        probe_caps={name: cell["probe_cap"] for name, cell in regimes.items()},
        wrong_costs={name: WRONG_COSTS.get(name, (1,)) for name in REGIMES},
        wrong_micro=SCALE, probe_micro=PROBE_MICRO, prices=[p/SCALE for p in PROBE_MICRO],
        bootstrap=dict(seed=BOOTSTRAP_SEED, draws=draws, unit="four-world bundle"))
    frontier = dict(**metadata, regimes=frontiers)
    report = dict(**metadata, calibration=params, workers=workers, native_factored=native,
                  native_flat=fast_flat, regimes=regimes, reference_price=PROBE_MICRO[-1]/SCALE,
                  gate=_gates(regimes, frontiers), totals_divisors=_UNITS,
                  ledger_breaches=sum(r["ledger_breaches"] for r in regimes.values()),
                  minimum_world_coverage=min(r["minimum_world_coverage"] for r in regimes.values()))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/"a3_summary.md").write_text(_markdown(report, frontier), encoding="utf-8")
    report["seconds"] = dict(calibration=calibrated-start, simulation=simulated-calibrated,
                             summary=perf_counter()-simulated, total=perf_counter()-start)
    for filename, obj in (("a3_metrics.json", report), ("a3_frontier_data.json", frontier)):
        (out/filename).write_text(json.dumps(obj, allow_nan=False, separators=(",", ":"))+"\n",
                                  encoding="utf-8")
    print(report["seconds"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--fast-smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("workflow/05_phase2_path_a/results/a3"))
    args = parser.parse_args()
    run(args.out, args.workers, args.fast_smoke)


if __name__ == "__main__":
    main()
