"""Paired coarse-to-fine racing, reversible screening and protected challengers.

Run with python3 -m hegel_dualprior.exp1_racing. Calibration finishes before
any holdout job. The timing pass starts only after the accuracy pool exits.
"""

import argparse
import ast
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, replace
from functools import lru_cache
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
if __name__ == "__main__":
    for _var in _THREADS:
        os.environ[_var] = "1"

import numpy as np
from scipy import special
from threadpoolctl import threadpool_info, threadpool_limits

from . import domain_b_discovery as d

PRIMARY, CONFIRMATION = SUBSETS = ("dogma_stress160", "plausible78")
ARMS = ("Champion-ReversibleScreen", "Race-SuccessiveHalving", "IrreversibleScreen",
        "Simplicity-NoScreen", "ShuffledFlat-BIC", "DogmaFixed-NoQuota",
        "DogmaFixed-Quota750", "DogmaAdaptive-Quota750")
CHAMPION, RACE, IRREVERSIBLE, SIMPLE, FLAT, FIXED, QUOTA, ADAPTIVE = ARMS
HEADLINE = (CHAMPION, RACE, IRREVERSIBLE, FLAT)
CAPS = (6000, 12000, 24000)
CHECKPOINTS = (8, 12, 16, 20)
DEV_ORDER, ORDERS = 4831, (4901, 4902, 4903)
DEV, HOLDOUT = tuple(range(8)), tuple(range(1000, 1016))
OUT = Path("workflow/02_exp1_racing/results")
DRAWS = 10_000

# Algebraic roots and rational two-scale forms belong to class 1. A single
# screen or modulation is class 2. Class 3 combines distinct operations.
_OP_COST = {
    "inv_r": 0, "inv_r2": 0,
    "power_law": 1, "two_scale_radial": 1, "rational": 1, "soft_core": 1,
    "saturating": 1, "dipole_plus_monopole": 1, "shifted_soft_inv_r": 1,
    "inverse_cubic": 1, "lorentz_screen": 1, "linear": 1, "quadratic": 1,
    "cubic": 1, "pole": 1, "outer_root": 1, "constant_radial": 1,
    "root_radial": 1, "inverse_root": 1, "inverse_three_halves": 1,
    "affine_radial": 1, "linear_quadratic": 1, "cubic_spring": 1,
    "soft_spring": 1, "lorentz_spring": 1, "shifted_square": 1,
    "shifted_cube": 1, "shifted_inverse_root": 1, "shifted_three_halves": 1,
    "shifted_core": 1, "newton_plus_uniform": 1, "monopole_plus_uniform": 1,
    "newton_plus_linear": 1, "monopole_plus_linear": 1, "soft_dipole": 1,
    "soft_quadrupole": 1, "soft_inverse_fourth": 1, "soft_dipole_gradient": 1,
    "spherical_core": 1, "mixed_rational": 1, "quartic_core": 1, "radial_plateau": 1,
    "quadratic_plateau": 1, "broken_inverse_root": 1, "dual_soft_core": 1, "dual_shift": 1,
    "log_radial": 2, "yukawa_k1": 2, "kk_image_sum": 2, "cos_mod_inv_r": 2,
    "cos_mod_inv_r2": 2, "exp_screened_inv_r": 2, "exp_screened_inv_r2": 2,
    "sin_mod_inv_r": 2, "q_dependent_screen": 2, "gaussian_core": 2,
    "oscillating_radial": 2, "log_screen": 2, "tanh_core": 2, "time_fade": 2,
    "time_rise": 2, "hollow_core": 2, "outward_exp": 2, "log_pole": 2,
    "inner_log": 2, "time_exp": 2, "time_exp2": 2, "gaussian_inv_r": 2,
    "gaussian_inv_r2": 2, "sin_mod_inv_r2": 2,
    "damped_osc_inv_r": 3, "stretched_exp_inv_r": 3, "broken_power_law": 3,
    "screened_shift": 3, "damped_sin_inv_r": 3, "traveling_wave": 3, "dual_exponential": 3,
}
assert _OP_COST.keys() == d._FORMS.keys()


def canonical_complexity(law):
    return (_OP_COST[law.form] + int(law.shape is not None)
            + int(law.sign < 0) + int(law.q_power != 1))


def canonical_base_prior(law):
    return float(np.exp(-0.12 * canonical_complexity(law)))


def canonical_expr_complexity(expr_str):
    """Count syntax-tree operations independently of redundant grouping."""
    tree = ast.parse(expr_str.strip(), mode="eval")
    return sum(isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call)) for node in ast.walk(tree))


def library_for(subset, order, arm):
    if order not in (DEV_ORDER, *ORDERS) or arm not in ARMS or subset not in SUBSETS:
        raise ValueError((subset, order, arm))
    if subset != PRIMARY and arm in ARMS[5:]:
        raise ValueError("Dogma arms require the stress library")
    permutation = order - 4831
    assert 4831 + permutation == order and ORDERS == (4901, 4902, 4903)
    return tuple(replace(law, h_base=1. if arm == FLAT else canonical_base_prior(law))
                 for law in d.build_library(subset, permutation))


# Keep the original scalar point evaluator, expression ordering and ABI.
# Lanes are independent (parameter, trajectory) pairs, including the last
# partially filled vector. There is no mixing of trajectories or time steps.
_INTEGRATOR = r"""
#include <experimental/simd>
#if __has_include("xsf/cephes/k1.h")
#include "xsf/cephes/i1.h"
#include "xsf/cephes/k1.h"
#define HAVE_CEPHES
#endif
namespace sx = std::experimental;
using V = sx::native_simd<double>;
static constexpr int lanes = V::size();

// Use the platform vector math library where it is present. The portable
// path uses the standard SIMD overloads for the same expressions.
#if defined(__AVX512F__) && defined(__GLIBC__) && __GLIBC_PREREQ(2,35)
static __m512d pack(V x) {
    alignas(64) double buf[8];
    x.copy_to(buf, sx::vector_aligned);
    return _mm512_load_pd(buf);
}
static V unpack(__m512d x) {
    alignas(64) double buf[8];
    _mm512_store_pd(buf, x);
    return V(buf, sx::vector_aligned);
}
#define VMATH(name) extern "C" __m512d _ZGVeN8v_##name(__m512d); \
    static V name(V x) { return unpack(_ZGVeN8v_##name(pack(x))); }
VMATH(exp)
VMATH(log)
VMATH(log1p)
VMATH(sin)
VMATH(cos)
VMATH(tanh)
extern "C" __m512d _ZGVeN8vv_pow(__m512d,__m512d);
static V pow(V x, V y) { return unpack(_ZGVeN8vv_pow(pack(x),pack(y))); }
static V pow(V x, double y) { return pow(x,V(y)); }
#endif

static V images(V s, V b) {
    V z = 1/(s*s*s);
    for (int j=1; j<=20; ++j) {
        V d = s*s + (j*b)*(j*b);
        z += 2/(d*sqrt(d));
    }
    return s*z;
}
#ifdef HAVE_CEPHES
// Evaluate SciPy's Cephes K1 expansion across independent lanes.
template<size_t N> static V chebyshev(V x, const double (&c)[N]) {
    V a=c[0], b=0., prev=0.;
    for (size_t i=1; i<N; ++i) {
        prev=b; b=a; a=x*b-prev+c[i];
    }
    return (a-prev)*0.5;
}
static V bessel(V x) {
    using namespace xsf::cephes::detail;
    V out(0.);
    if (sx::any_of(x<=2.)) {
        V u=sx::min(V(2.),x);
        V i1=chebyshev(u/2-2,i1_A)*u*exp(u);
        out=log(u/2)*i1+chebyshev(u*u-2,k1_A)/u;
    }
    if (sx::any_of(x>2.)) {
        V u=sx::max(V(2.),x);
        sx::where(x>2.,out)=exp(-u)*chebyshev(8/u-2,k1_B)/sqrt(u);
    }
    sx::where(x>700.,out)=0.;
    return out;
}
#else
static V bessel(V u) {
    return V([&](auto i) { return bessel(double(u[i])); });
}
#endif
static inline V force(int op, V s, double t, V q, V b) {
    switch(op) {
        // EXPRESSIONS
        default: return V(NAN);
    }
}
extern "C" void integrate(int op, int sign, int power, int n, int batch,
                          double dt, double soft, const double *design,
                          const double *params, double *out) {
    const int count = lround(0.5 / dt);
    const double w = 1/(2-cbrt(2.0));
    const double drift[] = {w/2*dt,(1-w)/2*dt,(1-w)/2*dt,w/2*dt};
    const double kick[] = {-w*dt,-(1-2*w)*dt,-w*dt};
    for (int k=0; k<batch*n; k+=lanes) {
        V x,y,vx,vy,q,a,b;
        const int size = min(lanes, batch*n-k);
        for (int i=0; i<lanes; ++i) {
            int index = k + min(i, size-1);
            const double *r = design + 5*(index%n);
            const double *p = params + 2*(index/n);
            x[i]=r[0]; y[i]=r[1]; vx[i]=r[2]; vy[i]=r[3]; q[i]=r[4];
            a[i]=sign*p[0]*charge(r[4],power); b[i]=p[1];
        }
        double t=0.;
        V::mask_type failed(false);
        for (int sample=0; sample<10; ++sample) {
            for (int step=0; step<count; ++step) {
                for (int j=0; j<3; ++j) {
                    x+=drift[j]*vx; y+=drift[j]*vy; t+=drift[j];
                    const V r2=x*x+y*y;
                    const V f=a*force(op,sqrt(r2+soft*soft),t,q,b);
                    const V dv=kick[j]*f/sx::max(sqrt(r2),V(1e-12));
                    vx+=dv*x; vy+=dv*y;
                }
                x+=drift[3]*vx; y+=drift[3]*vy; t+=drift[3];
                failed |= !(abs(x)+abs(y)<=1e50);
            }
            for (int i=0; i<size; ++i) {
                double *dest = out + (k+i)*20;
                dest[2*sample]=x[i]; dest[2*sample+1]=y[i];
                if (failed[i]) dest[0]=NAN;
            }
        }
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    cases = "\n".join(f"case {i}: return {expr};"
                      for i, (expr, _) in enumerate(d._FORMS.values()))
    source = d._KERNEL.split('extern "C" void integrate')[0] + _INTEGRATOR
    with tempfile.TemporaryDirectory(prefix="exp1-") as tmp:
        path = str(Path(tmp) / "racing.so")
        subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-mprefer-vector-width=512",
                        "-ffp-contract=off", "-pipe", "-fPIC", "-shared", "-x", "c++",
                        "-I", str(Path(special.__file__).parent), "-", "-o", path],
                       input=source.replace("// EXPRESSIONS", cases), text=True, check=True)
        lib = ctypes.CDLL(path)
    vector = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.points.argtypes = [ctypes.c_int]*4 + [ctypes.c_double, vector, vector]
    lib.integrate.argtypes = [ctypes.c_int]*5 + [ctypes.c_double]*2 + [vector]*3
    lib.integrate.restype = lib.points.restype = None
    return lib


@contextmanager
def _bound_solver():
    """Temporarily bind the domain's existing fit, screen and scoring routines in this process."""
    original = d._kernel
    try:
        d._kernel = _kernel
        yield
    finally:
        d._kernel = original


def yoshida4(law, params, design, dt=d.DT):
    """Integrate ten equally spaced snapshots using the specified step size."""
    if not dt > 0 or not math.isclose(dt*round(0.5/dt), 0.5):
        raise ValueError("dt must divide the sampling interval")
    design = np.ascontiguousarray(design, dtype=float)
    if design.ndim != 2 or design.shape[1] != 5:
        raise ValueError("Expected design rows with five entries")
    params = np.ascontiguousarray(params, dtype=float).reshape(-1, 2)
    out = np.empty((len(params), len(design), 10, 2))
    _kernel().integrate(d._OPS.index(law.form), law.sign, law.q_power, len(design),
                        len(params), dt, d.SOFTENING, design, params, out)
    return out


@dataclass
class RolloutMeter(d.RolloutMeter):
    """One tick is one integration step or one analytic point."""

    race_ticks: int = 0

    @property
    def ticks(self):
        return super().ticks + self.race_ticks

    def coarse(self, trajectories, dt):
        ticks = trajectories * 10 * round(0.5/dt)
        if self.limit is not None and self.ticks + ticks > self.limit*1000:
            raise d.BudgetExceeded("Coarse batch exceeds budget")
        self.race_ticks += ticks


def _race(data, library, meter):
    """Return a complete admission order. No coarse result retires a law."""
    stats = {}
    prior = np.log([law.h_base for law in library])

    def stage(number, indices, n, dt):
        start = meter.race_ticks
        scores, failed = {}, []
        bad_points = 0
        for i in indices:
            law = library[i]
            grid = d._initial_grid(law)
            meter.coarse(n*len(grid), dt)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                paths = yoshida4(law, grid, data.design[:n], dt)
                delta = paths - data.observed_positions[:n]
                chi2 = np.sum(delta**2, axis=(1, 2, 3)) / data.sigma_obs**2
            valid = np.isfinite(chi2)
            bad_points += int((~valid).sum())
            if not valid.any():
                failed.append(i)
                continue
            k = 1 + int(law.shape is not None)
            scores[i] = -0.5 * (chi2[valid].min() + k*math.log(20*n)) + prior[i]
        key = f"race_stage{number}_"
        stats.update({key+"cost": (meter.race_ticks-start)/1000, key+"failed": len(failed),
                      key+"invalid_grid_points": bad_points, key+"candidates": len(indices),
                      key+"failures": [library[i].name for i in failed]})
        return sorted(scores, key=lambda i: (-scores[i], i)), failed

    first, failed1 = stage(1, range(len(library)), 2, 0.05)
    promoted = math.ceil(len(first)/4)
    second, failed2 = stage(2, first[:promoted], 4, 0.02)
    tail = sorted(failed1 + failed2, key=lambda i: (-prior[i], i))
    order = second + first[promoted:] + tail
    assert sorted(order) == list(range(len(library)))
    return order, stats


_fit = d._fit


def _refresh(data, previous, n, trace, fits):
    for law, old in list(fits.items()):
        if law.name in trace.cuts:
            del fits[law]
            continue
        trace.meter.charge("score", n-previous)
        path = d.yoshida4(law, old.parameters, data.design[previous:n])[0]
        if not np.isfinite(path).all():
            del fits[law]
            trace.failures.append(law.name)
            continue
        delta = path - data.observed_positions[previous:n]
        errors = np.sum(delta**2, axis=(1, 2))
        fits[law] = d.Fit(old.parameters, np.concatenate((old.squared_errors, errors)))


def _admit(prefix, trace, fits, retired, regular, delayed, ceiling, reserve):
    """Consume at most the reserve first, then pack all remaining eligible jobs."""
    attempts = {}
    meter = trace.meter
    n = len(prefix.design)

    def admit_one(queue, limit):
        for law in queue:
            if law in fits or law in retired:
                continue
            # Seven or sixteen grid points, plus all finite-difference probes.
            per_obs = (16 + 3*d._MAX_NFEV) if law.shape else (7 + 2*d._MAX_NFEV)
            if meter.ticks + 1000*n*per_obs > limit:
                continue
            before = meter.fit_rollouts
            fit = _fit(law, prefix, meter)
            attempts[law] = meter.fit_rollouts - before
            if fit is None:
                retired.add(law)
                continue
            fits[law] = fit
            return True
        return False

    start = meter.ticks
    if reserve:
        limit = min(ceiling, start + reserve)
        challengers = (law for law in regular if law.h_dogma == 1.)
        waiting = iter(delayed)
        while True:
            first = admit_one(challengers, limit)
            second = admit_one(waiting, limit)
            if not (first or second):
                break
    protected = [law.name for law in attempts if law in fits]
    used = meter.ticks - start
    ordinary = itertools.chain(regular, delayed)
    while admit_one(ordinary, ceiling):
        pass
    return attempts, protected, used


def _reentry(trace, fits, attempts, pending, data, n):
    """Freeze same-checkpoint comparisons in admission order, prior held fixed."""
    new = [law for law in attempts if law in fits]
    events = []
    if not pending.intersection(new):
        return events
    indices = {law: i for i, law in enumerate(trace.library)}
    mon = trace.engine.monitor
    logits = mon.cum_score + mon.log_base_prior + mon.alpha_t*mon.log_prior

    def bic(law):
        k = 1 + int(law.shape is not None)
        return float(fits[law].squared_errors.sum()/data.sigma_obs**2 + k*math.log(20*n))

    active = [law for law in fits if law not in attempts]
    best = min(map(bic, active), default=None)
    for law in new:
        value = bic(law)
        if law in pending:
            events.append(dict(name=law.name, bic_before=best, bic=value,
                               improved_bic=best is not None and value < best,
                               added=indices[law]))
        best = value if best is None else min(value, best)
        active.append(law)
    # Save one set of fitted parameters and training logits for offline replay.
    trace.history[-1]["replay"] = [
        (indices[law], float(logits[indices[law]]), fits[law].parameters.tolist())
        for law in active]
    return events


def discover(data, arm, library, cap):
    """Fresh search for one arm. Data contains only the query trajectories."""
    if arm not in ARMS or cap not in CAPS:
        raise ValueError((arm, cap))
    mode = ("contradiction_group_best" if arm == ADAPTIVE else "fixed" if arm in ARMS[5:]
            else "no_prior" if arm == FLAT else "mdl_only")
    library = tuple(replace(law, h_base=1. if arm == FLAT else canonical_base_prior(law))
                    for law in library)
    trace = d._Trace(library, mode, False)
    meter = trace.meter = RolloutMeter(limit=cap)
    monitor = trace.engine.monitor
    available = np.ones(len(library), dtype=bool)
    fits, retired, flagged, pending, blocked = {}, set(), set(), set(), set()
    previous, stats = 0, {}
    increment = cap * 1000 // len(CHECKPOINTS)
    reserve = increment // 4 if arm in (QUOTA, ADAPTIVE) else 0
    with _bound_solver():
        for step, n in enumerate(CHECKPOINTS, 1):
            prefix = d.Observations(data.design[:n], data.observed_positions[:n], data.sigma_obs)
            deferred = {}
            if arm == RACE and step == 1:
                order, stats = _race(prefix, library, meter)
            if arm not in (RACE, SIMPLE, FLAT):
                available, hard, deferred = d.prefilter(prefix, library, available, trace.engine, meter)
                if set(hard.values()) - {"nonfinite", "force_limit_exceeded", "domain_invalid"}:
                    raise ValueError("Unexpected hard screen")
                if set(deferred.values()) - {"weakform_residual"}:
                    raise ValueError("Unexpected deferral")
                trace.cuts.update(hard)
                flagged.update(deferred)
                waiting = {law for law in library if law.name in deferred and law not in fits}
                if arm == IRREVERSIBLE:
                    blocked.update(waiting)
                else:
                    pending.update(waiting)
            _refresh(data, previous, n, trace, fits)
            if arm != RACE:
                priority = (monitor.log_base_prior + monitor.alpha_t*monitor.log_prior
                            - np.arange(len(library))/len(library))
                order = np.argsort(-priority, kind="stable")
            queues = ([], [])
            for i in order:
                law = library[i]
                if available[i] and law not in fits and law not in blocked and law not in retired:
                    queues[law.name in deferred].append(law)
            ceiling = step*increment
            attempts, protected, used = _admit(prefix, trace, fits, retired, *queues, ceiling, reserve)
            if meter.ticks > ceiling or used > reserve:
                raise ArithmeticError("Exceeded checkpoint or protected allowance")
            trace.record(data, previous, n, fits, attempts, deferred)
            events = _reentry(trace, fits, attempts, pending, data, n)
            pending.difference_update(fits)
            trace.history[-1].update(
                reserve_fits=protected, reserve_cost=used/1000, reserve_limit=reserve/1000,
                challengers=sum(law in fits and law.h_dogma == 1. for law in attempts),
                active_challengers=sum(law.h_dogma == 1. for law in fits),
                race_ticks=meter.race_ticks, reentries=events)
            previous = n
    predictions, meter, audit = trace.result()
    events = [event for cp in trace.history for event in cp["reentries"]]
    audit.update(stats, deferred_unique=len(flagged),
                 deferred_events=sum(len(cp["deferred"]) for cp in trace.history),
                 permanently_excluded=sorted(law.name for law in blocked),
                 reentered_fitted=len({event["name"] for event in events}),
                 reentered_improved_bic=sum(event["improved_bic"] for event in events))
    return predictions, meter, audit


def _posthoc(audit, panel, library):
    """Compare frozen mixtures just before and after each individual re-entry."""
    design, truth = panel
    events, rollouts = [], 0
    for cp in audit["checkpoints"]:
        if not cp["reentries"]:
            continue
        replay = cp.pop("replay")
        locations = {entry[0]: i for i, entry in enumerate(replay)}
        paths = {}

        def loss(size):
            nonlocal rollouts
            if not size:
                return None
            items = sorted(replay[:size])
            logits = np.array([x[1] for x in items])
            weights = np.exp(logits - logits.max())
            average = np.zeros_like(truth)
            for (index, _, theta), w in zip(items, weights/weights.sum()):
                if not w:
                    continue
                if index not in paths:
                    paths[index] = d.yoshida4(library[index], theta, design)[0]
                    rollouts += len(design)
                average += w*paths[index]
            sq = np.sum((average-truth)**2, axis=-1)
            return float(np.log(1e-4 + sq.reshape(6, 8, 10).mean(axis=(1, 2))).mean())

        for event in cp["reentries"]:
            size = locations[event.pop("added")]
            before, after = loss(size), loss(size+1)
            event.update(L_before=before, L_after=after,
                         improved_L=before is not None and after < before)
            events.append(event)
    audit.update(reentered_improved_L=sum(e["improved_L"] for e in events),
                 reentered_improved_loss=sum(e["improved_bic"] or e["improved_L"] for e in events),
                 telemetry_eval_rollouts=rollouts)


def _run(task):
    subset, seed, world, order, cap, arms, timed = task
    data = d.queries(world, seed)
    panel = d.held_out_panel(world, seed)
    rows = []
    for arm in arms:
        library = library_for(subset, order, arm)
        start = perf_counter()
        predictions, meter, audit = discover(data, arm, library, cap)
        elapsed = perf_counter() - start
        loss, errors = d.evaluate(predictions, panel, meter, library=library)
        _posthoc(audit, panel, library)
        row = dict(subset=subset, seed=seed, world=world, order=order, permutation=order-4831,
                   cap=cap, arm=arm, L=loss, errors=errors, total=meter.total, ticks=meter.ticks,
                   fit_rollouts=meter.fit_rollouts, score_rollouts=meter.score_rollouts,
                   race_ticks=meter.race_ticks, analytic_points=meter.analytic_points,
                   cut_cost=meter.cut_cost, eval_rollouts=meter.eval_rollouts, **audit)
        if timed:
            row["wall_sec"] = elapsed
        rows.append(row)
    return rows


def _jobs(split, seeds):
    if split == "dev":
        for subset, seed, world in itertools.product(SUBSETS, DEV, d.WORLDS):
            yield subset, seed, world, DEV_ORDER, 12000, (CHAMPION, RACE), False
        return
    timed = split == "timing"
    orders = ORDERS[:1] if timed else ORDERS
    for i, (seed, world, order, cap, subset) in enumerate(
            itertools.product(seeds, d.WORLDS, orders, CAPS, SUBSETS)):
        if timed:
            j = (i//len(SUBSETS)) % len(HEADLINE)
            arms = HEADLINE[j:] + HEADLINE[:j]
        else:
            arms = ARMS if subset == PRIMARY else ARMS[:5]
        yield subset, seed, world, order, cap, arms, timed


def _key(row):
    return tuple(row[k] for k in ("subset", "seed", "world", "order", "cap", "arm"))


def _save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _collect(out, split, seeds, pool=None):
    """Stream independent blocks. Timing never runs in a worker."""
    if (pool is None) != (split == "timing"):
        raise ValueError("Only the isolated timing sweep uses the sequential executor")
    jobs = list(_jobs(split, seeds))
    batches = map(_run, jobs) if pool is None else pool.imap(_run, jobs, chunksize=1)
    rows = []
    start = perf_counter()
    with (out / f"exp1_{split}.jsonl").open("w", encoding="utf-8") as stream:
        for i, batch in enumerate(batches, 1):
            for row in batch:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                rows.append(row)
            if i % max(1, len(jobs)//16) == 0 or i == len(jobs):
                print(f"{split} {i}/{len(jobs)} blocks, {perf_counter()-start:.2f} s", flush=True)
                stream.flush()
    expected = {(*job[:5], arm) for job in jobs for arm in job[5]}
    if len(rows) != len(expected) or {_key(row) for row in rows} != expected:
        raise ArithmeticError(f"Unpaired or duplicate {split} cells")
    return rows


def _race_summary(rows):
    return {f"stage{i}": dict(
        mean_cost=float(np.mean([r[f"race_stage{i}_cost"] for r in rows])),
        max_cost=max(r[f"race_stage{i}_cost"] for r in rows),
        candidates=sum(r[f"race_stage{i}_candidates"] for r in rows),
        failed=sum(r[f"race_stage{i}_failed"] for r in rows),
        invalid_grid_points=sum(r[f"race_stage{i}_invalid_grid_points"] for r in rows))
        for i in (1, 2)}


def _freeze(dev):
    """One median over the two arms and all development seed-world cells."""
    result = {}
    for subset in SUBSETS:
        rows = [r for r in dev if r["subset"] == subset]
        if len(rows) != 80 or any(r["seed"] not in DEV or r["order"] != DEV_ORDER
                                  or r["cap"] != 12000 or r["arm"] not in (CHAMPION, RACE)
                                  for r in rows):
            raise ValueError("Invalid development calibration split")
        race = [r for r in rows if r["arm"] == RACE]
        result[subset] = dict(L_target=float(np.median([r["L"] for r in rows])),
                              records=len(rows), **_race_summary(race))
    return result


def _threshold_time(curve, target):
    """First observed crossing on the piecewise linear L(log time) curve."""
    points = sorted(curve)
    if points[0][1] <= target:
        return points[0][0]
    for (x, y), (xx, yy) in zip(points, points[1:]):
        if yy <= target:
            return x * (xx/x)**((y-target)/(y-yy))
    return None


def _matched(frontiers, arms):
    curves = {arm: sorted((p["mean_wall_sec"], p["mean_L"]) for p in frontiers[arm])
              for arm in arms}
    left = max(c[0][0] for c in curves.values())
    right = min(c[-1][0] for c in curves.values())
    if left > right:
        return None
    mid = (left+right)/2
    losses = {}
    for arm, curve in curves.items():
        x, y = zip(*curve)
        losses[arm] = float(np.interp(np.log(mid), np.log(x), y))
    return dict(range_sec=[left, right], median_sec=mid, mean_L=losses)


def _timing_summary(rows, target, seeds):
    frontiers, times, by_world = {}, {}, {}
    for arm in HEADLINE:
        records = {(r["seed"], r["world"], r["cap"]): (r["wall_sec"], r["L"])
                   for r in rows if r["arm"] == arm}
        values = np.array([[[records[s, w, c] for c in CAPS] for w in d.WORLDS] for s in seeds])
        frontiers[arm] = [dict(cap=c, mean_wall_sec=float(t), mean_L=float(y))
                          for c, (t, y) in zip(CAPS, values.mean(axis=(0, 1)))]
        times[arm] = {str(s): _threshold_time(curve.tolist(), target)
                      for s, curve in zip(seeds, values.mean(axis=1))}
        by_world[arm] = {str(s): {w: _threshold_time(curve.tolist(), target)
                                  for w, curve in zip(d.WORLDS, curves)}
                         for s, curves in zip(seeds, values)}
    common = [s for s in times[CHAMPION] if times[CHAMPION][s] is not None
              and times[RACE][s] is not None]
    stats = {}
    for arm in HEADLINE:
        reached = [t for t in times[arm].values() if t is not None]
        stats[arm] = dict(censored=len(seeds)-len(reached),
                          mean_reached_sec=float(np.mean(reached)) if reached else None,
                          paired_mean_sec=(float(np.mean([times[arm][s] for s in common]))
                                           if common and arm in (CHAMPION, RACE) else None),
                          censored_seed_world=sum(t is None for v in by_world[arm].values()
                                                  for t in v.values()))
    return dict(L_target=target, frontiers=frontiers, time_to_target=times,
                seed_world_time_to_target=by_world, target_stats=stats, jointly_reached=len(common),
                matched=_matched(frontiers, (CHAMPION, RACE)),
                matched_headline=_matched(frontiers, HEADLINE))


def _contrast(values, draws):
    samples = values[draws].mean(axis=1)
    return dict(delta=float(values.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                seed_deltas=values.tolist())


def _accuracy(rows, seeds, arms, draws):
    index = {(r["arm"], r["seed"], r["world"], r["order"], r["cap"]): r for r in rows}
    grid = np.array([[[[[index[a, s, w, o, c]["L"] for c in CAPS] for o in ORDERS]
                       for w in d.WORLDS] for s in seeds] for a in arms])

    def table(view):
        means = view.reshape(len(arms), len(seeds), -1).mean(axis=2)
        return {a: dict(mean_L=float(y.mean()), **_contrast(y-means[0], draws))
                for a, y in zip(arms, means)}

    assert d.WORLDS[-1] == "oscillator"
    groups = dict(pooled=table(grid), ex_oscillator=table(grid[:, :, :-1]))
    groups.update({w: table(grid[:, :, k]) for k, w in enumerate(d.WORLDS)})
    groups.update({str(c): table(grid[..., k]) for k, c in enumerate(CAPS)})
    telemetry = {}
    for arm in arms:
        runs = [r for r in rows if r["arm"] == arm]
        gains = [event["L_before"] - event["L_after"] for r in runs
                 for cp in r["checkpoints"] for event in cp["reentries"] if event["improved_L"]]
        keys = ("deferred_unique", "deferred_events", "reentered_fitted", "reentered_improved_bic",
                "reentered_improved_L", "reentered_improved_loss", "telemetry_eval_rollouts",
                "eval_rollouts")
        telemetry[arm] = dict(
            records=len(runs), max_ticks=max(r["ticks"] for r in runs),
            largest_reentry_L_gain=max(gains, default=0.),
            hard_cuts=sum(r["cuts"] for r in runs),
            excluded=sum(len(r["permanently_excluded"]) for r in runs),
            retired=sum(len(r["retired_grids"]) for r in runs),
            repeats=sum(len(r["retired_grids"])-len(set(r["retired_grids"])) for r in runs),
            **{key: sum(r[key] for r in runs) for key in keys})
    return dict(groups=groups, telemetry=telemetry, race=_race_summary(
        [r for r in rows if r["arm"] == RACE]))


def _quota_summary(rows, draws, seeds):
    result = {}
    for group in ("pooled", *d.WORLDS, *CAPS):
        subset = [r for r in rows if group in ("pooled", r["world"], r["cap"])]
        group_stats = result[str(group)] = {}
        losses = {}
        for arm in (FIXED, QUOTA, ADAPTIVE, CHAMPION):
            runs = [r for r in subset if r["arm"] == arm]
            losses[arm] = np.array([np.mean([r["L"] for r in runs if r["seed"] == s])
                                    for s in seeds])
            cp = [r["checkpoints"] for r in runs]
            alpha = np.array([[c["alpha"] for c in steps] for steps in cp])
            admissions = np.array([[c["challengers"] for c in steps] for steps in cp])
            protected = np.array([[len(c["reserve_fits"]) for c in steps] for steps in cp])
            group_stats[arm] = dict(
                records=len(runs), mean_L=float(losses[arm].mean()),
                alpha=alpha.mean(axis=0).tolist(), dropped=int((alpha[:, -1] < 1).sum())
                if arm == ADAPTIVE else 0, new_challengers=admissions.sum(axis=0).tolist(),
                reserve_fits=protected.sum(axis=0).tolist(),
                first_with_challenger=int((admissions[:, 0] > 0).sum()))
            if arm == ADAPTIVE:
                for steps in cp:
                    expected = 1.
                    for c in steps:
                        ref = c["anchor_loss"] if c["anchor_loss"] is not None else c["best_loss"]
                        gap = max(0., ref-c["best_loss"]-0.5)
                        expected *= math.exp(-1.5*gap)
                        if expected != c["alpha"] or gap != c["contradiction"]:
                            raise ArithmeticError("Inconsistent fresh-batch alpha")
        for arm in group_stats:
            group_stats[arm]["minus_adaptive"] = _contrast(losses[arm]-losses[ADAPTIVE], draws)
    return result


def _gates(summaries):
    p, q = [summaries[name]["groups"] for name in SUBSETS]
    t = summaries[PRIMARY]["timing"]
    matched = t["matched"]
    c, r = [t["target_stats"][a] for a in (CHAMPION, RACE)]
    wall = dict(lower_matched_L=bool(matched and matched["mean_L"][CHAMPION] <
                                     matched["mean_L"][RACE]),
                no_more_censored=c["censored"] <= r["censored"],
                faster_paired=bool(t["jointly_reached"] and
                                   c["paired_mean_sec"] < r["paired_mean_sec"]))
    gates = {
        "1. Race minus Champion at least 0.10 in both libraries":
            all(g["pooled"][RACE]["delta"] >= .10 for g in (p, q)),
        "2. Positive primary lower 95% bound": p["pooled"][RACE]["ci95"][0] > 0.,
        "3. Positive difference outside oscillator in both libraries":
            all(g["ex_oscillator"][RACE]["delta"] > 0. for g in (p, q)),
        "4. Primary matched loss, censoring and paired target time": all(wall.values())}
    return gates, wall


def summarize(rows, timed, dev, seeds):
    draws = np.random.default_rng(1729).integers(len(seeds), size=(DRAWS, len(seeds)))
    original = {_key(r): r for r in rows}
    for run in timed:
        if original[_key(run)] != {k: v for k, v in run.items() if k != "wall_sec"}:
            raise ArithmeticError(f"Sequential replay differed for {_key(run)}")
    summaries = {}
    for subset in SUBSETS:
        runs = [r for r in rows if r["subset"] == subset]
        timing = [r for r in timed if r["subset"] == subset]
        arms = ARMS if subset == PRIMARY else ARMS[:5]
        part = summaries[subset] = _accuracy(runs, seeds, arms, draws)
        part["timing"] = _timing_summary(timing, dev[subset]["L_target"], seeds)
        if subset == PRIMARY:
            part["option2"] = _quota_summary(runs, draws, seeds)
    gates, wall = _gates(summaries)
    stress = d.build_library(PRIMARY, 0)
    max_anchor = max(canonical_complexity(law) for law in stress if law.textbook)
    margin = math.log(5.) - .12*max_anchor - (len(stress)-1)/len(stress)
    return dict(seeds=seeds, orders=ORDERS, caps=CAPS, checkpoints=CHECKPOINTS,
                calibration=dev, development_seeds=DEV, development_order=DEV_ORDER,
                bootstrap_draws=DRAWS, bootstrap_seed=1729, contrast="arm minus Champion",
                operator_cost=_OP_COST, accuracy_runs=len(rows), timing_runs=len(timed),
                timing_order=ORDERS[0], gates=gates, wall_checks=wall, passed=all(gates.values()),
                verdict="PASS" if all(gates.values()) else "FAIL",
                max_anchor_complexity=max_anchor, anchor_priority_margin_bound=margin,
                libraries=summaries)


def _num(x):
    return "censored" if x is None else f"{x:.7f}"


def _diff(item):
    lo, hi = item["ci95"]
    return f"{item['delta']:+.7f} [{lo:+.7f}, {hi:+.7f}]"


def _report(summary):
    verdict = lambda ok: "PASS" if ok else "FAIL"
    seeds = summary["seeds"]
    label = "Full sweep" if len(seeds) == 16 else "Smoke only"
    lines = [f"# Experiment 1 and Option 2 · {label} · {verdict(summary['passed'])}", "",
             f"{summary['accuracy_runs']} paired holdout searches and {summary['timing_runs']} "
             "independent single-thread replays with identical outcomes. Lower L is better. "
             "Positive differences favor Champion. The 10,000 paired bootstrap draws resample "
             "seeds after averaging worlds, shuffles and budgets within each seed.", "",
             "## Gate results", ""]
    lines.extend(f"- **{verdict(v)}** {k}" for k, v in summary["gates"].items())
    lines.extend(f"- {k} {verdict(v)}" for k, v in summary["wall_checks"].items())
    runtime = summary["runtime"]
    lines += ["", f"Compilation and calibration took {runtime['calibration_and_compile']:.3f} s. "
              f"The holdout took {runtime['holdout']:.3f} s using {runtime['workers']} workers. "
              f"Sequential replay took {runtime['timing']:.3f} s including evaluation, with "
              f"{runtime['timed_search']:.3f} s of timed search. Total {runtime['total']:.3f} s."]
    lines += ["", "Ordinary admission uses log base + α log dogma − shuffled index / library size. "
              "Race adds log base once to each stage BIC score. Coarse failures remain eligible "
              "at the back of the fine queue. The eight arms supply Champion versus "
              "Simplicity-NoScreen and ShuffledFlat-BIC. The screened NoPrior cell is absent, "
              "so the full 2×2 interaction is unidentified.", ""]

    def table(headers, rows):
        lines.extend(["| " + " | ".join(map(str, r)) + " |"
                      for r in [headers, ["---"]*len(headers), *rows]])
        lines.append("")

    for subset, part in summary["libraries"].items():
        lines += [f"## {subset}", ""]
        for group in ("pooled", "12000", "6000", "24000", "ex_oscillator", *d.WORLDS):
            values = part["groups"][group]
            lines.extend([f"### {group}", ""])
            table(["Arm", "Mean L", "Arm minus Champion [95% CI]"],
                  [[a, _num(v["mean_L"]), _diff(v)] for a, v in values.items()])
        lines += ["### Screening and re-entry", "",
                  "Distinct laws are counted within a run and summed. A paid admission after "
                  "a flag includes same-checkpoint fallback. Each event compares best training "
                  "BIC and, separately, panel L just before and after admission at the frozen "
                  "checkpoint α. The union counts each improvement once. Panel replay is offline.", ""]
        fields = ["records", "deferred_unique", "deferred_events", "reentered_fitted",
                  "reentered_improved_bic", "reentered_improved_L", "reentered_improved_loss",
                  "excluded", "hard_cuts", "retired", "repeats", "eval_rollouts",
                  "telemetry_eval_rollouts"]
        table(["Arm", *fields], [[arm, *[r[k] for k in fields]]
                                 for arm, r in part["telemetry"].items()])
        gain = part["telemetry"][CHAMPION]["largest_reentry_L_gain"]
        lines += [f"Champion’s largest single re-entry reduction in panel L was {gain:.9g}. "
                  "The strict improvement counts include floating-point differences near zero.", ""]
        lines.extend(["### Coarse stability and costs", ""])
        table(["Split", "Stage", "Mean cost", "Max cost", "Candidates", "Failed", "Bad grid points"],
              [[split, stage, _num(r["mean_cost"]), r["max_cost"], r["candidates"], r["failed"],
                r["invalid_grid_points"]] for split, info in (
                    ("dev", summary["calibration"][subset]), ("holdout", part["race"]))
               for stage, r in info.items() if stage.startswith("stage")])
        t = part["timing"]
        lines += ["### Isolated order 4901 frontier", "",
                  f"Dev median L target {t['L_target']:.10f} over 80 arm–seed–world cells. "
                  "Times cover search only. Interpolation uses piecewise linear L against log "
                  "seconds at the midpoint of the overlapping mean time ranges. First crossing "
                  "uses each seed’s world means, with the earliest observed time if already "
                  "below target. Paired time compares jointly reaching seeds only.", ""]
        table(["Arm", "Cap", "Mean seconds", "Mean L"],
              [[a, p["cap"], _num(p["mean_wall_sec"]), _num(p["mean_L"])]
               for a, curve in t["frontiers"].items() for p in curve])
        for key in ("matched", "matched_headline"):
            match = t[key]
            if match:
                table([key, "Seconds", "Interpolated L"],
                      [[a, _num(match["median_sec"]), _num(y)] for a, y in match["mean_L"].items()])
            else:
                lines.extend([f"No common time range for {key}.", ""])
        table(["Arm", "Censored seeds", "Censored seed-worlds", "Reached mean s", "Paired mean s"],
              [[a, v["censored"], v["censored_seed_world"], _num(v["mean_reached_sec"]),
                _num(v["paired_mean_sec"]) if a in (CHAMPION, RACE) else "—"]
               for a, v in t["target_stats"].items()])
        table(["Seed", *HEADLINE], [[s, *[_num(t["time_to_target"][a][str(s)]) for a in HEADLINE]]
                                    for s in seeds])
    lines += ["## Option 2 protected challengers", "",
              "At α = 1 the priority advantage of any regular anchor over any regular challenger "
              f"is at least log(5) − 0.12 × {summary['max_anchor_complexity']} − 159/160 = "
              f"{summary['anchor_priority_margin_bound']:.9f}. Deferral, exhaustion and the "
              "skip-oversized rule can still admit challengers without a quota.", "",
              "With anchors present, α is multiplied by exp(−1.5 max(0, best anchor loss − "
              "best active loss − 0.5)) on the fresh 8/4/4/4 observations. Without an active "
              "anchor the multiplier is one. With only anchors the gap is zero. Challenger "
              "access permits a drop exactly when a challenger beats all anchors by more than "
              "0.5 while α is positive. Counts below sum successful admissions at 8/12/16/20.", ""]
    for group, stats in summary["libraries"][PRIMARY]["option2"].items():
        lines += [f"### {group}", ""]
        table(["Arm", "L", "Arm minus adaptive [95% CI]", "Mean α", "Adaptive drops",
               "Challenger at 8", "New challengers", "All protected fits"],
              [[a, _num(v["mean_L"]), _diff(v["minus_adaptive"]),
                " / ".join(map(_num, v["alpha"])),
                f"{v['dropped']}/{v['records']}" if a == ADAPTIVE else "—",
                f"{v['first_with_challenger']}/{v['records']}",
                " / ".join(map(str, v["new_challengers"])),
                " / ".join(map(str, v["reserve_fits"]))] for a, v in stats.items()])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out, seeds = args.out_dir, HOLDOUT[:args.seeds]
    if out.resolve() != OUT.resolve() and not (
            out.resolve() == Path("/tmp/exp1_smoke") and len(seeds) == 1):
        parser.error("Use the experiment results directory or the one-seed smoke directory")
    out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    with threadpool_limits(limits=1), _bound_solver():
        law = d.Law("inv_r", "inv_r")
        dummy = np.array([[1., 0., 0., .5, 1.]])
        yoshida4(law, (0.1, 1.), dummy)
        with mp.get_context("fork").Pool(args.workers) as pool:
            dev = _freeze(_collect(out, "dev", seeds, pool))
            _save(out / "exp1_calibration.json", dev)
            calibrated = perf_counter()
            rows = _collect(out, "holdout", seeds, pool)
        pools = threadpool_info()
        if mp.active_children() or any(p["num_threads"] != 1 for p in pools):
            raise RuntimeError("Timing requires an idle pool and single-thread math libraries")
        yoshida4(law, (0.1, 1.), dummy)
        timing_start = perf_counter()
        timed = _collect(out, "timing", seeds)
        end = perf_counter()
    summary = summarize(rows, timed, dev, seeds)
    summary["runtime"] = dict(workers=args.workers, threads={k: os.environ[k] for k in _THREADS},
                              pools=pools, calibration_and_compile=calibrated-start,
                              holdout=timing_start-calibrated, timing=end-timing_start,
                              timed_search=sum(r["wall_sec"] for r in timed), total=end-start,
                              projected_timing_16=(end-timing_start)*16/len(seeds))
    _save(out / "exp1_summary.json", summary)
    report = _report(summary)
    (out / "exp1_summary.md").write_text(report, encoding="utf-8")
    print(report)
    print(json.dumps(summary["runtime"], indent=2))


if __name__ == "__main__":
    main()
