"""Track C. Run with python3 -m hegel_dualprior.exp_c_stiff_ode.

Each search owns its initializer, proxy scores and optimizer state. Generate
IC2 in a separate phase after the complete search panel is frozen.
"""

import argparse
from dataclasses import dataclass, field
from itertools import product
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
from time import perf_counter

THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, nnls
from threadpoolctl import threadpool_info, threadpool_limits


SYSTEMS = ("stiff_vdp", "robertson", "oregonator", "enzyme_mm")
WEAK, EXPLICIT, IMPLICIT, FLAT = ARMS = (
    "WeakForm-Screen+Simplicity", "Explicit-Race-SH",
    "Implicit-Race-SH", "ShuffledFlat-Implicit")
ORDERS = (5101, 5102, 5103)
BUDGETS = (.5, 1.5, 4.)
OUT = Path("workflow/03_exp_c_stiff/results")
DRAWS = 10_000
GUARD = .020  # Leave time for scheduler jitter and SciPy to unwind.


def rhs(name, state):
    """Independent ground-truth equations in physical units."""
    if name == "stiff_vdp":
        x, y = state
        return y, 50*(1-x*x)*y-x
    if name == "robertson":
        x, y, z = state
        a, b = .04*x - 1e4*y*z, 3e7*y*y
        return -a, a-b, b
    if name == "oregonator":
        x, y, z = state
        return (y-x*y+x-.0008*x*x)/.01, (-y-x*y+1.75*z)/5., x-z
    if name == "enzyme_mm":
        s, c = state
        return -s+(s+.5)*c, (s-(s+1)*c)/.02
    raise ValueError(name)


def reference(name, holdout=False, tight=False):
    if name == "stiff_vdp":
        t = np.r_[0., np.geomspace(.0005, .06, 15), np.linspace(.1, 12., 104)]
        start = [-1.5, 1.] if holdout else [2., 0.]
    elif name == "robertson":
        t = np.r_[0., np.geomspace(1e-4, 1e3, 119)]
        start = [.8, 0., .2] if holdout else [1., 0., 0.]
    elif name == "oregonator":
        t = np.linspace(0., 20., 120)
        start = [3.55, 1.39, 3.65] if holdout else [3.75, 1.36, 3.65]
    elif name == "enzyme_mm":
        t = np.r_[0., np.geomspace(.0005, .1, 19), np.linspace(.15, 6., 100)]
        start = [.6, .1] if holdout else [1., 0.]
    else:
        raise ValueError(name)
    rtol = 1e-11 if tight else 1e-9
    sol = solve_ivp(lambda _, u: rhs(name, u), (0., t[-1]), start, method="Radau",
                    t_eval=t, rtol=rtol, atol=rtol*.01)
    if not sol.success or sol.y.shape != (len(start), 120) or not np.isfinite(sol.y).all():
        raise ArithmeticError((name, sol.message))
    return t, sol.y.T


@dataclass(frozen=True)
class Data:
    t: np.ndarray
    observed: np.ndarray
    initial: np.ndarray
    sigma: np.ndarray

    def prefix(self, fraction):
        n = round(len(self.t)*fraction)
        return Data(self.t[:n], self.observed[:n], self.initial, self.sigma)


def observe(t, states, seed):
    """The initial condition is known. Gaussian measurements are unclipped."""
    sigma = .02*np.maximum(states.std(axis=0), 1e-8)
    noise = np.random.default_rng(seed).normal(size=states.shape)
    return Data(t.copy(), states + sigma*noise, states[0].copy(), sigma)


# A channel is one free nonnegative rate multiplying a vector of signed
# monomials. Shared columns encode tied kinetics, including conserved fluxes.
# u and v are saturation operators sharing a free, positive half-saturation.
TERMS = ("x", "y", "z", "xx", "xy", "xz", "yy", "yz", "zz",
         "xxx", "xxy", "xyy", "yyy", "u", "v")


def features(states, a=1.):
    x, y = states.T[:2]
    z = states[:, 2] if states.shape[1] == 3 else np.zeros_like(x)
    return np.column_stack((x, y, z, x*x, x*y, x*z, y*y, y*z, z*z,
                            x*x*x, x*x*y, x*y*y, y*y*y, x/(a+x), y/(a+y)))


def canonical_complexity(template):
    """Count intrinsic operators independently of grouping and rate order."""
    cost = 0
    for row in template.matrix:
        active = row.any(axis=0)
        # Rate products, sums between channels and a possible leading minus.
        cost += int(active.sum()) + max(0, int(active.sum())-1)
        cost += int(row.max() == 0 and active.any())
        for j in np.flatnonzero(active):
            indices = np.flatnonzero(row[:, j])
            cost += len(indices)-1
            cost += sum(2 if i >= 13 else len(TERMS[i])-1 for i in indices)
    return int(cost)


@dataclass(frozen=True)
class Template:
    channels: tuple
    matrix: np.ndarray = field(init=False, repr=False, compare=False)
    complexity: int = field(init=False)
    rational: bool = field(init=False)

    def __post_init__(self):
        dim = self.channels[0].count(",")+1
        matrix = np.zeros((dim, len(TERMS), len(self.channels)))
        for j, channel in enumerate(self.channels):
            for d, part in enumerate(channel.split(",")):
                for sign, term in re.findall(r"([+-]?)([a-z]+)", part):
                    matrix[d, TERMS.index(term), j] = -1 if sign == "-" else 1
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "rational", bool(matrix[:, 13:].any()))
        object.__setattr__(self, "complexity", canonical_complexity(self))


def _two_dims():
    for term in ("xx", "xy", "xxx", "xxy", "xyy"):
        yield ("y,0", "0,-x", f"0,y-{term}")
        yield ("y,0", "0,-x", "0,-y", f"0,-{term}")
        yield ("y,0", "0,x", "0,-y", f"0,-{term}")
        yield ("-x,0", "y,0", "0,-y", f"0,{term}")
    for term in ("xy", "xx", "yy", "xxy", "xyy"):
        base = ("-x,0", "y,0", "0,x", "0,-y")
        yield (*base, f"{term},0", f"0,-{term}")
        yield (*base, f"-{term},0", f"0,{term}")
        yield ("-x,x", "y,-y", "0,-y", f"{term},-{term}")
        yield ("x,0", "0,-y", f"-{term},0", f"0,{term}")
    for term in ("x", "y", "xy", "xx", "yy"):
        yield ("-u,0", "0,-y", f"{term},0", "0,x")
        yield ("-x,0", "0,-v", "y,0", f"0,{term}")
        yield ("x,0", "-xx,0", "0,-v", f"-{term},{term}")
        if term != "y":
            yield ("-x,0", "0,-y", "-v,0", f"0,-{term}")
    yield ("-x,0", "0,-y")


def _three_dims():
    for source, back, sink in product(("x", "xx"), ("y", "xy", "yz", "zz"),
                                      ("yy", "y", "xz")):
        yield (f"-{source},{source},0", f"{back},-{back},0", f"0,-{sink},{sink}")
    for interaction, loss, drive, relax in product(
            ("xy", "xz", "yz"), ("xx", "yy"), ("z", "x"), ("x", "y")):
        yield (f"y-{interaction}+x,0,0", f"-{loss},0,0", f"0,-y-{interaction},0",
               f"0,{drive},0", f"0,0,{relax}-z")
    for pair, sink in product(("xy", "yz", "xz", "yy"), ("x", "y", "z")):
        yield ("-x,0,0", "z,0,0", f"-{pair},{pair},0", "0,-y,y", f"0,0,-{sink}")


def library(dim, order=5101):
    if dim not in (2, 3):
        raise ValueError(dim)
    models = tuple(Template(c) for c in (_two_dims() if dim == 2 else _three_dims()))
    return tuple(models[i] for i in np.random.default_rng(order).permutation(len(models)))


def truth_key(name):
    """Offline structural audit only. No screening or fitting routine uses this."""
    return {
        "stiff_vdp": ("y,0", "0,-x", "0,y-xxy"),
        "robertson": ("-x,x,0", "yz,-yz,0", "0,-yy,yy"),
        "oregonator": ("y-xy+x,0,0", "-xx,0,0", "0,-y-xy,0", "0,z,0", "0,0,x-z"),
        "enzyme_mm": ("-x,0", "y,0", "0,x", "0,-y", "xy,0", "0,-xy"),
    }[name]


def _bic(residual, model, prior=True):
    # Known component noise. The log prior is -0.12 per canonical operator.
    k = len(model.channels) + int(model.rational)
    r = residual.ravel()
    return float(r @ r + k*math.log(r.size) + (.24*model.complexity if prior else 0.))


def windows(t):
    """Ten overlapping Hann tests, local in log time on geometric grids.

    With piecewise-linear samples, -integral(x phi') equals the sum of
    increments times interval-average phi. The difference weights also
    give the standard deviation of each test under iid measurement noise.
    """
    dt = np.diff(t)
    s = np.log1p(t/t[1]) if dt[-1]/dt[0] > 1e4 else t
    edges = np.rint(np.linspace(0, len(t)-1, 11)).astype(int)
    lo, hi = s[np.r_[0, edges[:-2]], None], s[edges[1:], None]
    phase = (s-lo)/(hi-lo)
    phi = np.where((phase > 0) & (phase < 1), np.sin(np.pi*phase)**2, 0.)
    avg = (phi[:, :-1]+phi[:, 1:])/2
    delta = -np.diff(avg, axis=1, prepend=0., append=0.)
    scale = np.linalg.norm(delta, axis=1, keepdims=True)
    weights = phi*(np.r_[dt, 0.] + np.r_[0., dt])/2
    return weights/scale, delta/scale


class Initializer:
    """Paid IC1 parameter initialization at each fidelity.

    All arms get the same rate estimator. Only WeakForm uses the residual
    to order different structures. The other arms rank by forward solves.
    """

    def __init__(self, data):
        weights, delta = windows(data.t)
        self.target = ((delta @ data.observed)/data.sigma).ravel()
        self.sigma = data.sigma
        x = data.observed
        # Keep the coarse rational grid clear of poles on the observed path.
        lower = max(0., -x.min())
        self.designs = []
        self.w2 = weights**2
        self.initial_var = np.repeat(1 + self.w2.sum(axis=1)/data.t[1]**2, len(data.sigma))
        for a in lower + np.array([.25, 1., 4.])*np.max(abs(x)):
            perturb = [(features(x+h, a)-features(x-h, a))/2 for h in np.diag(data.sigma)]
            self.designs.append((float(a), weights @ features(x, a), np.stack(perturb)))

    def fit(self, model):
        best = math.inf
        for a, integrated, perturb in self.designs[:3 if model.rational else 1]:
            design = (integrated @ model.matrix).transpose(1, 0, 2)
            design = (design/self.sigma[None, :, None]).reshape(len(self.target), -1)
            # Start at the first sample's inverse timescale. Update twice
            # with the diagonal delta-method variance of the noisy RHS.
            var = self.initial_var
            for _ in range(3):
                w = 1/np.sqrt(var)
                weighted = design*w[:, None]
                norms = np.maximum(np.linalg.norm(weighted, axis=0), 1e-24)
                scaled = weighted/norms
                try:
                    rates, _ = nnls(scaled, self.target*w)
                except (RuntimeError, np.linalg.LinAlgError):
                    rates = np.maximum(np.linalg.lstsq(scaled, self.target*w, rcond=1e-9)[0], 0.)
                rates /= norms
                changes = perturb @ (model.matrix @ rates).T
                var = (1 + self.w2 @ (changes**2).sum(axis=0)/self.sigma**2).ravel()
            score = _bic((design @ rates-self.target)/np.sqrt(var), model) + np.log(var).sum()
            if score < best:
                best = score
                params = rates
                if model.rational:
                    params = np.r_[params, a]
        return best, params


def weak_screen(data, lib, deadline=math.inf):
    init = Initializer(data)
    ranking = []
    for i, model in enumerate(lib):
        if perf_counter() >= deadline:
            raise TimeoutError("Incomplete weak screen")
        score, params = init.fit(model)
        ranking.append((score, i, params))
    return sorted(ranking)


class Divergence(ArithmeticError):
    """Nonfinite, unbounded or incomplete trajectory."""


NUMERIC = (ArithmeticError, ValueError, np.linalg.LinAlgError, RuntimeWarning)


def _dynamics(model, params, scale, deadline):
    """Evaluate in units of IC1 standard deviation, including solver tolerances."""
    a = params[-1] if model.rational else None
    coeff = (model.matrix @ params[:len(model.channels)])/scale[:, None]
    calls = 0

    def evaluate(_, state):
        nonlocal calls
        calls += 1
        if perf_counter() >= deadline or calls > 50000:
            raise TimeoutError
        if not (abs(state[0])+abs(state[1]) < 1e7):
            raise Divergence
        x, y = state[0]*scale[0], state[1]*scale[1]
        if len(state) == 3:
            if not abs(state[2]) < 1e7:
                raise Divergence
            z = state[2]*scale[2]
            return coeff[:, :9] @ (x, y, z, x*x, x*y, x*z, y*y, y*z, z*z)
        u, v = (x/(a+x), y/(a+y)) if a is not None else (0., 0.)
        return coeff @ (x, y, 0., x*x, x*y, 0., y*y, 0., 0.,
                        x*x*x, x*x*y, x*y*y, y*y*y, u, v)
    return evaluate


def _rk4(data, models, params, step, stop):
    """Independent RK4 lanes with a shared grid and per-lane blowup masks."""
    scale = data.sigma/.02
    coeff = np.stack([m.matrix @ p[:len(m.channels)] for m, p in zip(models, params)])
    coeff /= scale[None, :, None]
    shape = np.array([p[-1] if m.rational else np.inf for m, p in zip(models, params)])
    failed = np.zeros(len(models), dtype=bool)

    def evaluate(y):
        failed[:] |= ~(np.max(abs(y), axis=1) < 1e7)
        y[failed] = 0.
        return np.einsum("ndf,nf->nd", coeff, features(y*scale, shape))

    times = [0.]
    states = [np.tile(data.initial/scale, (len(models), 1))]
    # Only the prefix boundary shortens a step. In particular a log-grid
    # prefix may be shorter than one nominal step.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        while times[-1] < data.t[-1]:
            if perf_counter() >= stop:
                raise TimeoutError
            y = states[-1]
            end = min(times[-1]+step, data.t[-1])
            h = end-times[-1]
            k1 = evaluate(y)
            k2 = evaluate(y+(h/2)*k1)
            k3 = evaluate(y+(h/2)*k2)
            k4 = evaluate(y+h*k3)
            states.append(y + (h/6)*(k1+2*k2+2*k3+k4))
            times.append(end)
        failed |= ~(np.max(abs(states[-1]), axis=1) < 1e7)
    path = np.array(states)
    path[:, failed] = 0.
    right = np.searchsorted(times, data.t).clip(1)
    t = np.asarray(times)
    alpha = ((data.t-t[right-1])/(t[right]-t[right-1]))[:, None, None]
    observed = (1-alpha)*path[right-1] + alpha*path[right]
    return observed.transpose(1, 0, 2)*scale, failed


def integrate(model, params, t, initial, sigma, deadline, method, rtol, atol):
    scale = sigma/.02
    fun = _dynamics(model, params, scale, deadline)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        sol = solve_ivp(fun, (0., t[-1]), initial/scale, t_eval=t,
                        method=method, rtol=rtol, atol=atol)
        if not sol.success or len(sol.t) != len(t) or not np.isfinite(sol.y).all():
            raise Divergence
        if perf_counter() >= deadline:
            raise TimeoutError
        return sol.y.T*scale


def _attempt(data, model, params, stop, stats, method, rtol, atol):
    """A failed solver call consumes its real time and has no retry delay."""
    now = perf_counter()
    if now >= stop:
        raise TimeoutError
    stats["calls"] += 1
    limit = min(stop, now + (.12 if method == "Radau" else .035))
    try:
        path = integrate(model, params, data.t, data.initial, data.sigma,
                         limit, method, rtol, atol)
        return (path-data.observed)/data.sigma
    except TimeoutError:
        stats["timeouts"] += 1
        raise
    except NUMERIC as exc:
        stats["failures"] += 1
        raise Divergence from exc


def _race(data, lib, arm, start, budget, stats):
    """Rank by prefix solves only. Retain unpromoted and failed candidates."""
    span = data.t[-1]
    fractions = (.3, .6) if arm == EXPLICIT else (.4, .7)

    def stage(indices, level, fraction):
        stop = start + fraction*budget
        prefix = data.prefix(fractions[level])
        init = Initializer(prefix)
        scored, failed = [], []
        if arm == EXPLICIT and indices:
            models = [lib[i] for i in indices]
            params = []
            for m in models:
                if perf_counter() >= stop:
                    break
                params.append(init.fit(m)[1])
            n = len(params)
            if not n:
                return [], []
            stats["calls"] += n
            try:
                paths, bad = _rk4(prefix, models[:n], params, span/(200, 500)[level], stop)
            except TimeoutError:
                stats["timeouts"] += n
                return [], list(indices[:n])
            for i, path, blowup in zip(indices, paths, bad):
                if blowup:
                    stats["failures"] += 1
                    stats["explicit_blowups"] += 1
                    failed.append(i)
                else:
                    residual = (path-prefix.observed)/prefix.sigma
                    scored.append((_bic(residual, lib[i]), i))
            return [i for _, i in sorted(scored)], failed
        for i in indices:
            if perf_counter() >= stop:
                break
            _, params = init.fit(lib[i])
            try:
                tolerances = ((.1, .01), (.01, 1e-4))[level]
                residual = _attempt(prefix, lib[i], params, stop, stats, "BDF", *tolerances)
                scored.append((_bic(residual, lib[i]), i))
            except (Divergence, TimeoutError):
                failed.append(i)
        return [i for _, i in sorted(scored)], failed

    first, bad1 = stage(range(len(lib)), 0, .28)
    promoted = first[:math.ceil(len(first)/4)]
    second, bad2 = stage(promoted, 1, .45)
    stats.update(stage1=len(first)+len(bad1), stage2=len(second)+len(bad2),
                 failed1=len(bad1), failed2=len(bad2))
    failures = sorted(bad1+bad2, key=lambda i: (lib[i].complexity, i))
    front = second + [i for i in first if i not in second and i not in bad2]
    tail = [i for i in range(len(lib)) if i not in front and i not in failures]
    return front + tail + failures


def _fit(data, model, seed, prior, stop, stats):
    """Keep every valid full-IC1 improvement, even during an interrupted Jacobian."""
    best = math.inf
    solution = None

    def objective(params):
        nonlocal best, solution
        residual = _attempt(data, model, params, stop, stats, "Radau", 1e-5, 1e-7)
        bic = _bic(residual, model, prior)
        if perf_counter() >= stop:
            raise TimeoutError
        if bic < best:
            best, solution = bic, params.copy()
        return residual.ravel()

    try:
        least_squares(objective, seed, bounds=(0., np.inf), x_scale="jac", max_nfev=6)
    except (Divergence, TimeoutError):
        pass
    except NUMERIC:
        stats["optimizer_failures"] += 1
    return best, solution


def search(data, lib, arm, budget):
    """Budget includes all IC1 scoring, all initialization and all fine fits."""
    start = perf_counter()
    deadline = start + budget - GUARD
    stats = dict(calls=0, timeouts=0, failures=0, explicit_blowups=0, optimizer_failures=0,
                 stage1=0, stage2=0, failed1=0, failed2=0, admitted=[], admission_s=[],
                 fitted=[], winner=None, params=None, bic=None)
    seeds = {}
    if arm == WEAK:
        ranking = weak_screen(data, lib, deadline)
        seeds = {i: p for _, i, p in ranking}
        order = list(seeds)
        stats["stage1"] = len(order)
    elif arm in (EXPLICIT, IMPLICIT):
        order = _race(data, lib, arm, start, budget, stats)
    elif arm == FLAT:
        order = list(range(len(lib)))
    else:
        raise ValueError(arm)
    stats["screen_s"] = perf_counter()-start if arm != FLAT else 0.
    stats["order"] = order
    init = None if seeds else Initializer(data)
    for i in order:
        now = perf_counter()
        if now >= deadline:
            break
        stats["admitted"].append(i)
        stats["admission_s"].append(now-start)
        seed = seeds[i] if seeds else init.fit(lib[i])[1]
        bic, params = _fit(data, lib[i], seed, arm != FLAT, min(deadline, now+.55), stats)
        if params is None or perf_counter() >= start+budget:
            continue
        stats["fitted"].append(i)
        if stats["bic"] is None or bic < stats["bic"]:
            stats.update(bic=bic, winner=i, params=params.tolist())
    stats["wall_s"] = perf_counter()-start
    return stats


def loss(prediction, truth):
    error = 1e4
    if prediction is not None and np.isfinite(prediction).all():
        variance = np.maximum(1e-12, truth.var(axis=0))
        with np.errstate(over="ignore"):
            error = min(error, float(np.mean(np.mean((prediction-truth)**2, axis=0)/variance)))
    return error, math.log(1e-4+error)


def _worker(cpu_queue):
    os.sched_setaffinity(0, {cpu_queue.get()})
    for key in THREADS:
        os.environ[key] = "1"
    threadpool_limits(limits=1)
    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise RuntimeError("Thread pool configuration failed")
    # Warm SciPy and BLAS with unrelated data, without retaining any fit.
    t = np.linspace(0., 1., 120)
    dummy = observe(t, np.exp(-t[:, None]*[1., 2.]), 42)
    model = Template(("-x,0", "0,-y"))
    _, p = Initializer(dummy).fit(model)
    _rk4(dummy, [model], [p], .01, math.inf)
    for method in ("BDF", "Radau"):
        integrate(model, p, t, dummy.initial, dummy.sigma, math.inf, method, 1e-5, 1e-7)
    least_squares(lambda v: v-1, p, bounds=(0, np.inf), max_nfev=2)


def _train(job):
    name, order, seeds, budgets = job
    t, states = reference(name)
    lib = library(states.shape[1], order)
    cpu, = os.sched_getaffinity(0)
    rows = []
    for seed in seeds:
        data = observe(t, states, seed)
        for j, budget in enumerate(budgets):
            offset = (seed + order + j) % len(ARMS)
            rotation = ARMS[offset:]+ARMS[:offset]
            # If the OS delayed return, repeat the entire matched block once
            # before scoring. Never retry on the basis of accuracy or solver status.
            block = [search(data, lib, arm, budget) for arm in rotation]
            discarded = [r["wall_s"] for r in block if r["wall_s"] > budget]
            if discarded:
                block = [search(data, lib, arm, budget) for arm in rotation]
            for arm, row in zip(rotation, block):
                row.update(system=name, seed=seed, permutation=order, budget=budget,
                           arm=arm, cpu=cpu, sigma=data.sigma.tolist(), discarded_s=discarded)
                rows.append(row)
    return rows


def _evaluate(rows):
    """Only frozen winners are eligible. Never replace a failed prediction."""
    name = rows[0]["system"]
    t, truth = reference(name, holdout=True)
    lib = library(truth.shape[1], rows[0]["permutation"])
    target = next(i for i, m in enumerate(lib) if m.channels == truth_key(name))
    for row in rows:
        winner = row["winner"]
        prediction = None
        status = "unfitted"
        if winner is not None:
            try:
                prediction = integrate(lib[winner], np.asarray(row["params"]), t, truth[0],
                                       np.asarray(row["sigma"]), perf_counter()+1.5,
                                       "Radau", 1e-8, 1e-10)
                status = "ok"
            except TimeoutError:
                status = "prediction_timeout"
            except NUMERIC:
                status = "prediction_failed"
        error, log_loss = loss(prediction, truth)
        row.update(E=error, L=log_loss, status=status, true_rank=row["order"].index(target)+1,
                   true_admitted=target in row["admitted"], true_fitted=target in row["fitted"],
                   true_winner=target == winner)
    return rows


def _group(rows, seeds, draws):
    result = {}
    means = {}
    for arm in ARMS:
        block = [r for r in rows if r["arm"] == arm]
        n = len(block)
        means[arm] = np.array([np.mean([r["L"] for r in block if r["seed"] == seed])
                               for seed in seeds])
        diffs = means[arm]-means[WEAK]
        ci = np.quantile(diffs[draws].mean(axis=1), [.025, .975])
        unfitted = sum(r["status"] == "unfitted" for r in block)
        failed = sum(r["status"].startswith("prediction_") for r in block)
        result[arm] = dict(
            n=n, mean_L=float(means[arm].mean()), delta=float(diffs.mean()), ci95=ci.tolist(),
            seed_deltas=diffs.tolist(), unfitted=unfitted, unfitted_rate=unfitted/n,
            prediction_failed=failed, prediction_failure_rate=failed/n,
            prediction_timeouts=sum(r["status"] == "prediction_timeout" for r in block),
            capped=sum(r["E"] == 1e4 for r in block),
            mean_screen_s=sum(r["screen_s"] for r in block)/n,
            mean_wall_s=sum(r["wall_s"] for r in block)/n,
            mean_admitted=sum(len(r["admitted"]) for r in block)/n,
            mean_fitted=sum(len(r["fitted"]) for r in block)/n,
            short_stage1=sum(r["stage1"] < 60 for r in block) if arm in (EXPLICIT, IMPLICIT) else 0,
            short_stage2=sum(r["stage2"] < math.ceil((r["stage1"]-r["failed1"])/4) for r in block)
            if arm in (EXPLICIT, IMPLICIT) else 0,
            **{key: sum(r[key] for r in block) for key in
               ("explicit_blowups", "calls", "timeouts", "failures", "optimizer_failures",
                "true_admitted", "true_fitted", "true_winner", "stage1", "stage2", "failed1", "failed2")})
    return result


def summarize(rows, seeds, orders, budgets):
    cells = {(r["system"], r["seed"], r["permutation"], r["budget"], r["arm"]) for r in rows}
    if len(cells) != len(rows) or cells != set(product(SYSTEMS, seeds, orders, budgets, ARMS)):
        raise ValueError("Missing or duplicate paired cells")
    draws = np.random.default_rng(1729).integers(len(seeds), size=(DRAWS, len(seeds)))
    pooled = _group(rows, seeds, draws)
    systems = {s: _group([r for r in rows if r["system"] == s], seeds, draws) for s in SYSTEMS}
    by_budget = {str(b): _group([r for r in rows if r["budget"] == b], seeds, draws)
                 for b in budgets}
    gates = {}
    for arm in (EXPLICIT, IMPLICIT):
        wins = [s for s in SYSTEMS if systems[s][arm]["delta"] > 0]
        gates[arm] = dict(wins=wins, passed=len(wins) >= 3 and pooled[arm]["ci95"][0] > 0)
    late = sum(r["wall_s"] > r["budget"] for r in rows)
    late_admissions = sum(a >= r["budget"] for r in rows for a in r["admission_s"])
    full = len(seeds) == 8 and len(orders) == 3
    verdict = "PASS" if all(g["passed"] for g in gates.values()) else "FAIL"
    if late or late_admissions:
        verdict = "INVALID"
    return dict(runs=len(rows), seeds=seeds, permutations=orders, budgets=budgets, draws=DRAWS,
                pooled=pooled, systems=systems, by_budget=by_budget, gates=gates,
                repeated_blocks=sum(bool(r.get("discarded_s")) for r in rows if r["arm"] == WEAK),
                over_budget=late, late_admissions=late_admissions,
                max_wall_minus_budget_s=max(r["wall_s"]-r["budget"] for r in rows),
                verdict=verdict if full else "SMOKE ONLY")


def _protocol(seeds, orders, cpus):
    runs = len(SYSTEMS)*len(seeds)*len(orders)*len(BUDGETS)*len(ARMS)
    return f"""## Frozen design

{runs} searches, noise seeds {list(seeds)}, permutations {list(orders)}, budgets
{list(BUDGETS)} seconds. Each system and permutation has an independent job.
{len(cpus)} warm single-thread workers use distinct physical cores on CPUs {cpus}.
The full design allocates 2,304 search seconds, about {2304/len(cpus):.0f} seconds
of search per worker at full utilization. This keeps all three original budgets.

IC1 has 120 samples with independent unclipped Gaussian noise per component
at 0.02 times max(std, 1e-8). The initial state is known. Van der Pol and
enzyme grids include extra early samples. Robertson uses a logarithmic grid.
Oregonator uses ε₁ = 0.01, ε₂ = 5, q = 0.0008 and f = 1.75, with starts
(3.75, 1.36, 3.65) and (3.55, 1.39, 3.65) for sustained near-equilibrium cycles.

All arms independently initialize rates from ten local Hann tests at the
current fidelity. Three nonnegative linear fits account for noisy RHS terms
using diagonal variance estimates. Saturations use a three-point grid.
Only WeakForm ranks structures by the integral residual BIC including log variance.
The three nonflat arms add 0.24 per canonical operator to BIC at each decision.
All solvers use IC1 standard deviation units. Races rank by forward residual
BIC on the first 30% and 60% of samples for RK4 or 40% and 70% for BDF.
They promote the best quarter of valid first-stage models, rounding up.
The two deadlines are 28% and 45% of the budget. Unpromoted candidates and
failures remain eligible. RK4 uses batched independent trajectories with
steps of span/200 and span/500, truncating at the prefix end.

Each search pays for initialization, screening and full IC1 Radau fits
(rtol 1e-5, atol 1e-7, least_squares max_nfev 6). BDF calls have 35 ms,
fine calls 120 ms and individual fine fits 550 ms inside the shared deadline.
A {GUARD*1000:g} ms guard allows solver unwinding. Wall times are measured without clipping.
If a search returns late, the entire matched four-arm block gets one fresh
attempt before scoring. Any remaining overrun invalidates the sweep.
The lowest finite full IC1 BIC wins, including completed evaluations before
an interruption. No cross-arm reuse. All decisions precede IC2 scoring.
IC2 uses Radau at 1e-8 and 1e-10 with a 1.5 s timeout. The loss is
log(1e-4 + min(normalized MSE, 1e4)). Missing and failed predictions receive
the cap. Failure and unfitted rates use all searches in each group.

Positive Δ = competitor L − WeakForm L favors screening. The paired percentile
bootstrap uses 10,000 draws (RNG 1729), averaging cells within each noise seed
before resampling seeds. Each race must lose on at least three systems by
mean Δ and have a strictly positive pooled 95% lower bound.
"""


def _report(summary):
    lines = [f"# Track C · {summary['verdict']}", "", summary["protocol"],
             f"Elapsed {summary['runtime_s']:.2f} s including scoring. "
             f"{summary['over_budget']} over-budget searches and "
             f"{summary['late_admissions']} late fine admissions. "
             f"{summary['repeated_blocks']} four-arm blocks repeated for timing.", ""]
    for arm, gate in summary["gates"].items():
        label = "PASS" if gate["passed"] else "FAIL"
        lines.append(f"- **{label}** against {arm}, {len(gate['wins'])}/4 system wins "
                     f"({', '.join(gate['wins']) or 'none'}).")
    lines.append("")
    for arm in (EXPLICIT, IMPLICIT):
        part = summary["pooled"][arm]
        lines.append(f"{arm} attempted {part['stage1']} first-stage and {part['stage2']} "
                     f"second-stage trajectories. {part['short_stage1']} searches attempted "
                     f"fewer than 60 in stage one and {part['short_stage2']} attempted less "
                     "than the promoted quarter in stage two.\n")
    lines += ["Screen and wall times are means in seconds. True counts give fine "
              "admissions, finite fits and wins. Solver failures include RK4 blowups. "
              "Timeout counts include interrupted calls at the search deadline.", ""]
    groups = {"Pooled": summary["pooled"], **summary["systems"],
              **{f"{b} s": g for b, g in summary["by_budget"].items()}}
    for name, group in groups.items():
        lines += [f"## {name}", "",
                  "| Arm | n | Mean L | Δ [95% CI] | Screen | Wall | True admitted / fit / won "
                  "| Unfitted | IC2 failures | RK4 blowups | Solver failures | Timeouts |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, s in group.items():
            lo, hi = s["ci95"]
            delta = "—" if arm == WEAK else f"{s['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}]"
            lines.append(f"| {arm} | {s['n']} | {s['mean_L']:.5f} | {delta} | "
                         f"{s['mean_screen_s']:.4f} | {s['mean_wall_s']:.4f} | "
                         f"{s['true_admitted']} / {s['true_fitted']} / {s['true_winner']} | "
                         f"{s['unfitted']}/{s['n']} | {s['prediction_failed']}/{s['n']} | "
                         f"{s['explicit_blowups']} | {s['failures']} | {s['timeouts']} |")
        lines.append("")
    return "\n".join(lines)


def _cores():
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        physical.setdefault(path.read_text().strip() if path.exists() else str(cpu), cpu)
    return list(physical.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--perms", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    seeds, orders = tuple(range(args.seeds)), ORDERS[:args.perms]
    jobs = [(s, p, seeds, BUDGETS) for s, p in product(SYSTEMS, orders)]
    cpus = _cores()[-len(jobs):]
    protocol = _protocol(seeds, orders, cpus)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    report = out / "stiff_summary.md"
    report.write_text("# Track C · Pre-run plan\n\n"+protocol, encoding="utf-8")
    print(protocol.split("\n\n")[1], flush=True)
    start = perf_counter()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    for cpu in cpus:
        queue.put(cpu)
    with ctx.Pool(len(cpus), initializer=_worker, initargs=(queue,)) as pool:
        batches = []
        for batch in pool.imap_unordered(_train, jobs):
            batches.append(batch)
            print(f"Frozen {len(batches)}/{len(jobs)} jobs at {perf_counter()-start:.2f} s",
                  flush=True)
        rows = [r for batch in pool.map(_evaluate, batches) for r in batch]
    rows.sort(key=lambda r: tuple(r[k] for k in ("system", "seed", "permutation", "budget", "arm")))
    with (out / "stiff_runs.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
    summary = summarize(rows, seeds, orders, BUDGETS)
    summary.update(runtime_s=perf_counter()-start, cpus=cpus, protocol=protocol)
    (out / "stiff_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                            encoding="utf-8")
    report.write_text(_report(summary), encoding="utf-8")
    print(f"{summary['verdict']} · {len(rows)} searches in {summary['runtime_s']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
