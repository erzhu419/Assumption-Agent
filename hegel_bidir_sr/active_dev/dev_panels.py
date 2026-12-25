"""Frozen development banks from local pilot traces and synthetic laws.

The exposed pilot used the original validation set during proposal generation.
Only the offline replay can keep its new selection split hidden.
"""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .. import benchmarks, evaluator
from .policies import CandidateBank, Split


_TRACES = Path(__file__).resolve().parents[1] / "runs" / "live_pilot_v2" / "traces"
_ARMS = ("arm0_base_pos", "arm1_raw_reflect")
_SEED = 2026


def _predict_splits(candidates, splits):
    """Evaluate saved fits together, taking population variance across starts."""
    X = np.vstack([x for x, _ in splits])
    predictions = np.empty((len(candidates), len(X)))
    variances = np.zeros_like(predictions)
    for row, (expr, theta, restarts) in enumerate(candidates):
        model = evaluator.compile_expression(expr, X.shape[1])
        expected = 3 if model.n_params else 0
        if len(restarts) != expected:
            raise ValueError(f"Expected {expected} restart vectors for {expr}")
        predictions[row] = model(X, theta)
        if restarts:
            trials = [model(X, t) for t in restarts]
            with np.errstate(all="ignore"):
                variance = np.var(trials, axis=0)
            variances[row] = np.where(np.isfinite(variance), variance, np.inf)
        # Parameter-free formulas have a single fixed prediction.
    start = 0
    for x, y in splits:
        end = start + len(x)
        yield Split(x, y, predictions[:, start:end], variances[:, start:end])
        start = end


def _partition(X, y, rng, cap):
    """Keep replicate measurements at the same coordinate in the same split."""
    _, group, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    order = rng.permutation(len(X))
    if len(counts) == len(X):
        left, right = order[:cap], order[cap:]
    else:
        # Small replicated NIST sets. Find the largest whole-group subset
        # under the cap, with seeded tie breaking independent of the responses.
        subsets = {0: ()}
        for i in rng.permutation(len(counts)):
            for size, ids in list(subsets.items()):
                total = size + counts[i]
                if total <= cap:
                    subsets.setdefault(total, (*ids, i))
        mask = np.isin(group.reshape(-1)[order], subsets[max(subsets)])
        left, right = order[mask], order[~mask]
    return (X[left], y[left]), (X[right], y[right])


def _load_candidates(problem_id, arm):
    path = _TRACES / f"{problem_id}__{arm}.jsonl"
    candidates = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        turn = json.loads(line)
        if (turn["problem_id"] != problem_id or turn["arm"] != arm or turn["mock"]
                or turn["turn"] != i or turn["status"] != "completed"
                or turn["fit_status"] != "fitted" or len(turn["candidates"]) != 3):
            raise ValueError(f"Unexpected trace record at {path} line {i}")
        for fit in turn["candidates"]:
            candidates.append((fit["expr"], fit["theta"], fit["restart_thetas"]))
    if len(candidates) != 30:
        raise ValueError(f"Expected 30 candidates in {path}")
    return candidates


def real_exposed16(limit=None):
    """Yield both banks per problem. EXPOSED-16 DEV DIAGNOSTIC ONLY.

    Both arms share a seeded half-validation split and up to half the OOD
    rows for queries. P14 and P16 have just seven distinct OOD coordinates
    each, so a query buys one recorded replicate and its row cannot be reused.
    """
    for i, problem_id in enumerate(benchmarks.SUBSET_FULL):
        if limit is not None and 2 * i >= limit:
            return
        p = benchmarks.load_problem(problem_id)
        rng = np.random.default_rng([_SEED, i])
        splits = (
            *_partition(p.X_val, p.y_val, rng, len(p.y_val) // 2),
            *_partition(p.X_test_ood, p.y_test_ood, rng, min(128, len(p.y_test_ood) // 2)),
        )
        for j, arm in enumerate(_ARMS):
            if limit is not None and 2 * i + j >= limit:
                return
            candidates = _load_candidates(problem_id, arm)
            yield CandidateBank(
                problem_id, "real_exposed16", arm, p.X_train, p.y_train,
                tuple(c[0] for c in candidates), *_predict_splits(candidates, splits),
            )


# Development-only generators. The latent parameters below generate responses
# and are never passed to the optimizer, including for the true structural form.
_LAWS = (
    ("rational_saturation", 1, "c0*x0/(c1+x0)", (2.1, 0.8)),
    ("holling_iii", 2, "c0*x0**2*x1/(1+c1*x0**2)", (1.4, 0.65)),
    ("forced_duffing", 3, "c0*cos(1.3*x2)-c1*x1-c2*x0-c3*x0**3", (1.2, 0.4, 0.6, 0.55)),
    ("holling_ii", 2, "c0*x0*x1/(1+c1*x0)", (2.3, 1.5)),
    ("competitive_inhibition", 2, "c0*x0/(c1*(1+x1/c2)+x0)", (2.4, 0.6, 1.5)),
    ("substrate_inhibition", 1, "c0*x0/(c1+x0+c2*x0**2)", (2.1, 0.9, 0.35)),
    ("damped_oscillation", 1, "c0*exp(-c1*x0)*cos(c2*x0+c3)", (1.4, 0.5, 1.5, 0.45)),
    ("coupled_phase", 3, "c0*sin(x0-x1)+c1*sin(2*x1-x2)", (1.3, 0.7)),
    ("lorentzian", 1, "c0/(1+c1*(x0-c2)**2)", (1.7, 3.2, 1.2)),
    ("arrhenius", 1, "c0*exp(-c1/x0)", (3.0, 1.65)),
    ("double_well", 2, "c0*x0-c1*x0**3-c2*x1", (1.2, 0.8, 0.45)),
    ("cubic_damping", 2, "-c0*sin(x0)-c1*x1**3", (1.6, 0.4)),
    ("power_phase", 2, "c0*x0**c1*cos(c2*x1)", (1.1, 1.4, 1.2)),
    ("logistic_switch", 1, "c0/(1+exp(-c1*(x0-c2)))", (2.2, 3.6, 0.9)),
    ("reciprocal_drag", 2, "c0*x0**2/(1+c1*x0*x1)", (1.8, 0.7)),
    ("log_saturation", 1, "c0*log(1+c1*x0)/(1+c2*x0)", (2.0, 1.6, 0.35)),
    ("competitive_adsorption", 3, "c0*x0/(1+c1*x0+c2*x1+c3*x2)", (1.8, 0.4, 0.9, 0.6)),
    ("gaussian_peak", 2, "c0*exp(-c1*(x0-0.85)**2-c2*(x1-1.32)**2)", (1.8, 2.8, 1.8)),
    ("radiative_flux", 2, "c0*(x0**4-x1**4)+c1*(x0-x1)", (0.6, 1.3)),
    ("soft_spring", 1, "c0*x0/sqrt(1+c1*x0**2)", (2.0, 1.3)),
    ("shear_thinning", 2, "c0*(1+(x0*x1)**2)**c1", (1.5, -0.6)),
    ("van_der_pol", 3, "c0*(1-x0**2)*x1-c1*x0+c2*sin(2*x2)", (0.9, 0.4, 1.1)),
    ("thermal_occupation", 2, "c0/(exp(c1*x0/x1)-1)", (1.4, 1.1)),
    ("attenuated_wave", 3, "c0*cos(c1*x0*x1)*exp(-c2*x2)", (2.1, 1.3, 0.65)),
)


def _half_width(d):
    """Use a narrower local box in 3D to keep interacting rivals competitive."""
    return 0.15 if d == 3 else 0.3


def _rivals(d):
    """A fixed library of local approximants with different extrapolations."""
    # Centered coordinates improve conditioning for the common three-start
    # fitter. Singular rivals have poles just beyond either training edge.
    width = _half_width(d)
    z, w, u = (f"({0.9 / width:g}*(x{i}-1))" for i in range(3))
    shapes = [
        *(f"c0+c1*{z}" + "".join(f"+c{k}*{z}**{k}" for k in range(2, degree + 1))
          for degree in range(2, 6)),
        "c0+c1*x0/(c2+x0)",
        f"(c0+c1*{z}+c2*{z}**2)/(1+0.45*{z})",
        f"c0+c1*{z}+c2/(x0-{1 - 1.2 * width:g})",
        f"c0+c1*{z}+c2/({1 + 1.2 * width:g}-x0)",
        "c0+c1*x0/(1+c2*x0**2)",
        "c0+c1*exp(-c2*x0)",
        f"c0+c1*{z}+c2*exp(2*(x0-1))",
        f"c0+c1*{z}+c2*exp(-3*(x0-1)**2)",
        "c0+c1*exp(-c2*(x0-c3)**2)",
        "c0+c1*sin(2*x0)+c2*cos(2*x0)",
        "c0+c1*sin(c2*x0+c3)",
        f"c0+c1*{z}+c2*sin(5*(x0-1))+c3*cos(5*(x0-1))",
        "c0+c1*cos(x0)+c2*cos(2*x0)",
        "c0+c1*tanh(c2*(x0-c3))",
        f"c0+c1*{z}+c2*arctan(x0)",
        f"c0+c1*{z}+c2/(1+exp(2.2*x0))",
        f"c0+c1*{z}+c2*sinh(x0)",
        "c0+c1*x0**c2",
        f"c0+c1*{z}+c2*sqrt(x0)",
        f"c0+c1*{z}+c2*log(x0)",
        f"c0+c1*{z}+c2/x0",
    ]
    for i, expr in enumerate(shapes):
        if d == 1:
            yield expr
            continue
        # Allocate the remaining coefficients to additive and interacting
        # effects, respecting the evaluator's eight-parameter limit.
        terms = [w, u, f"{w}**2", f"{u}**2"] if d == 3 else [w, f"{w}**2"]
        if i % 2:
            terms.insert(d - 1, f"{z}*{u if d == 3 and i % 4 == 3 else w}")
        first = evaluator.compile_expression(expr, d).n_params
        yield expr + "".join(f"+c{k}*{term}" for k, term in zip(range(first, 8), terms))
    if d == 3:
        # Separate interactions on the other axes, and nonlinear response
        # along a joint coordinate, compete with the single-axis expansions.
        linear = f"c0+c1*{z}+c2*{w}+c3*{u}"
        phase, product = f"(2*{w}-{u})", "(3*(x0*x1-1))"
        yield f"{linear}+c4*{w}*{u}+c5*{w}**2+c6*{u}**2+c7*{z}*{w}"
        yield f"{linear}+c4*{phase}**2+c5*{phase}**3+c6*{z}*{w}+c7*{z}**2"
        yield (f"c0+c1*{product}+c2*{product}**2+c3*{product}**3"
               f"+c4*{u}+c5*{u}**2+c6*{u}*{product}")
        yield "c0+c1*sin(c2*x0*x1+c3)/(1+c4*x2)"
    else:
        extra = (("1/(1+x0**2)", "tanh(x0)", "exp(-x0)", "x0**1.5") if d == 1 else
                 (f"{z}*{w}", f"tanh({z}*{w})", "1/(1+x0*x1)", "sin(x0+x1)"))
        for term in extra:
            yield f"c0+c1*{z}+c2*{z}**2+c3*{term}" + (
                f"+c4*{w}+c5*{w}**2" if d == 2 else "")


def _outside(rng, size, d):
    """Alternate low and high single-axis shifts with larger joint shifts."""
    width = _half_width(d)
    X = rng.uniform(1 - 0.6 * width, 1 + 0.6 * width, (size, d))
    for i in range(size):
        axis = i // 3 % d
        if i % 3 < 2:
            X[i, axis] = 1 + (-1 if i % 3 == 0 else 1) * width * rng.uniform(1.1, 1.45)
        else:
            X[i] = 1 + rng.choice([-1, 1], d) * rng.uniform(0.45, 0.9, d)
    return rng.permutation(X)


def _fit_candidates(X, y, expressions, family):
    """Use the evaluator's train-only L-BFGS-B loop without cliff diagnostics."""
    candidates = []
    with threadpool_limits(limits=1, user_api="blas"):
        for i, expr in enumerate(expressions):
            model = evaluator.compile_expression(expr, X.shape[1])
            trials = evaluator._fit(model, X, y, family, i, start=0, n_restarts=3)
            theta = min(trials, key=lambda t: evaluator.nmse(y, model(X, t)))
            candidates.append((expr, theta, trials))
    return candidates


def synth_dev24(limit=None):
    """Yield all requested laws without screening banks for policy outcomes."""
    for i, (name, d, source, params) in enumerate(_LAWS[:limit]):
        rng = np.random.default_rng([_SEED, i])
        law = evaluator.compile_expression(source, d)
        width = _half_width(d)
        X = rng.uniform(1 - width, 1 + width, (120, d))
        sigma = 0.01 * np.std(law(X, params))

        def observe(x):
            return law(x, params) + rng.normal(0, sigma, len(x))

        y = observe(X)
        feedback, selection = rng.uniform(1 - width, 1 + width, (2, 40, d))
        pool = _outside(rng, 128, d)
        evaluation = _outside(rng, 256, d)
        splits = (
            (feedback, observe(feedback)), (selection, observe(selection)),
            (pool, observe(pool)), (evaluation, law(evaluation, params)),
        )
        expressions = [source, *_rivals(d)]
        rng.shuffle(expressions)
        candidates = _fit_candidates(X, y, expressions, i)
        yield CandidateBank(
            name, "synth_dev24", "synthetic", X, y, tuple(expressions),
            *_predict_splits(candidates, splits), obs_noise_var=float(sigma**2),
        )
