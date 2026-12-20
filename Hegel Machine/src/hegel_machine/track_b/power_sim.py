"""Paired inference and planning for the Track B optical experiment.

One row is an independent session, including both workload strata. The five
superiority contrasts share whole-session bootstrap draws. H2 compares G to
R (Trigger-Only) with a bounded-mean upper limit for long-batch tracking.
The P1 primary sign IUT uses independent executions, with optional fixed
fault proportions. The P0 allocation test targets the global sharp null.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np
from scipy.special import ndtr
from scipy.stats import beta, binom

from .blind_proxy import BlindChamberProxy
from .controllers import (
    BENCHMARKS, forced_crossover, forced_workload, optimize_period, validate_batch_sizes,
)
from .protocol import (
    ALLOWED_BATCH_SIZES, ARMS, ARM_LABELS, BATCH_SIZES, DEFAULT_BATCH_HALVES, FAULT_PRIOR,
    P1_B255, PRICES, STATES, SessionPlan, Streams, Task, session_plans, transition_matrix,
)
from .simulator import LightTunnel, Pilot, transmission


# Pre-pilot engineering tolerances in normalized per-delivery units.
DELTA_NI = 0.03
NI_MARGINS = (DELTA_NI, .05)
NI_METHOD = "Maurer–Pontil empirical Bernstein, one-sided 95%, support [-1, 1]"
CACHE_MARGIN = 0.03       # Historical P0, C minus G.
STATIONARY_MARGIN = 0.02  # Concealed P1, G minus C.
LOCKED_DRAWS = 10_000
FAST_DRAWS = 400
ENDPOINTS = ("P", "C", "F", "R", "short_tau", "long_tracking_NI")
G, P, C, F, R = (ARMS.index(arm) for arm in "GPCFR")
_LEGACY_BOOT_SECONDS = 2.


def calibration_fingerprint(pilot: Pilot) -> str:
    """Identify the fitted optics, observation unit and calibrated billing inputs."""
    diagnostics = pilot.diagnostics
    if pilot.model.probe_angle_deg == P1_B255.probe_angle_deg:
        # Bind the executed normalization, complete source including paired
        # observations, and the derived settings that actually drive replay.
        from .p1_planning import QualificationRecord, _check_versioned_qualification, fingerprint
        qualification = _check_versioned_qualification(pilot)
        return fingerprint(dict(qualification_version=QualificationRecord.VERSION,
                                qualification=asdict(qualification) if qualification else None,
                                model=asdict(pilot.model), reference=asdict(pilot.reference),
                                diagnostics=diagnostics))

    # Do not change the historical 35/45-degree commitment payload.
    profile = diagnostics.get("hardware_profile", {})
    contract = diagnostics.get("operating_contract", {})
    fields = ("k_ext", "alpha_hw", "d_match", "d_max", "sigma", "sigma_b", "motion", "s0",
              "one_sided", "two_sided", "primitive", "probe_angle_deg")
    calibration = {key: getattr(pilot.model, key) for key in fields}
    # Imported fits retain a synthetic model sigma. LightTunnel draws frames
    # from the full hardware profile, including the signed center residual.
    if profile:
        calibration["hardware_profile"] = profile
    if "sigma_eff" in diagnostics:
        calibration["effective_cv"] = diagnostics["sigma_eff"]
    # Some observation settings, such as the settling wait, exist only in
    # the acquisition contract. Keep unrelated run metadata out of the hash.
    for key in ("single_frame_cv", "effective_cv", "lag1_rho", "discard_frames_per_change",
                "settling_wait_ms", "residual_center_error_deg", "calibrated_center_deg", "cadence_seconds"):
        if key in diagnostics or key in contract:
            calibration[key] = diagnostics.get(key, contract.get(key))
    calibration.update(
        boot_seconds=diagnostics.get("boot_seconds", _LEGACY_BOOT_SECONDS),
        frames_per_observation=diagnostics.get("frames_per_observation", profile.get("averaging_m", 1)),
        qualified_reference=diagnostics.get("qualified_reference", "ir_3_fixed"),
        evaluator_overhead_s=pilot.evaluator_overhead_s,
        request_overhead_s=diagnostics.get("request_overhead_s", 0.),
    )
    payload = json.dumps(calibration, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _matrix(values, width, *, rows=None):
    x = np.asarray(values, dtype=float)
    if (x.ndim != 2 or x.shape[1] != width or len(x) < 2
            or (rows is not None and len(x) != rows) or not np.isfinite(x).all()):
        raise ValueError(f"Expected finite paired blocks with {width} columns")
    return x


def _contrasts(j, short_tau, long_loss):
    j = _matrix(j, 5)
    tau = _matrix(short_tau, 5, rows=len(j))
    loss = _matrix(long_loss, 5, rows=len(j))
    difference = loss[:, G] - loss[:, R]
    if np.any(np.abs(difference) > 1):
        raise ValueError("Paired tracking differences must lie in [-1, 1]")
    return np.column_stack((j[:, [P, C, F, R]] - j[:, [G]],
                            tau[:, R] - tau[:, G], difference))


def empirical_bernstein_ucb(differences, alpha=.05):
    """Maurer–Pontil (2009), Theorem 4 applied to (X+1)/2, then rescaled.

    The last axis contains independent paired session differences G minus R.
    Use unbiased sample variance and the known range 2 even for all ties.
    """
    x = np.asarray(differences, dtype=float)
    if (x.ndim == 0 or x.shape[-1] < 2 or not 0 < alpha < 1
            or not np.all(np.abs(x) <= 1)):
        raise ValueError("Need at least two paired differences in [-1, 1] and 0 < alpha < 1")
    n, log_term = x.shape[-1], np.log(2. / alpha)
    return (x.mean(axis=-1) + np.sqrt(2 * x.var(axis=-1, ddof=1) * log_term / n)
            + 7 * 2. * log_term / (3 * (n - 1)))


def exact_tail_risk_safety(differences, *, epsilon=.10, p0=.10, alpha=.05):
    """Test Pr(G − R > epsilon) < p0 with one Bernoulli outcome per session.

    Exact operating characteristics assume independent, equal-risk sessions.
    This frequency claim is distinct from bounded mean noninferiority.
    """
    x = np.asarray(differences, dtype=float)
    if (x.ndim != 1 or not x.size or not np.all(np.abs(x) <= 1)
            or not 0 <= epsilon <= 1 or not 0 < p0 < 1 or not 0 < alpha < 1):
        raise ValueError("Invalid session differences, harm threshold or probability")
    n = len(x)
    events = int(np.sum(x > epsilon))
    p_value = float(binom.cdf(events, n, p0))
    upper = float(beta.ppf(1 - alpha, events + 1, n - events)) if events < n else 1.
    cutoff = int(binom.ppf(alpha, n, p0)) - 1
    size, power_01, power_025 = binom.cdf(cutoff, n, [p0, .01, .025])
    return {"n": n, "epsilon": epsilon, "p0": p0, "alpha": alpha, "harm_events": events,
            "harm_rate": events / n, "p_value": p_value, "ucb": upper,
            **({"ucb95": upper} if alpha == .05 else {}),
            "passed": p_value < alpha, "max_passing_events": cutoff, "size": float(size),
            "power_at_0.01": float(power_01), "power_at_0.025": float(power_025)}


def _pivots(samples, rng, draws):
    """Compute t* for [trial, block, endpoint] batches via count matrices.

    Independent integer resamples for every trial avoid correlating Monte
    Carlo replicates. Multiplication by counts reproduces resampling entire
    rows with replacement, without a four-dimensional expanded data array.
    """
    if draws < 20:
        raise ValueError("At least 20 bootstrap replicates are required")
    trials, n, _ = samples.shape
    idx = rng.integers(n, size=(trials * draws, n), dtype=np.int32)
    idx += (np.arange(trials * draws, dtype=np.int32) * n)[:, None]
    counts = np.bincount(idx.ravel(), minlength=idx.size).reshape(trials, draws, n)
    weights = counts / n

    # Constant empirical laws have point intervals. Exact zero ties never
    # reject. Center before forming second moments to avoid cancellation.
    constant = np.ptp(samples, axis=1) == 0
    center = np.where(constant, samples[:, 0], samples.mean(axis=1))
    z = samples - center[:, None]
    scale = np.sqrt((z * z).mean(axis=1))
    se = scale / np.sqrt(n - 1)
    z /= np.where(constant, 1.0, scale)[:, None]
    means = weights @ z
    variance = weights @ (z * z) - means * means
    # A resample supported on just one value has zero SE. Use a signed
    # limiting pivot (sqrt machine epsilon floor in standardized units).
    np.maximum(variance, np.finfo(float).eps, out=variance)
    means *= np.sqrt(n - 1) / np.sqrt(variance)
    return center, se, means


def studentized_bootstrap(contrasts, rng, draws=LOCKED_DRAWS):
    """One interval per column, with common whole-session resamples."""
    x = np.asarray(contrasts, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[1]:
        raise ValueError("Supply a vector or matrix of paired contrasts")
    center, se, t_star = _pivots(_matrix(x, x.shape[1])[None], rng, draws)
    low = np.quantile(t_star, .05, axis=1, method="lower")
    high = np.quantile(t_star, .95, axis=1, method="higher")
    tail = np.count_nonzero(t_star * se[:, None] >= center[:, None], axis=1)
    return [
        dict(mean=float(m), se=float(s), lcb95=float(lo), ucb95=float(hi),
             p_positive=float((hits + 1) / (draws + 1)))
        for m, s, lo, hi, hits in zip(center[0], se[0], (center - high * se)[0],
                                      (center - low * se)[0], tail[0])
    ]


def williams_randomization(j, assignments, rng, draws=LOCKED_DRAWS):
    """Reassign labels and whole rows independently in each Williams cycle.

    Fix measured period outcomes under the global sharp null. Independent
    per-session sign flips would not reproduce the actual allocation law.
    """
    j = _matrix(j, 5)
    labels = np.asarray(assignments)
    if labels.shape != j.shape or len(j) % 10 or not np.isin(labels, ARMS).all():
        raise ValueError("Expected complete Williams cycles of five arm labels")
    order = (labels[..., None] == np.asarray(ARMS)).argmax(axis=-1)
    period = np.take_along_axis(j, order, axis=1)
    sums = np.zeros((draws, 5))
    for start in range(0, len(j), 10):
        template = order[start:start + 10]
        pairs = np.bincount((5 * template[:, :-1] + template[:, 1:]).ravel(),
                            minlength=25).reshape(5, 5)
        if (not np.all(np.sort(template, axis=1) == np.arange(5))
                or not np.all(np.sort(template, axis=0) == np.repeat(np.arange(5), 2)[:, None])
                or not np.array_equal(pairs, 2 * (1 - np.eye(5)))):
            raise ValueError("Unbalanced Williams allocation")
        rows = rng.permuted(np.broadcast_to(np.arange(10), (draws, 10)), axis=1)
        arms = rng.permuted(np.broadcast_to(np.arange(5), (draws, 5)), axis=1)
        new_order = arms[np.arange(draws)[:, None, None], template[rows]]
        by_arm = np.take_along_axis(period[None, start:start + 10],
                                    np.argsort(new_order, axis=2), axis=2)
        sums += by_arm.sum(axis=1)
    observed = (j[:, [P, C, F]] - j[:, [G]]).sum(axis=0)
    null = sums[:, [P, C, F]] - sums[:, [G]]
    # Include ties despite roundoff from accumulation in a different order.
    tolerance = 16 * np.finfo(float).eps * np.abs(j).sum()
    tails = (1 + (null >= observed - tolerance).sum(axis=0)) / (draws + 1)
    hits = (null.min(axis=1) >= observed.min() - tolerance).sum()
    return {"null": "global sharp null", "draws": draws,
            "p_min_contrast": float((1 + hits) / (draws + 1)),
            "component_tails": dict(zip("PCF", tails.tolist()))}


def _long_batch(batch_sizes, long_k):
    # The forced grid and the changing-session workload can have different maxima.
    grid = validate_batch_sizes(batch_sizes)
    if long_k is None:
        return max(grid)
    if type(long_k) is not int or long_k not in ALLOWED_BATCH_SIZES or long_k == 1:
        raise ValueError("Expected a supported long batch larger than one")
    return long_k


def analyze_trial(j, short_tau, long_loss, assignments, stationary_j, rng,
                  draws=LOCKED_DRAWS, *, batch_sizes=BATCH_SIZES, long_k=None,
                  stationary_margin=None):
    """Keep the P0 C−G comparison by default. P1 supplies a G−C margin."""
    contrasts = _contrasts(j, short_tau, long_loss)
    differences = contrasts[:, -1]
    tracking = {"method": NI_METHOD, "mean": float(differences.mean()),
                "se": float(differences.std(ddof=1) / np.sqrt(len(differences))),
                "ucb95": float(empirical_bernstein_ucb(differences))}
    # Each row is already the within-session mean over both long batches.
    k = _long_batch(batch_sizes, long_k)
    if k != max(BATCH_SIZES):
        tracking["long_k"] = k
    results = studentized_bootstrap(contrasts[:, :-1], rng, draws)
    p_iut = max(r["p_positive"] for r in results[:3])
    lcb = min(r["lcb95"] for r in results[:3])
    h1 = p_iut < .05 and lcb > 0
    overall, tau = results[3:]
    conditions = (overall["lcb95"] > 0 and tau["lcb95"] > 0
                  and tracking["ucb95"] < DELTA_NI)
    stationary = _matrix(stationary_j, 5, rows=10)
    if stationary_margin is None:
        stationary_margin = CACHE_MARGIN
        comparison = stationary[:, C] - stationary[:, G]
    else:
        comparison = stationary[:, G] - stationary[:, C]
    cache, = studentized_bootstrap(comparison, rng, draws)
    return {
        "bootstrap_draws": draws,
        "H1": {"passed": h1, "p_iut": p_iut, "lcb95": lcb,
               "components": dict(zip("PCF", results[:3]))},
        "H2": {"passed": h1 and conditions, "conditions_met": conditions, "arm": ARM_LABELS["R"],
               "exploratory": not h1, "overall": overall, "short_tau": tau,
               "long_loss": tracking, "delta_ni": DELTA_NI},
        "H3a": {"passed": cache["ucb95"] < stationary_margin,
                "margin": stationary_margin, **cache},
        "randomization": williams_randomization(j, assignments, rng, draws),
    }


def analyze_crossover(values, rng, draws=LOCKED_DRAWS, *, batch_sizes=BATCH_SIZES):
    """Forced defer minus probe, paired over the grid and common histories."""
    grid = validate_batch_sizes(batch_sizes)
    x = _matrix(values, len(grid))
    intervals = studentized_bootstrap(np.column_stack((x, x[:, -1] - x[:, 0])), rng, draws)
    *by_k, interaction = intervals
    return {"bootstrap_draws": draws,
            "passed": by_k[0]["ucb95"] < 0 < by_k[-1]["lcb95"] and interaction["mean"] > 0,
            "by_k": dict(zip(map(str, grid), by_k, strict=True)),
            "interaction": interaction}


def _rate(event):
    """Exact one-sided binomial limits for Monte Carlo uncertainty."""
    return binomial_summary(int(np.count_nonzero(event)), len(event))


def binomial_summary(hits, n):
    """One-sided Clopper-Pearson bounds shared by the simulator and evidence validator."""
    return {"rate": hits / n, "hits": hits, "replicates": n,
            "lcb95": float(beta.ppf(.05, hits, n - hits + 1)) if hits else 0.0,
            "ucb95": float(beta.ppf(.95, hits + 1, n - hits)) if hits < n else 1.0}


def versioned_binomial_gates(joint, worst_hits, n):
    """Require agreement of one-sided confidence limits and direct binomial tests."""
    from .p1_planning import MAX_PRODUCTION_REPLICATES

    if (type(n) is not int or not 1 <= n <= MAX_PRODUCTION_REPLICATES
            or any(type(k) is not int or not 0 <= k <= n for k in (joint, worst_hits))):
        raise ValueError("Invalid production trial counts")
    lower = binomial_summary(joint, n)["lcb95"]
    upper = binomial_summary(worst_hits, n)["ucb95"]
    power_tail = float(binom.sf(joint - 1, n, .80))
    size_tail = float(binom.cdf(worst_hits, n, .055))
    if (not all(0 <= v <= 1 for v in (lower, upper, power_tail, size_tail))
            or (lower >= .80) != (power_tail <= .05)
            or (upper <= .055) != (size_tail <= .05)):
        raise ValueError("Unreliable binomial gate")
    return lower, upper <= .055 and 200 * worst_hits <= 11 * n


def _lower_bounds(samples, rng, draws):
    # At B divisible by 20 the strictly positive lower bound also implies
    # (1 + upper-tail hits)/(1+B) < .05. Avoid a full sort in the outer sweep.
    center, se, t_star = _pivots(samples, rng, draws)
    index = draws - draws // 20
    t_star.partition(index, axis=1)
    return center - t_star[:, index] * se, se


def _tracking_null(difference):
    """Center the planning law at delta, shrinking only to preserve support."""
    z = difference - difference.mean()
    scale = max(1., z.max() / (1 - DELTA_NI), -z.min() / (1 + DELTA_NI))
    return np.clip(DELTA_NI + z / scale, -1., 1.)


def _sweep(n, rng, replicates, pool=None, *, whole_cycles=False):
    """Positive limits favor G. Bootstrap only the superiority endpoints.

    Evaluate the same analytical tracking bound on each trial and on its
    support-preserving null counterpart.
    """
    if replicates < 1 or n < 2:
        raise ValueError("Use positive replicates and at least two blocks")
    bounds = np.empty((replicates, len(ENDPOINTS)))
    null_ni = np.empty(replicates)
    if pool is not None:
        null_pool = _tracking_null(pool[:, -1])
        null_scale = null_pool.std() if np.ptp(null_pool) else 1.
    else:
        null_scale = .4 / np.sqrt(12)  # SD of the uniform tracking benchmark.
    if whole_cycles and (n % 10 or len(pool) % 10):
        raise ValueError("Resampling Williams cycles requires complete groups of ten")
    batch = min(64, max(1, 10_000 // n))
    validation_n = min(64 if replicates >= 1_000 else 4, replicates, batch)
    for start in range(0, replicates, batch):
        m = min(batch, replicates - start)
        rows = slice(start, start + m)
        if pool is None:
            # Keep Gaussian superiority contrasts. Transform the sixth normal
            # variate to bounded uniform tracking differences centered at delta.
            samples = (rng.standard_normal((m, n, 1))
                       + rng.standard_normal((m, n, len(ENDPOINTS)))) / np.sqrt(2)
            samples[:, :, -1] = DELTA_NI + .4 * (ndtr(samples[:, :, -1]) - .5)
            null_x = samples[:, :, -1]
        else:
            if whole_cycles:
                cycles = rng.integers(len(pool) // 10, size=(m, n // 10, 1))
                indices = (10 * cycles + np.arange(10)).reshape(m, n)
            else:
                indices = rng.integers(len(pool), size=(m, n))
            samples = pool[indices]
            null_x = null_pool[indices]
        bounds[rows, -1] = DELTA_NI - empirical_bernstein_ucb(samples[:, :, -1])
        null_ni[rows] = DELTA_NI - empirical_bernstein_ucb(null_x)
        superiority = samples[:, :, :-1]
        bounds[rows, :-1], se = _lower_bounds(superiority, rng, FAST_DRAWS)
        if start == 0:
            # Check matched outer samples under fresh, full inner draws.
            # Small batches bound temporary memory, including the index bank.
            chunk = max(1, min(4, 250 // n))
            locked = np.concatenate([
                _lower_bounds(superiority[i:i + chunk], rng, LOCKED_DRAWS)[0]
                for i in range(0, validation_n, chunk)
            ])
            fast = bounds[:validation_n, :-1]
            gap = np.abs(fast - locked) / np.where(se[:validation_n] == 0, 1.0, se[:validation_n])
            validation = {
                "endpoints": ENDPOINTS[:-1],
                "trials": validation_n, "fast_draws": FAST_DRAWS, "locked_draws": LOCKED_DRAWS,
                "endpoint_agreement": float(((fast > 0) == (locked > 0)).mean()),
                "joint_agreement": float(((fast.min(axis=1) > 0)
                                          == (locked.min(axis=1) > 0)).mean()),
                "median_absolute_bound_gap_in_se": float(np.median(gap)),
            }
    return bounds, null_ni / null_scale, validation


def estimate_power(j, short_tau, long_loss, rng, replicates=10_000, *, sample_size=None,
                   whole_cycles=False):
    """Conditional planning power under the empirical closed-loop block law.

    The binomial limits quantify simulation noise conditional on this finite
    pool. They do not include uncertainty in the fitted physical model.
    """
    pool = _contrasts(j, short_tau, long_loss)
    n = len(pool) if sample_size is None else sample_size
    bounds, null_ni, validation = _sweep(n, rng, replicates, pool, whole_cycles=whole_cycles)
    joint = _rate(bounds.min(axis=1) > 0)
    # Center the actual scenario's correlated, potentially skewed contrasts
    # at the null boundaries. Constant columns need no scale transformation.
    superiority = pool[:, :-1]
    constant = np.ptp(superiority, axis=0) == 0
    location = np.where(constant, superiority[0], superiority.mean(axis=0))
    spread = np.where(constant, 1., superiority.std(axis=0))
    difference = pool[:, -1]
    null = np.column_stack(((bounds[:, :-1] - location) / spread, null_ni))
    sensitivity = {}
    for margin in NI_MARGINS:
        tracking = bounds[:, -1] > DELTA_NI - margin
        h2 = tracking & (bounds[:, 3:5].min(axis=1) > 0)
        sensitivity[str(margin)] = {
            "delta_ni": margin, "primary": margin == DELTA_NI,
            "long_tracking_NI": _rate(tracking), "H2_conditions": _rate(h2),
            "joint": _rate(h2 & (bounds[:, :3].min(axis=1) > 0)),
        }
    # Large discordances can be absent in an entire resampled trial.
    # This diagnostic does not enter the NI test or alter the margin.
    rare = difference > .10
    group_size = 10 if whole_cycles else 1
    rare_units = rare.reshape(-1, group_size).any(axis=1)
    return {
        "replicates": replicates, "blocks": n, "pool_size": len(pool), "inner_draws": FAST_DRAWS,
        "model": "empirical paired closed-loop blocks, conditional on the simulated pool",
        "resampling_unit": "Williams cycle" if whole_cycles else "session",
        "ni_method": NI_METHOD, "ni_sensitivity": sensitivity,
        "h1_power": float((bounds[:, :3].min(axis=1) > 0).mean()),
        "joint_power": joint["rate"], "lcb95": joint["lcb95"], "ucb95": joint["ucb95"],
        "power_gate": joint["lcb95"] >= .80, "validation": validation,
        "component_power": dict(zip(ENDPOINTS, (bounds > 0).mean(axis=0).tolist())),
        "empirical_null": _null_rates(null),
        "long_tracking_tail": {
            "mean_difference": float(difference.mean()),
            "sd_difference": float(difference.std(ddof=1)),
            "blocks_above_0.10": int(rare.sum()),
            "probability_none_in_trial": float((1. - rare_units.mean()) ** (n // group_size)),
        },
    }


def sparse_spike_null(n, rng, replicates=10_000):
    """A two-point law with 97.5% zeros and 2.5% +0.25 before centering."""
    p, height = .025, .25
    spikes = rng.random((replicates, n)) < p
    x = DELTA_NI + height * (spikes - p)
    rejected = empirical_bernstein_ucb(x) < DELTA_NI
    absent = ~spikes.any(axis=1)
    return {"blocks": n, "delta_ni": DELTA_NI, "spike_probability": p, "height": height,
            "spike_free_trials": int(absent.sum()),
            "spike_free_rejections": int((absent & rejected).sum()),
            **_rate(rejected)}


def calibrate_type_i(n, rng, replicates=10_000):
    """Simulate global, least-favorable, and harmful configurations.

    Translation leaves residuals and bootstrap pivots unchanged. Reusing
    draws across configurations gives exact common-random-number comparisons.
    H1 errors count even if downstream H2 also fails. With H1 true, a false
    H2 confirmation must pass the fixed sequence, including noninferiority.
    """
    bounds, bounds_ni, validation = _sweep(n, rng, replicates)
    bounds[:, -1] = bounds_ni
    return {
        "replicates": replicates, "blocks": n, "inner_draws": FAST_DRAWS,
        "model": "Five Gaussian contrasts, unit SD, correlation 0.5. Uniform tracking on delta ± .2.",
        "validation": validation, "sparse_spike_null": sparse_spike_null(n, rng, replicates),
        **_null_rates(bounds),
    }


def _null_rates(bounds):
    """Compare standardized lower limits to boundary and shifted nulls."""
    global_null = _rate(bounds[:, :3].min(axis=1) > 0)
    global_null["joint_rate"] = float((bounds.min(axis=1) > 0).mean())
    least_favorable = {}
    for i, name in enumerate(ENDPOINTS):
        shifts = np.ones(len(ENDPOINTS))
        shifts[i] = 0.0
        shifted = bounds + shifts
        required = shifted[:, :3] if i < 3 else shifted
        least_favorable[name] = _rate(required.min(axis=1) > 0)
    harmful = _rate((bounds[:, :3] + [-.2, 1., 1.]).min(axis=1) > 0)
    rates = {k: v["rate"] for k, v in least_favorable.items()}
    # A failed upstream test must never mask a miscalibrated tracking test.
    ni = _rate(bounds[:, -1] > 0)
    rates.update(global_null=global_null["rate"], harmful_P=harmful["rate"],
                 long_tracking_NI=ni["rate"])
    worst = max(rates.values())
    return {
        "global_null": global_null, "least_favorable": least_favorable, "long_tracking_NI": ni,
        "harmful_P": harmful, "max_type_i": worst, "type_i_gate": worst <= .055,
        "worst_case": max(rates, key=rates.get),
        "one_sided_coverage": dict(zip(ENDPOINTS, (bounds <= 0).mean(axis=0).tolist())),
        "near_tie_joint_power_dz_0.2": _rate(bounds.min(axis=1) > -.2),
    }

STRESSES = ("nominal", "doubled_noise_drift", "slow_tail_timing",
            "misspecified_prior", "exogenous_5pct_failure")
_WRONG_PRIOR = (0., .1, .1, .8)
COORDINATES = ("tracking_loss", "operational_seconds", "diagnostic_seconds", "billed_seconds")


def analytical_crossover(model, batch_sizes=BATCH_SIZES, total_deliveries=16):
    """Peak-target prediction, prior to any policy evaluation.

    For symmetric A and d near 45 degrees the optimal common action is
    aligned. Even a perfect diagnostic has a residual at the domain edge.
    Ignore downstream learning, probe error and differential service travel
    here. The independent forced trial directly challenges this prediction.
    """
    grid = validate_batch_sizes(batch_sizes)
    if type(total_deliveries) is not int or total_deliveries <= max(grid):
        raise ValueError("Each path must fit the aligned check and largest batch")
    residual_angle = max(0., model.d_match - (90 - model.d_max))
    # The angular fault is imposed in motor steps on the Run-2 apparatus.
    common = float(.5 * (1. - transmission(model.d_match, model.k_ext)))
    informed = .5 * (1 - transmission(residual_angle, model.k_ext))
    benefit = float(common - informed)
    cost = model.gamma * model.probe_seconds
    return {"K_star": cost / benefit, "common_loss": common, "informed_loss": float(informed),
            "loss_saved_per_delivery": benefit, "priced_probe": cost,
            "predicted_A": {str(k): (k * benefit - cost) / total_deliveries for k in grid}}


def _episode(pilot, slot, session, arm, period, kernel, stress, periodic, *,
             long_k, gate_initial_step, audit, request_overhead_s=0., evaluator_overhead_s=None):
    env = LightTunnel(pilot, session, slot.noise[period], stress, period,
                      request_overhead_s=request_overhead_s, evaluator_overhead_s=evaluator_overhead_s)
    proxy = BlindChamberProxy(env, pilot, slot.tasks, slot.states)
    # Only this declared negative stress supplies a wrong design law.
    if stress == "misspecified_prior":
        prior = _WRONG_PRIOR
        if not np.array_equal(kernel, np.eye(4)):
            kernel = transition_matrix(onset=.20, refresh=.15, recovery=.02)
    else:
        prior = FAULT_PRIOR
    ep = proxy.run(arm, kernel, slot.policy_seed, *periodic, prior=prior,
                   long_k=long_k, gate_initial_step=gate_initial_step)
    if not ep.failures.verified_outages:
        if len(ep.losses) != sum(task.k for task in slot.tasks):
            raise RuntimeError("Incomplete scored workload")
        if audit is not None:
            audit(ep, slot.states)
    return ep


def train_periodic(pilot, seed, n=40, *, batch_halves=DEFAULT_BATCH_HALVES,
                   balance_second_half=None, batch_sizes=BATCH_SIZES, long_k=None,
                   gate_initial_step=False, audit=None):
    """Optimize the periodic schedule on independent sessions of the same design."""
    kernel = transition_matrix()
    training = session_plans(Streams.from_seed(seed), n, kernel, batch_halves,
                             balance_second_half=balance_second_half)
    long_k = _long_batch(batch_sizes, long_k)
    scores = {}

    def evaluate(period, phase):
        episodes = [_episode(pilot, s, s.session_seed, "F", s.allocation.index("F"),
                             kernel, "nominal", (period, phase), long_k=long_k,
                             gate_initial_step=gate_initial_step, audit=audit) for s in training]
        score = float(np.mean([ep.score(pilot.model.gamma) for ep in episodes]))
        scores[f"{period}/{phase}"] = score
        return score

    periodic = optimize_period(evaluate)
    return periodic, {"training_blocks": n, "period": periodic[0], "phase": periodic[1],
                      "training_mean_J_by_period_phase": scores}


@dataclass(frozen=True, slots=True)
class ForcedPlan:
    state: str
    session: int
    noise: int
    policy: int
    order: int


def forced_plans(streams, n):
    """The intervention order and all hidden draws are fixed before execution."""
    return tuple(ForcedPlan(
        str(streams.fault.choice(STATES, p=FAULT_PRIOR)),
        *streams.environment.integers(2**63, size=2).tolist(),
        int(streams.controller.integers(2**63)), int(streams.order.integers(2**63)),
    ) for _ in range(n))


def stratified_forced_plans(streams, n_blocks):
    """Fix fault counts, shuffle calendar order and preassign path-order seeds."""
    if type(n_blocks) is not int or n_blocks <= 0 or n_blocks % 4:
        raise ValueError("Use a positive multiple of four forced blocks")
    counts = [n_blocks // 4, n_blocks // 4, n_blocks // 2]
    faults = streams.fault.permutation(np.repeat(STATES[1:], counts))
    return tuple(ForcedPlan(
        str(state), *streams.environment.integers(2**63, size=2).tolist(),
        int(streams.controller.integers(2**63)), int(streams.order.integers(2**63)),
    ) for state in faults)


def _forced_start(pilot, slot, stress, boot):
    """Share one startup and a deterministic reserve queue across all paths."""
    if not stress.startswith("exogenous"):
        return slot.session, 0, 0.
    # Derive reserves without changing any legacy manifest or RNG stream.
    reserves = np.random.default_rng([slot.session, 1]).integers(2**63, size=6).tolist()
    failed_time = 0.
    for failures, session in enumerate((slot.session, *reserves)):
        env = LightTunnel(pilot, session, slot.noise, stress)
        if not env.outage:
            return session, failures, failed_time
        failed_time += boot + env.reset_seconds
    raise RuntimeError("Forced replacements exhausted, analysis stopped")


def run_forced(pilot: Pilot, plans, rng, draws=LOCKED_DRAWS, *, batch_sizes=BATCH_SIZES,
               total_forced_deliveries=16, gate_initial_step=False, stress="nominal", audit=None,
               execution_mode="common_noise_mechanism", salt=20261219, stratified=False, guard=None,
               request_overhead_s: float = 0., evaluator_overhead_s: float | None = None):
    """Pair the assigned aligned check and persistent fault across randomized paths.

    P0 clones the realized check. P1 preserves the day and policy but gives
    each execution its own period, private timing and measurement innovations.
    """
    if execution_mode not in ("common_noise_mechanism", "independent_execution_power"):
        raise ValueError("Unknown forced execution mode")
    if guard is not None and not stratified:
        raise ValueError("Only a stratified P1 trial can use a frozen design guard")
    independent = execution_mode == "independent_execution_power"
    grid = validate_batch_sizes(batch_sizes)
    workloads = {k: forced_workload(k, total_forced_deliveries) for k in grid}
    prior = _WRONG_PRIOR if stress == "misspecified_prior" else FAULT_PRIOR
    boot = pilot.diagnostics.get("boot_seconds", _LEGACY_BOOT_SECONDS)
    outages = failed_prefixes = failed_deliveries = 0
    effects, bills, requests, faults = [], [], [], []
    failed_paths = 0
    for slot in plans:
        prefixes, costs = [], []
        faults.append(slot.state)
        submissions = 0
        session, failures, failed_time = _forced_start(pilot, slot, stress, boot)
        outages += failures

        def execute(k, arm):
            nonlocal failed_deliveries, submissions
            pos = len(costs) if independent else 0
            noise = (int(np.random.default_rng([slot.noise, pos, salt]).integers(2**63))
                     if independent else slot.noise)
            env = LightTunnel(pilot, session, noise, stress, pos,
                              request_overhead_s=request_overhead_s,
                              evaluator_overhead_s=evaluator_overhead_s)
            tasks = workloads[k]
            states = (slot.state,) * len(tasks)
            proxy = BlindChamberProxy(env, pilot, tasks, states)
            episode = proxy.run(arm, np.eye(4), slot.policy, prior=prior,
                                long_k=max(grid), gate_initial_step=gate_initial_step)
            # Retirement is local to a path. Retain every assigned fallback loss.
            eligible = episode.eligible[0]
            prefix = episode.history[0]
            prefixes.append((prefix, eligible))
            costs.append(episode.time.billed.seconds)
            submissions += billing_counts((episode,))[0]
            if (prefix.task != Task(1) or prefix.commands != (0.,)
                    or prefix.diagnostic or len(prefix.vis_3) != 1
                    or len(episode.losses) != total_forced_deliveries
                    or episode.history[1].task != tasks[0]
                    or bool(episode.history[1].diagnostic) != (eligible and arm == "ProbeNow")):
                raise RuntimeError("Invalid forced intervention")
            failed_deliveries += episode.failures.failed_deliveries
            if audit is not None:
                audit(episode, (slot.state, *states))
            return episode.score(pilot.model.gamma)

        effects.append(forced_crossover(execute, np.random.default_rng(slot.order), grid))
        if not independent and len(set(prefixes)) != 1:
            raise RuntimeError("Unequal public prehistories in forced contrast")
        failed = sum(not eligible for _, eligible in prefixes)
        failed_prefixes += int(failed > 0)
        failed_paths += failed
        bills.append(boot + failed_time + sum(costs))
        requests.append(submissions)
    inference = (analyze_stratified_crossover(effects, faults, rng, draws, batch_sizes=grid, guard=guard)
                 if stratified else analyze_crossover(effects, rng, draws, batch_sizes=grid))
    source = {"calibration_fingerprint": calibration_fingerprint(pilot), "stress": stress}
    if guard is not None:
        inference["unguarded"].update(source)
    result = {**inference, **source, "blocks": len(plans),
              "deliveries_per_path": total_forced_deliveries, "billed_seconds": bills,
              "paired_A": np.asarray(effects).tolist()}
    if independent or stratified:
        result.update(execution_mode=execution_mode, states=faults, requests=requests,
                      probe_angle_deg=pilot.model.probe_angle_deg,
                      failed_prefix_paths=failed_paths)
    if stress != "nominal" or gate_initial_step or independent or stratified:
        result.update(verified_outages=outages, failed_prefix_blocks=failed_prefixes,
                      failed_deliveries=failed_deliveries)
    return result


@dataclass
class Block:
    assignment: tuple[str, ...]
    outcomes: dict
    attempts: int
    outage_seconds: float
    boot_seconds: float = _LEGACY_BOOT_SECONDS

    def bill(self):
        # Benchmarks outside the randomized allocation are simulation only.
        return (self.boot_seconds + self.outage_seconds
                + sum(self.outcomes[a].time.billed.seconds for a in ARMS if a in self.assignment))


def run_block(pilot: Pilot, slot: SessionPlan, kernel, stress, periodic, *, benchmarks=False,
              batch_sizes=BATCH_SIZES, long_k=None, gate_initial_step=False, audit=None,
              request_overhead_s: float = 0., evaluator_overhead_s: float | None = None):
    """Preserve randomized slot, fault trajectory and workload on replacement."""
    failed_time = 0.
    long_k = _long_batch(batch_sizes, long_k)
    order = slot.allocation + (BENCHMARKS if benchmarks else ())
    for attempt, session in enumerate((slot.session_seed, *slot.reserve_queue), 1):
        outcomes = {}
        for period, arm in enumerate(order):
            ep = _episode(pilot, slot, session, arm, period, kernel, stress, periodic,
                          long_k=long_k, gate_initial_step=gate_initial_step, audit=audit,
                          request_overhead_s=request_overhead_s, evaluator_overhead_s=evaluator_overhead_s)
            if ep.failures.verified_outages:
                # Infrastructure disconnect detected on startup, before a policy acts.
                # Budget a full cold boot per failed attempt when measured.
                failed_time += ep.time.billed.seconds + pilot.diagnostics.get("boot_seconds", 12.)
                break
            outcomes[arm] = ep
        else:
            return Block(slot.allocation, outcomes, attempt, failed_time,
                         pilot.diagnostics.get("boot_seconds", _LEGACY_BOOT_SECONDS))
    raise RuntimeError("Prescheduled replacements exhausted, analysis stopped")


def billing_counts(episodes):
    """Count submissions (service batches and probes) and scored deliveries."""
    requests = deliveries = 0
    for ep in episodes:
        requests += len(ep.history) + sum(bool(row.diagnostic) for row in ep.history)
        deliveries += len(ep.losses)
    return requests, deliveries


def stationary_control_study(pilot, stationary_slots, rng, *, long_k=10,
                             stationary_margin=STATIONARY_MARGIN, draws=LOCKED_DRAWS):
    """Conceal constant fault schedules behind the usual deployment prior.

    H3a uses actual randomized positions. For H3b replay all three policies
    at G's position with the same initial measurement and acquisition cost.
    The common-noise ablation is mechanistic, outside the primary IUT.
    """
    if len(stationary_slots) < 2 or not 0 < stationary_margin < 1:
        raise ValueError("Require stationary slots and a positive stationary margin")
    kernel = transition_matrix()
    deployment = {"G": [], "C": []}
    matched = {"G": [], "C": [], "G_no_renewal": []}
    bills = []
    for slot in stationary_slots:
        if len(set(slot.states)) != 1:
            raise ValueError("Expected a stationary physical schedule")

        def run(arm, position, gate):
            return _episode(pilot, slot, slot.session_seed, arm, position, kernel,
                            "nominal", (4, 0), long_k=long_k, gate_initial_step=gate, audit=None)

        for arm, episodes in deployment.items():
            episodes.append(run(arm, slot.allocation.index(arm), True))
        for arm, episodes in matched.items():
            episodes.append(run(arm, slot.allocation.index("G"), False))
        initial = [eps[-1].history[0].diagnostic for eps in matched.values()]
        if not initial[0] or len(set(initial)) != 1:
            raise RuntimeError("Matched acquisition requires identical initial information")
        # Budget all five trajectories conservatively, including the ablations.
        paths = [eps[-1] for group in (deployment, matched) for eps in group.values()]
        seconds = pilot.diagnostics.get("boot_seconds", _LEGACY_BOOT_SECONDS)
        bills.append([seconds + sum(ep.time.billed.seconds for ep in paths), *billing_counts(paths)])

    def scores(eps):
        return np.array([ep.score(pilot.model.gamma) for ep in eps])

    def summarize(episodes):
        return {
            "initial_probes": sum(bool(ep.history[0].diagnostic) for ep in episodes),
            "post_initial_probes": sum(bool(row.diagnostic) for ep in episodes for row in ep.history[1:]),
            "post_initial_diagnostic_seconds": sum(sum(ep.diagnostic_seconds_by_request[1:])
                                                   for ep in episodes),
            "mean_tracking_loss": float(np.mean([ep.losses for ep in episodes])),
            "mean_J_op": float(scores(episodes).mean()),
        }

    diff = scores(deployment["G"]) - scores(deployment["C"])
    interval, = studentized_bootstrap(diff, rng, draws)
    arms = {arm: summarize(eps) for arm, eps in matched.items()}
    effects = {}
    for name, left, right in (("initial_gating", summarize(deployment["G"]), arms["G"]),
                              ("passive_adaptation", arms["G_no_renewal"], arms["C"]),
                              ("active_renewal", arms["G"], arms["G_no_renewal"])):
        effects[name] = {key: left[key] - right[key] for key in left}
    return {
        "sessions": len(stationary_slots), "controller_prior": kernel.tolist(),
        "H3a": {**interval, "contrast": "J_G - J_C", "margin": stationary_margin,
                "passed": interval["ucb95"] < stationary_margin,
                "arms": {arm: summarize(eps) for arm, eps in deployment.items()}},
        "H3b": {"matched_initial_information": True, "arms": arms, "effects": effects},
        "billing_seconds_requests_deliveries": bills,
    }


def _endpoints(blocks, gamma):
    def extract(f):
        return np.array([[f(block.outcomes[a]) for a in ARMS] for block in blocks])

    return (extract(lambda ep: ep.score(gamma)),
            extract(lambda ep: ep.short_seconds / sum(r.task.k == 1 for r in ep.history)),
            extract(lambda ep: np.mean(ep.long_loss)))


def _summarize(blocks, gamma):
    result = {}
    for arm in blocks[0].outcomes:
        eps = [b.outcomes[arm] for b in blocks]
        raw = np.array([ep.coordinates() for ep in eps])
        failures = Counter(reason for ep in eps for reason in ep.failures.policy_failures)
        reference = Counter(reason for ep in eps for reason in ep.failures.reference_failures)
        missing = sum(ep.failures.failed_deliveries for ep in eps)
        n = sum(len(ep.losses) for ep in eps)
        priced = {str(f): float(np.mean([ep.score(gamma * f) for ep in eps])) for f in PRICES}
        result[arm] = {
            "label": ARM_LABELS.get(arm, arm),
            **dict(zip(COORDINATES, raw.mean(axis=0).tolist())),
            "fixed_policy_J_op": priced,
            "J_diag": float(np.mean([ep.score(gamma, diagnostic_only=True) for ep in eps])),
            "deliveries": n, "policy_incidents": dict(failures), "failed_deliveries": missing,
            "reference_failures": dict(reference),
            "J_if_failed_loss_zero": priced["1.0"] - missing / n,
            "J_if_failed_loss_one": priced["1.0"],
            "alarms": sum(sum(ep.eligible) for ep in eps),
            "probes": sum(bool(r.diagnostic) for ep in eps for r in ep.history),
            "p95_loss": float(np.quantile([v for ep in eps for v in ep.losses], .95)),
        }
    return result


def _costs(bills):
    """The active experiment can spend 85% of the reserve-inclusive budget."""
    credits = int(np.ceil(np.quantile(bills, .95)))
    return {"p95_credits": credits, "p95_usd": .016 * credits,
            "p95_credits_with_reserve": int(np.ceil(credits / .85)),
            "p95_usd_with_reserve": credits * .016 / .85,
            "probability_above_250_usd_with_reserve": float((bills * .016 / .85 > 250).mean())}


def crossover_power(planning, n, seed, replicates=10_000, draws=LOCKED_DRAWS, *,
                    batch_sizes=BATCH_SIZES):
    """Resample complete paired blocks and test both signs on each trial.

    A lower bound for -A(low) is the negative of its upper bound using the
    complementary bootstrap quantile. Intermediate K remain descriptive.
    """
    grid = validate_batch_sizes(batch_sizes)
    if "by_k" in planning and set(planning["by_k"]) != set(map(str, grid)):
        raise ValueError("Planning and analysis must use the same forced grid")
    x = _matrix(planning["paired_A"], len(grid))
    signed = np.column_stack((-x[:, 0], x[:, -1]))
    bills = np.asarray(planning["billed_seconds"])
    if bills.shape != (len(x),) or not np.isfinite(bills).all() or (bills < 0).any():
        raise ValueError("Need one finite nonnegative bill per forced block")
    if n < 2 or replicates < 1 or draws < 20:
        raise ValueError("Invalid forced power design")
    rng = np.random.default_rng([seed, 4, n])
    passed = np.empty((replicates, 2), dtype=bool)
    interaction_positive = np.empty(replicates, dtype=bool)
    costs = np.empty(replicates)
    batch = min(64, max(1, 2_000_000 // (draws * n)))
    for start in range(0, replicates, batch):
        rows = slice(start, start + batch)
        index = rng.integers(len(x), size=(len(costs[rows]), n))
        costs[rows] = bills[index].sum(axis=1)
        samples = signed[index]
        passed[rows] = _lower_bounds(samples, rng, draws)[0] > 0
        interaction_positive[rows] = samples.mean(axis=1).sum(axis=1) > 0
    joint = _rate(passed.all(axis=1) & interaction_positive)
    return {"N_cross": n, "planning_blocks": len(x), "bootstrap_draws": draws,
            "calibration_fingerprint": planning.get("calibration_fingerprint"),
            "stress": planning.get("stress"),
            f"negative_K{grid[0]}": _rate(passed[:, 0]),
            f"positive_K{grid[-1]}": _rate(passed[:, 1]),
            "power": joint, "power_gate": joint["lcb95"] >= .80, "budget": _costs(costs)}


def _project_budget(changing, controls, rng, replicates, forced_bills, n_cross):
    """Resample core sessions and the independently sized forced substudy."""
    def draw(bills, n):
        return rng.choice(bills, (replicates, n)).sum(axis=1)

    total = (draw([b.bill() for b in changing], len(changing))
             + draw([b.bill() for b in controls], len(controls)))
    budget = {"core": _costs(total), "N_cross": n_cross,
              "reserve_fraction": .15, "assumed_usd_per_credit": .016}
    if n_cross is not None:
        budget["including_forced_substudy"] = _costs(total + draw(forced_bills, n_cross))
    return budget


def _raw_blocks(rows):
    return [{
        "assignment": list(b.assignment), "attempts": b.attempts, "billed_seconds": b.bill(),
        "outage_seconds": b.outage_seconds,
        "arms": {arm: {
            "coordinates": ep.coordinates(), "loss": ep.losses,
            "probed": [bool(r.diagnostic) for r in ep.history],
            "commands": [r.commands for r in ep.history],
            "vis_3": [r.vis_3 for r in ep.history],
            "diagnostic_vis_3": [r.diagnostic for r in ep.history],
            "eligible": ep.eligible, "short_seconds": ep.short_seconds,
            "long_loss": ep.long_loss, "failures": ep.failures.policy_failures,
            "reference_failures": ep.failures.reference_failures,
            "failed_deliveries": ep.failures.failed_deliveries,
        } for arm, ep in b.outcomes.items()},
    } for b in rows]


def _tipping(blocks, gamma):
    """Refit each paired mean over the extremes of missing delivery quality."""
    def scores(arm):
        eps = [b.outcomes[arm] for b in blocks]
        return (np.array([ep.score(gamma) for ep in eps]),
                np.array([ep.failures.failed_deliveries / len(ep.losses) for ep in eps]))

    base, g_failed = scores("G")
    ranges = {}
    for arm in "PCFR":
        other, failed = scores(arm)
        ranges[arm] = {"minimum_mean_difference": float(np.mean(other - failed - base)),
                       "maximum_mean_difference": float(np.mean(other - base + g_failed))}
    return ranges


def larger_design_power(pilot, plans, periodic, seed, replicates, *, long_k=None,
                        gate_initial_step=False):
    """Planning sensitivity on fresh balanced cycles, outside the core gates."""
    kernel = transition_matrix()
    if not plans:
        raise ValueError("Expected complete cycles")
    if long_k is None:
        long_k = max(t.k for t in plans[0].tasks)
    if any(not {1, long_k} <= {t.k for t in slot.tasks} for slot in plans):
        raise ValueError("Each session needs short and long batches")
    blocks = [run_block(pilot, slot, kernel, "nominal", periodic, long_k=long_k,
                        gate_initial_step=gate_initial_step) for slot in plans]
    rng = np.random.default_rng(seed)
    result = estimate_power(*_endpoints(blocks, pilot.model.gamma), rng, replicates, whole_cycles=True)
    result["sparse_spike_null"] = sparse_spike_null(len(plans), rng, replicates)
    return result


def run_scenario(pilot, manifest, periodic, stress, seed, sizes, replicates, draws,
                 forced_bills, n_cross, *, batch_sizes=BATCH_SIZES, long_k=None,
                 gate_initial_step=False, audit=None, benchmarks=True):
    """Evaluate nested complete cycles and a separate planning population."""
    gamma = pilot.model.gamma
    kernel = transition_matrix()
    long_k = _long_batch(batch_sizes, long_k)

    def simulate(name, matrix):
        rows = []
        for slot in manifest[name]:
            workload = [task.k for task in slot.tasks]
            if 1 not in workload or long_k not in workload:
                raise ValueError("Each session needs short and long batches for H2")
            rows.append(run_block(
                pilot, slot, matrix, stress, periodic, benchmarks=benchmarks and name != "planning",
                batch_sizes=batch_sizes, long_k=long_k, gate_initial_step=gate_initial_step,
                audit=audit,
            ))
        return rows

    changing = simulate("changing", kernel)
    controls = simulate("stationary", np.eye(4))
    population = simulate("planning", kernel)
    law = _endpoints(population, gamma)
    stationary_j = _endpoints(controls, gamma)[0]
    designs = {}
    for n in sizes:
        rows = changing[:n]
        inference, power, budget = [np.random.default_rng(s)
                                    for s in np.random.SeedSequence([seed, n]).spawn(3)]
        results = analyze_trial(*_endpoints(rows, gamma), [b.assignment for b in rows],
                                stationary_j, inference, draws=draws, batch_sizes=batch_sizes,
                                long_k=long_k)
        workloads = [[task.k for task in slot.tasks] for slot in manifest["changing"][:n]]
        counts = {"K_short_requests_per_arm": sum(w.count(1) for w in workloads),
                  "K_long_deliveries_per_arm": long_k * sum(w.count(long_k) for w in workloads)}
        if gate_initial_step or long_k != max(BATCH_SIZES):
            early = sum(w.index(long_k) < 2 for w in workloads)
            counts.update(first_long_early=early, first_long_late=len(workloads) - early)
        designs[str(n)] = {
            "inference": results, "changing": _summarize(rows, gamma),
            "budget": _project_budget(rows, controls, budget, replicates, forced_bills, n_cross),
            "power": estimate_power(*law, power, replicates, sample_size=n),
            "verified_outages": sum(b.attempts - 1 for b in rows + controls),
            "tipping_point_J_minus_G": _tipping(rows, gamma),
            "H2_counts": counts,
        }
    return {"designs": designs, "stationary": _summarize(controls, gamma),
            "raw": {"coordinates": COORDINATES, "changing": _raw_blocks(changing),
                    "stationary": _raw_blocks(controls)}}


def _fault_groups(states, blocks):
    labels = np.asarray(states)
    if labels.shape != (blocks,) or not np.isin(labels, STATES[1:]).all():
        raise ValueError("Expected one forced fault label per block")
    groups = tuple(np.flatnonzero(labels == state) for state in STATES[1:])
    if any(len(group) < 2 for group in groups):
        raise ValueError("Studentization requires at least two blocks per fault stratum")
    return groups


def _stratified_pivots(samples, rng, draws, *, weights=FAULT_PRIOR[1:]):
    """Bootstrap whole rows within each fault, pairing all K in every draw.

    samples contains three arrays [trial, block within stratum, endpoint].
    SE² = sum_h w_h² s_h² / n_h, recalculated inside each resample. Pooling
    variances across strata would reintroduce between-fault variation.
    """
    trials, _, endpoints = samples[0].shape
    center = np.zeros((trials, endpoints))
    variance = np.zeros_like(center)
    delta = np.zeros((trials, draws, endpoints))
    variance_star = np.zeros_like(delta)
    for weight, x in zip(weights, samples, strict=True):
        n = x.shape[1]
        mean = np.where(np.ptp(x, axis=1) == 0, x[:, 0], x.mean(axis=1))
        center += weight * mean
        z = weight * (x - mean[:, None])
        squares = z * z
        variance += squares.mean(axis=1) / (n - 1)
        # Bound memory for a large planning population with 10,000 draws.
        chunk = max(1, 1_000_000 // (trials * n))
        for start in range(0, draws, chunk):
            size = min(chunk, draws - start)
            rows = slice(start, start + size)
            idx = rng.integers(n, size=(trials * size, n), dtype=np.int32)
            idx += (np.arange(trials * size, dtype=np.int32) * n)[:, None]
            counts = np.bincount(idx.ravel(), minlength=idx.size).reshape(trials, size, n)
            freq = counts / n
            shift = freq @ z
            delta[:, rows] += shift
            variance_star[:, rows] += (freq @ squares - shift * shift) / (n - 1)
    # As for _pivots, constant laws have point intervals. A zero-SE
    # resample of a nonconstant law receives the signed limiting pivot.
    floor = np.where(variance == 0, 1., variance * np.finfo(float).eps)
    np.maximum(variance_star, floor[:, None], out=variance_star)
    return center, np.sqrt(variance), delta / np.sqrt(variance_star)


def _guard_widths(guard):
    widths = np.asarray(guard, dtype=float)
    if widths.shape != (2,) or not np.isfinite(widths).all() or np.any(widths < 0):
        raise ValueError("Supply two nonnegative finite widths for the low and high limits")
    return widths


def analyze_stratified_crossover(values, states, rng, draws=LOCKED_DRAWS, *,
                                 batch_sizes=BATCH_SIZES, guard=None):
    """Population-weighted paired bootstrap-t intervals and primary sign IUT."""
    grid = validate_batch_sizes(batch_sizes)
    x = _matrix(values, len(grid))
    if draws < 20:
        raise ValueError("Invalid forced bootstrap design")
    groups = _fault_groups(states, len(x))
    x = np.column_stack((x, x[:, -1] - x[:, 0]))
    center, se, pivot = _stratified_pivots([x[g][None] for g in groups], rng, draws)
    low = np.quantile(pivot, .05, axis=1, method="lower")
    high = np.quantile(pivot, .95, axis=1, method="higher")
    tail = np.count_nonzero(pivot * se[:, None] >= center[:, None], axis=1)
    *by_k, interaction = [
        {"mean": float(m), "se": float(s), "lcb95": float(lo), "ucb95": float(hi),
         "p_positive": float((hits + 1) / (draws + 1))}
        for m, s, lo, hi, hits in zip(center[0], se[0], (center - high * se)[0],
                                      (center - low * se)[0], tail[0], strict=True)
    ]

    def summarize(intervals):
        return {"bootstrap_draws": draws,
                "stratum_counts": dict(zip(STATES[1:], map(len, groups), strict=True)),
                "stratum_weights": dict(zip(STATES[1:], FAULT_PRIOR[1:], strict=True)),
                "passed": intervals[0]["ucb95"] < 0 < intervals[-1]["lcb95"],
                "by_k": dict(zip(map(str, grid), intervals, strict=True)),
                "interaction": interaction}

    if guard is None:
        return summarize(by_k)
    widths = _guard_widths(guard).tolist()
    adjusted = [dict(interval) for interval in by_k]
    first, last = adjusted[0], adjusted[-1]
    first["ucb95"] = max(first["ucb95"], first["mean"] + widths[0])
    last["lcb95"] = min(last["lcb95"], last["mean"] - widths[1])
    # Only the original bootstrap supplies p-values. The guard defines
    # a fixed-level decision through its widened one-sided limits.
    for endpoint in (first, last):
        endpoint.pop("p_positive")
    return {**summarize(adjusted), "guard": widths, "unguarded": summarize(by_k)}


def _forced_sampling_groups(law, n, stratified):
    """Return planning indices, population weights and trial allocations."""
    blocks = len(law["paired_A"])
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Use at least two forced blocks")
    if not stratified:
        return [(np.arange(blocks), 1., n)]
    if n < 8 or n % 4:
        raise ValueError("Use a multiple of four and at least two blocks per stratum")
    groups = _fault_groups(law.get("states"), blocks)
    return [(g, w, int(w * n)) for g, w in zip(groups, FAULT_PRIOR[1:], strict=True)]


def _law_mean(y):
    # Repeated non-dyadic constants must give an exact zero after centering.
    return np.where(np.ptp(y, axis=0) == 0, y[0], y.mean(axis=0))


def forced_boundary_guard(law, n, rng, *, stratified=False, replicates=50_000, tail=.025):
    """Fit optional minimum CI widths on a separate planning population.

    A small trial can miss rare timing events and underestimate variance.
    Estimate the upper quantile of the *favorable* signed mean error at
    each endpoint. Freeze these widths before independent validation.
    This empirical safeguard can only widen the bootstrap-t limits.
    """
    x = np.asarray(law["paired_A"], dtype=float)
    if x.ndim != 2 or x.shape[1] < 2 or not 0 < tail < .5 or replicates < 20:
        raise ValueError("Invalid forced boundary calibration")
    x = _matrix(x, x.shape[1])
    signed = np.column_stack((-x[:, 0], x[:, -1]))
    error = np.zeros((replicates, 2))
    for g, weight, count in _forced_sampling_groups(law, n, stratified):
        centered = signed[g] - _law_mean(signed[g])
        batch = max(1, 250_000 // count)
        for start in range(0, replicates, batch):
            rows = slice(start, start + batch)
            idx = rng.integers(len(g), size=(len(error[rows]), count))
            error[rows] += weight * centered[idx].mean(axis=1)
    widths = np.quantile(error, 1 - tail, axis=0, method="higher")
    return tuple(np.maximum(0., widths).tolist())


def forced_power_and_calibration(law, n, rng, *, stratified=False, replicates=10_000,
                                 draws=FAST_DRAWS, batch_sizes=None, guard=None):
    """Conditional power and two one-margin translations of the same trials.

    Use signed endpoints (-A_low, A_high). Translating one entire marginal
    by its planning mean translates its lower limit by exactly the same
    amount. This preserves dependence, including fault-specific deviations,
    while leaving the other endpoint untouched. Both limits must pass even
    under the null. These checks are conditional on the planning population.
    """
    if batch_sizes is None:
        batch_sizes = sorted(map(int, law.get("by_k", BATCH_SIZES)))
    grid = validate_batch_sizes(batch_sizes)
    if "by_k" in law and set(law["by_k"]) != set(map(str, grid)):
        raise ValueError("Planning and analysis must use the same forced grid")
    x = _matrix(law["paired_A"], len(grid))
    signed = np.column_stack((-x[:, 0], x[:, -1]))
    bills = np.asarray(law["billed_seconds"], dtype=float)
    if bills.shape != (len(x),) or not np.isfinite(bills).all() or (bills < 0).any():
        raise ValueError("Need one finite nonnegative bill per forced block")
    if replicates < 1 or draws < 20:
        raise ValueError("Invalid forced power design")
    widths = None if guard is None else _guard_widths(guard)
    groups = _forced_sampling_groups(law, n, stratified)
    pools = [(signed[g], bills[g], count) for g, _, count in groups]
    null_shift = sum(w * _law_mean(signed[g]) for g, w, _ in groups)
    quantile = int(np.ceil(.95 * (draws - 1)))
    lower = np.empty((replicates, 2))
    centers = np.empty_like(lower)
    costs = np.zeros(replicates)
    batch = min(64, max(1, 1_000_000 // (draws * n)))
    for start in range(0, replicates, batch):
        rows = slice(start, start + batch)
        samples = []
        for y, b, count in pools:
            idx = rng.integers(len(y), size=(len(costs[rows]), count))
            samples.append(y[idx])
            costs[rows] += b[idx].sum(axis=1)
        if stratified:
            center, se, pivot = _stratified_pivots(samples, rng, draws)
        else:
            center, se, pivot = _pivots(samples[0], rng, draws)
        pivot.partition(quantile, axis=1)
        centers[rows] = center
        lower[rows] = center - se * pivot[:, quantile]

    def summarize(bounds):
        passed = bounds > 0
        joint = _rate(passed.all(axis=1))
        low = _rate((bounds[:, 0] > null_shift[0]) & passed[:, 1])
        high = _rate((bounds[:, 1] > null_shift[1]) & passed[:, 0])
        worst = max(low["rate"], high["rate"])
        return {"N_cross": n, "planning_blocks": len(x), "bootstrap_draws": draws,
                "calibration_fingerprint": law.get("calibration_fingerprint"),
                "stress": law.get("stress"),
                "execution_mode": law.get("execution_mode"), "batch_sizes": list(grid),
                "deliveries_per_path": law.get("deliveries_per_path"),
                "probe_angle_deg": law.get("probe_angle_deg"),
                "stratified": stratified,
                f"negative_K{grid[0]}": _rate(passed[:, 0]),
                f"positive_K{grid[-1]}": _rate(passed[:, 1]),
                "power": joint, "power_gate": joint["lcb95"] >= .80, "budget": _costs(costs),
                "boundary_type_i": {"low_zero": low, "high_zero": high,
                                    "mean_A_low": float(-null_shift[0]),
                                    "mean_A_high": float(null_shift[1]),
                                    "max_type_i": worst, "type_i_gate": worst <= .055}}

    if widths is None:
        return summarize(lower)
    return {**summarize(np.minimum(lower, centers - widths)),
            "guard": widths.tolist(), "unguarded": summarize(lower)}


def stratified_crossover_power(planning, n, seed, replicates=10_000, draws=LOCKED_DRAWS, *,
                               batch_sizes=None, guard=None):
    """Resample complete paired blocks in a fixed 1:1:2 allocation."""
    rng = np.random.default_rng([seed, 4, n])
    return forced_power_and_calibration(planning, n, rng, stratified=True, replicates=replicates,
                                        draws=draws, batch_sizes=batch_sizes, guard=guard)


def calibrate_forced_boundary_type_i(law, n, rng, *, stratified=False, replicates=10_000,
                                     draws=FAST_DRAWS, batch_sizes=None, guard=None):
    """Evaluate each boundary null of the forced sign-reversal IUT."""
    if "billed_seconds" not in law:
        law = {**law, "billed_seconds": np.zeros(len(law["paired_A"]))}
    result = forced_power_and_calibration(law, n, rng, stratified=stratified,
                                          replicates=replicates, draws=draws,
                                          batch_sizes=batch_sizes, guard=guard)
    source = {"calibration_fingerprint": result["calibration_fingerprint"], "stress": result["stress"]}
    if guard is None:
        return {**source, **result["boundary_type_i"]}
    return {**source, **result["boundary_type_i"], "guard": result["guard"],
            "unguarded": {**source, **result["unguarded"]["boundary_type_i"]}}


P1_CROSS_SIZES = (24, 32, 40)
P1_EXECUTION = "independent_execution_power"
P1_STRESSES = ("nominal", "doubled_noise_drift", "slow_tail_timing", "exogenous_5pct_failure")


def dimensionless_crossover(model, batch_sizes=(1, 4, 12), total_deliveries=16):
    """Hold the fit fixed and change only the round-trip diagnostic travel.

    The displaced angle is a prediction, never evidence of L3 qualification.
    One-sided probes add two legs and two-sided probes add four.
    """
    grid = validate_batch_sizes(batch_sizes)
    prediction = analytical_crossover(model, grid, total_deliveries)
    benefit = prediction["loss_saved_per_delivery"]
    legs = 2 if model.primitive == "one_sided" else 4

    def curve(phi):
        seconds = model.probe_seconds + legs * model.motion * (phi - model.probe_angle_deg)
        if not seconds > 0:
            raise ValueError("Travel adjustment implies an invalid probe duration")
        price = model.gamma * seconds
        return {"probe_angle_deg": phi, "probe_seconds": seconds, "K_star": price / benefit,
                "Lambda": {str(k): k * benefit / price for k in grid}}

    low, high = curve(35.), curve(45.)
    return {**prediction, **curve(model.probe_angle_deg), "gamma_star": model.gamma,
            "by_angle": {"35": low, "45": high},
            "delta_probe_seconds": legs * 10 * model.motion,
            "delta_K_star": legs * 10 * model.motion * model.gamma / benefit}


def _nominal_design_evidence(pilot, grid, total, blocks, replicates, draws):
    """Standalone post-calibration screen with disjoint width fitting and validation."""
    laws = []
    for population in range(2):
        streams = Streams.from_seed([20261218, 80, population])
        slots = stratified_forced_plans(streams, blocks)
        laws.append(run_forced(
            pilot, slots, streams.analysis, draws=100, batch_sizes=grid,
            total_forced_deliveries=total, gate_initial_step=True, stratified=True,
            execution_mode=P1_EXECUTION, evaluator_overhead_s=pilot.evaluator_overhead_s,
        ))
    result = {}
    for n in P1_CROSS_SIZES:
        guard = forced_boundary_guard(laws[0], n, np.random.default_rng([20261218, 81, n]),
                                      stratified=True)
        result[str(n)] = forced_power_and_calibration(
            laws[1], n, np.random.default_rng([20261218, 82, n]), stratified=True,
            replicates=replicates, draws=draws, guard=guard)
    return {"nominal": result}


def select_p1_design(pilot, *, evidence=None, planning_blocks=600, replicates=10_000,
                     draws=FAST_DRAWS, exploratory_nominal_only=False, design=None):
    """Select the cheapest qualifying size for the calibrated diagnostic.

    Freeze the horizon before simulation. Aim for twice K*, using the
    extended grid when 12 falls short. Do not substitute an uncalibrated
    diagnostic on the basis of its predicted travel time. Standalone
    nominal planning is exploratory. Only independently validated evidence
    covering all four P1 stresses can qualify a design.
    """
    from .p1_planning import select_versioned_design, validate_gate_statistics
    from .simulator import EngineeringPlanningImport

    if isinstance(pilot, EngineeringPlanningImport):
        return dict(qualified=False, qualified_for_p1=False, selected=None, selected_design=None,
                    reason="Engineering import is ineligible for production")
    if any(type(v) is not int or v <= 0 for v in (planning_blocks, replicates, draws)):
        return dict(qualified=False, qualified_for_p1=False, selected=None, selected_design=None,
                    reason="Invalid simulation counts")
    if (design is not None or pilot.model.probe_angle_deg == P1_B255.probe_angle_deg
            or pilot.diagnostics.get("operating_contract", {}).get("design_version") == P1_B255.design_version):
        try:
            calibration = calibration_fingerprint(pilot)
        except (TypeError, ValueError, OverflowError):
            return dict(qualified=False, qualified_for_p1=False, selected=None, selected_design=None,
                        reason="Invalid versioned calibration")
        return select_versioned_design(pilot, design, evidence, calibration, P1_STRESSES, exploratory_nominal_only)
    model = pilot.model
    bound = min(90. - model.d_max, pilot.diagnostics.get("command_bound_deg", 90. - model.d_max))
    fingerprint = calibration_fingerprint(pilot)
    scenarios = ["nominal"] if evidence is None else list(evidence)
    exploratory = exploratory_nominal_only or set(scenarios) != set(P1_STRESSES)
    result = {"command_bound_deg": bound, "selected": None, "qualified": False,
              "selected_design": None, "qualified_for_p1": False, "N_cross": None,
              "exploratory_only": exploratory, "exploratory_candidate": None,
              "calibration_fingerprint": fingerprint, "evidence_calibration_mismatch": False,
              "evaluator_overhead_s": pilot.evaluator_overhead_s, "scenarios": scenarios,
              "execution_mode": P1_EXECUTION, "probe_angle_deg": model.probe_angle_deg}
    if not bound >= 35.:
        return {**result, "reason": "Production command domain below 35 degrees"}
    if model.probe_angle_deg not in (35., 45.):
        return {**result, "reason": "Diagnostic outside the calibrated menu"}
    star = analytical_crossover(model)["K_star"]
    high = 12 if 2 * star <= 12 else 16
    total = high + 4
    grid = (1, 4, high)
    curve = dimensionless_crossover(model, grid, total)
    result.update(K_star=star, Lambda=curve["Lambda"], K_high=high,
                  total_deliveries=total, batch_sizes=list(grid))
    if not 1 < star < high:
        return {**result, "reason": "No predicted sign change on the eligible grid"}
    if evidence is None:
        evidence = _nominal_design_evidence(pilot, grid, total, planning_blocks, replicates, draws)
    # Check provenance before comparing guards or ranking any size. A single
    # foreign row invalidates the comparison, even if another size passes.
    sources = [(stress, row) for stress, group in evidence.items() for row in group.values()]
    if any(row.get("calibration_fingerprint") != fingerprint for _, row in sources):
        return {**result, "evidence_calibration_mismatch": True,
                "reason": "evidence_calibration_mismatch"}
    if any(row.get("stress") != stress for stress, row in sources):
        return {**result, "reason": "evidence_stress_mismatch"}
    if not evidence or any(str(n) not in group for group in evidence.values() for n in P1_CROSS_SIZES):
        return {**result, "reason": "Incomplete candidate evidence"}
    if not all(validate_gate_statistics(row, require_budget=True) for _, row in sources):
        return {**result, "reason": "Invalid statistical evidence"}
    candidates = []
    for n in P1_CROSS_SIZES:
        rows = [group[str(n)] for group in evidence.values()]
        if any(row["N_cross"] != n or not row["stratified"]
               or row["execution_mode"] != P1_EXECUTION
               or row["probe_angle_deg"] != model.probe_angle_deg
               or row["deliveries_per_path"] != total or row["batch_sizes"] != list(grid)
               or f"positive_K{high}" not in row or "negative_K1" not in row
               or row.get("guard") != rows[0].get("guard") for row in rows):
            raise ValueError("Inconsistent stratified design evidence")
        lcb = min(r["power"]["lcb95"] for r in rows)
        size = max(r["boundary_type_i"]["max_type_i"] for r in rows)
        cost = max(r["budget"]["p95_usd_with_reserve"] for r in rows)
        passes = lcb >= .80 and size <= .055
        candidates.append({"N_cross": n, "K_high": high, "total_deliveries": total,
                           "calibration_fingerprint": fingerprint,
                           "probe_angle_deg": model.probe_angle_deg, "guard": rows[0].get("guard"),
                           "power_lcb95": lcb, "max_type_i": size, "p95_usd_with_reserve": cost,
                           "passes_gates": passes, "qualified": passes and not exploratory})
    chosen = min((row for row in candidates if row["passes_gates"]),
                 key=lambda row: (row["p95_usd_with_reserve"], row["N_cross"]), default=None)
    if exploratory:
        return {**result, "candidates": candidates, "exploratory_candidate": chosen,
                "reason": "Exploratory only. P1 qualification requires the full four-stress study."}
    return {**result, "candidates": candidates,
            "qualified": chosen is not None, "selected": chosen,
            "qualified_for_p1": chosen is not None, "selected_design": chosen,
            "N_cross": chosen["N_cross"] if chosen else None,
            "reason": "Minimum qualifying p95 cost" if chosen else "No size passed both gates"}
