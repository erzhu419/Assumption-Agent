"""Fast conditional Turn 17 simulations. No production evaluator or transport."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot

import numpy as np
from scipy.stats import nbinom

from .p1_planning import (
    ADAPTIVE, B255Controller, CELLS, DESCRIPTIVE_K, HORIZONS, P1Design, booking_calendar,
    booking_success_probability, fresh_path_cost, packing_cost, planning_model,
)
from .controllers import forced_workload
from .power_sim import _rate, _stratified_pivots
from .protocol import P1_B255, STATES
from .simulator import _Bench, p1_probe_path, p1_setting, run2_mk2_profile, transmission

FUNDED_LAWS = {"exogenous_5pct_funded_reserve": "nominal",
               "slow_tail_5pct_funded_reserve": "slow_tail_timing"}
STRESSES = ("nominal", "doubled_noise_drift", "slow_tail_timing", "exogenous_5pct_failure",
            "period_trend", "signed_carryover", "direction_errors", "latency_bursts",
            "partial_session", "day_effects", "combined", *FUNDED_LAWS)
# A path is a separate session, a B pair occupies consecutive periods.
# Scenario numbers below describe synthetic sensitivities, never hardware estimates.
ASSUMPTIONS = {
    "sensor": "B255, 1.103% plus one count, 0.10 degree center error, AR(1) drift 0.97",
    "evaluator": "Ideal transmission, zero imputed extra timing, full loss for scored VIS floor",
    "likelihood": "L3 within-burst scales, synthetic gate threshold 2.52086332694168",
    "conditioning": "4 s per path, unknown effectiveness, no inferred washout",
    "period_trend": "Up to 2% signed end-to-end flux drift per schedule",
    "signed_carryover": "Predecessor signed exposure, 4% initial flux shift with three-delivery decay",
    "direction_errors": "5% chance of reversing a nonzero remedy on a path",
    "latency_bursts": "5% of bookings incur a lognormal 8 s median nonoverlapping request delay",
    "day_effects": "Shared day SD 0.015 in B differential flux or A differential loss, resample balanced days",
    "partial_session": "5% independent path interruption, preserve completed paths, no replacement",
    "exogenous_5pct_failure": "5% independent whole-slot loss without replacements",
    "exogenous_5pct_funded_reserve": "Nominal timing, 5% slot loss and preassigned Risk 1 reserves",
    "slow_tail_5pct_funded_reserve": "Slow timing with the same Risk 1 losses and funded slots",
    "combined": "Slow timing, doubled sensor noise, drift innovations and thermal slope, period, carryover, "
                "direction, latency, day and interruption stresses without replacements",
}


def _adaptive_path(model, peak, profile, state, cell, stress, seed, *, shift=0., reverse=False, carry=0.):
    """Same controller on fresh realizations. Only scored public releases enter its filter."""
    k, arm = cell
    policy = B255Controller(arm, model, np.eye(4), seed, gate_initial_step=True)
    tasks = forced_workload(k)
    seeds = np.random.SeedSequence(seed).generate_state(3)
    rng = np.random.default_rng(seeds[0])
    regime = "doubled_noise_drift" if stress == "combined" else stress
    bench = _Bench(int(seeds[1]), int(seeds[2]), regime, 0, model, profile)
    if stress == "combined":
        # Draw the full doubled environment, then enable the slow duration law.
        bench.slow = True
    params = bench.params
    scale = params.noise_factor
    gain = model.alpha_hw if state == "B" else 1.
    loss = elapsed = current = drift = diagnostic = travel = 0.
    requests = probes = count = censored = 0
    max_request = 0.

    def sensor(setting):
        nonlocal drift
        drift = .97 * drift + scale * rng.normal(0., .00035)
        level = params.source + drift + elapsed * params.thermal_slope + shift + carry * np.exp(-count / 3)
        truth = level * transmission(setting.effective_angle_deg + params.angle_zero, model.k_ext)
        mu = peak * gain * truth
        raw = max(0, round(mu + scale * rng.normal(0., hypot(.01103 * mu, 1.))))
        return raw, truth

    def deliver(command, n):
        nonlocal loss, elapsed, current, travel, count, requests, censored, max_request
        # Quantize and validate the assigned action before a direction fault or slip.
        p = P1_B255.quantize(command)
        setting = p1_setting(-p if reverse else p, state)
        requests += 1
        start = elapsed
        readings = []
        for _ in range(n):
            distance = abs(setting.p - current)
            travel += distance
            elapsed += bench.duration(model.service_base_seconds, distance)
            current = setting.p
            raw, truth = sensor(setting)
            censored += int(raw <= P1_B255.vis_floor)
            loss += 1. if raw <= P1_B255.vis_floor else min(1., abs(1. - truth))
            readings.append(raw / peak)
            count += 1
        max_request = max(max_request, elapsed - start)
        return tuple(readings)

    policy.prefix(deliver(0., 1)[0])
    for j, task in enumerate(tasks):
        reading = ()
        if policy.begin(tasks[j:]):
            probes += 1
            requests += 1
            start, setting, restored = p1_probe_path(current, state)
            if restored != start:
                raise ValueError("Incomplete restoration")
            duration = bench.duration(model.probe_seconds, 2 * abs(current))
            diagnostic += duration
            travel += 2 * (abs(current) + model.probe_angle_deg)
            max_request = max(max_request, duration)
            elapsed += duration / 2
            reading = (sensor(setting)[0] / peak,)
            elapsed += duration / 2
        commands = policy.commit(reading)
        if len(commands) != task.k or len(set(commands)) != 1:
            raise ValueError("Batch changed before release")
        policy.observe(deliver(commands[0], task.k))
    if count != 16:
        raise ValueError("Incomplete adaptive episode")
    return ((loss + model.gamma * elapsed) / 16, requests, elapsed, diagnostic, probes,
            travel, max_request, censored)


def adaptive_pool(engineering, stress, seed, blocks):
    """Finite synthetic pool with ordered, matched four-session blocks."""
    rng = np.random.default_rng(seed)
    model = planning_model(engineering)
    profile = run2_mk2_profile(.01103, alpha_hw=model.alpha_hw, k_ext=model.k_ext,
                               motion_s_per_deg=model.motion, probe_angle_deg=model.probe_angle_deg,
                               residual_center_error_deg=.10)
    if blocks % 24 or blocks < 24:
        raise ValueError("Use complete 24-block calendars")
    rows = {state: [] for state in STATES[1:]}
    for _ in range(blocks // 24):
        for state, order in booking_calendar(P1Design(ADAPTIVE), rng):
            paths = {}
            previous = 0.
            for position, cell in enumerate(order):
                shift = .02 * (position / 3 - .5) if stress in ("period_trend", "combined") else 0.
                reverse = stress in ("direction_errors", "combined") and rng.random() < .05
                law = stress if stress in ("doubled_noise_drift", "slow_tail_timing", "combined") else "nominal"
                paths[cell] = _adaptive_path(model, engineering.peak_counts, profile, state, cell,
                                             law, int(rng.integers(2**63)), shift=shift, reverse=reverse,
                                             carry=previous)
                if stress in ("signed_carryover", "combined"):
                    previous = .04 * (-1 if state == "A_minus" else 1) * (-1 if cell[1] == "ProbeNow" else 1)
            rows[state].append([paths[c] for c in CELLS])
    return tuple(np.asarray(group) for group in rows.values())


@dataclass
class TrialSet:
    # Axes are trial x matched unit x endpoint, and trial x actual booking.
    effects: np.ndarray
    states: np.ndarray
    groups: tuple
    booked_seconds: np.ndarray
    longest_request: np.ndarray
    requests: np.ndarray
    device: np.ndarray
    diagnostic: np.ndarray
    censored: np.ndarray
    descriptive: dict


def _days(design):
    return 6 if design.adaptive else min(12, design.bookings // 2)


def _booking_wall(design, rng, stress, requests, device, max_request):
    bursts = np.zeros_like(device)
    if stress in ("latency_bursts", "combined"):
        bursts = (rng.random(device.shape) < .05) * rng.lognormal(np.log(8), .6, device.shape)
    h = design.overhead_s_per_request
    conditioning = 4 if design.adaptive else design.pairs_per_booking * (8 + 2 * design.extra_wait_s_per_path)
    # No round trip enters J. The watchdog includes a conservative non-overlapping request.
    return (38 + conditioning + device + requests * h + bursts, max_request + h + bursts)


def _adaptive_trials(design, pool, stress, rng, n):
    labels = np.tile([0, 1, 2, 2], 6)
    # Sample complete Williams squares. All four blocks retain their original
    # path order and all realizations, sorted into fixed fault slots per day.
    days = np.concatenate([pool[0][:, None], pool[1][:, None], pool[2].reshape(-1, 2, 4, 8)], axis=1)
    paths = days[rng.integers(len(days), size=(n, 6))].reshape(n, 24, 4, 8)
    y = paths[:, :, ::2, 0] - paths[:, :, 1::2, 0]
    if stress in ("day_effects", "combined"):
        # Sensitivity to persistent differential evaluator bias on the loss scale.
        y += rng.normal(0., .015, (n, 6, 1)).repeat(4, axis=1) * np.array([1, 12]) / 16
    paths = paths.reshape(n, design.bookings, 8)
    requests, device, diagnostic, longest, floors = (paths[..., i] for i in (1, 2, 3, 6, 7))
    wall, watchdog = _booking_wall(design, rng, stress, requests, device, longest)
    groups = tuple(np.flatnonzero(labels == j) for j in range(3))
    details = dict(mean_extra_probes_per_block=float(paths[..., 4].sum(1).mean() - 2),
                   mean_movement_deg_per_block=float(paths[..., 5].mean() * 4))
    return TrialSet(y, labels, groups, wall, watchdog, requests, device, diagnostic, floors, details)


def _booking_strata(calendar):
    """Resample entire bookings with the same counts of each fault and arm order."""
    groups = {}
    for i, booking in enumerate(calendar):
        key = tuple(sorted((p.state, p.probe_first) for p in booking))
        groups.setdefault(key, []).append(i)
    return tuple(np.asarray(ids) for ids in groups.values())


def _locked_trials(design, engineering, calendar, stress, rng, n):
    """Simulate two separate prefixes and the full locked service path in calendar order."""
    model = planning_model(engineering)
    m = design.pairs_per_booking
    pairs = [pair for session in calendar for pair in session]
    states = np.array([STATES[1:].index(pair.state) for pair in pairs])
    probe = np.array([[p.probe_first, not p.probe_first] for p in pairs]).reshape(-1)
    offsets = np.array([p1_setting(0., s).effective_angle_deg for s in STATES[1:]])
    gains = np.array([1., 1., model.alpha_hw])
    b = P1_B255.command_bound_deg
    commands = np.array([P1_B255.quantize(p) for p in (-b, b, 0.)])
    offset, gain = offsets[states].repeat(2), gains[states].repeat(2)
    slow = stress in ("slow_tail_timing", "combined")
    noise = 2 if stress in ("doubled_noise_drift", "combined") else 1
    shape = (n, 96)

    def session_draw(scale):
        return rng.normal(0., scale, (n, design.bookings)).repeat(2 * m, axis=1)

    # Common hardware within one booking, fresh independent execution noise per path.
    source = 1 + session_draw(.003) + rng.normal(0., .001, shape)
    drift = noise * (-.00004 + session_draw(.00003))
    angle = offset + rng.choice([-.1, .1], size=shape)
    speed = np.exp(session_draw(.018))
    motion = model.motion * (1 + session_draw(.038))
    if stress in ("period_trend", "combined"):
        source += .02 * np.tile(np.linspace(-.5, .5, 2 * m), design.bookings)
    if stress in ("day_effects", "combined"):
        day = rng.normal(0., .015, (n, _days(design))).repeat(96 // _days(design), axis=1)
        source += day * (probe - .5)
    # Predecessor = previous path within this booking only. A signed probe path
    # leaves a transient of the opposite motor approach to an aligned path.
    carry = np.zeros(96)
    if stress in ("signed_carryover", "combined"):
        direction = np.where(offset < 0, -1., 1.) * np.where(probe, -1., 1.)
        carry[1:] = .04 * direction[:-1]
        carry[::2 * m] = 0.
    innovation = np.zeros(shape)
    elapsed = np.zeros(shape)
    peak = engineering.peak_counts

    def duration(seconds):
        t = seconds * speed * rng.lognormal(0., .075 if slow else .022, shape)
        if slow:
            t += (rng.random(shape) < .12) * rng.lognormal(-.1, .6, shape)
        return t

    def read(p, delivery, active=True):
        nonlocal innovation
        updated = .97 * innovation + rng.normal(0., noise * .00035, shape)
        innovation = np.where(active, updated, innovation)
        brightness = source + innovation + drift * elapsed + carry * np.exp(-delivery / 3)
        truth = brightness * transmission(angle + p, model.k_ext)
        mu = peak * gain * truth
        counts = np.maximum(0, np.rint(mu + noise * rng.normal(size=shape) * np.hypot(.01103 * mu, 1)))
        return truth, counts

    def score(p, delivery):
        truth, counts = read(p, delivery)
        floor = counts <= P1_B255.vis_floor
        return np.where(floor, 1., np.minimum(1., abs(1 - truth))), floor.astype(int)

    elapsed += duration(model.service_base_seconds)
    loss, floors = score(0., 0)
    prefix = elapsed.copy()
    # A single macro includes approach from zero and full return. The aligned
    # arm receives no diagnostic or feedback, even in the compressed comparator.
    macro = np.where(probe, duration(model.one_sided), 0.)
    elapsed += macro / 2
    _, counts = read(-model.probe_angle_deg, .5, probe)
    elapsed += macro / 2
    means = gains * transmission(offsets - model.probe_angle_deg, model.k_ext)
    predicted = np.argmin(abs(counts[..., None] / peak - means), axis=-1)
    cmd = np.where(probe, commands[predicted], 0.)
    if stress in ("direction_errors", "combined"):
        cmd = np.where(rng.random(shape) < .05, -cmd, cmd)
    results = {}
    for k in range(1, 13):
        elapsed += duration(model.service_base_seconds + (motion * abs(cmd) if k == 1 else 0))
        increment, low = score(cmd, k)
        loss += increment
        floors += low
        if k in HORIZONS + DESCRIPTIVE_K:
            objective = (loss + model.gamma * elapsed) / 16
            results[k] = objective[:, ~probe] - objective[:, probe]

    def booking(x):
        return x.reshape(n, design.bookings, 2 * m)

    longest = np.maximum(elapsed - prefix - macro,
                         prefix + macro if design.requests_per_pair == 4 else np.maximum(prefix, macro))
    requests = np.full((n, design.bookings), m * design.requests_per_pair)
    device = booking(elapsed).sum(2)
    wall, watchdog = _booking_wall(design, rng, stress, requests, device, booking(longest).max(2))
    groups = _booking_strata(calendar)
    details = dict(mean_D_lock={str(k): float(v.mean()) for k, v in results.items()},
                   classification_error=float((predicted[:, probe] != states).mean()),
                   mean_movement_deg_per_pair=float(abs(cmd[:, probe]).mean() + 2 * model.probe_angle_deg))
    return TrialSet(np.stack([results[k] for k in HORIZONS], axis=-1), states, groups, wall, watchdog,
                    requests, device, booking(macro).sum(2), booking(floors).sum(2), details)


def session_bootstrap_t(effects, groups, rng, draws, safeguards):
    """Signed lower limits on (-low, high). Each supplied row is an indivisible cluster."""
    x = np.asarray(effects, dtype=float)
    if (x.ndim != 3 or x.shape[2] != 2 or not np.isfinite(x).all()
            or sorted(np.concatenate(groups).tolist()) != list(range(x.shape[1]))
            or min(map(len, groups)) < 2 or draws < 20):
        raise ValueError("Need complete paired session strata and at least 20 draws")
    signed = x * [-1., 1.]
    weights = [len(g) / x.shape[1] for g in groups]
    limits = np.empty((len(x), 2))
    for start in range(0, len(x), 64):
        batch = signed[start:start+64]
        center, se, pivot = _stratified_pivots([batch[:, g] for g in groups], rng, draws, weights=weights)
        q = np.quantile(pivot, .95, axis=1, method="higher")
        limits[start:start+64] = center - np.maximum(q * se, safeguards)
    return limits


def _funding_plan(design):
    """Use the same frozen cost scenario for admission and reserve capacity."""
    if design.adaptive:
        return fresh_path_cost(overhead=design.overhead_s_per_request)
    return packing_cost(
        design.pairs_per_booking, risk_model=design.risk_model, device_assumption=design.device_assumption,
        overhead_s_per_request=design.overhead_s_per_request, requests_per_pair=design.requests_per_pair,
        extra_wait_s_per_path=design.extra_wait_s_per_path)


def _funded_replacements(design, failed, rng):
    """Allocate independent reserve bookings in fixed original-slot order.

    A lost slot returns no measurements. Only the first successful realization of
    each assigned booking contributes its potential outcome. It has the same law
    whether observed in the primary slot or a fresh, matched reserve slot.
    """
    capacity = _funding_plan(design)["extra_booking_count_p95"]
    success = booking_success_probability(design.pairs_per_booking, design.risk_model)
    # Draw all preassigned slots up front. Unused entries never incur losses.
    loss = rng.random((len(failed), capacity)) < 1 - success
    outstanding = failed.sum(axis=1)
    used = np.zeros_like(outstanding)
    recovered = np.zeros_like(outstanding)
    for lost in loss.T:
        needed = recovered < outstanding
        used += needed
        recovered += needed & ~lost
    unresolved = failed & (failed.cumsum(axis=1) > recovered[:, None])
    return unresolved, dict(
        extra_booking_count_p95=capacity, reserve_slots_used=int(used.sum()),
        reserve_slot_losses=int((used - recovered).sum()), completed_replacements=int(recovered.sum()),
        reserve_exhausted_trials=int((outstanding > recovered).sum()),
        model_completion_probability=float(nbinom.cdf(capacity, design.bookings, success)))


def _availability(design, stress, rng, effects):
    """Separate preassigned replacement slots from the zero-replacement diagnostic."""
    paths = 1 if design.adaptive else 2 * design.pairs_per_booking
    n = len(effects)
    shape = (n, design.bookings)
    failed = np.zeros(shape, dtype=bool)
    observed = np.full(shape, paths)
    if stress in ("partial_session", "combined"):
        # First interrupted path ends its booking. A completed prefix never becomes a new pair.
        observed = np.minimum(paths, rng.geometric(.05, shape) - 1)
    reserve = {}
    if stress in ("exogenous_5pct_failure", "combined") or stress in FUNDED_LAWS:
        # One failed pair loses its whole booking. Per-path interruption above
        # remains an independent stress, separate from this exogenous risk.
        success = booking_success_probability(design.pairs_per_booking, design.risk_model)
        failed = rng.random(shape) < 1 - success
    initial_losses = int(failed.sum())
    if stress in FUNDED_LAWS:
        failed, reserve = _funded_replacements(design, failed, rng)
    if initial_losses:
        observed[failed] = 0
    complete = (observed == paths).all(axis=1)
    # Keep both endpoints from complete matched units on incomplete calendars.
    # Summarize them separately, never fill in their missing neighbors.
    if design.adaptive:
        retained = observed.reshape(n, design.n, 4).all(axis=2)
    else:
        ends = 2 * np.arange(1, design.pairs_per_booking + 1)
        retained = (observed[..., None] >= ends).reshape(n, design.n)
    partial = effects[retained & ~complete[:, None]]
    return complete, dict(
        initial_slot_losses=initial_losses, whole_slot_losses=initial_losses + reserve.get("reserve_slot_losses", 0),
        incomplete_sessions=int(((observed < paths) & ~failed).sum()),
        completed_paths_before_interruption=int(observed[observed < paths].sum()),
        matched_units_on_incomplete_calendars=len(partial),
        retained_effect_sum=partial.sum(axis=0).tolist(),
        completed_paths=int(observed.sum()), automatic_retries=0, **reserve)


def _summarize(design, samples, stress, draws, rng, *, availability_rng=None):
    y = samples.effects
    n = len(y)
    days = stress in ("day_effects", "combined")
    units = _days(design) if days else (24 if design.adaptive else design.bookings)
    clusters = y.reshape(n, units, -1, 2).mean(2)
    groups = (np.arange(units),) if days else samples.groups
    limits = session_bootstrap_t(clusters, groups, rng, draws, design.safeguards)
    complete, missing = _availability(design, stress, rng if availability_rng is None else availability_rng, y)
    # Conditional translation at each empirical mean, retaining dependence and shape.
    means = y.mean(axis=(0, 1))
    reject = limits > 0
    null = limits > means * [-1., 1.]
    power = _rate(complete & reject.all(1))
    boundaries = {
        "low_zero": _rate(complete & null[:, 0] & reject[:, 1]),
        "high_zero": _rate(complete & null[:, 1] & reject[:, 0]),
        "corner": _rate(complete & null.all(1)),
        "marginal_low": _rate(complete & null[:, 0]),
        "marginal_high": _rate(complete & null[:, 1]),
    }
    worst = max(b["rate"] for b in boundaries.values())
    # Equivalent independent pairs at the same within-fault variance, by endpoint.
    residual = sum((samples.states == j).mean() * y[:, samples.states == j].var(axis=(0, 1))
                   for j in range(3))
    variance = y.mean(1).var(axis=0)
    ess = np.divide(residual, variance, out=np.zeros(2), where=variance > 0)
    plan = _funding_plan(design)
    caps = np.tile(plan["caps"], design.n) if design.adaptive else plan["illustrative_booking_cap"]
    admitted = ((samples.booked_seconds <= caps) & (samples.longest_request < 54)).all(axis=1)
    return dict(stress=stress, independent_clusters=units, resampling_unit=(
        "day" if days else "matched_four_session_block" if design.adaptive else "whole_booking"),
        mean_effect=means.tolist(), effective_n_by_endpoint=ess.tolist(), power=power,
        conditional_full_data_power=_rate(reject.all(1)), completion_rate=float(complete.mean()),
        admission_adjusted_power=_rate(complete & admitted & reject.all(1)),
        full_calendar_fits_fraction=float(admitted.mean()),
        boundary_type_i=dict(**boundaries, max_type_i=worst), power_gate=power["lcb95"] >= .8,
        size_gate=worst <= .055, missing=missing, **samples.descriptive,
        accounting=dict(mean_requests=float(samples.requests.mean()), mean_device_s=float(samples.device.mean()),
                        mean_diagnostic_s=float(samples.diagnostic.mean()),
                        mean_floor_scores_per_trial=float(samples.censored.sum(1).mean()),
                        p95_synthetic_full_calendar_s=float(np.quantile(samples.booked_seconds.sum(1), .95)),
                        fraction_bookings_over_cap=float((samples.booked_seconds > caps).mean()),
                        fraction_watchdog_margin_failed=float((samples.longest_request >= 54).mean())))


def run_comparison(engineering, design, *, seed=20261220, replicates=1200, draws=199, pool_blocks=144):
    """Separate training and evaluation streams. Fit a common guard across core stresses."""
    if replicates < 20 or draws < 20:
        raise ValueError("Too few screening trials")
    m = 0 if design.adaptive else design.pairs_per_booking
    pools = {}

    def generate(stress, stage, n):
        rng = np.random.default_rng([seed, m, stage, STRESSES.index(stress)])
        if design.adaptive:
            law = stress if stress in ("doubled_noise_drift", "slow_tail_timing", "direction_errors",
                                       "period_trend", "signed_carryover", "combined") else "nominal"
            if (stage, law) not in pools:
                pools[stage, law] = adaptive_pool(engineering, law, [seed, stage, 89, STRESSES.index(law)],
                                                   pool_blocks if stage else max(24, pool_blocks // 48 * 24))
            return _adaptive_trials(design, pools[stage, law], stress, rng, n)
        return _locked_trials(design, engineering, booking_calendar(design, rng), stress, rng, n)

    widths = []
    for stress in STRESSES[:3]:
        y = generate(stress, 0, replicates).effects.mean(1) * [-1., 1.]
        widths.append(np.quantile(y - y.mean(0), .975, axis=0, method="higher"))
    design = replace(design, safeguards=tuple(np.maximum(0., np.max(widths, axis=0)).tolist()))
    rows = {}
    for j, stress in enumerate(STRESSES):
        if stress in FUNDED_LAWS:
            continue
        samples = generate(stress, 1, replicates)
        # Compare like with like. Both funded scenarios reuse their underlying
        # measurement and bootstrap streams. Availability is independent of both.
        labels = [stress] + [name for name, law in FUNDED_LAWS.items() if law == stress]
        for label in labels:
            slot_rng = (np.random.default_rng([seed, m, 3])
                        if label in FUNDED_LAWS or label == "exogenous_5pct_failure" else None)
            rows[label] = _summarize(design, samples, label, draws, np.random.default_rng([seed, m, 2, j]),
                                     availability_rng=slot_rng)
    return dict(design_contract=design.contract, calibration_fingerprint=engineering.calibration_sha256,
                design_fingerprint=design.design_fingerprint(engineering.calibration_sha256),
                guard=design.safeguards, exploratory_only=True, qualified_for_p1=False,
                bookings=design.bookings, stresses=rows,
                passes_all_screening_gates=all(v["power_gate"] and v["size_gate"] for v in rows.values()))
