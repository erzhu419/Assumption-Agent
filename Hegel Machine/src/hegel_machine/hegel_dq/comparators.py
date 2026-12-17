"""Offline policies. A learner receives calibration and paid arrays via send().

The policy has no handle to the benchmark, evaluator, data source or block ID.
Costs apply per checkup except for the final (common) probe of each menu.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import ndtri

MENUS = {
    "battery": {"hf_eis": 1.0, "lf_eis": 4.0, "tri_soc_invariant": 6.0, "cycle0_anchor": 10.0},
    "optical": {
        "single_vis3": 1.0,
        "repeat_vis3": 2.0,
        "crossed_angle_malus": 3.0,
        "upstream_vis1_anchor": 5.0,
    },
    "twin": {"hf_eis": 1.0, "lf_eis": 4.0, "pulse_vrp": 5.0, "reference_standard": 8.0},
}
SHARED = {domain: next(reversed(menu)) for domain, menu in MENUS.items()}


@dataclass(frozen=True)
class Proposal:
    mechanism: Literal["accelerated_stripping"]
    rival: Literal["series_fixture"]
    intervention: tuple[str, int]
    signed_intervals_v: dict[str, tuple[float, float]]
    preserved: Literal["warm_low_rate_sei"]
    falsifier: Literal["outside_interval_or_missing"]


@dataclass(frozen=True)
class Request:
    probe: str
    indices: tuple[int, ...] = ()
    proposal: Proposal | None = None


@dataclass(frozen=True)
class Verdict:
    decisions: tuple[bool | None, ...]
    law_promoted: bool = False
    recalibrated: bool = False
    unknown: bool = False
    diagnosis: tuple[str, ...] = ()
    proposal_verified: bool = False
    confirmation_v: dict[str, float] | None = None


def _panel(margins, local, via, price, alpha=0.05):
    """Min-cost binary design on a star with one reusable reference.

    Entries are (incremental cost, bias, local SD, shared SD). Equation (1)
    on each path with unit effort gives B + z*hypot(local, shared). Enumerate
    the two possible shared-edge counts. Conditional on that count the leaves
    decouple. If coverage is infeasible minimize the number of missed margins,
    then total excess radius, then cost. The physical inputs are calibration
    estimates, so this is a planning rule, not a coverage theorem for DFN data.
    """
    margins = np.asarray(margins)
    z = ndtri(1 - alpha / len(margins))
    best = None
    for grounded in (False, True):
        paths = local + via if grounded else local
        costs = np.array([p[0] for p in paths])
        radius = np.array([b + z * np.hypot(s, t) for _, b, s, t in paths])
        gap = np.maximum(0, radius[:, None] - margins)
        choice = np.lexsort((np.broadcast_to(costs[:, None], gap.shape), gap), axis=0)[0]
        excess = gap[choice, np.arange(len(choice))]
        key = (np.count_nonzero(excess), excess.sum(), costs[choice].sum() + price * grounded)
        if best is None or key < best[0]:
            best = key, grounded, choice
    return best[1:]


def _t_optimal(separation, noise, costs):
    """One-step expected Gaussian log likelihood ratio per unit cost."""
    utility = (np.asarray(separation) / np.asarray(noise)) ** 2 / np.asarray(costs)
    return utility.argmax(axis=0)


class HegelDQDet:
    horizontal = vertical = True
    strategy = "shared"
    oracle = False

    def infer(self, domain, n, calibration):
        return {"battery": _battery, "optical": _optical, "twin": _twin}[domain](
            self, n, calibration
        )


class JointMechanisticNumerical(HegelDQDet):
    strategy = "myopic"


class ReferenceFirst(HegelDQDet):
    strategy = "reference"


class OptimalFixedDesign(HegelDQDet):
    strategy = "fixed"


class AblationNeither(HegelDQDet):
    horizontal = vertical = False


class AblationHorizOnly(HegelDQDet):
    vertical = False


class AblationVertOnly(HegelDQDet):
    horizontal = False


class OracleRepairUpperBound(HegelDQDet):
    oracle = True


COMPARATORS = (
    HegelDQDet,
    JointMechanisticNumerical,
    ReferenceFirst,
    OptimalFixedDesign,
    AblationNeither,
    AblationHorizOnly,
    AblationVertOnly,
    OracleRepairUpperBound,
)


def _features(z):
    return np.column_stack((z.real, z.imag))


def _degradation_map(x, y):
    """Kernel ridge MAP on a calibration library of measured aging states.

    A Matérn 3/2 residual models the knee that a linear impedance law misses.
    Include a linear term for extrapolation beyond the calibrated spectra.
    """
    from scipy.spatial.distance import cdist

    center = np.median(x, axis=0)
    scale = np.maximum(np.median(abs(x - center), axis=0), 1e-6)
    states = np.arcsinh((x - center) / scale)

    def kernel(a):
        distance = cdist(a, states) * np.sqrt(3 / a.shape[1])
        return (1 + distance) * np.exp(-distance) + a @ states.T / a.shape[1]

    mean = y.mean(0)
    coef = np.linalg.solve(kernel(states) + 0.05 * np.eye(len(x)), y - mean)
    return lambda rows: mean + kernel(np.arcsinh((rows - center) / scale)) @ coef


def _margin(y):
    return np.minimum(y[:, 0] - 2500.0, 2700 * (y[:, 1] - 0.85))


def _fit_battery(training):
    """Fit all admissible paths on calibration cells and estimate leave-cell-out errors."""
    probes, labels = zip(*training)
    y = np.vstack(labels)
    owner = np.repeat(np.arange(len(training)), [len(a) for a in labels])
    hf, lf, inv = (
        np.vstack([p[k] for p in probes]) for k in ("hf_eis", "lf_eis", "tri_soc_invariant")
    )
    baseline = np.array([p["cycle0_anchor"] for p in probes])
    anchor = baseline[:, 3:]
    origin = anchor.mean(0)
    # The LF branch is robust to an additive HF fixture. The invariant branch
    # adds a nonlinear SOC-shape term to the old broadband degradation law.
    views = [
        _features(hf),
        _features(lf),
        _features(lf - hf[:, :1]),
        _features(hf - anchor[owner]),
        _features(np.column_stack((lf, inv[:, :-1]))),
        _features(np.column_stack((lf, hf)) - baseline[owner]),
    ]
    models, errors, shared_sd = [], [], []
    valid = inv[:, -1].real > 0
    for j, x in enumerate(views):
        use = valid if j == 4 else np.ones(len(x), bool)
        x, target, group = x[use], y[use], owner[use]
        models.append(_degradation_map(x, target))
        held = np.empty_like(target)
        for k in range(len(training)):
            ix = group != k
            held[~ix] = _degradation_map(x[ix], target[ix])(x[~ix])
        residual = _margin(held) - _margin(target)
        means = np.array([residual[group == k].mean() for k in range(len(training))])
        shared_sd.append(float(np.std(means[group])))
        errors.append((abs(residual.mean()), np.std(residual - means[group])))
    # For T-optimal acquisition, fit the forward response of each probe as
    # capacity/SOH change. Under the fixture rival the HF offset reappears
    # at cycle zero, while the LF and SOC-shape traces retain their old state.
    reference = np.mean([a[0] for a in labels], axis=0, keepdims=True)
    forward = []
    for j in (0, 1, 4):
        use = valid if j == 4 else np.ones(len(y), bool)
        x = views[j][use]
        f = _degradation_map(y[use], x)
        scale = np.maximum(np.std(x - f(y[use]), axis=0), 1e-6)
        forward.append((f, f(reference), scale))
    return dict(
        forward=forward,
        models=models,
        errors=np.array(errors),
        shared=np.array(shared_sd),
        origin=origin,
        center=hf.mean(0),
        scale=abs(hf - hf.mean(0)).std(0) + 1e-4,
        anchor_sd=np.maximum(anchor.std(0), 1e-4),
        fixed_margin=float(np.median(abs(_margin(y)))),
    )


def calibrate(domain, data):
    """Fit once per split. No scoring labels or simulator state enter this interface."""
    if domain == "battery":
        return _fit_battery(data["training"])
    if domain == "twin":
        return _fit_randles(data)
    return dict(data)


def _battery(arm, n, c):
    ids = tuple(range(n))
    hf = yield Request("hf_eis", ids)
    models, errors = c["models"], c["errors"]
    plain = models[0](_features(hf))
    margin = abs(_margin(plain))
    # A high-frequency shape outside the clean calibration envelope makes
    # direct extrapolation unsafe even when the fitted margin is large.
    anomaly = np.max(abs(hf - c["center"]) / c["scale"], axis=1)
    alarm = anomaly > 5
    costs = MENUS["battery"]
    ref = costs["cycle0_anchor"]
    low = costs["lf_eis"]
    tri = costs["tri_soc_invariant"]

    def route(cost, k):
        return (cost, *errors[k], c["shared"][k])

    local = [route(0, 0), route(low, 1), route(low + tri, 4)]
    anchored = [route(0, 3), route(low, 5)]
    if arm.strategy == "fixed":
        buy, plan = _panel(np.full(n, c["fixed_margin"]), local, anchored, ref)
    elif arm.strategy == "myopic":
        # Compare the response to a broadband shift vs a fixture-only shift.
        # Each decision values the *full* reference price on its own.
        want = alarm | (margin < 1.645 * sum(errors[0]))
        contrasts = []
        for j, (forward, initial, sd) in enumerate(c["forward"]):
            alternative = _features(hf) if j == 0 else forward(plain)
            contrasts.append(np.linalg.norm((alternative - initial) / sd, axis=1))
        pick = _t_optimal(
            [contrasts[1], contrasts[0], contrasts[2]], 1.0, [[low], [ref], [low + tri]]
        )
        buy = bool(np.any(want & (pick == 1)))
        plan = np.where(want, np.choose(pick, [1, 3, 2]), 0)
    else:
        effective = np.where(alarm, 0.0, margin)
        buy, plan = _panel(effective, local, anchored, ref)
        if arm.strategy == "reference":
            buy = bool(np.any(alarm | (margin < 1.645 * sum(errors[0]))))
    anchor = (yield Request("cycle0_anchor")) if buy else None
    read_low = (plan == 1) | (plan == 2) | (plan == 4)
    if arm.strategy != "fixed":
        read_low |= alarm
    index = np.flatnonzero(read_low)
    # Once paid, the anchor is available for posterior refitting on every
    # checkup. The planner prices complete panels before seeing this signal.
    prediction = plain.copy()
    drift = False
    if anchor is not None and arm.vertical:
        prediction = models[3](_features(hf - anchor[3:]))
    promoted = False
    unknown = np.zeros(n, bool)
    if len(index):
        lf = yield Request("lf_eis", tuple(index.tolist()))
        broad = models[1](_features(lf))
        disagreement = abs(_margin(plain[index]) - _margin(broad))
        # Acquisition uses the same raw discrepancy even with both revisions disabled.
        investigate = plan[index] == 2
        if arm.strategy != "fixed":
            investigate |= disagreement > 2 * np.hypot(errors[0, 1], errors[1, 1])
        if investigate.any() and arm.strategy == "shared":
            # Re-plan after the LF cross-check. A common cycle-zero trace
            # can replace many local SOC sweeps when the discrepancy recurs.
            buy, follow = _panel(
                disagreement[investigate],
                [route(tri, 4)],
                [route(0, 5)],
                ref if anchor is None else 0,
            )
            investigate[investigate] = follow == 0
            if buy and anchor is None:
                anchor = yield Request("cycle0_anchor")
        elif arm.strategy == "reference" and anchor is None and investigate.any():
            anchor = yield Request("cycle0_anchor")
        if anchor is not None and arm.vertical:
            drift = bool(np.max(abs(anchor[3:] - c["origin"]) / c["anchor_sd"]) > 4)
        corrected = hf[index].copy()
        if drift:
            corrected -= anchor[3:] - c["origin"]
        shape = models[2](_features(lf - corrected[:, :1]))
        # Switch between clean and contaminated instruments by MAP. The
        # contaminated branch fits a free HF offset with a four-sigma prior.
        variance = errors[0, 1] ** 2 + errors[1, 1] ** 2
        score = disagreement**2 / variance
        contaminated = (score > score / 17 + np.log(17)) | alarm[index]
        if arm.vertical:
            drift |= bool(contaminated.any())
            prediction[index] = np.where(contaminated[:, None], broad, (broad + shape) / 2)
            if anchor is not None:
                anchored = models[5](_features(np.column_stack((lf, hf[index])) - anchor))
                prediction[index] = (prediction[index] + anchored) / 2
        else:
            prediction[index] = (shape + plain[index]) / 2
        if investigate.any():
            subset = index[investigate]
            inv = yield Request("tri_soc_invariant", tuple(subset.tolist()))
            valid = inv[:, -1].real > 0
            if arm.horizontal:
                alt = models[4](_features(np.column_stack((lf[investigate], inv[:, :-1]))))
                still_bad = abs(_margin(prediction[subset]) - _margin(broad[investigate]))
                revise = valid & (still_bad > 2 * errors[1, 1])
                promoted = bool(revise.any())
                prediction[subset[revise]] = alt[revise]
                unknown[subset] = ~valid & (still_bad > 3 * errors[1, 1])
    elif anchor is not None and arm.vertical:
        drift = bool(np.max(abs(anchor[3:] - c["origin"]) / c["anchor_sd"]) > 4)
    decisions = tuple(
        None if bad or (abs(q - 2500) <= 25 and soh >= 0.85) else bool(q >= 2500 and soh >= 0.85)
        for (q, soh), bad in zip(prediction, unknown, strict=True)
    )
    return Verdict(decisions, promoted, drift, bool(unknown.any()))


def _malus(c, crossed, anchor):
    """Joint MAP on a grid of rotations, profiling out an unknown scalar gain."""
    x, y = crossed.transpose(2, 0, 1)
    y = y - c["dark3"]
    passive = anchor is None
    full = c["brightness"] if passive else c["scale"] * (anchor - c["dark1"])
    prefix = "passive_" if passive else ""
    phase = np.deg2rad(np.arange(-90, 90))
    law = c["extinction"] + (1 - c["extinction"]) * np.cos(x[:, None] + phase[:, None]) ** 2
    nominal = full * law[:, 90]
    sd = np.hypot(c[prefix + "counts"], c[prefix + "sigma"] * nominal)
    rotated = law * (full / sd)[:, None]
    actual = y / sd
    gain = np.sum(rotated * actual[:, None], axis=2) / np.sum(rotated**2, axis=2)
    gain = np.maximum(gain, 0)
    residual = np.mean((actual[:, None] - rotated * gain[:, :, None]) ** 2, axis=2)
    best = residual.argmin(1)
    shift = phase[best]
    fixed = np.mean((actual - nominal / sd) ** 2, axis=1)
    moved = abs(shift) > c[prefix + "phase_floor"]
    attenuated = gain[:, 90] < c[prefix + "gain_floor"]
    outside = residual.min(1) > 2 * c[prefix + "alarm"]
    return moved, attenuated, outside, fixed, gain[:, 90]


def _optical(arm, n, c):
    ids = tuple(range(n))
    menu = MENUS["optical"]
    price = menu["upstream_vis1_anchor"]
    cross = menu["crossed_angle_malus"]

    # Gain uncertainties estimated on clean windows with and without vis_1.
    def spread(prefix):
        return (1 - c[prefix + "gain_floor"]) / ndtri(0.99)

    local = [(cross, 0, spread("passive_"), 0)]
    via = [(cross, 0, 0, spread(""))]
    anchor = None
    if arm.strategy == "fixed":
        buy, _ = _panel(np.full(n, 1 - c["passive_gain_floor"]), local, via, price)
    else:
        y = yield Request("single_vis3", ids)
        approx = c["brightness"] * (1 + c["extinction"]) / 2
        single_alarm = abs(y[:, 0] - c["dark3"] - approx) > approx
        if arm.strategy == "reference" and single_alarm.any():
            anchor = yield Request("upstream_vis1_anchor")
        repeat = yield Request("repeat_vis3", ids)
        # A single downstream count alone cannot identify absolute gain.
        if repeat is None:
            return Verdict((None,) * n, unknown=True)
        ratio = (np.column_stack((y, repeat)).mean(1) - c["dark3"]) / approx
        if arm.strategy == "myopic":
            # Rival detector attenuation vs rotation of equal mean brightness.
            contrast = abs(1 - ratio)
            # RMS separation of rotated and attenuated cos² curves over angle.
            phase = 2 * c["phase_floor"]
            angular = np.hypot(ratio - np.cos(phase), np.sin(phase)) / np.sqrt(2)
            best = _t_optimal(
                [contrast, angular], [[spread("")], [spread("passive_")]], [[price], [cross]]
            )
            buy = bool((best == 0).any())
        elif arm.strategy == "reference":
            buy = bool((abs(1 - ratio) > 1 - c["passive_gain_floor"]).any())
        else:
            buy, _ = _panel(abs(ratio - c["passive_gain_floor"]), local, via, price)
    if buy and anchor is None:
        anchor = yield Request("upstream_vis1_anchor")
    crossed = yield Request("crossed_angle_malus", ids)
    if crossed is None:
        return Verdict((None,) * n, unknown=True)
    fit = _malus(c, crossed, anchor)
    if anchor is None and arm.strategy != "fixed" and (fit[3] > c["passive_alarm"]).any():
        anchor = yield Request("upstream_vis1_anchor")
        fit = _malus(c, crossed, anchor)
    moved, attenuated, outside, _, _ = fit
    detector = attenuated & ~moved
    # Rotation is an in-family physical parameter. If detector repair is
    # disabled, a horizontal edit instead changes the transmission law.
    promote = arm.horizontal and bool(np.any(outside | (detector & (not arm.vertical))))
    reject = moved | (detector & (arm.vertical or arm.horizontal))
    decisions = tuple(None if bad else not failed for failed, bad in zip(reject, outside))
    diagnosis = tuple(
        "rotation" if m else "detector" if d and arm.vertical else "nominal"
        for m, d in zip(moved, detector)
    )
    return Verdict(
        decisions, promote, arm.vertical and bool(detector.any()), bool(outside.any()), diagnosis
    )


@dataclass(frozen=True)
class RandlesCPE:
    """Rs + Rct/(1 + (jw*tau)^p) + diffusion tail and optional slow mode."""

    tau: float
    exponent: float
    coefficients: np.ndarray
    slow: bool

    def evaluate(self, w):
        basis = [np.ones_like(w), 1 / (1 + (w * self.tau) ** self.exponent), 1 / np.sqrt(w)]
        if self.slow:
            basis.append(1 / (1 + 140 * w))
        return np.column_stack(basis) @ self.coefficients.T


def _fit_randles(data):
    """Project calibration spectra into the reduced grammar, with no DFN states."""
    w = 2j * np.pi * data["f"]
    high = data["high"]
    times = data["times"]
    laws = []
    for mode in ("healthy", "coupled"):
        z, voltage = data[mode]
        fitted = np.empty_like(z)
        for region in (high, ~high):
            best = np.inf
            for tau in np.geomspace(0.005, 0.05, 18):
                for exponent in (0.55, 0.65, 0.75, 0.85):
                    slow = mode == "coupled"
                    basis = RandlesCPE(tau, exponent, np.eye(3 + int(slow)), slow).evaluate(w)
                    a = np.vstack((basis.real, basis.imag))
                    b = np.vstack((z[region].real.T, z[region].imag.T))
                    theta = np.linalg.lstsq(a, b, rcond=None)[0].T
                    if (theta < 0).any():
                        continue
                    model = RandlesCPE(tau, exponent, theta, slow)
                    prediction = model.evaluate(w).T
                    loss = np.linalg.norm(z[region] - prediction)
                    if loss < best:
                        best = loss
                        fitted[region] = prediction
            if not np.isfinite(best):
                raise ValueError("No passive calibration fit in the Randles-CPE bank")
        # One stretched RC relaxation in the limiting law. A second slow
        # exponential is fitted to the residual under the plating alternative.
        if mode == "healthy":
            decay = np.exp(-((times / 65) ** 0.65))
            basis = np.column_stack((np.ones(len(times)), decay))
            vrp = (basis @ np.linalg.lstsq(basis[1:], voltage[:, 1:].T, rcond=None)[0]).T
        else:
            tail = np.exp(-times / 140)
            basis = np.column_stack((np.ones(len(times)), tail))
            residual = voltage - data["healthy"][1]
            vrp = (
                laws[0][1]
                + (basis @ np.linalg.lstsq(basis[1:], residual[:, 1:].T, rcond=None)[0]).T
            )
        laws.append((fitted, vrp))
    z0, v0 = laws[0]
    z1, v1 = laws[1]
    # The out-of-band model discrepancy is estimated *only* from calibration.
    sigma = np.maximum(0.00015, np.sqrt(np.mean(abs(z0 - data["healthy"][0]) ** 2, axis=0)))
    # Two calibration contrasts correct the reduced law's relaxation bias.
    # Taking the least early/late ratio admits any positive amplitude of the
    # calibrated stripping response, including across its three SOCs.
    baseline = data["healthy"][1]
    diff = data["coupled"][1][high] - baseline[high]
    min_ratio = float(np.min((diff[:, 1] - diff[:, 3]) / _drop(diff)))
    return dict(
        w=w,
        high=high,
        z0=z0,
        z1=z1,
        sigma=sigma,
        v0=v0,
        v1=v1,
        early0=baseline[:, 1] - baseline[:, 3],
        late0=_drop(baseline),
        min_ratio=min_ratio,
        pulse_sd=max(0.002, float(np.std(_drop(v0) - _drop(data["healthy"][1])))),
    )


def _drop(v):
    # Fixture-independent 30 to 300 s relaxation after switch-off.
    return v[..., 3] - v[..., 6]


def _kinetic_excess(v, i, c):
    """Separate an excess plateau from any amplitude of the calibrated mode."""
    late = _drop(v) - c["late0"][i]
    early = v[1] - v[3] - c["early0"][i]
    return {"late": float(late), "shape": float(c["min_ratio"] * late - early)}


def _propose(pilot, i, j, c):
    # Transfer the pilot's two signed predictions to the next operating point.
    # A positive shape interval excludes the whole amplitude-only family.
    width = 3 * c["pulse_sd"]
    intervals = {k: (v - width, v + width) for k, v in _kinetic_excess(pilot, i, c).items()}
    if intervals["shape"][0] <= 0 or intervals["late"][0] <= _drop(c["v1"][j]) - c["late0"][j]:
        return None
    return Proposal(
        "accelerated_stripping",
        "series_fixture",
        ("pulse_vrp", j),
        intervals,
        "warm_low_rate_sei",
        "outside_interval_or_missing",
    )


def _joint_map(z, c, standard, allow_fixture):
    """Profile linear SEI growth and shared series R,L for both switching laws.

    Gaussian shrinkage scales are 3 mOhm for SEI, 6 mOhm and 0.4 uH for
    the fixture. Independent standard rows constrain only the latter pair.
    """
    w, sd = c["w"], c["sigma"]
    scale = np.array([0.003, 0.006, 0.4e-6])
    a = np.column_stack((1 / (1 + w * 0.02), np.ones_like(w), w)) * scale
    if not allow_fixture:
        a[:, 1:] = 0
    residual = np.stack([z - c["z0"], z - c["z1"]])
    design = a / sd[:, None]
    y = residual / sd
    if standard is not None and allow_fixture:
        dummy = a.copy()
        dummy[:, 0] = 0
        design = np.vstack((design, dummy / 4e-5))
        y = np.concatenate((y, np.broadcast_to((standard - 0.01) / 4e-5, y.shape)), axis=-1)
    system = (design.conj().T @ design).real + np.eye(3)
    theta = (y @ design.conj()).real @ np.linalg.inv(system)
    score = np.sum(abs(y - theta @ design.T) ** 2, axis=-1) + np.sum(theta**2, axis=-1)
    state = theta * scale
    return score, state


def _twin(arm, n, c):
    ids = tuple(range(n))
    high = c["high"]
    menu = MENUS["twin"]
    price, pulse = menu["reference_standard"], menu["pulse_vrp"]
    hf = yield Request("hf_eis", ids)
    # Lock a fixed panel using the calibration gap before observing any residual.
    separation = abs(_drop(c["v1"]) - _drop(c["v0"]))
    sigma = float(np.linalg.norm(c["sigma"][3:]))
    hf_alarm = np.max(abs(hf - c["z0"][:, 3:]), axis=1) > 3 * sigma
    standard = None
    if arm.strategy == "reference" and hf_alarm.any():
        standard = yield Request("reference_standard")
        if standard is None:
            return Verdict((None,) * n, unknown=True)
    lf = yield Request("lf_eis", ids)
    z = np.column_stack((lf, hf))
    # Residual monitor compares phase excess at 10 kHz and diffusion at 10 mHz.
    inductive = abs(hf[:, -1].imag - c["z0"][:, -1].imag)
    slow = abs(lf[:, 0].imag - c["z0"][:, 0].imag)
    physical = high & (slow > 1.5 * c["sigma"][0])
    alarm = hf_alarm | physical | (inductive > 3 * c["sigma"][-1])
    need_pulse = np.zeros(n, bool)
    buy = False
    if arm.strategy == "myopic":
        # Discrimination between a free series path and the plating bank.
        # The standard distinguishes path offsets, the pulse distinguishes
        # electrochemical modes. Use the same physical observation if reused.
        z_gap = np.linalg.norm(hf - c["z0"][:, 3:], axis=1)
        opt = _t_optimal([z_gap, separation], [[sigma], [c["pulse_sd"]]], [[price], [pulse]])
        buy = bool(np.any(alarm & (opt == 0)))
        need_pulse = (alarm & (opt == 1)) | physical
    elif arm.strategy == "reference":
        buy = bool(alarm.any())
        need_pulse = physical
    else:
        # Shared design on residual R uncertainty. Compare buying local
        # relaxation tests with grounding the whole fixture once.
        fixed = arm.strategy == "fixed"
        uncertainty = float(np.linalg.norm(c["z1"] - c["z0"], axis=1).max())
        m = np.full(n, uncertainty) if fixed else np.where(alarm, sigma, 4 * uncertainty)
        # Convert residual voltage uncertainty to ohms at the protocol's
        # 1.2 C, 5 Ah high-rate pulse. Independent EIS and dummy components
        # each have 40 micro-ohm read noise on this simulator channel.
        pulse_amps = 1.2 * 5
        buy, plan = _panel(
            m,
            [(0.0, uncertainty, sigma, 0.0), (pulse, 0.0, c["pulse_sd"] / pulse_amps, 0.0)],
            [(0.0, 0.0, 4e-5, 4e-5)],
            price,
        )
        need_pulse = plan == 1
        if fixed:
            need_pulse |= high & (separation > c["pulse_sd"])
        elif physical.any():
            # One pilot tests a common high-rate mode. Keep a second, unobserved
            # sibling available for prospective verification of a new proposal.
            need_pulse[np.flatnonzero(physical)[0]] = True
    if buy and standard is None:
        standard = yield Request("reference_standard")
        if standard is None and arm.strategy != "fixed":
            return Verdict((None,) * n, unknown=True)
    index = np.flatnonzero(need_pulse)
    observed = (yield Request("pulse_vrp", tuple(index.tolist()))) if len(index) else None
    if buy and standard is None:
        return Verdict((None,) * n, unknown=True)
    scores, state = _joint_map(z, c, standard, arm.vertical)
    scores[1] += 2 * np.log(z.shape[1])  # extra mode penalty
    unknown = np.zeros(n, bool)
    if observed is not None:
        for k, model in enumerate((c["v0"], c["v1"])):
            scores[k, index] += ((_drop(observed) - _drop(model[index])) / c["pulse_sd"]) ** 2
        outside = _drop(observed) > _drop(c["v1"][index]) + 4 * c["pulse_sd"]
        unknown[index] = outside & high[index]
    # A switching numerical fit treats each decision separately. The full
    # revision restricts the additional mode to high rate and leaves the old
    # qualification on the low-rate branch unchanged.
    active = (scores[1] < scores[0]) & arm.horizontal
    coupled = arm.strategy == "shared"
    if coupled:
        active &= high
        if (active & need_pulse).any():
            active |= physical
        if unknown.any():
            unknown |= physical
            active[unknown] = False
    # Freeze calibration before considering the extra grammar production.
    # It cannot change a qualification already settled by the closed bank.
    fitted = state[active.astype(int), np.arange(n)]
    path_r = fitted[:, 1]
    if coupled:
        path_r = np.median(path_r)
    verified = False
    actual = None
    accelerated = np.zeros(n, bool)
    if arm.oracle and unknown.any() and physical.any():
        fresh = np.flatnonzero(unknown & ~need_pulse)
        if len(fresh):
            j = int(fresh[0])
            pilot = np.flatnonzero(unknown[index])[0]
            proposal = _propose(observed[pilot], index[pilot], j, c)
            if proposal is not None:
                check = yield Request("pulse_vrp", (j,), proposal)
                if check is not None:
                    actual = _kinetic_excess(check[0], j, c)
                    verified = all(
                        lo <= actual[k] <= hi for k, (lo, hi) in proposal.signed_intervals_v.items()
                    )
                if verified:
                    accelerated = unknown.copy()
                    active |= accelerated
                    unknown[:] = False
    qualified = (lf[:, -1].real - path_r <= 0.047) & ~(active & high)
    predictions = tuple(None if u else bool(q) for u, q in zip(unknown, qualified))
    modes = tuple(
        (
            "unknown"
            if u
            else (
                "accelerated_stripping"
                if fast
                else "plating" if a else "sei_growth" if s > 0.001 else "sei"
            )
        )
        for u, fast, a, s in zip(unknown, accelerated, active, fitted[:, 0])
    )
    repair = np.any(abs(fitted[:, 1]) > 0.002) or np.any(abs(fitted[:, 2]) > 1e-7)
    return Verdict(
        predictions, bool(active.any()), bool(repair), bool(unknown.any()), modes, verified, actual
    )
