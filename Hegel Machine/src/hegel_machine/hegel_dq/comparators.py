"""Offline policies. A learner receives calibration and paid arrays via send().

The policy has no handle to the benchmark, evaluator, data source or block ID.
Costs apply per checkup except for the final (common) probe of each menu.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.special import ndtri

from .nonlinear_renewal import (
    BoxSet,
    DecisionCertificate,
    LiveDepBlanket,
    ObligationSpec,
    PremiseRef,
    _fraction,
)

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
class GroundingCheck:
    """A paid reference reading and the result of checking its traceability."""

    values: np.ndarray
    grounded: bool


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

    def start_certificates(self, domain, scores, regimes=None):
        """Start a fresh block. Positive/negative scores accept/reject, zero abstains.

        The proof coordinates are the siblings' signed qualification margins
        after the physical fit. Each sign obligation is affine in one coordinate.
        The proof concerns reuse conditional on the supplied model and envelope.
        """
        self._scores = np.asarray(scores)
        self._keys = tuple(str(i) for i in range(len(scores)))
        self.blanket = None
        if self.strategy != "shared" or not (self.horizontal and self.vertical):
            return
        self.live_blanket_stats = dict(
            renewals=0,
            rebuilds=0,
            revocations=0,
            unaffected_preserved=0,
            group_hits=0,
            stale_reads=0,
            mid_revision_reads=0,
        )
        self._channel = PremiseRef("channel_evidence", domain, 0)
        certificates = []
        for i, key in enumerate(self._keys):
            # A twin law is shared within each rate regime. On the archives
            # a local state change need not revise the other checkups.
            regime = regimes[i] if regimes is not None else f"{domain}/{key}"
            deps = (PremiseRef("law", regime, 0), PremiseRef("guard", regime, 0), self._channel)
            certificates.append(
                DecisionCertificate(
                    key,
                    regime if regimes is not None else domain,
                    self._action(scores[i]),
                    "abstain",
                    deps,
                    (),
                    scores,
                    self._obligations(i, scores),
                    regime,
                    eligible=bool(scores[i] != 0),
                )
            )
        self.blanket = LiveDepBlanket(certificates)

    @staticmethod
    def _action(score):
        return "accept" if score > 0 else "reject" if score < 0 else "abstain"

    @staticmethod
    def _obligations(i, scores):
        grad = np.zeros(len(scores))
        grad[i] = 1 if scores[i] >= 0 else -1
        return (ObligationSpec("qualification", abs(scores[i]), grad, 0, 1),)

    def _commit(self, superseded, domains, scores, widths, *, structural=(), mechanism=None):
        stats = self.live_blanket_stats
        eligible = {k for k in self._keys if self.blanket.certificate(k).eligible}

        def rebuild(old):
            key = old.decision_id
            stats["mid_revision_reads"] += 1
            if self.blanket.read(key) != old.fallback_action:
                stats["stale_reads"] += 1
                raise RuntimeError("Revoked action readable during publication")
            i = int(key)
            if abs(scores[i]) <= widths[i]:
                return None
            return replace(
                old,
                action=self._action(scores[i]),
                eligible=True,
                anchor_theta=scores,
                obligations=self._obligations(i, scores),
                structural_hash=mechanism or old.structural_hash,
            )

        # Scope comes from the live premise index alone. A structural change
        # has no displacement envelope and hence forces fresh verification.
        rev = self.blanket.commit_revision(superseded, (), set(), domains, {}, rebuild)
        if structural and rev.affected != structural:
            raise RuntimeError("Structural dependency scope differs from the revised regime")
        stats["renewals"] += len(rev.renewed)
        stats["rebuilds"] += len(rev.rebuilt)
        stats["revocations"] += len(eligible & (rev.rebuilt | rev.abstained))
        stats["unaffected_preserved"] += len(eligible - rev.affected)
        stats["group_hits"] += len(rev.group_hits)

    def update_channel(self, scores, widths=None):
        """Revalidate from each original anchor, including any screening uncertainty."""
        scores = np.asarray(scores)
        widths = np.zeros_like(scores) if widths is None else np.asarray(widths)
        if self.blanket is None:
            self._scores = np.where(abs(scores) > widths, scores, 0)
            return
        domains = {}
        for key in self._keys:
            cert = self.blanket.certificate(key)
            by_anchor = domains.setdefault(cert.group_id, {})
            anchor = tuple(cert.anchor_theta)
            if anchor not in by_anchor:
                delta = [_fraction(s) - _fraction(a) for s, a in zip(scores, anchor, strict=True)]
                by_anchor[anchor] = BoxSet(delta, widths)
        self._commit([self._channel], domains, scores, widths)
        self._channel = replace(self._channel, version=self._channel.version + 1)

    def revise_law(self, mask, scores, mechanism):
        """No structural bridge is assumed. Rebuild only the affected regime."""
        if self.blanket is None:
            self._scores = np.where(mask, scores, self._scores)
            return
        keys = {str(i) for i in np.flatnonzero(mask)}
        if keys:
            # An unresolved contradiction suspends the guard. Only verified
            # replacements advance the law itself.
            refs = {
                p
                for k in keys
                for p in self.blanket.certificate(k).dep
                if p.kind == "guard" or (p.kind == "law" and scores[int(k)] != 0)
            }
            self._commit(
                refs, {}, scores, np.zeros_like(scores), structural=keys, mechanism=mechanism
            )

    def decisions(self):
        if self.blanket is None:
            return tuple(bool(s > 0) if s else None for s in self._scores)
        actions = {"accept": True, "reject": False, "abstain": None}
        return tuple(actions[self.blanket.read(k)] for k in self._keys)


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


def _battery_score(y):
    """Signed distance to qualification, with zero in the capacity indifference band."""
    q, soh = y.T
    health = 2700 * (soh - 0.85)
    capacity = np.maximum(q - 2525, 0) + np.minimum(q - 2475, 0)
    # SOH equality qualifies. Keep a strictly positive score at that boundary.
    return np.minimum(capacity, np.where(health == 0, np.spacing(0.85), health))


def _planning_margin(y):
    # Symmetric log-like scale with the protocol's 25 mAh transition width.
    # Very old cells far below threshold must not dominate near-boundary design.
    return np.arcsinh(_margin(y) / 25)


def _mahalanobis(z):
    """Fit a regularized joint Re/Im envelope on calibration spectra alone."""
    x = _features(z)
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    # Shrink the correlation matrix toward identity with p pseudo-observations.
    # This also handles the four cycle-zero references with p > n.
    standardized = (x - center) / scale
    n, p = x.shape
    precision = np.linalg.inv((standardized.T @ standardized + p * np.eye(p)) / (n + p))

    def distance(rows):
        delta = (_features(rows) - center) / scale
        return np.sqrt(np.sum((delta @ precision) * delta, axis=1))

    scores = distance(z)
    cutoff = max(np.quantile(scores, 0.99), scores.mean() + 3 * scores.std())
    return lambda rows: distance(rows) > cutoff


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
    # The LF branch is robust to an additive HF fixture. The invariant branch
    # adds a nonlinear SOC-shape term to the old broadband degradation law.
    views = [
        _features(hf),
        _features(lf),
        _features(lf - hf[:, :1]),
        _features(hf - anchor[owner]),
        _features(np.column_stack((lf, inv[:, :-1]))),
        _features(lf - baseline[owner, :3]),
        _features(np.column_stack((lf - baseline[owner, :3], inv[:, :3]))),
    ]
    models, errors, shared_sd, held_margins = [], [], [], []
    valid = inv[:, -1].real > 0
    for j, x in enumerate(views):
        use = valid if j in (4, 6) else np.ones(len(x), bool)
        x, target, group = x[use], y[use], owner[use]
        models.append(_degradation_map(x, target))
        held = np.empty_like(target)
        for k in range(len(training)):
            ix = group != k
            held[~ix] = _degradation_map(x[ix], target[ix])(x[~ix])
        if j == 3:
            # Include *all* three-way disagreements, including indifference.
            # This is a stopping heuristic within the calibrated HF envelope,
            # not a guarantee of coverage for future cells.
            scores = _battery_score(held)
            disagree = np.sign(scores) != np.sign(_battery_score(target))
            hf_guard = float(np.max(abs(scores[disagree]), initial=0.0))
        held_margins.append(_planning_margin(held))
        residual = held_margins[-1] - _planning_margin(target)
        means = np.array([residual[group == k].mean() for k in range(len(training))])
        shared_sd.append(float(np.std(means[group])))
        errors.append((abs(residual.mean()), np.std(residual - means[group])))
    # For T-optimal acquisition, fit the forward response of each probe as
    # capacity/SOH change. Under the fixture rival the HF offset reappears
    # at cycle zero, while the LF trace retains its old state.
    reference = np.mean([a[0] for a in labels], axis=0, keepdims=True)
    forward = []
    for x in views[:2]:
        f = _degradation_map(y, x)
        scale = np.maximum(np.std(x - f(y), axis=0), 1e-6)
        forward.append((f, f(reference), scale))
    # Cross-band and invariant contrasts need their own paired error scales.
    # The two estimates for each contrast always exclude the same cell.
    cutoffs = []
    for inc, cross, alt in ((0, 1, 4), (3, 5, 6)):
        incumbent = held_margins[inc]
        cutoffs.append(
            (
                np.quantile(abs(incumbent - held_margins[cross]), 0.90),
                np.quantile(abs(incumbent[valid] - held_margins[alt]), 0.90),
            )
        )
    return dict(
        forward=forward,
        models=models,
        errors=np.array(errors),
        shared=np.array(shared_sd),
        hf_alarm=_mahalanobis(hf),
        corrected_alarm=_mahalanobis(hf - anchor[owner]),
        hf_guard=hf_guard,
        lf_alarm=_mahalanobis(lf),
        fixture_alarm=_mahalanobis(anchor),
        baseline_alarm=_mahalanobis(baseline[:, :3]),
        cutoffs=cutoffs,
        fixed_margin=float(np.median(abs(_planning_margin(y)))),
    )


def calibrate(domain, data):
    """Fit once per split. No scoring labels or simulator state enter this interface."""
    if domain == "battery":
        return _fit_battery(data["training"])
    if domain == "twin":
        # Freeze the six-point fit before extending the evaluation horizon.
        # Additional visits to a point must not reweight calibration or noise.
        fit = _fit_randles(data)
        if "operating_points" in data:
            for field in ("high", "z0", "z1", "v0", "v1", "early0", "late0"):
                fit[field] = fit[field][data["operating_points"]]
        return fit
    return dict(data)


def _battery(arm, n, c):
    hf = yield Request("hf_eis", tuple(range(n)))
    models, errors = c["models"], c["errors"]
    plain = models[0](_features(hf))
    arm.start_certificates("battery", _battery_score(plain))
    margin = abs(_planning_margin(plain))
    alarm = c["hf_alarm"](hf)
    costs = MENUS["battery"]
    ref, low, tri = costs["cycle0_anchor"], costs["lf_eis"], costs["tri_soc_invariant"]

    def route(cost, k):
        return (cost, *errors[k], c["shared"][k])

    local = [route(0, 0), route(low, 1), route(low + tri, 4)]
    anchored = [route(0, 3), route(low, 5), route(low + tri, 6)]
    fixed = arm.strategy == "fixed"
    screen = errors[0, 0] + ndtri(0.95) * np.hypot(errors[0, 1], c["shared"][0])
    want = alarm | (margin <= screen)
    if fixed:
        buy, plan = _panel(np.full(n, c["fixed_margin"]), local, anchored, ref)
    elif arm.strategy == "myopic":
        # Each decision values the full reference price on its own. If one
        # buys it, all may use its actual reading in the subsequent screen.
        contrasts = []
        for j, (forward, initial, sd) in enumerate(c["forward"]):
            alternative = _features(hf) if j == 0 else forward(plain)
            contrasts.append(np.linalg.norm((alternative - initial) / sd, axis=1))
        pick = _t_optimal([contrasts[1], contrasts[0]], 1.0, [[low], [ref]])
        buy = bool(np.any(want & (pick == 1)))
        plan = np.where(want, np.choose(pick, [1, 3]), 0)
    else:
        buy, plan = _panel(np.where(alarm, 0.0, margin), local, anchored, ref)
        if arm.strategy == "reference":
            buy = bool(want.any())

    anchor = (yield Request("cycle0_anchor")) if buy else None
    incumbent = plain
    fixture = broadband = False
    read_low = np.isin(plan, [1, 2, 4, 5])
    if buy:
        # Test the two bands separately. A fixture error in HF cannot explain
        # a shifted LF reference or a persistent shift in LF degradation.
        corrected = hf - anchor[3:]
        residual_alarm = c["corrected_alarm"](corrected)
        # Attribute a common fixture fault only if reference subtraction
        # restores the majority of the checkups to their calibrated envelope.
        fixture = bool(
            c["fixture_alarm"](anchor[None, 3:])[0]
            and alarm.mean() > 0.5
            and residual_alarm.mean() < 0.5
        )
        broadband = bool(c["baseline_alarm"](anchor[None, :3])[0])
        incumbent = models[3](_features(corrected))
        if not fixed:
            # Resolve local requests against the paid anchor. Escalate outside
            # calibration support or inside the worst held-cell decision miss.
            uncertain = abs(_battery_score(incumbent)) <= c["hf_guard"]
            read_low = broadband | residual_alarm | uncertain
    elif not fixed:
        read_low |= alarm
    index = np.flatnonzero(read_low)
    prediction = incumbent.copy() if arm.vertical else plain.copy()
    unknown = np.zeros(n, bool)
    revise = np.zeros(n, bool)
    if len(index):
        lf = yield Request("lf_eis", tuple(index.tolist()))
        # Retain the calibrated HF incumbent through both independent tests.
        # Switching a prediction to LF must never erase the residual.
        low_view = lf - anchor[:3] if buy else lf
        broad = models[5 if buy else 1](_features(low_view))
        hf_margin = _planning_margin(incumbent[index])
        residual = abs(hf_margin - _planning_margin(broad))
        cross_cut = c["cutoffs"][int(buy)][0]
        persistent = (broadband | c["lf_alarm"](lf)) & (residual > cross_cut)
        if arm.vertical:
            prediction[index] = broad
            prediction[index[persistent]] = incumbent[index[persistent]]
        else:
            shape = models[2](_features(lf - hf[index, :1]))
            prediction[index] = (shape + plain[index]) / 2
        arm.update_channel(_battery_score(prediction))
        investigate = np.isin(plan[index], [2, 5]) if fixed else persistent
        if investigate.any():
            subset = index[investigate]
            inv = yield Request("tri_soc_invariant", tuple(subset.tolist()))
            valid = inv[:, -1].real > 0
            if arm.horizontal:
                # The anchored alternative uses the LF part of the guarded
                # 20/50/80% SOC invariant, independent of the HF instrument.
                unknown[subset] = ~valid & persistent[investigate]
                valid &= persistent[investigate]
                if valid.any():
                    rows = subset[valid]
                    anchored_fit = buy and arm.vertical
                    shape = inv[valid, :3] if anchored_fit else inv[valid, :-1]
                    spectrum = low_view if anchored_fit else lf
                    x = np.column_stack((spectrum[investigate][valid], shape))
                    alt = models[6 if anchored_fit else 4](_features(x))
                    baseline = incumbent if arm.vertical else plain
                    still_bad = abs(_planning_margin(baseline[rows]) - _planning_margin(alt))
                    invariant_cut = c["cutoffs"][int(anchored_fit)][1]
                    accept = still_bad > invariant_cut
                    revise[rows] = accept
                    prediction[rows[accept]] = alt[accept]
    elif buy and arm.vertical:
        arm.update_channel(_battery_score(prediction))
    if (revise | unknown).any():
        scores = _battery_score(prediction)
        scores[unknown] = 0
        arm.revise_law(revise | unknown, scores, "soc_shape_degradation")
    return Verdict(
        arm.decisions(), bool(revise.any()), arm.vertical and fixture, bool(unknown.any())
    )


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
    phase_margin = 1 - abs(shift) / c[prefix + "phase_floor"]
    outside = residual.min(1) > 2 * c[prefix + "alarm"]
    return phase_margin, gain[:, 90], outside


def _optical(arm, n, c):
    ids = tuple(range(n))
    menu = MENUS["optical"]
    price = menu["upstream_vis1_anchor"]
    cross = menu["crossed_angle_malus"]
    radius = c["passive_gain_radius"]

    def ground_panel(size, cost):
        # With an unresolved scale, changing source intensity by one margin
        # can be hidden completely by reciprocal detector gain. Charge that
        # bias to the local path. Both paths require the same angular design.
        local = [(cost, radius, radius / ndtri(0.99), 0)]
        via = [(cost, 0, 0, c["gain_radius"] / ndtri(0.99))]
        buy, _ = _panel(np.full(size, radius), local, via, price)
        return buy

    reference = None
    fixed = arm.strategy == "fixed"
    if fixed:
        buy = ground_panel(n, cross)
        if buy:
            reference = yield Request("upstream_vis1_anchor")
    else:
        y = yield Request("single_vis3", ids)
        counts = y[:, 0] - c["dark3"]
        initial = np.minimum(counts - c["single_floor"], c["single_ceiling"] - counts)
        arm.start_certificates("optical", initial / c["brightness"])
        # A shared path is cleared only if every sibling has strict headroom.
        if (initial > 0).all():
            return Verdict(arm.decisions(), diagnosis=("nominal",) * n)
        if arm.strategy == "reference":
            reference = yield Request("upstream_vis1_anchor")

    # Only the crossed design separates phase from amplitude. A repeat at
    # unknown illumination adds no independent identifying contrast.
    crossed = yield Request("crossed_angle_malus", ids)
    x = crossed[:, :, 0]
    basis = np.stack((np.ones_like(x), np.cos(2 * x), np.sin(2 * x)), axis=-1)
    deficient = np.linalg.matrix_rank(basis) < 3
    phase, product, outside = _malus(c, crossed, None)
    moved = (phase < 0) & ~deficient
    amplitude = 1 - abs(product - 1) / radius
    if fixed:
        arm.start_certificates("optical", amplitude)
    # Without a traceable upstream flux, the product g * source is unchanged
    # under (g, source) -> (c*g, source/c), even in a full-rank sweep.
    ambiguous = deficient | (~moved & (amplitude <= 0))
    if not fixed and reference is None and ambiguous.any():
        if arm.strategy == "myopic" or ground_panel(int(ambiguous.sum()), 0):
            reference = yield Request("upstream_vis1_anchor")
    grounded = reference is not None and reference.grounded
    source = np.ones(n)
    gain = product
    if grounded:
        flux = (reference.values - c["dark1"]).mean(1) / c["source_mean"]
        source = 1 - abs(flux - 1) / c["source_radius"]
        _, gain, outside = _malus(c, crossed, reference.values)
    gauge = deficient | (ambiguous & (not grounded))
    unknown = gauge | outside | (source == 0)
    physical = moved | (source < 0)
    detector = (amplitude < 0) & ~physical & ~unknown

    # A vertical-only fit has no physical rotation parameter. It absorbs
    # angular attenuation into a scalar gain. An independent upstream shift
    # still disqualifies the source, even after a downstream recalibration.
    repair = arm.vertical & (detector | (moved & (not arm.horizontal))) & ~unknown
    corrected = np.divide(product, gain, out=product.copy(), where=repair & (gain > 0))
    channel = np.minimum(source, 1 - abs(corrected - 1) / radius)
    channel[unknown] = 0
    arm.update_channel(channel)
    # With detector correction disabled, the horizontal-only model attributes
    # a failed transmission test to the law itself.
    revise = arm.horizontal & (physical | (detector & (not arm.vertical))) & ~unknown
    if revise.any():
        arm.revise_law(
            revise, np.where(revise, np.minimum(channel, phase), channel), "shifted_path"
        )
    diagnosis = np.select(
        [gauge, unknown, moved & arm.horizontal, source < 0, repair, amplitude < 0],
        ["gauge_ambiguous", "unidentified", "rotation", "source", "detector", "transmission"],
        default="nominal",
    )
    return Verdict(
        arm.decisions(),
        bool(revise.any()),
        bool(repair.any()),
        bool(unknown.any()),
        tuple(diagnosis.tolist()),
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


def _joint_map(z, c, standard, allow_fixture, rows):
    """Profile linear SEI growth and shared series R,L for both switching laws.

    Gaussian shrinkage scales are 3 mOhm for SEI, 6 mOhm and 0.4 uH for
    the fixture. Independent standard rows constrain only the latter pair.
    """
    w, sd = c["w"], c["sigma"]
    scale = np.array([0.003, 0.006, 0.4e-6])
    a = np.column_stack((1 / (1 + w * 0.02), np.ones_like(w), w)) * scale
    if not allow_fixture:
        a[:, 1:] = 0
    residual = np.stack([z - c["z0"][rows], z - c["z1"][rows]])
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


def _scale_ambiguity(hf, lf, rows, dummy, c):
    """Profile the ungrounded series count k and voltage gain g.

    The local dummy, EIS and open-circuit relaxation all scale as k*g.
    Compare the physical 0.1 Hz decision under two observationally equivalent
    factorizations. Outside the calibrated bank no certificate is issued.
    """
    product = np.median(dummy.real) / 0.01
    if product <= 0:
        raise ValueError("Nonpositive reference scale")
    residual = abs(hf / product - c["z0"][:, 3:]) / c["sigma"][3:]
    supported = np.max(residual, axis=1) < 3
    resistance = c["z0"][:, 2].real.copy()
    resistance[rows] = lf[:, -1].real / product
    supported[rows] &= np.max(abs(lf / product - c["z0"][rows, :3]) / c["sigma"][:3], axis=1) < 3
    margins = 0.047 - np.array([[1], [2]]) * resistance
    ambiguous = np.sign(margins[0]) != np.sign(margins[1])
    return np.where(supported & ~ambiguous, margins[0], 0), ambiguous


def _twin(arm, n, c):
    ids = tuple(range(n))
    high = c["high"]
    menu = MENUS["twin"]
    price, pulse = menu["reference_standard"], menu["pulse_vrp"]
    fixed = arm.strategy == "fixed"
    prior = 0.047 - c["z0"][:, 2].real
    regimes = tuple("high_rate_sei" if h else "warm_low_rate_sei" for h in high)
    arm.start_certificates("twin", prior, regimes)
    separation = abs(_drop(c["v1"]) - _drop(c["v0"]))
    sigma = float(np.linalg.norm(c["sigma"][3:]))
    hf = yield Request("hf_eis", ids)
    gap = hf - c["z0"][:, 3:]
    hf_alarm = np.max(abs(gap) / c["sigma"][3:], axis=1) >= 3
    # Transport the series offset to 0.1 Hz only inside the clean HF envelope.
    # Require a strictly positive lower margin after charging the calibrated
    # model discrepancy and the largest residual across the three HF bands.
    screen = prior - np.median(gap.real, axis=1)
    widths = 3 * c["sigma"][2] + np.max(abs(gap), axis=1)
    arm.update_channel(screen, widths)
    safe = np.array([d is True for d in arm.decisions()])
    read_low = high | (prior <= 3 * c["sigma"][2]) if fixed else high | hf_alarm | ~safe
    rows = np.flatnonzero(read_low)
    reference = None
    if arm.strategy == "reference" and hf_alarm.any():
        reference = yield Request("reference_standard")
    lf = yield Request("lf_eis", tuple(rows.tolist()))
    z = np.column_stack((lf, hf[rows]))
    slow = abs(lf[:, 0].imag - c["z0"][rows, 0].imag)
    physical = np.zeros(n, bool)
    physical[rows] = high[rows] & (slow > 1.5 * c["sigma"][0])
    alarm = hf_alarm | physical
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
        if not fixed and physical.any():
            # One pilot tests a common high-rate mode. Keep a second, unobserved
            # sibling available for prospective verification of a new proposal.
            need_pulse[np.flatnonzero(physical)[0]] = True
    if buy and reference is None:
        reference = yield Request("reference_standard")
    if reference is not None and not reference.grounded:
        margins, ambiguous = _scale_ambiguity(hf, lf, rows, reference.values, c)
        arm.update_channel(margins)
        modes = tuple(
            "scale_gauge" if a else "unresolved" if m == 0 else "sei"
            for a, m in zip(ambiguous, margins)
        )
        return Verdict(arm.decisions(), unknown=bool((margins == 0).any()), diagnosis=modes)
    index = np.flatnonzero(need_pulse)
    observed = (yield Request("pulse_vrp", tuple(index.tolist()))) if len(index) else None
    # Fit only paid spectra. No pseudo-LF samples for renewed low-rate siblings.
    standard = reference.values if reference is not None else None
    scores = np.zeros((2, n))
    state = np.zeros((2, n, 3))
    scores[:, rows], state[:, rows] = _joint_map(z, c, standard, arm.vertical, rows)
    scores[1, rows] += 2 * np.log(z.shape[1])  # extra mode penalty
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
    path_r = fitted[:, 1].copy()
    if coupled:
        path_r[:] = np.median(path_r[rows])
    elif standard is not None and arm.vertical:
        path_r[~read_low] = np.median(standard.real) - 0.01
    # First publish the raw LF evidence. A fixture update moves the signed
    # impedance margins by +R without superseding either physical law.
    margins = screen.copy()
    margins[rows] = 0.047 - lf[:, -1].real
    # A sibling without a paid LF reading retains its screening error budget.
    arm.update_channel(margins, np.where(read_low, 0, widths))
    if arm.vertical:
        margins += path_r
        path_l = fitted[:, 2].copy()
        if coupled:
            path_l[:] = np.median(path_l[rows])
        elif standard is not None:
            path_l[~read_low] = standard[-1].imag / c["w"][-1].imag
        corrected = gap - path_r[:, None] - path_l[:, None] * c["w"][3:]
        widths = 3 * c["sigma"][2] + np.max(abs(corrected), axis=1)
        arm.update_channel(margins, np.where(read_low, 0, widths))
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
                actual = _kinetic_excess(check[0], j, c)
                verified = all(
                    lo <= actual[k] <= hi for k, (lo, hi) in proposal.signed_intervals_v.items()
                )
                if verified:
                    accelerated = unknown.copy()
                    active |= accelerated
                    unknown[:] = False
    # The new mode disqualifies high-rate operation even at low resistance.
    # A failed structural check suspends the same regime pending verification.
    if (high & (active | unknown)).any():
        revised = np.where(active & high, -abs(margins), margins)
        mechanism = "accelerated_stripping" if verified else "plating"
        arm.revise_law(high, np.where(unknown, 0, revised), mechanism)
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
        arm.decisions(),
        bool(active.any()),
        bool(repair),
        bool(unknown.any()),
        modes,
        verified,
        actual,
    )
