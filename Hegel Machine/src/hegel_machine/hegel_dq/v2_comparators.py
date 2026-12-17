"""Independent, offline campaign policies and development audits for Phase 1 v2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from math import fsum
from typing import Callable, Literal, Protocol

import numpy as np
from scipy.special import logsumexp, ndtr

from . import comparators as v1
from . import coupled_benchmark as cb
from .run_phase1_dev import _clusters, _validate_dev
from .v2_boundaries import PanelPlan, buy_explanation, cost_sensitive_panel
from .v2_protocol import (
    ActionDecision,
    ChronologicalChannel,
    ChronologicalProbeEvent,
    ExplanationReport,
    PredictiveCommitment,
    TransferPlan,
    V2Verdict,
    action_loss,
    brier_score,
    clopper_pearson_upper,
    decide_from_uncertainty_set,
    decompose_v1_domain,
    dev_data_dir,
    matched_coverage_risk,
    multi_tariff_loss,
    paired_cluster_bootstrap,
)

# Conversion for physical campaigns only. The analytical experiments take
# tariffs directly in decision loss units.
_ERROR_PRICE = 24.0


@dataclass(frozen=True)
class _Relaxation:
    """Allowed grammar production for the high-rate excess over the limiting law."""

    family: Literal["exponential", "stretched"]
    tau_s: float

    def contrasts(self):
        power = 1.0 if self.family == "exponential" else 0.65
        return -np.diff(np.exp(-((np.array([1, 30, 300]) / self.tau_s) ** power)))


def _grammar_proposal(pilot, i, j, c):
    """Fit a nonnegative continuous amplitude for each of 16 typed kernels."""
    excess = v1._kinetic_excess(pilot, i, c)
    observed = np.array([c["min_ratio"] * excess["late"] - excess["shape"], excess["late"]])
    fits = []
    for family in ("exponential", "stretched"):
        for tau in (10, 20, 40, 60, 90, 120, 180, 360):
            model = _Relaxation(family, tau)
            basis = model.contrasts()
            fit = basis * max(0.0, observed @ basis / (basis @ basis))
            fits.append((np.linalg.norm(fit - observed), model, fit))
    error, model, (early, late) = min(fits, key=lambda item: item[0])
    width = 3 * c["pulse_sd"]
    shape = c["min_ratio"] * late - early
    if error > width or shape <= width or late - width <= v1._drop(c["v1"][j]) - c["late0"][j]:
        return None, None
    proposal = v1.Proposal(
        "accelerated_stripping",
        "series_fixture",
        ("pulse_vrp", j),
        {"late": (late - width, late + width), "shape": (shape - width, shape + width)},
        "warm_low_rate_sei",
        "outside_interval_or_missing",
    )
    return proposal, model


def _twin_posterior(c, z, standard, pulses, *, planning=False):
    """Integrate one Gaussian R,L fixture and local switching Randles models.

    Quadrature is conditional on the paid standard. Its likelihood is consumed
    once by the conjugate update, never in a per-sibling spectral residual.
    """
    w = c["w"]
    sd = np.array([0.006, 4e-7])
    mean = np.zeros(2)
    if standard is not None:
        sd = (sd**-2 + np.array([len(w), w.imag @ w.imag]) / 4e-5**2) ** -0.5
        score = np.array([(standard.real - 0.01).sum(), standard.imag @ w.imag])
        mean = sd**2 * score / 4e-5**2
    nodes, weights = np.polynomial.hermite.hermgauss(11)
    r, inductance = mean[:, None] + (sd * np.sqrt(2))[:, None] * nodes
    paths = (r[:, None, None] + inductance[:, None] * w).reshape(-1, len(w))
    log_mass = np.log(np.outer(weights, weights).ravel() / np.pi)
    # Integrate the continuous SEI increment N(0, .003^2) by a rank-one
    # covariance update. The inadequate model has broad independent errors.
    basis = 0.003 / (1 + 0.02 * w) / c["sigma"]
    norm = 1 + np.vdot(basis, basis).real
    scores = []
    for model in (c["z0"], c["z1"], None):
        data = (z - (c["z0"] if model is None else model))[:, None, :] - paths
        residual = data / c["sigma"]
        if model is None:
            scores.append(-0.5 * np.sum(abs(residual / 8) ** 2, axis=2) - 2 * len(w) * np.log(8))
        else:
            gain = (residual @ basis.conj()).real
            scores.append(
                -0.5 * (np.sum(abs(residual) ** 2, axis=2) - gain**2 / norm + np.log(norm))
            )
    likelihood = np.stack(scores, axis=2)
    centers = np.zeros((len(z), 3))
    centers[:, 1] = v1._drop(c["v1"]) - v1._drop(c["v0"])
    variances = np.tile(np.array([0.001, 0.004, 0.05]) ** 2, (len(z), 1))
    for i, pulse in pulses.items():
        late = v1._kinetic_excess(pulse, i, c)["late"]
        # Gaussian prior on continuous excess relaxation amplitude within
        # each family. Integrate before updating the mechanism probabilities.
        loc, var = centers[i], variances[i]
        total = var + c["pulse_sd"] ** 2
        likelihood[i] -= 0.5 * ((late - loc) ** 2 / total + np.log(total))
        centers[i] = loc + var / total * (late - loc)
        variances[i] = c["pulse_sd"] ** 2 * var / total
    fixture, joint = _posterior_weights(
        log_mass, np.zeros_like(log_mass), np.log([0.70, 0.28, 0.02]), likelihood
    )
    mechanism = joint.sum(axis=1)
    resistance = float(fixture @ paths[:, 0].real)
    variance = float(fixture @ (paths[:, 0].real - resistance) ** 2)
    # P(disqualified, b | data), keeping the dependence of z on b.
    p_r = ndtr((z[:, 2, None].real - paths[:, 0].real - 0.047) / 4e-5)
    failed = (joint[:, :, 1] + 0.5 * joint[:, :, 2]) * c["high"][:, None]
    mass = failed + (fixture - failed) * p_r
    probability = np.clip(mass.sum(axis=1), 0, 1)
    if planning:
        # Bins of the two sufficient statistics of the noisy standard.
        # The signal is shared, so the same outcome conditions every sibling.
        def bins(grid, noise):
            edges = np.r_[-np.inf, (grid[1:] + grid[:-1]) / 2, np.inf]
            return np.diff(ndtr((edges - grid[:, None]) / noise), axis=1)

        signals = np.kron(
            bins(r, 4e-5 / np.sqrt(len(w))), bins(inductance, 4e-5 / np.linalg.norm(w.imag))
        )
        return reference_risks(fixture, mass, signals)
    kinetic, predictions = [], []
    for i, weights in enumerate(mechanism):
        mode = weights.argmax()
        point = centers[i, mode]
        radius = 1.96 * np.sqrt(variances[i, mode])
        kinetic.append({"late": (float(point - radius), float(point + radius))})
        # Moment-matched predictive interval for an independent repeat,
        # including read noise and uncertainty between mechanism families.
        mu = weights @ centers[i]
        var = weights @ (variances[i] + (centers[i] - mu) ** 2) + c["pulse_sd"] ** 2
        width = 1.96 * np.sqrt(var)
        predictions.append(
            PredictiveCommitment(
                f"repeat_pulse_vrp/{i}",
                {"late": (float(mu - width), float(mu + width))},
                "outside_interval_or_missing",
                "warm_low_rate_sei",
            )
        )
    return resistance, np.sqrt(variance), mechanism, kinetic, predictions, probability


def _gauge_abstention(n, cost):
    # Two spectral panels followed by a standard or a panel of local pulses.
    action = ActionDecision("defer", 0.5, (-1, 1), 3.0, True)
    report = ExplanationReport("scale_gauge", {}, {}, False, True)
    return V2Verdict((action,) * n, (report,) * n, (), None, _cost(cost))


def _twin(policy, n, c, rho=None):
    """Paid HF/LF panel with a shared standard or local waveform workup."""
    ids = tuple(range(n))
    high = c["high"]
    menu = v1.MENUS["twin"]
    price = menu["reference_standard"] if rho is None else rho * menu["pulse_vrp"]
    fixed = policy.strategy == "fixed"
    numerical = policy.strategy in ("joint", "myopic", "reference", "fixed")
    check = (yield v1.Request("reference_standard")) if policy.strategy == "reference" else None
    hf = yield v1.Request("hf_eis", ids)
    lf = yield v1.Request("lf_eis", ids)
    cost = n * (menu["hf_eis"] + menu["lf_eis"])
    alarm = np.max(abs(hf - c["z0"][:, 3:]) / c["sigma"][3:], axis=1) >= 3
    physical = high & (abs(lf[:, 0].imag - c["z0"][:, 0].imag) > 1.5 * c["sigma"][0])
    # Resolving a suspect series path locally costs a pulse at each site.
    # A separate kinetic test may still be needed after grounding.
    candidates = tuple(np.flatnonzero(physical).tolist())
    requested = high.copy() if fixed else physical.copy()
    if not numerical:
        requested[:] = False
        if candidates:
            requested[candidates[0]] = True
    # A fixed design must cover all possible alarms. Only pulses not
    # already scheduled for kinetic discrimination can be saved.
    workup = np.ones(n, bool) if fixed else alarm
    local = np.where(workup & ~requested, menu["pulse_vrp"], 0.0)
    via = np.zeros(n)
    if policy.strategy in ("joint", "myopic"):
        risk, grounded_risk = _twin_posterior(c, np.column_stack((lf, hf)), None, {}, planning=True)
        local = list(zip(local, _ERROR_PRICE * risk, strict=True))
        via = list(zip(via, _ERROR_PRICE * grounded_risk, strict=True))
    buy = policy.vertical and policy.rollout(local, via, price).buy_reference
    standard = None
    if buy:
        if check is None:
            check = yield v1.Request("reference_standard")
        cost += price
        if not check.grounded:
            return _gauge_abstention(n, cost)
        standard = check.values

    if not buy:
        requested |= workup
    indices = tuple(np.flatnonzero(requested).tolist())
    pulses = {}
    if indices:
        raw = yield v1.Request("pulse_vrp", indices)
        pulses = dict(zip(indices, raw, strict=True))
        cost += len(pulses) * menu["pulse_vrp"]
        if standard is None:
            # A series path drops out at open circuit. If the paid relaxed
            # voltages jointly leave the calibrated single-cell envelope,
            # the common voltage gain and series count cannot be separated.
            # Never consult an unpaid dummy (even its grounding flag).
            volts = raw[:, -1]
            limits = np.stack((c["v0"], c["v1"]))[:, list(indices), -1]
            width = 3 * c["pulse_sd"]
            if np.all(volts > limits.max(0) + width) or np.all(volts < limits.min(0) - width):
                return _gauge_abstention(n, cost)

    actions, explanations, commitments = [], [], []
    if numerical:
        resistance, spread, probs, estimates, commitments, probability = _twin_posterior(
            c, np.column_stack((lf, hf)), standard, pulses
        )
    else:
        resistance = 0.0 if standard is None else float(standard.real.mean() - 0.01)
        spread = 0.0 if standard is None else 4e-5 / np.sqrt(len(standard))
    # Only the two structural baselines may try an additional production.
    # The verifier receives the signed commitment before opening the target.
    family, kinetics, verified = "sei", {}, False
    decision_time = float(2 + buy + bool(indices))
    if not numerical and candidates:
        i = candidates[0]
        abnormal = v1._drop(pulses[i]) > v1._drop(c["v1"][i]) + 4 * c["pulse_sd"]
        family = "unknown" if abnormal else "plating"
        fresh = [j for j in candidates if j not in pulses]
        if abnormal and fresh and policy.strategy in ("template", "grammar"):
            j = fresh[0]
            if policy.strategy == "template":
                proposal, kernel = v1._propose(pulses[i], i, j, c), None
            else:
                proposal, kernel = _grammar_proposal(pulses[i], i, j, c)
            if proposal is not None:
                commitments.append(
                    PredictiveCommitment(
                        f"pulse_vrp/{j}",
                        proposal.signed_intervals_v.copy(),
                        proposal.falsifier,
                        proposal.preserved,
                    )
                )
                waveform = yield v1.Request("pulse_vrp", (j,), proposal)
                cost += menu["pulse_vrp"]
                decision_time += 1
                actual = v1._kinetic_excess(waveform[0], j, c)
                verified = all(
                    lo <= actual[k] <= hi for k, (lo, hi) in commitments[0].signed_intervals.items()
                )
                if verified:
                    family = proposal.mechanism
                    kinetics = proposal.signed_intervals_v.copy()
                    if kernel:
                        family += "/" + kernel.family
                        kinetics["tau_s"] = (kernel.tau_s, kernel.tau_s)
    for i in ids:
        margin = float(0.047 - lf[i, -1].real + resistance)
        noise = np.hypot(4e-5, spread)
        p_r = float(ndtr(-margin / noise))
        if numerical:
            mode = int(probs[i].argmax())
            label = ("sei", "plating", "unknown")[mode]
            kinetic = estimates[i]
            p = float(probability[i])
        else:
            label = family if physical[i] and policy.horizontal else "sei"
            kinetic = kinetics.copy() if label != "sei" else {}
            p_mode = {"sei": 0.0, "unknown": 0.5}.get(label, 1.0)
            p = 1 - (1 - p_r) * (1 - p_mode)
        unknown = label == "unknown"
        # The resistance endpoint alone can disqualify an operating point
        # even if no mechanism survived the waveform check.
        lo, hi = margin - 1.96 * noise, margin + 1.96 * noise
        if unknown or 0.25 <= p <= 0.75:
            lo = min(lo, 0.0)
        elif high[i] and p > 0.75 and label != "sei":
            lo, hi = min(lo, -noise), min(hi, -noise)
        actions.append(decide_from_uncertainty_set(float(lo), float(hi), p, decision_time))
        explanations.append(
            ExplanationReport(
                label,
                kinetic,
                {"R_ohm": resistance},
                not unknown,
                unknown,
            )
        )
    transfer = None
    if verified:
        transfer = TransferPlan(
            candidates,
            tuple(i for i in ids if i not in candidates),
            {i: actions[i].decision for i in candidates},
            (family,),
            float(n),
        )
    elif numerical:
        premise = "reference_standard" if buy else "inferred_series_path"
        transfer = TransferPlan(
            ids, (), {i: actions[i].decision for i in ids}, (premise,), float(n)
        )
    return V2Verdict(tuple(actions), tuple(explanations), tuple(commitments), transfer, _cost(cost))


def _cost(acquisition):
    return dict(acquisition=float(acquisition), delay=0.0, compute=0.0, calls=0.0)


def _posterior_weights(log_prior, log_reference, log_conditional, log_likelihood):
    """Normalize p(b) L_ref(b) product_i sum_z p(z|b) L_i(z,b).

    The local likelihood can integrate a continuous parameter or use quadrature
    nodes as additional states. Zero prior mass is represented by -inf.
    """
    prior = np.asarray(log_prior, dtype=float)
    ref = np.asarray(log_reference, dtype=float)
    conditional, likelihood = np.broadcast_arrays(log_conditional, log_likelihood)
    if (
        prior.ndim != 1
        or ref.shape != prior.shape
        or conditional.ndim != 3
        or conditional.shape[1] != len(prior)
        or not conditional.size
        or any(
            np.isnan(x).any() or np.isposinf(x).any() for x in (prior, ref, conditional, likelihood)
        )
    ):
        raise ValueError("Expected log weights [B], [B], [n,B,Z], [n,B,Z]")
    local = conditional + likelihood
    marginal = logsumexp(local, axis=2)
    campaign = prior + ref + marginal.sum(axis=0)
    normalizer = logsumexp(campaign)
    if not np.isfinite(normalizer):
        raise ValueError("No supported campaign state")
    fixture = np.exp(campaign - normalizer)
    # Unsupported b has posterior zero. Avoid subtracting -inf from itself.
    local = np.exp(local - np.where(np.isfinite(marginal), marginal, 0)[..., None])
    return fixture, local * fixture[None, :, None]


def hierarchical_posterior(log_prior, log_reference, log_conditional, log_likelihood):
    """Return fixture and per-sibling mechanism marginals, in that order."""
    fixture, joint = _posterior_weights(log_prior, log_reference, log_conditional, log_likelihood)
    return fixture, joint.sum(axis=1)


def reference_risks(fixture, failed_mass, observation_likelihood):
    """Bayes risks before and after buying one noisy shared observation.

    failed_mass[i,b] is P(failure_i, b | screen), with local states
    integrated out. Columns of the observation matrix are signals, rows
    are fixture states. Use joint mass so zero-probability signals are safe.
    """
    fixture, failed, signals = map(np.asarray, (fixture, failed_mass, observation_likelihood))
    if (
        fixture.ndim != 1
        or failed.ndim != 2
        or signals.ndim != 2
        or failed.shape[1] != len(fixture)
        or signals.shape[0] != len(fixture)
        or not np.all(np.isfinite(failed))
        or np.any(failed < -1e-12)
        or np.any(failed > fixture + 1e-12)
        or np.any(signals < 0)
        or np.any(fixture < 0)
        or not np.isclose(fixture.sum(), 1)
        or not np.allclose(signals.sum(1), 1)
    ):
        raise ValueError("Inconsistent fixture and observation probabilities")
    p = np.clip(failed.sum(1), 0, 1)
    local = np.minimum(np.minimum(p, 1 - p), 0.25)
    bad, total = failed @ signals, fixture @ signals
    via = np.minimum(np.minimum(bad, total - bad), 0.25 * total).sum(1)
    return local, np.maximum(0, via)


def _route(route):
    cost, risk = (route, 0.0) if np.isscalar(route) else route
    if not np.isfinite([cost, risk]).all() or min(cost, risk) < 0:
        raise ValueError("Expected finite nonnegative costs and risks")
    return Fraction(str(cost)), Fraction(str(risk))


class V2Policy(Protocol):
    """Only the blind request interface and a common acquisition objective."""

    horizontal = vertical = True
    strategy: str

    def infer(self, domain, n, calibration, *, rho=None, fixed_transcript=False):
        if rho is not None and (rho < 0 or not np.isfinite(rho)):
            raise ValueError("Invalid reference tariff")
        if domain == "optical":
            return _optical(self, n, calibration, rho, fixed_transcript)
        if domain == "twin":
            return _twin(self, n, calibration, rho)
        if domain == "battery":
            return _battery(self, n, calibration, rho)
        raise ValueError("Unknown domain")

    def rollout(self, local, via, price, *, valid=True, expired=False):
        return cost_sensitive_panel(local, via, price, valid=valid, expired=expired)


class IndependentJointBayesV2(V2Policy):
    strategy = "joint"
    posterior = staticmethod(hierarchical_posterior)

    @staticmethod
    def rollout(local, via, price, *, valid=True, expired=False):
        """Backward induction on two states, standard unavailable or already paid.

        Inputs are posterior expected path losses plus their probe costs.
        Conditional on the standard there is no coupling left between leaves.
        """
        if not np.isfinite(price) or price < 0 or not len(local):
            raise ValueError("Invalid design")
        pairs = [(_route(a), _route(b)) for a, b in zip(local, via, strict=True)]
        use = tuple(sum(b) < sum(a) for a, b in pairs)
        paid = [b if u else a for (a, b), u in zip(pairs, use)]
        skip = [a for a, _ in pairs]
        price = Fraction(str(price))
        buy = bool(valid and not expired and price + sum(map(sum, paid)) < sum(map(sum, skip)))
        chosen = paid if buy else skip
        acquisition = sum(x[0] for x in chosen) + (price if buy else 0)
        risk = sum(x[1] for x in chosen)
        return PanelPlan(
            buy_reference=buy,
            use_reference=use if buy else (False,) * len(use),
            acquisition=float(acquisition),
            risk=float(risk),
            objective=float(acquisition + risk),
            risk_limit_feasible=None,
        )


class MyopicJointV2(V2Policy):
    strategy = "myopic"

    @staticmethod
    def rollout(local, via, price, *, valid=True, expired=False):
        buy = any(
            sum(_route(a)) > Fraction(str(price)) + sum(_route(b))
            for a, b in zip(local, via, strict=True)
        )
        return cost_sensitive_panel(local, via, price, valid=valid and buy, expired=expired)


class ReferenceFirstV2(V2Policy):
    strategy = "reference"

    @staticmethod
    def rollout(local, via, price, *, valid=True, expired=False):
        if not valid or expired:
            return cost_sensitive_panel(local, via, price, valid=False)
        if price < 0 or not np.isfinite(price):
            raise ValueError("Invalid reference tariff")
        plan = cost_sensitive_panel(local, via, 0.0)
        return replace(
            plan,
            buy_reference=True,
            acquisition=plan.acquisition + price,
            objective=plan.objective + price,
        )


class OptimalFixedDesignV2(V2Policy):
    strategy = "fixed"


class TemplateBaselineV2(V2Policy):
    strategy = "template"


class DeterministicGrammarSearchV2(V2Policy):
    strategy = "grammar"


class AblationVertOnlyV2(V2Policy):
    strategy = "vertical"
    horizontal = False


class AblationHorizOnlyV2(V2Policy):
    strategy = "horizontal"
    vertical = False


class AblationNeitherV2(V2Policy):
    strategy = "neither"
    horizontal = vertical = False


class HegelDQDetV2(V2Policy):
    strategy = "hegel"
    buy_explanation = staticmethod(buy_explanation)


FACTORIAL = (HegelDQDetV2, AblationHorizOnlyV2, AblationVertOnlyV2, AblationNeitherV2)
CAMPAIGN = (
    IndependentJointBayesV2,
    MyopicJointV2,
    ReferenceFirstV2,
    OptimalFixedDesignV2,
    *FACTORIAL,
)


# Optical campaign. A fixed transcript buys both probes for every arm.
# An adaptive campaign first buys a crossed sweep. The price of deferring a
# scale-ambiguous window is six menu units (24 units per unit error).
def _angular_design(c, crossed, anchor, rotate):
    x, counts = crossed.transpose(2, 0, 1)
    prefix = "passive_" if anchor is None else ""
    flux = (
        np.full_like(x, c["brightness"]) if anchor is None else c["scale"] * (anchor - c["dark1"])
    )
    phase = np.deg2rad(np.arange(-90, 90) if rotate else np.array([0]))
    law = c["extinction"] + (1 - c["extinction"]) * np.cos(x[:, None] + phase[:, None]) ** 2
    design = flux[:, None] * law
    rank = np.linalg.matrix_rank(np.stack((np.ones_like(x), np.cos(2 * x), np.sin(2 * x)), -1))
    return counts - c["dark3"], design, phase, prefix, rank < 3


def _angular_fit(c, crossed, anchor, rotate, correct):
    """Constrained fit on the arm's own model. Test its residual after fitting.

    In particular, the vertical model has just one column at zero rotation.
    A scalar detector adjustment cannot absorb the odd angular residual.
    """
    y, design, phase, prefix, deficient = _angular_design(c, crossed, anchor, rotate)
    floor, sigma = c[prefix + "counts"], c[prefix + "sigma"]
    noise = np.hypot(floor, sigma * design[:, len(phase) // 2])
    xw, yw = design / noise[:, None], y[:, None] / noise[:, None]
    gain = np.ones(design.shape[:2])
    if correct:
        gain = np.maximum(0, (xw * yw).sum(-1) / np.maximum((xw**2).sum(-1), 1e-20))
    residual = ((yw - gain[..., None] * xw) ** 2).mean(-1)
    rows, best = np.arange(len(y)), residual.argmin(1)
    fitted = gain[rows, best]
    prediction = design[rows, best] * fitted[:, None]
    # Evaluate lack of fit at the *fitted* signal scale, even for low gain.
    residual = (y - prediction) / np.hypot(floor, sigma * prediction)
    deviance = (residual**2).mean(1)
    bad = deficient | (deviance > 2 * c[prefix + "alarm"]) | (fitted <= 0)
    # Persistent signed residuals also expose systematic amplitude error
    # in a fixed-gain model without fitting a forbidden gain correction.
    bad |= abs(residual.sum(1)) > 3 * np.sqrt(y.shape[1])
    return phase[best], fitted, bad, deficient


def _optical_bayes(c, crossed, anchor, *, planning=False):
    """Source quadrature, rotation bank and continuous detector gain.

    Condition on the within-window illumination pattern. The shared mean
    flux has exactly one likelihood. Integrate Gaussian detector amplitudes
    analytically under nominal and drift priors, with a broad noise rival.
    """
    y, design, phase, prefix, deficient = _angular_design(c, crossed, anchor, True)
    b = np.linspace(0.2, 5, 97)
    prior = -0.5 * ((b - 1) / 0.08) ** 2
    prior = np.logaddexp(prior, np.log(0.01))
    src = 1.0 if anchor is None else (anchor - c["dark1"]).mean() / c["source_mean"]
    ref = np.zeros_like(b) if anchor is None else -0.5 * ((b - src) / 0.05) ** 2
    # Freeze heteroscedastic weights at the observed count scale. Using
    # unattenuated source flux here would wash out detector-dimmed sweeps.
    noise = np.hypot(c[prefix + "counts"], c[prefix + "sigma"] * y)
    a = design / max(src, 1e-6) / noise[:, None]
    response = y / noise
    precision = np.maximum((a * a).sum(-1), 1e-16)
    amplitude = (a * response[:, None]).sum(-1) / precision
    rss = ((response[:, None] - amplitude[..., None] * a) ** 2).sum(-1)
    terms = []
    for mean, sd, mass in ((1, 0.05, 0.7), (0.5, 0.35, 0.3)):
        var = 1 / precision[:, None] + (b[:, None] * sd) ** 2
        delta = amplitude[:, None] - b[:, None] * mean
        terms.append(
            np.log(mass) - 0.5 * (rss[:, None] + delta**2 / var + np.log(var * precision[:, None]))
        )
    broad = -0.5 * (response**2).sum(1) / 16 - y.shape[1] * np.log(4)
    ll = np.concatenate(
        (np.logaddexp(*terms), np.broadcast_to(broad[:, None, None], (len(y), len(b), 1))), axis=2
    )
    # 2% inadequacy mass, a spike at the limiting law, and a rotation slab.
    law = np.full(len(phase), 0.48 / len(phase))
    law[90] += 0.50
    fixture, states = _posterior_weights(prior, ref, np.log(np.r_[law, 0.02]), ll)
    angular_mass = states.sum(1)[:, :-1]
    # The axial mean respects the pi-periodicity of a polarizer. A point
    # mass at alignment must compete with the entire rotation slab.
    angle = np.angle(angular_mass @ np.exp(2j * phase)) / 2
    mode = np.abs(np.sin(phase - angle[:, None])).argmin(1)
    shifted = abs(phase) > c[prefix + "phase_floor"]
    failed = (abs(b - 1)[:, None] > c["source_radius"]) | shifted
    unsupported = states[:, :, -1].sum(1)
    failed_mass = (states[:, :, :-1] * failed).sum(2) + 0.5 * states[:, :, -1]
    if planning:
        signals = np.exp(-0.5 * ((b[:, None] - b) / 0.05) ** 2)
        local, via = reference_risks(fixture, failed_mass, signals / signals.sum(1, keepdims=True))
        return np.where(deficient, 0, local), np.where(deficient, 0, via)
    p = failed_mass.sum(1)
    gain = amplitude[np.arange(len(y)), mode] / (fixture @ b)
    return angle, gain, deficient | (unsupported > 0.5), np.clip(p, 0, 1)


def _optical(policy, n, c, rho, fixed_transcript):
    menu = v1.MENUS["optical"]
    price = menu["upstream_vis1_anchor"] if rho is None else rho
    ids = tuple(range(n))
    numerical = policy.strategy in ("joint", "myopic", "reference", "fixed")
    reference_first = policy.strategy == "reference"
    if reference_first:
        ref = yield v1.Request("upstream_vis1_anchor")
    crossed = yield v1.Request("crossed_angle_malus", ids)
    cost = menu["crossed_angle_malus"] * n
    if fixed_transcript or reference_first:
        buy = True
    elif policy.strategy in ("joint", "myopic"):
        local, via = _optical_bayes(c, crossed, None, planning=True)
        buy = policy.rollout(_ERROR_PRICE * local, _ERROR_PRICE * via, price).buy_reference
    else:
        phase, gain, bad, deficient = _angular_fit(
            c, crossed, None, policy.horizontal, policy.vertical
        )
        ambiguous = bad | (abs(gain - 1) > c["passive_gain_radius"])
        needs = ~deficient & ambiguous & ((abs(phase) <= c["passive_phase_floor"]) | bad)
        # A pre-screen design values the reference under an equal mixture
        # of scale-confounded and already resolved windows.
        local = _ERROR_PRICE * 0.25 * (np.full(n, 0.5) if policy.strategy == "fixed" else needs)
        buy = policy.rollout(local, np.zeros(n), price).buy_reference
    anchor = None
    if buy:
        if not reference_first:
            ref = yield v1.Request("upstream_vis1_anchor")
        anchor = ref.values if ref.grounded else None
        cost += price
    posterior = None
    if numerical:
        phase, gain, bad, posterior = _optical_bayes(c, crossed, anchor)
    else:
        phase, gain, bad, _ = _angular_fit(c, crossed, anchor, policy.horizontal, policy.vertical)
    source = np.ones(n) if anchor is None else (anchor - c["dark1"]).mean(1) / c["source_mean"]
    limit = c["passive_phase_floor" if anchor is None else "phase_floor"]
    actions, reports, commitments, forecast = [], [], [], {}
    for i in ids:
        shift = float(phase[i])
        angular = 1 - abs(shift) / limit
        upstream = 1 - abs(float(source[i]) - 1) / c["source_radius"]
        unresolved = anchor is None and abs(gain[i] - 1) > c["passive_gain_radius"] and angular >= 0
        unknown = bool(bad[i] or unresolved)
        # A failed upstream measurement disqualifies even with no mechanism.
        if unknown:
            lo, hi = min(-1.0, upstream - 0.05), min(1.0, upstream)
            p = 1.0 if hi < 0 else 0.5
        else:
            margin = min(angular, upstream)
            lo, hi = margin - 0.05, margin + 0.05
            p = float(ndtr(-2.58 * margin)) if posterior is None else float(posterior[i])
        action = decide_from_uncertainty_set(
            lo, hi, p, float(1 + buy), bayes=posterior is not None and not unknown
        )
        actions.append(action)
        family = (
            "inadequate"
            if unknown
            else (
                "rotation"
                if angular < 0
                else (
                    "source"
                    if upstream < 0
                    else "detector" if abs(gain[i] - 1) > c["gain_radius"] else "nominal"
                )
            )
        )
        # Predict the result of resetting both amplitude factors. The physical
        # angle is unchanged by that intervention. Wrap differences modulo pi.
        band = (-np.pi / 2, np.pi / 2) if unknown else (shift - limit, shift + limit)
        reports.append(
            ExplanationReport(
                family,
                {"phase_rad": band} if policy.horizontal and not unknown else {},
                {"gain": float(gain[i]), "source": float(source[i])},
                not unknown,
                unknown,
            )
        )
        commitments.append(
            PredictiveCommitment(
                f"reset_gain_and_source/{i}",
                {"phase_rad": band},
                "wrapped remeasured phase outside interval",
                "aligned polarizers",
            )
        )
        forecast[i] = "defer" if unknown else "reject" if angular < 0 else "accept"
    changed = tuple(i for i in ids if forecast[i] != actions[i].decision)
    plan = TransferPlan(
        changed,
        tuple(i for i in ids if i not in changed),
        forecast,
        ("detector_gain", "source_flux"),
        1.0,
    )
    return V2Verdict(tuple(actions), tuple(reports), tuple(commitments), plan, _cost(cost))


def evaluate_v2(policy, domain, calibration, episode, *, rho=None, fixed_transcript=False):
    """Blind acquisition driver for simultaneous optical or Twin campaigns."""
    if domain == "battery":
        return evaluate_battery_episode(policy, episode, calibration, rho=rho)
    n = len(episode.targets)
    learner = policy.infer(domain, n, calibration, rho=rho, fixed_transcript=fixed_transcript)
    reading, acquired = None, set()
    while True:
        try:
            request = learner.send(reading)
        except StopIteration as result:
            return result.value
        key, ids = request.probe, request.indices
        shared = key == v1.SHARED[domain]
        if (
            key not in v1.MENUS[domain]
            or shared != (not ids)
            or not set(ids) <= set(range(n))
            or len(ids) != len(set(ids))
        ):
            raise ValueError("Invalid probe scope")
        keys = {(key, i) for i in ids or (None,)}
        if acquired & keys:
            raise ValueError("Repeated measurement")
        acquired.update(keys)
        if request.proposal and (len(ids) != 1 or request.proposal.intervention != (key, ids[0])):
            raise ValueError("Uncommitted confirmation")
        data = episode.probes[key]
        reading = (data if shared else data[list(ids)]).copy()
        if not np.isfinite(reading).all():
            raise ValueError("Non-finite probe")
        reading.flags.writeable = False
        if shared:
            reading = v1.GroundingCheck(reading, key not in episode.ungrounded)


def _decision_summary(actions, truths, cost):
    eligible = [(a, y) for a, y in zip(actions, truths, strict=True) if y is not None]
    covered = sum(a.decision != "defer" for a, _ in eligible)
    false_accept = sum(a.decision == "accept" and not y for a, y in eligible)
    false_reject = sum(a.decision == "reject" and y for a, y in eligible)
    negatives = sum(not y for _, y in eligible)
    loss = sum(action_loss(a, y) for a, y in eligible)
    return dict(
        scheduled=len(actions),
        eligible=len(eligible),
        covered=covered,
        correct=covered - false_accept - false_reject,
        serious=false_accept,
        negatives=negatives,
        serious_rate=false_accept / negatives if negatives else None,
        deferred=sum(a.decision == "defer" for a in actions),
        eligible_defers=len(eligible) - covered,
        false_reject=false_reject,
        cost=cost,
        loss=loss,
        decision_loss=loss / len(eligible) if eligible else None,
    )


def _optical_factorial(benchmark, fixed):
    cluster_ids = _clusters(benchmark)
    episodes = benchmark.episodes
    truths = [y for e in episodes for y in e.targets]
    clusters = [g for g, e in zip(cluster_ids, episodes) for _ in e.targets]
    by_stratum = {key: {} for key in sorted({e.stratum for e in episodes})}
    totals, losses = {}, []
    for cls in (*FACTORIAL, IndependentJointBayesV2):
        name = cls.__name__
        records = [
            evaluate_v2(cls(), "optical", benchmark.calibration, e, fixed_transcript=fixed)
            for e in episodes
        ]
        actions = [a for v in records for a in v.actions]
        arm_loss = np.array(
            [
                action_loss(a, y) if y is not None else float(a.decision != "defer")
                for a, y in zip(actions, truths, strict=True)
            ]
        )
        losses.append(arm_loss)
        for key in (None, *by_stratum):
            mask = [key is None or e.stratum == key for e in episodes]
            selected = [v for v, keep in zip(records, mask) if keep]
            labels = [y for e, keep in zip(episodes, mask) if keep for y in e.targets]
            selected_actions = [a for v in selected for a in v.actions]
            stats = _decision_summary(
                selected_actions, labels, sum(v.cost_breakdown["acquisition"] for v in selected)
            )
            # Warranted deferral is free on the ungrounded collision controls.
            stats["forced"] = sum(
                y is None and a.decision != "defer" for a, y in zip(selected_actions, labels)
            )
            stats["loss"] += stats["forced"]
            stats["decision_loss"] = stats["loss"] / stats["scheduled"]
            (totals if key is None else by_stratum[key])[name] = stats
    full, horizontal, vertical, neither, _ = losses
    interaction = paired_cluster_bootstrap(horizontal + vertical, full + neither, clusters)
    for rows in by_stratum.values():
        f, h, v, n = (rows[arm.__name__]["decision_loss"] for arm in FACTORIAL)
        rows["I_HV"] = h + v - f - n
    return dict(
        totals=totals,
        by_stratum=by_stratum,
        I_HV=interaction["estimate"],
        ci95=interaction["ci95"],
        clusters=interaction["clusters"],
    )


def _mixed_optical(benchmark):
    """Semi-synthetic simultaneous stress test on disjoint dev exposure halves.

    Superpose measured detector and source multipliers on real polarizer
    sweeps. Commit before opening the second half, where both multipliers
    revert. No encoder, intervention name or held-out count reaches a fit.
    """
    c = benchmark.calibration
    upstream = "upstream_vis1_anchor"
    crossed = "crossed_angle_malus"
    shifts, gains, rotations = [], [], []
    for e in benchmark.episodes:
        if e.stratum == "measurement_only":
            gain = _angular_fit(c, e.probes[crossed], e.probes[upstream], False, True)[1]
            gains.append(float(gain.mean()))
        elif e.stratum == "source":
            shifts.append(float((e.probes[upstream] - c["dark1"]).mean() / c["source_mean"]))
        elif e.stratum == "polarizer":
            rotations.append(e)
    arms = (HegelDQDetV2, IndependentJointBayesV2, AblationVertOnlyV2)
    results = {
        cls.__name__: dict(
            predicted_failure=0, deferred=0, false_accept=0, confirmed_failure=0, interval_hits=0
        )
        for cls in arms
    }
    concealed = failed = encoder_matches = 0
    for j, e in enumerate(rotations):
        gain, source = gains[j % len(gains)], shifts[j % len(shifts)]
        sweep = e.probes[crossed][:, :25].copy()
        # v1 centers motor increments on all 50 commands. Recover integer
        # steps from the first command and establish a pilot-only origin.
        origin = sweep[:, :1, 0].copy()
        steps = np.rint(np.rad2deg(sweep[:, :, 0] - origin))
        center = steps.mean(1, keepdims=True)
        sweep[:, :, 0] = np.deg2rad(steps - center)
        sweep[:, :, 1] = c["dark3"] + (sweep[:, :, 1] - c["dark3"]) * gain * source
        anchor = c["dark1"] + (e.probes[upstream][:, :25] - c["dark1"]) * source
        pilot = replace(e, probes={crossed: sweep, upstream: anchor}, audit={})
        predictions = {
            cls.__name__: evaluate_v2(cls(), "optical", c, pilot, fixed_transcript=True)
            for cls in arms
        }
        # A gain-only correction projects the downstream product onto the
        # zero-phase law and divides by that fitted gain without a residual test.
        product = _angular_fit(c, sweep, None, False, True)[1]
        fit_gain = _angular_fit(c, sweep, anchor, False, True)[1]
        mean_flux = (anchor - c["dark1"]).mean(1) / c["source_mean"]
        corrected = np.divide(
            product,
            fit_gain * mean_flux,
            out=np.zeros_like(product),
            where=fit_gain * mean_flux > 0,
        )
        confirmation = e.probes[crossed][:, 25:].copy()
        confirmation[:, :, 0] = np.deg2rad(
            np.rint(np.rad2deg(confirmation[:, :, 0] - origin)) - center
        )
        held, _, _, _ = _angular_fit(c, confirmation, e.probes[upstream][:, 25:], True, True)
        outside = abs(held) > c["phase_floor"]
        encoder_matches += int((outside == e.audit["encoder_moved"]).sum())
        failed += int(outside.sum())
        concealed += int((outside & (abs(corrected - 1) < c["passive_gain_radius"])).sum())
        for name, verdict in predictions.items():
            row = results[name]
            for i, commitment in enumerate(verdict.commitments):
                forecast = verdict.transfer.predicted_actions[i]
                row["predicted_failure"] += int(forecast == "reject")
                row["confirmed_failure"] += int(forecast == "reject" and outside[i])
                row["false_accept"] += int(forecast == "accept" and outside[i])
                row["deferred"] += int(forecast == "defer")
                lo, hi = commitment.signed_intervals["phase_rad"]
                row["interval_hits"] += int(
                    any(lo <= held[i] + k * np.pi <= hi for k in (-1, 0, 1))
                )
    return dict(
        windows=2 * len(rotations),
        held_out_failures=failed,
        gain_only_concealed=concealed,
        detector_gain_range=[min(gains), max(gains)],
        source_range=[min(shifts), max(shifts)],
        results=results,
        pilot_exposures=25,
        confirmation_exposures=25,
        encoder_matches=encoder_matches,
    )


def run_optical_v2_audit(data_dir=None):
    """Replay the frozen Causal Chamber calibration and dev prefixes only."""
    benchmark = cb.build_optical(dev_data_dir(data_dir))
    _validate_dev(benchmark)
    baseline = decompose_v1_domain(benchmark)
    fixed = _optical_factorial(benchmark, True)
    adaptive = _optical_factorial(benchmark, False)
    mixed = _mixed_optical(benchmark)
    return dict(
        split="dev",
        v1_I_HV=baseline["I_HV"],
        v1_polarizer_false_accept=baseline["by_stratum"]["polarizer"]["AblationVertOnly"][
            "serious"
        ],
        fixed_transcript=fixed,
        end_to_end=adaptive,
        mixed=mixed,
    )


BATTERY_TARIFFS = (0.5, 1.0, 2.5, 5.0, 10.0, 20.0)
_BANDS = ("hf_eis", "lf_eis")


def _battery_benchmark(manifest, dev, z):
    """Build the physical schedule *before* looking at evaluator labels.

    Every scheduled 50% SOC visit counts. HF/LF dropouts are observable
    only when that band is purchased at that visit. The cycle-zero anchor
    is measured separately at 100% SOC.
    """
    episodes, training, q0 = [], {}, {}
    for cell in manifest["dev"]:
        rows = dev[dev.cell == cell].sort_values("nCycle")
        baseline = rows[(rows.nCycle == 0) & (rows.SOC == 100)]
        if len(baseline) != 1 or not np.isfinite(z[baseline.index]).all():
            raise ValueError(f"No cycle-zero anchor for {cell}")
        anchor = z[baseline.index[0]]
        visits = rows[(rows.nCycle > 0) & (rows.SOC == 50)]
        spectra = z[visits.index]
        labels = visits[["Qcap_mAh", "SOH"]].to_numpy()
        measured = (np.isfinite(labels) & (labels > 0)).all(axis=1)
        initial = rows[np.isfinite(rows.Qcap_mAh) & (rows.Qcap_mAh > 0)]
        calibrating = cell in manifest["calibration"]
        if calibrating:
            measured &= np.isfinite(spectra).all(axis=1)
            if initial.empty or not measured.any():
                raise ValueError(f"Missing calibration capacity for {cell}")
            q0[cell] = float(initial.Qcap_mAh.iloc[0])
            spectra = spectra[measured]
        probes = dict(hf_eis=spectra[:, 3:], lf_eis=spectra[:, :3], cycle0_anchor=anchor)
        if calibrating:
            training[cell] = probes, labels[measured]
            continue
        targets = tuple(
            None if not valid or 2475 <= q <= 2525 else bool(q > 2525 and soh >= 0.85)
            for (q, soh), valid in zip(labels, measured, strict=True)
        )
        site = int(cell[4])
        audit = dict(
            site=site,
            cycles=visits.nCycle.astype(int).tolist(),
            capacity_mAh=labels[:, 0].tolist(),
            soh=labels[:, 1].tolist(),
            missing=int((~measured).sum()),
            baseline_cycle=None if initial.empty else int(initial.nCycle.iloc[0]),
            q0_mAh=None if initial.empty else float(initial.Qcap_mAh.iloc[0]),
        )
        stratum = {5: "measurement_only", 6: "calendar_aging"}.get(site, "clean")
        episodes.append(cb.Episode(cell, cell, stratum, probes, targets, audit))
    calibration = dict(training=training, q0_mAh=q0)
    benchmark = cb.Benchmark("battery", episodes, calibration, manifest)
    _validate_dev(benchmark)
    return benchmark


def _battery_tables(data_dir):
    path = dev_data_dir(data_dir) / "libforsecuse_raw_v2" / "LCT_Data.mat"
    return cb._battery_tables(path)


def build_battery_v2(data_dir=None):
    return _battery_benchmark(*_battery_tables(data_dir))


def _spectrum(band, reading, anchor):
    if anchor is not None:
        reading = reading - (anchor[3:] if band == 0 else anchor[:3])
    return v1._features(np.atleast_2d(reading))


def _battery_precision(x):
    """Shrink the joint Re/Im correlation toward identity by p pseudo-spectra."""
    n, p = x.shape
    scale = np.maximum(x.std(0), 1e-6)
    z = (x - x.mean(0)) / scale
    precision = np.linalg.inv((z.T @ z + p * np.eye(p)) / (n + p))
    return precision / scale[:, None] / scale[None, :]


def _battery_distance(delta, precision):
    return np.sqrt(np.maximum(0, np.sum((delta @ precision) * delta, axis=1)))


@dataclass(frozen=True)
class _BatteryModel:
    predict: Callable
    sd: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    limit: float
    losses: np.ndarray
    precision: np.ndarray
    radius: float

    def outside(self, x, *, residual=False):
        if residual:
            return bool(_battery_distance(x - self.center, self.precision)[0] > self.radius)
        return bool(np.max(abs(x - self.center) / self.scale) > self.limit)


def calibrate_battery_v2(calibration):
    """Fit absolute and change endpoints separately on the four calibration cells.

    Use each cell's first measured Q, including cycle zero where available.
    Reported SOH need not equal Q/Q0. Hold out entire cells to price routes.
    No scored-cell Q0, capacity, SOH or checkup enters these fits.
    """
    training = calibration["training"]
    probes, labels = zip(*training.values())
    group = np.repeat(np.arange(len(labels)), [len(y) for y in labels])
    y = np.vstack(labels)
    q0 = np.asarray([calibration["q0_mAh"][cell] for cell in training])
    if q0.shape != (len(labels),) or not np.isfinite(q0).all() or (q0 <= 0).any():
        raise ValueError("Require measured baseline capacities for all calibration cells")
    target = np.column_stack((y, y[:, 0] - q0[group]))
    truth = np.sign(v1._battery_score(y))
    truth[(2475 <= y[:, 0]) & (y[:, 0] <= 2525)] = 0
    models = {}
    for grounded in (False, True):
        for band, key in enumerate(_BANDS):
            x = np.vstack(
                [_spectrum(band, p[key], p["cycle0_anchor"] if grounded else None) for p in probes]
            )
            held = np.empty_like(target)
            # Calibrate the envelope on unseen whole cells. The worst held
            # distance is an empirical guard, with no nominal coverage claim.
            distance = np.empty(len(x))
            for k in range(len(labels)):
                train = group != k
                held[~train] = v1._degradation_map(x[train], target[train])(x[~train])
                distance[~train] = _battery_distance(
                    x[~train] - x[train].mean(0), _battery_precision(x[train])
                )
            sd = np.maximum(np.sqrt(np.mean((target - held) ** 2, axis=0)), 1e-8)
            if not band and not grounded:
                screening = v1._margin(held)
            # Central 50% interval corresponds to the symmetric 1/4
            # deferral tariff under a Gaussian one-dimensional posterior.
            width = 0.67448975 * sd[:2]
            low = v1._battery_score(held[:, :2] - width)
            high = v1._battery_score(held[:, :2] + width)
            decisions = np.where(low > 0, 1, np.where(high < 0, -1, 0))
            losses = np.where(truth == 0, 0, np.where(decisions == 0, 0.25, decisions != truth))
            center, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
            precision = _battery_precision(x)
            models[grounded, band] = _BatteryModel(
                v1._degradation_map(x, target),
                sd,
                center,
                scale,
                float(np.max(abs(x - center) / scale)),
                losses * _ERROR_PRICE,
                precision,
                float(distance.max()),
            )
    anchors = v1._features(np.array([p["cycle0_anchor"] for p in probes]))
    return dict(
        models=models,
        screening=screening,
        anchor_mean=anchors.mean(0),
        anchor_sd=np.maximum(anchors.std(0), 1e-6),
    )


def _battery_revision(c, band, reading, anchor):
    """Recheck both certificates on the current paid band at each checkup."""
    raw = c["models"][False, band]
    x = _spectrum(band, reading, None)
    unsupported = raw.outside(x, residual=True)
    if anchor is not None:
        relative = c["models"][True, band]
        delta = _spectrum(band, reading, anchor)
        # Preserve the local fit unless subtraction restores support or
        # reduces held-cell uncertainty on both qualification endpoints.
        if not relative.outside(delta, residual=True) and (
            unsupported or np.all(relative.sd[:2] <= raw.sd[:2])
        ):
            # Even at cycle zero, 50% and 100% SOC spectra can differ.
            # Spectral equality cannot identify zero capacity change.
            return relative.predict(delta)[0], relative.sd, False, True
    return raw.predict(x)[0], raw.sd, unsupported, False


def _battery_route(c, grounded, horizontal, margin=None, outside=False):
    """Choose a path using held-cell risks near the *current* HF screen."""
    mask = (
        slice(None) if margin is None or outside else np.argsort(abs(c["screening"] - margin))[:12]
    )
    choices = []
    for band in range(1 + int(horizontal)):
        risk = float(c["models"][grounded, band].losses[mask].mean())
        if outside and not band:
            risk = _ERROR_PRICE * 0.25
        fee = v1.MENUS["battery"]["lf_eis"] if band else 0.0
        choices.append((fee + risk, band))
    return min(choices)


def _battery_mixture(c, observations, anchor, log_fixture, first_reference):
    """Update the shared fixture with one checkup conditional on a fixed anchor.

    The two fixture states are the raw and reference-relative models. In each,
    a narrow HF law competes with an HF disturbance (use the independent LF
    estimate if paid) and a diffuse inadequacy component. Standardized Gaussian
    densities include the Jacobian of each view. The LF reading is optional.
    """
    ref = np.zeros(2)
    if first_reference:
        z = (v1._features(anchor[None])[0] - c["anchor_mean"]) / c["anchor_sd"]
        # The relative model admits more between-fixture variation.
        ref = -0.5 * np.sum(z * z) / np.array([1.0, 9.0]) - len(z) * np.log([1.0, 3.0])
    likelihood = np.zeros((1, 2, 3))
    means, variances = [], []
    for b, offset in enumerate((None, anchor)):
        fits = []
        for band, reading in observations:
            x = _spectrum(band, reading, offset)
            model = c["models"][bool(b), band]
            center, scale = model.center, model.scale
            if b and offset is None:
                # Before the first standard, marginalize an unknown offset.
                # Those marginalized odds are replaced upon purchase.
                columns = [3, 4, 5, 6, 7, 11, 12, 13, 14, 15] if band == 0 else [0, 1, 2, 8, 9, 10]
                center = center + c["anchor_mean"][columns]
                scale = np.hypot(scale, 3 * c["anchor_sd"][columns])
                model = c["models"][False, band]
            d = (x[0] - center) / scale
            width = np.array([1.0, 3.0 if band == 0 else 1.0, 12.0])
            likelihood[0, b] -= (
                0.5 * (d @ d) / width**2 + len(d) * np.log(width) + np.log(scale).sum()
            )
            fits.append((model.predict(x)[0], model.sd**2))
        means.extend([fits[0][0], fits[-1][0], fits[-1][0]])
        variances.extend([fits[0][1], fits[-1][1], 16 * fits[-1][1]])
    fixture, weights = _posterior_weights(log_fixture, ref, np.log([0.70, 0.28, 0.02]), likelihood)
    p = weights.ravel()
    mean = p @ means
    variance = p @ (variances + (np.asarray(means) - mean) ** 2)
    inadequate = float(weights[..., -1].sum()) > 0.5
    return mean, np.sqrt(variance), inadequate, np.log(np.maximum(fixture, 1e-300))


def _invalid_checkup(i, probe):
    """Preserve the visit and its charge without inventing an endpoint forecast."""
    return (
        ActionDecision("defer", 0.5, (-1, 1), float(i), True),
        ExplanationReport(f"invalid_{probe}", {}, {}, False, True),
        PredictiveCommitment(f"capacity_check/{i}", {}, "missing_measurement", "abstain"),
    )


def _battery(policy, n, c, rho):
    """Yield requests and then a finalized verdict before each next checkup."""
    price = v1.MENUS["battery"]["cycle0_anchor"] if rho is None else rho
    fixed = policy.strategy == "fixed"
    numerical = policy.strategy in ("joint", "myopic", "reference", "fixed")
    revise = isinstance(policy, FACTORIAL)
    # The known schedule supplies a horizon, never the future screening values.
    typical = [_battery_route(c, b, policy.horizontal) for b in (False, True)]
    owns = reference_applied = False
    log_fixture = np.zeros(2)
    pending = []
    for i in range(n):
        if policy.strategy == "reference":
            owns = True
            anchor = yield v1.Request("cycle0_anchor", (i,))
        hf = yield v1.Request("hf_eis", (i,))
        routes = typical
        if not fixed and hf is not None:
            raw = c["models"][False, 0]
            screen = _spectrum(0, hf, None)
            margin = float(v1._margin(raw.predict(screen))[0])
            routes = [
                _battery_route(
                    c, b, policy.horizontal, margin, not b and raw.outside(screen, residual=revise)
                )
                for b in (False, True)
            ]
        if policy.vertical and not owns and (i == 0 if fixed else hf is not None):
            horizon = 1 if policy.strategy == "myopic" else n - i
            local, via = ([routes[b][0]] + [typical[b][0]] * (horizon - 1) for b in range(2))
            owns = policy.rollout(local, via, price).buy_reference
        if policy.strategy != "reference":
            anchor = (yield v1.Request("cycle0_anchor", (i,))) if owns else None
        if hf is None:
            yield _invalid_checkup(i, "hf_eis")
            continue
        if owns and not fixed and c["models"][True, 0].outside(
            _spectrum(0, hf, anchor), residual=revise
        ):
            routes[1] = _battery_route(c, True, policy.horizontal, outside=True)
        # Paying for a reference leaves the cheaper local route available.
        use_anchor = owns and routes[1][0] < routes[0][0]
        band = routes[int(use_anchor)][1]
        reading = (yield v1.Request("lf_eis", (i,))) if band else hf
        if reading is None:
            yield _invalid_checkup(i, "lf_eis")
            continue
        if numerical:
            observations = ((0, hf), (1, reading)) if band else ((0, hf),)
            # A failed checkup may have paid for the anchor without using it.
            first_reference = owns and not reference_applied
            if not owns:
                pending.append(observations)
            elif first_reference:
                # Replace, never augment, the offset-marginalized evidence.
                # Replay only paid bands from earlier visits conditional on
                # this same anchor. Its likelihood enters the first update.
                log_fixture = np.zeros(2)
                for paid in pending:
                    *_, log_fixture = _battery_mixture(
                        c, paid, anchor, log_fixture, first_reference
                    )
                    first_reference = False
                pending.clear()
            mean, sd, unknown, log_fixture = _battery_mixture(
                c, observations, anchor, log_fixture, first_reference
            )
            reference_applied = owns
        elif revise:
            mean, sd, unknown, use_anchor = _battery_revision(c, band, reading, anchor)
        else:
            x = _spectrum(band, reading, anchor if use_anchor else None)
            model = c["models"][use_anchor, band]
            mean, sd = model.predict(x)[0], model.sd
            unknown = model.outside(x)
        q, health, _ = mean
        p = max(ndtr((2500 - q) / sd[0]), ndtr((0.85 - health) / sd[1]))
        width = 0.67448975 * sd[:2]
        lo, hi = v1._battery_score(mean[None, :2] + np.array([[-1], [1]]) * width)
        if unknown:
            lo, hi, p = min(0.0, lo), max(0.0, hi), 0.5
        decision = decide_from_uncertainty_set(float(lo), float(hi), float(p), float(i))
        intervals = {
            key: (float(center - 1.96 * error), float(center + 1.96 * error))
            for key, center, error in zip(("capacity_mAh", "soh", "change_mAh"), mean, sd)
        }
        report = ExplanationReport(
            "inadequate" if unknown else _BANDS[band],
            {"change_mAh": intervals["change_mAh"]},
            {
                "anchor_weight": (
                    float(np.exp(log_fixture[-1])) if numerical and owns else float(use_anchor)
                )
            },
            not unknown,
            unknown,
        )
        forecast = PredictiveCommitment(
            f"capacity_check/{i}",
            intervals,
            "outside_interval_or_missing",
            "change_from_first_measured_capacity_50pct_checkup_100pct_anchor",
        )
        yield decision, report, forecast


def evaluate_battery_episode(policy, episode, calibration, *, rho=None, channel=None):
    """Release only the current paid checkup. A shared receipt can be reused,
    with its scope and expiry checked on every read. Times are checkup indices.
    """
    n = len(episode.probes["hf_eis"])
    if len(episode.probes["lf_eis"]) != n:
        raise ValueError("Inconsistent HF/LF checkup schedules")
    channel = ChronologicalChannel() if channel is None else channel
    learner = policy.infer("battery", n, calibration, rho=rho)
    response = None
    actions, reports, commitments = [], [], []
    anchor_at = None
    parent = sha256(episode.key.encode())
    for i in range(n):
        while True:
            msg = learner.send(response)
            if not isinstance(msg, v1.Request):
                action, report, commitment = msg
                actions.append(action)
                reports.append(report)
                commitments.append(commitment)
                parent.update(
                    json.dumps(asdict(commitment), sort_keys=True, allow_nan=False).encode()
                )
                response = None
                break
            key = msg.probe
            if msg.indices != (i,) or key not in (*_BANDS, "cycle0_anchor"):
                raise ValueError("Cannot acquire past or future checkups")
            shared = key == "cycle0_anchor"
            evidence = key if shared else f"{key}/{i}"
            if not shared or anchor_at is None:
                if shared:
                    anchor_at = i
                fee = rho if shared and rho is not None else v1.MENUS["battery"][key]
                event = ChronologicalProbeEvent(
                    key,
                    () if shared else (i,),
                    i,
                    i,
                    _cost(fee),
                    evidence,
                    tuple(range(i, n)) if shared else (),
                    n - 1 if shared else i,
                    parent.hexdigest(),
                    n - 1 if shared else i,
                )
                raw = episode.probes[key] if shared else episode.probes[key][i]
                finite = np.isfinite(raw).all()
                channel.log(event, raw, valid=key not in episode.ungrounded and finite)
                if not shared and not finite:
                    response = None
                    continue
            response = channel.read(evidence, i, i)
            response.flags.writeable = False
    scope = () if anchor_at is None else tuple(range(anchor_at, n))
    transfer = TransferPlan(
        scope,
        tuple(range(n - len(scope))),
        {i: actions[i].decision for i in scope},
        ("cycle0_anchor",) if scope else (),
        float(len(scope)),
    )
    return V2Verdict(
        tuple(actions), tuple(reports), tuple(commitments), transfer, channel.cost_breakdown
    )


def _battery_endpoints(benchmark, outcomes):
    actions = [a for record in outcomes for a in record.actions]
    labels = [y for e in benchmark.episodes for y in e.targets]
    stats = _decision_summary(
        actions, labels, sum(v.cost_breakdown["acquisition"] for v in outcomes)
    )
    pairs = [(a, y) for a, y in zip(actions, labels, strict=True) if y is not None]
    stats["references"] = sum(bool(v.transfer.affected_siblings) for v in outcomes)
    stats["loss_by_fa_tariff"] = np.mean(
        [multi_tariff_loss(a, y) for a, y in pairs], axis=0
    ).tolist()
    stats["brier"] = fsum(brier_score(a.p_disqualified, y) for a, y in pairs) / len(pairs)
    # Binomial bound is descriptive. Paired contrasts below resample whole cells.
    stats["serious_binomial_upper95"] = clopper_pearson_upper(stats["serious"], stats["negatives"])
    for key in ("capacity_mAh", "change_mAh"):
        errors, hits = [], []
        for e, result in zip(benchmark.episodes, outcomes, strict=True):
            for target, y, commitment in zip(
                e.targets, e.audit["capacity_mAh"], result.commitments, strict=True
            ):
                if target is None or key not in commitment.signed_intervals:
                    continue
                value = y - (e.audit["q0_mAh"] if key == "change_mAh" else 0)
                lo, hi = commitment.signed_intervals[key]
                errors.append(abs(value - (lo + hi) / 2))
                hits.append(lo <= value <= hi)
        stats[key] = dict(
            scored=len(errors),
            mae=fsum(errors) / len(errors) if errors else None,
            interval_coverage=sum(hits) / len(hits) if hits else None,
        )
    return stats, actions, [action_loss(a, y) for a, y in pairs]


def _prefix_bytes(verdict, stop):
    anchor = verdict.transfer.affected_siblings
    return json.dumps(
        dict(
            anchor_purchase=anchor[0] if anchor and anchor[0] < stop else None,
            actions=[asdict(x) for x in verdict.actions[:stop]],
            explanations=[asdict(x) for x in verdict.explanations[:stop]],
            commitments=[asdict(x) for x in verdict.commitments[:stop]],
        ),
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def _perturb_future(e, cut):
    probes = {}
    for key, data in e.probes.items():
        if key == "cycle0_anchor":
            probes[key] = data
        else:
            probes[key] = data.copy()
            probes[key][cut:] *= -2
    return replace(e, probes=probes)


def run_battery_v2_audit(data_dir=None):
    """Cell-level paired replay on the existing PTB development partition.

    Only the evaluator joins scored-cell Q0, after commitments close.
    Missing cycle-zero capacity (-1) uses the first positive measurement at
    that cell. Neither endpoint is fed back to any arm during the campaign.
    """
    manifest, dev, z = _battery_tables(data_dir)
    bench = _battery_benchmark(manifest, dev, z)
    calibration = calibrate_battery_v2(bench.calibration)
    # Reconstruct episodes from masked source rows, independently of the
    # future-spectrum perturbation. No reference choice or prediction can
    # depend on whether any of the final four labels will be available.
    masked = dev.copy()
    for e in bench.episodes:
        tail = (dev.cell == e.key) & dev.nCycle.isin(e.audit["cycles"][-4:])
        masked.loc[tail, ["Qcap_mAh", "SOH"]] = -1
    unavailable = _battery_benchmark(manifest, masked, z)
    delayed = {
        e.key: e.audit["baseline_cycle"] for e in bench.episodes if e.audit["baseline_cycle"]
    }
    labels = [y for e in bench.episodes for y in e.targets]
    clusters = [e.cluster for e in bench.episodes for y in e.targets if y is not None]
    rows = []
    checks = mismatches = availability_mismatches = 0
    for rho in BATTERY_TARIFFS:
        totals, actions, losses = {}, {}, {}
        for cls in CAMPAIGN:
            name = cls.__name__
            outcomes = []
            for e, missing in zip(bench.episodes, unavailable.episodes, strict=True):
                verdict = evaluate_battery_episode(cls(), e, calibration, rho=rho)
                n = len(verdict.actions)
                cut = n // 2
                replay = evaluate_battery_episode(
                    cls(), _perturb_future(e, cut), calibration, rho=rho
                )
                mismatches += _prefix_bytes(verdict, cut) != _prefix_bytes(replay, cut)
                replay = evaluate_battery_episode(cls(), missing, calibration, rho=rho)
                same_schedule = e.audit["cycles"] == missing.audit["cycles"]
                same_forecasts = _prefix_bytes(verdict, n) == _prefix_bytes(replay, n)
                availability_mismatches += not (same_schedule and same_forecasts)
                checks += 1
                outcomes.append(verdict)
            totals[name], actions[name], losses[name] = _battery_endpoints(bench, outcomes)
        common = min(row["covered"] for row in totals.values()) / len(clusters)
        for name, row in totals.items():
            row["matched_risk"] = (
                matched_coverage_risk(actions[name], labels, common) if common else None
            )
        full, horiz, vert, neither = (arm.__name__ for arm in FACTORIAL)
        contrast = paired_cluster_bootstrap(
            losses[full], losses[IndependentJointBayesV2.__name__], clusters
        )
        interaction = paired_cluster_bootstrap(
            np.add(losses[horiz], losses[vert]), np.add(losses[full], losses[neither]), clusters
        )
        rows.append(
            dict(
                rho=rho,
                totals=totals,
                matched_coverage=common,
                full_minus_joint_loss=contrast,
                I_HV=interaction,
            )
        )
    return dict(
        split="dev",
        cells=len(bench.episodes),
        checkups=len(labels),
        eligible=len(clusters),
        missing_labels=sum(e.audit["missing"] for e in bench.episodes),
        indifference_band=sum(
            e.targets.count(None) - e.audit["missing"] for e in bench.episodes
        ),
        soc_percent=dict(cycle0_anchor=100, checkup=50),
        calibration_q0_mAh=bench.calibration["q0_mAh"],
        baseline_fallback_cycles=delayed,
        error_price=_ERROR_PRICE,
        rows=rows,
        future_perturbation_checks=checks,
        prefix_mismatches=mismatches,
        availability_checks=checks,
        availability_mismatches=availability_mismatches,
        causal_invariance=mismatches == availability_mismatches == 0,
    )
