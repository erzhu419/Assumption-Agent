"""Train-only mathematical priors and validation-based withdrawal."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from typing import Callable

import numpy as np
from scipy.stats import rankdata


@dataclass(frozen=True)
class Principle:
    id: str
    name: str
    math_description: str
    generic_templates: tuple[str, ...]
    associated_cliff_warnings: tuple[tuple[str, str, str], ...]
    ast_matcher: Callable[[dict], bool]


def _principle(key, description, template, cliff, family, warning, matcher):
    name = key.split("_", 1)[1].replace("_", " ")
    return Principle(key, name, description, (template,), ((cliff, family, warning),), matcher)


# A warning describes how the motif can fail when contradicted by the observations.
_BOUNDARY = "CLIFF_1_BOUNDARY_EXPLOSION"
_DOMAIN = "CLIFF_2_DOMAIN_SIGN_VIOLATION"
_SATURATION = "CLIFF_3_SATURATION_MISS"
_PARITY = "CLIFF_4_OSCILLATION_PARITY_MISS"
_REGIME = "CLIFF_5_REGIME_COLLAPSE"
_FRAGILITY = "CLIFF_6_PARAM_FRAGILITY"

PRINCIPLES = {p.id: p for p in (
    _principle("M01_affine_additive", "Combine independent first-order contributions.",
               "c_i+c_j*x_i+c_k*x_j", _REGIME, "additive_only", "Test an interaction.",
               lambda s: s["family_tag"] in ("additive_only", "poly_low_deg")
               and s["max_poly_degree"] <= 1 and not s["has_cross_term"]),
    _principle("M02_low_order_interaction", "Allow a bilinear correction.",
               "c_i*x_i+c_j*x_i*x_j", _BOUNDARY, "multiplicative_cross", "Check joint growth.",
               lambda s: s["has_cross_term"] and s["max_poly_degree"] <= 2),
    _principle("M03_rational_saturation", "Balance numerator and denominator growth.",
               "c_i*x_i/(c_j+x_i)", _SATURATION, "rational", "Check for a false plateau.",
               lambda s: s["has_div"] and not s["has_reciprocal"] and not s["has_exp"]),
    _principle("M04_sigmoidal_transition", "Connect two levels smoothly.",
               "c_i*tanh(c_j*x_i+c_k)", _REGIME, "sigmoidal", "Test both limiting levels.",
               lambda s: s["has_tanh"] or s["has_arctan"] or (s["has_exp"] and s["has_div"])),
    _principle("M05_exponential_relaxation", "Approach an offset at a relative rate.",
               "c_i+c_j*exp(-c_k*x_i)", _BOUNDARY, "exp_form", "Check the exponent sign.",
               lambda s: s["has_exp"] and not s["has_even_power"]),
    _principle("M06_periodic_trigonometric", "Model repeated phases.",
               "c_i*sin(c_j*x_i+c_k)", _PARITY, "trig_coupled", "Check for spurious cycles.",
               lambda s: s["has_trig"]),
    _principle("M07_localized_bell_peak", "Localize variation around a center.",
               "c_i*exp(-c_j*(x_i-c_k)**2)", _REGIME, "exp_form", "Verify both tails.",
               lambda s: s["has_localized_peak"]),
    _principle("M08_power_law_allometric", "Scale by a constant exponent.",
               "c_i*abs(x_i)**c_j", _BOUNDARY, "poly_high_deg", "Reduce the exponent.",
               lambda s: s["has_power"] or s["has_sqrt"]),
    _principle("M09_logarithmic_sublinear", "Reduce slope as the input grows.",
               "c_i*log(1+c_j*x_i)", _DOMAIN, "log_form", "Keep log arguments positive.",
               lambda s: s["has_log"]),
    _principle("M10_factorized_multiplicative", "Modulate one factor with another.",
               "(c_i+x_i)*(c_j+x_j)", _REGIME, "multiplicative_cross", "Test separate offsets.",
               lambda s: s["has_cross_term"]),
    _principle("M11_odd_antisymmetric_damping", "Change sign under reflection.",
               "x_i*(c_i+c_j*x_i**2)", _PARITY, "poly_high_deg", "Check reflection symmetry.",
               lambda s: s["has_odd_power"] or s["has_tanh"]
               or (s["max_poly_degree"] == 3 and not s["has_cross_term"])),
    _principle("M12_reciprocal_inverse_term", "Represent strong inverse variation.",
               "c_i/(c_j+x_i)", _DOMAIN, "rational", "Keep poles outside the support.",
               lambda s: s["has_reciprocal"]),
)}


def _unit(value):
    return float(np.clip(value, 0, 1))


def _corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x @ y) / scale) if scale else 0.0


def _slope(x, y):
    x = x - x.mean()
    return float((x @ (y - y.mean())) / (x @ x)) if x.any() else 0.0


def _interaction_gain(X, y):
    """Fraction of total variation additionally explained by pairwise products."""
    if X.shape[1] == 1 or not y.std():
        return 0.0
    z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    target = (y - y.mean()) / y.std()
    additive = np.column_stack((np.ones(len(y)), z, z**2, z**3))
    products = [a * b for a, b in combinations(z.T, 2)]

    def error(A):
        ridge = A.T @ A + 1e-5 * np.eye(A.shape[1])
        residual = target - A @ np.linalg.solve(ridge, A.T @ target)
        return np.mean(residual**2)

    return _unit(error(additive) - error(np.column_stack([additive, *products])))


def _parity(x, y):
    """Compare opposite inputs only where both signs have observed support."""
    radius = min(-x[0], x[-1])
    if radius <= 0 or min((x < 0).sum(), (x > 0).sum()) < 4 or not y.std():
        return 0.0, 0.0
    q = np.linspace(0, radius, 33)[1:]
    left, right = np.interp(-q, x, y), np.interp(q, x, y)
    scale = np.linalg.norm(left) + np.linalg.norm(right)
    variation = np.linalg.norm(np.r_[left, right] - np.mean([left, right]))
    odd = _unit(1 - np.linalg.norm(left + right) / scale) if scale else 0.0
    even = _unit(1 - np.linalg.norm(left - right) / variation) if variation else 0.0
    return odd, even


def _shape_scores(x, y, monotonicity):
    if len(y) < 5 or not np.ptp(y):
        return 0.0, 0.0, 0.0, 0.0
    # Regular spacing prevents dense regions from dominating the frequency estimate.
    values = np.interp(np.linspace(x[0], x[-1], len(x)), x, y)
    diff = np.diff(values)
    signs = np.sign(diff[np.abs(diff) > 1e-10 * np.ptp(values)])
    turns = np.count_nonzero(signs[1:] != signs[:-1])
    density = turns / (len(y) - 2)
    spectrum = np.abs(np.fft.rfft(values - values.mean()))[1:]
    ratio = float(spectrum.max() / spectrum.mean()) if spectrum.any() else 0.0
    concentration = (spectrum.max() / np.linalg.norm(spectrum))**2 if spectrum.any() else 0.0
    # A trend alone can create a large first FFT bin. Require substantial reversals
    # that survive local smoothing, and discount nearly monotone rank order.
    width = max(1, len(values) // 40)
    smoothed = np.convolve(values, np.ones(width) / width, mode="valid")
    travel = np.abs(np.diff(smoothed)).sum() - abs(smoothed[0] - smoothed[-1])
    reversals = _unit(travel / (1.5 * np.ptp(values))) if np.ptp(values) else 0.0
    oscillation = (_unit(ratio / 5) * _unit(density * (len(y) - 2) / 2)
                   * _unit(2 * concentration) * reversals * _unit((1 - monotonicity) / 0.4))
    prominence = max(0, values.max() - max(values[0], values[-1]))
    peak = 2 * prominence / np.abs(diff).sum() if prominence else 0.0
    return _unit(peak), oscillation, ratio, density


def profile_train_data(X_train, y_train) -> dict:
    """Estimate shape on the strongest rank axis and interactions on all axes."""
    X = np.asarray(X_train, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y_train, dtype=float).reshape(-1)
    if X.ndim != 2 or not X.shape[1] or len(X) != len(y) or not len(y):
        raise ValueError("Expected a nonempty feature matrix and matching target")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Training data must be finite")
    ranks = rankdata(y)
    correlations = [abs(_corr(rankdata(column), ranks)) for column in X.T]
    axis = int(np.argmax(correlations))
    x, inverse, counts = np.unique(X[:, axis], return_inverse=True, return_counts=True)
    values = np.bincount(inverse, weights=y) / counts
    q = max(1, len(x) // 4)
    low = _slope(x[:q], values[:q])
    high = _slope(x[-q:], values[-q:])
    inner = _slope(x[q:-q], values[q:-q]) if len(x) > 2*q else 0.0
    edge = "low" if abs(low) < abs(high) else "high"
    outer = low if edge == "low" else high
    odd, even = _parity(x, values)
    peak, oscillation, fft_ratio, turns = _shape_scores(x, values, max(correlations))
    y_rms = np.linalg.norm(values) / np.sqrt(len(x))
    near = np.argsort(abs(x))[:max(1, len(x) // 10)]
    vanishing = 0.0
    if y_rms and min(abs(x)) <= 0.1 * max(abs(x)):
        vanishing = _unit(1 - np.mean(abs(values[near])) / y_rms)
    decay = 0.0
    if x[0] >= 0 and low * values[0] < 0 and abs(values[-1]) < abs(values[0]):
        decay = _unit(1 - abs(inner / low)) * _unit(max(correlations))
    valid = (x > 0) & (values != 0)
    power = 0.0
    if valid.sum() >= max(4, len(x) * 0.8):
        power = abs(_corr(np.log(x[valid]), np.log(abs(values[valid]))))
    return {
        "n_vars": X.shape[1], "dominant_var": axis,
        "y_strictly_positive": bool(y.min() > 0),
        "y_changes_sign": bool(y.min() < 0 < y.max()),
        "max_spearman_abs": _unit(max(correlations)),
        "linearity": _unit(abs(_corr(X[:, axis], y))),
        "power_correlation": _unit(power),
        "inner_slope": inner, "outer_slope": outer, "outer_edge": edge,
        "outer_saturation_ratio": abs(outer) / (abs(inner) + 1e-8),
        "both_edges_ratio": max(abs(low), abs(high)) / (abs(inner) + 1e-8),
        "unimodal_peak_score": peak, "oscillation_score": oscillation,
        "fft_peak_ratio": fft_ratio, "turning_point_density": turns,
        "odd_parity_score": odd, "even_parity_score": even,
        "nonadditivity_gain": _interaction_gain(X, y),
        "zero_vanishing_score": vanishing, "steep_small_x_decay": decay,
    }


def align_principles(signature, misaligned=False) -> dict:
    """Use bounded shape heuristics. No score uses fitted validation errors."""
    s = signature
    multi = int(s["n_vars"] > 1)
    positive = int(s["y_strictly_positive"])
    mono = s["max_spearman_abs"]
    linear = s.get("linearity", mono)
    flat = _unit(1 - s["outer_saturation_ratio"])
    both = _unit(1 - s.get("both_edges_ratio", 1))
    upper_flat = flat if s.get("outer_edge") != "low" else both
    peak, cycles = s["unimodal_peak_score"], s["oscillation_score"]
    odd = s["odd_parity_score"] * int(s["y_changes_sign"])
    gain, zero = s["nonadditivity_gain"], s["zero_vanishing_score"]
    decay = s["steep_small_x_decay"]
    scores = {
        "M01_affine_additive": 1.5*linear - 0.6 - 0.45*flat - 0.8*gain - 0.5*cycles,
        "M02_low_order_interaction": 0.55*multi + 1.5*gain - 0.45,
        "M03_rational_saturation": 1.4*upper_flat*mono + 0.25*positive + 0.35*zero - 0.3 - 0.4*cycles,
        "M04_sigmoidal_transition": 1.1*both*mono + 0.3*odd - 0.4 - 0.4*cycles,
        "M05_exponential_relaxation": 0.55*flat*mono + 0.6*decay + 0.3*positive - 0.4,
        "M06_periodic_trigonometric": 1.65*cycles - 0.65,
        "M07_localized_bell_peak": 1.3*peak + 0.25*s["even_parity_score"] - 0.55 - 0.45*cycles,
        "M08_power_law_allometric": 0.8*s.get("power_correlation", 0)**24 + 0.55*zero*mono - 0.4,
        "M09_logarithmic_sublinear": upper_flat*mono*(1 - decay) + 0.25*positive + 0.3*zero - 0.45,
        "M10_factorized_multiplicative": multi*(0.35 + 1.1*gain + 0.5*zero) - 0.5,
        "M11_odd_antisymmetric_damping": 1.35*odd + 0.2*zero - 0.55,
        "M12_reciprocal_inverse_term": 1.1*decay + 0.3*positive - 0.55,
    }
    bounded = {key: float(np.clip(scores[key], -1, 1)) for key in PRINCIPLES}
    order = sorted(bounded, key=bounded.get, reverse=True)
    if misaligned:
        # Invert both ends to avoid seeding cliffs against the active motifs.
        active, negative = order[-3:][::-1], order[:2]
    else:
        active = [key for key in order if bounded[key] > 0.15][:3]
        negative = [key for key in reversed(order) if bounded[key] < -0.15][:2]
    return {"scores": bounded, "top_positive": active, "top_negative": negative}


class PriorAlignmentState:
    """Keep evidence for each selected principle and retire falsified motifs."""

    def __init__(self, signature, misaligned=False):
        alignment = align_principles(signature, misaligned)
        self.scores = alignment["scores"]
        self.initial_ids = alignment["top_positive"]
        self.negative_ids = alignment["top_negative"]
        self.aligned_principles_initial = len(self.initial_ids)
        self.principles = {key: self._entry() for key in self.initial_ids}
        self.turn = 0
        self.best = float("inf")
        self.prior_matched_candidates = 0
        self.withdrawal_events = []
        self.discovery_promotions = 0

    @staticmethod
    def _entry():
        return dict(status="active", turns_without_gain=0, aligned_val_nmses=[],
                    unaligned_val_nmses=[], cliff_hits=0, withdrawal_turn=None,
                    withdrawal_reason=None)

    @property
    def withdrawals_count(self):
        return len(self.withdrawal_events)

    def seed_cliffs(self):
        for key in self.negative_ids:
            yield from PRINCIPLES[key].associated_cliff_warnings

    def update_after_turn(self, turn_results, best_val_nmse_improved):
        from .evaluator import extract_structural_signature

        self.turn += 1
        active = {key for key, state in self.principles.items() if state["status"] == "active"}
        matches = []
        for result in turn_results:
            sig = extract_structural_signature(result["expr"])
            ids = {key for key, p in PRINCIPLES.items() if p.ast_matcher(sig)}
            matches.append(ids)
            self.prior_matched_candidates += int(bool(ids & active))
        score = min(result["val_nmse"] for result in turn_results)
        winners = set().union(*(ids for row, ids in zip(turn_results, matches)
                                if row["val_nmse"] == score))
        previous_best = self.best
        self.best = min(self.best, score)

        for key, state in self.principles.items():
            if key not in active:
                continue
            aligned = state["aligned_val_nmses"]
            other = state["unaligned_val_nmses"]
            for result, ids in zip(turn_results, matches):
                if key in ids:
                    aligned.append(result["val_nmse"])
                    state["cliff_hits"] += len(result["cliffs"])
                else:
                    other.append(result["val_nmse"])
            if best_val_nmse_improved and key in winners:
                state["turns_without_gain"] = 0
                continue
            state["turns_without_gain"] += 1
            if state["turns_without_gain"] < 2 or not aligned:
                continue
            baseline = np.median(other) if other else self.best
            aligned_median = np.median(aligned)
            if aligned_median > 1.25 * baseline:
                reason = "Median validation error exceeded the reference by over 25%."
            elif state["cliff_hits"] >= 2 and aligned_median >= 0.9 * baseline:
                reason = "At least two cliffs without sustained validation gain."
            else:
                continue
            state.update(status="withdrawn", withdrawal_turn=self.turn, withdrawal_reason=reason)
            self.withdrawal_events.append(dict(id=key, turn=self.turn, reason=reason))

        # Promote only after a measured improvement over a previous turn.
        if (best_val_nmse_improved and np.isfinite(previous_best) and score < 0.8 * previous_best
                and not winners & active):
            novel = [key for key in PRINCIPLES if key in winners and key not in self.principles]
            if novel:
                key = max(novel, key=self.scores.get)
                self.principles[key] = self._entry()
                self.principles[key].update(discovery_turn=self.turn, aligned_val_nmses=[score])
                self.discovery_promotions += 1

    def render_prior_summary(self, max_chars=750):
        lines = ["Aligned priors (warm-start active motifs; avoid FALSIFIED; i,j,k are index placeholders)."]
        withdrawn = [key for key, state in self.principles.items() if state["status"] == "withdrawn"]
        if withdrawn:
            lines.append("FALSIFIED — do NOT rely on this motif (" + ", ".join(withdrawn) + ")")
        for key, state in self.principles.items():
            if state["status"] == "active":
                trust = abs(self.scores[key]) if key in self.initial_ids else 1.0
                lines.append(f"{key} trust={trust:.2f} {PRINCIPLES[key].generic_templates[0]}")
        return "\n".join(lines)[:max_chars]

    def snapshot(self):
        return dict(aligned_principles_initial=self.aligned_principles_initial,
                    initial_ids=self.initial_ids.copy(), negative_ids=self.negative_ids.copy(),
                    scores=self.scores.copy(), prior_matched_candidates=self.prior_matched_candidates,
                    withdrawals_count=self.withdrawals_count,
                    withdrawal_events=deepcopy(self.withdrawal_events),
                    discovery_promotions=self.discovery_promotions,
                    principles=deepcopy(self.principles))
