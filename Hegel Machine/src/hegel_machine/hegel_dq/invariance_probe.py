"""Stationary, matched-state diagnostics for impedance and optical measurements."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, inf, isfinite, sqrt

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import stdtrit


def _readings(values: ArrayLike, *, real: bool = False) -> np.ndarray:
    if real and np.iscomplexobj(values):
        raise ValueError("expected real measurements")
    data = np.asarray(values, dtype=complex if np.iscomplexobj(values) else float)
    if not data.size or not np.all(np.isfinite(data)):
        raise ValueError("expected nonempty, finite measurements")
    return data


@dataclass(frozen=True)
class CrossRatioResult:
    value: float | complex | np.ndarray | None
    sigma: float | np.ndarray | None
    valid: bool
    reason: str | None
    sigma_denom: float | np.ndarray


def compute_cross_ratio_invariant(
    z1: ArrayLike,
    z2: ArrayLike,
    z3: ArrayLike,
    sigma1: ArrayLike | None = None,
    sigma2: ArrayLike | None = None,
    sigma3: ArrayLike | None = None,
    denom_sigma_mult: float = 5.0,
    min_denom: float = 1e-9,
) -> CrossRatioResult:
    """Cancel a shared affine map, including any aging of that same form.

    The entire broadcast block must pass the guard. Choose the multiplier for
    the desired simultaneous coverage across the frequencies under test.
    Sigmas are independent RMS errors (complex modulus for impedance). Omitted
    terms contribute zero. With no uncertainty model the returned sigma is None.
    """
    if not all(isfinite(x) and x >= 0 for x in (min_denom, denom_sigma_mult)):
        raise ValueError("denominator guard parameters must be finite and nonnegative")
    sigmas = (sigma1, sigma2, sigma3)
    errors = [_readings(0 if s is None else s, real=True) for s in sigmas]
    if any(np.any(s < 0) for s in errors):
        raise ValueError("measurement uncertainties must be nonnegative")
    a, b, c, s1, s2, s3 = np.broadcast_arrays(_readings(z1), _readings(z2), _readings(z3), *errors)
    denom = c - b
    sigma_denom = np.hypot(s2, s3)
    threshold = np.maximum(min_denom, denom_sigma_mult * sigma_denom)
    if np.any(np.abs(denom) <= threshold):
        return CrossRatioResult(None, None, False, "DENOMINATOR_NEAR_ZERO", sigma_denom)

    ratio = (a - b) / denom
    sigma = None
    if any(s is not None for s in sigmas):
        # Jacobian (1, I - 1, -I) / denom accounts for the shared z2 reading.
        sigma = np.hypot(np.hypot(s1, np.abs(ratio - 1) * s2), np.abs(ratio) * s3)
        sigma = sigma / np.abs(denom)
    return CrossRatioResult(ratio, sigma, True, None, sigma_denom)


@dataclass(frozen=True)
class AdditivityTestResult:
    interaction: float | complex
    standard_error: float
    confidence_radius: float
    verdict: str


def crossed_additivity_interaction(
    y_iA: ArrayLike,
    y_iB: ArrayLike,
    y_jA: ArrayLike,
    y_jB: ArrayLike,
    equivalence_band: float,
    *,
    alpha: float = 0.05,
) -> AdditivityTestResult:
    """Compare the paired interaction confidence set to a practical band.

    Each index is an independent matched block. Assume Gaussian block contrasts.
    For complex responses a disk encloses Bonferroni Student intervals for
    real and imaginary parts. One block alone cannot estimate repeatability.
    """
    if not isfinite(equivalence_band) or equivalence_band < 0 or not 0 < alpha < 1:
        raise ValueError("require a finite nonnegative band and 0 < alpha < 1")
    groups = [_readings(y) for y in (y_iA, y_iB, y_jA, y_jB)]
    if any(y.ndim > 1 or y.shape != groups[0].shape for y in groups):
        raise ValueError("provide four matched scalars or equally sized vectors")
    a, b, c, d = groups
    differences = (a - b) - (c - d)
    mean = differences.mean().item()
    n = differences.size
    if n == 1:
        return AdditivityTestResult(mean, inf, inf, "INCONCLUSIVE")

    se = float(differences.std(ddof=1)) / sqrt(n)
    components = 2 if np.iscomplexobj(differences) else 1
    radius = -float(stdtrit(n - 1, alpha / (2 * components))) * se
    if abs(mean) + radius <= equivalence_band:
        verdict = "EQUIVALENT_WITHIN_BAND"
    elif abs(mean) - radius > equivalence_band:
        verdict = "INTERACTION_DETECTED"
    else:
        verdict = "INCONCLUSIVE"
    return AdditivityTestResult(mean, se, radius, verdict)


@dataclass(frozen=True)
class OpticalDQResult:
    """The product gI is measurable. The pair (g, I) needs an independent reference."""

    delta: float | None
    gain_intensity: float | None
    normalized_difference: float | None
    valid: bool
    saturated: bool
    reason: str | None
    gain_intensity_identifiable: bool = field(default=False, init=False)
    gauge_certificate: str = field(
        default="(g, I) -> (lambda*g, I/lambda) preserves every angle for lambda > 0",
        init=False,
    )


def optical_malus_duhem_quine_check(
    angles_rad: ArrayLike,
    intensities: ArrayLike,
    dark_offset: float = 0.0,
    max_delta: float = np.pi / 4,
    *,
    saturation_level: float | None = None,
    clipped: ArrayLike = False,
) -> OpticalDQResult:
    """Invert the dark-corrected Malus pair within the principal angle branch.

    Supply the raw detector ceiling or a clipping flag/mask. For integer data
    the default ceiling is the dtype maximum. Two positive floating readings
    alone cannot distinguish upper clipping from a different scale and angle.
    """
    angles = _readings(angles_rad, real=True)
    raw = _readings(intensities, real=True)
    if angles.ndim != 1 or angles.shape != raw.shape:
        raise ValueError("angles and intensities must be matched vectors")
    if not isfinite(dark_offset) or not 0 < max_delta <= np.pi / 4:
        raise ValueError("require a finite dark offset and 0 < max_delta <= pi/4")
    dtype = np.asarray(intensities).dtype
    if saturation_level is None and np.issubdtype(dtype, np.integer):
        saturation_level = np.iinfo(dtype).max
    if saturation_level is not None and not isfinite(saturation_level):
        raise ValueError("saturation_level must be finite")
    if np.any(clipped) or (saturation_level is not None and np.any(raw >= saturation_level)):
        return OpticalDQResult(None, None, None, False, True, "DETECTOR_SATURATED")

    # Malus' law is pi-periodic. Average repeated observations at each setting.
    wrapped = (angles + np.pi / 2) % np.pi - np.pi / 2
    corrected = raw - dark_offset
    minus, plus = (
        corrected[np.isclose(wrapped, target, rtol=0, atol=1e-8)]
        for target in (-np.pi / 4, np.pi / 4)
    )
    if not minus.size or not plus.size:
        return OpticalDQResult(None, None, None, False, False, "MISSING_QUADRATURE_PAIR")
    if np.any(minus <= 0) or np.any(plus <= 0):
        return OpticalDQResult(None, None, None, False, True, "DARK_FLOOR_OR_CLIPPING")
    left, right = float(minus.mean()), float(plus.mean())
    product = left + right
    difference = (left - right) / product
    # sin(2 delta) = difference. Use cos(2 delta) > 0 to resolve near-endpoints.
    delta = 0.5 * atan2(left - right, 2 * sqrt(left) * sqrt(right))
    if abs(delta) >= max_delta:
        return OpticalDQResult(None, product, difference, False, False, "ANGLE_OUT_OF_RANGE")
    return OpticalDQResult(delta, product, difference, True, False, None)
