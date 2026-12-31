"""Paired instance inference, factorial effects, and search and pricing identities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import ceil, comb, isclose, isfinite, sqrt
from operator import index
from statistics import fmean
from typing import Any

import numpy as np

from .types import ARM_NAMES, PHASE1_ARM_NAMES, ArmRunResult


def _paired_columns(columns) -> np.ndarray:
    data = np.asarray(list(columns), dtype=float)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all():
        raise ValueError("expected nonempty, finite, equally sized instance vectors")
    return data.T


def _sign_test(diff: np.ndarray) -> dict[str, float]:
    """Exact binomial tails for the alternative of positive differences, omitting ties."""
    wins = int(np.count_nonzero(diff > 0))
    n = int(np.count_nonzero(diff))

    def tail(k: int) -> int:
        return sum(comb(n, j) for j in range(k + 1))

    return {
        "one_sided": tail(n - wins) / 2**n,
        "two_sided": min(1.0, 2 * tail(min(wins, n - wins)) / 2**n),
    }


def _max_t(diff: np.ndarray, n_boot: int, alpha: float, seed: int):
    n_boot = index(n_boot)
    if n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("require n_boot >= 1 and 0 < alpha < 1")
    n, k = diff.shape
    constant = np.all(diff == diff[0], axis=0)
    mean = diff[0].copy()
    mean[~constant] = diff[:, ~constant].mean(axis=0)
    centered = diff - mean
    se = centered.std(axis=0, ddof=1) / sqrt(n) if n > 1 else np.zeros(k)
    valid = ~constant & np.isfinite(se) & (se > 0)
    results = []
    for j in range(k):
        sign = _sign_test(diff[:, j])
        results.append({
            "mean_diff": float(mean[j]),
            "se": float(se[j]),
            "inferential_valid": bool(valid[j]),
            "ci": None,
            "p_max_t": None,
            "p_max_t_one_sided_pos": None,
            "p_max_t_two_sided": None,
            "p_sign": sign,
            "p_sign_one_sided": sign["one_sided"],
            "p_sign_two_sided": sign["two_sided"],
        })
    if not valid.any():
        return None, results

    # Resample entire instance rows, omitting undefined t statistics from both maxima.
    # Only the two maxima per draw need to survive the batch.
    centered = centered[:, valid]
    observed_se = se[valid]
    span = np.ptp(centered, axis=0)
    rng = np.random.default_rng(seed)
    signed = np.empty(n_boot)
    absolute = np.empty(n_boot)
    for start in range(0, n_boot, 1024):
        batch = slice(start, min(start + 1024, n_boot))
        draws = centered[rng.integers(n, size=(batch.stop - start, n))]
        boot_se = draws.std(axis=1, ddof=1) / sqrt(n)
        scales = np.where(
            (np.ptp(draws, axis=1) <= 1e-12 * span) | (boot_se <= 1e-9 * observed_se),
            observed_se,
            boot_se,
        )
        t = draws.mean(axis=1) / scales
        signed[batch] = t.max(axis=1)
        absolute[batch] = np.abs(t).max(axis=1)

    rank = ceil((1 - alpha) * n_boot) - 1
    critical = float(np.partition(absolute, rank)[rank])
    for j in np.flatnonzero(valid):
        estimate, error = float(mean[j]), float(se[j])
        observed = estimate / error
        exceed_signed = int(np.count_nonzero(signed >= observed))
        exceed_abs = int(np.count_nonzero(absolute >= abs(observed)))
        results[j]["ci"] = (estimate - critical * error, estimate + critical * error)
        results[j]["p_max_t_one_sided_pos"] = (exceed_signed + 1) / (n_boot + 1)
        results[j]["p_max_t_two_sided"] = (exceed_abs + 1) / (n_boot + 1)
        results[j]["p_max_t"] = results[j]["p_max_t_one_sided_pos"]  # Phase-0 alias.
    return critical, results


def paired_max_t_bootstrap(
    scores_by_arm: dict[str, Sequence[float]],
    contrasts: list[tuple[str, str]],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare a minus b on paired instances after averaging seeds per instance.

    Simultaneous two-sided intervals use the empirical quantile of max |t*|.
    The positive one-sided adjusted p-value uses max t* and the two-sided
    value uses max |t*|. Both use a plus-one Monte Carlo correction.
    The legacy p_max_t field aliases p_max_t_one_sided_pos.
    Each centered draw is studentized with its own SE. A constant draw uses
    the observed SE. Contrasts with fewer than two instances or a degenerate
    SE are excluded from the maxima and have inferential_valid=False, with
    ci and p_max_t set to None.

    The "contrasts" mapping is keyed by (a, b). Each entry includes mean_diff,
    se and exact one- and two-sided sign-test probabilities even when
    bootstrap inference is unavailable.
    """
    if not contrasts:
        raise ValueError("at least one contrast is required")
    data = _paired_columns(scores_by_arm.values())
    scores = dict(zip(scores_by_arm, data.T))
    diff = np.column_stack([scores[a] - scores[b] for a, b in contrasts])
    critical, results = _max_t(diff, n_boot, alpha, seed)
    return {
        "contrasts": dict(zip(contrasts, results)),
        "critical_value": critical,
        "n_instances": len(data),
    }


def factorial_interaction(
    y_m, y_a1, y_a2, y_b2, n_boot=10_000, alpha=0.05, seed=0,
) -> dict[str, Any]:
    """Estimate M − A1 − A2 + B2 with a paired, single-contrast bootstrap-t CI."""
    m, a1, a2, b2 = _paired_columns([y_m, y_a1, y_a2, y_b2]).T
    interaction = m - a1 - a2 + b2
    _, (result,) = _max_t(interaction[:, None], n_boot, alpha, seed)
    result["interaction"] = result["mean_diff"]
    return result


def factorial_2x2x2(
    scores_by_arm: Mapping[str, Sequence[float]],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Estimate bounds, routing and cuts effects on seed-averaged, paired instances.

    The paired bootstrap uses one simultaneous family, including the scheduler
    comparison when supplied. B measures the bundled bound policy, including
    initial class sorting and the post-feasibility bonus. Two-way interactions
    hold the third factor at zero. Main effects average over all four settings
    of the other two factors.
    """
    arms = PHASE1_ARM_NAMES[:8]
    missing = [arm for arm in arms if arm not in scores_by_arm]
    if missing:
        raise ValueError(f"missing factorial arms: {', '.join(missing)}")
    if "B2_flat_joint" in scores_by_arm:
        arms += ("B2_flat_joint",)
    data = _paired_columns(scores_by_arm[arm] for arm in arms)
    a0, a1, a0_c, a1_c, a2, a2_c, m_nr, m = data.T[:8]

    conditional = {
        "R_given_B0C0": a2 - a0,
        "B_given_R0C0": a1 - a0,
        "C_given_B0R0": a0_c - a0,
        "C_given_B0R1": a2_c - a2,
        "B_given_R1C0": m_nr - a2,
        "C_given_B1R1": m - m_nr,
    }
    if "B2_flat_joint" in scores_by_arm:
        conditional["Scheduler_A0_minus_B2"] = a0 - data[:, -1]
    main = {
        "R_main": ((a2 - a0) + (a2_c - a0_c) + (m_nr - a1) + (m - a1_c)) / 4,
        "B_main": ((a1 - a0) + (a1_c - a0_c) + (m_nr - a2) + (m - a2_c)) / 4,
        "C_main": ((a0_c - a0) + (a1_c - a1) + (a2_c - a2) + (m - m_nr)) / 4,
    }
    bc = a1_c - a1 - a0_c + a0
    interactions = {
        "I_BR": m_nr - a1 - a2 + a0,
        "I_RC": a2_c - a2 - a0_c + a0,
        "I_BC": bc,
        "I_BRC": (m - m_nr - a2_c + a2) - bc,
    }
    contrasts = {**conditional, **main, **interactions}
    diff = np.column_stack(tuple(contrasts.values()))
    critical, rows = _max_t(diff, n_boot, alpha, seed)
    results = dict(zip(contrasts, rows))
    return {
        "n_instances": len(data),
        "critical_value": critical,
        "conditional_effects": {key: results[key] for key in conditional},
        "main_effects": {key: results[key] for key in main},
        "interactions": {key: results[key] for key in interactions},
    }


def proposition_b_counts(H: int, S: int, m: int, b: int, d: int) -> dict[str, Any]:
    """Exact search cell sizes, expected ranks and equal-success query ratios."""
    H, S, m, b, d = map(index, (H, S, m, b, d))
    if not (1 <= S <= H and 1 <= d <= b and m >= 0):
        raise ValueError("require 1 <= S <= H, 1 <= d <= b and m >= 0")
    Z, C = b**m, d**m
    sizes = {
        "M_full": S * C,
        "A1_bound_only": S * Z,
        "A2_cert_routing": H * C,
        "B2_flat_joint": H * Z,
    }
    return {
        "Z": Z,
        "C": C,
        "N": sizes,
        "mean_leaf_tests": {a: Fraction(n + 1, 2) for a, n in sizes.items()},
        "query_ratios": {a: Fraction(n, S * C) for a, n in sizes.items()},
    }


def stronger_top_mq_mass(posterior_probs, q, D) -> Fraction:
    """Mass of the largest 1 + D + ... + D**(q-1) posterior probabilities.

    Interpret decimal probabilities exactly and normalize roundoff in unit mass.
    """
    q, D = index(q), index(D)
    probs = sorted((Fraction(str(p)) for p in posterior_probs), reverse=True)
    total = sum(probs, Fraction())
    if q < 0 or D < 1 or not probs or probs[-1] < 0 or not isclose(total, 1, rel_tol=1e-12):
        raise ValueError("require q >= 0, D >= 1 and a probability distribution")
    nodes = 0
    for _ in range(q):
        nodes = 1 + D * nodes
        if nodes >= len(probs):
            return Fraction(1)
    return sum(probs[:nodes], Fraction()) / total


def exact_survival_expected_tests(N, B) -> Fraction:
    """Sum the exact first-hit survival probabilities with B exchangeable winners."""
    N, B = index(N), index(B)
    if not 1 <= B <= N:
        raise ValueError("require 1 <= B <= N")
    denominator = comb(N, B)
    return sum(Fraction(comb(N - q, B), denominator) for q in range(N - B + 1))


def proposition_c_survival_curve(
    upper_bounds, oracle_values, L_grid, delta=None,
) -> list[dict[str, Any]]:
    """Count strict improvements and bound survivors at each L on finite classes.

    Pass parallel vectors or two mappings keyed by class. The upper sandwich
    count is available only for a supplied valid gap delta.
    These strict exceedance counts exclude ties even though the engine keeps them.
    """
    if isinstance(upper_bounds, Mapping) and isinstance(oracle_values, Mapping):
        if upper_bounds.keys() != oracle_values.keys():
            raise ValueError("bound and oracle class IDs differ")
        oracle_values = [oracle_values[key] for key in upper_bounds]
        upper_bounds = list(upper_bounds.values())
    bounds, values = _paired_columns([upper_bounds, oracle_values]).T
    if (bounds < values).any():
        raise ValueError("an upper bound is below its oracle value")
    if delta is not None:
        if not isfinite(delta) or delta < 0:
            raise ValueError("delta must be finite and nonnegative")
        ceilings = values + float(delta)
        if (bounds > ceilings).any():
            raise ValueError("delta must cover every relaxation gap")
    curve = []
    for level in L_grid:
        if not isfinite(level):
            raise ValueError("non-finite threshold")
        curve.append({
            "L": level,
            "S": int(np.count_nonzero(bounds > level)),
            "lower": int(np.count_nonzero(values > level)),
            "upper": None if delta is None else int(np.count_nonzero(ceilings > level)),
        })
    return curve


def _price_differences(V_m, F_m, V_p, F_p):
    """Accept policy means or vectors of held-out measurements."""
    def mean(x):
        if isinstance(x, (int, Fraction)):
            return x
        return float(x) if np.isscalar(x) else fmean(x)

    vm, fm, vp, fp = map(mean, (V_m, F_m, V_p, F_p))
    if not all(map(isfinite, (vm, fm, vp, fp))) or min(fm, fp) < 0:
        raise ValueError("require finite values and nonnegative failure counts")
    return vm - vp, fm - fp


def empirical_crossover_threshold(V_m, F_m, V_p, F_p) -> float | Fraction | None:
    """Return the signed crossing, preserving Fractions, or None for equal failures."""
    dv, df = _price_differences(V_m, F_m, V_p, F_p)
    return dv / df if df else None


def evaluate_heldout_price_predictions(
    c_hat, test_V_m, test_F_m, test_V_p, test_F_p, price_grid, *, m_fails_more=True,
) -> dict[str, Any]:
    """Compare development predictions with held-out mean net utilities by price.

    Set m_fails_more from the development sample. A crossing alone cannot
    identify the direction of the switch. Score ties as a distinct prediction.
    """
    if c_hat is None or not isfinite(c_hat):
        raise ValueError("a finite development crossing is required")
    c_hat = float(c_hat)
    dv, df = _price_differences(test_V_m, test_F_m, test_V_p, test_F_p)
    # Compare to the crossing directly to preserve ties at e.g. (1 / 1.9).
    test_crossing = dv / df if df else None

    def winner(gap):
        return "M" if gap > 0 else "P" if gap < 0 else "tie"

    predictions = []
    for price in price_grid:
        if not isfinite(price) or price < 0:
            raise ValueError("prices must be finite and nonnegative")
        price = float(price)
        predicted = winner(c_hat - price if m_fails_more else price - c_hat)
        if test_crossing is None:
            actual = winner(dv)
        else:
            actual = winner(test_crossing - price if df > 0 else price - test_crossing)
        predictions.append({
            "price": price,
            "predicted": predicted,
            "actual": actual,
            "correct": predicted == actual,
        })
    if not predictions:
        raise ValueError("at least one held-out price is required")
    return {"predictions": predictions, "accuracy": fmean(p["correct"] for p in predictions)}


def format_arm_summary_markdown(
    results_by_instance: Mapping[str, Mapping[str, ArmRunResult | Sequence[ArmRunResult]]],
) -> str:
    """Tabulate native-unit means with equal instance weight after averaging seeds."""
    lines = [
        "| Arm | Instances | Returned J | Feasible | CPU (s) | Failures | Cuts | Shadow cuts |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARM_NAMES:
        instances = []
        for results in results_by_instance.values():
            if arm not in results:
                continue
            runs = results[arm]
            if isinstance(runs, ArmRunResult):
                runs = [runs]
            if not runs:
                raise ValueError("each reported instance must have at least one seed")
            instances.append(np.mean([
                (r.returned_value, r.feasible, r.ledger.total_cpu_sec, r.ledger.n_failures,
                 r.ledger.n_cuts, r.ledger.n_shadow_cuts)
                for r in runs
            ], axis=0))
        if instances:
            value, feasible, cpu, failures, cuts, shadows = np.mean(instances, axis=0)
            lines.append(
                f"| `{arm}` | {len(instances)} | {value:.6g} | {feasible:.1%} | "
                f"{cpu:.4f} | {failures:.2f} | {cuts:.2f} | {shadows:.2f} |"
            )
    return "\n".join(lines)
