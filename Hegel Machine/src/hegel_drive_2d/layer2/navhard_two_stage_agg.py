"""Paired NAVSIM v2 aggregation and the frozen WoTE Top-1 branch diagnostic.

The frame pairing, overlap convention and metric order follow scene_aggregator.py,
pdm_enums.py and run_pdm_score.py at the NAVSIM revision pinned by this package.
All joins are by token. Every weight vector is in the supplied pair order.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np


TWO_FRAME_EXTENDED_COMFORT = 4
_COMFORT = "two_frame_extended_comfort"
_SUBMETRICS = (
    "no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
    "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound",
    "lane_keeping", "history_comfort",
)


def _index(records):
    if isinstance(records, Mapping):
        if any(row.get("token", key) != key for key, row in records.items()):
            raise ValueError("Token does not match record key")
        return records
    if hasattr(records, "to_dict"):
        if "token" not in records.columns:
            records = records.reset_index()
        records = records.to_dict("records")
    indexed = {}
    for row in records:
        token = row["token"]
        if token in indexed:
            raise ValueError(f"Duplicate score for {token}")
        indexed[token] = row
    return indexed


def _precomputed(row):
    value = row.get(_COMFORT)
    if value is None or np.isnan(float(value)):
        return None
    if not np.isfinite(float(value)):
        raise ValueError("Nonfinite precomputed comfort")
    return float(value)


def pair_comfort(now, prev, *, comfort_fn=None, interval_length=0.1):
    """Align the overlapping states and call the NAVSIM comfort function.

    An injected function receives (now[1,T,D], prev[1,T,D], seconds[T]).
    A precomputed value belongs to the current frame for one-stage scoring.
    """
    value = _precomputed(now)
    if value is not None:
        return value
    delta = float(now["start_time"]) - float(prev["start_time"])
    if not 0 < delta < .55 or not interval_length > 0:
        raise ValueError("Invalid frame interval")
    offset = round(delta / interval_length)
    current, previous = (np.asarray(r["ego_simulated_states"], float) for r in (now, prev))
    if (current.ndim != 2 or previous.shape != current.shape
            or not 0 < offset < len(current)):
        raise ValueError("No aligned simulated-state overlap")
    if comfort_fn is None:
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
            ego_is_two_frame_extended_comfort as comfort_fn,
        )
    seconds = np.arange(len(current) - offset) * interval_length
    return float(np.asarray(comfort_fn(current[None, :-offset], previous[None, offset:], seconds)).item())


def final_score(row, comfort):
    """Recompute ePDM on private copies. Only unpaired one-stage rows omit comfort."""
    metrics = np.array(row["weighted_metrics"], dtype=float, copy=True)
    weights = np.array(row["weighted_metrics_array"], dtype=float, copy=True)
    if metrics.shape != (5,) or weights.shape != metrics.shape:
        raise ValueError("Expected five NAVSIM weighted metrics and weights")
    if comfort is None or np.isnan(comfort):
        metrics[TWO_FRAME_EXTENDED_COMFORT] = weights[TWO_FRAME_EXTENDED_COMFORT] = 0.
    else:
        metrics[TWO_FRAME_EXTENDED_COMFORT] = comfort
    total = weights.sum()
    if total <= 0 or not np.isfinite(total) or not np.isfinite(metrics).all():
        raise ValueError("Invalid metric weight or score")
    score = row["multiplicative_metrics_prod"] * ((metrics * weights).sum() / total)
    if not np.isfinite(score):
        raise ValueError("Nonfinite ePDM score")
    return float(score)


def _gaussian(first, branches, sigma_squared):
    end = np.array([first["endpoint_x"], first["endpoint_y"]], float)
    starts = np.array([(r["start_point_x"], r["start_point_y"]) for r in branches], float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        raw = np.exp(-np.square(starts - end).sum(axis=1) / (2 * sigma_squared))
    total = raw.sum()
    if np.isnan(total) or np.isclose(total, 0.):
        return np.full(len(raw), 1. / len(raw)), True
    return raw / total, False


def _official_updates(pairs, records, interval_length, sigma_squared):
    """Delegate paired updates to NAVSIM only when scoring actual state arrays."""
    import pandas as pd
    from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator

    rows = [dict(records[t], token=t) for pair in pairs for t in pair]
    frame = pd.DataFrame(rows).set_index("token")
    frame["ego_simulated_states"] = [np.asarray(s, float) for s in frame["ego_simulated_states"]]
    aggregator = SceneAggregator(
        now_frame=pairs[0][0], previous_frame=pairs[0][1], second_stage=pairs[1:],
        score_df=frame, proposal_sampling=SimpleNamespace(interval_length=interval_length),
        sigma_squared=sigma_squared,
    )
    # The pinned implementation changes this process-global pandas option.
    with pd.option_context("mode.copy_on_write", True):
        return aggregator.aggregate_scores().set_index("token").to_dict("index")


def _mapping(pairs, records, names, sigma_squared, interval_length, comfort_fn, use_official):
    rows = [(records[a], records[b]) for a, b in pairs]
    if any(row.get("valid", True) not in (True, 1) for pair in rows for row in pair):
        raise ValueError("Invalid token score")
    comfort = []
    for now, prev in rows:
        a, b = _precomputed(now), _precomputed(prev)
        if a is not None and b is not None and a != b:
            raise ValueError("Inconsistent paired comfort")
        if a is None and b is None and any(
                r.get("ego_simulated_states") is None or "start_time" not in r for r in (now, prev)):
            raise ValueError("Missing comfort and simulated-state data")
        comfort.append(a if a is not None else b)

    updates = None
    if use_official and comfort_fn is None and all(c is None for c in comfort):
        updates = _official_updates(pairs, records, interval_length, sigma_squared)
        comfort = [updates[a][_COMFORT] for a, _ in pairs]
    values = []
    for (now, prev), c in zip(rows, comfort):
        if c is None:
            c = pair_comfort(now, prev, comfort_fn=comfort_fn, interval_length=interval_length)
        values.append([[final_score(r, c), c, *(r[name] for name in names[2:])] for r in (now, prev)])
    values = np.asarray(values, float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite paired metrics")

    weights, fallbacks = [], 0
    for side in range(2):
        w, uniform = _gaussian(rows[0][side], [r[side] for r in rows[1:]], sigma_squared)
        # Compute the fallback flag independently. A NaN branch must trigger
        # uniform weights even on pandas versions whose sum skips missing data.
        if updates is not None and not uniform:
            w = np.array([updates[p[side]]["weight"] for p in pairs[1:]], float)
        weights.append(w)
        fallbacks += int(uniform)
    return values, np.asarray(weights), fallbacks


def calculate_individual_mapping_scores(values, weights):
    """Reduce (pair, side, metric) scores with (side, branch) weights.

    Multiply stages *within* each side before averaging now and previous.
    The first pair is stage one. All remaining pairs are stage two.
    """
    stage1 = values[0]
    stage2 = (values[1:] * weights.T[:, :, None]).sum(axis=0) / weights.sum(axis=1)[:, None]
    return (stage1 * stage2).mean(axis=0), stage1.mean(axis=0), stage2.mean(axis=0)


def aggregate_two_stage(all_mappings, records, reference_records=None, *, sigma_squared=0.1,
                        comfort_fn=None, interval_length=0.1, use_official=True):
    """Compare a candidate against A on complete, jointly valid mappings.

    Pass score records as a DataFrame, sequence or token dictionary. Omit
    reference_records for A itself. Missing tokens invalidate the entire group.
    Precomputed comfort and injected comfort functions need only NumPy.
    Missing NAVSIM for state-only inputs is an error, never a substitute score.
    """
    if not np.isfinite(sigma_squared) or sigma_squared <= 0 or not interval_length > 0:
        raise ValueError("Invalid kernel variance or sampling interval")
    candidate = _index(records)
    baseline = candidate if reference_records is None or reference_records is records else _index(reference_records)
    names = ("score", _COMFORT) + tuple(k for k in _SUBMETRICS if any(k in r for r in candidate.values()))
    args = sigma_squared, interval_length, comfort_fn, use_official
    groups, invalid, effective = [], [], []
    fallbacks = disagreements = 0
    for (now, prev), branches in all_mappings.items():
        pairs = [(now, prev), *branches]
        try:
            if (not branches or any(len(p) != 2 for p in pairs)
                    or len({t for pair in pairs for t in pair}) != 2 * len(pairs)):
                raise ValueError("Empty, incomplete or duplicate frame pairs")
            data, weights, count = _mapping(pairs, candidate, names, *args)
            if baseline is candidate:
                reference, frozen = data, weights
            else:
                reference, frozen, _ = _mapping(pairs, baseline, names[:2], *args)
        except (KeyError, ValueError, AssertionError, TypeError) as exc:
            invalid.append(dict(now_token=now, prev_token=prev, reason=str(exc)))
            continue
        combined, stage1, stage2 = calculate_individual_mapping_scores(data, weights)
        fixed = float(calculate_individual_mapping_scores(data, frozen)[0][0])
        ref = float(calculate_individual_mapping_scores(reference, frozen)[0][0])
        official = float(combined[0])
        a, b = official - ref, fixed - ref
        disagree = abs(a) > 1e-12 and abs(b) > 1e-12 and (a > 0) != (b > 0)
        disagreements += int(disagree)
        fallbacks += count
        effective.extend(1. / np.square(weights).sum(axis=1))
        groups.append(dict(
            now_token=now, prev_token=prev, J_official=official, J_reference=ref, J_fixed=fixed,
            J_stage1=float(stage1[0]), J_stage2=float(stage2[0]), sign_disagreement=disagree,
            weights_now=weights[0].tolist(), weights_prev=weights[1].tolist(),
            weights_now_reference=frozen[0].tolist(), weights_prev_reference=frozen[1].tolist(),
            metrics=dict(zip(names, combined.tolist())), metrics_stage1=dict(zip(names, stage1.tolist())),
            metrics_stage2=dict(zip(names, stage2.tolist())),
        ))

    summary = {k: float(np.mean([g[k] for g in groups])) if groups else None
               for k in ("J_official", "J_fixed", "J_stage1", "J_stage2", "J_reference")}
    for key in ("metrics", "metrics_stage1", "metrics_stage2"):
        summary[key] = {k: float(np.mean([g[key][k] for g in groups])) if groups else None for k in names}
    return dict(
        summary, Delta_weight=summary["J_official"] - summary["J_fixed"] if groups else None,
        N_eff_branch={key: float(fn(effective)) if effective else None
                      for key, fn in (("mean", np.mean), ("median", np.median), ("min", np.min))},
        uniform_fallback_count=fallbacks, uniform_fallback_rate=fallbacks / len(effective) if groups else None,
        invalid_mapping_count=len(invalid), valid_mapping_count=len(groups), invalid_mappings=invalid,
        sign_disagreement_count=disagreements, groups=groups,
    )
