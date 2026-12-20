"""Official NAVSIM v2 scoring of frozen decisions, isolated from feature extraction."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np


METRICS = ("score", "NC", "DAC", "EP", "TTC", "comfort")
_MODES = ("R", "I", "F")


@dataclass(frozen=True)
class FrozenDetectionsTrafficAgents:
    """Replay complete IDM frames, including frame zero and log-replayed non-vehicles."""

    detections: tuple

    def __post_init__(self):
        object.__setattr__(self, "detections", tuple(self.detections))

    def simulate_environment(self, simulated_ego_states, metric_cache):
        if len(simulated_ego_states) != len(self.detections):
            raise ValueError("Frozen IDM and simulated ego horizons differ")
        return self.detections


class _ReferenceIDM:
    """Capture the native policy's output inside the official reference score call."""

    def __init__(self, idm):
        self.idm = idm
        self.frozen = None

    def simulate_environment(self, simulated_ego_states, metric_cache):
        if self.frozen is not None:
            raise RuntimeError("Reference IDM must be simulated exactly once per root")
        frames = self.idm.simulate_environment(simulated_ego_states, metric_cache)
        self.frozen = FrozenDetectionsTrafficAgents(frames)
        return self.frozen.detections


def _idm_policy(sampling, maps_root):
    from navsim.planning.simulation.observation.navsim_idm_agents import NavsimIDMAgents
    from navsim.traffic_agents_policies.navsim_IDM_traffic_agents import NavsimIDMTrafficAgents

    # Match common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml.
    observation = NavsimIDMAgents(
        target_velocity=10, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.0,
        decel_max=2.0, open_loop_detections_types=[], minimum_path_length=20,
        planned_trajectory_samples=None, planned_trajectory_sample_interval=None,
        radius=100, add_open_loop_parked_vehicles=True, idm_snap_threshold=3.0,
    )
    override = str(maps_root) if maps_root is not None else None
    return NavsimIDMTrafficAgents(sampling, observation, map_root_override=override)


def _metric_vector(result):
    # v2 returns (one-row DataFrame, simulated ego states).
    if isinstance(result, tuple):
        result = result[0]
    if hasattr(result, "iloc"):
        result = result.iloc[0]
    fields = (
        "pdm_score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
        "time_to_collision_within_bound", "history_comfort" if "history_comfort" in result else "comfort",
    )
    vector = np.asarray([result[key] for key in fields], dtype=float)
    if vector.shape != (len(METRICS),) or not np.isfinite(vector).all():
        raise ValueError("Invalid NAVSIM metric vector")
    return vector.tolist()


def _official_scorer(metric_cache):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator, scorer = PDMSimulator(sampling), PDMScorer(sampling)

    def score(poses, policy):
        # Scoring replaces observation detections. Isolate every policy and every mode.
        scene = copy(metric_cache)
        scene.observation = copy(metric_cache.observation)
        result = pdm_score(scene, Trajectory(poses=poses), sampling, simulator, scorer, policy)
        return _metric_vector(result)

    return score, sampling, LogReplayTrafficAgents(sampling)


def _poses(trajectory):
    poses = np.asarray(trajectory, dtype=float)
    if poses.shape != (8, 3) or not np.isfinite(poses).all():
        raise ValueError("Expected a finite (8, 3) ego-frame trajectory")
    return poses


def evaluate_replay(metric_cache, trajectories):
    """Label expanded candidates independently so each has its own progress denominator."""
    if not trajectories:
        return {}
    score, _, replay = _official_scorer(metric_cache)
    return {arm: score(_poses(trajectory), replay) for arm, trajectory in trajectories.items()}


def evaluate_replay_idm(metric_cache, trajectories, maps_root=None):
    """Score each candidate alone in each mode, with its own progress denominator."""
    if not trajectories:
        return {}
    score, sampling, replay = _official_scorer(metric_cache)
    result = {}
    for arm, trajectory in trajectories.items():
        poses = _poses(trajectory)
        result[arm] = {"R": score(poses, replay), "I": score(poses, _idm_policy(sampling, maps_root))}
    return result


def evaluate_rif(metric_cache, trajectories, maps_root=None):
    """Evaluate unique decisions once per mode using the actual simulated WoTE ego for F.

    If upstream nuPlan IDMAgent raises AssertionError on a degenerate map-rail fragment,
    exact LogReplay (R) scores are preserved and I/F are returned as None vectors so callers
    can exclude that upstream-invalid token transparently without silently dropping the root.
    """
    base = _poses(trajectories["A"])
    score, sampling, replay = _official_scorer(metric_cache)
    idm = _idm_policy(sampling, maps_root)
    reference = _ReferenceIDM(idm)
    idm_failed = False
    try:
        native = score(base, reference)
        if reference.frozen is None:
            raise RuntimeError("NAVSIM did not simulate reference traffic")
        frozen = score(base, reference.frozen)
        if not np.array_equal(native, frozen):
            raise ValueError("Reference scores differ under native and frozen IDM")
    except AssertionError:
        idm_failed = True
        native = [None] * len(METRICS)
        frozen = [None] * len(METRICS)
    scores = {base.tobytes(): {"R": score(base, replay), "I": native, "F": frozen}}
    result = {}
    for arm, trajectory in trajectories.items():
        poses = _poses(trajectory)
        key = poses.tobytes()
        if key not in scores:
            if idm_failed:
                scores[key] = {"R": score(poses, replay), "I": [None] * len(METRICS), "F": [None] * len(METRICS)}
            else:
                try:
                    i_val = score(poses, idm)
                    f_val = score(poses, reference.frozen)
                except AssertionError:
                    idm_failed = True
                    for entry in scores.values():
                        entry["I"] = [None] * len(METRICS)
                        entry["F"] = [None] * len(METRICS)
                    i_val = [None] * len(METRICS)
                    f_val = [None] * len(METRICS)
                scores[key] = {"R": score(poses, replay), "I": i_val, "F": f_val}
        result[arm] = scores[key]
    return result


def _aligned_metrics(rows, modes):
    if not rows or not rows[0]:
        raise ValueError("Expected at least one root and arm")
    arms = sorted(rows[0])
    if any(sorted(row) != arms for row in rows):
        raise ValueError("Inconsistent R/I/F arms")
    values = np.asarray([[[row[arm][mode] for mode in modes] for arm in arms] for row in rows], dtype=float)
    if values.shape != (len(rows), len(arms), len(modes), len(METRICS)) or not np.isfinite(values).all():
        raise ValueError("Expected six finite metrics per arm and traffic mode")
    return arms, values


def root_level_if_diagnostics(rows):
    """Count exact I/F differences before averaging over roots, arms or metrics."""
    arms, values = _aligned_metrics(rows, ("I", "F"))
    differences = np.abs(values[:, :, 0] - values[:, :, 1])
    return dict(max_abs_diff=float(differences.max()),
                nonzero_count=int(np.count_nonzero(differences)), total_entries=int(differences.size),
                per_arm_max_abs_diff=dict(zip(arms, differences.max(axis=(0, 2)).tolist())))


def aggregate_rif(rows, weights=None):
    """Average aligned root metrics and decompose I − R for every arm and metric.

    D_frozen measures how much the policy gain changes between the two fixed
    traffic sequences. Dropping this term would conflate that change with response.
    """
    if not rows or "A" not in rows[0]:
        raise ValueError("Reference arm A is required")
    arms, values = _aligned_metrics(rows, _MODES)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(rows),) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Expected one finite positive sampling weight per root")

    ref = arms.index("A")
    if not np.array_equal(values[:, ref, 1], values[:, ref, 2]):
        raise ValueError("Reference scores differ under native and frozen IDM")
    means = np.average(values, weights=weights, axis=0)
    r0, i0, f0 = means[ref]
    result = {}
    for arm, (r, i, f) in zip(arms, means):
        response = (i - i0) - (f - f0)
        environment = f0 - r0
        fixed_change = (f - f0) - (r - r0)
        if arm == "A" and np.any(response != 0.0):
            raise AssertionError("Nonzero reference response")
        if not np.allclose(i - r, environment + fixed_change + response, rtol=0.0, atol=1e-12):
            raise AssertionError("R/I/F decomposition failed")
        terms = {
            "R": r, "I": i, "F": f, "D_response": response,
            "D_environment": environment, "D_frozen": fixed_change,
        }
        result[arm] = {name: dict(zip(METRICS, vector.tolist())) for name, vector in terms.items()}
    return result
