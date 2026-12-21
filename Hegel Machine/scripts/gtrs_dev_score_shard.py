"""Score frozen GTRS-Dense DEV shortlists with native 10 Hz PDM and 2 Hz continuation inputs."""
from __future__ import annotations

import argparse
from copy import copy
import os
from pathlib import Path

import numpy as np

from hegel_drive_2d.layer15 import gtrs_adapter as ga
from hegel_drive_2d.layer15 import rif_eval, shards
from hegel_drive_2d.layer15.cache_io import read_metric_cache
from hegel_drive_2d.layer15.continuation import evaluate_continuation


def _official_scorer(metric_cache):
    """Mirror rif_eval's isolated single-candidate calls with explicit native sampling."""
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator, scorer = PDMSimulator(sampling), PDMScorer(sampling)

    def score(p40, policy):
        scene = copy(metric_cache)
        scene.observation = copy(metric_cache.observation)
        trajectory = Trajectory(poses=p40, trajectory_sampling=sampling)
        return rif_eval._metric_vector(pdm_score(scene, trajectory, sampling, simulator, scorer, policy))

    return score, sampling, LogReplayTrafficAgents(sampling)


def _score_root(job):
    root, poses_40, poses_8, directory, maps_root = job
    cache = read_metric_cache(directory, root)
    trajectories = {f"c{i}": p for i, p in enumerate(poses_8)}
    forks = evaluate_continuation(cache, dict(A=trajectories["c0"], **trajectories))
    score, sampling, replay = _official_scorer(cache)
    # Finish replay before invoking IDM. A degenerate nuPlan rail invalidates
    # the entire paired IDM slate for this root, even after a partial success.
    metrics_r = np.asarray([score(p, replay) for p in poses_40])
    try:
        metrics_i = np.asarray([score(p, rif_eval._idm_policy(sampling, maps_root)) for p in poses_40])
        valid = True
    except AssertionError:
        metrics_i = np.full(metrics_r.shape, np.nan)
        valid = False
    result = dict(metrics_r=metrics_r, metrics_i=metrics_i, idm_valid=valid)
    for prefix, mode in (("b0", "B0-Intent"), ("b1", "B1")):
        result[prefix + "_collision"] = [forks[t][mode]["collision"] for t in trajectories]
        result[prefix + "_q"] = [forks[t][mode]["Q"] for t in trajectories]
    return result


def _repeat_replay(roots, indices, results, directory, vocab_40, shortlists):
    """Compare all six metrics with fresh single calls, including on very small shards."""
    observed = {i: row["metrics_r"] for i, row in zip(indices, results)}
    sample = sorted(range(len(roots)), key=lambda i: i not in observed)[:5]

    def single(i):
        score, _, replay = _official_scorer(read_metric_cache(directory, roots[i]))
        return np.asarray([score(p, replay) for p in vocab_40[shortlists[i]]])

    errors = []
    for i in sample:
        first = observed[i] if i in observed else single(i)
        errors.append(np.max(np.abs(first - single(i))))
    error = float(np.max(errors))
    if not error <= 1e-6:
        raise ValueError(f"GTRS repeat-single replay parity failed ({error})")
    return dict(score_parity_ok=True, max_replay_parity_diff=error, parity_n=len(sample),
                parity_source="repeat_single")


def score_shard(args):
    roots = ga.load_dev_roots(args.roots_json)
    k, m = args.shard_idx, args.num_shards
    rows = shards._partition(roots, k, m)
    if shards._file_digest(args.vocab_npy) != ga.GTRS_VOCAB8192_SHA256:
        raise ValueError("GTRS vocabulary SHA-256 mismatch")
    vocab_40 = np.load(args.vocab_npy, allow_pickle=False)
    if vocab_40.shape != (ga.GTRS_VOCAB_SIZE, 40, 3) or not np.isfinite(vocab_40).all():
        raise ValueError("Expected a finite native GTRS vocabulary of shape (8192, 40, 3)")

    export, bindings = ga.load_gtrs_exports(args.export_dir, roots)
    ids = export["shortlists"][k::m]
    poses_8 = export["poses_8"][k::m]
    if not np.array_equal(vocab_40[:, ga.GTRS_SAMP8, :][ids].astype(np.float32), poses_8):
        raise ValueError("Exported poses differ from sampled native trajectories")
    directory, maps_root = args.metric_cache_dir.resolve(), args.maps_root.resolve()
    bindings = dict(bindings, metric_cache_dir=str(directory), maps_root=str(maps_root))
    try:
        saved, receipt = ga.read_gtrs_shard(args.out_dir, "score", k, m, roots, bindings)
    except ValueError:
        pass  # Missing, stale or incomplete shard.
    else:
        if np.array_equal(saved["shortlists"], ids):
            return receipt

    os.environ["NUPLAN_MAPS_ROOT"] = str(maps_root)
    jobs = ((r, vocab_40[indices], p8, directory, maps_root)
            for r, indices, p8 in zip(rows, ids, poses_8))
    results = shards._jobs(_score_root, jobs, args.workers)
    parity = {}
    if k == 0:
        parity = _repeat_replay(roots, range(k, len(roots), m), results, directory,
                                vocab_40, export["shortlists"])
    arrays = dict(tokens=np.asarray(shards._tokens(rows)), shortlists=ids)
    for key in results[0]:
        dtype = bool if key == "idm_valid" else np.int8 if key.endswith("_collision") else np.float32
        arrays[key] = np.asarray([row[key] for row in results], dtype=dtype)
    return ga.save_gtrs_shard(args.out_dir, "score", k, m, roots, arrays, bindings, **parity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roots-json", "export-dir", "out-dir", "metric-cache-dir", "maps-root", "vocab-npy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)
    if args.workers <= 0:
        parser.error("--workers must be positive")
    return score_shard(args)


if __name__ == "__main__":
    main()
