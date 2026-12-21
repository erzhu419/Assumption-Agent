"""Export a DEV-only camera shard using the GTRS-Dense vocabulary forward pass.

Use the GTRS environment with NAVSIM_DEVKIT_ROOT pointing at GTRS and
OPENSCENE_DATA_ROOT at the OpenScene dataset. The default locations under
--hbase are GTRS/ and dataset/. GTRS_CKPT and GTRS_VOCAB_NPY can point at
the pinned files in a separate model store.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from hegel_drive_2d.layer15 import gtrs_adapter as ga, shards
from hegel_drive_2d.predicate_dsl import PrefixInvarianceVerifier


_OUTPUTS = {
    "nc": "no_at_fault_collisions",
    "dac": "drivable_area_compliance",
    "ttc": "time_to_collision_within_bound",
    "ep": "ego_progress",
    "ddc": "driving_direction_compliance",
    "lk": "lane_keeping",
    "tlc": "traffic_light_compliance",
}


def _locations(hbase):
    devkit_default = hbase / "repos/GTRS" if (hbase / "repos/GTRS").is_dir() else hbase / "GTRS"
    devkit = Path(os.environ.get("NAVSIM_DEVKIT_ROOT", devkit_default))
    dataset = Path(os.environ.get("OPENSCENE_DATA_ROOT", hbase / "dataset"))
    return devkit, dataset


def _assets(hbase):
    devkit, dataset = _locations(hbase)

    def locate(variable, name, directories):
        if variable in os.environ:
            return Path(os.environ[variable])
        for directory in directories:
            if (directory / name).is_file():
                return directory / name
        raise FileNotFoundError(f"Cannot locate {name} under {hbase}. Set {variable}.")

    ckpt = locate("GTRS_CKPT", "gtrs_dense_vov.ckpt",
                  [base / folder for base in (hbase, devkit, dataset)
                   for folder in ("ckpts/GTRS", "checkpoints", "ckpts", "models", "")])
    vocab = locate("GTRS_VOCAB_NPY", "8192.npy", (devkit / "traj_final", hbase / "repos/GTRS/traj_final",
                                                  hbase / "traj_final", hbase))
    return ckpt, vocab


def _locate_vov_ckpt(hbase, devkit, dataset):
    if "GTRS_VOV_CKPT" in os.environ:
        return Path(os.environ["GTRS_VOV_CKPT"])
    for base in (hbase, devkit, dataset):
        for folder in ("ckpts/GTRS", "models", "ckpts", "checkpoints", ""):
            candidate = base / folder / "dd3d_det_final.pth"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Cannot locate dd3d_det_final.pth under {hbase}. Set GTRS_VOV_CKPT.")


def _collate_features(flist):
    import torch

    batch = {}
    for fk, v0 in flist[0].items():
        if isinstance(v0, torch.Tensor):
            batch[fk] = torch.stack([f[fk] for f in flist], dim=0).cuda()
        elif isinstance(v0, list):
            batch[fk] = [
                torch.stack([f[fk][i] for f in flist], dim=0).cuda()
                if isinstance(v0[i], torch.Tensor) else None
                for i in range(len(v0))
            ]
        else:
            batch[fk] = v0
    return batch


def _infer(rows, hbase, ckpt_path, vocab_path, batch_size):
    """Keep the heavyweight GTRS imports entirely on the inference path."""
    devkit, dataset = _locations(hbase)
    vov_ckpt = _locate_vov_ckpt(hbase, devkit, dataset)
    os.environ.setdefault("NAVSIM_DEVKIT_ROOT", str(devkit))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", str(dataset))
    os.environ.setdefault("NUPLAN_MAPS_ROOT", str(dataset / "maps"))
    sys.path.insert(0, str(devkit))
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from navsim.common.dataclasses import SensorConfig
    from navsim.common.dataloader import SceneFilter, SceneLoader

    sensors = SensorConfig(cam_f0=[3], cam_l0=[3], cam_l1=[], cam_l2=[3], cam_r0=[3],
                           cam_r1=[], cam_r2=[3], cam_b0=[3], lidar_pc=[])
    tokens = shards._tokens(rows)
    selection = SceneFilter(num_history_frames=4, num_future_frames=8, frame_interval=1,
                            tokens=tokens, log_names=sorted({r["log_name"] for r in rows}),
                            include_synthetic_scenes=False)
    loader = SceneLoader(data_path=dataset / "navsim_logs/trainval",
                         original_sensor_path=dataset / "sensor_blobs/trainval",
                         scene_filter=selection, sensor_config=sensors)
    if set(loader.tokens) != set(tokens):
        raise ValueError("GTRS camera inputs do not cover the exact DEV shard")
    cfg_dir = str(devkit / "navsim/planning/script/config/common/agent")
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        cfg = compose(config_name="gtrs_dense_vov", overrides=[
            f"checkpoint_path={ckpt_path}",
            f"config.vocab_path={vocab_path}",
            f"config.vocab_size={ga.GTRS_VOCAB_SIZE}",
            f"config.vov_ckpt={vov_ckpt}",
            "pdm_gt_path=null",
        ])
    agent = instantiate(cfg)
    agent.initialize()  # The native loader drops the training vocabulary from the checkpoint.
    agent.cuda().eval()
    builder, = agent.get_feature_builders()
    vocab = np.load(vocab_path, allow_pickle=False)
    for start in range(0, len(tokens), batch_size):
        chunk = tokens[start:start + batch_size]
        flist, statuses = [], []
        for token in chunk:
            ai = loader.get_agent_input_from_token(token)
            flist.append(builder.compute_features(ai))
            es = ai.ego_statuses[3]
            statuses.append(np.concatenate([
                np.asarray(es.driving_command, dtype=np.float32).reshape(-1)[:4],
                np.asarray(es.ego_velocity, dtype=np.float32).reshape(-1)[:2],
                np.asarray(es.ego_acceleration, dtype=np.float32).reshape(-1)[:2],
            ]))
        batch = _collate_features(flist)
        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = perf_counter()
            result = agent.forward(batch)
            torch.cuda.synchronize()
            ms = (perf_counter() - t0) * 1000 / len(chunk)
            if start == 0 and not np.array_equal(result["trajectory_vocab"].cpu().numpy(), vocab):
                raise ValueError("GTRS forward used a different vocabulary")
            selected = result["selected_indices"].cpu().numpy()
            logits = result["imi"]
            imi = logits.softmax(-1).log()
            # Preserve native rounding for every representable probability.
            # Underflowed tails still need finite log features for the Ridge fits.
            imi = torch.where(torch.isneginf(imi), logits.log_softmax(-1), imi).cpu().numpy()
            heads = {k: result[name].sigmoid().cpu().numpy() for k, name in _OUTPUTS.items()}
        for j in range(len(chunk)):
            yield imi[j], {k: a[j] for k, a in heads.items()}, statuses[j], int(selected[j]), ms


def _compact(frame, vocab_8):
    """Compute scene channels before discarding predictions outside the slate."""
    imi, probs, status = frame["imi_logsm"], frame["probs"], frame["ego_status"]
    scores = ga.compute_native_gtrs_score(imi, **probs)
    indices = ga.deployable_gtrs_shortlist(scores, probs, vocab_8)
    scene = ga.extract_gtrs_scene_features(scores, probs, status, vocab_8)
    values = np.asarray([scene[key] for key in ga.GTRS_SCENE_KEYS], dtype=np.float32)
    heads = dict(probs, sc_nat=scores, imi_logsm=imi, pdm_hat=ga.compute_gtrs_pdm_hat(**probs))
    candidates = np.column_stack([heads[key][indices] for key in ga.GTRS_CAND_HEAD_COLS])
    return indices, candidates.astype(np.float32), values


def _check_prefix(frame, vocab_8):
    def trace(frames, t):
        return tuple(a.tobytes() for a in _compact(frames[t], vocab_8))

    return PrefixInvarianceVerifier.verify(
        trace, [dict(frame, terminal=True), {"speed": 10.}],
        [dict(frame, terminal=False), {"speed": 0.}], 0)


def export_shard(args):
    roots = ga.load_dev_roots(args.roots_json)
    k, m = args.shard_idx, args.num_shards
    rows = shards._partition(roots, k, m)
    n = len(rows)
    checks = min(n, max(16, args.verify_parity_n)) if k == 0 else 0
    try:
        arrays, receipt = ga.read_gtrs_shard(args.out_dir, "export", k, m, roots, {})
    except ValueError:
        pass  # Missing or stale shard.
    else:
        if arrays["prefix_checks_ok"].item() >= checks:
            return receipt

    ckpt, vocab = _assets(args.hbase)
    if shards._file_digest(ckpt) != ga.GTRS_CKPT_SHA256:
        raise ValueError("GTRS-Dense checkpoint SHA-256 mismatch")
    if shards._file_digest(vocab) != ga.GTRS_VOCAB8192_SHA256:
        raise ValueError("GTRS vocabulary SHA-256 mismatch")
    vocab_40 = np.load(vocab, allow_pickle=False)
    if vocab_40.shape != (ga.GTRS_VOCAB_SIZE, 40, 3) or not np.isfinite(vocab_40).all():
        raise ValueError("Expected the finite 8192 x 40 x 3 GTRS vocabulary")
    vocab_8 = vocab_40[:, ga.GTRS_SAMP8, :]
    ids, candidates, scenes, statuses = [], [], [], []
    elapsed, prefix = 0., 0
    outputs = _infer(rows, args.hbase, ckpt, vocab, args.batch_size)
    for i, (imi, probs, status, selected, ms) in enumerate(outputs):
        frame = dict(imi_logsm=imi, probs=probs, ego_status=status, speed=float(np.hypot(*status[4:6])))
        indices, heads, scene = _compact(frame, vocab_8)
        if indices[0] != selected:
            raise ValueError(f"GTRS native argmax parity failed for {rows[i]['token']}")
        if i < checks:
            prefix += int(_check_prefix(frame, vocab_8))
        ids.append(indices)
        candidates.append(heads)
        scenes.append(scene)
        statuses.append(status)
        elapsed += ms
    if len(ids) != n or prefix != checks:
        raise ValueError("Incomplete GTRS export parity or prefix checks")
    shortlists = np.stack(ids)
    arrays = dict(tokens=np.asarray(shards._tokens(rows)), shortlists=shortlists,
                  poses_8=vocab_8[shortlists].astype(np.float32), cand_heads=np.stack(candidates),
                  scene_values=np.stack(scenes), scene_keys=np.asarray(ga.GTRS_SCENE_KEYS),
                  ego_status=np.asarray(statuses, dtype=np.float32), parity_ok=np.asarray(len(ids)),
                  prefix_checks_ok=np.asarray(prefix), mean_infer_ms=np.asarray(elapsed / n))
    return ga.save_gtrs_shard(args.out_dir, "export", k, m, roots, arrays, {})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hbase", type=Path, default=Path("/home/zhengliang01/navsim_evoad"))
    parser.add_argument("--verify-parity-n", type=int, default=16,
                        help="Prefix checks on shard zero (at least 16 if available). Native parity covers every row.")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.verify_parity_n < 0:
        parser.error("Expected positive batch size and nonnegative check count")
    return export_shard(args)


if __name__ == "__main__":
    main()
