"""Run Layer 1.5 E8 on strided CPU shards, then merge in frozen root order."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from hegel_drive_2d.layer15 import shards


_KILL1 = {"A1_RERANKING_PRIMARY": "A1", "A1_PLUS_A2_HYBRID": "both",
          "A2_KINEMATIC_EXPANSION_REQUIRED": "A2"}


def _positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return count


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Select A2 or both at extraction to run independent official A2 label workers "
        "after each feature shard is sealed. For an existing A1 cache, run score-a2-shard "
        "for every original shard, then merge-features --action-regime both."))
    sub = parser.add_subparsers(required=True, dest="command")
    for fn in (shards.extract_features_shard, shards.score_a2_shard, shards.merge_features,
               shards.fit_and_eval_replay, shards.eval_rif_shard, shards.merge_e8):
        command = fn.__name__.replace("_", "-")
        p = sub.add_parser(command)
        p.set_defaults(run=fn)
        p.add_argument("--roots-json", required=True, type=Path)
        p.add_argument("--out-dir", required=True, type=Path)
        if command != "fit-and-eval-replay":
            p.add_argument("--num-shards", required=True, type=_positive)
        if command.endswith("-shard"):
            p.add_argument("--metric-cache-dir", required=True, type=Path)
            p.add_argument("--shard-idx", required=True, type=int)
            p.add_argument("--workers", type=_positive, default=1)
            p.add_argument("--maps-root", type=Path, default=os.environ.get("NUPLAN_MAPS_ROOT"))
        if command == "extract-features-shard":
            p.add_argument("--cache-dir", required=True, type=Path)
        if command in ("extract-features-shard", "merge-features", "fit-and-eval-replay"):
            choice = p.add_mutually_exclusive_group()
            choice.add_argument("--action-regime", choices=("A1", "A2", "both"))
            choice.add_argument("--kill1-json", type=Path)
        if command == "fit-and-eval-replay":
            p.add_argument("--features-dir", type=Path, help="Defaults to --out-dir")
            p.add_argument("--replay-npz", "--replay-scores", type=Path, required=True)
            p.add_argument("--seed", type=int, default=20261220)
        if command in ("eval-rif-shard", "merge-e8"):
            p.add_argument("--policies-dir", type=Path, help="Defaults to --out-dir")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if getattr(args, "kill1_json", None):
        verdict = json.loads(args.kill1_json.read_text()).get("kill1_verdict")
        if verdict not in _KILL1:
            parser.error("Unknown or undefined Kill-1 verdict. Specify --action-regime explicitly.")
        args.action_regime = _KILL1[verdict]
    if getattr(args, "maps_root", None):
        args.maps_root = args.maps_root.resolve()
        os.environ["NUPLAN_MAPS_ROOT"] = str(args.maps_root)
    if args.command == "extract-features-shard":
        args.action_regime = args.action_regime or "A1"
    args.run(args)
    if args.command == "extract-features-shard" and args.action_regime != "A1":
        shards.score_a2_shard(args)


if __name__ == "__main__":
    main()
