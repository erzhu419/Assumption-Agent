"""Local-only Route A commands. Launch hardware stages with one process per GPU."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

from .. import _g1_training as training
from .neural_data import build_xpsr_sft_dataset, dataset_path, save_xpsr_dataset
from .neural_eval import run_route_a_eval
from .neural_protocol import NEURAL_ARMS, PROD_SCHEDULE, XpsrBudgetLedger, check_budget, load_xpsr_tokenizer
from .neural_train import canary_snapshot, run_xpsr_canary, train_xpsr_sft, xpsr_distributed

_EXCLUDED = re.compile(
    r"(?<![a-z0-9])(?:dev[-_]128|sealed[-_]confirm|locked[-_]pilot|"
    r"confirmation[-_]protocol[-_]spec|xpsr[-_]confirm|d4)(?![a-z0-9])", re.I)


def _path(value):
    path = Path(value).expanduser()
    if _EXCLUDED.search(str(path)) or _EXCLUDED.search(str(path.resolve())):
        raise argparse.ArgumentTypeError("Only XPSR TRAIN and XPSR-96 DEV are in scope")
    return path


def build_datasets(*, out_dir, model=None, n_parents=32, sft_rows=4096, seed=1001):
    tokenizer = None
    if model is None:
        local = _path(os.environ.get("XPSR96_TOKENIZER_DIR") or
                      Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
        if local.is_dir():
            model = local
    if model is not None:
        tokenizer = load_xpsr_tokenizer(model)
    summary = {}
    for arm in NEURAL_ARMS:
        data = build_xpsr_sft_dataset(arm, n_parents_per_domain=n_parents,
                                      sft_rows=sft_rows, seed=seed, tokenizer=tokenizer)
        save_xpsr_dataset(data, dataset_path(out_dir, arm))
        summary[arm] = {k: v for k, v in data.items() if k not in ("rows", "world_ids")}
    return summary


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build-datasets", "canary", "train-sft", "eval-route-a"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("--out-dir", type=_path, required=True)
        sub.add_argument("--model", type=_path, required=name != "build-datasets")
        if name == "build-datasets":
            sub.add_argument("--n-parents", type=int, default=32)
            sub.add_argument("--sft-rows", type=int, default=4096)
            sub.add_argument("--seed", type=int, default=1001)
            continue
        sub.add_argument("--require-pinned", action="store_true",
                         help="Require pinned assets explicitly. Hardware always checks them.")
        sub.add_argument("--prior-gpu-hours", type=float, default=0.)
        sub.add_argument("--ledger", type=_path,
                         help="Shared GPU-hour ledger. Defaults to xpsr96_gpu_hours.json beside the canary report.")
        if name != "canary":
            sub.add_argument("--canary-report", type=_path, required=True)
        if name != "eval-route-a":
            sub.add_argument("--datasets-dir", type=_path, required=True)
            sub.add_argument("--micro-batch-size", type=int, default=4)
        else:
            sub.add_argument("--checkpoints-dir", type=_path, required=True)
            sub.add_argument("--fail-on-gate", action="store_true",
                             help="Exit 2 after saving artifacts if the competence gate fails.")
        if name == "train-sft":
            sub.add_argument("--arm", choices=NEURAL_ARMS, required=True)
            for key, value in PROD_SCHEDULE.items():
                sub.add_argument("--" + key.replace("_", "-"), type=type(value), choices=(value,), default=value)
        else:
            sub.add_argument("--eval-batch-size", type=int, default=16)
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    name = args.pop("command")
    if name == "build-datasets":
        print(json.dumps(build_datasets(**args), sort_keys=True))
        return 0
    stage, run = {"canary": ("canary", run_xpsr_canary),
                  "train-sft": ("sft", train_xpsr_sft),
                  "eval-route-a": ("eval", run_route_a_eval)}[name]
    check_budget(stage, args["prior_gpu_hours"])
    args["ledger"] = XpsrBudgetLedger.for_run(args["out_dir"], args["ledger"], args.get("canary_report")).path
    with xpsr_distributed():
        training.check_launch(argparse.Namespace(command=name, **args))
        if stage != "canary":
            args["canary_report"] = canary_snapshot(
                args["canary_report"], stage, args["prior_gpu_hours"], args["ledger"])
        fail_on_gate = args.pop("fail_on_gate", False)
        report = run(**args)
        if training.rank() == 0:
            print(json.dumps(report.get("competence_gate", report), sort_keys=True))
    if fail_on_gate and not report["competence_gate"]["passed"]:
        return 2
    return int(stage == "canary" and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
