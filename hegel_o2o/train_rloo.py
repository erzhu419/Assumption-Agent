"""Gate G1a constrained RLOO. Launch with torchrun for multi-card jobs.

The input adapter is the SFT export, including when resuming an RL checkpoint.
The replay masks include sampled terminal tokens, never host observations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
from types import MappingProxyType

from . import _g1_training as training, canary, g1_eval
from ._g1_bridge import (
    build_precision_bridge, compare_precision_bridges, load_precision_bridge, run_precision_bridge,
)
from ._g1_model import GeneratedTurn, load_model
from ._g1_objective import mean_violations, trajectory_backward, variable_length_rloo_loss
from .g1_data import _train, training_families
from .g1_env import EpisodeOutcome
from .manifest import Split, SplitCustodyError
from .reward_and_replay import (
    CONSTRAINTS, compute_lagrangian_surrogate, compute_rloo_advantages, update_dual_multipliers,
)
from .types import exact

GROUP_SIZE = 4


@dataclass(frozen=True)
class Rollout:
    turns: tuple[GeneratedTurn, ...]
    outcome: EpisodeOutcome


def sample_group(bundle, spec, *, max_turns=12, max_new_tokens=384):
    """Draw exactly four independent siblings. Duplicates carry their original weight."""
    _train(spec)
    siblings = []
    for _ in range(GROUP_SIZE):
        turns = []

        def driver(state, messages):
            turn = bundle.generate(messages, temperature=canary.TEMPERATURE,
                                   max_new_tokens=max_new_tokens)
            turns.append(turn)
            return turn.text

        outcome, _ = g1_eval.run_live_episode(
            spec, driver, tokenizer=bundle.tokenizer, max_turns=max_turns, split=Split.TRAIN)
        siblings.append(Rollout(tuple(turns), outcome))
    return siblings


def group_variance_breakdown(groups, scores):
    """Delivery/state and cost differences are separate from scalar Lagrangian ties."""
    semantic = cost_only = tied = 0
    if not groups or len(groups) != len(scores):
        raise ValueError("Missing sibling groups or scores")
    for siblings, group_scores in zip(groups, scores):
        if len(siblings) != len(group_scores) or len(siblings) < 2:
            raise ValueError("Mismatched sibling group")
        different = len({(o.state, tuple(sorted(o.utilities.items()))) for o in siblings}) > 1
        semantic += different
        cost_only += not different and len({o.total_cost for o in siblings}) > 1
        tied += len(set(group_scores)) == 1
    return dict(frac_groups_semantic_diff=semantic / len(groups),
                frac_groups_cost_only_diff=cost_only / len(groups),
                frac_groups_all_tied=tied / len(groups))


def rloo_update(bundle, specs, dual_multipliers, optimizer, scaler, scheduler, *,
                dual_step_size=F(1, 100), kl_coef=0.01, max_turns=12, max_new_tokens=384):
    """Consume a complete global batch under a single, immutable multiplier vector."""
    import torch

    if not specs:
        raise SplitCustodyError("Empty training batch")
    if exact(dual_step_size) < 0 or not 0 <= kl_coef < math.inf:
        raise ValueError("Invalid dual step size or KL coefficient")
    for spec in specs:
        _train(spec)
    frozen = MappingProxyType(dict(dual_multipliers))
    profile = (dict(frozen), len(specs), dual_step_size, kl_coef, max_turns, max_new_tokens)
    if any(p != profile for p in training.gather(profile)):
        raise ValueError("RLOO update differs across workers")
    optimizer.zero_grad(set_to_none=True)
    groups, scores = [], []
    losses, sampled_kl, gap, tokens = [], 0., 0., 0
    count = len(specs) * GROUP_SIZE
    with bundle.no_sync():
        for spec in specs:
            siblings = sample_group(bundle, spec, max_turns=max_turns, max_new_tokens=max_new_tokens)
            group = [r.outcome for r in siblings]
            groups.append(group)
            scores.append([compute_lagrangian_surrogate(o.net_utility, o.violations, frozen)
                           for o in group])
            advantages = compute_rloo_advantages(scores[-1])
            for rollout, advantage in zip(siblings, advantages, strict=True):
                stats = trajectory_backward(
                    bundle, [(t.prefix_ids, t.actor_ids) for t in rollout.turns], advantage,
                    scaler, divisor=count, kl_coef=kl_coef)
                sampled = (v for t in rollout.turns for v in t.sampled_logprobs)
                for a, r, s in zip(stats["actor_logprobs"], stats["reference_logprobs"],
                                   sampled, strict=True):
                    if not all(map(math.isfinite, (a, r, s))):
                        raise FloatingPointError("Non-finite sampled or replayed log probability")
                    sampled_kl += a - r
                    gap = max(gap, abs(s - a))
                    tokens += 1
                losses.append(stats["loss"])
    outcomes = [o for group in groups for o in group]
    local = dict(loss=math.fsum(losses) / count, mean_net_utility=float(sum(
        o.net_utility for o in outcomes) / count), **group_variance_breakdown(groups, scores))
    shards = training.gather((local, sampled_kl, tokens, gap))
    result = {k: math.fsum(row[0][k] for row in shards) / len(shards) for k in local}
    total = sum(row[2] for row in shards)
    violations = mean_violations(outcomes, bundle.device)
    success, norm = False, 0.
    if total:
        if not tokens:
            scaler.scale(torch.zeros((), device=bundle.device))
        training.sync_gradients(bundle)
        success, norm = training.optimizer_step(optimizer, scaler, scheduler)
    dual = (update_dual_multipliers(frozen, violations, dual_step_size)
            if success else dict(frozen))
    result.update(
        updated=success, grad_norm=norm if math.isfinite(norm) else None,
        groups=len(specs) * len(shards), trajectories=count * len(shards), tokens=total,
        sampled_kl=math.fsum(row[1] for row in shards) / max(1, total),
        max_abs_sampling_replay_logprob_diff=max(row[3] for row in shards),
        mean_violations={k: float(v) for k, v in violations.items()},
        dual_multipliers={k: float(v) for k, v in dual.items()},
    )
    return dual, result


def _batch(parents, cursor, groups_per_rank):
    # Strided global order is invariant to a change in rank partitioning.
    return [parents[(cursor + i * training.world_size() + training.rank()) % len(parents)]
            for i in range(groups_per_rank)]


def _parents(manifest):
    parents = training_families(manifest)
    if not parents:
        raise SplitCustodyError("The release has no training parents")
    for spec in parents:
        _train(spec)
    return parents


def fit_rloo(bundle, manifest, args):
    parents = _parents(manifest)
    digest = manifest.manifest_digest()
    groups = args.groups_per_rank
    if groups is None:
        if 8 % training.world_size():
            raise ValueError("Specify --groups-per-rank for this world size")
        groups = 8 // training.world_size()
    config = dict(groups_per_rank=groups, dual_step_size=str(args.dual_step_size),
                  max_turns=args.max_turns, max_new_tokens=args.max_new_tokens, lr=args.lr,
                  kl_coef=args.kl_coef, updates=args.updates, schedule=args.schedule,
                  warmup_steps=args.warmup_steps, seed=args.seed)
    optim = training.make_optimizer(bundle, args.lr, args.updates, args.warmup_steps, args.schedule)
    dual = dict.fromkeys(CONSTRAINTS.keys, F())
    step = cursor = 0
    history = []
    if args.resume_from:
        state = training.load_checkpoint(args.resume_from, bundle, *optim, manifest_digest=digest)
        if state["extra"]["config"] != config:
            raise ValueError("RLOO configuration differs from the checkpoint")
        step, cursor = state["global_step"], state["dataset_cursor"]
        history, dual = state["extra"]["history"], state["dual_multipliers"]

    def select():
        if step not in args.eval_steps:
            return
        if training.rank() == 0:
            folder = args.ckpt_dir / f"step_{step}"
            bundle.export(folder / "adapter", stage="rloo", manifest_digest=digest)
            profile = g1_eval.InferenceProfile(precision=args.precision, seed=args.seed,
                                             max_turns=args.max_turns,
                                             max_new_tokens=args.max_new_tokens)
            g1_eval.evaluate(manifest, "hegel_o2o", output_dir=folder, profile=profile,
                             model=bundle, split=Split.DEV)
        training.barrier()

    if not args.resume_from:
        select()
    while step < args.updates:
        dual, metrics = rloo_update(
            bundle, _batch(parents, cursor, groups), dual, *optim, dual_step_size=args.dual_step_size,
            kl_coef=args.kl_coef, max_turns=args.max_turns, max_new_tokens=args.max_new_tokens)
        if metrics["updated"]:
            cursor += metrics["groups"]
            step += 1
        metrics.update(step=step, total=args.updates, dataset_cursor=cursor)
        history.append(metrics)
        if training.rank() == 0:
            print("SCHEDULEURM_PROGRESS", json.dumps(metrics, allow_nan=False), flush=True)
        if not metrics["updated"]:
            if not metrics["tokens"]:
                raise ValueError("No actor tokens in the entire training batch")
            if not optim[1].is_enabled() or not optim[1].get_scale():
                raise FloatingPointError("Unrecoverable RLOO overflow")
            continue
        select()
        if (step == args.updates or step in args.eval_steps
                or (args.save_steps and step % args.save_steps == 0)):
            training.save_checkpoint(
                args.ckpt_dir / "latest.pt", bundle, *optim, stage="rloo", manifest_digest=digest,
                global_step=step, epoch=cursor // len(parents), dataset_cursor=cursor,
                dual_multipliers=dual, extra=dict(config=config, history=history))
    if training.rank() == 0:
        bundle.export(args.ckpt_dir / "final_adapter", stage="rloo", manifest_digest=digest)
    return dict(steps=step, dataset_cursor=cursor, history=history, config=config,
                overflow_count=len(history)-step, reference_sha256=bundle.verify_reference(),
                snapshot_digests=bundle.digests, manifest_digest=digest)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "ddp-smoke", "precision-bridge"), default="train")
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--manifest-digest")
    parser.add_argument("--model", default=canary.DEFAULT_MODEL)
    parser.add_argument("--sft-adapter", "--adapter", type=Path)
    parser.add_argument("--allow-uninitialized-rloo", action="store_true",
                        help="Allow training without an SFT adapter for synthetic tests")
    parser.add_argument("--expected-digests", type=Path)
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--ckpt-dir", type=Path, default=Path(__file__).parent / "runs/rloo")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--save-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="cosine")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--groups-per-rank", type=int)
    parser.add_argument("--dual-step-size", type=F, default=F(1, 100))
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--eval-steps", default="0,16,32,64,128", help="Empty disables DEV selection")
    parser.add_argument("--bridge-path", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "train" and args.sft_adapter is None and not args.allow_uninitialized_rloo:
        parser.error("--mode train requires --sft-adapter (or --allow-uninitialized-rloo for tests)")
    if args.updates is None:
        args.updates = 128 if args.mode == "train" else 1
    args.eval_steps = {int(k) for k in args.eval_steps.split(",") if k}
    if (args.updates < 1 or args.max_turns < 1 or not 1 <= args.max_new_tokens <= 384
            or args.dual_step_size < 0 or not 0 <= args.kl_coef < math.inf
            or args.save_steps < 0 or (args.groups_per_rank is not None and args.groups_per_rank < 1)
            or (args.resume_from and args.mode != "train")
            or (args.mode == "precision-bridge" and args.updates > 4)):
        parser.error("Invalid training, bridge or sampling settings")
    return args


def _run(args, resume_smoke):
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    training.seed_all(args.seed)
    manifest = training.load_manifest(args.manifest_path or args.ckpt_dir / "manifest.json",
                                      args.manifest_digest)
    _parents(manifest)
    digest = manifest.manifest_digest()
    expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
    memory = {}
    with training.monitor(training.device(), memory):
        bundle = load_model(
            args.model, adapter=args.sft_adapter, precision=args.precision, expected_digests=expected,
            expected_manifest_digest=digest if args.sft_adapter is not None else None,
            expected_stage="sft" if args.sft_adapter is not None else None)
        if args.mode == "train":
            report = fit_rloo(bundle, manifest, args)
            name = "rloo_summary.json"
        elif args.mode == "precision-bridge":
            path = args.bridge_path or args.ckpt_dir / "bridge_inputs.json"
            report = run_precision_bridge(manifest, path, bundle, updates=args.updates, lr=args.lr)
            node = canary._logical_node(os.environ.get("SCHEDULEURM_NODE") or socket.gethostname())
            dtype = str(bundle.dtype).split(".")[-1]
            report["node"] = node
            name = f"precision_bridge_{node}_{dtype}.json"
        else:
            from ._g1_smoke import smoke_phase
            report = smoke_phase(bundle, manifest, args, resume_smoke)
            name = "ddp_smoke_report.json"
    reports = training.gather(memory)
    if args.mode == "ddp-smoke":
        from ._g1_smoke import finish_phase
        return finish_phase(args.ckpt_dir, report, reports, resume_smoke)
    if training.rank() == 0:
        training.write_json(args.ckpt_dir / name, dict(report, memory=reports))


def main(argv=None):
    args = _parse_args(argv)
    smoke = args.mode == "ddp-smoke"
    restart = os.environ.get("G1_SMOKE_RESTART") if smoke else None
    try:
        with training.distributed(rendezvous=restart):
            if smoke and training.world_size() < 2:
                raise ValueError("ddp-smoke requires torchrun with at least two ranks")
            next_run = _run(args, bool(restart))
    except Exception as exc:
        if smoke and int(os.environ.get("RANK", 0)) == 0:
            training.write_json(args.ckpt_dir / "ddp_smoke_report.json",
                                dict(passed=False, error=str(exc)))
        raise
    if smoke and not restart:
        # Replace each worker, releasing the entire CUDA context before reload.
        # torchrun retains the same worker PID and monitors the new interpreter.
        os.execve(sys.executable, sys.orig_argv, dict(os.environ, G1_SMOKE_RESTART=next_run))
    if smoke and not next_run:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
