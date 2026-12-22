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
from ._g1_rivals import RivalSession
from ._g1_smoke import MAX_SAMPLING_REPLAY_LOGPROB_DIFF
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


def sample_group(bundle, spec, *, max_turns=12, max_new_tokens=384, arm=training.TrainingArm()):
    """Draw exactly four independent siblings. Duplicates carry their original weight."""
    _train(spec)
    siblings = []
    generation_options = ({} if arm.name == "hegel_o2o" else
                          dict(allow_mem=arm.name == "flat_memory", allow_short_schema=True))
    for _ in range(GROUP_SIZE):
        turns = []
        session = None if arm.name == "hegel_o2o" else RivalSession(arm.name, arm.bank)

        def driver(state, messages):
            if session is not None:
                messages = session.messages(state, bundle.tokenizer)
            turn = bundle.generate(messages, temperature=canary.TEMPERATURE,
                                   max_new_tokens=max_new_tokens, **generation_options)
            # Replay the entire sampled sequence, including the envelope and stop token.
            turns.append(turn)
            return turn.text if session is None else session.consume(state, turn.text)[1]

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
                dual_step_size=F(1, 100), kl_coef=0.01, max_turns=12, max_new_tokens=384,
                max_replay_logprob_diff: float = MAX_SAMPLING_REPLAY_LOGPROB_DIFF,
                arm=training.TrainingArm()):
    """Consume a complete global batch under a single, immutable multiplier vector."""
    import torch

    with training.sync_errors():
        if not specs:
            raise SplitCustodyError("Empty training batch")
        if exact(dual_step_size) < 0 or not 0 <= kl_coef < math.inf:
            raise ValueError("Invalid dual step size or KL coefficient")
        if not 0 < max_replay_logprob_diff < math.inf:
            raise ValueError("Replay logprob drift limit must be finite and positive")
        for spec in specs:
            _train(spec)
        frozen = MappingProxyType(dict(dual_multipliers))
        profile = (dict(frozen), len(specs), dual_step_size, kl_coef, max_turns, max_new_tokens,
                   max_replay_logprob_diff, arm.metadata())
    if any(p != profile for p in training.gather(profile)):
        raise ValueError("RLOO update differs across workers")
    with training.sync_errors():
        optimizer.zero_grad(set_to_none=True)
    groups, scores = [], []
    losses, sampled_kl, gap, tokens = [], 0., 0., 0
    count = len(specs) * GROUP_SIZE
    for spec in specs:
        # Sampling uses the local, inference-only decoder. Replay differentiates the actor.
        with training.sync_errors():
            siblings = sample_group(bundle, spec, max_turns=max_turns,
                                    max_new_tokens=max_new_tokens, arm=arm)
            group = [r.outcome for r in siblings]
            groups.append(group)
            scores.append([compute_lagrangian_surrogate(o.net_utility, o.violations, frozen)
                           for o in group])
            advantages = compute_rloo_advantages(scores[-1])
        with bundle.no_sync():
            replay = [trajectory_backward(
                bundle, [(t.prefix_ids, t.actor_ids) for t in rollout.turns], advantage,
                scaler, divisor=count, kl_coef=kl_coef)
                for rollout, advantage in zip(siblings, advantages, strict=True)]
        with training.sync_errors():
            for rollout, stats in zip(siblings, replay, strict=True):
                sampled = (v for t in rollout.turns for v in t.sampled_logprobs)
                for a, r, s in zip(stats["actor_logprobs"], stats["reference_logprobs"],
                                   sampled, strict=True):
                    if not all(map(math.isfinite, (a, r, s))):
                        raise FloatingPointError("Non-finite sampled or replayed log probability")
                    sampled_kl += a - r
                    gap = max(gap, abs(s - a))
                    tokens += 1
                losses.append(stats["loss"])
    with training.sync_errors():
        outcomes = [o for group in groups for o in group]
        local = dict(loss=math.fsum(losses) / count, mean_net_utility=float(sum(
            o.net_utility for o in outcomes) / count), **group_variance_breakdown(groups, scores))
    shards = training.gather((local, sampled_kl, tokens, gap))
    max_gap = max(row[3] for row in shards)
    if max_gap >= max_replay_logprob_diff:
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(
            f"Sampling-vs-replay logprob drift {max_gap:.4g} exceeds {max_replay_logprob_diff}")
    result = {k: math.fsum(row[0][k] for row in shards) / len(shards) for k in local}
    total = sum(row[2] for row in shards)
    violations = mean_violations(outcomes, bundle.device)
    success, norm = False, 0.
    if total:
        with training.sync_errors():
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
        max_abs_sampling_replay_logprob_diff=max_gap,
        mean_violations={k: float(v) for k, v in violations.items()},
        dual_multipliers={k: float(v) for k, v in dual.items()},
    )
    if max_replay_logprob_diff > MAX_SAMPLING_REPLAY_LOGPROB_DIFF:
        result["replay_drift_warning"] = bool(max_gap >= MAX_SAMPLING_REPLAY_LOGPROB_DIFF)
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


def fit_rloo(bundle, manifest, args, *, arm=training.TrainingArm()):
    with training.sync_errors():
        parents = _parents(manifest)
        digest = manifest.manifest_digest()
        groups = args.groups_per_rank
        if groups is None:
            if 8 % training.world_size():
                raise ValueError("Specify --groups-per-rank for this world size")
            groups = 8 // training.world_size()
        config = dict(groups_per_rank=groups, dual_step_size=str(args.dual_step_size),
                      max_turns=args.max_turns, max_new_tokens=args.max_new_tokens, lr=args.lr,
                      max_replay_logprob_diff=args.max_replay_logprob_diff,
                      kl_coef=args.kl_coef, updates=args.updates, schedule=args.schedule,
                      warmup_steps=args.warmup_steps, seed=args.seed, **arm.metadata())
        optim = training.make_optimizer(bundle, args.lr, args.updates, args.warmup_steps, args.schedule)
        dual = dict.fromkeys(CONSTRAINTS.keys, F())
        step = cursor = 0
        history = []
    training.check_schedule(args, config, digest, eval_steps=args.eval_steps)
    if args.resume_from:
        state = training.load_checkpoint(args.resume_from, bundle, *optim, manifest_digest=digest,
                                         expected_stage=arm.stage("rloo"))
        with training.sync_errors():
            saved_config = dict(max_replay_logprob_diff=MAX_SAMPLING_REPLAY_LOGPROB_DIFF)
            saved_config.update(state["extra"]["config"])
            overrides = list(saved_config.pop("replay_limit_overrides", ()))
            if (getattr(args, "allow_replay_limit_override", False)
                    and saved_config.get("max_replay_logprob_diff") != config["max_replay_logprob_diff"]):
                overrides.append(dict(
                    at_step=state["global_step"],
                    from_limit=saved_config["max_replay_logprob_diff"],
                    to_limit=config["max_replay_logprob_diff"],
                ))
                saved_config["max_replay_logprob_diff"] = config["max_replay_logprob_diff"]
            if saved_config != config:
                raise ValueError("RLOO configuration differs from the checkpoint")
            if overrides:
                config["replay_limit_overrides"] = overrides
            step, cursor = state["global_step"], state["dataset_cursor"]
            global_groups = groups * training.world_size()
            if (step > args.updates or cursor != step * global_groups
                    or state["epoch"] != cursor // len(parents)):
                raise ValueError("RLOO checkpoint epoch or dataset_cursor inconsistent with global_step")
            history, dual = state["extra"]["history"], state["dual_multipliers"]
            if not isinstance(history, list):
                raise ValueError("Invalid RLOO checkpoint history")
            completed = 0
            for row in history:
                if (not isinstance(row, dict) or type(row.get("step")) is not int
                        or type(row.get("updated")) is not bool
                        or row["step"] != completed + row["updated"]
                        or type(row.get("dataset_cursor")) is not int
                        or row["dataset_cursor"] != row["step"] * global_groups):
                    raise ValueError("Invalid RLOO checkpoint history entry")
                completed = row["step"]
            if completed != step:
                raise ValueError("RLOO checkpoint history does not match global step")
            json.dumps(history, allow_nan=False)

    def select():
        if step not in args.eval_steps:
            return
        with training.sync_errors():
            folder = args.ckpt_dir / f"step_{step}"
            # Preserve each rank's sampling stream across both export and DEV inference.
            rng = training.rng_state(bundle.device)
            was_training = bundle.model.training
        try:
            with training.sync_errors():
                if training.rank() == 0:
                    arm.export(bundle, folder / "adapter", "rloo", digest)
                bundle.model.eval()
                profile = g1_eval.InferenceProfile(precision=args.precision, seed=args.seed,
                                                   max_turns=args.max_turns,
                                                   max_new_tokens=args.max_new_tokens)
            g1_eval.evaluate(manifest, arm.name, output_dir=folder, profile=profile,
                             model=bundle, split=Split.DEV, trained_arms=frozenset({arm.name}),
                             flat_memory_bank=arm.bank, adapter_path=folder / "adapter",
                             distributed_eval=training.world_size() > 1)
        finally:
            with training.sync_errors():
                bundle.model.train(was_training)
                training.restore_rng(rng, bundle.device)

    if not args.resume_from:
        select()
    while step < args.updates:
        dual, metrics = rloo_update(
            bundle, _batch(parents, cursor, groups), dual, *optim, dual_step_size=args.dual_step_size,
            kl_coef=args.kl_coef, max_turns=args.max_turns, max_new_tokens=args.max_new_tokens,
            max_replay_logprob_diff=args.max_replay_logprob_diff, arm=arm)
        if metrics["updated"]:
            cursor += metrics["groups"]
            step += 1
        metrics.update(step=step, total=args.updates, dataset_cursor=cursor)
        history.append(metrics)
        with training.sync_errors():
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
                args.ckpt_dir / "latest.pt", bundle, *optim, stage=arm.stage("rloo"),
                manifest_digest=digest, flat_memory_bank=arm.bank,
                global_step=step, epoch=cursor // len(parents), dataset_cursor=cursor,
                dual_multipliers=dual, extra=dict(config=config, history=history))
    with training.sync_errors():
        if training.rank() == 0:
            arm.export(bundle, args.ckpt_dir / "final_adapter", "rloo", digest)
        return dict(steps=step, dataset_cursor=cursor, history=history, config=config,
                    overflow_count=len(history)-step, reference_sha256=bundle.verify_reference(),
                    snapshot_digests=bundle.digests, manifest_digest=digest)


def _add_rloo_args(parser):
    parser.add_argument("--sft-adapter", "--adapter", type=Path)
    parser.add_argument("--allow-uninitialized-rloo", action="store_true",
                        help="Allow training without an SFT adapter for synthetic tests")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--groups-per-rank", type=int)
    parser.add_argument("--dual-step-size", type=F, default=F(1, 100))
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--max-replay-logprob-diff", type=float,
                        default=MAX_SAMPLING_REPLAY_LOGPROB_DIFF,
                        help="Reject RLOO training updates at or above this sampling/replay gap")
    parser.add_argument("--allow-replay-limit-override", action="store_true",
                        help="Permit changing --max-replay-logprob-diff when resuming from a checkpoint")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--eval-steps", default="0,16,32,64,128", help="Empty disables DEV selection")


def _validate_rloo_args(parser, args):
    try:
        args.eval_steps = {int(k) for k in args.eval_steps.split(",") if k}
    except ValueError:
        parser.error("Invalid --eval-steps")
    if (args.updates < 1 or args.max_turns < 1 or not 1 <= args.max_new_tokens <= 384
            or args.dual_step_size < 0 or not 0 <= args.kl_coef < math.inf
            or not 0 < args.max_replay_logprob_diff < math.inf
            or args.save_steps < 0 or (args.groups_per_rank is not None and args.groups_per_rank < 1)
            or any(step < 0 for step in args.eval_steps)
            or (args.allow_replay_limit_override and not args.resume_from)):
        parser.error("Invalid training or sampling settings")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "ddp-smoke", "precision-bridge"), default="train")
    parser.add_argument("--smoke-phase", choices=("execve", "save", "resume"), default="execve",
                        help="For ddp-smoke, use save then resume in separate torchrun launches "
                             "with the same --ckpt-dir to release CUDA contexts between phases")
    training.add_training_args(parser, ckpt_dir=Path(__file__).parent / "runs/rloo",
                               lr=1e-5, save_steps=16)
    _add_rloo_args(parser)
    parser.add_argument("--bridge-path", type=Path)
    args = parser.parse_args(argv)
    if args.mode != "ddp-smoke" and args.smoke_phase != "execve":
        parser.error("--smoke-phase requires --mode ddp-smoke")
    if args.mode == "train" and args.sft_adapter is None and not args.allow_uninitialized_rloo:
        parser.error("--mode train requires --sft-adapter (or --allow-uninitialized-rloo for tests)")
    if args.updates is None:
        args.updates = 128 if args.mode == "train" else 1
    _validate_rloo_args(parser, args)
    if ((args.resume_from and args.mode != "train")
            or (args.mode == "precision-bridge" and args.updates > 4)):
        parser.error("Invalid training, bridge or sampling settings")
    return args


def _run(args, resume_smoke):
    with training.sync_errors():
        args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        training.seed_all(args.seed)
    manifest = training.load_manifest(args.manifest_path or args.ckpt_dir / "manifest.json",
                                      args.manifest_digest)
    with training.sync_errors():
        _parents(manifest)
        digest = manifest.manifest_digest()
        expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
        local = training.device()
    memory = {}
    with training.monitor(local, memory):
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
            with training.sync_errors():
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
        return finish_phase(args.ckpt_dir, report, reports, resume_smoke,
                            use_execve=args.smoke_phase == "execve")
    with training.sync_errors():
        if training.rank() == 0:
            training.write_json(args.ckpt_dir / name, dict(report, memory=reports))


def main(argv=None):
    args = _parse_args(argv)
    smoke = args.mode == "ddp-smoke"
    automatic = smoke and args.smoke_phase == "execve"
    restart = os.environ.get("G1_SMOKE_RESTART") if automatic else None
    resume_smoke = bool(restart) or args.smoke_phase == "resume"
    publish_failure = False
    try:
        with training.distributed(rendezvous=restart):
            training.check_launch(args, resume_smoke=resume_smoke)
            publish_failure = smoke and not resume_smoke and training.rank() == 0
            if smoke and training.world_size() < 2:
                raise ValueError("ddp-smoke requires torchrun with at least two ranks")
            next_run = _run(args, resume_smoke)
    except Exception as exc:
        # Only a completed resume may replace the saved comparison baseline.
        if publish_failure:
            training.write_json(args.ckpt_dir / "ddp_smoke_report.json",
                                dict(passed=False, error=str(exc)))
        raise
    if automatic and not restart:
        # execve retains the worker PID. Explicit save/resume lets the OS reclaim CUDA memory.
        os.execve(sys.executable, sys.orig_argv, dict(os.environ, G1_SMOKE_RESTART=next_run))
    if resume_smoke and not next_run:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
