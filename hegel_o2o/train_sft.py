"""Dialectical SFT with optional paired, train-only Design B supervision.

Launch directly or with torchrun. The sample cursor points into one global
permutation so each epoch consumes every supervised action exactly once.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random

from . import _g1_training as training
from ._g1_model import load_model
from ._g1_public import encode_turn
from .canary import PEAKS
from .g1_data import (
    build_design_b_dataset, build_sft_dataset, dialectical_sft_rows,
    preference_rows, training_families,
)
from .manifest import Split, SplitCustodyError, _assignment, family_hash


@dataclass(frozen=True)
class SFTExample:
    prefix_ids: tuple[int, ...]
    actor_ids: tuple[int, ...]
    student: bool = False
    rejected_ids: tuple[int, ...] = ()

    @property
    def actor_mask(self):
        """Mask in input-token coordinates. Shift by one for causal prediction."""
        return (False,) * len(self.prefix_ids) + (not self.student,) * len(self.actor_ids)


def tokenize_sft_row(row, tokenizer, *, parents=None):
    """Include the assistant terminator but exclude template whitespace after it."""
    meta = row["turn_metadata"]
    parent = meta.get("parent_id")
    if (meta.get("split") != Split.TRAIN.value or not parent
            or _assignment(family_hash(parent)) is not Split.TRAIN
            or (parents is not None and parent not in parents)):
        raise SplitCustodyError("SFT requires a canonical training row")
    prefix, actor = encode_turn(tokenizer, row["prompt_messages"], row["assistant_wire_action"])
    return SFTExample(prefix, actor, meta.get("student") is True)


def design_b_preference_loss(chosen, rejected, ref_chosen, ref_rejected, *,
                             beta_pref=1.0, beta_dpo=0.1):
    """Fixed-scale preference loss on sums of conditional action log-probabilities."""
    from torch.nn.functional import logsigmoid

    margin = ((chosen.sum() - ref_chosen.detach().sum())
              - (rejected.sum() - ref_rejected.detach().sum()))
    return -beta_pref * logsigmoid(beta_dpo * margin) / 384.0


def _design_b(manifest, tokenizer):
    # Exactly one fork budget across the whole job, even under torchrun.
    payload = [None]
    with training.sync_errors():
        if training.rank() == 0:
            pairs = build_design_b_dataset(manifest, limit=256, tokenizer=tokenizer)
            payload[0] = len(pairs), dialectical_sft_rows(pairs), preference_rows(pairs)
    if training.world_size() > 1:
        import torch.distributed as dist
        dist.broadcast_object_list(payload, src=0)
    return payload[0]


def _examples(manifest, tokenizer, args):
    with training.sync_errors():
        parents = {spec.parent_id for spec in training_families(manifest)}
        if not parents:
            raise SplitCustodyError("Release has no training parents")
        rows = build_sft_dataset(manifest, tokenizer=tokenizer,
                                 student_prefix_turns=args.student_prefix_turns)
        examples = []
        masked = 0
        for row in rows:
            example = tokenize_sft_row(row, tokenizer, parents=parents)
            # One host turn per row. Later recovery rows already include all public
            # receipts. Dropping zero-label rows also avoids AdamW decay on errors.
            if example.student:
                masked += 1
            else:
                examples.append(example)
        use_design_b = bool(args.design_b or args.design_b_weight)
    if training.world_size() > 1 and len(set(training.gather(use_design_b))) != 1:
        raise ValueError("Design B selection differs across workers")
    design = _design_b(manifest, tokenizer) if use_design_b else None
    with training.sync_errors():
        pair_count = 0
        if design is not None:
            pair_count, preferred, preferences = design
            for row, pair in zip(preferred, preferences, strict=True):
                example = tokenize_sft_row(row, tokenizer, parents=parents)
                if (pair["parent_id"] != row["turn_metadata"]["parent_id"]
                        or pair["prompt_messages"] != row["prompt_messages"]
                        or pair["chosen"] != row["assistant_wire_action"]):
                    raise SplitCustodyError("Mismatched Design B pair")
                if args.design_b_weight:
                    rejected = tokenize_sft_row(dict(row, assistant_wire_action=pair["rejected"]),
                                                tokenizer, parents=parents)
                    example = replace(example, rejected_ids=rejected.actor_ids)
                examples.append(example)
        if not examples:
            raise ValueError("No supervised wire actions")
        return examples, {"supervised_rows": len(examples), "masked_student_rows": masked,
                          "design_b_pairs": pair_count}


def _backward_example(bundle, scaler, example, args, ce_weight, pair_weight):
    """Differentiate each branch separately so only one graph is resident."""
    import torch

    def score(ids, *, reference=False):
        return bundle.score(example.prefix_ids, ids, temperature=1.0, reference=reference)

    rejected_ids = example.rejected_ids
    if rejected_ids:
        with torch.no_grad():
            ref_chosen = score(example.actor_ids, reference=True)
            ref_rejected = score(rejected_ids, reference=True)
            rejected = score(rejected_ids)

        def preference(left, right):
            return pair_weight * design_b_preference_loss(
                left, right, ref_chosen, ref_rejected,
                beta_pref=args.design_b_weight, beta_dpo=args.beta_dpo)

    chosen = score(example.actor_ids)
    loss = -ce_weight * chosen.sum()
    if rejected_ids:
        loss = loss + preference(chosen, rejected)
    scaler.scale(loss).backward()
    if rejected_ids:
        # Dropout is locked to zero. Replaying the rejected action gives the
        # same margin, now differentiating only its second term.
        scaler.scale(preference(chosen.detach(), score(rejected_ids))).backward()
    return loss.detach()


def _backward_batch(bundle, scaler, batch, args):
    import torch

    batch = [e for e in batch if not e.student]
    if not batch:
        return 0., 0
    world = training.world_size()
    tokens = sum(len(e.actor_ids) for e in batch)
    pairs = sum(bool(e.rejected_ids) for e in batch)
    local = batch[training.rank()::world]
    # Compensate for DDP's division by world size. Every rank participates
    # in the last collective even when a short tail has fewer rows than ranks.
    with training.sync_errors():
        total = torch.zeros((), device=bundle.device)
        if not local:
            scaler.scale(total)  # Initialize the scaler before unscaling peer gradients.
    with bundle.no_sync():
        for example in local:
            total += _backward_example(bundle, scaler, example, args,
                                       world / tokens, world / max(1, pairs))
    training.sync_gradients(bundle)
    if world > 1:
        torch.distributed.all_reduce(total)
    return float(total) / world, tokens


def fit_sft(bundle, manifest, args):
    """Run full epochs. Checkpoints are taken only at update boundaries."""
    with training.sync_errors():
        if (not math.isfinite(args.design_b_weight) or args.design_b_weight < 0
                or not math.isfinite(args.beta_dpo) or args.beta_dpo <= 0):
            raise ValueError("Invalid preference weights")
    examples, counts = _examples(manifest, bundle.tokenizer, args)
    counts.update({key: getattr(args, key) for key in (
        "student_prefix_turns", "design_b", "design_b_weight", "beta_dpo")})
    return _fit_examples(bundle, manifest, args, examples, counts)


def _fit_examples(bundle, manifest, args, examples, counts, *, arm=training.TrainingArm()):
    """Use one global permutation and token denominator for every supervised arm."""
    with training.sync_errors():
        if not examples or args.epochs < 1 or args.grad_accum_steps < 1 or args.save_steps < 0:
            raise ValueError("Invalid training schedule or empty dataset")
        digest = manifest.manifest_digest()
        batch_size = training.world_size() * args.grad_accum_steps
        steps_per_epoch = math.ceil(len(examples) / batch_size)
        updates = args.epochs * steps_per_epoch
        optimizer, scaler, scheduler = training.make_optimizer(
            bundle, args.lr, updates, args.warmup_steps, args.schedule)
        config = {key: getattr(args, key) for key in (
            "seed", "epochs", "lr", "warmup_steps", "schedule", "grad_accum_steps")}
        config.update(world_size=training.world_size(), **counts, **arm.metadata())
        epoch = cursor = step = 0
        stats = {"loss_curve": [], "tokens": 0, "overflow_skips": 0}
    training.check_schedule(args, config, digest, examples=len(examples))
    if args.resume_from:
        state = training.load_checkpoint(args.resume_from, bundle, optimizer, scaler, scheduler,
                                         manifest_digest=digest, expected_stage=arm.stage("sft"))
    with training.sync_errors():
        if args.resume_from:
            if state["extra"]["config"] != config:
                raise ValueError("SFT configuration differs from the checkpoint")
            epoch, cursor, step = state["epoch"], state["dataset_cursor"], state["global_step"]
            expected_epoch, offset = divmod(step, steps_per_epoch)
            if step > updates or (epoch, cursor) != (expected_epoch, offset * batch_size):
                raise ValueError("SFT checkpoint epoch or dataset_cursor inconsistent with global_step")
            stats = state["extra"]["stats"]
            curve = stats["loss_curve"]
            if (not isinstance(curve, list) or len(curve) != step
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in curve)
                    or any(type(stats[k]) is not int or stats[k] < 0 for k in ("tokens", "overflow_skips"))):
                raise ValueError("Invalid SFT checkpoint loss_curve or counters")
        bundle.model.train()
    while epoch < args.epochs:
        order = list(range(len(examples)))
        Random(args.seed + epoch).shuffle(order)
        while cursor < len(order):
            batch = [examples[i] for i in order[cursor:cursor + batch_size]]
            loss, tokens = _backward_batch(bundle, scaler, batch, args)
            success, _ = training.optimizer_step(optimizer, scaler, scheduler)
            if not success:
                stats["overflow_skips"] += 1
                if not scaler.is_enabled() or scaler.get_scale() == 0 or not math.isfinite(loss):
                    raise FloatingPointError("Unrecoverable SFT training overflow")
                continue
            stats["loss_curve"].append(loss)
            stats["tokens"] += tokens
            step += 1
            cursor += len(batch)
            done = cursor == len(order)
            if step == updates or (args.save_steps and step % args.save_steps == 0):
                training.save_checkpoint(
                    args.ckpt_dir / "latest.pt", bundle, optimizer, scaler, scheduler,
                    stage=arm.stage("sft"), manifest_digest=digest, flat_memory_bank=arm.bank,
                    global_step=step, epoch=epoch + int(done),
                    dataset_cursor=0 if done else cursor, extra={"config": config, "stats": stats})
        epoch += 1
        cursor = 0
    with training.sync_errors():
        bundle.verify_reference()
        if training.rank() == 0:
            arm.export(bundle, args.ckpt_dir / "final_adapter", "sft", digest)
        return dict(stats, steps=step, manifest_digest=digest, snapshot_digests=bundle.digests,
                    config=config, dtype=str(bundle.dtype))


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    training.add_training_args(parser, ckpt_dir=Path(__file__).parent / "runs/sft",
                               lr=1e-4, save_steps=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--student-prefix-turns", type=int, default=0)
    parser.add_argument("--design-b", action="store_true", help="Add preferred fork actions to SFT")
    parser.add_argument("--design-b-weight", type=float, default=0.0,
                        help="Positive values also enable the paired preference objective")
    parser.add_argument("--beta-dpo", type=float, default=0.1)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    with training.distributed():
        with training.sync_errors():
            expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
            training.seed_all(args.seed)
            args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        manifest = training.load_manifest(args.manifest_path or args.ckpt_dir / "manifest.json",
                                          args.manifest_digest)
        with training.sync_errors():
            if not training_families(manifest):
                raise SplitCustodyError("Release has no training parents")
            local = training.device()
        memory = {}
        with training.monitor(local, memory):
            bundle = load_model(args.model, precision=args.precision, expected_digests=expected)
            summary = fit_sft(bundle, manifest, args)
        reports = training.gather(memory)
        with training.sync_errors():
            if training.rank() == 0:
                summary.update({k: max(r[k] or 0 for r in reports) or None for k in PEAKS})
                training.write_json(args.ckpt_dir / "sft_summary.json", summary)


if __name__ == "__main__":
    main()
