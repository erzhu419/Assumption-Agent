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
from .canary import DEFAULT_MODEL, PEAKS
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
    if training.rank() == 0:
        pairs = build_design_b_dataset(manifest, limit=256, tokenizer=tokenizer)
        payload[0] = len(pairs), dialectical_sft_rows(pairs), preference_rows(pairs)
    if training.world_size() > 1:
        import torch.distributed as dist
        dist.broadcast_object_list(payload, src=0)
    return payload[0]


def _examples(manifest, tokenizer, args):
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
    pair_count = 0
    if args.design_b or args.design_b_weight:
        pair_count, preferred, preferences = _design_b(manifest, tokenizer)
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
    if (args.epochs < 1 or args.grad_accum_steps < 1 or args.save_steps < 0
            or not math.isfinite(args.design_b_weight) or args.design_b_weight < 0
            or not math.isfinite(args.beta_dpo) or args.beta_dpo <= 0):
        raise ValueError("Invalid training schedule or preference weights")
    digest = manifest.manifest_digest()
    examples, counts = _examples(manifest, bundle.tokenizer, args)
    batch_size = training.world_size() * args.grad_accum_steps
    updates = args.epochs * math.ceil(len(examples) / batch_size)
    optimizer, scaler, scheduler = training.make_optimizer(
        bundle, args.lr, updates, args.warmup_steps, args.schedule)
    config = {key: getattr(args, key) for key in (
        "seed", "epochs", "lr", "warmup_steps", "schedule", "grad_accum_steps",
        "student_prefix_turns", "design_b", "design_b_weight", "beta_dpo")}
    config.update(world_size=training.world_size(), **counts)
    epoch = cursor = step = 0
    stats = {"loss_curve": [], "tokens": 0, "overflow_skips": 0}
    if args.resume_from:
        state = training.load_checkpoint(args.resume_from, bundle, optimizer, scaler, scheduler,
                                         manifest_digest=digest)
        if state["extra"]["config"] != config:
            raise ValueError("SFT configuration differs from the checkpoint")
        epoch, cursor, step = state["epoch"], state["dataset_cursor"], state["global_step"]
        stats = state["extra"]["stats"]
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
                    stage="sft", manifest_digest=digest, global_step=step, epoch=epoch + int(done),
                    dataset_cursor=0 if done else cursor, extra={"config": config, "stats": stats})
        epoch += 1
        cursor = 0
    bundle.verify_reference()
    if training.rank() == 0:
        bundle.export(args.ckpt_dir / "final_adapter", stage="sft", manifest_digest=digest)
    return dict(stats, steps=step, manifest_digest=digest, snapshot_digests=bundle.digests,
                config=config, dtype=str(bundle.dtype))


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--expected-digests", type=Path, help="JSON file of pinned SHA-256 digests")
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--manifest-digest")
    parser.add_argument("--ckpt-dir", type=Path, default=Path(__file__).parent / "runs/sft")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--save-steps", type=int, default=64, help="0 saves only at the end")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--schedule", choices=("cosine", "linear"), default="cosine")
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--student-prefix-turns", type=int, default=0)
    parser.add_argument("--design-b", action="store_true", help="Add preferred fork actions to SFT")
    parser.add_argument("--design-b-weight", type=float, default=0.0,
                        help="Positive values also enable the paired preference objective")
    parser.add_argument("--beta-dpo", type=float, default=0.1)
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
    with training.distributed():
        training.seed_all(args.seed)
        args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        manifest = training.load_manifest(args.manifest_path or args.ckpt_dir / "manifest.json",
                                          args.manifest_digest)
        if not training_families(manifest):
            raise SplitCustodyError("Release has no training parents")
        memory = {}
        with training.monitor(training.device(), memory):
            bundle = load_model(args.model, precision=args.precision, expected_digests=expected)
            summary = fit_sft(bundle, manifest, args)
        reports = training.gather(memory)
        if training.rank() == 0:
            summary.update({k: max(r[k] or 0 for r in reports) or None for k in PEAKS})
            training.write_json(args.ckpt_dir / "sft_summary.json", summary)


if __name__ == "__main__":
    main()
