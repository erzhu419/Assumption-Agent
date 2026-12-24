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
    preference_only: bool = False
    retrieval_truncations: int = 0

    def __post_init__(self):
        if self.preference_only and (self.student or not self.rejected_ids):
            raise ValueError("Preference-only rows require a chosen and a rejected action")

    @property
    def actor_mask(self):
        """CE mask in input-token coordinates. Shift by one for causal prediction."""
        supervised = not self.student and not self.preference_only
        return (False,) * len(self.prefix_ids) + (supervised,) * len(self.actor_ids)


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


def _option_a_examples(manifest, tokenizer, args, arm):
    """Generate one global TRAIN fork ledger, then render the same rows on every rank."""
    from ._g1_option_a import (
        build_option_a_design_b, build_option_a_shared_decisions, option_a_design_b_attempts,
        render_option_a_examples, shared_dataset_sha256,
    )

    payload = [None]
    with training.sync_errors():
        decisions, digest = build_option_a_shared_decisions(manifest)
        if training.rank() == 0:
            payload[0] = (build_option_a_design_b(manifest, tokenizer=tokenizer),
                          option_a_design_b_attempts(manifest))
    if training.world_size() > 1:
        import torch.distributed as dist
        dist.broadcast_object_list(payload, src=0)
    with training.sync_errors():
        pairs, attempts = payload[0]
        examples = render_option_a_examples(decisions, pairs, arm.name,
                                            tokenizer=tokenizer, memory_bank=arm.bank)
        if (len(examples) != len(decisions) + len(pairs)
                or sum(e.preference_only for e in examples) != len(pairs)):
            raise ValueError("Option A rendering changed the supervision counts")
        return examples, dict(
            protocol=args.protocol, shared_dataset_sha256=digest,
            shared_preference_sha256=shared_dataset_sha256(pairs) if args.design_b_weight and pairs else None,
            retrieval_truncations=sum(e.retrieval_truncations for e in examples),
            supervised_rows=len(decisions), masked_student_rows=len(training_families(manifest)),
            student_prefix_turns=1, design_b_attempts=attempts, design_b_pairs=len(pairs),
            design_b_weight=args.design_b_weight, beta_dpo=args.beta_dpo)


def _examples(manifest, tokenizer, args, *, arm=training.TrainingArm()):
    if getattr(args, "protocol", "legacy") == "closed_menu_v2":
        return _option_a_examples(manifest, tokenizer, args, arm)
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
    """Score both branches together and differentiate their shared margin once."""
    import torch

    if example.rejected_ids:
        pair = [(example.prefix_ids, ids) for ids in (example.actor_ids, example.rejected_ids)]

        def score_pair(reference):
            if hasattr(bundle, "score_batch"):
                return bundle.score_batch(pair, temperature=1.0, reference=reference)
            # Keep lightweight single-row scorers usable.
            return [bundle.score(*row, temperature=1.0, reference=reference) for row in pair]

        with torch.no_grad():
            ref_chosen, ref_rejected = score_pair(True)
        chosen, rejected = score_pair(False)
        loss = pair_weight * design_b_preference_loss(
            chosen, rejected, ref_chosen, ref_rejected,
            beta_pref=args.design_b_weight, beta_dpo=args.beta_dpo)
        if not example.preference_only:
            loss = loss - ce_weight * chosen.sum()
    else:
        chosen = bundle.score(example.prefix_ids, example.actor_ids, temperature=1.0)
        loss = -ce_weight * chosen.sum()
    scaler.scale(loss).backward()
    return loss.detach()


def _backward_batch(bundle, scaler, batch, args):
    import torch

    batch = [e for e in batch if not e.student]
    if not batch:
        return 0., 0
    world = training.world_size()
    tokens = sum(len(e.actor_ids) for e in batch if not e.preference_only)
    pairs = sum(bool(e.rejected_ids) for e in batch)
    local = batch[training.rank()::world]
    # Compensate for DDP's division by world size. Every rank participates
    # in the last collective even when a short tail has fewer rows than ranks.
    with training.sync_errors():
        total = torch.zeros((), device=bundle.device)
        if not local:
            scaler.scale(total)  # Initialize the scaler before unscaling peer gradients.
    ce_weight, pair_weight = world / max(1, tokens), world / max(1, pairs)
    size = getattr(args, "micro_batch_size", 1)
    with training.sync_errors(), bundle.no_sync():
        if size > 1:
            # Only reorder this rank's current update. Each preference pair gets
            # its own two-row forward so it cannot double the CE memory budget.
            ce = sorted((e for e in local if not e.rejected_ids),
                        key=lambda e: len(e.prefix_ids) + len(e.actor_ids), reverse=True)
            local = [e for e in local if e.rejected_ids]
            for start in range(0, len(ce), size):
                rows = [(e.prefix_ids, e.actor_ids) for e in ce[start:start + size]]
                scores = bundle.score_batch(rows, temperature=1.0)
                loss = -ce_weight * torch.cat(scores).sum()
                scaler.scale(loss).backward()
                total += loss.detach()
        for example in local:
            total += _backward_example(bundle, scaler, example, args, ce_weight, pair_weight)
    training.sync_gradients(bundle)
    if world > 1:
        torch.distributed.all_reduce(total)
    return float(total) / world, tokens


def fit_sft(bundle, manifest, args, *, arm=training.TrainingArm()):
    """Run full epochs. Checkpoints are taken only at update boundaries."""
    with training.sync_errors():
        if (not math.isfinite(args.design_b_weight) or args.design_b_weight < 0
                or not math.isfinite(args.beta_dpo) or args.beta_dpo <= 0):
            raise ValueError("Invalid preference weights")
    examples, counts = _examples(manifest, bundle.tokenizer, args, arm=arm)
    if getattr(args, "protocol", "legacy") == "legacy":
        counts.update({key: getattr(args, key) for key in (
            "student_prefix_turns", "design_b", "design_b_weight", "beta_dpo")})
    return _fit_examples(bundle, manifest, args, examples, counts, arm=arm)


def _fit_examples(bundle, manifest, args, examples, counts, *, arm=training.TrainingArm()):
    """Use one global permutation and token denominator for every supervised arm."""
    with training.sync_errors():
        pair_examples = [e for e in examples if e.preference_only and args.design_b_weight > 0]
        examples = [e for e in examples if not e.preference_only]
        accumulation = args.grad_accum_steps
        if accumulation is None:
            if 32 % training.world_size():
                raise ValueError("Global SFT batch size 32 must be divisible by world size")
            accumulation = 32 // training.world_size()
        if not examples or args.epochs < 1 or accumulation < 1 or args.save_steps < 0:
            raise ValueError("Invalid training schedule or empty dataset")
        digest = manifest.manifest_digest()
        batch_size = training.world_size() * accumulation
        steps_per_epoch = math.ceil(len(examples) / batch_size)
        updates = args.epochs * steps_per_epoch
        warmup = training.warmup_steps(args, updates, stage="sft")
        optimizer, scaler, scheduler = training.make_optimizer(
            bundle, args.lr, updates, warmup, args.schedule)
        config = {key: getattr(args, key) for key in ("seed", "epochs", "lr", "schedule")}
        config.update(world_size=training.world_size(), grad_accum_steps=accumulation,
                      warmup_steps=warmup, **counts, **arm.metadata())
        # Missing in checkpoints created before microbatching, which used size one.
        if getattr(args, "micro_batch_size", 1) != 1:
            config["micro_batch_size"] = args.micro_batch_size
        epoch = cursor = step = 0
        stats = {"loss_curve": [], "tokens": 0, "overflow_skips": 0}
        if config.get("protocol") == "closed_menu_v2":
            stats.update(preference_tokens=0, prefix_tokens=0)

    def checkpoint_config(completed):
        """Stamp the actual update boundary, including intermediate SFT adapters."""
        if config.get("protocol") != "closed_menu_v2":
            return config
        # Each epoch visits the same surviving pairs, distributed over CE updates.
        applied = completed * len(pair_examples) // steps_per_epoch
        return dict(config, sft_epochs=args.epochs, sft_global_batch_size=batch_size,
                    sft_supervised_rows=len(examples), sft_completed_updates=completed,
                    sft_target_updates=updates, sft_complete=completed == updates,
                    design_b_pairs_applied=applied, design_b_weight=args.design_b_weight,
                    beta_dpo=args.beta_dpo, rloo_initialized_from_sft=False,
                    shared_preference_sha256=config.get("shared_preference_sha256") if applied else None)

    training.check_schedule(args, config, digest, examples=len(examples))
    if args.resume_from:
        state = training.load_checkpoint(args.resume_from, bundle, optimizer, scaler, scheduler,
                                         manifest_digest=digest, expected_stage=arm.stage("sft"))
    with training.sync_errors():
        if args.resume_from:
            if state["extra"]["config"] != checkpoint_config(state["global_step"]):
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
        preferences = pair_examples.copy()
        Random(args.seed + epoch).shuffle(preferences)
        while cursor < len(order):
            batch = [examples[i] for i in order[cursor:cursor + batch_size]]
            ce_rows = len(batch)
            # The cursor and epoch length count only CE rows. Spread preferences
            # evenly over updates and rotate the rank that scores the extra branch.
            index = cursor // batch_size
            start = index * len(preferences) // steps_per_epoch
            stop = (index + 1) * len(preferences) // steps_per_epoch
            slot = index % training.world_size()
            batch[slot:slot] = preferences[start:stop]
            loss, tokens = _backward_batch(bundle, scaler, batch, args)
            success, _ = training.optimizer_step(optimizer, scaler, scheduler)
            if not success:
                stats["overflow_skips"] += 1
                if not scaler.is_enabled() or scaler.get_scale() == 0 or not math.isfinite(loss):
                    raise FloatingPointError("Unrecoverable SFT training overflow")
                continue
            stats["loss_curve"].append(loss)
            stats["tokens"] += tokens
            if config.get("protocol") == "closed_menu_v2":
                stats["prefix_tokens"] += sum(len(e.prefix_ids) for e in batch)
                stats["preference_tokens"] += sum(
                    len(e.actor_ids) + len(e.rejected_ids) for e in batch if e.preference_only)
            step += 1
            cursor += ce_rows
            done = cursor == len(order)
            if step == updates or (args.save_steps and step % args.save_steps == 0):
                training.save_checkpoint(
                    args.ckpt_dir / "latest.pt", bundle, optimizer, scaler, scheduler,
                    stage=arm.stage("sft"), manifest_digest=digest, flat_memory_bank=arm.bank,
                    global_step=step, epoch=epoch + int(done),
                    dataset_cursor=0 if done else cursor,
                    extra={"config": checkpoint_config(step), "stats": stats})
        epoch += 1
        cursor = 0
    with training.sync_errors():
        bundle.verify_reference()
        final_config = checkpoint_config(step)
        if training.rank() == 0:
            arm.export(bundle, args.ckpt_dir / "final_adapter", "sft", digest, config=final_config)
        return dict(stats, steps=step, manifest_digest=digest, snapshot_digests=bundle.digests,
                    config=final_config, dtype=str(bundle.dtype))


def _add_preference_args(parser):
    parser.add_argument("--design-b-weight", type=float, default=0.0,
                        help="Enable the paired preference objective (closed_menu_v2 recommends 0.25)")
    parser.add_argument("--beta-dpo", type=float, default=0.1)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    training.add_training_args(parser, ckpt_dir=Path(__file__).parent / "runs/sft",
                               lr=1e-4, save_steps=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int,
                        help="Per-rank CE rows per update (legacy 8, closed_menu_v2 global 32)")
    parser.add_argument("--student-prefix-turns", type=int, default=0)
    parser.add_argument("--design-b", action="store_true", help="Add preferred actions to legacy SFT")
    _add_preference_args(parser)
    args = parser.parse_args(argv)
    if args.protocol == "legacy" and args.grad_accum_steps is None:
        args.grad_accum_steps = 8
    if args.protocol == "legacy" and args.warmup_steps is None:
        args.warmup_steps = 0
    return args


def main(argv=None):
    args = _parse_args(argv)
    with training.distributed():
        training.check_launch(args)
        with training.sync_errors():
            expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
            training.seed_all(args.seed)
            args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        manifest = training.load_manifest(args.manifest_path or args.ckpt_dir / "manifest.json",
                                          args.manifest_digest, protocol=args.protocol)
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
