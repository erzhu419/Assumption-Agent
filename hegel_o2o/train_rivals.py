"""Train a linear reasoning or flat-memory rival with the shared G1 optimizers.

Launch directly or with torchrun. Resume RL using the same SFT reference and bank.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import _g1_training as training, train_rloo, train_sft
from ._g1_model import adapter_metadata, load_model
from ._g1_rivals import (
    RIVAL_ARMS, FlatMemoryBank, build_offline_flat_memory_bank, build_rival_sft_dataset,
)
from .canary import PEAKS


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=RIVAL_ARMS, required=True)
    parser.add_argument("--stage", choices=("sft", "rloo"), required=True)
    training.add_training_args(parser)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=32,
                        help="SFT examples per optimizer update across all ranks (defaults to 32)")
    parser.add_argument("--grad-accum-steps", type=int,
                        help="Override --global-batch-size with an explicit per-rank accumulation")
    parser.add_argument("--max-memory-entries", type=int, default=64)
    train_sft._add_preference_args(parser)
    train_rloo._add_rloo_args(parser)
    parser.set_defaults(updates=128)
    args = parser.parse_args(argv)
    supervised = args.stage == "sft"
    if args.ckpt_dir is None:
        args.ckpt_dir = Path(__file__).parent / "runs" / f"{args.stage}_{args.arm}"
    if args.lr is None:
        args.lr = 1e-4 if supervised else 1e-5
    if args.save_steps is None:
        args.save_steps = 64 if supervised else 16
    if (args.epochs < 1 or args.global_batch_size < 1 or args.max_memory_entries < 1
            or (args.grad_accum_steps is not None and args.grad_accum_steps < 1)):
        parser.error("Epochs, batch size, accumulation and memory capacity must be positive")
    if supervised and args.sft_adapter:
        parser.error("--sft-adapter is only used for RLOO")
    if args.design_b_weight and (not supervised or args.protocol != "closed_menu_v2"):
        parser.error("--design-b-weight requires closed_menu_v2 SFT for rival arms")
    if not supervised and not args.sft_adapter and not args.allow_uninitialized_rloo:
        parser.error("--stage rloo requires --sft-adapter (or --allow-uninitialized-rloo for tests)")
    train_rloo._validate_rloo_args(parser, args)
    return args


def _sft_accumulation(args):
    """Resolve after torchrun initializes the process group."""
    if args.grad_accum_steps is not None:
        return args.grad_accum_steps
    world = training.world_size()
    if args.global_batch_size % world:
        raise ValueError(f"--global-batch-size must be divisible by world size ({world})")
    return args.global_batch_size // world


def _training_arm(args, manifest):
    """Bind the offline bank to the same TRAIN release and initial adapter on every rank."""
    with training.sync_errors():
        stamp = None
        if args.sft_adapter is not None:
            digest = manifest.manifest_digest()
            stamp = adapter_metadata(args.sft_adapter, arm=args.arm, manifest_digest=digest)
            if stamp.get("protocol", "legacy") != args.protocol:
                raise ValueError("SFT adapter protocol mismatch")
            if stamp.get("arm") != args.arm or stamp.get("stage") != f"sft_{args.arm}":
                raise ValueError("Expected a matching rival SFT adapter arm and stage")
            if stamp.get("manifest_digest") != digest:
                raise ValueError("Missing SFT manifest digest")
        if args.arm != "flat_memory":
            return training.TrainingArm(args.arm)

        # Bind the dataset and rollouts to the restart bank before building any examples.
        source = args.sft_adapter
        if args.resume_from is not None:
            source = args.resume_from
            restart = adapter_metadata(source, arm=args.arm, manifest_digest=manifest.manifest_digest())
            if restart["stage"] != f"{args.stage}_{args.arm}":
                raise ValueError("Checkpoint stage mismatch")
            if restart.get("protocol", "legacy") != args.protocol:
                raise ValueError("Checkpoint protocol mismatch")
            if stamp is not None and stamp["flat_memory_bank_sha256"] != restart["flat_memory_bank_sha256"]:
                raise ValueError("Checkpoint and SFT flat memory bank SHA-256 mismatch")
            stamp = restart
        if stamp is not None:
            bank = training.load_flat_memory_bank(source, expected_sha256=stamp["flat_memory_bank_sha256"])
        else:
            payload = [None]
            if training.rank() == 0:
                payload[0] = build_offline_flat_memory_bank(
                    manifest, max_entries=args.max_memory_entries).to_dict()
    if stamp is None and training.world_size() > 1:
        import torch.distributed as dist
        dist.broadcast_object_list(payload, src=0)
    with training.sync_errors():
        if stamp is None:
            bank = FlatMemoryBank.from_dict(payload[0])
        bank_digest = bank.bank_sha256()
        arm = training.TrainingArm(args.arm, bank)
    if len(set(training.gather(bank_digest))) != 1:
        raise ValueError("Workers loaded different memory banks")
    return arm


def _fit_sft(bundle, manifest, args, arm, parents):
    if args.protocol == "closed_menu_v2":
        return train_sft.fit_sft(bundle, manifest, args, arm=arm)
    with training.sync_errors():
        rows = build_rival_sft_dataset(manifest, arm.name, tokenizer=bundle.tokenizer,
                                       memory_bank=arm.bank)
        ids = {spec.parent_id for spec in parents}
        examples = [train_sft.tokenize_sft_row(row, bundle.tokenizer, parents=ids) for row in rows]
        counts = dict(supervised_rows=len(examples), masked_student_rows=0, design_b_pairs=0)
    return train_sft._fit_examples(bundle, manifest, args, examples, counts, arm=arm)


def main(argv=None):
    args = _parse_args(argv)
    with training.distributed():
        training.check_launch(args)
        with training.sync_errors():
            expected = json.loads(args.expected_digests.read_text()) if args.expected_digests else None
            if args.stage == "sft":
                args.grad_accum_steps = _sft_accumulation(args)
            training.seed_all(args.seed)
            args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        manifest = training.load_manifest(args.manifest_path or args.ckpt_dir / "manifest.json",
                                          args.manifest_digest, protocol=args.protocol)
        with training.sync_errors():
            parents = train_rloo._parents(manifest)
            digest = manifest.manifest_digest() if args.sft_adapter else None
            local = training.device()
        arm = _training_arm(args, manifest)
        memory = {}
        with training.monitor(local, memory):
            bundle = load_model(
                args.model, adapter=args.sft_adapter, precision=args.precision, expected_digests=expected,
                expected_manifest_digest=digest,
                expected_stage=arm.stage("sft") if args.sft_adapter else None)
            if args.stage == "sft":
                summary = _fit_sft(bundle, manifest, args, arm, parents)
            else:
                summary = train_rloo.fit_rloo(bundle, manifest, args, arm=arm)
            with training.sync_errors():
                summary.update(arm.metadata(), reference_sha256=bundle.verify_reference(),
                               dtype=str(bundle.dtype))
        reports = training.gather(memory)
        with training.sync_errors():
            if training.rank() == 0:
                summary.update({k: max(r[k] or 0 for r in reports) or None for k in PEAKS})
                training.write_json(args.ckpt_dir / f"{args.stage}_summary.json", summary)


if __name__ == "__main__":
    main()
