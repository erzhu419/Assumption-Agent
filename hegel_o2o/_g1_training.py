"""Shared process, optimizer and restart state for Gate G1 training."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from . import canary
from .g1_data import build_release_manifest, load_release_manifest, save_release_manifest
from .manifest import SplitCustodyError

if TYPE_CHECKING:
    from ._g1_rivals import FlatMemoryBank


_FLAT_MEMORY_STAGES = ("sft_flat_memory", "rloo_flat_memory")
_LOCAL_EVAL_SETUP = ContextVar("local_eval_setup", default=False)


def checkpoint_config(stamp):
    extra = stamp.get("extra")
    if extra is not None and not isinstance(extra, dict):
        raise ValueError("Malformed checkpoint metadata")
    config = (extra or {}).get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Malformed checkpoint config")
    return config


def check_flat_memory_stamp(stamp):
    """Require the bank digest on the adapter itself, even if config repeats it."""
    digest = stamp.get("flat_memory_bank_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Missing or invalid flat memory bank SHA-256")
    config = checkpoint_config(stamp)
    if config.get("flat_memory_bank_sha256", digest) != digest:
        raise ValueError("Inconsistent checkpoint flat memory bank SHA-256")
    return digest


def load_flat_memory_bank(adapter, *, expected_sha256, flat_memory_bank_path=None):
    """Require the saved bank for a trained adapter, including restart checkpoints."""
    from ._g1_rivals import FlatMemoryBank

    if flat_memory_bank_path is None:
        adapter = Path(adapter)
        directory = adapter if adapter.is_dir() else adapter.parent
        flat_memory_bank_path = directory / "flat_memory_bank.json"
    path = Path(flat_memory_bank_path)
    if not path.is_file():
        raise ValueError(f"Missing flat_memory_bank.json for trained flat_memory checkpoint at {path}")
    return FlatMemoryBank.load(path, expected_sha256=expected_sha256)


@dataclass(frozen=True)
class TrainingArm:
    """Bind checkpoint identity, selection and export to the same policy inputs."""

    name: str = "hegel_o2o"
    bank: FlatMemoryBank | None = None

    def __post_init__(self):
        if self.name != "hegel_o2o":
            from ._g1_rivals import RIVAL_ARMS
            if self.name not in RIVAL_ARMS:
                raise ValueError("Unknown training arm")
        if (self.name == "flat_memory") != (self.bank is not None):
            raise ValueError("Only flat_memory requires a bank")

    def stage(self, stage):
        return stage if self.name == "hegel_o2o" else f"{stage}_{self.name}"

    def metadata(self):
        if self.name == "hegel_o2o":
            return {}
        data = {"arm": self.name}
        if self.bank is not None:
            data["flat_memory_bank_sha256"] = self.bank.bank_sha256()
        return data

    def export(self, bundle, path, stage, digest):
        options = {}
        if self.name != "hegel_o2o":
            options["extra_metadata"] = self.metadata()
        bundle.export(path, stage=self.stage(stage), manifest_digest=digest, **options)
        if self.bank is not None:
            self.bank.save(path / "flat_memory_bank.json")


def add_training_args(parser, *, ckpt_dir=None, lr=None, save_steps=None):
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--manifest-digest")
    parser.add_argument("--model", default=canary.DEFAULT_MODEL)
    parser.add_argument("--expected-digests", type=Path)
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--ckpt-dir", type=Path, default=ckpt_dir)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--save-steps", type=int, default=save_steps, help="0 saves only at the end")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=lr)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--schedule", choices=("linear", "cosine"), default="cosine")


def device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    return torch.device("cpu")


def world_size():
    import torch.distributed as dist

    if _LOCAL_EVAL_SETUP.get():
        return 1
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


def barrier():
    if world_size() > 1:
        import torch.distributed as dist
        dist.barrier()


def gather(value):
    if world_size() == 1:
        return [value]
    import torch.distributed as dist

    items = [None] * world_size()
    dist.all_gather_object(items, value)
    return items


@contextmanager
def sync_errors():
    """Propagate rank-local failures before peers enter the next collective."""
    if world_size() == 1:
        yield
        return
    try:
        yield
    except (Exception, SystemExit) as exc:
        gather(f"{type(exc).__name__}: {exc}")
        raise
    for worker, error in enumerate(gather(None)):
        if error is not None:
            raise ValueError(f"Rank {worker} failed: {error}")


@contextmanager
def local_eval_setup():
    """Keep loader collectives and training-only DDP out of rank-local inference setup."""
    with sync_errors():
        token = _LOCAL_EVAL_SETUP.set(True)
        try:
            yield
        finally:
            # Restore the group before sync_errors exchanges the per-rank status.
            _LOCAL_EVAL_SETUP.reset(token)


@contextmanager
def distributed(*, rendezvous=None):
    """One rank per card, with a long timeout for uneven evaluation workloads."""
    import torch
    import torch.distributed as dist

    local = device()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    create = int(os.environ.get("WORLD_SIZE", 1)) > 1 and not dist.is_initialized()
    try:
        if local.type == "cuda":
            # The uninterrupted and resumed backwards must choose the same reductions.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            torch.cuda.set_device(local)
        if create:
            options = {}
            if rendezvous:
                options.update(init_method=rendezvous, rank=int(os.environ["RANK"]),
                               world_size=int(os.environ["WORLD_SIZE"]))
            dist.init_process_group("nccl" if local.type == "cuda" else "gloo",
                                    timeout=timedelta(hours=6), **options)
        yield
    finally:
        try:
            if create and dist.is_initialized():
                dist.destroy_process_group()
        finally:
            if local.type == "cuda":
                torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def seed_all(seed):
    import torch

    random.seed(seed + rank())
    torch.manual_seed(seed + rank())


@contextmanager
def monitor(device, report):
    import torch

    report.update(dict.fromkeys(canary.PEAKS))
    if device.type != "cuda":
        yield
        return
    torch.cuda.reset_peak_memory_stats(device)
    with canary._monitor_card(torch, device, report) as sample:
        yield
        torch.cuda.synchronize(device)
        sample()
        report.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))


@contextmanager
def atomic_file(path):
    """Always publish on the same filesystem as the destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                       encoding="utf-8")


def ensure_manifest(path):
    """Publish a missing release on rank zero before workers start local reads."""
    path = Path(path)
    if rank() == 0 and not path.exists():
        manifest = build_release_manifest()
        with atomic_file(path) as tmp:
            save_release_manifest(manifest, tmp)


def load_manifest(path, expected_digest=None):
    if not _LOCAL_EVAL_SETUP.get():
        ensure_manifest(path)
        barrier()
    manifest = load_release_manifest(Path(path))
    digest = manifest.manifest_digest()
    if len(set(gather(digest))) != 1:
        raise SplitCustodyError("Workers loaded different frozen releases")
    if expected_digest is not None and digest != expected_digest:
        raise SplitCustodyError("Expected a different frozen release")
    return manifest


def make_optimizer(bundle, lr, total_steps, warmup_steps=0, schedule="cosine"):
    import torch

    if (not math.isfinite(lr) or lr <= 0 or total_steps < 1 or not 0 <= warmup_steps <= total_steps
            or schedule not in ("cosine", "linear")):
        raise ValueError("Invalid learning rate or schedule")

    def multiplier(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        phase = min(1., (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 1 - phase if schedule == "linear" else .5 * (1 + math.cos(math.pi * phase))

    optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=lr, foreach=False)
    scaler = torch.amp.GradScaler(bundle.device.type, enabled=bundle.dtype == torch.float16,
                                  init_scale=1024.)
    return optimizer, scaler, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def sync_gradients(bundle):
    """Reduce once per update after ragged, rank-local no_sync microbatches.

    Ranks can have different numbers of turns. Keep the collective order fixed
    even when a rank has no actor tokens. Limit temporary storage to one bucket.
    """
    if world_size() == 1:
        return
    import torch
    import torch.distributed as dist

    def reduce_bucket(grads):
        flat = torch.cat([g.reshape(-1) for g in grads])
        dist.all_reduce(flat)
        flat.div_(world_size())
        for g, src in zip(grads, flat.split([g.numel() for g in grads])):
            g.copy_(src.view_as(g))

    bucket, size = [], 0
    for p in bundle.trainable.values():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        bucket.append(p.grad)
        size += p.numel() * p.element_size()
        if size >= 8 * 1024**2:
            reduce_bucket(bucket)
            bucket, size = [], 0
    if bucket:
        reduce_bucket(bucket)


def optimizer_step(optimizer, scaler, scheduler):
    """Make one global decision before any rank touches Adam state or LR."""
    import torch
    import torch.distributed as dist

    params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not params:
        raise ValueError("Cannot step without gradients")
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(params, 1., foreach=False)
    overflow = (~torch.isfinite(norm)).int()
    if world_size() > 1:
        dist.all_reduce(overflow, op=dist.ReduceOp.MAX)
    success = not overflow.item()
    if success:
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
    elif scaler.is_enabled():
        # update(new_scale) clears the unscale bookkeeping. Reset the finite
        # growth streak as well, including on ranks with locally finite grads.
        scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
        scaler.load_state_dict({**scaler.state_dict(), "_growth_tracker": 0})
    optimizer.zero_grad(set_to_none=True)
    return success, float(norm)


def weights_sha256(weights):
    """Hash sorted names, layouts and exact tensor bytes, one CPU copy at a time."""
    import torch

    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}\0{tensor.dtype}\0{tuple(tensor.shape)}\0".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().data)
    return digest.hexdigest()


def rng_state(device):
    import torch

    return dict(python=random.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device):
    import torch

    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(path, bundle, optimizer, scaler, scheduler, *, manifest_digest,
                    global_step, epoch, dataset_cursor, stage=None, dual_multipliers=None, extra=None,
                    flat_memory_bank=None):
    """Save once, collecting *every* worker's RNG at the update boundary."""
    import torch

    metadata = {}
    if stage in _FLAT_MEMORY_STAGES:
        metadata = TrainingArm("flat_memory", flat_memory_bank).metadata()
        check_flat_memory_stamp(dict(metadata, extra=extra))
    reference = bundle.verify_reference()
    rng = gather(rng_state(bundle.device))
    if rank() == 0:
        state = dict(
            stage=stage, manifest_digest=manifest_digest, digests=bundle.digests, dtype=str(bundle.dtype),
            reference_sha256=reference, adapter_sha256=weights_sha256(bundle.trainable),
            adapter={k: p.detach().cpu() for k, p in bundle.trainable.items()},
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), scheduler=scheduler.state_dict(),
            rng=rng, epoch=epoch, global_step=global_step, dataset_cursor=dataset_cursor,
            dual_multipliers=None if dual_multipliers is None else
            {k: str(v) for k, v in dual_multipliers.items()}, extra=extra, **metadata,
        )
        if flat_memory_bank is not None:
            flat_memory_bank.save(Path(path).parent / "flat_memory_bank.json")
        with atomic_file(path) as tmp:
            torch.save(state, tmp)
    barrier()


def load_checkpoint(path, bundle, optimizer, scaler, scheduler, *, manifest_digest, expected_stage=None):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["manifest_digest"] != manifest_digest:
        raise SplitCustodyError("Checkpoint release mismatch")
    if expected_stage is not None and state.get("stage") != expected_stage:
        raise ValueError("Checkpoint stage mismatch")
    if state.get("stage") in _FLAT_MEMORY_STAGES:
        load_flat_memory_bank(path, expected_sha256=check_flat_memory_stamp(state))
    if (len(state["rng"]) != world_size() or state["digests"] != bundle.digests
            or state["dtype"] != str(bundle.dtype)
            or state["reference_sha256"] != bundle.verify_reference()):
        raise ValueError("Checkpoint world size, snapshot, precision or frozen reference mismatch")
    adapter = state["adapter"]
    if (list(adapter) != list(bundle.trainable)
            or state["adapter_sha256"] != weights_sha256(adapter)):
        raise ValueError("Checkpoint adapter mismatch")
    with torch.no_grad():
        for key, p in bundle.trainable.items():
            if p.shape != adapter[key].shape or p.dtype != adapter[key].dtype:
                raise ValueError(f"Invalid checkpoint tensor {key}")
            p.copy_(adapter[key])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    scheduler.load_state_dict(state["scheduler"])
    optimizer.zero_grad(set_to_none=True)
    restore_rng(state["rng"][rank()], bundle.device)
    if state["dual_multipliers"] is not None:
        state["dual_multipliers"] = {k: Fraction(v) for k, v in state["dual_multipliers"].items()}
    return {k: state[k] for k in ("manifest_digest", "global_step", "epoch", "dataset_cursor",
                                 "dual_multipliers", "extra")}
