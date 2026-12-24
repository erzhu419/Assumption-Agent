"""Two-process-lifetime DDP verification for Gate G1a."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from fractions import Fraction

from . import _g1_training as training, canary
from .reward_and_replay import CONSTRAINTS


# Allow small NF4 differences between cached decoding and full-sequence replay.
MAX_SAMPLING_REPLAY_LOGPROB_DIFF = 5e-2


def _overflow_probe(bundle, optimizer, scaler, scheduler):
    """Inject infinity on exactly one rank, including on native BF16 hosts."""
    import torch

    with training.sync_errors():
        probe = scaler if scaler.is_enabled() else torch.amp.GradScaler(
            bundle.device.type, init_scale=1024.)
        before = training.weights_sha256(bundle.trainable)
        epoch = scheduler.last_epoch
        scale = probe.get_scale()
        p = next(iter(bundle.trainable.values()))
        loss = probe.scale(p.flatten()[0])
    loss.backward()
    with training.sync_errors():
        if training.rank() == 0:
            p.grad.flatten()[0] = torch.inf
    success, _ = training.optimizer_step(optimizer, probe, scheduler)
    with training.sync_errors():
        ok = (not success and probe.get_scale() == scale * probe.get_backoff_factor()
              and scheduler.last_epoch == epoch and before == training.weights_sha256(bundle.trainable))
    return all(training.gather(ok))


def _fingerprint(bundle, optim, step, cursor, dual):
    """Compare Adam moments and per-rank RNGs as well as the next adapter."""
    import torch

    with training.sync_errors():
        optimizer, scaler, scheduler = optim
        state = optimizer.state_dict()
        moments = {f"{i}/{k}": v for i, group in state["state"].items()
                   for k, v in group.items() if isinstance(v, torch.Tensor)}
        rng = training.rng_state(bundle.device)
        python_rng = hashlib.sha256(repr(rng.pop("python")).encode()).hexdigest()
        rng_digest = training.weights_sha256({k: v for k, v in rng.items() if v is not None})
        local = dict(step=step, dataset_cursor=cursor, dual={k: str(v) for k, v in dual.items()},
                     adapter=training.weights_sha256(bundle.trainable), reference=bundle.verify_reference(),
                     optimizer=training.weights_sha256(moments), groups=state["param_groups"],
                     scaler=scaler.state_dict(), scheduler=scheduler.state_dict())
    workers = training.gather((local, python_rng, rng_digest))
    if any(row[0] != local for row in workers):
        raise RuntimeError("Worker parameters or optimizer states diverged")
    local["rng"] = [row[1:] for row in workers]
    return hashlib.sha256(json.dumps(local, sort_keys=True).encode()).hexdigest()


def smoke_phase(bundle, manifest, args, resume):
    from .train_rloo import _batch, _parents, _performance_config, _protocol_metadata, rloo_update

    with training.sync_errors():
        parents = _parents(manifest)
        digest = manifest.manifest_digest()
        optim = training.make_optimizer(bundle, args.lr, 2)
        checkpoint = args.ckpt_dir / "smoke.pt"
        config = _protocol_metadata(bundle, manifest, args, training.TrainingArm())
        limit = args.max_replay_logprob_diff
        if limit is None:
            limit = MAX_SAMPLING_REPLAY_LOGPROB_DIFF
        config.update(max_replay_logprob_diff=limit)
        config.update(_performance_config(args))
        report = dict(config=config, max_replay_logprob_diff=limit)

    def update(cursor, dual):
        specs = _batch(parents, cursor, 2, balance_ranks=args.balance_ranks)
        return rloo_update(bundle, specs, dual, *optim,
                           max_turns=args.max_turns, max_new_tokens=args.max_new_tokens,
                           protocol=args.protocol,
                           decode_batch_size=args.decode_batch_size,
                           replay_micro_batch_size=args.replay_micro_batch_size,
                           max_replay_logprob_diff=limit,
                           kl_coef=args.kl_coef, dual_step_size=args.dual_step_size)

    if resume:
        state = training.load_checkpoint(checkpoint, bundle, *optim, manifest_digest=digest)
        with training.sync_errors():
            saved = dict((state["extra"] or {}).get("config", {}))
            saved.setdefault("max_replay_logprob_diff", MAX_SAMPLING_REPLAY_LOGPROB_DIFF)
            if saved != config:
                raise ValueError("Inconsistent smoke protocol, replay drift limit or batching")
        cursor, step = state["dataset_cursor"], state["global_step"]
        dual = state["dual_multipliers"]
    else:
        report["synchronized_overflow"] = _overflow_probe(bundle, *optim)
        dual, first = update(0, dict.fromkeys(CONSTRAINTS.keys, Fraction()))
        report["first"] = first
        cursor, step = first["groups"], int(first["updated"])
        training.save_checkpoint(
            checkpoint, bundle, *optim, manifest_digest=digest, global_step=step,
            extra=dict(config=config),
            epoch=cursor // len(parents), dataset_cursor=cursor, dual_multipliers=dual)
    report["checkpoint_sha256"] = _fingerprint(bundle, optim, step, cursor, dual)
    dual, result = update(cursor, dual)
    report["next"] = result
    report["next_sha256"] = _fingerprint(bundle, optim, step + int(result["updated"]),
                                         cursor + result["groups"], dual)
    report.update(world_size=training.world_size(), device_type=bundle.device.type,
                  dtype=str(bundle.dtype), digests=bundle.digests,
                  reference_sha256=bundle.reference_sha256, manifest_digest=digest)
    return report


def finish_phase(directory, report, memory, resume, *, use_execve=True):
    """Publish the uninterrupted reference, then compare a fresh process group's replay."""
    path = directory / "ddp_smoke_report.json"
    if not resume:
        filename = None
        with training.sync_errors():
            if training.rank() == 0:
                training.write_json(path, dict(report, phase="save_complete", memory=memory, passed=False))
                if use_execve:
                    # Only workers restarted in place need a new FileStore rendezvous.
                    filename = f".rendezvous-{uuid.uuid4().hex}"
        if use_execve:
            # The shared directory can have a different mount point on each host.
            filename = training.gather(filename)[0]
            with training.sync_errors():
                return "file://" + str((directory / filename).absolute())
        return
    # Every worker must finish reading the provisional report before it is replaced.
    with training.sync_errors():
        first = json.loads(path.read_text())
        if first.get("phase") != "save_complete":
            raise ValueError("ddp-smoke resume requires a completed save phase")
        first["phase"] = "resume_complete"
        first["restart_memory"] = memory
        first["checkpoint_parity"] = first["checkpoint_sha256"] == report["checkpoint_sha256"]
        first["next_step_parity"] = (first["next_sha256"] == report["next_sha256"]
                                     and first["next"] == report["next"])
        rows = first["memory"] + memory
        for key in canary.PEAKS:
            first[key] = max(r[key] or 0 for r in rows) or None
        results = [first["first"], first["next"]]
        first["max_abs_sampling_replay_logprob_diff"] = max(
            r["max_abs_sampling_replay_logprob_diff"] for r in results)
        # Older smoke reports stored the limit only in config, or used the legacy default.
        limit = first.get("config", {}).get(
            "max_replay_logprob_diff", first.get("max_replay_logprob_diff", MAX_SAMPLING_REPLAY_LOGPROB_DIFF))
        first.setdefault("max_replay_logprob_diff", limit)
        if first["max_replay_logprob_diff"] != limit or report.get("max_replay_logprob_diff", limit) != limit:
            raise ValueError("Inconsistent smoke replay drift limit")
        first["memory_ok"] = None
        if first["device_type"] == "cuda":
            first["memory_ok"] = len(first["memory"]) == len(memory) == first["world_size"] and all(
                r[key] is not None and 0 < r[key] < canary.G0_VRAM_LIMIT
                for r in rows for key in canary.PEAKS)
        first["passed"] = (
            first["synchronized_overflow"] and first["checkpoint_parity"] and first["next_step_parity"]
            and first["memory_ok"] is not False and first["world_size"] >= 2
            and first["max_abs_sampling_replay_logprob_diff"] < limit
            and all(r["grad_norm"] is not None and math.isfinite(r["grad_norm"]) and r["grad_norm"] > 0
                    for r in results)
            and all(r["updated"] and r["tokens"] and r["trajectories"] == 8 * first["world_size"]
                    for r in results))
        verdict = {key: first[key] for key in ("synchronized_overflow", "checkpoint_parity",
                                              "next_step_parity", "memory_ok", "passed")}
    verdicts = training.gather(verdict)
    with training.sync_errors():
        for key in verdict:
            if first[key] is not None:  # CPU smoke has no memory verdict.
                first[key] = all(row[key] for row in verdicts)
        if training.rank() == 0:
            training.write_json(path, first)
    return first["passed"]
