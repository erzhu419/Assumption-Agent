"""XPSR_SFT_128U training, cached inference and prospective Route A qualification."""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import _g1_training as training
from .._g1_model import ModelBundle, _configured_stops, _select_cache, load_model
from ..canary import G0_VRAM_LIMIT, chunked_actor_logprobs_and_kl
from ..g2a_v3.neural_protocol import LOCKED_G0_DIGESTS, tokenizer_provenance
from ..g2a_v3.neural_train import _four_gpu_profile, _optimizer_step
from .certify import PINNED_QWEN3_4B_ASSET_SHA256
from .families import generate_xpsr96_worlds
from .neural_data import (
    build_xpsr_sft_dataset, dataset_path, generic_stress_prompts, load_xpsr_dataset,
    merge_preflight_shards, merge_teacher_budget_shards, pinned_teacher_budget,
    preflight_xpsr_tokenizer, teacher_length_shard, validate_xpsr_dataset,
)
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, NEURAL_ARMS, PROD_BATCH_SIZE, PROD_LR, PROD_PRECISION,
    PROD_SCHEDULE, PROD_SFT_ROWS, PROD_SFT_UPDATES, PROD_WARMUP_STEPS, PROD_WORLD_SIZE,
    PROTOCOL, ROUTE_A_CAPS, XpsrBudgetLedger, canary_metadata, check_budget, encode_xpsr_action,
    encode_xpsr_prompt, load_xpsr_tokenizer, sft_metadata, valid_sha256, validate_xpsr_turn_tokens,
    verify_xpsr_tokenizer,
)
from .neutral_env import common_prefix

_DEADLINE = ContextVar("xpsr_deadline", default=None)
_MONITOR = ContextVar("xpsr_monitor", default=None)
_BATTERY_EPISODES = dict(ordinary=2304, restored_t6=288, pin_orbit=1536, permuted=288)
_BATTERY_TURNS = dict(ordinary=4752, restored_t6=720, pin_orbit=3840, permuted=672)
_EVAL_EPISODES = sum(_BATTERY_EPISODES.values())
_CANARY_UPDATES = 8
_MATURE_LENGTH = 48
_MIN_TURNS = 192
_FIXED_GPU_H = .15
_CONTINGENCY = 1.15
_IDENTITY = ("dataset_sha256", "world_ids_sha256")
_VALID_GPU_UUID = re.compile(
    r"^(?:MIG-)?GPU-([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})(?:/[0-9]+/[0-9]+)?$")


@contextmanager
def xpsr_distributed(*, rendezvous=None):
    """Set up one rank per device without changing cuBLAS or PyTorch determinism."""
    import torch
    import torch.distributed as dist

    create = not dist.is_initialized() and int(os.environ.get("WORLD_SIZE", 1)) > 1
    try:
        with training.sync_errors():
            local = training.device()
            if local.type == "cuda":
                torch.cuda.set_device(local)
        if create:
            options = {}
            if rendezvous:
                # POSIX FileStore expects literal spaces in the URI path.
                if os.name == "posix" and rendezvous.startswith("file://"):
                    rendezvous = rendezvous.replace("%20", " ")
                options.update(init_method=rendezvous, rank=int(os.environ["RANK"]),
                               world_size=int(os.environ["WORLD_SIZE"]))
            dist.init_process_group("nccl" if local.type == "cuda" else "gloo",
                                    timeout=timedelta(hours=6), **options)
        yield
    finally:
        if create and dist.is_initialized():
            dist.destroy_process_group()


def check_deadline():
    deadline = _DEADLINE.get()
    if deadline is not None and time.perf_counter() >= deadline:
        raise TimeoutError("Route A GPU-hour limit reached")
    memory = _MONITOR.get()
    if memory is not None and memory["nvml_peak_bytes"] > G0_VRAM_LIMIT:
        raise ValueError("NVML byte ceiling exceeded")


@contextmanager
def route_budget(stage, prior_gpu_hours, *, ledger, report=None):
    """Only rank zero charges the group. Never require a collective to charge a failure."""
    size = training.world_size()
    with ExitStack() as stack:
        ticket = None
        with training.sync_errors():
            if training.rank() == 0:
                pending = ledger_id = None
                if report is not None:
                    ledger_id = report.get("ledger_id")
                    if not ledger_id:
                        raise ValueError("Missing canary campaign ledger identity")
                    pending = report[stage + "_proj_gpu_h"] / (len(NEURAL_ARMS) if stage == "sft" else 1)
                    prior_gpu_hours = effective_prior(report, stage, prior_gpu_hours)
                ticket = stack.enter_context(ledger.stage(
                    stage, world_size=size, prior_gpu_hours=prior_gpu_hours,
                    pending=pending, ledger_id=ledger_id, canary_report=report))
        local = training.gather(ticket)[0]
        if ticket is not None:
            # Keep the writer's ticket live even on an exception before the final gather.
            local = ticket
        token = _DEADLINE.set(local["start"] + local["remaining"] * 3600 / size)
        try:
            with training.sync_errors():
                check_deadline()
            yield local
            with training.sync_errors():
                check_deadline()
        finally:
            _DEADLINE.reset(token)
        with training.sync_errors():
            stack.close()
        local.update(training.gather(ticket)[0])


@dataclass(frozen=True)
class XpsrGeneratedTurn:
    prompt_text: str
    text: str
    prefix_ids: tuple[int, ...]
    actor_ids: tuple[int, ...]
    stop_reason: str


@contextmanager
def _inference(bundle):
    import torch

    model = getattr(bundle, "model", bundle.base_model.base_model)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad(), bundle._autocast():
            yield
    finally:
        model.train(was_training)


def xpsr_generate_batch(bundle: ModelBundle, prompts: Sequence[str], *,
                        max_new_tokens: int = MAX_NEW_TOKENS,
                        min_new_tokens: int = 0) -> list[XpsrGeneratedTurn]:
    """Only the canary suppresses early stops to exercise sustained decoding."""
    import torch

    if (type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_NEW_TOKENS
            or type(min_new_tokens) is not int or not 0 <= min_new_tokens <= max_new_tokens):
        raise ValueError("Invalid generation limit")
    if not prompts:
        return []
    tok, base = bundle.tokenizer, bundle.base_model
    stops = _configured_stops(tok, getattr(bundle, "model", None), base)
    if not stops:
        stops = {encode_xpsr_action(tok, "")[-1]}
    encoded = [encode_xpsr_prompt(tok, p) for p in prompts]
    active = list(range(len(prompts)))
    actors = [[] for _ in prompts]
    cache = None
    with _inference(bundle):
        inputs, options = bundle._padded_inputs([p for _, p in encoded], left=True)
        for step in range(max_new_tokens):
            check_deadline()
            past = {} if cache is None else {"past_key_values": cache}
            result = base.base_model(input_ids=inputs, **options, **past,
                                     use_cache=True, return_dict=True)
            cache = result.past_key_values
            if cache is None:
                raise RuntimeError("Missing causal KV cache")
            logits = base.get_output_embeddings()(result.last_hidden_state[:, -1])
            if step < min_new_tokens:
                logits[:, list(stops)] = -torch.inf
            inputs = logits.argmax(-1, keepdim=True)
            del logits, result, past
            keep = []
            for j, token in enumerate(inputs.flatten().tolist()):
                actors[active[j]].append(token)
                if token not in stops:
                    keep.append(j)
            if not keep or step + 1 == max_new_tokens:
                break
            if len(keep) != len(active):
                indices = torch.tensor(keep, device=inputs.device)
                active = [active[j] for j in keep]
                cache = _select_cache(cache, indices)
                inputs = inputs.index_select(0, indices)
                options = {k: v.index_select(0, indices) for k, v in options.items()}
            if options:
                mask = options["attention_mask"]
                options["attention_mask"] = torch.cat((mask, torch.ones_like(mask[:, :1])), 1)
                options["position_ids"] = options["position_ids"][:, -1:] + 1

    turns = []
    for (prompt, prefix), actor in zip(encoded, actors, strict=True):
        validate_xpsr_turn_tokens(prefix, actor)
        eos = actor[-1] in stops
        text = tok.decode(actor[:-1] if eos else actor, skip_special_tokens=False)
        turns.append(XpsrGeneratedTurn(prompt, text, prefix, tuple(actor),
                                       "eos" if eos else "max_new_tokens"))
    return turns


def _actor_scores(bundle, pairs):
    """Causal shift by one, excluding every prompt token and every pad token."""
    import torch

    lengths, rows = [], []
    for prefix, actor in pairs:
        validate_xpsr_turn_tokens(prefix, actor)
        lengths.append(len(actor))
        rows.append((*prefix, *actor))
    ids, options = bundle._padded_inputs(rows, left=False)
    targets = ids[:, 1:]
    mask = torch.zeros_like(targets, dtype=torch.bool)
    for i, (prefix, actor) in enumerate(pairs):
        start = len(prefix) - 1
        mask[i, start:start + len(actor)] = True
    base = bundle.base_model
    with bundle._autocast():
        hidden = base.base_model(input_ids=ids, **options, use_cache=False,
                                 return_dict=True).last_hidden_state
        scores, _ = chunked_actor_logprobs_and_kl(
            hidden[:, :-1], base.get_output_embeddings(), targets, mask,
            chunk_size=64, temperature=1.,
        )
    return scores.split(lengths)


def xpsr_choose_terminal_sa_batch(bundle: ModelBundle, prompts: Sequence[str]) -> list[list[str]]:
    """Compare complete teacher-forced S and A likelihoods, including EOS."""
    import torch

    if not prompts:
        return []
    check_deadline()
    tok = bundle.tokenizer
    choices = [encode_xpsr_action(tok, wire) for wire in ('["S"]', '["A"]')]
    prefixes = [encode_xpsr_prompt(tok, p)[1] for p in prompts]
    with _inference(bundle):
        # Bound eager attention to one sequence per prompt in each forward.
        submit = _actor_scores(bundle, [(p, choices[0]) for p in prefixes])
        abstain = _actor_scores(bundle, [(p, choices[1]) for p in prefixes])
        prefer_submit = torch.stack([s.sum() >= a.sum() for s, a in zip(submit, abstain, strict=True)])
        return [["S"] if prefer_s else ["A"] for prefer_s in prefer_submit.tolist()]


def load_xpsr_model(model, *, precision="fp16", require_pinned=True) -> ModelBundle:
    """The production backbone is always the locked Qwen3 NF4/LoRA profile."""
    if precision != "fp16":
        raise ValueError("Production requires FP16")
    bundle = load_model(str(model), precision=precision)
    with training.sync_errors():
        check_deadline()
        # G1 hashes the full model snapshot and its AutoTokenizer. Some Transformers
        # versions reconstruct a different BPE backend from the same snapshot.
        # Never use that backend for an actor turn. Retain its digest for audit.
        bundle.loader_digests = dict(bundle.digests)
        snapshot = bundle.loader_digests["snapshot_sha256"]
        if snapshot != LOCKED_G0_DIGESTS["snapshot_sha256"]:
            raise ValueError("Qwen3 snapshot mismatch")
        if bundle.loader_digests != LOCKED_G0_DIGESTS:
            bundle.tokenizer = load_xpsr_tokenizer(model)
        provenance = verify_xpsr_tokenizer(bundle.tokenizer, model, require_pinned=require_pinned)
        bundle.digests = dict(snapshot_sha256=snapshot, tokenizer_sha256=provenance["tokenizer_sha256"],
                              chat_template_sha256=provenance["chat_template_sha256"])
        if not provenance["pinned"] or bundle.digests != LOCKED_G0_DIGESTS:
            raise ValueError("Qwen3 snapshot or tokenizer mismatch")
        if training.world_size() > 1 and bundle.ddp is None:
            raise ValueError("Distributed training requires synchronized adapters")
    return bundle


def adapter_path(directory, arm):
    if arm not in NEURAL_ARMS:
        raise ValueError("Unknown adapter arm")
    return Path(directory) / arm / "adapter.pt"


def save_xpsr_adapter(bundle, path, metadata):
    import torch

    weights = {k: v.detach().cpu() for k, v in bundle.trainable.items()}
    stamp = dict(metadata, protocol=PROTOCOL, adapter_sha256=training.weights_sha256(weights),
                 digests=getattr(bundle, "digests", {}))
    with training.atomic_file(path) as tmp:
        torch.save(dict(metadata=stamp, weights=weights), tmp)
    training.write_json(Path(path).with_name("xpsr96_adapter.json"), stamp)
    return stamp


def _check_schedule(values):
    if any(type(values.get(k)) is not type(v) or values[k] != v for k, v in PROD_SCHEDULE.items()):
        raise ValueError("Noncanonical Route A production schedule")


def _valid_peak(value):
    return type(value) is int and 0 < value <= G0_VRAM_LIMIT


def _global_peak(memory):
    peaks = training.gather(memory.get("nvml_peak_bytes"))
    if not all(type(n) is int and n > 0 for n in peaks):
        raise ValueError("Missing raw NVML memory samples")
    return max(peaks)


def _hardware_ok(values):
    uuids = values["gpu_uuids"]
    peak = values["nvml_peak_bytes"]
    return (values["four_gpu_profile"] is True and type(values["gpu_count"]) is int
            and values["gpu_count"] == PROD_WORLD_SIZE
            and isinstance(uuids, list) and len(uuids) == PROD_WORLD_SIZE
            and len({match[1].lower() for u in uuids if isinstance(u, str)
                     and (match := _VALID_GPU_UUID.fullmatch(u))}) == PROD_WORLD_SIZE
            and _valid_peak(peak) and values["nvml_peak_gb"] == peak / 1e9)


def _sample_hardware(memory, evidence):
    peak = _global_peak(memory)
    evidence.update(nvml_peak_bytes=peak, nvml_peak_gb=peak / 1e9)
    if not _hardware_ok(evidence):
        raise ValueError("Invalid NVML profile or byte ceiling exceeded")


@contextmanager
def production_monitor(device, evidence):
    """Cover model loading, all actor forwards and the final synchronized sample."""
    if training.world_size() != PROD_WORLD_SIZE or device.type != "cuda":
        raise ValueError("Production requires four CUDA ranks")
    memory = {}
    failure = None
    with training.monitor(device, memory):
        cards = training.gather(memory.get("card", {}))
        evidence.update(gpu_count=len(cards), gpu_uuids=[c.get("uuid") for c in cards],
                        four_gpu_profile=_four_gpu_profile(cards))
        _sample_hardware(memory, evidence)
        token = _MONITOR.set(memory)
        try:
            yield memory
        except Exception as exc:
            # Take the final synchronized sample even when a probe or the byte guard fails.
            failure = exc
        finally:
            _MONITOR.reset(token)
    _sample_hardware(memory, evidence)
    if failure is not None:
        raise failure


def _training_evidence_ok(stamp, canary):
    updates = _CANARY_UPDATES if canary else PROD_SFT_UPDATES
    rows = _CANARY_UPDATES * PROD_BATCH_SIZE if canary else PROD_SFT_ROWS
    curve = stamp.get("loss_curve")
    return (stamp.get("checkpoint_role") == ("canary" if canary else "production_sft")
            and type(stamp["completed_updates"]) is int and stamp["completed_updates"] == updates
            and type(stamp["rows_seen"]) is int and stamp["rows_seen"] == rows
            and isinstance(curve, list) and len(curve) == updates
            and all(type(loss) is float and math.isfinite(loss) for loss in curve)
            and _positive(stamp["wall_seconds"]) and _positive(stamp["rows_per_sec"])
            and abs(stamp["rows_per_sec"] * stamp["wall_seconds"] - rows) <= max(1., .02 * rows))


def _read_adapter(bundle, path, arm, *, synthetic=False, canary=False):
    """Validate both metadata copies and retain the exact CPU weights checked here."""
    import torch

    with training.sync_errors():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        stamp, weights = payload["metadata"], payload["weights"]
        if (stamp.get("protocol") != PROTOCOL or stamp.get("arm") not in NEURAL_ARMS
                or arm is not None and stamp["arm"] != arm
                or stamp.get("digests") != getattr(bundle, "digests", {})
                or weights.keys() != bundle.trainable.keys()
                or training.weights_sha256(weights) != stamp.get("adapter_sha256")):
            raise ValueError("Adapter identity or SHA-256 mismatch")
        if synthetic:
            if bundle.device.type != "cpu" or stamp.get("synthetic") is not True:
                raise ValueError("Synthetic reload requires a synthetic CPU adapter")
        else:
            _check_schedule(stamp)
            try:
                valid = (stamp["synthetic"] is False and _training_evidence_ok(stamp, canary)
                         and _hardware_ok(stamp)
                         and stamp["digests"] == LOCKED_G0_DIGESTS and bundle.dtype == torch.float16
                         and stamp["pinned_tokenizer_verified"] is True)
            except (KeyError, TypeError, OverflowError):
                valid = False
            if not valid:
                raise ValueError("Unqualified training profile or adapter schedule")
        sidecar = Path(path).with_name("xpsr96_adapter.json")
        if not sidecar.is_file() or json.loads(sidecar.read_text(encoding="utf-8")) != stamp:
            raise ValueError("Adapter metadata sidecar mismatch")
        for name, p in bundle.trainable.items():
            if weights[name].shape != p.shape or weights[name].dtype != p.dtype:
                raise ValueError("Adapter layout mismatch")
    return stamp, weights


def _restore_adapter(bundle, stamp, weights, *, synthetic=False):
    import torch

    monitor = nullcontext() if synthetic or _MONITOR.get() is not None else production_monitor(bundle.device, {})
    with monitor, training.sync_errors():
        check_deadline()
        with torch.no_grad():
            for name, p in bundle.trainable.items():
                p.copy_(weights[name])
        if training.weights_sha256(bundle.trainable) != stamp["adapter_sha256"]:
            raise ValueError("Adapter reload mismatch")
    return stamp


def _load_adapter(bundle, path, arm, *, synthetic=False, canary=False):
    stamp, weights = _read_adapter(bundle, path, arm, synthetic=synthetic, canary=canary)
    return _restore_adapter(bundle, stamp, weights, synthetic=synthetic)


def load_xpsr_adapter(bundle, path, *, arm=None, synthetic=False):
    """Validate both copies of the training provenance before changing live weights."""
    return _load_adapter(bundle, path, arm, synthetic=synthetic)


def _schedule(i, updates, warmup):
    if i < warmup:
        return (i + 1) / warmup
    phase = min(1., (i + 1 - warmup) / max(1, updates - warmup))
    return .1 + .45 * (1 + math.cos(math.pi * phase))


def _step(bundle, optim, batch, micro_batch_size, max_grad_norm):
    """One token-mean CE update, including the identical RNG stream on retries."""
    import torch

    optimizer, scaler, _ = optim
    size = training.world_size()
    local = batch[training.rank()::size]
    # sync_gradients averages over ranks. Each rank may supervise a different token count.
    scale = size / sum(len(a) for _, a in batch)
    state = training.rng_state(bundle.device)
    for retry in range(16):
        with training.sync_errors(), bundle.no_sync():
            if retry:
                training.restore_rng(state, bundle.device)
            optimizer.zero_grad(set_to_none=True)
            total = torch.zeros((), device=bundle.device)
            for i in range(0, len(local), micro_batch_size):
                check_deadline()
                scores = _actor_scores(bundle, local[i:i + micro_batch_size])
                loss = -torch.cat(scores).sum() * scale
                scaler.scale(loss).backward()
                total += loss.detach()
        training.sync_gradients(bundle)
        success, _ = _optimizer_step(optim, max_grad_norm)
        if success:
            return sum(training.gather(total.item())) / size, retry
        if not scaler.is_enabled() or not scaler.get_scale():
            break
    raise FloatingPointError("Unrecoverable synchronized gradient overflow")


def _fit(bundle, data, *, micro_batch_size, sft_updates=PROD_SFT_UPDATES, batch_size=PROD_BATCH_SIZE,
         lr=PROD_LR, warmup_steps=PROD_WARMUP_STEPS, max_grad_norm=1., synthetic=False, canary=False):
    import torch

    with training.sync_errors():
        if (min(sft_updates, micro_batch_size, batch_size) < 1 or warmup_steps < 0
                or batch_size % training.world_size() or not 0 < max_grad_norm < math.inf
                or sft_updates * batch_size > len(data["rows"])):
            raise ValueError("Invalid SFT schedule")
        if not synthetic and bundle.dtype != torch.float16:
            raise ValueError("Production requires FP16")
        updates = _CANARY_UPDATES if canary else sft_updates
        examples = []
        for row in data["rows"][:updates * batch_size]:
            prefix = encode_xpsr_prompt(bundle.tokenizer, row["prompt_text"])[1]
            action = encode_xpsr_action(bundle.tokenizer, row["action_text"])
            validate_xpsr_turn_tokens(prefix, action)
            examples.append((prefix, action))
        bundle.model.train()
        warmup = min(warmup_steps, sft_updates)
        optimizer, scaler, _ = training.make_optimizer(bundle, lr, sft_updates, warmup)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: _schedule(i, sft_updates, warmup))
    optim = optimizer, scaler, schedule
    curve, skips = [], 0
    training.barrier()
    start = time.perf_counter()
    for i in range(0, len(examples), batch_size):
        loss, retries = _step(bundle, optim, examples[i:i + batch_size],
                              micro_batch_size, max_grad_norm)
        curve.append(loss)
        skips += retries
    elapsed = max(training.gather(time.perf_counter() - start))
    stamp = dict(protocol=PROTOCOL, arm=data["arm"], sft_updates=sft_updates,
                 sft_rows=data["sft_rows"], rows_seen=len(examples), batch_size=batch_size,
                 micro_batch_size=micro_batch_size, lr=lr, warmup_steps=warmup,
                 max_grad_norm=max_grad_norm, precision=str(bundle.dtype) if synthetic else PROD_PRECISION,
                 synthetic=synthetic, completed_updates=len(curve), pinned_tokenizer_verified=not synthetic,
                 rows_per_sec=len(examples) / elapsed, wall_seconds=elapsed,
                 overflow_skips=skips, loss_curve=curve, nvml_peak_gb=None, nvml_peak_bytes=None,
                 **{k: data[k] for k in _IDENTITY})
    with training.sync_errors():
        check_deadline()
        digest = training.weights_sha256(bundle.trainable)
    if len(set(training.gather(digest))) != 1:
        raise ValueError("Ranks disagree on trained adapter")
    stamp.update(adapter_sha256=digest, digests=getattr(bundle, "digests", {}),
                 loader_digests=getattr(bundle, "loader_digests", {}))
    return stamp


def _save(bundle, path, stamp):
    with training.sync_errors():
        check_deadline()
        if training.rank() == 0:
            save_xpsr_adapter(bundle, path, stamp)
    return stamp


@contextmanager
def _stage_adapter(path):
    """Keep both files private until the inner budget context settles successfully."""
    with ExitStack() as staging:
        staged = None
        with training.sync_errors():
            if training.rank() == 0:
                path.parent.mkdir(parents=True, exist_ok=True)
                directory = staging.enter_context(TemporaryDirectory(dir=path.parent, prefix=".staging_"))
                staged = Path(directory) / path.name
        yield staged
        with training.sync_errors():
            if training.rank() == 0:
                sidecar = "xpsr96_adapter.json"
                os.replace(staged.with_name(sidecar), path.with_name(sidecar))
                os.replace(staged, path)


def _check_bank(data, arm, tokenizer):
    if (data["arm"] != arm or data["split"] != "xpsr_train"
            or data["n_parents_per_domain"] != 32 or data["sft_rows"] != PROD_SFT_ROWS
            or data["tokenizer"] != tokenizer_provenance(tokenizer) or data["conflicts"]):
        raise ValueError("Expected a matched, pinned XPSR TRAIN bank")
    return {k: data[k] for k in _IDENTITY}


def _throughputs(report):
    budget = report["teacher_budget"]
    rows = report["canary_rows"] / report["sft_wall_seconds"]
    tokens = report["canary_decode_tokens"] / report["eval_wall_seconds"]
    # The timed 48-token turns include one prefill each. Charge additional
    # teacher turns at the measured cost of a one-token forward, without reuse.
    extra_turns = max(0, budget["turns"] - budget["actor_tokens"] / _MATURE_LENGTH)
    seconds = (budget["actor_tokens"] / tokens
               + extra_turns * report["prefill_wall_seconds"] / report["canary_timed_turns"])
    return dict(rows_per_sec=rows, mature_decode_tokens_per_sec=tokens,
                mature_eval_eps_per_sec=_EVAL_EPISODES / seconds)


def _projection(report):
    """Reconstruct both projections from raw wall times, never from supplied rates."""
    rates = _throughputs(report)
    hours = PROD_WORLD_SIZE / 3600
    sft = len(NEURAL_ARMS) * (report["setup_seconds"] + PROD_SFT_ROWS / rates["rows_per_sec"]) * hours
    token_seconds = report["setup_seconds"] + _EVAL_EPISODES / rates["mature_eval_eps_per_sec"]
    sft = _CONTINGENCY * (sft + _FIXED_GPU_H)
    token_eval = _CONTINGENCY * (token_seconds * hours + _FIXED_GPU_H)
    batches = math.ceil(_MIN_TURNS / (report["eval_batch_size"] * PROD_WORLD_SIZE))
    prefill = report["prefill_wall_seconds"] / batches
    elapsed = report["eval_wall_seconds"]
    decode = max((elapsed - report["prefill_wall_seconds"]) / (batches * (_MATURE_LENGTH - 1)),
                 elapsed / (batches * _MATURE_LENGTH))
    teacher = report["teacher_budget"]
    ragged_seconds = (teacher["slowest_rank_prefill_batches"] * prefill
                      + teacher["slowest_rank_decode_steps"] * decode)
    ragged_eval = ragged_seconds * hours * _CONTINGENCY + _FIXED_GPU_H
    evaluation = max(ragged_eval, token_eval)
    return dict(sft_proj_gpu_h=sft, token_eval_gpu_h=token_eval, ragged_eval_gpu_h=ragged_eval,
                eval_proj_gpu_h=evaluation,
                total_proj_gpu_h=report["canary_wall_seconds"] * hours + sft + evaluation)


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _teacher_budget_ok(budget, eval_batch_size=16, *, pinned=False):
    cells = budget["by_battery"]
    fields = ("episodes", "turns", "actor_tokens", "slowest_rank_prefill_batches",
              "slowest_rank_decode_steps", "slowest_rank_forward_steps")
    width = eval_batch_size * PROD_WORLD_SIZE
    if set(cells) != set(_BATTERY_EPISODES):
        return False
    for name, cell in cells.items():
        if not all(type(cell.get(k)) is int for k in fields):
            return False
        prefill, decode = cell["slowest_rank_prefill_batches"], cell["slowest_rank_decode_steps"]
        if (cell["episodes"] != _BATTERY_EPISODES[name] or cell["turns"] != _BATTERY_TURNS[name]
                or not cell["turns"] <= cell["actor_tokens"] <= MAX_NEW_TOKENS * cell["turns"]
                or prefill < math.ceil(cell["turns"] / width)
                or not 0 <= decode <= prefill * (MAX_NEW_TOKENS - 1)
                or cell["slowest_rank_forward_steps"] != prefill + decode
                or prefill + decode < math.ceil(cell["actor_tokens"] / width)):
            return False
    return (all(type(budget.get(k)) is int and budget[k] == sum(c[k] for c in cells.values())
                for k in fields)
            and (not pinned or budget == pinned_teacher_budget(eval_batch_size)))


def _canary_checks(report, *, synthetic=False):
    preflight = report["preflight"]
    banks = report["datasets"]
    tok = report["tokenizer"]
    width = report["eval_batch_size"]
    turns = report["canary_timed_turns"]
    valid_width = type(width) is int and 0 < width <= 96
    global_batch = width * PROD_WORLD_SIZE if valid_width else 1
    expected_turns = math.ceil(_MIN_TURNS / global_batch) * global_batch
    times = ("sft_wall_seconds", "eval_wall_seconds", "prefill_wall_seconds", "canary_wall_seconds")
    rates = _throughputs(report)
    return dict(
        pinned_model=synthetic or report["digests"] == LOCKED_G0_DIGESTS,
        pinned_tokenizer=synthetic or (
            report["pinned_tokenizer_verified"] is True and tok["pinned"] is True
            and tok["assets_verified"] is True and tok["asset_sha256"] == PINNED_QWEN3_4B_ASSET_SHA256
            and all(tok[k] == v for k, v in LOCKED_G0_DIGESTS.items())),
        full_preflight=(preflight["passed"] is True and preflight["train_worlds"] == 384
                        and preflight["dev_worlds"] == 96 and preflight["bounded_max_worlds"] == 480
                        and preflight["prompt_overflows"] == 0
                        and 0 < preflight["max_action_tokens"] <= MAX_NEW_TOKENS
                        and 0 < preflight["bounded_max_tokens"] <= preflight["max_prompt_tokens"]
                        and max(preflight["max_prompt_tokens"], preflight["max_reachable_tokens"])
                        + MAX_NEW_TOKENS == preflight["max_reserved_tokens"] <= MAX_MODEL_WINDOW),
        matched_banks=(set(banks) == set(NEURAL_ARMS)
                       and all(valid_sha256(d[k]) for d in banks.values() for k in _IDENTITY)
                       and all(report.get(k) == banks["hegel"][k] for k in _IDENTITY)
                       and len({d["world_ids_sha256"] for d in banks.values()}) == 1
                       and len({d["dataset_sha256"] for d in banks.values()}) == len(NEURAL_ARMS)),
        four_gpu_profile=_hardware_ok(report),
        schedule=all(type(report[k]) is type(v) and report[k] == v for k, v in PROD_SCHEDULE.items()),
        sft=(type(report["completed_updates"]) is int and report["completed_updates"] == _CANARY_UPDATES
             and type(report["canary_rows"]) is int
             and report["canary_rows"] == report["rows_seen"] == _CANARY_UPDATES * PROD_BATCH_SIZE
             and type(report["micro_batch_size"]) is int and report["micro_batch_size"] > 0
             and report["overflow_skips"] == 0),
        checkpoint_sha256=(report.get("checkpoint_role") == "canary"
                           and valid_sha256(report["adapter_sha256"])
                           and report["reload_sha256"] == report["adapter_sha256"]),
        greedy_parity=report["greedy_parity"] is True,
        inference=(valid_width and type(turns) is int and turns == expected_turns
                   and report["min_new_tokens"] == _MATURE_LENGTH
                   and type(report["canary_decode_tokens"]) is int
                   and report["canary_decode_tokens"] == expected_turns * _MATURE_LENGTH
                   and report["long_prompt_batch_size"] == width
                   and report["terminal_scoring_batch_size"] == 2 * width
                   and 750 <= report["long_prompt_tokens"] <= MAX_MODEL_WINDOW - MAX_NEW_TOKENS
                   and _teacher_budget_ok(report["teacher_budget"], width,
                                          pinned=not synthetic or report.get("digests") == LOCKED_G0_DIGESTS)),
        measurements=(all(_positive(report[k]) for k in times)
                      and type(report["setup_seconds"]) in (int, float) and report["setup_seconds"] >= 0
                      and report["canary_wall_seconds"] >= report["setup_seconds"] + sum(
                          report[k] for k in times[:-1])
                      and report["wall_seconds"] == report["sft_wall_seconds"]
                      and report["eval_seconds"] == report["eval_wall_seconds"]
                      and all(_positive(report[k]) and abs(report[k] - v) <= .01 * v
                              for k, v in rates.items())),
        canary_cap=(0 < report["canary_gpu_h"] <= ROUTE_A_CAPS["canary"]
                    and math.isclose(report["canary_gpu_h"], report["canary_wall_seconds"]
                                     * PROD_WORLD_SIZE / 3600, rel_tol=1e-12)),
        sft_cap=0 < report["sft_proj_gpu_h"] <= ROUTE_A_CAPS["sft"],
        eval_cap=0 < report["eval_proj_gpu_h"] <= ROUTE_A_CAPS["eval"],
        total_cap=(type(report["prior_gpu_hours"]) in (int, float) and 0 <= report["prior_gpu_hours"]
                   and report["prior_gpu_hours"] + report["total_proj_gpu_h"] <= ROUTE_A_CAPS["total"]),
    )


def effective_prior(report, stage, prior_gpu_hours):
    """The campaign ledger includes actual SFT. A detached report cannot prove that spend."""
    check_budget(stage, prior_gpu_hours)
    charged = report["prior_gpu_hours"] + report["canary_gpu_h"]
    if stage == "eval" and not report.get("ledger_id"):
        charged += ROUTE_A_CAPS["sft"]
    return max(charged, prior_gpu_hours)


def require_canary(report, stage=None, prior_gpu_hours=0., ledger=None, *, synthetic=False,
                   expected_datasets=None):
    """Verify raw evidence before using any qualification or projected expenditure."""
    if isinstance(report, (str, Path)):
        ledger = XpsrBudgetLedger.for_run(Path(report).parent, ledger)
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    try:
        valid = (report["protocol"] == PROTOCOL and report["passed"] is True
                 and (synthetic or report["synthetic"] is False)
                 and (expected_datasets is None or report["datasets"] == expected_datasets)
                 and report["checks"] == _canary_checks(report, synthetic=synthetic)
                 and all(ok is True for ok in report["checks"].values())
                 and all(report[k] == v for k, v in _projection(report).items()))
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("A passing Route A hardware canary is required")
    if ledger is not None:
        campaign = ledger if isinstance(ledger, XpsrBudgetLedger) else XpsrBudgetLedger(ledger)
        # Completion and campaign-wide cap checks share one atomic ledger read.
        campaign.verify_completed_canary(report)
    if stage is not None:
        prior = effective_prior(report, stage, prior_gpu_hours)
        projection = report[stage + "_proj_gpu_h"] / (len(NEURAL_ARMS) if stage == "sft" else 1)
        check_budget(stage, prior, projection)
    return report


@dataclass(frozen=True)
class _CanarySnapshot:
    payload: str
    stage: str
    ledger_path: Path
    prior_gpu_hours: float

    @property
    def report(self):
        return json.loads(self.payload)


def canary_snapshot(report, stage, prior_gpu_hours, ledger):
    """Validate once on rank zero. Exchange errors before broadcasting immutable JSON."""
    path = ledger.path if isinstance(ledger, XpsrBudgetLedger) else Path(ledger)
    if isinstance(report, _CanarySnapshot):
        if (report.stage, report.ledger_path, report.prior_gpu_hours) != (stage, path, prior_gpu_hours):
            raise ValueError("Canary snapshot belongs to a different launch")
        return report
    payload = None
    with training.sync_errors():
        if training.rank() == 0:
            validated = require_canary(report, stage, prior_gpu_hours, ledger)
            payload = json.dumps(validated, sort_keys=True, allow_nan=False)
    return _CanarySnapshot(training.gather(payload)[0], stage, path, prior_gpu_hours)


def train_xpsr_sft(arm, *, out_dir, model=None, datasets_dir=None, canary_report=None,
                   dataset=None, bundle=None, synthetic=False, sft_rows=PROD_SFT_ROWS,
                   batch_size=PROD_BATCH_SIZE, sft_updates=PROD_SFT_UPDATES, micro_batch_size=4,
                   lr=PROD_LR, warmup_steps=PROD_WARMUP_STEPS, max_grad_norm=1.,
                   precision=PROD_PRECISION, require_pinned=True, prior_gpu_hours=0., ledger=None):
    """Train one matched arm. Only injected CPU tests may vary the schedule."""
    check_budget("sft", prior_gpu_hours)
    campaign = XpsrBudgetLedger.for_run(out_dir, ledger, canary_report)
    schedule = dict(lr=lr, warmup_steps=warmup_steps, sft_updates=sft_updates,
                    sft_rows=sft_rows, batch_size=batch_size, precision=precision)
    with training.sync_errors():
        if arm not in NEURAL_ARMS:
            raise ValueError("Unknown SFT arm")
        if synthetic:
            if bundle is None or bundle.device.type != "cpu":
                raise ValueError("Synthetic training needs an injected CPU model")
        else:
            _check_schedule(schedule)
    if not synthetic:
        report = canary_snapshot(canary_report, "sft", prior_gpu_hours, campaign).report
        with training.sync_errors():
            if (bundle is not None or training.world_size() != PROD_WORLD_SIZE
                    or micro_batch_size != report["micro_batch_size"] or max_grad_norm != 1.):
                raise ValueError("Training must match the four-card canary")
    path = adapter_path(out_dir, arm)
    staging = nullcontext(path) if synthetic else _stage_adapter(path)
    budget = nullcontext() if synthetic else route_budget("sft", prior_gpu_hours, ledger=campaign, report=report)
    with staging as staged, budget as ticket:
        with training.sync_errors():
            if dataset is None:
                dataset = load_xpsr_dataset(dataset_path(datasets_dir, arm))
            else:
                validate_xpsr_dataset(dataset)
            if dataset["arm"] != arm or dataset["sft_rows"] != sft_rows:
                raise ValueError("Wrong SFT arm or row count")
        profile = (arm, dataset["dataset_sha256"], sft_updates, batch_size, micro_batch_size,
                   lr, warmup_steps, max_grad_norm)
        if len(set(training.gather(profile))) != 1:
            raise ValueError("SFT configuration differs across ranks")
        hardware = {}
        with nullcontext() if synthetic else production_monitor(training.device(), hardware):
            if not synthetic:
                bundle = load_xpsr_model(model, precision=precision, require_pinned=require_pinned)
                with training.sync_errors():
                    if _check_bank(dataset, arm, bundle.tokenizer) != report["datasets"][arm]:
                        raise ValueError("Dataset differs from the qualified canary")
            stamp = _fit(bundle, dataset, sft_updates=sft_updates, batch_size=batch_size,
                         micro_batch_size=micro_batch_size, lr=lr, warmup_steps=warmup_steps,
                         max_grad_norm=max_grad_norm, synthetic=synthetic)
        if synthetic:
            stamp["checkpoint_role"] = "synthetic"
        else:
            stamp.update(hardware, ledger_id=ticket["ledger_id"], checkpoint_role="production_sft")
        _save(bundle, staged, stamp)
        if not synthetic:
            ticket["metadata"] = sft_metadata(stamp)
    return stamp


def _benchmark(bundle, eval_batch_size):
    """Exercise the longest real Generic histories, then time full-width mature turns."""
    width = eval_batch_size
    size = training.world_size()
    batches = math.ceil(_MIN_TURNS / (width * size))
    with training.sync_errors():
        stress = generic_stress_prompts(bundle.tokenizer, width)
        longest = max(len(encode_xpsr_prompt(bundle.tokenizer, p)[1]) for p in stress)
        # Run to the full KV window even when an immature adapter would stop at four tokens.
        probe = xpsr_generate_batch(bundle, stress, min_new_tokens=MAX_NEW_TOKENS)
        terminals = xpsr_choose_terminal_sa_batch(bundle, stress)
        if (len(stress) != width or len(probe) != width or len(terminals) != width
                or any(len(turn.actor_ids) != MAX_NEW_TOKENS for turn in probe)):
            raise ValueError("Incomplete full-width OOM probe")
        worlds = generate_xpsr96_worlds()
        prompts = [common_prefix(w, t).prompt("generic") for t in (6, 7)
                   for w in worlds[training.rank()::size]]
        timed = [[prompts[(i * width + j) % len(prompts)] for j in range(width)] for i in range(batches)]
        lengths = teacher_length_shard(bundle.tokenizer, shard=(training.rank(), size))
    teacher = merge_teacher_budget_shards(training.gather(lengths), width, size)

    def measure(length):
        training.barrier()
        start = time.perf_counter()
        tokens = 0
        with training.sync_errors():
            for batch in timed:
                turns = xpsr_generate_batch(bundle, batch, min_new_tokens=length, max_new_tokens=length)
                if len(turns) != width or any(len(t.actor_ids) != length for t in turns):
                    raise ValueError("Short mature-decode benchmark")
                tokens += sum(len(t.actor_ids) for t in turns)
            elapsed = time.perf_counter() - start
        return max(training.gather(elapsed)), sum(training.gather(tokens))

    prefill_seconds, timed_turns = measure(1)
    elapsed, tokens = measure(_MATURE_LENGTH)
    return dict(teacher_budget=teacher, canary_timed_turns=timed_turns, canary_decode_tokens=tokens,
                min_new_tokens=_MATURE_LENGTH, eval_wall_seconds=elapsed, eval_seconds=elapsed,
                prefill_wall_seconds=prefill_seconds, long_prompt_tokens=longest,
                long_prompt_batch_size=len(probe), terminal_scoring_batch_size=2 * len(terminals))


def run_xpsr_canary(*, model, datasets_dir, out_dir, eval_batch_size=16, micro_batch_size=4,
                    require_pinned=True, prior_gpu_hours=0., ledger=None):
    """Qualify the production schedule on its first eight updates and measured DEV workloads."""
    import torch

    check_budget("canary", prior_gpu_hours)
    report = dict(protocol=PROTOCOL, passed=False, checks={}, prior_gpu_hours=prior_gpu_hours,
                  micro_batch_size=micro_batch_size, eval_batch_size=eval_batch_size)
    campaign = XpsrBudgetLedger.for_run(out_dir, ledger)

    def finalize(settled):
        # Rank zero still holds the ledger lock and now knows the exact charge.
        report.update(canary_wall_seconds=settled["wall_seconds"], canary_gpu_h=settled["gpu_hours"])
        report.update(_throughputs(report))
        report.update(_projection(report))
        report["checks"] = _canary_checks(report)
        report["passed"] = all(report["checks"].values())
        return canary_metadata(report)

    acquired_lock = False
    contended = False
    ticket = None
    try:
        with route_budget("canary", prior_gpu_hours, ledger=campaign) as ticket:
            acquired_lock = True
            report.update(prior_gpu_hours=ticket["prior_gpu_hours"], ledger_id=ticket["ledger_id"])
            profile = (eval_batch_size, micro_batch_size)
            if (training.world_size() != PROD_WORLD_SIZE or len(set(training.gather(profile))) != 1
                    or any(type(n) is not int or n < 1 for n in profile) or eval_batch_size > 96):
                raise ValueError("Expected four ranks and positive batch sizes")
            with production_monitor(training.device(), report) as memory:
                bundle = load_xpsr_model(model, require_pinned=require_pinned)
                report["setup_seconds"] = max(training.gather(time.perf_counter() - ticket["start"]))
                with training.sync_errors():
                    tok = bundle.tokenizer
                    report["digests"] = bundle.digests
                    report["tokenizer"] = verify_xpsr_tokenizer(tok, model, require_pinned=True)
                    banks = {arm: load_xpsr_dataset(dataset_path(datasets_dir, arm)) for arm in NEURAL_ARMS}
                    report["datasets"] = {a: _check_bank(b, a, tok) for a, b in banks.items()}
                    bank = banks["hegel"]
                    if any(b["seed"] != bank["seed"] for b in banks.values()):
                        raise ValueError("The three banks must use the same TRAIN worlds")
                    for arm in NEURAL_ARMS[training.rank()::training.world_size()]:
                        expected = build_xpsr_sft_dataset(arm, seed=bank["seed"], tokenizer=tok)
                        if expected["dataset_sha256"] != banks[arm]["dataset_sha256"]:
                            raise ValueError("TRAIN bank does not replay the public teacher")
                    preflight = preflight_xpsr_tokenizer(
                        tok, seed=bank["seed"], shard=(training.rank(), PROD_WORLD_SIZE))
                if any(d != report["datasets"] for d in training.gather(report["datasets"])):
                    raise ValueError("Canary datasets disagree across ranks")
                report["preflight"] = merge_preflight_shards(training.gather(preflight))
                if not report["preflight"]["passed"]:
                    raise ValueError("Tokenizer preflight failed")
                path = Path(out_dir) / "canary_adapter.pt"
                stamp = _fit(bundle, bank, micro_batch_size=micro_batch_size, canary=True)
                stamp.update(checkpoint_role="canary", ledger_id=ticket["ledger_id"])
                _sample_hardware(memory, report)
                stamp.update({key: report[key] for key in (
                    "gpu_count", "gpu_uuids", "four_gpu_profile", "nvml_peak_bytes", "nvml_peak_gb")})
                _save(bundle, path, stamp)
                report.update(stamp, canary_rows=stamp["rows_seen"], sft_wall_seconds=stamp["wall_seconds"])
                with training.sync_errors():
                    probes = [r["prompt_text"] for r in bank["rows"][:4]]
                    before = xpsr_generate_batch(bundle, probes)
                    with torch.no_grad():
                        for p in bundle.trainable.values():
                            p.zero_()
                restored = _load_adapter(bundle, path, "hegel", canary=True)
                with training.sync_errors():
                    after = xpsr_generate_batch(bundle, probes)
                report["greedy_parity"] = all(training.gather(before == after))
                report["reload_sha256"] = restored["adapter_sha256"]
                # Production eval starts in a fresh process, without the SFT allocator cache.
                with training.sync_errors():
                    gc.collect()
                    if training.device().type == "cuda":
                        torch.cuda.empty_cache()
                report.update(_benchmark(bundle, eval_batch_size))
            if training.rank() == 0:
                ticket["metadata"] = finalize
    except Exception as exc:
        contended = isinstance(exc, BlockingIOError) or not acquired_lock
        if ticket and "gpu_hours" in ticket:
            report.update(canary_wall_seconds=ticket["wall_seconds"], canary_gpu_h=ticket["gpu_hours"])
        report.update(passed=False, error=type(exc).__name__)
        report["checks"]["completed"] = False
    with training.sync_errors():
        if training.rank() == 0:
            path = Path(out_dir) / "xpsr96_canary_report.json"
            if contended:
                path = path.with_name(f"xpsr96_canary_contended_{os.getpid()}.json")
            elif not report["passed"] and path.exists():
                path = path.with_name(f"xpsr96_canary_failed_{os.getpid()}.json")
            training.write_json(path, report)
    return training.gather(report if training.rank() == 0 else None)[0]
