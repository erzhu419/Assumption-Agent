"""TRAIN-only g2a_v2 policy training, masked decoding and B0 launch checks.

Use one process per card. SFT writes step_0, which is the frozen reference
for RLOO. Neither stage imports an adapter from an earlier gate.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING

from .. import _g1_training as training
from .._g1_model import ModelBundle, _configured_stops, _select_cache, load_model
from .._g1_objective import _future
from ..canary import DEFAULT_MODEL, _uuid
from .env import NeutralPersistentEnv
from .neural_data import (
    ATTRIBUTION_DIAG_EPISODES_BUDGET, B0_CANARIES_BUDGET, B0_REQUIRED_CHECKS,
    DEV_EVAL_EPISODES_BUDGET, FULL_16U_CONTINGENCY_FACTOR, GPU_HOUR_CAP, LOCKED_G0_DIGESTS,
    REPAIR_MODES, SFT_ROWS_BUDGET, TOTAL_DIAG_EPISODES_BUDGET, TRAIN_BLOCKS, TRAIN_DIAG_BLOCK,
    ArmTeacher, RlooPrefix, _require_train, b0_qualification_profile, build_g2a_training_datasets,
    build_rloo_prefix_bank, load_g2a_dataset, project_run2_gpu_hours, save_g2a_dataset,
    stratified_rloo_prefix_schedule, stratified_rloo_world_schedule, train_diag_worlds, train_worlds,
    validate_b0_report, verify_dataset_provenance, verify_prefix_consistency,
)
from .neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_GEN_TOKENS, MAX_PROMPT_TOKENS, NEURAL_ARMS,
    PROTOCOL, RENDERER_VERSION, REPLAY_FP32_TOLERANCE, REPLAY_MAX_TOLERANCE, REPLAY_P95_TOLERANCE,
    G2aNeuralSession, _G2aSyntaxMask, _replay_ok, render_prompt, tokenizer_provenance,
    validate_g2a_turn_tokens,
)
from .types import EpisodeScore, H

if TYPE_CHECKING:
    from torch import Tensor


_SFT_ROWS = 8192
_SFT_BATCH = 32
_SFT_WARMUP = 16
_PREF_PAIRS = 128
_PAIRS_PER_UPDATE = 2
_PROFILES = {16: "full_16u", 8: "scaled_8u"}
_SFT_IDENTITY = ("dataset_sha256", "preference_sha256", "repair_mode",
                 "sft_updates", "sft_target_updates", "sft_rows")
_TEMPERATURE = 0.8
_DEADLINE = ContextVar("g2a_canary_deadline", default=None)


def _check_deadline():
    limit = _DEADLINE.get()
    if limit is not None and time.perf_counter() >= limit:
        raise TimeoutError("B0 exceeded its 15-minute wall-clock budget")


class _PromptOverflow(ValueError):
    pass


@dataclass(frozen=True)
class G2aGeneratedTurn:
    prompt: str
    text: str
    prefix_ids: tuple[int, ...]
    actor_ids: tuple[int, ...]
    sampled_logprobs: tuple[float, ...]
    stop_reason: str


def _encode(tokenizer, text):
    try:
        result = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        result = tokenizer.encode(text)
    return tuple(getattr(result, "ids", result))


def _decode(tokenizer, ids):
    try:
        return tokenizer.decode(list(ids), skip_special_tokens=False)
    except TypeError:
        return tokenizer.decode(list(ids))


def encode_g2a_prompt(tokenizer, prompt_text: str) -> tuple[str, tuple[int, ...]]:
    """Use the actual generation prefix, including the assistant role delimiter."""
    template = getattr(tokenizer, "apply_chat_template", None)
    if template and getattr(tokenizer, "chat_template", True):
        encoded = template([{"role": "user", "content": prompt_text}],
                           tokenize=True, add_generation_prompt=True)
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        ids = tuple(int(i) for i in getattr(encoded, "input_ids", encoded))
        text = (_decode(tokenizer, ids) if hasattr(tokenizer, "decode") else
                template([{"role": "user", "content": prompt_text}],
                         tokenize=False, add_generation_prompt=True))
    else:
        text, ids = prompt_text, _encode(tokenizer, prompt_text)
    if not 0 < len(ids) <= MAX_PROMPT_TOKENS:
        raise _PromptOverflow(f"{PROTOCOL} prompt length {len(ids)} outside 1..{MAX_PROMPT_TOKENS}")
    return text, ids


def _grammar(bundle, mask=None):
    stops = _configured_stops(bundle.tokenizer, getattr(bundle, "model", None), bundle.base_model)
    if mask is not None:
        if stops <= mask.stop_ids:
            return mask
        stops = stops.union(mask.stop_ids)
    cached = getattr(bundle, "_g2a_mask", None)
    if (cached is None or cached.tokenizer is not bundle.tokenizer
            or bundle._g2a_stops != stops):
        cached = _G2aSyntaxMask(bundle.tokenizer, stops)
        bundle._g2a_mask, bundle._g2a_stops = cached, stops
    return cached


def _distribution(logits, grammar, cursors, temperature):
    """One normalization path for sampling, teacher forcing, replay and reference."""
    import torch

    if grammar is not None:
        keep = torch.stack([grammar.step_mask(logits.size(-1), state, step, device=logits.device)
                            for state, step in cursors])
        logits = logits.masked_fill(~keep, -torch.inf)
    return (logits.float() / temperature).log_softmax(-1)


def _advance(grammar, state, token):
    if token in grammar.stop_ids:
        if state != "done":
            raise ValueError(f"Premature {PROTOCOL} stop token")
        return None
    if not 0 <= token < len(grammar.pieces) or token in grammar._special:
        raise ValueError(f"Token outside the {PROTOCOL} alphabet")
    piece = grammar.pieces[token]
    following = grammar.advance(state, piece)
    if following is None or not piece:
        raise ValueError(f"Invalid {PROTOCOL} token transition")
    return following


def g2a_generate_batch(bundle, prompts: Sequence[str], *, mask: _G2aSyntaxMask | None = None,
                       temperature: float = _TEMPERATURE, greedy: bool = False,
                       max_new_tokens: int = DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
                       generators=None, return_logprobs: bool = True,
                       syntax_only: bool = True) -> list[G2aGeneratedTurn]:
    """Left-pad prefill, evict stopped rows and keep one grammar cursor and RNG per row."""
    import torch

    if not 0 < temperature < math.inf or not 1 <= max_new_tokens <= MAX_GEN_TOKENS:
        raise ValueError("Invalid sampling profile")
    if generators is None:
        generators = [None] * len(prompts)
    if len(generators) != len(prompts):
        raise ValueError("Expected one generator per prompt")
    if not prompts:
        return []
    encoded = [encode_g2a_prompt(bundle.tokenizer, p) for p in prompts]
    base = bundle.base_model
    model = getattr(bundle, "model", base.base_model)
    grammar = _grammar(bundle, mask) if syntax_only else None
    stops = grammar.stop_ids if syntax_only else _configured_stops(bundle.tokenizer, model, base)
    if syntax_only and not stops:
        raise ValueError("Masked generation requires a configured stop token")
    states = [grammar.start if grammar else None for _ in prompts]
    active = list(range(len(prompts)))
    ids, scores = [[] for _ in prompts], [[] for _ in prompts]
    reasons = ["max_new_tokens"] * len(prompts)
    cache = None
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad(), bundle._autocast():
            for step in range(max_new_tokens):
                _check_deadline()
                if cache is None:
                    rows = [(*encoded[i][1], *ids[i]) for i in active]
                    inputs, options = bundle._padded_inputs(rows, left=True)
                past = {} if cache is None else {"past_key_values": cache}
                result = base.base_model(input_ids=inputs, **options, use_cache=True,
                                         **past, return_dict=True)
                cache = getattr(result, "past_key_values", None)
                logits = base.get_output_embeddings()(result.last_hidden_state[:, -1])
                del result
                logps = _distribution(logits, grammar, [(states[i], step) for i in active],
                                      temperature)
                if greedy:
                    selected = logps.argmax(-1, keepdim=True)
                else:
                    probs = logps.exp()
                    selected = torch.stack([torch.multinomial(p, 1, generator=generators[i])
                                            for i, p in zip(active, probs, strict=True)])
                values = logps.gather(-1, selected).flatten()
                keep = []
                for j, token in enumerate(selected.flatten().tolist()):
                    i = active[j]
                    if grammar:
                        states[i] = _advance(grammar, states[i], token)
                    ids[i].append(token)
                    if return_logprobs:
                        scores[i].append(values[j])
                    if token in stops:
                        reasons[i] = "eos"
                    else:
                        keep.append(j)
                if not keep or step + 1 == max_new_tokens:
                    break
                inputs = selected
                if len(keep) < len(active):
                    indices = torch.tensor(keep, device=bundle.device)
                    active = [active[j] for j in keep]
                    if cache is not None:
                        cache = _select_cache(cache, indices)
                        inputs = inputs.index_select(0, indices)
                        options = {k: v.index_select(0, indices) for k, v in options.items()}
                if cache is not None and options:
                    attention = options["attention_mask"]
                    options["attention_mask"] = torch.cat(
                        (attention, torch.ones_like(attention[:, :1])), dim=1)
                    options["position_ids"] = options["position_ids"][:, -1:] + 1
    finally:
        model.train(was_training)
    turns = []
    for i, (prompt, prefix) in enumerate(encoded):
        validate_g2a_turn_tokens(prefix, ids[i])
        text = _decode(bundle.tokenizer, ids[i][:-1] if reasons[i] == "eos" else ids[i])
        sampled = tuple(torch.stack(scores[i]).tolist()) if return_logprobs else ()
        turns.append(G2aGeneratedTurn(prompt, text, prefix, tuple(ids[i]), sampled, reasons[i]))
    return turns


def _actor_cursors(grammar, actor):
    state = grammar.start
    for step, token in enumerate(actor):
        yield state, step
        state = _advance(grammar, state, token)
        if state is None and step != len(actor) - 1:
            raise ValueError("Actor tokens after EOS")


def g2a_score_batch(bundle, pairs: Sequence[tuple[Sequence[int], Sequence[int]]], *,
                    mask: _G2aSyntaxMask | None = None, temperature: float = _TEMPERATURE,
                    reference: bool = False, syntax_only: bool = True,
                    chunk_size: int = 32) -> list[Tensor]:
    """Score causal actor positions, recomputing only small masked head chunks."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if not 0 < temperature < math.inf or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("Invalid scoring profile")
    if not pairs:
        return []
    grammar = _grammar(bundle, mask) if syntax_only else None
    cursors, lengths, rows = [], [], []
    for prefix, actor in pairs:
        validate_g2a_turn_tokens(prefix, actor)
        if not len(prefix):
            raise ValueError("Empty causal prefix")
        rows.append((*prefix, *actor))
        lengths.append(len(actor))
        if grammar:
            cursors.extend(_actor_cursors(grammar, actor))

    def score():
        inputs, options = bundle._padded_inputs(rows, left=False)
        positions = torch.zeros_like(inputs[:, 1:], dtype=torch.bool)
        for i, (prefix, actor) in enumerate(pairs):
            start = len(prefix) - 1
            positions[i, start:start + len(actor)] = True
        targets = inputs[:, 1:][positions]
        base = bundle.base_model
        head = base.get_output_embeddings()

        def project(x, tokens, states):
            logps = _distribution(head(x), grammar, states, temperature)
            return logps.gather(-1, tokens[:, None]).flatten()

        with bundle._autocast():
            hidden = base.base_model(input_ids=inputs, **options, use_cache=False,
                                     return_dict=True).last_hidden_state
            selected = hidden[:, :-1][positions]
            chunks = []
            for offset in range(0, len(targets), chunk_size):
                span = slice(offset, offset + chunk_size)
                args = selected[span], targets[span], cursors[span]
                chunks.append(checkpoint(project, *args, use_reentrant=False)
                              if torch.is_grad_enabled() else project(*args))
            return list(torch.cat(chunks).split(lengths))

    if reference:
        try:
            with torch.no_grad():
                bundle.set_adapter("reference")
                return score()
        finally:
            bundle.set_adapter("default")
    ddp = getattr(bundle, "ddp", None)
    if ddp is not None and torch.is_grad_enabled() and ddp.require_backward_grad_sync:
        # G1's adapter-only DDP module delegates to its own unmasked scorer.
        # Reuse its reducer and route just this forward through the G2a head.
        module = ddp.module
        original = vars(module).get("forward")
        try:
            module.forward = score
            return ddp()
        finally:
            if original is None:
                del module.forward
            else:
                module.forward = original
    return score()


def _check_bank(data, arm, tokenizer, train_blocks, allow_unpinned_model, repair_mode):
    if not allow_unpinned_model and train_blocks != TRAIN_BLOCKS:
        raise ValueError("Production TRAIN requires all eight generator blocks")
    expected = tokenizer_provenance(tokenizer) if allow_unpinned_model else LOCKED_G0_DIGESTS
    return verify_dataset_provenance(
        data, arm=arm, expected_train_blocks=train_blocks,
        expected_repair_mode=repair_mode,
        expected_sft_rows=len(data.sft_rows) if allow_unpinned_model else _SFT_ROWS,
        expected_pref_pairs=len(data.preference_pairs) if allow_unpinned_model else _PREF_PAIRS,
        expected_tokenizer_sha256=expected["tokenizer_sha256"],
        expected_chat_template_sha256=expected["chat_template_sha256"],
        require_hf_tokenizer=not allow_unpinned_model)


def build_datasets(*, output_dir, model=DEFAULT_MODEL, seed=0, repair_mode="affine"):
    """Build all production TRAIN banks with just the local G0 tokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    actual = tokenizer_provenance(tokenizer)
    if actual["tokenizer_kind"] != "hf" or any(
            actual[k] != LOCKED_G0_DIGESTS[k] for k in ("tokenizer_sha256", "chat_template_sha256")):
        raise ValueError("Tokenizer or chat template differs from locked G0")
    # Teacher rollouts are CPU-bound. Build independent arms concurrently and
    # verify all four before replacing any bank on disk.
    with ProcessPoolExecutor(max_workers=len(NEURAL_ARMS)) as pool:
        jobs = {arm: pool.submit(build_g2a_training_datasets, arm, train_blocks=TRAIN_BLOCKS,
                                 seed=seed, tokenizer=tokenizer, repair_mode=repair_mode)
                for arm in NEURAL_ARMS}
        datasets = {arm: job.result() for arm, job in jobs.items()}
    banks = {arm: _check_bank(data, arm, tokenizer, TRAIN_BLOCKS, False, repair_mode)
             for arm, data in datasets.items()}
    for arm, data in datasets.items():
        path = Path(output_dir) / f"g2a_train_{arm}_{repair_mode}.json"
        with training.atomic_file(path) as tmp:
            save_g2a_dataset(data, tmp)
    return dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, repair_mode=repair_mode, datasets=banks)


def _check_prior_gpu_hours(b0_report, profile, prior_gpu_hours, *, pending_gpu_hours=0.0):
    gpu_hour_cap = (b0_report or {}).get("gpu_hour_cap", GPU_HOUR_CAP)
    if type(gpu_hour_cap) not in (int, float) or not 0 < gpu_hour_cap < math.inf:
        raise ValueError("GPU-hour cap must be finite and positive")
    if type(prior_gpu_hours) not in (int, float) or not 0 <= prior_gpu_hours < math.inf:
        raise ValueError("Prior GPU-hours must be finite and nonnegative")
    if type(pending_gpu_hours) not in (int, float) or not 0 <= pending_gpu_hours < math.inf:
        raise ValueError("Pending GPU-hours must be finite and nonnegative")
    if (prior_gpu_hours >= gpu_hour_cap or prior_gpu_hours + pending_gpu_hours > gpu_hour_cap
            or (profile is not None and b0_report is not None
                and prior_gpu_hours > b0_report[f"projected_gpu_hours_{profile}"])):
        raise ValueError(f"Aggregate {gpu_hour_cap:g} GPU-hour cap exceeded")


def _read_b0_report(report):
    if report is None or isinstance(report, Mapping):
        return report
    report = json.loads(Path(report).read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError("Expected a B0 report object")
    return report


def _training_profile(data, b0_report, updates, allow_unpinned_model, prior_gpu_hours=0.0, *,
                      diagnostic_proof=False):
    if b0_report is None and not (allow_unpinned_model or diagnostic_proof):
        raise ValueError("Production SFT/RLOO requires a passing --b0-report")
    profile = None
    report = _read_b0_report(b0_report)
    if report is not None:
        if (not validate_b0_report(report, allow_synthetic=allow_unpinned_model)
                or report["repair_mode"] != data.repair_mode
                or report["dataset_sha256"].get(data.arm) != data.dataset_sha256
                or report["preference_sha256"].get(data.arm) != data.preference_sha256):
            raise ValueError("B0 did not certify this model and TRAIN bank")
        profile = report["qualification_profile"]
        if updates is None:
            updates = next(n for n, name in _PROFILES.items() if name == profile)
        if _PROFILES.get(updates) != profile:
            raise ValueError("RLOO update budget disagrees with B0 qualification")
    _check_prior_gpu_hours(report, profile, prior_gpu_hours)
    if updates is None:
        updates = 16
    if type(updates) is not int or updates < 1 or (updates not in _PROFILES and not allow_unpinned_model):
        raise ValueError("Expected 8 or 16 RLOO updates")
    return dict(target_rloo_updates=updates, qualification_profile=_PROFILES.get(updates, "test"))


def _dataset(arm, tokenizer, dataset_path, train_blocks, sft_rows, pref_pairs,
             alt_view_fraction, seed, *, repair_mode, b0_report, updates, allow_unpinned_model,
             prior_gpu_hours, diagnostic_proof=False):
    with training.sync_errors():
        if dataset_path is None:
            data = build_g2a_training_datasets(
                arm, train_blocks=train_blocks, sft_rows=sft_rows, pref_pairs=pref_pairs,
                alt_view_fraction=alt_view_fraction, seed=seed, tokenizer=tokenizer,
                repair_mode=repair_mode)
        else:
            data = load_g2a_dataset(dataset_path, repair_mode=repair_mode)
            verify_prefix_consistency(data.sft_rows, tokenizer=tokenizer)
        _check_bank(data, arm, tokenizer, train_blocks, allow_unpinned_model, repair_mode)
        if not data.sft_rows:
            raise ValueError("Empty TRAIN dataset")
        b0_report = _read_b0_report(b0_report)
        profile = _training_profile(data, b0_report, updates, allow_unpinned_model, prior_gpu_hours,
                                    diagnostic_proof=diagnostic_proof)
        identity = data.dataset_sha256, data.preference_sha256, repair_mode, profile
    if any(other != identity for other in training.gather(identity)):
        raise ValueError("Workers loaded different TRAIN datasets")
    return data, profile, b0_report


def _label(grammar, prefix, text):
    tok = grammar.tokenizer
    if not grammar.accepts(text) or not grammar.stop_ids:
        raise ValueError(f"Teacher action excluded by {PROTOCOL} grammar: {text!r}")
    eos = getattr(tok, "eos_token_id", None)
    stop = eos if isinstance(eos, int) and eos in grammar.stop_ids else min(grammar.stop_ids)
    actor = (*_encode(tok, text), stop)
    validate_g2a_turn_tokens(prefix, actor)
    return prefix, actor


def _supervision(grammar, rows, preferences):
    examples, pairs = [], []
    for row in rows:
        prefix = encode_g2a_prompt(grammar.tokenizer, row.prompt_text)[1]
        examples.append(_label(grammar, prefix, row.action_text))
    for p in preferences:
        if p.chosen == p.rejected:
            raise ValueError("Identical Design-B alternatives")
        prefix = encode_g2a_prompt(grammar.tokenizer, p.prompt_text)[1]
        pairs.append((_label(grammar, prefix, p.chosen), _label(grammar, prefix, p.rejected)))
    return examples, pairs


def _set_reference(bundle, weights=None):
    import torch

    if weights is None:
        weights = bundle.trainable
    with torch.no_grad():
        for key, p in bundle.reference.items():
            p.copy_(weights[key]).requires_grad_(False)
    bundle.reference_sha256 = training.weights_sha256(bundle.reference)
    bundle.set_adapter("default")
    bundle.verify_reference()


def _check_model(bundle, allow_unpinned_model):
    if allow_unpinned_model:
        if bundle.device.type != "cpu" or hasattr(bundle.tokenizer, "backend_tokenizer"):
            raise ValueError("Only CPU test doubles may use an unpinned model")
    elif bundle.digests != LOCKED_G0_DIGESTS:
        raise ValueError("Model digests differ from locked G0")


def _backbone(bundle, model, precision, seed, allow_unpinned_model):
    training.seed_all(seed)
    if bundle is None:
        if allow_unpinned_model:
            raise ValueError("Unpinned mode requires an injected CPU test double")
        bundle = load_model(model, precision=precision, expected_digests=LOCKED_G0_DIGESTS)
    with training.sync_errors():
        _check_model(bundle, allow_unpinned_model)
    return bundle


def _fresh(bundle, model, precision, seed, allow_unpinned_model):
    bundle = _backbone(bundle, model, precision, seed, allow_unpinned_model)
    with training.sync_errors():
        if (getattr(bundle, "adapter_path", None) is not None
                or training.weights_sha256(bundle.trainable) != bundle.verify_reference()):
            raise ValueError("Stage 1 requires a fresh base and identical frozen reference")
        bundle.set_adapter("default")
        bundle.model.train()
    return bundle


def _publish(folder, bundle, optim, metadata, *, step, epoch, cursor, steps, partial_elapsed=None):
    """Publish the PEFT export, restart state and provenance as one directory."""
    folder = Path(folder)
    with training.sync_errors():
        stamp = dict(metadata, digests=bundle.digests, model_digests=bundle.digests,
                     adapter_sha256=training.weights_sha256(bundle.trainable),
                     reference_sha256=bundle.verify_reference())
        if stamp["stage"] == f"sft_{stamp['arm']}":
            stamp.update(sft_adapter_sha256=stamp["adapter_sha256"], rloo_updates=0)
        elif stamp["sft_adapter_sha256"] != stamp["reference_sha256"]:
            raise ValueError("RLOO reference differs from its original SFT adapter")
        if training.rank() == 0:
            folder.parent.mkdir(parents=True, exist_ok=True)
            if folder.exists():
                raise FileExistsError(f"Checkpoint already exists: {folder}")
    if any(other != stamp for other in training.gather(stamp)):
        raise ValueError("Checkpoint provenance differs across workers")
    with ExitStack() as stack:
        with training.sync_errors():
            path = folder
            if training.rank() == 0:
                path = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder.parent)))
        # Carry stage timing across pauses without putting wall time into reproducible step metrics.
        extra = dict(config=stamp, steps=steps)
        if partial_elapsed is not None:
            extra["elapsed_seconds"] = partial_elapsed
        # save_checkpoint writes only on rank zero and gathers every rank's RNG.
        training.save_checkpoint(path / "checkpoint.pt", bundle, *optim,
                                 manifest_digest=stamp["dataset_sha256"], stage=stamp["stage"],
                                 global_step=step, epoch=epoch, dataset_cursor=cursor,
                                 extra=extra)
        with training.sync_errors():
            if training.rank() == 0:
                if hasattr(bundle.model, "save_pretrained"):
                    bundle.model.save_pretrained(path, selected_adapters=["default"],
                                                 safe_serialization=True, save_embedding_layers=False)
                training.write_json(path / "g2a_adapter.json", stamp)
                path.rename(folder)
    bundle.training_provenance = json.loads(json.dumps(stamp))
    return stamp


def _read_adapter(bundle, path, arm, expected_stage):
    """Validate all checkpoint material before mutating either adapter."""
    import torch

    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    stamp = state["extra"]["config"]
    if stamp.get("precision") != str(bundle.dtype) or state.get("dtype") != str(bundle.dtype):
        raise ValueError("G2a adapter runtime precision mismatch")
    if (stamp != json.loads((path.parent / "g2a_adapter.json").read_text(encoding="utf-8"))
            or stamp.get("protocol") != PROTOCOL or stamp["arm"] != arm
            or stamp.get("renderer_version") != RENDERER_VERSION
            or stamp.get("repair_mode") not in REPAIR_MODES
            or not 0 < stamp.get("sft_updates", 0) <= stamp.get("sft_target_updates", 0)
            or stamp.get("sft_rows", 0) < 1
            or stamp.get("qualification_profile") != _PROFILES.get(stamp.get("target_rloo_updates"), "test")
            or not 0 <= stamp.get("rloo_updates", -1) <= stamp.get("target_rloo_updates", -1)
            or (stamp["rloo_updates"] == 0) != (stamp["stage"] == f"sft_{arm}")
            or (stamp["stage"] == f"sft_{arm}" and state.get("global_step") != stamp["sft_updates"])
            or stamp["stage"] not in (f"sft_{arm}", f"rloo_{arm}")
            or (expected_stage is not None and stamp["stage"] != expected_stage)
            or stamp["dataset_sha256"] != state["manifest_digest"]
            or any(stamp[k] != state[k] for k in ("adapter_sha256", "reference_sha256", "stage", "digests"))
            or stamp["digests"] != bundle.digests or stamp.get("model_digests") != bundle.digests
            or stamp.get("sft_adapter_sha256") != (stamp["adapter_sha256"] if stamp["stage"] == f"sft_{arm}"
                                                   else stamp["reference_sha256"])
            or state["restart_sha256"] != training._restart_sha256(state)):
        raise ValueError("G2a adapter provenance or checkpoint mismatch")
    weights = state["adapter"]
    if (weights.keys() != bundle.trainable.keys()
            or training.weights_sha256(weights) != stamp["adapter_sha256"]
            or any(weights[k].shape != p.shape or weights[k].dtype != p.dtype
                   for k, p in bundle.trainable.items())):
        raise ValueError("G2a adapter tensor or SHA-256 mismatch")
    return path, stamp, weights


def _copy_sft_checkpoint(source, folder, sft, profile):
    """Publish step_0 from the original SFT state, before RLOO changes any weights."""
    import torch

    with training.sync_errors():
        if training.rank() != 0:
            return
        folder.parent.mkdir(parents=True, exist_ok=True)
        if folder.exists():
            raise FileExistsError(f"Checkpoint already exists: {folder}")
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            path = Path(tmp)
            for name in ("adapter_config.json", "adapter_model.safetensors", "README.md"):
                if (source.parent / name).is_file():
                    shutil.copy2(source.parent / name, path / name)
            if all(sft[key] == value for key, value in profile.items()):
                shutil.copy2(source, path / "checkpoint.pt")
                shutil.copy2(source.parent / "g2a_adapter.json", path / "g2a_adapter.json")
            else:
                # The schedule is part of the restart digest. Preserve the SFT
                # optimizer, RNG, cursor, step history and frozen base reference.
                state = torch.load(source, map_location="cpu", weights_only=True)
                if state["extra"]["config"] != sft or state["restart_sha256"] != training._restart_sha256(state):
                    raise ValueError("SFT checkpoint changed during RLOO initialization")
                state["extra"]["config"] = dict(sft, **profile)
                state["restart_sha256"] = training._restart_sha256(state)
                torch.save(state, path / "checkpoint.pt")
                training.write_json(path / "g2a_adapter.json", state["extra"]["config"])
            path.rename(folder)


def _matches_sft_reference(sft, actor):
    return (sft.get("diagnostic_proof", False) is False
            and sft["adapter_sha256"] == actor["sft_adapter_sha256"]
            and all(sft[k] == actor[k] for k in _SFT_IDENTITY))


def load_g2a_adapter(bundle, path, *, arm, expected_stage=None, mode="inference",
                     sft_reference_path=None, allow_unpinned_model=False):
    """Install an actor and, for training only, its verified frozen SFT reference."""
    import torch

    _check_model(bundle, allow_unpinned_model)
    if mode not in ("inference", "rloo_init", "rloo_restart"):
        raise ValueError("Unknown G2a adapter loading mode")
    if (mode == "rloo_restart") != (sft_reference_path is not None):
        raise ValueError("sft_reference_path is required exclusively for rloo_restart")
    path, stamp, weights = _read_adapter(bundle, path, arm, expected_stage)
    if mode != "inference" and stamp.get("diagnostic_proof", False) is not False:
        raise ValueError("Diagnostic proof adapters are restricted to TRAIN_DIAG evaluation")
    if mode == "inference" and stamp["stage"] == f"rloo_{arm}":
        sibling = path.parent.parent / "step_0"
        if sibling.is_dir():
            _, sft, _ = _read_adapter(bundle, sibling, arm, f"sft_{arm}")
            if not _matches_sft_reference(sft, stamp):
                raise ValueError("Mismatched step_0 sibling checkpoint")
            stamp = dict(stamp, sft_checkpoint_sha256=sft["adapter_sha256"])
    reference = None
    if mode == "rloo_init":
        if stamp["stage"] != f"sft_{arm}" or stamp["sft_updates"] != stamp["sft_target_updates"]:
            raise ValueError("RLOO initialization requires the completed SFT checkpoint")
        reference = weights
    elif mode == "rloo_restart":
        if stamp["stage"] != f"rloo_{arm}":
            raise ValueError("RLOO restart requires an RLOO checkpoint")
        _, sft, reference = _read_adapter(bundle, sft_reference_path, arm, f"sft_{arm}")
        if not _matches_sft_reference(sft, stamp):
            raise ValueError("RLOO restart requires the original SFT reference")
    with torch.no_grad():
        for k, p in bundle.trainable.items():
            p.copy_(weights[k])
    if reference is not None:
        _set_reference(bundle, reference)
        if bundle.verify_reference() != stamp["sft_adapter_sha256"]:
            raise ValueError("Frozen SFT reference SHA-256 mismatch")
    else:
        bundle.set_adapter("default")
    bundle.sft_adapter_sha256 = stamp["sft_adapter_sha256"]
    bundle.adapter_arm, bundle.adapter_stage = arm, stamp["stage"]
    bundle.adapter_path, bundle.adapter_protocol = path, PROTOCOL
    bundle.training_provenance = json.loads(json.dumps(stamp))
    return stamp


def _optimizer_step(optim, max_grad_norm):
    """Use the G1 synchronized scaler path, with an optional custom clipping limit."""
    if max_grad_norm == 1.:
        return training.optimizer_step(*optim)
    import torch
    import torch.distributed as dist

    optimizer, scaler, scheduler = optim
    with training.sync_errors():
        if not 0 < max_grad_norm < math.inf:
            raise ValueError("Invalid clipping limit")
        scaler.unscale_(optimizer)
        params = [p for group in optimizer.param_groups for p in group["params"]]
        norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm, foreach=False)
        overflow = (~torch.isfinite(norm)).int()
    if training.world_size() > 1:
        dist.all_reduce(overflow, op=dist.ReduceOp.MAX)
    with training.sync_errors():
        success = not overflow.item()
        if success:
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        elif scaler.is_enabled():
            scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
            scaler.load_state_dict({**scaler.state_dict(), "_growth_tracker": 0})
        optimizer.zero_grad(set_to_none=True)
        return success, float(norm)


def _add_preferences(bundle, scaler, backward):
    """Measure both globally averaged gradients before their single unscale and clip."""
    import torch

    def norm(grads):
        values = [g.norm() for g in grads if g is not None]
        return float(torch.stack(values).norm()) / scaler.get_scale() if values else 0.

    params = tuple(bundle.trainable.values())
    with training.sync_errors(), bundle.no_sync():
        ce = [p.grad for p in params]
        for p in params:
            p.grad = None
        loss = backward(scaler)
    training.sync_gradients(bundle)
    with training.sync_errors():
        norms = dict(ce_grad_norm=norm(ce), pref_grad_norm=norm(p.grad for p in params))
        for p, grad in zip(params, ce, strict=True):
            if p.grad is None:
                p.grad = grad
            elif grad is not None:
                p.grad.add_(grad)
    return loss, norms


def _update(bundle, optim, backward, max_grad_norm, *, reconcile=None, preference_backward=None):
    """One global step. Retry identical examples or trajectories on FP16 overflow."""
    import torch

    optimizer, scaler, _ = optim
    for retry in range(16):
        with training.sync_errors(), bundle.no_sync():
            _check_deadline()
            optimizer.zero_grad(set_to_none=True)
            # Even a rank with no local examples must participate in unscale.
            scaler.scale(torch.zeros((), device=bundle.device))
            stats = backward(scaler)
        # Collect only after every local backward succeeded. A failed global
        # replay check must precede any optimizer or scheduler mutation.
        if reconcile is not None:
            stats = reconcile(training.gather(stats))
        training.sync_gradients(bundle)
        norms = {}
        if preference_backward is not None:
            pref_loss, norms = _add_preferences(bundle, scaler, preference_backward)
            stats = (*stats, pref_loss)
        success, norm = _optimizer_step(optim, max_grad_norm)
        if success:
            return stats, dict(grad_norm=norm, overflow_skips=retry, scale=scaler.get_scale(), **norms)
        if not scaler.is_enabled() or not scaler.get_scale():
            break
    raise FloatingPointError("Unable to recover a finite synchronized gradient")


def _ce_backward(bundle, scaler, batch, micro_batch_size, weight=1., *, return_token_loss=False):
    """Average decisions globally. The gradient reducer divides by the rank count."""
    import torch

    size = training.world_size()
    local = batch[training.rank()::size]
    coeff = weight * size / len(batch)
    total = torch.zeros((), device=bundle.device)
    token_nll = torch.zeros_like(total)
    for i in range(0, len(local), micro_batch_size):
        _check_deadline()
        scores = g2a_score_batch(bundle, local[i:i+micro_batch_size], temperature=1., syntax_only=True)
        loss = -coeff * torch.stack([s.mean() for s in scores]).sum()
        scaler.scale(loss).backward()
        total += loss.detach()
        if return_token_loss:
            token_nll -= torch.cat([s.detach() for s in scores]).sum()
    if return_token_loss:
        return float(total), float(token_nll) * size / sum(len(actor) for _, actor in batch)
    return total


def g2a_design_b_preference_loss(chosen_pi, rejected_pi, chosen_ref, rejected_ref, *,
                                 weight, beta_dpo=.1):
    """Design-B uses the log likelihood ratio of each complete alternative."""
    from torch.nn.functional import logsigmoid

    margin = (chosen_pi.sum() - chosen_ref.sum()) - (rejected_pi.sum() - rejected_ref.sum())
    return -weight * logsigmoid(beta_dpo * margin)


def _sft_step(bundle, optim, examples, preferences, *, micro_batch_size=1,
              max_grad_norm=1., design_b_weight=.25, beta_dpo=.1, step=1, warmup_steps=_SFT_WARMUP):
    size = training.world_size()
    weight = design_b_weight * min(1., step / warmup_steps) if warmup_steps else design_b_weight
    if not weight:
        preferences = ()

    def backward(scaler):
        return _ce_backward(bundle, scaler, examples, micro_batch_size, return_token_loss=True)

    def preference_backward(scaler):
        total = 0.
        # Rotate the extra pair forwards when there are fewer pairs than ranks.
        for pair in preferences[(training.rank() + step - 1) % size::size]:
            reference = g2a_score_batch(bundle, pair, temperature=1., syntax_only=True, reference=True)
            policy = g2a_score_batch(bundle, pair, temperature=1., syntax_only=True)
            loss = g2a_design_b_preference_loss(*policy, *reference, weight=weight,
                                                beta_dpo=beta_dpo) * (size / len(preferences))
            scaler.scale(loss).backward()
            total += loss.detach()
        return float(total)

    local, stats = _update(bundle, optim, backward, max_grad_norm,
                           preference_backward=preference_backward if preferences else None)
    if not preferences:
        local = (*local, 0.)
        stats.update(ce_grad_norm=stats["grad_norm"], pref_grad_norm=0.)
    ce, token_ce, pref = (math.fsum(values) / size for values in zip(*training.gather(local), strict=True))
    return dict(step=step, loss=ce + pref, ce_loss=ce, token_ce_loss=token_ce,
                pref_loss=pref, effective_design_b_weight=weight,
                sft_rows=len(examples), design_b_pairs=len(preferences), **stats)


def _peak(report):
    value = report.get("nvml_peak_bytes")
    return None if value is None else value / 2**30


def _global_peak(memory):
    return max((v for v in training.gather(_peak(memory)) if v is not None), default=None)


def _write(path, payload):
    with training.sync_errors():
        if training.rank() == 0:
            training.write_json(path, payload)


def _sft_batches(examples, pairs, batch_size, epochs, seed):
    """Rebuild the entire order from the seed, independent of model RNG and pauses."""
    rng = Random(seed)
    pending = []
    for _ in range(epochs):
        order = rng.sample(examples, len(examples))
        for offset in range(0, len(order), batch_size):
            if pairs:
                while len(pending) < _PAIRS_PER_UPDATE:
                    pending.extend(rng.sample(pairs, len(pairs)))
            yield order[offset:offset + batch_size], pending[:_PAIRS_PER_UPDATE]
            del pending[:_PAIRS_PER_UPDATE]


def _sft_position(step, per_epoch, batch_size):
    epoch, batch = divmod(step, per_epoch)
    return epoch, batch * batch_size


def _resume_sft(path, bundle, optim, config, per_epoch, stop):
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    with training.sync_errors():
        stamp = json.loads((path.parent / "g2a_adapter.json").read_text(encoding="utf-8"))
        if (any(stamp.get(k) != v for k, v in config.items())
                or stamp.get("diagnostic_proof", False) is not config.get("diagnostic_proof", False)
                or not 0 < stamp["sft_updates"] < stop):
            raise ValueError("SFT resume requires a matching schedule, TRAIN bank and earlier checkpoint")
    saved = training.load_checkpoint(path, bundle, *optim, manifest_digest=config["dataset_sha256"],
                                     expected_stage=config["stage"])
    with training.sync_errors():
        step = saved["global_step"]
        steps = saved["extra"]["steps"]
        if (saved["extra"]["config"] != stamp or stamp["sft_updates"] != step
                or stamp["adapter_sha256"] != training.weights_sha256(bundle.trainable)
                or (saved["epoch"], saved["dataset_cursor"]) != _sft_position(
                    step, per_epoch, config["global_batch_size"])
                or optim[2].last_epoch != step or len(steps) != step
                or any(row["step"] != i for i, row in enumerate(steps, 1))):
            raise ValueError("SFT checkpoint provenance, step or cursor mismatch")
    return steps, saved["extra"]["elapsed_seconds"]


def train_g2a_sft(arm, *, output_dir, model=DEFAULT_MODEL, dataset_path=None, bundle=None,
                  train_blocks=TRAIN_BLOCKS, sft_rows=_SFT_ROWS, pref_pairs=None, alt_view_fraction=.10,
                  global_batch_size=_SFT_BATCH, epochs=1, lr=1e-4, warmup_steps=_SFT_WARMUP, max_grad_norm=1.,
                  design_b_weight=.25, beta_dpo=.1, precision="fp16", seed=0, micro_batch_size=1,
                  b0_report=None, rloo_updates=None, repair_mode="affine", prior_gpu_hours: float = 0.0,
                  stop_after_updates: int | None = None, resume_from: Path | None = None,
                  save_milestones: Sequence[int] = (), diagnostic_proof: bool = False,
                  allow_unpinned_model=False):
    """Train one continuous cosine schedule and optionally export intermediate states."""
    start = time.perf_counter()
    if (type(epochs) is not int or epochs not in (1, 2) or type(diagnostic_proof) is not bool
            or min(global_batch_size, micro_batch_size) < 1 or warmup_steps < 0
            or not 0 <= design_b_weight < math.inf or not 0 < beta_dpo < math.inf
            or any(type(n) is not int or n < 1 for n in save_milestones)
            or (stop_after_updates is not None and
                (type(stop_after_updates) is not int or stop_after_updates < 1))):
        raise ValueError("Invalid SFT schedule")
    with training.sync_errors():
        b0_report = _read_b0_report(b0_report)
        _check_prior_gpu_hours(None if diagnostic_proof else b0_report, None, prior_gpu_hours)
        if (diagnostic_proof and not allow_unpinned_model
                and (train_blocks != TRAIN_BLOCKS or global_batch_size != _SFT_BATCH)):
            raise ValueError("Diagnostic proof requires eight TRAIN blocks and global batch size 32")
        if b0_report is not None and (epochs, global_batch_size) != (b0_report.get("sft_epochs", 1), _SFT_BATCH):
            raise ValueError("SFT epochs or global batch size disagree with B0 qualification")
    bundle = _fresh(bundle, model, precision, seed, allow_unpinned_model)
    data, profile, b0_report = _dataset(
        arm, bundle.tokenizer, dataset_path, train_blocks, sft_rows, pref_pairs,
        alt_view_fraction, seed, repair_mode=repair_mode, b0_report=b0_report,
        updates=rloo_updates, allow_unpinned_model=allow_unpinned_model, prior_gpu_hours=prior_gpu_hours,
        diagnostic_proof=diagnostic_proof)
    with training.sync_errors():
        examples, pairs = _supervision(_grammar(bundle), data.sft_rows, data.preference_pairs)
        per_epoch = math.ceil(len(examples) / global_batch_size)
        updates = per_epoch * epochs
        if any(n > updates for n in save_milestones):
            raise ValueError("SFT milestone exceeds the schedule")
        stop = min(stop_after_updates or updates, updates)
        optim = training.make_optimizer(bundle, lr, updates, min(warmup_steps, updates), "cosine")
        config = dict(profile, arm=arm, protocol=PROTOCOL, renderer_version=RENDERER_VERSION,
                      repair_mode=repair_mode, stage=f"sft_{arm}", dataset_sha256=data.dataset_sha256,
                      preference_sha256=data.preference_sha256, sft_target_updates=updates,
                      sft_rows=len(examples), pref_pairs=len(pairs), beta_dpo=beta_dpo,
                      design_b_weight=design_b_weight, epochs=epochs, global_batch_size=global_batch_size,
                      micro_batch_size=micro_batch_size, seed=seed, lr=lr, warmup_steps=warmup_steps,
                      schedule="cosine", max_grad_norm=max_grad_norm, precision=str(bundle.dtype),
                      alternate_views=sum(r.is_alt_view for r in data.sft_rows))
        if diagnostic_proof:
            config["diagnostic_proof"] = True
    steps, elapsed = [], 0.
    if resume_from is not None:
        steps, elapsed = _resume_sft(resume_from, bundle, optim, config, per_epoch, stop)
    completed = len(steps)
    if b0_report is not None:
        with training.sync_errors():
            total_rows = len(examples) * epochs
            remaining_rows = max(0, min(stop * global_batch_size, total_rows) - completed * global_batch_size)
            pending_gpu_hours = 4 * (remaining_rows / b0_report["sft_rows_per_sec"]) / 3600
            _check_prior_gpu_hours(b0_report, profile["qualification_profile"], prior_gpu_hours,
                                   pending_gpu_hours=pending_gpu_hours)
            if diagnostic_proof:
                _check_prior_gpu_hours(None, None, prior_gpu_hours, pending_gpu_hours=pending_gpu_hours)

    def publish(step):
        partial = step < updates
        folder = Path(output_dir) / (f"step_sft_{step}" if partial else "step_0")
        epoch, cursor = _sft_position(step, per_epoch, global_batch_size)
        metadata = dict(config, sft_updates=step, design_b_pairs=sum(s["design_b_pairs"] for s in steps))
        seconds = elapsed + max(training.gather(time.perf_counter() - start))
        stamp = _publish(folder, bundle, optim, metadata, step=step, epoch=epoch, cursor=cursor,
                         steps=steps, partial_elapsed=seconds if partial else None)
        return stamp, seconds

    memory = {}
    batches = _sft_batches(examples, pairs, global_batch_size, epochs, seed)
    with training.monitor(bundle.device, memory):
        for step, (batch, prefs) in enumerate(batches, 1):
            if step <= completed:
                continue
            steps.append(_sft_step(bundle, optim, batch, prefs, step=step, warmup_steps=warmup_steps,
                                   micro_batch_size=micro_batch_size, max_grad_norm=max_grad_norm,
                                   design_b_weight=design_b_weight, beta_dpo=beta_dpo))
            if step == stop:
                break
            if step in save_milestones:
                rng = training.rng_state(bundle.device)
                publish(step)
                training.restore_rng(rng, bundle.device)
    partial = stop < updates
    stamp, seconds = publish(stop)
    report = dict(stamp, steps=steps, nvml_peak_gib=_global_peak(memory), elapsed_seconds=seconds)
    _write(Path(output_dir) / ("sft_partial_report.json" if partial else "sft_report.json"), report)
    return report


def world_returns(rewards):
    """Undiscounted remaining external utility, preserving the scorer's Fractions."""
    total, suffix = 0, []
    for reward in reversed(rewards):
        total += reward
        suffix.append(total)
    return tuple(reversed(suffix))


def leave_one_out_advantages(returns):
    if len(returns) < 2:
        raise ValueError("RLOO needs at least two siblings")
    totals = tuple(map(sum, zip(*returns, strict=True)))
    return tuple(tuple(value - (total - value) / (len(returns) - 1)
                       for total, value in zip(totals, sibling, strict=True))
                 for sibling in returns)


class _KLSuffix:
    """Carry detached sampled KL across every turn in a single trajectory."""

    def __init__(self):
        self.tail = 0.

    def push(self, actor, reference):
        if actor.shape != reference.shape or actor.ndim != 1 or not actor.numel():
            raise ValueError("Misaligned trajectory scores")
        result = _future(actor.detach() - reference.detach()) + self.tail
        self.tail = result[0]
        return result


def detached_kl_suffix(actor, reference, episodes=None, persistent=None):
    """Episode labels and mutation flags are optional annotations with no effect on credit."""
    if any(rows is not None and len(rows) != len(actor) for rows in (episodes, persistent)):
        raise ValueError("Misaligned trajectory annotations")
    suffix = _KLSuffix()
    result = [suffix.push(a, r) for a, r in zip(reversed(actor), reversed(reference), strict=True)]
    return result[::-1]


@dataclass(frozen=True)
class _Decision:
    t: int
    turn: G2aGeneratedTurn


def _replay_mismatches(world, session):
    """Independently replay paid primitives, comparing balances, versions and scores."""
    replay = NeutralPersistentEnv(world)
    errors = sum(replay.step(a) != reply for a, reply in session.journal)
    return errors + int(tuple(replay.scores) != session.world_scores)


def _live_turns(bundle, sessions, **options):
    """A chat-template overflow is local to one sibling. Never truncate its evidence."""
    prompts = [render_prompt(s) for s in sessions]
    try:
        return g2a_generate_batch(bundle, prompts, **options)
    except _PromptOverflow:
        # Batched encoding finishes before sampling, so RNG streams are still intact.
        valid = []
        for i, prompt in enumerate(prompts):
            try:
                encode_g2a_prompt(bundle.tokenizer, prompt)
            except _PromptOverflow:
                continue
            valid.append(i)
        result = [None] * len(prompts)
        if valid:
            if "generators" in options:
                options["generators"] = [options["generators"][i] for i in valid]
            turns = g2a_generate_batch(bundle, [prompts[i] for i in valid], **options)
            for i, turn in zip(valid, turns, strict=True):
                result[i] = turn
        return result


@dataclass(frozen=True)
class _Sibling:
    trajectory: list[_Decision]
    scores: tuple[EpisodeScore, ...]
    prompt_overflows: int
    sibling_leaks: int
    budget_version_mismatches: int
    repeat_stops: int
    truncations: int
    illegal_actions: int


def _rollout_shard(bundle, arm, sources, group_size, temperature, seed, *,
                   rank, size, max_new_tokens, repair_mode="affine"):
    """Stride over siblings and run all unfinished local sessions in one decode batch."""
    import torch

    def snapshot(root):
        return render_prompt(root), tuple(root.journal), root.persistent_fingerprint()

    roots, sessions, generators = {}, {}, {}
    for index in range(rank, len(sources) * group_size, size):
        i, j = divmod(index, group_size)
        if i not in roots:
            source = sources[i]
            prefix = isinstance(source, RlooPrefix)
            world = source.world if prefix else source
            _require_train(world)
            if prefix:
                root = source.restore(tokenizer=bundle.tokenizer)
            else:
                root = G2aNeuralSession(world, arm, bundle.tokenizer)
                root.open_episode()
            if root.arm != arm:
                raise ValueError("RLOO prefix arm mismatch")
            roots[i] = root, world, snapshot(root)
        sessions[i, j] = roots[i][0].clone()
        generators[i, j] = torch.Generator(device=bundle.device).manual_seed(seed + index)

    actors = [root for root, *_ in roots.values()] + list(sessions.values())
    for attr in ("env", "memory", "alternate", "journal"):
        objects = [getattr(s, attr) for s in actors if getattr(s, attr) is not None]
        if len({id(obj) for obj in objects}) != len(objects):
            raise ValueError("Cross-sibling session alias")
    trajectories = {key: [] for key in sessions}
    overflows = dict.fromkeys(sessions, 0)
    active = list(sessions)
    while active:
        turns = _live_turns(bundle, [sessions[k] for k in active],
                            generators=[generators[k] for k in active],
                            temperature=temperature, max_new_tokens=max_new_tokens)
        pending = []
        for key, turn in zip(active, turns, strict=True):
            session = sessions[key]
            if turn is None:
                session.apply_command('["A"]')
                overflows[key] += 1
            else:
                trajectories[key].append(_Decision(session.ep.t, turn))
                session.apply_command(turn.text if turn.stop_reason == "eos" else "")
            # Full worlds advance independently. A prefix samples only its open episode.
            if (session.ep is None and len(session.world_scores) < H
                    and not isinstance(sources[key[0]], RlooPrefix)):
                session.open_episode()
            if session.ep is not None:
                pending.append(key)
        active = pending

    teacher = ArmTeacher(arm, repair_mode=repair_mode)
    local = {}
    for (i, j), session in sessions.items():
        root, world, initial = roots[i]
        if isinstance(sources[i], RlooPrefix):
            while len(session.world_scores) < H:
                session.run_episode(teacher)
        if len(session.world_scores) != H:
            raise RuntimeError("Incomplete persistent world")
        local[i, j] = _Sibling(
            trajectories[i, j], session.world_scores, overflows[i, j],
            int(snapshot(root) != initial),
            _replay_mismatches(world, session), session.repeat_stops,
            session.truncations, session.illegal_actions)
    return local


def _align_group(source, siblings):
    """Use exact Task B suffixes at the original episode indices, including teacher tails."""
    prefix = isinstance(source, RlooPrefix)
    world = source.world if prefix else source
    returns = [world_returns([score.task_b for score in s.scores]) for s in siblings]
    advantages = leave_one_out_advantages(returns)
    work = [(s.trajectory, a) for s, a in zip(siblings, advantages, strict=True)]
    totals = [r[0] for r in returns]
    nonzero = sum(1 for row, a in work for d in row if a[d.t] != 0)
    scores = [score for s in siblings for score in s.scores]
    metrics = dict(
        group_kind="prefix" if prefix else "full_world", world_id=world.world_id, motif=world.motif,
        prefix_category=source.category if prefix else None, start_episode=source.t if prefix else 0,
        sibling_count=len(siblings), sampled_episodes=sum(len({d.t for d in row}) for row, _ in work),
        sampled_turns=sum(len(s.trajectory) for s in siblings),
        all_tied=nonzero == 0, nonzero_advantages=nonzero,
        return_spread=float(max(totals) - min(totals)),
        distinct_first_actions=len({s.trajectory[0].turn.text for s in siblings if s.trajectory}),
        mean_world_task_b=float(sum(s.task_b for s in scores) / len(siblings)),
        mean_world_task_a=float(sum(s.task_a for s in scores) / len(siblings)),
        mean_delivery=float(sum(s.delivery for s in scores) / len(scores)),
        prompt_overflows=sum(s.prompt_overflows for s in siblings),
        sibling_leaks=sum(s.sibling_leaks for s in siblings),
        budget_version_mismatches=sum(s.budget_version_mismatches for s in siblings),
        repeat_stops=sum(s.repeat_stops for s in siblings),
        truncations=sum(s.truncations for s in siblings),
        illegal_actions=sum(s.illegal_actions for s in siblings),
    )
    return metrics, work


def _rollout_group(bundle, arm, source, group_size, temperature, seed, *,
                   max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS, repair_mode="affine"):
    """Single-process reference for one complete group."""
    local = _rollout_shard(bundle, arm, [source], group_size, temperature, seed,
                           rank=0, size=1, max_new_tokens=max_new_tokens, repair_mode=repair_mode)
    return _align_group(source, list(local.values()))


@dataclass(frozen=True)
class _Replay:
    kl_sum: float
    loss: float
    selectable_gaps: list[float]
    forced_gaps: list[float]


def _replay_backward(bundle, trajectory, advantages, scaler, *, weight, temperature,
                     kl_coef, length_norm, replay_micro_batch_size):
    import torch

    if not trajectory:
        return _Replay(0., 0., [], [])
    suffix = _KLSuffix()
    grammar = _grammar(bundle)
    head = bundle.base_model.get_output_embeddings()
    vocab_size = getattr(head, "out_features", len(grammar.pieces))
    selectable = []
    ratios, gaps, losses = [], [], []
    reverse = trajectory[::-1]
    for i in range(0, len(reverse), replay_micro_batch_size):
        _check_deadline()
        batch = reverse[i:i+replay_micro_batch_size]
        pairs = [(d.turn.prefix_ids, d.turn.actor_ids) for d in batch]
        reference = g2a_score_batch(bundle, pairs, temperature=temperature, reference=True,
                                    syntax_only=True)
        policy = g2a_score_batch(bundle, pairs, temperature=temperature, syntax_only=True)
        terms = []
        for d, actor, ref in zip(batch, policy, reference, strict=True):
            if len(d.turn.sampled_logprobs) != len(actor):
                raise ValueError("Missing token-level sampling logprobs")
            future = suffix.push(actor, ref)
            terms.append(((kl_coef * future - float(advantages[d.t])) * actor).sum())
            ratios.append(actor.detach() - ref)
            gaps.append((actor.detach() - actor.new_tensor(d.turn.sampled_logprobs)).abs())
            # The same cached support as step_mask, including any configured stop IDs.
            for state, _ in _actor_cursors(grammar, d.turn.actor_ids):
                selectable.append(sum(0 <= i < vocab_size for i in grammar._allowed(state)) > 1)
        loss = torch.stack(terms).sum() / length_norm
        scaler.scale(weight * loss).backward()
        losses.append(loss.detach())
    gaps = torch.cat(gaps).tolist()
    result = _Replay(float(torch.cat(ratios).sum()), float(torch.stack(losses).sum()), [], [])
    if not (math.isfinite(result.kl_sum) and math.isfinite(result.loss)
            and all(map(math.isfinite, gaps))):
        raise FloatingPointError("Non-finite RLOO scores")
    for gap, has_choice in zip(gaps, selectable, strict=True):
        (result.selectable_gaps if has_choice else result.forced_gaps).append(gap)
    return result


def _replay_quantiles(gaps):
    """Exact nearest ranks over individual tokens, as in Option A's group audit."""
    values = sorted(gaps)
    return {f"{name}_abs_sampling_replay_logprob_diff":
            values[(q * len(values) - 1) // 100] if values else None
            for name, q in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}


def _replay_metrics(rows):
    selectable, forced = [], []
    for row in rows:
        selectable.extend(row.selectable_gaps)
        forced.extend(row.forced_gaps)
    return dict(tokens=len(selectable) + len(forced), selectable_tokens=len(selectable),
                forced_tokens=len(forced), **_replay_quantiles(selectable + forced),
                **{f"selectable_{k}": v for k, v in _replay_quantiles(selectable).items()},
                **{f"forced_{k}": v for k, v in _replay_quantiles(forced).items()})


class _ReplayMismatch(FloatingPointError):
    def __init__(self, stats):
        self.stats = stats
        super().__init__(f"Sampling vs replay logprob mismatch {stats}")


def _replay_limit(bundle):
    import torch

    return REPLAY_FP32_TOLERANCE if bundle.dtype == torch.float32 else REPLAY_MAX_TOLERANCE


def _rloo_step(bundle, arm, optim, sources, anchors, *, step, seed, group_size=4,
               temperature=.8, kl_coef=.01, length_norm=384, sft_anchor_weight=.05,
               max_grad_norm=1., replay_micro_batch_size=1, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
               repair_mode="affine"):
    """Sample and replay the same strided sibling partition on every update."""
    import torch

    size, rank = training.world_size(), training.rank()
    count = len(sources) * group_size
    with training.sync_errors(), bundle.no_sync():
        local = _rollout_shard(bundle, arm, sources, group_size, temperature,
                               seed + (step - 1) * count, rank=rank, size=size,
                               max_new_tokens=max_new_tokens, repair_mode=repair_mode)
    shards = training.gather(local)
    samples = {key: row for shard in shards for key, row in shard.items()}
    if len(samples) != count or sum(map(len, shards)) != count:
        raise RuntimeError("Missing or duplicate RLOO sibling")
    if any(s.sibling_leaks or s.budget_version_mismatches for s in samples.values()):
        raise RuntimeError("Sibling isolation or primitive replay mismatch")
    groups = [_align_group(source, [samples[i, j] for j in range(group_size)])
              for i, source in enumerate(sources)]

    def backward(scaler):
        replays = {}
        for i, j in local:
            trajectory, adv = groups[i][1][j]
            replays[i, j] = _replay_backward(
                bundle, trajectory, adv, scaler, weight=size / count, temperature=temperature,
                kl_coef=kl_coef, length_norm=length_norm, replay_micro_batch_size=replay_micro_batch_size)
        anchor = _ce_backward(bundle, scaler, anchors, 1, sft_anchor_weight) if sft_anchor_weight else 0.
        return replays, float(anchor)

    def reconcile(shards):
        records = {key: row for shard, _ in shards for key, row in shard.items()}
        drift = _replay_metrics(records.values())
        if not _replay_ok(drift, fp32=bundle.dtype == torch.float32):
            optim[0].zero_grad(set_to_none=True)
            raise _ReplayMismatch(drift)
        return records, math.fsum(x for _, x in shards) / size, drift

    (records, anchor_loss, drift), stats = _update(
        bundle, optim, backward, max_grad_norm, reconcile=reconcile)
    metrics = []
    for i, (group, _) in enumerate(groups):
        rows = [records[i, j] for j in range(group_size)]
        replay = _replay_metrics(rows)
        metrics.append(dict(group, step=step, group_index=i, **replay,
                            sampled_kl=math.fsum(row.kl_sum for row in rows) / max(replay["tokens"], 1),
                            policy_loss=math.fsum(row.loss for row in rows) / group_size))
    averages = {k: math.fsum(m[k] for m in metrics) / len(groups)
                for k in ("mean_world_task_b", "mean_world_task_a", "mean_delivery", "policy_loss")}
    full = sum(m["group_kind"] == "full_world" for m in metrics)
    for kind in ("full_world", "prefix"):
        values = [m["mean_world_task_b"] for m in metrics if m["group_kind"] == kind]
        averages[f"{kind}_mean_task_b"] = math.fsum(values) / len(values) if values else None
    return dict(stats, **averages, **drift, step=step, full_world_groups=full,
                prefix_groups=len(groups) - full,
                anchor_loss=anchor_loss, loss=averages["policy_loss"] + anchor_loss,
                sampled_kl=math.fsum(row.kl_sum for row in records.values()) / drift["tokens"],
                sampled_episodes=sum(m["sampled_episodes"] for m in metrics)), metrics


def _anchors(data, worlds, grammar, seed, *, count=64):
    """Interleave repair families, rotating subtypes and distinct paid prompts within each."""
    from .benchmark import OR, _or_assignment

    clamps, or_assignments = {}, {}
    for w in worlds:
        if w.episodes[0].clamp is not None:
            clamps[w.world_id] = str(w.episodes[0].clamp)
        if w.motif == OR:
            or_assignments[w.world_id] = w.shift_at, _or_assignment(w)
    pools = dict(lift={}, or_decision={}, d3={}, second_shock={}, recovery={})
    for row in data.sft_rows:
        cmd = json.loads(row.action_text)
        verb = cmd[0]
        if row.bank == "C":
            family, kind = "recovery", row.corruption
        elif row.world_id in or_assignments:
            shift_at, kind = or_assignments[row.world_id]
            expected = ("L", "P", "S") if kind == "keep_0" else ("R",)
            if row.t != shift_at or verb not in expected:
                continue
            # A batched read ends in multiple V records. Exclude both later
            # rebinds and the submit after a keep repair on the same episode.
            evidence = row.prompt_text.partition("\nE ")[2].partition("\n")[0]
            if " R" in evidence or not evidence.rsplit(" ", 1)[-1].startswith("V"):
                continue
            family = "or_decision"
        elif row.t == 0 and row.world_id in clamps and (
                verb in ("L", "A") or (verb == "O" and cmd[2] != clamps[row.world_id])):
            family, kind = "d3", verb
        elif row.category == "second_shock" and verb in ("P", "L"):
            family, kind = "second_shock", verb
        elif verb == "L":
            family, kind = "lift", verb
        else:
            continue
        pools[family].setdefault(kind, {})[row.prompt_text] = row

    rng = Random(seed)
    streams = []
    for pool in pools.values():
        if not pool:  # Small CPU fixtures can lack entire families.
            continue
        subtypes = []
        # Lexical OR order cycles keep_0, rebind_0, rebind_1 for either update budget.
        for kind in sorted(pool, key=lambda k: (k not in ("lift_write", "redundant_rebind"), k)):
            rows = list(pool[kind].values())
            rng.shuffle(rows)
            subtypes.append(cycle(rows))
        streams.append(cycle(subtypes))
    if not streams:
        raise ValueError("Missing critical TRAIN anchor decisions")
    rows = []
    for _, family in zip(range(count), cycle(streams)):
        subtype = next(family)
        rows.append(next(subtype))
    return _supervision(grammar, rows, ())[0]


def _sources(arm, worlds, train_blocks, tokenizer, seed, *, updates, groups_per_update, repair_mode):
    """Use the same world strata for every arm and restore arm-native paid prefixes."""
    # Short CPU smoke runs take a prefix of the scaled schedule.
    count = 8 if updates <= 8 else 16
    schedule = stratified_rloo_world_schedule(worlds, count, seed=seed)
    bank = build_rloo_prefix_bank(arm, train_blocks=train_blocks, seed=seed, tokenizer=tokenizer,
                                  repair_mode=repair_mode) if groups_per_update > 1 else ()
    prefixes = stratified_rloo_prefix_schedule(bank, updates * (groups_per_update - 1), seed=seed)
    return schedule, prefixes


def train_g2a_rloo(arm, *, output_dir, sft_adapter=None, model=DEFAULT_MODEL, dataset_path=None,
                   bundle=None, train_blocks=TRAIN_BLOCKS, sft_rows=_SFT_ROWS, pref_pairs=None,
                   alt_view_fraction=.10, repair_mode="affine",
                   updates=None, groups_per_update=4, group_size=4, lr=5e-6, kl_coef=.01,
                   length_norm=384, sft_anchor_weight=.05, temperature=.8, max_grad_norm=1.,
                   precision="fp16", seed=0, replay_micro_batch_size=1, b0_report=None, prior_gpu_hours: float = 0.0,
                   rloo_updates=None, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
                   allow_unpinned_model=False):
    """Optimize episode-aligned world returns against an immutable arm-specific SFT."""
    started = time.perf_counter()
    if updates is not None and rloo_updates is not None and updates != rloo_updates:
        raise ValueError("Conflicting RLOO update budgets")
    if rloo_updates is not None:
        updates = rloo_updates
    if (min(groups_per_update, replay_micro_batch_size) < 1 or group_size < 2
            or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_GEN_TOKENS
            or not 0 < length_norm < math.inf or not 0 <= kl_coef < math.inf
            or not 0 <= sft_anchor_weight < math.inf):
        raise ValueError("Invalid RLOO configuration")
    if b0_report is not None and (groups_per_update, group_size) != (4, 4):
        raise ValueError("B0 budgets four RLOO groups of four siblings per update")
    with training.sync_errors():
        b0_report = _read_b0_report(b0_report)
        _check_prior_gpu_hours(b0_report, None, prior_gpu_hours)
    output_dir = Path(output_dir)
    sft_adapter = Path(sft_adapter or output_dir / "step_0")
    bundle = _backbone(bundle, model, precision, seed, allow_unpinned_model)
    with training.sync_errors():
        sft = load_g2a_adapter(bundle, sft_adapter, arm=arm, mode="rloo_init",
                               allow_unpinned_model=allow_unpinned_model)
        if sft["repair_mode"] != repair_mode:
            raise ValueError("RLOO repair_mode must match the SFT checkpoint")
        bundle.model.train()
    if any(stamp != sft for stamp in training.gather(sft)):
        raise ValueError("Ranks loaded different SFT adapters")
    if updates is None and b0_report is None:
        updates = sft["target_rloo_updates"]
    data, profile, b0_report = _dataset(
        arm, bundle.tokenizer, dataset_path, train_blocks, sft_rows, pref_pairs,
        alt_view_fraction, seed, repair_mode=repair_mode, b0_report=b0_report, updates=updates,
        allow_unpinned_model=allow_unpinned_model, prior_gpu_hours=prior_gpu_hours)
    updates = profile["target_rloo_updates"]
    step_zero = output_dir / "step_0"
    reuse_sft = step_zero.resolve() == bundle.adapter_path.parent.resolve()
    with training.sync_errors():
        if b0_report is not None:
            if sft["epochs"] != b0_report.get("sft_epochs", 1):
                raise ValueError("SFT epochs disagree with B0 qualification")
            pending_gpu_hours = 4 * (updates * 44 / b0_report["sampled_episodes_per_sec"]) / 3600
            _check_prior_gpu_hours(b0_report, profile["qualification_profile"], prior_gpu_hours,
                                   pending_gpu_hours=pending_gpu_hours)
        if (sft["dataset_sha256"] != data.dataset_sha256
                or sft["preference_sha256"] != data.preference_sha256):
            raise ValueError("RLOO requires the SFT arm's original TRAIN bank")
        if reuse_sft and any(sft[key] != value for key, value in profile.items()):
            raise ValueError("Existing step_0 has a different RLOO profile. Use a separate output "
                             "directory with --sft-adapter to export a matching step_0.")
        population = train_worlds(train_blocks)
        worlds, prefixes = _sources(arm, population, train_blocks, bundle.tokenizer, seed,
                                    updates=updates, groups_per_update=groups_per_update, repair_mode=repair_mode)
        anchors = (_anchors(data, population, _grammar(bundle), seed, count=updates * groups_per_update)
                   if sft_anchor_weight else [])
        optim = training.make_optimizer(bundle, lr, updates)
    if not reuse_sft:
        _copy_sft_checkpoint(bundle.adapter_path, step_zero, sft, profile)
    config = dict(sft, **profile, stage=f"rloo_{arm}", sft_adapter_sha256=sft["adapter_sha256"],
                  updates=updates, groups_per_update=groups_per_update, group_size=group_size,
                  kl_coef=kl_coef, lr=lr, length_norm=length_norm, temperature=temperature,
                  max_new_tokens=max_new_tokens,
                  max_grad_norm=max_grad_norm, sft_anchor_weight=sft_anchor_weight, seed=seed,
                  warmup_steps=0, precision=str(bundle.dtype))
    steps, groups, memory = [], [], {}
    with training.monitor(bundle.device, memory):
        for index in range(updates):
            start = index * (groups_per_update - 1)
            sources = [worlds[index % len(worlds)], *prefixes[start:start + groups_per_update - 1]]
            batch = anchors[index * groups_per_update:(index + 1) * groups_per_update]
            step = index + 1
            stats, logs = _rloo_step(
                bundle, arm, optim, sources, batch, step=step, seed=seed, group_size=group_size,
                kl_coef=kl_coef, length_norm=length_norm, sft_anchor_weight=sft_anchor_weight,
                temperature=temperature, max_grad_norm=max_grad_norm,
                replay_micro_batch_size=replay_micro_batch_size, max_new_tokens=max_new_tokens,
                repair_mode=repair_mode)
            stats["nvml_peak_gib"] = _global_peak(memory)
            steps.append(stats)
            groups.extend(logs)
            _write(output_dir / "rloo_groups.json", groups)
            if step in (updates // 2, updates):
                stamp = _publish(output_dir / f"step_{step}", bundle, optim,
                                 dict(config, rloo_updates=step), step=step,
                                 epoch=0, cursor=len(groups), steps=steps)
    full = sum(s["full_world_groups"] for s in steps)
    report = dict(stamp, steps=steps, groups=groups, full_world_groups=full,
                  prefix_groups=len(groups) - full, nvml_peak_gib=_global_peak(memory),
                  elapsed_seconds=max(training.gather(time.perf_counter() - started)),
                  full_world_mean_task_b=math.fsum(s["full_world_mean_task_b"] for s in steps) / updates,
                  prefix_mean_task_b=(math.fsum(s["prefix_mean_task_b"] for s in steps) / updates
                                      if groups_per_update > 1 else None),
                  forced_max_abs_sampling_replay_logprob_diff=max(
                      (s["forced_max_abs_sampling_replay_logprob_diff"] for s in steps
                       if s["forced_tokens"]), default=None),
                  selectable_max_abs_sampling_replay_logprob_diff=max(
                      (s["selectable_max_abs_sampling_replay_logprob_diff"] for s in steps
                       if s["selectable_tokens"]), default=None),
                  max_abs_sampling_replay_logprob_diff=max(
                      s["max_abs_sampling_replay_logprob_diff"] for s in steps))
    _write(output_dir / "rloo_report.json", report)
    return report


def _bank_path(directory, arm, repair_mode="affine"):
    for name in (f"g2a_train_{arm}_{repair_mode}.json", f"g2a_train_{arm}.json",
                 f"{arm}.jsonl", f"{arm}.json", f"g2a_train_{arm}.jsonl"):
        path = Path(directory) / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing {PROTOCOL} dataset for {arm} ({repair_mode}) in {directory}")


def _audit_teachers(data, grammar):
    """Check actual chat lengths and token support, including both preference branches."""
    rejected = overflow = truncated = maximum = actions = conflicts = 0
    seen, checked = {}, {}
    for row in (*data.sft_rows, *data.preference_pairs):
        _check_deadline()
        if hasattr(row, "action_text"):
            labels = (row.action_text,)
            rejected += int(not row.exec_valid or not row.syntax_valid)
            truncated += int(row.truncated)
        else:
            labels = (row.chosen, row.rejected)
            rejected += int(row.chosen == row.rejected)
        conflicts += int(seen.setdefault(row.prompt_text, labels[0]) != labels[0])
        try:
            _, prefix = encode_g2a_prompt(grammar.tokenizer, row.prompt_text)
            maximum = max(maximum, len(prefix))
        except ValueError:
            overflow += 1
        for text in labels:
            actions += 1
            if text not in checked:
                valid = grammar.accepts(text) and bool(grammar.stop_ids)
                too_long = len(_encode(grammar.tokenizer, text)) + 1 > MAX_GEN_TOKENS
                if valid and not too_long:
                    _, tokens = _label(grammar, (), text)
                    valid = all(tokens[i] in grammar._allowed(state)
                                for state, i in _actor_cursors(grammar, tokens))
                checked[text] = valid, too_long
            valid, too_long = checked[text]
            rejected += int(not valid)
            truncated += int(too_long)
    return dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, repair_mode=data.repair_mode,
                teacher_actions=actions, teacher_rejected=rejected, prompt_overflows=overflow,
                examples=actions, syntax_accepted=actions - rejected, prefix_conflicts=conflicts,
                teacher_exclusions=rejected, truncations=truncated,
                teacher_truncations=truncated, max_prompt_tokens=maximum, sft_rows=len(data.sft_rows),
                pref_pairs=len(data.preference_pairs), dataset_sha256=data.dataset_sha256,
                preference_sha256=data.preference_sha256)


def _isolation_audit(world, arm, tokenizer, repair_mode="affine"):
    """Force a successful write and rebind even if every sampled command abstains."""
    root = G2aNeuralSession(world, arm, tokenizer)
    ep = root.open_episode()

    def act(session, *args):
        result = session.apply_command(json.dumps(args, separators=(",", ":")))
        if not result.exec_valid or result.truncated:
            raise RuntimeError(f"Isolation probe failed: {result.error}")
        return session.reply.value

    monitor = next(n for n in world.nodes if len(n.support_clauses) == 2)
    key = int(monitor.node_id[1:])
    sensor = next(n for n in ep.nodes if n.node_id == ep.probes[0].node_id)
    node = int(sensor.node_id[1:])
    act(root, "I", key)
    old = act(root, "V", key).active_clause_idx
    original = render_prompt(root), tuple(root.journal)
    mutated, *others = [root.clone() for _ in range(4)]
    act(mutated, "O", node, str(ep.probes[0].query))
    act(mutated, "R", key, 1 - old)
    if repair_mode == "ast":
        act(mutated, "L", node, ["+", ["*", str(sensor.scale), "x"], str(sensor.offset)])
    else:
        act(mutated, "P", node, str(sensor.scale * ep.query + sensor.offset))
    act(mutated, "S")
    mutated.open_episode()
    leaks = int(act(mutated, "V", node).version != 1)
    leaks += int(act(mutated, "V", key).active_clause_idx != 1 - old)
    for s in [root, *others]:
        leaks += int((render_prompt(s), tuple(s.journal)) != original or bool(s.world_scores))
        leaks += int(act(s, "V", node).version != 0)
        leaks += int(act(s, "V", key).active_clause_idx != old)
        act(s, "S")
        leaks += int(s.open_episode().t != 1)
    return leaks, sum(_replay_mismatches(world, s) for s in (root, mutated, *others))


def _timed(bundle, fn):
    import torch

    def sync():
        if bundle.device.type == "cuda":
            torch.cuda.synchronize(bundle.device)

    with training.sync_errors():
        sync()
    training.barrier()
    start = time.perf_counter()
    result = fn()
    with training.sync_errors():
        sync()
        _check_deadline()
    seconds = max(training.gather(time.perf_counter() - start))
    return result, seconds


def _overflow_probe(bundle, optim):
    """Inject on just one rank after reduction to test the global skip decision."""
    import torch

    optimizer, scaler, scheduler = optim
    with training.sync_errors(), bundle.no_sync():
        before = training.weights_sha256(bundle.trainable)
        scale, epoch = scaler.get_scale(), scheduler.last_epoch
        p = next(iter(bundle.trainable.values()))
        scaler.scale(p.reshape(-1)[0] * 0.).backward()
        if training.rank() == 0:
            p.grad.reshape(-1)[0] = torch.inf
    success, _ = training.optimizer_step(*optim)
    with training.sync_errors():
        ok = (not success and scaler.is_enabled() and not optimizer.state
              and scheduler.last_epoch == epoch and scaler.get_scale() == scale * scaler.get_backoff_factor()
              and training.weights_sha256(bundle.trainable) == before)
    return all(training.gather(ok))


def _canary_rows(rows, batch_size, updates):
    """Reserve commissioning, both later repairs and recovery in each timed batch."""
    reserved = [[] for _ in range(updates)]
    counts = dict.fromkeys(("A", "B_L", "B_P", "C"), 0)
    rest = []
    for row in rows:
        kind = "B_" + json.loads(row.action_text)[0] if row.bank == "B" else row.bank
        if kind in counts and counts[kind] < updates:
            reserved[counts[kind]].append(row)
            counts[kind] += 1
        else:
            rest.append(row)
    Random(0).shuffle(rest)
    result = []
    offset = 0
    for batch in reserved:
        result.extend(batch)
        width = batch_size - len(batch)
        result.extend(rest[offset:offset + width])
        offset += width
    return result


def _canary_sft(bundle, data, path, micro_batch_size, *, sft_epochs=1):
    import torch

    batch_size, updates = _SFT_BATCH, 8
    with training.sync_errors():
        rows = _canary_rows(data.sft_rows, batch_size, updates)
        examples, prefs = _supervision(_grammar(bundle), rows, data.preference_pairs[:_PAIRS_PER_UPDATE * updates])
        optim = training.make_optimizer(bundle, 1e-4, sft_epochs * _SFT_ROWS // batch_size, 4)
        if not optim[1].is_enabled() and bundle.device.type == "cpu":
            # Exercise real scaling and backoff with CPU test doubles.
            optim = optim[0], torch.amp.GradScaler("cpu", init_scale=1024.), optim[2]
    skipped = _overflow_probe(bundle, optim)

    def update(step):
        # Only miniature CPU banks wrap. The live bank supplies 256 distinct row indices.
        def batch(items, width):
            return [items[i % len(items)] for i in range((step - 1) * width, step * width)]

        return _sft_step(bundle, optim, batch(examples, batch_size),
                         batch(prefs, _PAIRS_PER_UPDATE) if prefs else (),
                         step=step, micro_batch_size=micro_batch_size)

    first, seconds = _timed(bundle, lambda: update(1))
    stage = f"sft_{data.arm}"
    digest = data.dataset_sha256
    training.save_checkpoint(path, bundle, *optim, manifest_digest=digest, stage=stage,
                             global_step=1, epoch=0, dataset_cursor=batch_size)

    def state():
        with training.sync_errors():
            optimizer, scaler, scheduler = optim
            restart = dict(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                           scheduler=scheduler.state_dict(), rng=training.rng_state(bundle.device),
                           epoch=0, global_step=scheduler.last_epoch,
                           dataset_cursor=batch_size * scheduler.last_epoch, dual_multipliers=None, extra=None)
            return training.weights_sha256(bundle.trainable), training._restart_sha256(restart)

    before = state()
    control = update(2)
    uninterrupted = state()
    saved = training.load_checkpoint(path, bundle, *optim, manifest_digest=digest, expected_stage=stage)
    restored = state() == before and saved["global_step"] == 1 and saved["dataset_cursor"] == batch_size
    resumed = update(2)
    parity = (state() == uninterrupted and restored and control == resumed
              and before[0] != uninterrupted[0])
    parity = all(training.gather(parity))
    timed = first
    for step in range(3, updates + 1):
        if timed["overflow_skips"]:
            # Never price a retry or the checkpoint control in the throughput projection.
            timed, seconds = _timed(bundle, lambda: update(step))
        else:
            update(step)
    if timed["overflow_skips"]:
        raise FloatingPointError("No clean SFT update for the B0 throughput measurement")
    return dict(sft_seconds=seconds, sft_rows_per_sec=batch_size / seconds,
                sft_updates=updates, sft_rows=updates * batch_size, sft_timed_rows=batch_size,
                sft_timed_step=timed["step"], sft_first_overflow_skips=first["overflow_skips"],
                sft_grad_norm=first["grad_norm"], sft_scale=first["scale"],
                overflow_recovery=skipped and 0 < first["grad_norm"] < math.inf,
                checkpoint_parity=parity)


def _greedy_batch(bundle, arm, worlds, *, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS):
    sessions = [G2aNeuralSession(world, arm, bundle.tokenizer) for world in worlds]
    overflows = 0
    for session in sessions:
        session.open_episode()
    active = sessions
    while active:
        turns = _live_turns(bundle, active, greedy=True, return_logprobs=False,
                            max_new_tokens=max_new_tokens)
        for session, turn in zip(active, turns, strict=True):
            if turn is None:
                session.apply_command('["A"]')
                overflows += 1
            else:
                session.apply_command(turn.text if turn.stop_reason == "eos" else "")
            # Match live DEV evaluation. Shorter episodes continue on the next turn.
            if session.ep is None and len(session.world_scores) < H:
                session.open_episode()
        active = [s for s in active if s.ep is not None]
    return (sum(len(s.world_scores) for s in sessions), overflows,
            sum(_replay_mismatches(w, s) for w, s in zip(worlds, sessions, strict=True)))


def _project(report):
    """Price the complete Run 2 workload at measured aggregate four-rank rates."""
    epochs = report.get("sft_epochs", 1)
    report.update(project_run2_gpu_hours(
        report["b0_projection_elapsed_seconds"], report["sft_rows_per_sec"],
        report["sampled_episodes_per_sec"], report["eval_episodes_per_sec"],
        prior_gpu_hours=report["prior_gpu_hours"], sft_epochs=epochs,
        gpu_hour_cap=report.get("gpu_hour_cap", GPU_HOUR_CAP)))
    arms = len(NEURAL_ARMS)
    cell = 128 * H
    controls = dict.fromkeys(("episode_reset", "scope_blind", "blanket_invalidation"), cell)
    # Production samples one full world and three prefixes, each with four siblings.
    episodes = {name: arms * n * (H + 3) * 4 for n, name in _PROFILES.items()}
    report["production_workload"] = dict(
        arms=arms, b0_canaries=report["b0_canaries_budget"],
        sft_updates_per_arm=epochs * _SFT_ROWS // _SFT_BATCH, sft_rows=report["sft_rows_budget"],
        sampled_episodes=episodes, primary_eval_episodes=arms * cell,
        crossover_eval_episodes=2 * cell, internalization_eval_episodes=2 * cell,
        control_episodes=controls, eval_episodes=report["eval_episodes_budget"],
        diag_episodes=report["diag_episodes_budget"], attribution_episodes=report["attribution_episodes_budget"])
    for name in episodes:
        report[f"projected_wall_hours_{name}"] = report[f"projected_gpu_hours_{name}"] / 4


def _stage_hours(report, profile):
    """Break down the selected projection in equivalent four-GPU wall hours."""
    work = report["production_workload"]
    eval_rate = report["eval_episodes_per_sec"]
    return dict(prior=report["prior_gpu_hours"] / 4,
                b0=work["b0_canaries"] * report["b0_projection_elapsed_seconds"] / 3600,
                sft=work["sft_rows"] / report["sft_rows_per_sec"] / 3600,
                rloo=work["sampled_episodes"][profile] / report["sampled_episodes_per_sec"] / 3600,
                train_diag=work["diag_episodes"] / eval_rate / 3600,
                primary_eval=work["primary_eval_episodes"] / eval_rate / 3600,
                crossover_eval=work["crossover_eval_episodes"] / eval_rate / 3600,
                internalization=work["internalization_eval_episodes"] / eval_rate / 3600,
                controls=sum(work["control_episodes"].values()) / eval_rate / 3600)


def _qualification_profile(report, *, target_rloo_updates=None):
    profiles = (_PROFILES[target_rloo_updates],) if target_rloo_updates is not None else ("full_16u", "scaled_8u")
    for profile in profiles:
        if validate_b0_report({**report, "B0_CANARY_PASS": True, "qualification_profile": profile}):
            report["projected_4gpu_hours"] = report[f"projected_gpu_hours_{profile}"] / 4
            return profile
    report["projected_4gpu_hours"] = None
    return "failed"


def _canary_workload(worlds, prefixes, rows):
    # Every rank samples both full worlds and both paid prefixes.
    sources = [
        next(w for w in worlds if w.motif == "reconvergent_shift"),
        next(w for w in worlds if w.motif == "or_preservation"),
        next(p for p in prefixes if p.category == "second_shock" and p.world.anti_transfer),
        next(p for p in prefixes if p.category == "commissioning"
             and p.world.motif == "stationary_negative_control"),
    ]
    diag = train_diag_worlds()

    def select(motif, count, localized=None):
        pool = [w for w in diag if w.motif == motif]
        if localized is not None:
            pool = [w for w in pool if w.anti_transfer
                    and bool(w.episodes[w.reversal_at].exceptions) == localized]
        return pool[:count]

    # Striding these strata across four cards gives each card the same mix.
    evaluation = [
        *select("reconvergent_shift", 8), *select("or_preservation", 8),
        *select("amortized_lift_vs_patch", 4, localized=True),
        *select("amortized_lift_vs_patch", 4, localized=False),
        *select("stationary_negative_control", 4), *select("dependency_swapped_twins", 4),
    ]
    ids = {w.world_id for w in evaluation}
    if len(ids) != 32 or not ids.isdisjoint(w.world_id for w in worlds):
        raise ValueError("Expected 32 distinct held-out TRAIN diagnostic worlds")
    return sources, evaluation, _canary_rows(rows, batch_size=4, updates=1)


def _canary_checks(report, bundle, arm, directory, output_dir, train_blocks, seed,
                   micro_batch_size, eval_batch_size, replay_micro_batch_size, allow_unpinned_model,
                   repair_mode="affine"):
    import torch

    checks = report["checks"]
    max_new_tokens = report["max_new_tokens"]
    with training.sync_errors():
        grammar = _grammar(bundle)
        rank_i, wsize = training.rank(), training.world_size()
        local_audits = {}
        data = None
        for idx in range(rank_i, len(NEURAL_ARMS), wsize):
            name = NEURAL_ARMS[idx]
            bank = load_g2a_dataset(_bank_path(directory, name, repair_mode), repair_mode=repair_mode)
            _check_bank(bank, name, bundle.tokenizer, train_blocks, allow_unpinned_model, repair_mode)
            local_audits[name] = _audit_teachers(bank, grammar)
            if not allow_unpinned_model:
                rebuilt = build_g2a_training_datasets(
                    name, train_blocks=train_blocks, sft_rows=_SFT_ROWS, pref_pairs=_PREF_PAIRS,
                    alt_view_fraction=.10, seed=seed, tokenizer=bundle.tokenizer, repair_mode=repair_mode)
                if (rebuilt.dataset_sha256 != bank.dataset_sha256
                        or rebuilt.preference_sha256 != bank.preference_sha256):
                    raise ValueError(f"Loaded TRAIN bank for {name} does not match deterministic regeneration")
            if name == arm:
                data = bank
        if data is None:
            data = load_g2a_dataset(_bank_path(directory, arm, repair_mode), repair_mode=repair_mode)
            _check_bank(data, arm, bundle.tokenizer, train_blocks, allow_unpinned_model, repair_mode)
    gathered_audits = training.gather(local_audits)
    with training.sync_errors():
        audits = {name: row for part in gathered_audits for name, row in part.items()}
        if set(audits) != set(NEURAL_ARMS):
            raise ValueError("Missing arm audit across B0 ranks")
        report["datasets"] = audits
        for key in ("dataset_sha256", "preference_sha256"):
            report[key] = {name: row[key] for name, row in audits.items()}
        for key in ("teacher_actions", "teacher_rejected", "prompt_overflows", "teacher_truncations"):
            report[key] = sum(row[key] for row in audits.values())
        checks["teacher_inclusion"] = (report["teacher_rejected"] == 0
                                       and all(row["teacher_actions"] and not row["prefix_conflicts"]
                                               for row in audits.values()))
        checks["prompt_budget"] = report["prompt_overflows"] == report["teacher_truncations"] == 0
        checks["full_datasets"] = all(
            row["sft_rows"] == _SFT_ROWS and row["pref_pairs"] == _PREF_PAIRS
            and row["teacher_actions"] == _SFT_ROWS + 2 * _PREF_PAIRS and row["repair_mode"] == repair_mode
            for row in audits.values())
        worlds = train_worlds(train_blocks)
        probe = next(w for w in worlds if w.motif == "or_preservation")
        isolated = [_isolation_audit(probe, name, bundle.tokenizer, repair_mode) for name in NEURAL_ARMS]
    probes = training.gather(tuple(map(sum, zip(*isolated))))
    report["sibling_leaks"], report["budget_version_mismatches"] = map(sum, zip(*probes))
    checks["sibling_isolation"] = report["sibling_leaks"] == 0
    checks["budget_version_replay"] = report["budget_version_mismatches"] == 0
    if any(other != audits for other in training.gather(audits)):
        raise ValueError("B0 TRAIN bank or tokenizer differs across workers")
    if not all(checks[key] for key in ("teacher_inclusion", "prompt_budget", "sibling_isolation",
                                       "budget_version_replay")):
        return
    sft = _canary_sft(bundle, data, output_dir / "b0_sft_checkpoint.pt", micro_batch_size,
                      sft_epochs=report["sft_epochs"])
    report.update(sft)
    checks.update(overflow_recovery=sft["overflow_recovery"], checkpoint_parity=sft["checkpoint_parity"])
    with training.sync_errors():
        _set_reference(bundle)
        optim = training.make_optimizer(bundle, 5e-6, 16)
        prefixes = build_rloo_prefix_bank(arm, train_blocks=1, seed=seed, tokenizer=bundle.tokenizer,
                                          repair_mode=repair_mode)
        sources, evaluation, rows = _canary_workload(worlds, prefixes, data.sft_rows)
        anchors = _supervision(grammar, rows, ())[0]
        report.update(eval_worlds={w.world_id: w.motif for w in evaluation},
                      eval_batch_size=eval_batch_size, train_diag_block=TRAIN_DIAG_BLOCK,
                      replay_micro_batch_size=replay_micro_batch_size)
        local = evaluation[training.rank()::training.world_size()]
    try:
        (stats, logs), seconds = _timed(bundle, lambda: _rloo_step(
            bundle, arm, optim, sources, anchors, step=1, seed=seed, max_new_tokens=max_new_tokens,
            replay_micro_batch_size=replay_micro_batch_size, repair_mode=repair_mode))
    except _ReplayMismatch as exc:
        report.update(exc.stats)
        raise
    report.update(stats, groups=logs, rloo_seconds=seconds,
                  sampled_episodes_per_sec=stats["sampled_episodes"] / seconds)
    checks["logprob_replay"] = (all(g["tokens"] for g in logs)
                                and _replay_ok(stats, fp32=bundle.dtype == torch.float32))
    checks["rloo_throughput"] = report["sampled_episodes_per_sec"] >= .261
    report["sibling_leaks"] += sum(g["sibling_leaks"] for g in logs)
    report["budget_version_mismatches"] += sum(g["budget_version_mismatches"] for g in logs)

    def evaluate():
        with training.sync_errors():
            batches = [_greedy_batch(bundle, arm, local[i:i+eval_batch_size], max_new_tokens=max_new_tokens)
                       for i in range(0, len(local), eval_batch_size)]
            return tuple(map(sum, zip(*batches))) if batches else (0, 0, 0)

    result, seconds = _timed(bundle, evaluate)
    results = training.gather(result)
    episodes, overflows, errors = map(sum, zip(*results))
    report.update(eval_seconds=seconds, eval_episodes=episodes, eval_episodes_per_sec=episodes / seconds,
                  eval_episodes_by_rank=[n for n, _, _ in results])
    report["budget_version_mismatches"] += errors
    report["rollout_prompt_overflows"] = overflows + sum(g["prompt_overflows"] for g in logs)
    checks["prompt_budget"] &= report["rollout_prompt_overflows"] == 0
    checks["eval_throughput"] = report["eval_episodes_per_sec"] >= .569
    checks["canary_workload"] = (stats["sampled_episodes"] == 4 * (2 * H + 2)
                                  and episodes == len(evaluation) * H and eval_batch_size == 8
                                  and all(n > 0 and n % (8 * H) == 0 for n, _, _ in results))
    checks["sibling_isolation"] = report["sibling_leaks"] == 0
    checks["budget_version_replay"] = report["budget_version_mismatches"] == 0


def _four_gpu_profile(cards):
    """Use each rank's physical NVML card, matched to its CUDA device by the G0 monitor."""
    uuids = {_uuid(card.get("uuid") or "").strip() for card in cards}
    return (len(cards) == len(uuids) == 4 and "" not in uuids
            and all(card.get("source") == "NVML" and card.get("compute_capability") == "7.5"
                    and re.fullmatch(r"(?:NVIDIA )?(?:GeForce )?RTX 2080 Ti",
                                     card.get("name", "").strip(), re.I) for card in cards))


@contextmanager
def _canary_monitor(device, report):
    """Let the monitor take its final sample even when a launch check raises."""
    memory = {}
    failure = None
    try:
        with training.monitor(device, memory):
            try:
                yield memory
            except Exception as exc:
                failure = exc
    finally:
        peaks = training.gather(_peak(memory))
        report.update(nvml_peak_gib_by_rank=peaks, nvml_peak_gib=max(
            (value for value in peaks if value is not None), default=None))
        report["checks"]["nvml"] = (len(peaks) == 4
                                    and all(p is not None and 0 < p <= 9.50 for p in peaks))
    if failure is not None:
        raise failure


def run_b0_canary(arm="hegel_o2o", *, output_dir, dataset_dir, model=DEFAULT_MODEL, bundle=None,
                  train_blocks=8, seed=0, precision="fp16", micro_batch_size=1, eval_batch_size=8,
                  replay_micro_batch_size=1, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
                  repair_mode="affine", allow_unpinned_model=False, prior_gpu_hours: float = 0.0,
                  sft_epochs: int = 1, gpu_hour_cap: float = GPU_HOUR_CAP,
                  rloo_updates: int | None = None):
    """Run the launch gates on TRAIN and TRAIN diagnostic worlds. Fail closed on CPU."""
    import torch

    start = time.perf_counter()
    checks = dict.fromkeys(B0_REQUIRED_CHECKS, False)
    report = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, repair_mode=repair_mode,
                  arm=arm, checks=checks, B0_CANARY_PASS=False, b0_canaries_budget=B0_CANARIES_BUDGET,
                  eval_episodes_budget=DEV_EVAL_EPISODES_BUDGET, diag_episodes_budget=TOTAL_DIAG_EPISODES_BUDGET,
                  attribution_episodes_budget=ATTRIBUTION_DIAG_EPISODES_BUDGET,
                  qualification_profile="failed", projected_gpu_hours_full_16u=None,
                  projected_gpu_hours_scaled_8u=None, max_new_tokens=max_new_tokens,
                  world_size=training.world_size(), projected_4gpu_hours=None, nvml_peak_gib=None)
    output_dir = Path(output_dir)
    deadline = _DEADLINE.set(start + 15 * 60)
    try:
        # Keep finite expenditure in the failure report even if the cap is exhausted.
        if type(prior_gpu_hours) in (int, float) and math.isfinite(prior_gpu_hours):
            report["prior_gpu_hours"] = float(prior_gpu_hours)
        if type(sft_epochs) is not int or sft_epochs not in (1, 2):
            raise ValueError("B0 requires one or two SFT epochs")
        if rloo_updates is not None and (type(rloo_updates) is not int or rloo_updates not in _PROFILES):
            raise ValueError("Expected 8 or 16 RLOO updates")
        if type(gpu_hour_cap) not in (int, float) or not 0 < gpu_hour_cap < math.inf:
            raise ValueError("GPU-hour cap must be finite and positive")
        report.update(sft_epochs=sft_epochs, sft_target_updates=sft_epochs * _SFT_ROWS // _SFT_BATCH,
                      sft_rows_budget=sft_epochs * SFT_ROWS_BUDGET, gpu_hour_cap=gpu_hour_cap)
        _check_prior_gpu_hours(report, None, prior_gpu_hours)
        if (arm not in NEURAL_ARMS or repair_mode not in REPAIR_MODES
                or min(micro_batch_size, replay_micro_batch_size, eval_batch_size) < 1
                or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_GEN_TOKENS):
            raise ValueError("Invalid B0 arm, batch size or generation limit")
        if not allow_unpinned_model and (precision != "fp16" or eval_batch_size != 8
                                         or train_blocks != TRAIN_BLOCKS):
            raise ValueError("B0 requires FP16, eval batch size 8 and all eight TRAIN blocks")
        loaded = bundle is None
        device = training.device() if loaded else bundle.device
        with _canary_monitor(device, report) as memory:
            cards = training.gather(memory.get("card", {}))
            report.update(cards=cards, gpu_uuids=[card.get("uuid") for card in cards])
            checks["four_gpu_profile"] = training.world_size() == 4 and _four_gpu_profile(cards)
            if not allow_unpinned_model and not checks["four_gpu_profile"]:
                raise ValueError("B0 requires four DDP ranks on four distinct RTX 2080 Ti GPUs")
            bundle = _fresh(bundle, model, precision, seed, allow_unpinned_model)
            checks["real_model"] = (loaded and isinstance(bundle, ModelBundle) and device.type == "cuda"
                                    and precision == "fp16" and bundle.dtype == torch.float16
                                    and bundle.digests == LOCKED_G0_DIGESTS)
            report.update(digests=bundle.digests, model_digests=bundle.digests, precision=str(bundle.dtype),
                          replay_tolerance=_replay_limit(bundle),
                          replay_p95_tolerance=(REPLAY_FP32_TOLERANCE if bundle.dtype == torch.float32
                                                else REPLAY_P95_TOLERANCE))
            _canary_checks(report, bundle, arm, dataset_dir, output_dir, train_blocks, seed,
                           micro_batch_size, eval_batch_size, replay_micro_batch_size, allow_unpinned_model,
                           repair_mode)
        elapsed = max(training.gather(max(time.perf_counter() - start, 1e-6)))
        report.update(elapsed_seconds=elapsed, b0_projection_elapsed_seconds=elapsed)
        with training.sync_errors():
            _check_deadline()
            if report.get("sampled_episodes_per_sec") and report.get("eval_episodes_per_sec"):
                _project(report)
            profile = _qualification_profile(report, target_rloo_updates=rloo_updates)
        profiles = training.gather(profile)
        if len(set(profiles)) == 1:
            report["qualification_profile"] = profiles[0]
            if profile != "failed":
                report["projected_4gpu_stage_hours"] = _stage_hours(report, profile)
                report["B0_CANARY_PASS"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _DEADLINE.reset(deadline)
    report.setdefault("elapsed_seconds", time.perf_counter() - start)
    _write(output_dir / "b0_canary_report.json", report)
    return report


def main(argv=None):
    # Discover the mode first so argparse can reject flags belonging to another stage.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--mode")
    mode = selector.parse_known_args(argv)[0].mode
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS,
                                     allow_abbrev=False)
    parser.add_argument("--mode", choices=("sft", "rloo", "canary", "build-datasets"), required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repair-mode", choices=REPAIR_MODES, default="affine")
    parser.add_argument("--seed", type=int)
    if mode == "build-datasets":
        parser.add_argument("--output-dir", "--dataset-dir", type=Path, required=True)
    else:
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--arm", choices=NEURAL_ARMS, default="hegel_o2o")
        parser.add_argument("--precision", choices=("fp16", "bf16", "auto"), default="fp16")
        parser.add_argument("--train-blocks", type=int)
        parser.add_argument("--prior-gpu-hours", type=float, default=0.0,
                            help="Aggregate GPU-hours already spent on Run 2")
    if mode in ("sft", "rloo"):
        parser.add_argument("--dataset-path", type=Path, help=f"Prebuilt {PROTOCOL} TRAIN bank")
        parser.add_argument("--b0-report", type=Path, help="Verify bank hashes and B0 qualification")
        for name in ("sft-rows", "pref-pairs"):
            parser.add_argument("--" + name, type=int)
        for name in ("lr", "max-grad-norm", "alt-view-fraction"):
            parser.add_argument("--" + name, type=float)
    if mode in ("sft", "canary"):
        parser.add_argument("--micro-batch-size", type=int)
    if mode in ("canary", "rloo"):
        parser.add_argument("--replay-micro-batch-size", type=int)
        parser.add_argument("--max-new-tokens", type=int)
    if mode == "canary":
        parser.add_argument("--dataset-dir", type=Path, required=True, help="All four TRAIN banks for B0")
        parser.add_argument("--eval-batch-size", type=int, choices=(8,))
        parser.add_argument("--sft-epochs", type=int, choices=(1, 2))
        parser.add_argument("--gpu-hour-cap", type=float)
        parser.add_argument("--rloo-updates", type=int, choices=(8, 16))
    elif mode == "sft":
        parser.add_argument("--rloo-updates", type=int, choices=(8, 16))
        parser.add_argument("--stop-after-updates", type=int, help="Pause at this absolute SFT update")
        parser.add_argument("--save-milestones", type=int, nargs="+", help="Export these absolute SFT updates")
        parser.add_argument("--diagnostic-proof", action="store_true", help="Restrict this run to TRAIN_DIAG")
        parser.add_argument("--resume-from", type=Path, help="Resume a partial SFT checkpoint")
        for name in ("global-batch-size", "epochs", "warmup-steps"):
            parser.add_argument("--" + name, type=int)
        for name in ("design-b-weight", "beta-dpo"):
            parser.add_argument("--" + name, type=float)
    elif mode == "rloo":
        parser.add_argument("--rloo-updates", "--updates", type=int, choices=(8, 16))
        parser.add_argument("--sft-adapter", type=Path, help="RLOO source, defaults to OUTPUT_DIR/step_0")
        for name in ("groups-per-update", "group-size", "length-norm"):
            parser.add_argument("--" + name, type=int)
        for name in ("kl-coef", "sft-anchor-weight", "temperature"):
            parser.add_argument("--" + name, type=float)
    args = parser.parse_args(argv)
    options = vars(args).copy()
    options.pop("mode")
    if mode == "build-datasets":
        print(json.dumps(build_datasets(**options), indent=2, sort_keys=True, allow_nan=False))
        return
    launch = dict(sft=train_g2a_sft, rloo=train_g2a_rloo, canary=run_b0_canary)[args.mode]
    with training.distributed():
        training.check_launch(args)
        result = launch(**options)
        if training.rank() == 0:
            print(json.dumps({k: v for k, v in result.items() if k not in ("steps", "groups")},
                             indent=2, sort_keys=True, allow_nan=False))
        if args.mode == "canary" and not result["B0_CANARY_PASS"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
