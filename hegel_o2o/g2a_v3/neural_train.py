"""TRAIN-only g2a_v3 policy training, masked decoding and B0 launch checks.

Use one process per card. SFT writes step_0, which is the frozen reference
for RLOO. Neither stage imports an adapter from an earlier gate.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from random import Random
from sys import float_info
from typing import TYPE_CHECKING

from .. import _g1_training as training
from .._g1_model import ModelBundle, _configured_stops, _select_cache, load_model
from .._g1_objective import _future
from ..canary import DEFAULT_MODEL, _uuid
from .neural_data import (
    BUDGET_SCOPES, CUMULATIVE_GPU_HOUR_CAP, DEFAULT_PRIOR_GPU_HOURS, LOCKED_G0_DIGESTS, TRAIN_BLOCKS,
    TRANCHE_A_CONSERVATIVE_EVAL_RATE_CAP, TRANCHE_B1_SCOPES, TRANCHE_B_SCOPES,
    V3_INCREMENTAL_GPU_HOUR_CAP, _budget_ok, _require_train_v3, _require_tranche_a_eval_rate_cap,
    advance_teacher_episode, arm_teacher,
    build_g2a_training_datasets, load_g2a_dataset, project_v3_gpu_hours, save_g2a_dataset,
    stratified_rloo_schedule, train_worlds_v3, verify_dataset_provenance,
)
from .neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_GEN_TOKENS, MAX_MEMORY_TOKENS, MAX_PROMPT_TOKENS, NEURAL_ARMS,
    PROTOCOL, RENDERER_VERSION, REPLAY_FP32_TOLERANCE, REPLAY_MAX_TOLERANCE, REPLAY_P95_TOLERANCE,
    G2aV3NeuralSession, _PromptOverflow, _V3SyntaxMask, _decode, _encode, _replay_ok,
    encode_g2a_prompt, tokenizer_provenance, validate_g2a_turn_tokens,
)
from .types import H, Score

if TYPE_CHECKING:
    from torch import Tensor


_SFT_ROWS = 8192
_SFT_BATCH = 32
_SFT_WARMUP = 16
_CANARY_SFT_UPDATES = 8
_CANARY_WARMUP = 4
_CANARY_EVAL_WORLDS = 32
_PREF_PAIRS = 128
_PAIRS_PER_UPDATE = 2
_SFT_IDENTITY = ("dataset_sha256", "preference_sha256", "world_ids_sha256",
                 "seed", "sft_updates", "sft_target_updates", "sft_rows")
_TEMPERATURE = .75
_DEADLINE = ContextVar("g2a_v3_canary_deadline", default=None)
B0_REQUIRED_CHECKS = frozenset({
    "teacher_inclusion", "prompt_budget", "full_datasets", "memory_cap_192", "generic_teacher_parity",
    "four_gpu_profile", "real_model", "nvml", "overflow_recovery", "checkpoint_parity",
    "sibling_isolation", "budget_version_replay", "logprob_replay", "canary_workload", "budget",
})


def _check_deadline():
    limit = _DEADLINE.get()
    if limit is not None and time.perf_counter() >= limit:
        raise TimeoutError("B0 exhausted the available GPU-hour budget")


@dataclass(frozen=True)
class G2aGeneratedTurn:
    prompt: str
    text: str
    prefix_ids: tuple[int, ...]
    actor_ids: tuple[int, ...]
    sampled_logprobs: tuple[float, ...]
    stop_reason: str


def _grammar(bundle, mask=None):
    stops = _configured_stops(bundle.tokenizer, getattr(bundle, "model", None), bundle.base_model)
    if mask is not None:
        if stops <= mask.stop_ids:
            return mask
        stops = stops.union(mask.stop_ids)
    cached = getattr(bundle, "_g2a_v3_mask", None)
    if (cached is None or cached.tokenizer is not bundle.tokenizer
            or bundle._g2a_v3_stops != stops):
        cached = _V3SyntaxMask(bundle.tokenizer, stops)
        bundle._g2a_v3_mask, bundle._g2a_v3_stops = cached, stops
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


def g2a_generate_batch(bundle, prompts: Sequence[str], *, mask: _V3SyntaxMask | None = None,
                       temperature: float = _TEMPERATURE, greedy: bool = False,
                       max_new_tokens: int = DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
                       generators=None, return_logprobs: bool = True,
                       syntax_only: bool = True, decode_stats=None) -> list[G2aGeneratedTurn]:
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
    cached_tokens = 0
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
                if cache is not None:
                    cached_tokens += len(active)
                result = base.base_model(input_ids=inputs, **options, use_cache=True,
                                         **past, return_dict=True)
                cache = getattr(result, "past_key_values", None)
                logits = base.get_output_embeddings()(result.last_hidden_state[:, -1])
                del result
                if greedy and not return_logprobs:
                    if grammar is not None:
                        keep = torch.stack([grammar.step_mask(logits.size(-1), states[i], step, device=logits.device)
                                            for i in active])
                        logits = logits.masked_fill(~keep, -torch.inf)
                    selected = logits.argmax(-1, keepdim=True)
                else:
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
    if decode_stats is not None:
        decode_stats.update(rows=len(prompts), completed=reasons.count("eos"),
                            tokens=sum(map(len, ids)), cached_tokens=cached_tokens)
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
                    mask: _V3SyntaxMask | None = None, temperature: float = _TEMPERATURE,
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


def _check_bank(data, arm, tokenizer, train_blocks, synthetic):
    return verify_dataset_provenance(
        data, arm=arm, expected_train_blocks=train_blocks,
        expected_sft_rows=len(data.sft_rows) if synthetic else _SFT_ROWS,
        expected_pref_pairs=len(data.preference_pairs) if synthetic else _PREF_PAIRS,
        tokenizer=tokenizer, require_hf_tokenizer=not synthetic)


def _bank_path(directory, arm):
    return Path(directory) / f"g2a_v3_train_{arm}.json"


def build_datasets(*, output_dir, model=DEFAULT_MODEL, seed=0):
    """Build and qualify all three TRAIN banks before replacing any bank on disk."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    actual = tokenizer_provenance(tokenizer)
    if actual["tokenizer_kind"] != "hf" or any(
            actual[k] != LOCKED_G0_DIGESTS[k] for k in ("tokenizer_sha256", "chat_template_sha256")):
        raise ValueError("Tokenizer or chat template differs from locked G0")
    with ProcessPoolExecutor(max_workers=len(NEURAL_ARMS)) as pool:
        jobs = {arm: pool.submit(build_g2a_training_datasets, arm, seed=seed, tokenizer=tokenizer)
                for arm in NEURAL_ARMS}
        datasets = {arm: job.result() for arm, job in jobs.items()}
    grammar = _V3SyntaxMask(tokenizer)
    audits = {}
    for arm, data in datasets.items():
        _check_bank(data, arm, tokenizer, TRAIN_BLOCKS, False)
        audits[arm] = _audit_teachers(data, grammar)
    if not all(_bank_checks(audits).values()):
        raise ValueError("Teacher, context budget or parity audit failed")
    for arm, data in datasets.items():
        with training.atomic_file(_bank_path(output_dir, arm)) as tmp:
            save_g2a_dataset(data, tmp)
    return dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, datasets=audits)


def _read_report(report):
    if report is None or isinstance(report, Mapping):
        return report
    report = json.loads(Path(report).read_text(encoding="utf-8"))
    if not isinstance(report, Mapping):
        raise ValueError("Expected a report object")
    return report


def _require_consensus(value, label):
    """Call outside sync_errors after every rank has prepared its local decision."""
    if any(other != value for other in training.gather(value)):
        raise ValueError(f"Workers disagree on {label}")


def _check_budget(prior, report, pending=0., *, v3_origin_gpu_hours=DEFAULT_PRIOR_GPU_HOURS):
    report = report or {}
    b1_evidence = "tranche_b1_of" in report
    if report.get("budget_scope") == "tranche_b1_eval":
        b1_evidence = {"b1_eval_of", "tranche_b1_report", "b1_checkpoints"}.issubset(report)
    within_budget = _budget_ok(
        prior, pending, v3_origin_gpu_hours=v3_origin_gpu_hours,
        budget_scope=report.get("budget_scope", "full_campaign"), budget_amendment=report.get("budget_amendment"),
        allow_tranche_b_caps=bool(report and "tranche_b_of" in report),
        allow_tranche_a2_caps=bool(report and report.get("budget_scope") == "tranche_a2_stage2"
                                   and "extension_of" in report and "tranche_a_report" in report),
        allow_tranche_d_caps=bool(report and report.get("budget_scope") == "tranche_d_diag"
                                  and "tranche_d_of" in report and "tranche_a_report" in report),
        allow_tranche_b1_caps=b1_evidence and "amended_failed_stage2" in report,
        allow_tranche_b2_caps="tranche_b2_of" in report and "stage3_prefix_sha256" in report,
        allow_tranche_b3_caps="tranche_b3_of" in report and "stage3_sha256" in report,
        allow_tranche_c1_caps=bool(report and report.get("budget_scope") == "tranche_c1_attr"
                                   and {"tranche_c1_of", "tranche_b1_eval_report", "c1_checkpoints",
                                        "failed_stage3_prefix_sha256"}.issubset(report)),
        gpu_hour_cap=report.get("gpu_hour_cap", CUMULATIVE_GPU_HOUR_CAP),
        v3_incremental_cap=report.get("v3_incremental_cap", V3_INCREMENTAL_GPU_HOUR_CAP))
    if (not within_budget or report.get("v3_origin_gpu_hours", v3_origin_gpu_hours) != v3_origin_gpu_hours
            or not v3_origin_gpu_hours <= report.get("prior_gpu_hours", prior) <= prior):
        raise ValueError("Prior or pending GPU-hours violate the V3 or cumulative budget")


def _reject_tranche_d(report):
    if report and report.get("budget_scope") == "tranche_c1_attr":
        raise ValueError("Tranche C1 authorizes only frozen step_0 diagnostic attribution")
    if report and report.get("budget_scope") == "tranche_d_diag":
        raise ValueError("Tranche D authorizes inference-only diagnostics")


def _require_full_campaign(report):
    _reject_tranche_d(report)
    if report and report.get("budget_scope", "full_campaign") != "full_campaign":
        raise ValueError("Stage-2-only B0 cannot authorize post-Stage-2 stages")


def _qualification(arm, report, prior, synthetic, *, train_blocks, precision, seed, post_stage2=False):
    with training.sync_errors():
        report = _read_report(report)
        scope = (report or {}).get("budget_scope")
        if scope in TRANCHE_B_SCOPES:
            if scope != "tranche_b1_early_stop" or not post_stage2:
                raise ValueError(f"{scope} does not authorize this training or calibration stage")
        elif post_stage2:
            _require_full_campaign(report)
        else:
            _reject_tranche_d(report)
        if arm not in NEURAL_ARMS or (report is None and not synthetic):
            raise ValueError("Production training requires an approved arm and --b0-report")
        if report is not None and (not validate_b0_report(report) or report["seed"] != seed):
            raise ValueError("Invalid B0 qualification or seed")
        if not synthetic and (precision != "fp16" or train_blocks != TRAIN_BLOCKS or training.world_size() != 4):
            raise ValueError("Production training requires FP16, four workers and eight TRAIN blocks")
        _check_budget(prior, report)
        decision = (arm, prior, synthetic, train_blocks, precision, seed, report and report["b0_sha256"])
    _require_consensus(decision, "training qualification and B0 report")
    return report


def _sft_b0(report):
    return report.get("tranche_b1_of", report.get("tranche_b_of", report["b0_sha256"]))


def _dataset(arm, tokenizer, path, train_blocks, sft_rows, pref_pairs, seed, report, synthetic):
    with training.sync_errors():
        if path is None:
            data = build_g2a_training_datasets(arm, train_blocks=train_blocks, sft_rows=sft_rows,
                                               pref_pairs=pref_pairs, seed=seed, tokenizer=tokenizer)
        else:
            data = load_g2a_dataset(path)
        _check_bank(data, arm, tokenizer, train_blocks, synthetic)
        identity = _identity(data)
        if report and any(report["datasets"][arm][key] != value for key, value in identity.items()):
            raise ValueError("B0 did not qualify this TRAIN bank")
        identity.update(b0_sha256=_sft_b0(report) if report else None,
                        synthetic=synthetic)
    if any(other != identity for other in training.gather(identity)):
        raise ValueError("Workers loaded different TRAIN banks or B0 reports")
    return data, identity


def _identity(data):
    return dict(dataset_sha256=data.dataset_sha256, preference_sha256=data.preference_sha256,
                world_ids_sha256=data.provenance["world_ids_sha256"])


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
    import torch

    if allow_unpinned_model:
        if bundle.device.type != "cpu" or hasattr(bundle.tokenizer, "backend_tokenizer"):
            raise ValueError("Only CPU test doubles may use an unpinned model")
    elif (bundle.digests != LOCKED_G0_DIGESTS or bundle.device.type != "cuda"
          or bundle.dtype != torch.float16):
        raise ValueError("Production requires the locked G0 model on CUDA in FP16")


def _backbone(bundle, model, precision, seed, allow_unpinned_model):
    with training.sync_errors():
        training.seed_all(seed)
        if bundle is None and allow_unpinned_model:
            raise ValueError("Unpinned mode requires an injected CPU test double")
    _require_consensus(bundle is None, "model loading")
    if bundle is None:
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
        if stamp["stage"] == "sft":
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
                training.write_json(path / "g2a_v3_adapter.json", stamp)
                path.rename(folder)
                stack.close()
    bundle.training_provenance = json.loads(json.dumps(stamp))
    return stamp


def _read_checkpoint(path, arm, expected_stage):
    """Check the on-disk adapter and restart evidence without loading a backbone."""
    import torch

    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    stamp = state["extra"]["config"]
    if stamp.get("precision") != state.get("dtype"):
        raise ValueError("G2a adapter runtime precision mismatch")
    if (stamp != json.loads((path.parent / "g2a_v3_adapter.json").read_text(encoding="utf-8"))
            or stamp.get("protocol") != PROTOCOL or stamp["arm"] != arm
            or stamp.get("renderer_version") != RENDERER_VERSION
            or not 0 < stamp.get("sft_updates", 0) <= stamp.get("sft_target_updates", 0)
            or stamp.get("sft_rows", 0) < 1
            or not 0 <= stamp["rloo_updates"] <= stamp.get("updates", 0)
            or (stamp["stage"] == "rloo" and stamp["rloo_updates"] != state["global_step"])
            or stamp["step"] != (stamp["sft_updates"] if stamp["sft_updates"] < stamp["sft_target_updates"]
                                 else stamp["rloo_updates"])
            or (stamp["rloo_updates"] == 0) != (stamp["stage"] == "sft")
            or (stamp["stage"] == "sft" and state.get("global_step") != stamp["sft_updates"])
            or stamp["stage"] not in ("sft", "rloo")
            or (expected_stage is not None and stamp["stage"] != expected_stage)
            or stamp["dataset_sha256"] != state["manifest_digest"]
            or any(stamp[k] != state[k] for k in ("adapter_sha256", "reference_sha256", "stage", "digests"))
            or stamp.get("model_digests") != stamp["digests"]
            or stamp.get("sft_adapter_sha256") != (stamp["adapter_sha256"] if stamp["stage"] == "sft"
                                                   else stamp["reference_sha256"])
            or state["restart_sha256"] != training._restart_sha256(state)):
        raise ValueError("G2a adapter provenance or checkpoint mismatch")
    if training.weights_sha256(state["adapter"]) != stamp["adapter_sha256"]:
        raise ValueError("G2a adapter SHA-256 mismatch")
    return path, stamp, state


def _read_adapter(bundle, path, arm, expected_stage):
    """Validate all checkpoint material before mutating either adapter."""
    path, stamp, state = _read_checkpoint(path, arm, expected_stage)
    weights = state["adapter"]
    if (stamp["precision"] != str(bundle.dtype) or stamp["digests"] != bundle.digests
            or weights.keys() != bundle.trainable.keys()
            or any(weights[k].shape != p.shape or weights[k].dtype != p.dtype
                   for k, p in bundle.trainable.items())):
        raise ValueError("G2a adapter runtime precision, snapshot or tensor mismatch")
    return path, stamp, weights


def _copy_sft_checkpoint(source, folder):
    """Publish step_0 from the original SFT state, before RLOO changes any weights."""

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
            shutil.copy2(source, path / "checkpoint.pt")
            shutil.copy2(source.parent / "g2a_v3_adapter.json", path / "g2a_v3_adapter.json")
            path.rename(folder)


def _matches_sft_reference(sft, actor):
    return (sft["sft_updates"] == sft["sft_target_updates"]
            and sft["adapter_sha256"] == actor["sft_adapter_sha256"]
            and sft["b0_sha256"] == actor.get("sft_b0_sha256", actor["b0_sha256"])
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
    if stamp["synthetic"] is not allow_unpinned_model:
        raise ValueError("Checkpoint production status differs from runtime")
    if mode == "inference" and stamp["stage"] == "rloo":
        sibling = path.parent.parent / "step_0"
        _, sft, _ = _read_adapter(bundle, sibling, arm, "sft")
        if not _matches_sft_reference(sft, stamp):
            raise ValueError("Mismatched step_0 sibling checkpoint")
    reference = None
    if mode == "rloo_init":
        if stamp["stage"] != "sft" or stamp["sft_updates"] != stamp["sft_target_updates"]:
            raise ValueError("RLOO initialization requires the completed SFT checkpoint")
        reference = weights
    elif mode == "rloo_restart":
        if stamp["stage"] != "rloo":
            raise ValueError("RLOO restart requires an RLOO checkpoint")
        _, sft, reference = _read_adapter(bundle, sft_reference_path, arm, "sft")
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
              max_grad_norm=1., design_b_weight=.06, beta_dpo=.1, step=1, warmup_steps=_SFT_WARMUP):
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


def _resume_sft(source, bundle, optim, config, per_epoch, stop, *, parent_b0=None):
    with training.sync_errors():
        path, stamp, _ = source
        # A second qualified epoch adds a complete cycle. The first epoch
        # always uses its own 256-update schedule.
        extend = (stamp["epochs"], config["epochs"], stamp["sft_updates"]) == (1, 2, per_epoch)
        allowed = {"epochs", "sft_target_updates"} if extend else set()
        if extend and parent_b0 and stamp["b0_sha256"] == parent_b0:
            allowed.add("b0_sha256")
        if (any(stamp.get(k) != v for k, v in config.items() if k not in allowed)
                or not 0 < stamp["sft_updates"] < stop):
            raise ValueError("Resume requires a matching schedule, TRAIN bank and earlier checkpoint")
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


def _sft_optimizer(bundle, lr, per_epoch, warmup_steps):
    """Restart the same warmup/cosine curve at each prospective epoch boundary."""
    import torch

    warmup = min(warmup_steps, per_epoch)
    optimizer, scaler, schedule = training.make_optimizer(bundle, lr, per_epoch, warmup)
    cycle = schedule.lr_lambdas[0]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: cycle(i % per_epoch))
    return optimizer, scaler, scheduler


def train_g2a_sft(arm, *, output_dir, model=DEFAULT_MODEL, dataset_path=None, bundle=None,
                  train_blocks=TRAIN_BLOCKS, sft_rows=_SFT_ROWS, pref_pairs=_PREF_PAIRS,
                  global_batch_size=_SFT_BATCH, epochs=1, lr=1e-4, warmup_steps=_SFT_WARMUP, max_grad_norm=1.,
                  design_b_weight=.06, beta_dpo=.1, precision="fp16", seed=0, micro_batch_size=1,
                  b0_report=None, prior_gpu_hours=DEFAULT_PRIOR_GPU_HOURS,
                  stop_after_updates=None, resume_from=None, save_milestones=(128,), allow_unpinned_model=False):
    """Qualify with one full cosine cycle. Preserve it exactly on continuation."""
    start = time.perf_counter()
    with training.sync_errors():
        if (type(epochs) is not int or epochs not in (1, 2) or type(micro_batch_size) is not int
                or min(global_batch_size, micro_batch_size) < 1 or warmup_steps < 0
                or not 0 <= design_b_weight < math.inf or not 0 < beta_dpo < math.inf
                or any(type(n) is not int or n < 1 for n in save_milestones)
                or (stop_after_updates is not None and
                    (type(stop_after_updates) is not int or stop_after_updates < 1))):
            raise ValueError("Invalid SFT schedule")
        if not allow_unpinned_model and epochs == 2 and (resume_from is None or b0_report is None):
            raise ValueError("Epoch two requires a repriced extension and --resume-from the screened step_0")
        schedule = (epochs, global_batch_size, lr, warmup_steps, design_b_weight, beta_dpo,
                    micro_batch_size, max_grad_norm)
    _require_consensus((schedule, resume_from is not None, stop_after_updates, save_milestones), "SFT schedule")
    report = _qualification(arm, b0_report, prior_gpu_hours, allow_unpinned_model,
                            train_blocks=train_blocks, precision=precision, seed=seed)
    with training.sync_errors():
        if report and "tranche_b_of" in report:
            raise ValueError("Tranche B covers only post-Stage-2 work")
        tranche_a2 = report and report.get("budget_scope") == "tranche_a2_stage2"
        if epochs == 2 and not tranche_a2:
            _require_full_campaign(report)
        if report and schedule != (
                report["sft_epochs"], _SFT_BATCH, 1e-4, _SFT_WARMUP, .06, .1, report["micro_batch_size"], 1.):
            raise ValueError("SFT settings disagree with the B0 qualification")
        source = None
        if tranche_a2 and resume_from is None:
            raise ValueError("Tranche A2 requires --resume-from the screened step_0")
        if resume_from is not None:
            source = _sft_resume_source(resume_from, arm, (report or {}).get("failed_stage2"), expected_epochs=1)
            if report and epochs == 2 and source[2] != report["restart_sha256_by_arm"][arm]:
                raise ValueError("Resume differs from the repriced 256-update checkpoint")
            if tranche_a2 and not allow_unpinned_model:
                from .neural_eval import _stage2_authorized_failed

                root = source[0].parent.resolve().parent.parent
                if not _stage2_authorized_failed(report["failed_stage2"], root):
                    raise ValueError("Tranche A2 requires an authenticated failed Stage 2 report")
        if report:
            # Check remaining work before allocating the backbone, including on a partial restart.
            target_updates = epochs * (_SFT_ROWS // _SFT_BATCH)
            completed = source[1]["sft_updates"] if source else 0
            rows = (min(stop_after_updates or target_updates, target_updates) - completed) * _SFT_BATCH
            _check_budget(prior_gpu_hours, report, 4 * rows / report["sft_rows_per_sec"] / 3600)
    if source is not None:
        _require_consensus(source[1:], "SFT resume checkpoint")
    bundle = _fresh(bundle, model, precision, seed, allow_unpinned_model)
    data, identity = _dataset(arm, bundle.tokenizer, dataset_path, train_blocks, sft_rows,
                              pref_pairs, seed, report, allow_unpinned_model)
    with training.sync_errors():
        examples, pairs = _supervision(_grammar(bundle), data.sft_rows, data.preference_pairs)
        per_epoch = math.ceil(len(examples) / global_batch_size)
        updates = per_epoch * epochs
        stop = min(stop_after_updates or updates, updates)
        optim = _sft_optimizer(bundle, lr, per_epoch, warmup_steps)
        config = dict(identity, arm=arm, protocol=PROTOCOL, renderer_version=RENDERER_VERSION,
                      stage="sft", sft_target_updates=updates, sft_rows=len(examples), pref_pairs=len(pairs),
                      beta_dpo=beta_dpo, design_b_weight=design_b_weight, epochs=epochs,
                      global_batch_size=global_batch_size, micro_batch_size=micro_batch_size, seed=seed,
                      lr=lr, warmup_steps=warmup_steps, schedule="cosine_per_epoch",
                      max_grad_norm=max_grad_norm, precision=str(bundle.dtype))
    steps, elapsed = [], 0.
    if source is not None:
        steps, elapsed = _resume_sft(source, bundle, optim, config, per_epoch, stop,
                                     parent_b0=(report or {}).get("extension_of"))
    completed = len(steps)
    with training.sync_errors():
        target = Path(output_dir) / ("step_0" if stop == updates else f"step_sft_{stop}")
        if target.exists():
            raise FileExistsError("Checkpoint already exists. Use a fresh output directory for continuation.")

    def publish(step):
        partial = step < updates
        folder = Path(output_dir) / (f"step_sft_{step}" if partial else "step_0")
        epoch, cursor = _sft_position(step, per_epoch, global_batch_size)
        metadata = dict(config, step=step if partial else 0, sft_updates=step,
                         design_b_pairs=sum(s["design_b_pairs"] for s in steps))
        seconds = elapsed + max(training.gather(time.perf_counter() - start))
        stamp = _publish(folder, bundle, optim, metadata, step=step, epoch=epoch, cursor=cursor,
                         steps=steps, partial_elapsed=seconds)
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
            steps[-1]["nvml_peak_gib"] = _global_peak(memory)
            if step == stop:
                break
            if step in save_milestones:
                with training.sync_errors():
                    rng = training.rng_state(bundle.device)
                publish(step)
                with training.sync_errors():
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


def _live_turns(bundle, sessions, **options):
    """A chat-template overflow is local to one sibling. Never truncate its evidence."""
    prompts = [s.render_prompt() for s in sessions]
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
    scores: tuple[Score, ...]
    prompt_overflows: int
    sibling_leaks: int
    budget_version_mismatches: int
    repeat_stops: int
    truncations: int
    illegal_actions: int
    clean_episodes: int
    attempted: int
    accepted: int


def _advance_world(session):
    # A prompt overflow may already have closed the newly opened episode.
    while session.ep is None and len(session.world_scores) < H:
        session.open_episode()


def _apply_turn(session, turn):
    if turn is None:
        session.force_abstention("prompt overflow")
    else:
        session.apply_command(turn.text, truncated=turn.stop_reason != "eos")


def _rollout_shard(bundle, arm, sources, group_size, temperature, seed, *, rank, size, max_new_tokens):
    """Stride over siblings and batch the active trajectories on this rank."""
    import torch

    roots, sessions, generators = {}, {}, {}
    for i, source in enumerate(sources):
        _require_train_v3(source.record)
        for j in range(group_size):
            index = i * group_size + j
            if index % size != rank:
                continue
            if i not in roots:
                root = source.restore(arm, tokenizer=bundle.tokenizer)
                roots[i] = root, root.persistent_fingerprint(), root.env.audit
            sessions[i, j] = roots[i][0].clone()
            generators[i, j] = torch.Generator(device=bundle.device).manual_seed(seed + index)
    actors = [root for root, *_ in roots.values()] + list(sessions.values())
    if any(len({id(getattr(s, attr)) for s in actors}) != len(actors) for attr in ("env", "memory")):
        raise ValueError("Cross-sibling session alias")

    trajectories = {key: [] for key in sessions}
    active = [key for key, s in sessions.items() if s.ep is not None]
    while active:
        turns = _live_turns(bundle, [sessions[k] for k in active],
                            generators=[generators[k] for k in active],
                            temperature=temperature, max_new_tokens=max_new_tokens)
        pending = []
        for key, turn in zip(active, turns, strict=True):
            session = sessions[key]
            if turn is not None:
                trajectories[key].append(_Decision(session.ep.t, turn))
            _apply_turn(session, turn)
            if sources[key[0]].full_world:
                _advance_world(session)
            if session.ep is not None:
                pending.append(key)
        active = pending

    local = {}
    for (i, j), session in sessions.items():
        root, initial, audit = roots[i]
        clean = session.clean_no_rejection_episodes - root.clean_no_rejection_episodes
        events = session.env.audit[len(audit):]
        attempts = [e.reply for e in events if e.reply and e.reply.op in ("L", "P")]
        # Sample only the target episode for a prefix, then execute the
        # arm-native teacher on the actual resulting deployment and archive.
        while len(session.world_scores) < H:
            session.open_episode()
            if session.ep is not None:
                advance_teacher_episode(session, arm_teacher(arm))
        local[i, j] = _Sibling(
            trajectories[i, j], session.world_scores, session.prompt_overflows,
            int(root.persistent_fingerprint() != initial or root.env.audit != audit),
            session.replay_mismatches(), session.repeat_stops, session.truncations,
            session.illegal_actions, clean, len(attempts), sum(r.value is True for r in attempts))
    return local


def _align_group(source, siblings):
    """Use all realized episode rewards, including the consequences in teacher tails."""
    returns = [world_returns([score.task_b for score in s.scores]) for s in siblings]
    advantages = leave_one_out_advantages(returns)
    work = [(s.trajectory, a) for s, a in zip(siblings, advantages, strict=True)]
    totals = [r[source.t] for r in returns]
    nonzero = sum(1 for row, a in work for d in row if a[d.t] != 0)
    sampled = len(siblings) * (H if source.full_world else 1)
    attempts = sum(s.attempted for s in siblings)
    accepted = sum(s.accepted for s in siblings)
    metrics = dict(
        group_kind="full_world" if source.full_world else "prefix", world_id=source.record.world_id,
        motif=source.record.motif, traffic=source.record.traffic, category=source.category,
        start_episode=source.t, sibling_count=len(siblings), sampled_episodes=sampled,
        sampled_turns=sum(len(s.trajectory) for s in siblings),
        all_returns_tied=len(set(totals)) == 1, all_tied=nonzero == 0, nonzero_advantages=nonzero,
        return_spread=float(max(totals) - min(totals)),
        distinct_first_actions=len({s.trajectory[0].turn.text for s in siblings if s.trajectory}),
        mean_world_task_b=float(sum(r[0] for r in returns) / len(returns)),
        mean_task_b=float(sum(totals) / len(returns)),
        clean_rate=sum(s.clean_episodes for s in siblings) / sampled,
        accepted_construction_rate=accepted / max(1, attempts), constructions=attempts, accepted=accepted,
        prompt_overflows=sum(s.prompt_overflows for s in siblings),
        sibling_leaks=sum(s.sibling_leaks for s in siblings),
        budget_version_mismatches=sum(s.budget_version_mismatches for s in siblings),
        repeat_stops=sum(s.repeat_stops for s in siblings),
        truncations=sum(s.truncations for s in siblings),
        illegal_actions=sum(s.illegal_actions for s in siblings),
    )
    return metrics, work


def _sample_groups(bundle, arm, sources, group_size, temperature, seed, max_new_tokens):
    count = len(sources) * group_size
    with training.sync_errors(), bundle.no_sync():
        local = _rollout_shard(bundle, arm, sources, group_size, temperature, seed,
                               rank=training.rank(), size=training.world_size(), max_new_tokens=max_new_tokens)
    shards = training.gather(local)
    samples = {key: row for shard in shards for key, row in shard.items()}
    if len(samples) != count or sum(map(len, shards)) != count:
        raise RuntimeError("Missing or duplicate RLOO sibling")
    if any(s.sibling_leaks or s.budget_version_mismatches for s in samples.values()):
        raise RuntimeError("Sibling isolation or primitive replay mismatch")
    groups = [_align_group(source, [samples[i, j] for j in range(group_size)])
              for i, source in enumerate(sources)]
    return local, groups


def _group_stats(groups):
    means = {k: math.fsum(row[k] for row in groups) / len(groups)
             for k in ("mean_world_task_b", "mean_task_b", "distinct_first_actions",
                       "return_spread", "all_returns_tied", "all_tied", "clean_rate")}
    return dict(means, nonzero_advantages=sum(g["nonzero_advantages"] for g in groups),
                sampled_episodes=sum(g["sampled_episodes"] for g in groups),
                accepted_construction_rate=sum(g["accepted"] for g in groups) /
                max(1, sum(g["constructions"] for g in groups)))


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
                selectable.append(sum(0 <= i < vocab_size for i in grammar._allowed_for(state)) > 1)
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
    """Exact nearest ranks over individual tokens."""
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
               temperature=.75, kl_coef=.01, length_norm=64, sft_anchor_weight=.10,
               max_grad_norm=1., replay_micro_batch_size=1, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
               timing=None):
    """Sample and replay the same strided sibling partition on every update."""
    import torch

    size = training.world_size()
    count = len(sources) * group_size

    def sample():
        return _sample_groups(bundle, arm, sources, group_size, temperature,
                              seed + (step - 1) * count, max_new_tokens)

    if timing is None:
        local, groups = sample()
    else:
        (local, groups), timing["rollout_seconds"] = _timed(bundle, sample)

    def backward(scaler):
        replays = {}
        for i, j in local:
            trajectory, adv = groups[i][1][j]
            replays[i, j] = _replay_backward(
                bundle, trajectory, adv, scaler, weight=size / count, temperature=temperature,
                kl_coef=kl_coef, length_norm=length_norm, replay_micro_batch_size=replay_micro_batch_size)
        return replays

    def reconcile(shards):
        records = {key: row for shard in shards for key, row in shard.items()}
        drift = _replay_metrics(records.values())
        if not _replay_ok(drift, fp32=bundle.dtype == torch.float32):
            optim[0].zero_grad(set_to_none=True)
            raise _ReplayMismatch(drift)
        return records, drift

    def anchor(scaler):
        return float(_ce_backward(bundle, scaler, anchors, 1, sft_anchor_weight)) if sft_anchor_weight else 0.

    def update():
        return _update(bundle, optim, backward, max_grad_norm, reconcile=reconcile, preference_backward=anchor)

    if timing is None:
        (records, drift, local_anchor), stats = update()
    else:
        ((records, drift, local_anchor), stats), timing["replay_update_seconds"] = _timed(bundle, update)
    anchor_loss = math.fsum(training.gather(local_anchor)) / size
    stats.update(pre_anchor_policy_grad_norm=stats.pop("ce_grad_norm"),
                 sft_anchor_grad_norm=stats.pop("pref_grad_norm"))
    metrics = []
    for i, (group, _) in enumerate(groups):
        rows = [records[i, j] for j in range(group_size)]
        replay = _replay_metrics(rows)
        metrics.append(dict(group, step=step, group_index=i, **replay,
                            sampled_kl=math.fsum(row.kl_sum for row in rows) / max(replay["tokens"], 1),
                            policy_loss=math.fsum(row.loss for row in rows) / group_size))
    loss = math.fsum(m["policy_loss"] for m in metrics) / len(groups)
    return dict(stats, **_group_stats(metrics), **drift, step=step,
                replay_p95=drift["p95_abs_sampling_replay_logprob_diff"],
                replay_max=drift["max_abs_sampling_replay_logprob_diff"],
                anchor_loss=anchor_loss, policy_loss=loss, loss=loss + anchor_loss,
                kl_mean=math.fsum(row.kl_sum for row in records.values()) / drift["tokens"]), metrics


def _digest(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sft_source(bundle, path, arm, report, seed, synthetic, *, training_mode):
    with training.sync_errors():
        sft = load_g2a_adapter(bundle, path, arm=arm, expected_stage="sft",
                               mode="rloo_init" if training_mode else "inference", allow_unpinned_model=synthetic)
        if sft["sft_updates"] != sft["sft_target_updates"] or seed != sft["seed"]:
            raise ValueError("Expected the completed step_0 for this training seed")
        if report and (sft["b0_sha256"] != _sft_b0(report)
                       or sft["epochs"] != report["sft_epochs"]
                       or sft["micro_batch_size"] != report["micro_batch_size"]):
            raise ValueError("SFT adapter differs from B0 qualification")
        if report and report.get("budget_scope") == "tranche_b1_early_stop":
            from .neural_eval import (
                _stage2_authorized_failed, _stamp_ok, _tranche_authorized, validate_amended_stage2_exception,
            )

            root = bundle.adapter_path.parent.parent.parent
            if not synthetic and not _tranche_authorized(report, root):
                raise ValueError("Calibration and RLOO require an authenticated Tranche B1 authorization")
            failed = report["amended_failed_stage2"]
            if (not validate_amended_stage2_exception(failed, report["tranche_a_report"])
                    or not _stage2_authorized_failed(failed, root)
                    or not _stamp_ok(sft, arm, 0, report)):
                raise ValueError("Tranche B1 requires the authenticated 512-update Stage 2 exception")
        if report and "tranche_b_of" in report:
            from .neural_eval import _stage2_authorized, validate_stage2_report
            if not validate_stage2_report(report["passing_stage2"], arm, sft):
                raise ValueError("SFT adapter differs from the Tranche B Stage 2 qualification")
            # Calibration uses the embedded report. RLOO authenticates its separate input below.
            if not synthetic and not training_mode and not _stage2_authorized(
                    report["passing_stage2"], bundle.adapter_path.parent.parent.parent):
                raise ValueError("Calibration requires an authenticated passing Stage 2 report")
    if any(other != sft for other in training.gather(sft)):
        raise ValueError("Ranks loaded different SFT adapters")
    return sft


def _calibration_sources(seed, train_blocks):
    schedule = stratified_rloo_schedule(seed=seed, train_blocks=train_blocks)
    categories = ("valid_recall", "expired_recall", "alternate_or_failover",
                  "valid_exception", "expired_x_only")
    return [next(g for g in schedule if g.category == name and g.record.traffic == traffic)
            for traffic, subset in (("short", categories[:4]), ("dense", (*categories[:3], categories[-1])))
            for name in subset]


def _calibration_identity(sft, max_new_tokens):
    return dict(arm=sft["arm"], protocol=PROTOCOL, renderer_version=RENDERER_VERSION,
                adapter_sha256=sft["adapter_sha256"], b0_sha256=sft["b0_sha256"],
                seed=sft["seed"], synthetic=sft["synthetic"], max_new_tokens=max_new_tokens)


def calibrate_temp(arm, *, output_dir, sft_adapter=None, model=DEFAULT_MODEL, bundle=None,
                   train_blocks=TRAIN_BLOCKS, temperatures=(.60, .75), temperature=_TEMPERATURE,
                   precision="fp16", seed=0, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS, b0_report=None,
                   prior_gpu_hours=DEFAULT_PRIOR_GPU_HOURS, allow_unpinned_model=False):
    """Pair temperatures on the same eight TRAIN recall prefixes and sibling RNG streams."""
    report = _qualification(arm, b0_report, prior_gpu_hours, allow_unpinned_model,
                            train_blocks=train_blocks, precision=precision, seed=seed, post_stage2=True)
    with training.sync_errors():
        temperatures = tuple(temperatures)
        if temperature not in temperatures:
            raise ValueError("The selected common temperature must be measured")
        if report:
            if temperatures != (.60, .75) or max_new_tokens != DEFAULT_ROLLOUT_MAX_NEW_TOKENS:
                raise ValueError("Calibration settings differ from the priced workload")
            _check_budget(prior_gpu_hours, report, 4 * 64 / report["sampled_episodes_per_sec"] / 3600)
        sources = _calibration_sources(seed, train_blocks)
        output_dir = Path(output_dir)
    _require_consensus((temperatures, temperature, max_new_tokens), "temperature calibration settings")
    bundle = _backbone(bundle, model, precision, seed, allow_unpinned_model)
    sft = _sft_source(bundle, sft_adapter or output_dir / "step_0", arm, report,
                      seed, allow_unpinned_model, training_mode=False)
    rows = {}
    for candidate in temperatures:
        _, groups = _sample_groups(bundle, arm, sources, 4, candidate, seed, max_new_tokens)
        metrics = [row for row, _ in groups]
        rows[f"{candidate:.2f}"] = dict(_group_stats(metrics), groups=metrics)
    with training.sync_errors():
        result = dict(_calibration_identity(sft, max_new_tokens), temperatures=rows, selected_temperature=temperature)
        result["report_sha256"] = _digest(result)
    _require_consensus(result["report_sha256"], "temperature calibration report")
    _write(output_dir / "temp_calibration.json", result)
    return result


def _temperature_provenance(report, temperature, sft, train_blocks, max_new_tokens):
    """Validate the diagnostics and bind the measured choice to this SFT adapter."""
    if report is None and sft["synthetic"]:
        return dict(temperature=_TEMPERATURE if temperature is None else temperature,
                    temperature_source="default" if temperature is None else "explicit_override",
                    temp_calibration_sha256=None)
    try:
        payload = {k: v for k, v in report.items() if k != "report_sha256"}
        selected = report["selected_temperature"]
        if (report["report_sha256"] != _digest(payload)
                or any(report[k] != v for k, v in _calibration_identity(sft, max_new_tokens).items())
                or selected not in (.60, .75) or set(report["temperatures"]) != {"0.60", "0.75"}):
            raise ValueError
        sources = _calibration_sources(sft["seed"], train_blocks)
        for row in report["temperatures"].values():
            groups = row["groups"]
            if any(row[k] != v for k, v in _group_stats(groups).items()):
                raise ValueError
            for group, src in zip(groups, sources, strict=True):
                if (group["world_id"] != src.record.world_id or group["start_episode"] != src.t
                        or group["category"] != src.category or group["traffic"] != src.record.traffic
                        or group["sibling_count"] != 4 or group["sampled_episodes"] != 4
                        or group["all_tied"] is not (group["nonzero_advantages"] == 0)
                        or group["all_returns_tied"] is not (group["return_spread"] == 0)):
                    raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError("Invalid temperature calibration report for this SFT checkpoint") from exc
    if temperature is not None and temperature != selected:
        raise ValueError("Explicit temperature conflicts with the calibration report")
    return dict(temperature=selected, temperature_source="calibration_report",
                temp_calibration_sha256=report["report_sha256"])


def _anchors(data, grammar, seed, count):
    """Draw arm-native CE anchors across discovery, recall and recovery."""
    rng = Random(seed)
    pools = [[row for row in data.sft_rows if row.bank == bank] for bank in "ABBC"]
    pools = [p for p in pools if p]
    return _supervision(grammar, [rng.choice(pools[i % len(pools)]) for i in range(count)], ())[0]


def train_g2a_rloo(arm, *, output_dir, sft_adapter=None, model=DEFAULT_MODEL, dataset_path=None,
                   bundle=None, train_blocks=TRAIN_BLOCKS, sft_rows=_SFT_ROWS, pref_pairs=_PREF_PAIRS,
                   updates=8, groups_per_update=4, group_size=4, lr=3e-6, kl_coef=.01,
                   length_norm=64, sft_anchor_weight=.10, temperature=None, temp_calibration_report=None,
                   max_grad_norm=1., precision="fp16", seed=0, replay_micro_batch_size=1,
                   b0_report=None, stage2_report=None,
                   prior_gpu_hours=DEFAULT_PRIOR_GPU_HOURS, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
                   allow_unpinned_model=False):
    """Train from the matched SFT reference with realized, undiscounted Task B suffixes."""
    started = time.perf_counter()
    report = _qualification(arm, b0_report, prior_gpu_hours, allow_unpinned_model,
                            train_blocks=train_blocks, precision=precision, seed=seed, post_stage2=True)
    with training.sync_errors():
        if (not 1 <= groups_per_update <= 4 or group_size < 2
                or type(replay_micro_batch_size) is not int or replay_micro_batch_size < 1
                or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_GEN_TOKENS
                or not 0 < length_norm < math.inf or not 0 <= kl_coef < math.inf
                or not 0 <= sft_anchor_weight < math.inf
                or (temperature is not None and not 0 < temperature < math.inf)):
            raise ValueError("Invalid RLOO configuration")
        settings = (updates, groups_per_update, group_size, lr, kl_coef, length_norm, sft_anchor_weight,
                    max_new_tokens, max_grad_norm, replay_micro_batch_size)
        if report:
            if settings != (8, 4, 4, 3e-6, .01, 64, .10, 96, 1., report["replay_micro_batch_size"]):
                raise ValueError("RLOO settings disagree with the qualified schedule")
            _check_budget(prior_gpu_hours, report, 4 * updates * 44 / report["sampled_episodes_per_sec"] / 3600)
        output_dir = Path(output_dir)
        step_zero = output_dir / "step_0"
    bundle = _backbone(bundle, model, precision, seed, allow_unpinned_model)
    sft = _sft_source(bundle, sft_adapter or step_zero, arm, report, seed, allow_unpinned_model, training_mode=True)
    with training.sync_errors():
        stage2, stage2_sha256 = _read_report(stage2_report), None
        amended = (report or {}).get("budget_scope") == "tranche_b1_early_stop"
        if amended:
            from .neural_eval import _digest as stage_digest

            # _sft_source authenticated the embedded failure at the actual adapter root.
            stage2_sha256 = stage_digest(stage2)
            if stage2_sha256 != stage_digest(report["amended_failed_stage2"]):
                raise ValueError("RLOO requires the exact failed Stage 2 report priced by Tranche B1")
        elif stage2 is not None or not allow_unpinned_model:
            from .neural_eval import _digest as stage_digest, _stage2_authorized, validate_stage2_report
            if not stage2 or not validate_stage2_report(stage2, arm, sft):
                raise ValueError("RLOO requires the matching passing Stage 2 report")
            stage2_sha256 = stage_digest(stage2)
            if report and "tranche_b_of" in report:
                if stage2_sha256 != stage_digest(report["passing_stage2"]):
                    raise ValueError("RLOO requires the Stage 2 report priced by Tranche B")
                if not allow_unpinned_model and not _stage2_authorized(
                        stage2, bundle.adapter_path.parent.parent.parent):
                    raise ValueError("RLOO requires an authenticated passing Stage 2 report")
        if temp_calibration_report is None and not allow_unpinned_model:
            temp_calibration_report = bundle.adapter_path.parent.parent / "temp_calibration.json"
        calibration = _temperature_provenance(_read_report(temp_calibration_report), temperature, sft,
                                               train_blocks, max_new_tokens)
        temperature = calibration["temperature"]
        copy_sft = step_zero.resolve() != bundle.adapter_path.parent.resolve()
        bundle.model.train()
    _require_consensus((stage2_sha256, calibration, copy_sft, settings),
                       "RLOO qualification, calibration or checkpoint copy")
    data, identity = _dataset(arm, bundle.tokenizer, dataset_path, train_blocks, sft_rows, pref_pairs,
                              seed, report, allow_unpinned_model)
    with training.sync_errors():
        if any(sft[k] != v for k, v in identity.items()):
            raise ValueError("RLOO requires the original SFT bank")
        schedule = stratified_rloo_schedule(updates=updates, train_blocks=train_blocks, seed=seed)
        anchors = _anchors(data, _grammar(bundle), seed, updates * groups_per_update)
        optim = training.make_optimizer(bundle, lr, updates)
    if copy_sft:
        _copy_sft_checkpoint(bundle.adapter_path, step_zero)
    config = dict(sft, stage="rloo", stage2_sha256=stage2_sha256, **calibration,
                  updates=updates, groups_per_update=groups_per_update, group_size=group_size,
                  kl_coef=kl_coef, sft_lr=sft["lr"], lr=lr, length_norm=length_norm,
                  max_new_tokens=max_new_tokens, replay_micro_batch_size=replay_micro_batch_size,
                  max_grad_norm=max_grad_norm, sft_anchor_weight=sft_anchor_weight, seed=seed,
                  warmup_steps=0, schedule="cosine")
    if amended or (report and "tranche_b_of" in report):
        config.update(sft_b0_sha256=sft["b0_sha256"], b0_sha256=report["b0_sha256"])
    if amended:
        config["stage2_exception_applied"] = True
    steps, groups, memory = [], [], {}
    with training.monitor(bundle.device, memory):
        for index in range(updates):
            sources = schedule[4 * index:4 * index + groups_per_update]
            batch = anchors[index * groups_per_update:(index + 1) * groups_per_update]
            step = index + 1
            stats, logs = _rloo_step(
                bundle, arm, optim, sources, batch, step=step, seed=seed, group_size=group_size,
                kl_coef=kl_coef, length_norm=length_norm, sft_anchor_weight=sft_anchor_weight,
                temperature=temperature, max_grad_norm=max_grad_norm,
                replay_micro_batch_size=replay_micro_batch_size, max_new_tokens=max_new_tokens)
            stats["nvml_peak_gib"] = _global_peak(memory)
            steps.append(stats)
            groups.extend(logs)
            _write(output_dir / "rloo_groups.json", groups)
            if step in (updates // 2, updates):
                stamp = _publish(output_dir / f"step_{step}", bundle, optim,
                                 dict(config, rloo_updates=step, step=step), step=step,
                                 epoch=0, cursor=len(groups), steps=steps)
    result = dict(stamp, **_group_stats(groups), steps=steps, groups=groups,
                  full_world_groups=updates, prefix_groups=updates * (groups_per_update - 1),
                  nvml_peak_gib=_global_peak(memory), elapsed_seconds=max(training.gather(time.perf_counter() - started)))
    _write(output_dir / "rloo_report.json", result)
    return result


def _audit_teachers(data, grammar):
    """Test every label and preference branch, including the tokenizer stop token."""
    maximum = memory = actions = longest = 0
    seen, checked = {}, {}
    for row in (*data.sft_rows, *data.preference_pairs):
        _check_deadline()
        labels = (row.action_text,) if hasattr(row, "action_text") else (row.chosen, row.rejected)
        if seen.setdefault(row.prompt_text, labels[0]) != labels[0]:
            raise ValueError("Conflicting labels on the same public prompt")
        _, prefix = encode_g2a_prompt(grammar.tokenizer, row.prompt_text)
        maximum = max(maximum, len(prefix))
        memory = max(memory, len(_encode(grammar.tokenizer, row.prompt_text.splitlines()[-1])))
        for text in labels:
            actions += 1
            if text not in checked:
                _, tokens = _label(grammar, prefix, text)
                if any(tokens[i] not in grammar._allowed_for(state)
                       for state, i in _actor_cursors(grammar, tokens)):
                    raise ValueError("Teacher token masked out during replay")
                checked[text] = len(tokens)
            longest = max(longest, checked[text])
    return dict(_identity(data), teacher_actions=actions, teacher_inclusion=True, prefix_conflicts=0,
                prompt_overflows=0, max_prompt_tokens=maximum, max_memory_tokens=memory, max_action_tokens=longest,
                sft_rows=len(data.sft_rows), pref_pairs=len(data.preference_pairs),
                train_worlds=data.audit["worlds"], generic_teacher_parity=data.audit.get("generic_teacher_parity"),
                generic_parity_worlds=data.audit.get("generic_parity_worlds"))


def _bank_checks(audits):
    generic = audits["graph_generic_hist"]
    return dict(teacher_inclusion=all(a["teacher_inclusion"] is True and a["prefix_conflicts"] == 0
                                      for a in audits.values()),
                prompt_budget=all(0 < a["max_prompt_tokens"] <= MAX_PROMPT_TOKENS and a["prompt_overflows"] == 0
                                  and 0 < a["max_action_tokens"] <= DEFAULT_ROLLOUT_MAX_NEW_TOKENS
                                  for a in audits.values()),
                full_datasets=all((a["sft_rows"], a["pref_pairs"], a["teacher_actions"], a["train_worlds"])
                                  == (_SFT_ROWS, _PREF_PAIRS, _SFT_ROWS + 2 * _PREF_PAIRS, 512)
                                  for a in audits.values()) and len({a["world_ids_sha256"] for a in audits.values()}) == 1,
                memory_cap_192=all(0 < a["max_memory_tokens"] <= MAX_MEMORY_TOKENS for a in audits.values()),
                generic_teacher_parity=generic["generic_teacher_parity"] is True
                and generic["generic_parity_worlds"] == generic["train_worlds"])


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


def _canary_sft(bundle, data, path, micro_batch_size):
    import torch

    batch_size, updates = _SFT_BATCH, _CANARY_SFT_UPDATES
    with training.sync_errors():
        rows = _canary_rows(data.sft_rows, batch_size, updates)
        examples, prefs = _supervision(_grammar(bundle), rows, data.preference_pairs[:_PAIRS_PER_UPDATE * updates])
        optim = _sft_optimizer(bundle, 1e-4, _SFT_ROWS // batch_size, _CANARY_WARMUP)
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
                         step=step, warmup_steps=_CANARY_WARMUP, micro_batch_size=micro_batch_size)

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
    control, elapsed = _timed(bundle, lambda: update(2))
    seconds += elapsed
    uninterrupted = state()
    saved = training.load_checkpoint(path, bundle, *optim, manifest_digest=digest, expected_stage=stage)
    restored = state() == before and saved["global_step"] == 1 and saved["dataset_cursor"] == batch_size
    resumed = update(2)
    parity = (state() == uninterrupted and restored and control == resumed
              and before[0] != uninterrupted[0])
    parity = all(training.gather(parity))
    for step in range(3, updates + 1):
        last, elapsed = _timed(bundle, lambda: update(step))
        seconds += elapsed
    return dict(sft_seconds=seconds, sft_rows_per_sec=updates * batch_size / seconds,
                sft_updates=updates, sft_rows=updates * batch_size, sft_first_overflow_skips=first["overflow_skips"],
                ce_grad_norm=first["ce_grad_norm"], pref_grad_norm=first["pref_grad_norm"],
                sft_grad_norm=first["grad_norm"], sft_scale=first["scale"],
                last_ce_grad_norm=last["ce_grad_norm"], last_pref_grad_norm=last["pref_grad_norm"],
                last_sft_grad_norm=last["grad_norm"],
                last_effective_design_b_weight=last["effective_design_b_weight"],
                last_pref_to_ce_grad_ratio=last["pref_grad_norm"] / max(last["ce_grad_norm"], 1e-12),
                overflow_recovery=skipped and 0 < first["grad_norm"] < math.inf, checkpoint_parity=parity)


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


def _isolation_audit(source, arm, tokenizer):
    """A required failover forces both a binding change and a successful law write."""
    root = source.restore(arm, tokenizer)
    initial = root.persistent_fingerprint(), root.render_prompt(), root.journal
    mutated, *others = [root.clone() for _ in range(4)]
    advance_teacher_episode(mutated, arm_teacher(arm))
    events = mutated.journal[len(initial[2]):]
    writes = {e.reply.op for e in events if e.reply and e.reply.value is True}
    if not {"R", "L"} <= writes:
        raise RuntimeError("Isolation witness did not exercise both writes")
    leaks = sum((s.persistent_fingerprint(), s.render_prompt(), s.journal) != initial
                for s in (root, *others))
    return leaks, sum(s.replay_mismatches() for s in (root, mutated, *others))


def _greedy_batch(bundle, arm, records, *, max_new_tokens):
    sessions = [G2aV3NeuralSession(r.world, arm, bundle.tokenizer) for r in records]
    for session in sessions:
        _advance_world(session)
    while active := [s for s in sessions if s.ep is not None]:
        turns = _live_turns(bundle, active, greedy=True, return_logprobs=False, max_new_tokens=max_new_tokens)
        for session, turn in zip(active, turns, strict=True):
            _apply_turn(session, turn)
            _advance_world(session)
    return (sum(len(s.world_scores) for s in sessions), sum(s.prompt_overflows for s in sessions),
            sum(s.replay_mismatches() for s in sessions))


def _eval_sample(worlds):
    # Each contiguous quartet gives one world per rank after striding.
    sample = []
    for motif in sorted({w.motif for w in worlds}):
        for traffic in ("short", "dense"):
            sample.extend([w for w in worlds if w.motif == motif and w.traffic == traffic][:4])
    if len({w.world_id for w in sample}) != _CANARY_EVAL_WORLDS:
        raise ValueError("B0 evaluation requires four distinct worlds per motif and traffic level")
    for w in sample:
        _require_train_v3(w)
    return sample


def _audit_banks(directory, bundle, train_blocks, seed, synthetic):
    """Shard deterministic regeneration across ranks and verify local copies by digest."""
    local, banks = {}, {}
    with training.sync_errors():
        grammar = _grammar(bundle)
        for i, name in enumerate(NEURAL_ARMS):
            data = banks[name] = load_g2a_dataset(_bank_path(directory, name))
            if i % training.world_size() != training.rank():
                continue
            _check_bank(data, name, bundle.tokenizer, train_blocks, synthetic)
            if not synthetic:
                rebuilt = build_g2a_training_datasets(name, train_blocks=train_blocks, seed=seed,
                                                       tokenizer=bundle.tokenizer)
                if rebuilt != data:
                    raise ValueError(f"Prebuilt bank differs from TRAIN regeneration for {name}")
            local[name] = _audit_teachers(data, grammar)
    audits = {name: row for shard in training.gather(local) for name, row in shard.items()}
    with training.sync_errors():
        for arm, bank in banks.items():
            if any(audits[arm][k] != v for k, v in _identity(bank).items()):
                raise ValueError("Workers disagree on bank digests")
    return audits, banks


def _measure_arm(bundle, data, directory, sources, evaluation, micro_batch_size,
                 eval_batch_size, replay_micro_batch_size, max_new_tokens, seed):
    arm = data.arm
    rank, size = training.rank(), training.world_size()
    with training.sync_errors():
        leaks, mismatches = _isolation_audit(next(g for g in sources if g.category == "alternate_or_failover"),
                                            arm, bundle.tokenizer)
        rows = _canary_rows(data.sft_rows, 4, 1)
        anchors = _supervision(_grammar(bundle), rows, ())[0]
        prompts = [data.sft_rows[i % len(data.sft_rows)].prompt_text for i in range(rank, 32, size)]
        longest = sorted(data.sft_rows[rank::size], key=lambda row: len(row.prompt_text), reverse=True)
        stress_prompts = [longest[i % len(longest)].prompt_text for i in range(eval_batch_size)]
        local = evaluation[rank::size]

    def prefill():
        with training.sync_errors():
            g2a_generate_batch(bundle, prompts, greedy=True, return_logprobs=False, max_new_tokens=1)
            return sum(len(encode_g2a_prompt(bundle.tokenizer, p)[1]) for p in prompts)

    tokens, prefill_seconds = _timed(bundle, prefill)
    prefill_tokens = sum(training.gather(tokens))
    sft = _canary_sft(bundle, data, directory / f"b0_sft_{arm}.pt", micro_batch_size)
    with training.sync_errors():
        _set_reference(bundle)
        optim = training.make_optimizer(bundle, 3e-6, 8)
    timing = {}
    (stats, groups), seconds = _timed(bundle, lambda: _rloo_step(
        bundle, arm, optim, sources, anchors, step=1, seed=seed, max_new_tokens=max_new_tokens,
        replay_micro_batch_size=replay_micro_batch_size, timing=timing))
    del optim

    def evaluate():
        with training.sync_errors():
            batches = [_greedy_batch(bundle, arm, local[i:i + eval_batch_size], max_new_tokens=max_new_tokens)
                       for i in range(0, len(local), eval_batch_size)]
            return tuple(map(sum, zip(*batches))) if batches else (0, 0, 0)

    def stress_decode():
        # Check cached completion on long prompts separately from whole-world timing.
        with training.sync_errors():
            stats = {}
            g2a_generate_batch(bundle, stress_prompts, greedy=True, return_logprobs=False,
                               max_new_tokens=max_new_tokens, decode_stats=stats)
            return stats

    decoded, decode_seconds = _timed(bundle, stress_decode)
    decoded_by_rank = training.gather(decoded)
    result, eval_seconds = _timed(bundle, evaluate)
    episodes, overflows, errors = map(sum, zip(*training.gather(result)))
    probe_leaks, probe_errors = map(sum, zip(*training.gather((leaks, mismatches))))
    return dict(sft, **timing, rloo=stats, groups=groups, prefill_seconds=prefill_seconds,
                prefill_tokens=prefill_tokens, prefill_tokens_per_sec=prefill_tokens / prefill_seconds,
                cached_decode_seconds=decode_seconds, cached_decode_by_rank=decoded_by_rank,
                rloo_seconds=seconds, sampled_episodes_per_sec=stats["sampled_episodes"] / seconds,
                eval_episodes=episodes, eval_seconds=eval_seconds, eval_episodes_per_sec=episodes / eval_seconds,
                sibling_leaks=probe_leaks + sum(g["sibling_leaks"] for g in groups),
                budget_version_mismatches=errors + probe_errors + sum(g["budget_version_mismatches"] for g in groups),
                rollout_prompt_overflows=overflows + sum(g["prompt_overflows"] for g in groups))


_STAGED_ACCOUNTING = {"budget_scope", "budget_amendment", "eval_rate_cap", "effective_eval_episodes_per_sec",
                      "contingency_factor", "lineage_v2_episodes", "lineage_flip_v2_episodes"}


def _projection(report):
    """Price each workload at the slowest separately observed aggregate four-rank rate."""
    profiles = report["arm_measurements"].values()
    rates = {key: min(row[key] for row in profiles)
             for key in ("sft_rows_per_sec", "sampled_episodes_per_sec", "eval_episodes_per_sec")}
    post_stage2 = "tranche_b_of" in report
    diag_only = "tranche_d_of" in report
    continuation = ("extension_of" in report and not post_stage2 and not diag_only
                    and report.get("budget_scope") not in (*TRANCHE_B_SCOPES, "tranche_c1_attr"))
    projected = project_v3_gpu_hours(
        report["elapsed_seconds"], rates["sft_rows_per_sec"], rates["sampled_episodes_per_sec"],
        rates["eval_episodes_per_sec"], prior_gpu_hours=report["prior_gpu_hours"],
        v3_origin_gpu_hours=report["v3_origin_gpu_hours"], continuation=continuation,
        sft_epochs=report["sft_epochs"], gpu_hour_cap=report["gpu_hour_cap"],
        v3_incremental_cap=report["v3_incremental_cap"],
        budget_scope=report.get("budget_scope", "full_campaign"),
        budget_amendment=report.get("budget_amendment"), eval_rate_cap=report.get("eval_rate_cap"),
        contingency_factor=report.get("contingency_factor", 1.0),
        include_lineage_v2=report.get("include_lineage_v2", False),
        include_lineage_flip_v2=report.get("include_lineage_flip_v2", False), tranche_b_post_stage2=post_stage2)
    # Preserve the original parent digest when repricing a pre-amendment full campaign.
    if _STAGED_ACCOUNTING.isdisjoint(report):
        for field in _STAGED_ACCOUNTING:
            projected.pop(field)
    elif "include_lineage_flip_v2" not in report and "lineage_flip_v2_episodes" not in report:
        # The frozen A and A2 parents already used staged accounting before flip v2 existed.
        projected.pop("lineage_flip_v2_episodes")
    return dict(rates, stage2_repeat_episodes=3 * 64 * H if continuation else 0, **projected)


def _cached_decode_ok(report, measurement):
    """Only the first token of each row may come from prefill on a production rank."""
    ranks = measurement["cached_decode_by_rank"]
    return (measurement["cached_decode_seconds"] > 0 and len(ranks) == report["world_size"]
            and all(r["rows"] == r["completed"] == report["eval_batch_size"]
                    and 2 * r["rows"] <= r["tokens"] <= report["max_new_tokens"] * r["rows"]
                    and (report["synthetic"] or r["cached_tokens"] == r["tokens"] - r["rows"])
                    for r in ranks))


def _measurement_checks(report):
    rows = report["arm_measurements"].values()
    checks = _bank_checks(report["datasets"])
    checks["prompt_budget"] &= all(m["rollout_prompt_overflows"] == 0 for m in rows)
    checks.update(
        overflow_recovery=all(m["overflow_recovery"] is True for m in rows),
        checkpoint_parity=all(m["checkpoint_parity"] is True for m in rows),
        sibling_isolation=all(m["sibling_leaks"] == 0 for m in rows),
        budget_version_replay=all(m["budget_version_mismatches"] == 0 for m in rows),
        canary_workload=all(
            m["sft_updates"] == _CANARY_SFT_UPDATES and m["sft_rows"] == _CANARY_SFT_UPDATES * _SFT_BATCH
            and m["eval_episodes"] == _CANARY_EVAL_WORLDS * H
            and m["rloo"]["sampled_episodes"] == 44 and len(m["groups"]) == 4
            and _cached_decode_ok(report, m)
            and m["prefill_tokens_per_sec"] == m["prefill_tokens"] / m["prefill_seconds"] > 0
            and m["sft_rows_per_sec"] == m["sft_rows"] / m["sft_seconds"] > 0
            and m["sampled_episodes_per_sec"] == 44 / m["rloo_seconds"] > 0
            and m["eval_episodes_per_sec"] == m["eval_episodes"] / m["eval_seconds"] > 0
            and m["rollout_seconds"] > 0 and m["replay_update_seconds"] > 0 for m in rows),
        logprob_replay=all(_replay_ok(m["rloo"], fp32=report["precision"] == "torch.float32")
                           and all(g["tokens"] for g in m["groups"]) for m in rows),
    )
    return checks


_EXTENSION_FIELDS = {"extension_of", "initial_prior_gpu_hours", "failed_stage2", "restart_sha256_by_arm"}
_TRANCHE_B_FIELDS = {"tranche_b_of", "passing_stage2", "measured_eval_eps_per_sec", "include_lineage_v2"}
_TRANCHE_D_FIELDS = {"tranche_d_of", "tranche_a_report", "measured_eval_eps_per_sec", "include_lineage_v2",
                     "include_lineage_flip_v2", "diagnostic_checkpoints"}
_SPLIT_B_FIELDS = {"tranche_b1_of", "tranche_b2_of", "tranche_b3_of", "amended_failed_stage2",
                   "b1_eval_of", "b1_checkpoints", "b1_spent_gpu_hours",
                   "tranche_b1_report", "tranche_b2_report", "stage2_exception", "gate_d_b0_report",
                   "stage3_prefix_sha256", "stage3_sha256", "intervening_ledger"}
_TRANCHE_C1_FIELDS = {"tranche_c1_of", "tranche_b1_eval_report", "failed_stage3_prefix_sha256",
                      "c1_checkpoints", "b1_eval_spent_gpu_hours"}


def _qualified_micro_batches(micro_batch_size, replay_micro_batch_size):
    return (type(micro_batch_size) is int and micro_batch_size in (1, 2, 4)
            and (_SFT_BATCH // 4) % micro_batch_size == 0
            and type(replay_micro_batch_size) is int and replay_micro_batch_size in (1, 2, 4))


def validate_b0_report(report) -> bool:
    """Recompute workload, both budget gates and the content digest before training."""
    try:
        if (not isinstance(report, Mapping)
                or report["b0_sha256"] != _digest({k: v for k, v in report.items() if k != "b0_sha256"})):
            return False
        scope = report.get("budget_scope", "full_campaign")
        if scope == "tranche_c1_attr" or _TRANCHE_C1_FIELDS.intersection(report):
            if scope != "tranche_c1_attr" or not _TRANCHE_C1_FIELDS.issubset(report):
                return False
            expected = _reconstruct_tranche_c1(
                report["tranche_b1_eval_report"], report["intervening_ledger"],
                report["failed_stage3_prefix_sha256"], report["c1_checkpoints"],
                prior_gpu_hours=report["prior_gpu_hours"],
                measured_eval_eps_per_sec=report["measured_eval_eps_per_sec"],
                gpu_hour_cap=report["gpu_hour_cap"], v3_incremental_cap=report["v3_incremental_cap"],
                budget_amendment=report["budget_amendment"], contingency_factor=report["contingency_factor"],
                code_revision=report["code_revision"], authorization_signature=report["authorization_signature"])
            return report["b0_sha256"] == expected["b0_sha256"]
        if scope in TRANCHE_B_SCOPES or _SPLIT_B_FIELDS.intersection(report):
            expected = _reconstruct_split_b(report)
            return report["b0_sha256"] == expected["b0_sha256"]
        if scope == "tranche_d_diag" or "tranche_d_of" in report or "diagnostic_checkpoints" in report:
            if not _TRANCHE_D_FIELDS.issubset(report):
                return False
            expected = _reconstruct_tranche_d(
                report["tranche_a_report"], report["diagnostic_checkpoints"],
                prior_gpu_hours=report["prior_gpu_hours"], gpu_hour_cap=report["gpu_hour_cap"],
                measured_eval_eps_per_sec=report["measured_eval_eps_per_sec"],
                v3_incremental_cap=report["v3_incremental_cap"], budget_amendment=report["budget_amendment"],
                contingency_factor=report["contingency_factor"], include_lineage_v2=report["include_lineage_v2"],
                include_lineage_flip_v2=report["include_lineage_flip_v2"])
            return report["b0_sha256"] == expected["b0_sha256"]
        if _TRANCHE_B_FIELDS.intersection(report):
            # Rebuild from the original evidence, including its rates, banks and schedule.
            expected = _reconstruct_tranche_b(
                report["tranche_a_report"], report["passing_stage2"], prior_gpu_hours=report["prior_gpu_hours"],
                measured_eval_eps_per_sec=report["measured_eval_eps_per_sec"], gpu_hour_cap=report["gpu_hour_cap"],
                v3_incremental_cap=report["v3_incremental_cap"], budget_amendment=report["budget_amendment"],
                contingency_factor=report["contingency_factor"], include_lineage_v2=report["include_lineage_v2"])
            return report["b0_sha256"] == expected["b0_sha256"]
        if scope == "tranche_a2_stage2" or "tranche_a_report" in report:
            expected = _tranche_a2_report(
                report["tranche_a_report"], report["failed_stage2"], report["restart_sha256_by_arm"],
                prior_gpu_hours=report["prior_gpu_hours"], gpu_hour_cap=report["gpu_hour_cap"],
                v3_incremental_cap=report["v3_incremental_cap"], budget_amendment=report["budget_amendment"],
                eval_rate_cap=report["eval_rate_cap"], contingency_factor=report["contingency_factor"])
            return report["b0_sha256"] == expected["b0_sha256"]
        if scope == "full_campaign" and report.get("budget_amendment") is not None:
            return False
        if scope == "tranche_a_stage2":
            _require_tranche_a_eval_rate_cap(report.get("eval_rate_cap"))
        if ("error" in report or report["B0_CANARY_PASS"] is not True
                or report["synthetic"] is not False or report["protocol"] != PROTOCOL
                or report["renderer_version"] != RENDERER_VERSION or report["model_digests"] != LOCKED_G0_DIGESTS
                or report["world_size"] != 4 or report["precision"] != "torch.float16"
                or report["replay_tolerance"] != REPLAY_MAX_TOLERANCE
                or report["replay_p95_tolerance"] != REPLAY_P95_TOLERANCE
                or report["max_new_tokens"] != DEFAULT_ROLLOUT_MAX_NEW_TOKENS
                or report["eval_batch_size"] != 8
                or not _qualified_micro_batches(report["micro_batch_size"], report["replay_micro_batch_size"])
                or report["prior_gpu_hours"] < DEFAULT_PRIOR_GPU_HOURS
                or report["v3_origin_gpu_hours"] != DEFAULT_PRIOR_GPU_HOURS
                or set(report["datasets"]) != set(NEURAL_ARMS) or set(report["arm_measurements"]) != set(NEURAL_ARMS)
                or set(report["checks"]) != B0_REQUIRED_CHECKS or not _four_gpu_profile(report["cards"])
                or any(v is not True for v in report["checks"].values())):
            return False
        peaks = report["nvml_peak_gib_by_rank"]
        if (len(peaks) != 4 or max(peaks) != report["nvml_peak_gib"]
                or not all(0 < p <= 9.50 for p in peaks)):
            return False
        for arm, bank in report["datasets"].items():
            for name in ("dataset_sha256", "preference_sha256", "world_ids_sha256"):
                if not re.fullmatch("[a-f0-9]{64}", bank[name]) or report[name][arm] != bank[name]:
                    return False
        if report["sft_epochs"] == 2:
            from .neural_eval import validate_failed_stage2

            parent = {k: v for k, v in report.items() if k not in _EXTENSION_FIELDS}
            parent.update(b0_sha256=report["extension_of"], sft_epochs=1,
                          prior_gpu_hours=report["initial_prior_gpu_hours"])
            parent.update(_projection(parent))
            restarts = report["restart_sha256_by_arm"]
            if (not validate_b0_report(parent) or report["prior_gpu_hours"] < parent["prior_gpu_hours"]
                    or set(restarts) != set(NEURAL_ARMS)
                    or not all(re.fullmatch("[a-f0-9]{64}", v) for v in restarts.values())
                    or not validate_failed_stage2(report["failed_stage2"], parent)):
                return False
        elif report["sft_epochs"] != 1 or _EXTENSION_FIELDS.intersection(report):
            return False
        projected = _projection(report)
        return (all(_measurement_checks(report).values()) and projected["budget_ok"] is True
                and all(report[k] == v for k, v in projected.items()))
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
        return False


def _sft_resume_source(path, arm, stage2=None, *, expected_epochs=1):
    """Verify screened epoch boundaries on CPU. Unscreened partial runs resume via _resume_sft."""
    from .neural_eval import _checkpoint

    if type(expected_epochs) is not int or expected_epochs not in (1, 2):
        raise ValueError("Expected one or two SFT epochs")
    expected_updates = 256 * expected_epochs
    path, stamp, state = _read_checkpoint(path, arm, "sft")
    if stage2 is not None and (
            path.parent.name != "step_0" or path.name != "checkpoint.pt"
            or stage2["checkpoints"][arm] != _checkpoint(stamp)
            or stamp["epochs"] != expected_epochs or stamp["sft_target_updates"] != expected_updates
            or state["global_step"] != expected_updates or len(state["rng"]) != 4
            or (state["epoch"], state["dataset_cursor"]) != (expected_epochs, 0)
            or state["scheduler"]["last_epoch"] != expected_updates
            or len(state["extra"]["steps"]) != expected_updates
            or any(row["step"] != i for i, row in enumerate(state["extra"]["steps"], 1))):
        raise ValueError(f"Expected the completed {expected_updates}-update step_0 screened for {arm}")
    return path, stamp, state["restart_sha256"]


def _extension_restarts(checkpoint_root, stage2):
    return {arm: _sft_resume_source(Path(checkpoint_root) / arm / "step_0", arm, stage2, expected_epochs=1)[2]
            for arm in NEURAL_ARMS}


def reprice_sft_extension(report, *, checkpoint_root, stage2_report, prior_gpu_hours):
    """Verify a failed 256-update screen and price the remaining matched campaign."""
    from .neural_eval import _canonical, validate_failed_stage2

    with training.sync_errors():
        report = _read_report(report)
        _require_full_campaign(report)
        if not validate_b0_report(report) or report["sft_epochs"] != 1 or "tranche_b_of" in report:
            raise ValueError("Extension requires the original passing 256-update B0 report")
        _check_budget(prior_gpu_hours, report)
        stage2 = _read_report(stage2_report)
        if not validate_failed_stage2(stage2, report):
            raise ValueError("Extension requires the matching failed Stage 2 qualification")
        restarts = _extension_restarts(checkpoint_root, stage2)
        extension = dict(report, extension_of=report["b0_sha256"], sft_epochs=2,
                         initial_prior_gpu_hours=report["prior_gpu_hours"], prior_gpu_hours=prior_gpu_hours,
                         failed_stage2=json.loads(_canonical(stage2)), restart_sha256_by_arm=restarts)
        extension.pop("b0_sha256")
        extension.update(_projection(extension))
        _check_budget(prior_gpu_hours, report, extension["projected_incremental_gpu_hours"])
        extension["b0_sha256"] = _digest(extension)
        if not validate_b0_report(extension):
            raise ValueError("Invalid matched extension evidence")
    _require_consensus(extension["b0_sha256"], "matched extension and failed Stage 2 report")
    return extension


def _check_tranche_parent(parent, prior_gpu_hours, *, for_a2):
    """Charge at least the canary or the repeated screen since the parent's opening ledger."""
    scope = parent.get("budget_scope") if isinstance(parent, Mapping) else None
    if (scope not in ("tranche_a_stage2", "tranche_a2_stage2") or "tranche_b_of" in parent
            or (for_a2 and (scope != "tranche_a_stage2" or "extension_of" in parent))
            or not validate_b0_report(parent)):
        raise ValueError("Repricing requires a passing Tranche A Stage-2-only B0 for the requested tranche")
    _check_budget(prior_gpu_hours, parent)
    prior = parent["prior_gpu_hours"]
    if scope == "tranche_a_stage2":
        if prior_gpu_hours < prior + 4 * parent["elapsed_seconds"] / 3600:
            raise ValueError("The ledger must include the completed Tranche A canary")
    else:
        screen_seconds = 3 * 64 * H / parent["eval_episodes_per_sec"]
        if prior_gpu_hours <= prior or prior_gpu_hours < prior + 4 * screen_seconds / 3600:
            raise ValueError("Tranche B ledger must include the completed Tranche A2 Stage 2 screen")


def _price_amendment(parent, **terms):
    result = dict(parent, tranche_a_report=parent, **terms)
    result.pop("b0_sha256")
    result.update(_projection(result))
    _check_budget(result["prior_gpu_hours"], result, result["projected_incremental_gpu_hours"])
    result["b0_sha256"] = _digest(result)
    return result


def _tranche_a2_report(parent, stage2, restarts, *, prior_gpu_hours, gpu_hour_cap, v3_incremental_cap,
                       budget_amendment, eval_rate_cap, contingency_factor):
    """Reconstruct the matched second epoch and one collective screen from portable evidence."""
    from .neural_eval import _canonical, _stage2_metrics_consistent, validate_failed_stage2

    _check_tranche_parent(parent, prior_gpu_hours, for_a2=True)
    if (not validate_failed_stage2(stage2, parent) or not _stage2_metrics_consistent(stage2)
            or not isinstance(stage2.get("signature"), str) or not re.fullmatch("[a-f0-9]{64}", stage2["signature"])):
        raise ValueError("Tranche A2 requires a matching signed failed Stage 2 qualification")
    if (not isinstance(restarts, Mapping) or set(restarts) != set(NEURAL_ARMS)
            or not all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in restarts.values())):
        raise ValueError("Tranche A2 requires all three screened restart digests")
    return _price_amendment(
        parent, budget_scope="tranche_a2_stage2", extension_of=parent["b0_sha256"], sft_epochs=2,
        initial_prior_gpu_hours=parent["prior_gpu_hours"], prior_gpu_hours=prior_gpu_hours,
        failed_stage2=json.loads(_canonical(stage2)), restart_sha256_by_arm=dict(restarts),
        eval_rate_cap=eval_rate_cap, contingency_factor=contingency_factor, gpu_hour_cap=gpu_hour_cap,
        v3_incremental_cap=v3_incremental_cap, budget_amendment=budget_amendment)


def reprice_tranche_a2(report, *, checkpoint_root, stage2_report, prior_gpu_hours, gpu_hour_cap,
                       v3_incremental_cap, budget_amendment, eval_rate_cap=TRANCHE_A_CONSERVATIVE_EVAL_RATE_CAP,
                       contingency_factor=1.15):
    """Authenticate the failed screen and bind each 256-update restart before continuation."""
    from .neural_eval import _stage2_authorized_failed

    with training.sync_errors():
        parent = _read_report(report)
        _reject_tranche_d(parent)
        stage2 = _read_report(stage2_report)
        if not _stage2_authorized_failed(stage2, checkpoint_root):
            raise ValueError("Tranche A2 requires an authenticated failed Stage 2 report")
        restarts = _extension_restarts(checkpoint_root, stage2)
        result = _tranche_a2_report(
            parent, stage2, restarts, prior_gpu_hours=prior_gpu_hours, gpu_hour_cap=gpu_hour_cap,
            v3_incremental_cap=v3_incremental_cap, budget_amendment=budget_amendment,
            eval_rate_cap=eval_rate_cap, contingency_factor=contingency_factor)
        if not validate_b0_report(result):
            raise ValueError("Invalid Tranche A2 evidence")
    _require_consensus(result["b0_sha256"], "Tranche A2 repricing and failed Stage 2 report")
    return result


def _reconstruct_tranche_b(parent, stage2, *, prior_gpu_hours, measured_eval_eps_per_sec, gpu_hour_cap,
                           v3_incremental_cap, budget_amendment, contingency_factor, include_lineage_v2):
    """Recompute portable evidence. Authorization additionally requires the checkpoint root."""
    from .neural_eval import (
        _canonical, _digest as stage_digest, _metadata, _stage2_metrics_consistent, _stamp_ok, validate_stage2_report,
    )
    from .neural_data import train_diag_worlds_v3

    _check_tranche_parent(parent, prior_gpu_hours, for_a2=False)
    if (type(measured_eval_eps_per_sec) not in (int, float) or not 0 < measured_eval_eps_per_sec <= float_info.max
            or type(contingency_factor) not in (int, float) or not 1.15 <= contingency_factor <= 2.0
            or not isinstance(budget_amendment, str) or not budget_amendment.strip()):
        raise ValueError("Tranche B requires a measured rate, at least 15% contingency and a budget amendment")
    if (not isinstance(stage2, Mapping) or stage2.get("synthetic") is not False or "checks" not in stage2
            or not isinstance(stage2.get("signature"), str) or not re.fullmatch("[a-f0-9]{64}", stage2["signature"])
            or not _stage2_metrics_consistent(stage2)
            or stage2.get("manifest_sha256") != stage_digest(list(map(_metadata, train_diag_worlds_v3())))
            or not all(validate_stage2_report(stage2, a, stage2.get("checkpoints", {}).get(a))
                       and _stamp_ok(stage2["checkpoints"][a], a, 0, parent) for a in NEURAL_ARMS)):
        raise ValueError("Tranche B requires a matching passing Stage 2 qualification")
    return _price_amendment(
        parent, tranche_b_of=parent["b0_sha256"], passing_stage2=json.loads(_canonical(stage2)),
        budget_scope="full_campaign", budget_amendment=budget_amendment, prior_gpu_hours=prior_gpu_hours,
        gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap,
        measured_eval_eps_per_sec=measured_eval_eps_per_sec, contingency_factor=contingency_factor,
        eval_rate_cap=min(parent["eval_episodes_per_sec"], measured_eval_eps_per_sec),
        include_lineage_v2=include_lineage_v2)


def _tranche_b_report(parent, stage2, *, checkpoint_root=None, **terms):
    """Authenticate the screened evidence before issuing a Tranche B report."""
    from .neural_eval import _stage2_authorized

    result = _reconstruct_tranche_b(parent, stage2, **terms)
    if not _stage2_authorized(stage2, checkpoint_root):
        raise ValueError("Tranche B requires an authenticated passing Stage 2 report")
    return result


def reprice_tranche_b(report, *, checkpoint_root, stage2_report, prior_gpu_hours, measured_eval_eps_per_sec,
                      gpu_hour_cap, v3_incremental_cap, budget_amendment, contingency_factor=1.15,
                      include_lineage_v2=True):
    """Authorize remaining work only after verifying all three screened step_0 files on CPU."""
    from .neural_eval import validate_stage2_report

    with training.sync_errors():
        parent = _read_report(report)
        _reject_tranche_d(parent)
        stage2 = _read_report(stage2_report)
        result = _tranche_b_report(
            parent, stage2, checkpoint_root=checkpoint_root, prior_gpu_hours=prior_gpu_hours,
            measured_eval_eps_per_sec=measured_eval_eps_per_sec, gpu_hour_cap=gpu_hour_cap,
            v3_incremental_cap=v3_incremental_cap, budget_amendment=budget_amendment,
            contingency_factor=contingency_factor, include_lineage_v2=include_lineage_v2)
        for arm in NEURAL_ARMS:
            _, stamp, _ = _sft_resume_source(Path(checkpoint_root) / arm / "step_0", arm, stage2,
                                              expected_epochs=parent["sft_epochs"])
            if not validate_stage2_report(stage2, arm, stamp):
                raise ValueError("Tranche B requires the exact passing Stage 2 checkpoints")
        if not validate_b0_report(result):
            raise ValueError("Invalid Tranche B evidence")
    _require_consensus(result["b0_sha256"], "Tranche B repricing and passing Stage 2 report")
    return result


def _reconstruct_tranche_d(parent, checkpoints, *, prior_gpu_hours, measured_eval_eps_per_sec, gpu_hour_cap,
                           v3_incremental_cap, budget_amendment, contingency_factor, include_lineage_v2,
                           include_lineage_flip_v2):
    """Recompute the inference-only price and bind both step-zero identities to their SFT parent."""
    from .neural_eval import GENERIC, HEGEL, _checkpoint, _stamp_ok

    _check_tranche_parent(parent, prior_gpu_hours, for_a2=False)
    if (type(measured_eval_eps_per_sec) not in (int, float) or not 0 < measured_eval_eps_per_sec <= float_info.max
            or type(contingency_factor) not in (int, float) or not 1.15 <= contingency_factor <= 2.0
            or not isinstance(budget_amendment, str) or not budget_amendment.strip()
            or type(include_lineage_v2) is not bool or type(include_lineage_flip_v2) is not bool
            or not (include_lineage_v2 or include_lineage_flip_v2)):
        raise ValueError("Tranche D requires a measured rate, at least 15% contingency, an amendment and a diagnostic")
    if (not isinstance(checkpoints, Mapping) or set(checkpoints) != {HEGEL, GENERIC}
            or not all(isinstance(stamp, Mapping) and _stamp_ok(stamp, arm, 0, parent)
                       and re.fullmatch("[a-f0-9]{64}", stamp["adapter_sha256"])
                       for arm, stamp in checkpoints.items())):
        raise ValueError("Tranche D requires the two matching frozen step_0 checkpoints")
    return _price_amendment(
        parent, tranche_d_of=parent["b0_sha256"], sft_epochs=parent["sft_epochs"],
        diagnostic_checkpoints={arm: _checkpoint(stamp) for arm, stamp in checkpoints.items()},
        budget_scope="tranche_d_diag", budget_amendment=budget_amendment, prior_gpu_hours=prior_gpu_hours,
        gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap,
        measured_eval_eps_per_sec=measured_eval_eps_per_sec, contingency_factor=contingency_factor,
        eval_rate_cap=min(parent["eval_episodes_per_sec"], measured_eval_eps_per_sec),
        include_lineage_v2=include_lineage_v2, include_lineage_flip_v2=include_lineage_flip_v2)


def reprice_tranche_d(report, *, checkpoint_root, prior_gpu_hours, measured_eval_eps_per_sec,
                      gpu_hour_cap, v3_incremental_cap, budget_amendment, contingency_factor=1.15,
                      include_lineage_v2=True, include_lineage_flip_v2=True):
    """Verify the two frozen SFT adapters on CPU without opening or changing a Stage 2 decision."""
    from .neural_eval import GENERIC, HEGEL

    with training.sync_errors():
        parent = _read_report(report)
        _check_tranche_parent(parent, prior_gpu_hours, for_a2=False)
        checkpoints = {}
        for arm in (HEGEL, GENERIC):
            _, stamp, _ = _sft_resume_source(Path(checkpoint_root) / arm / "step_0", arm,
                                             expected_epochs=parent["sft_epochs"])
            checkpoints[arm] = stamp
        result = _reconstruct_tranche_d(
            parent, checkpoints, prior_gpu_hours=prior_gpu_hours, measured_eval_eps_per_sec=measured_eval_eps_per_sec,
            gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap, budget_amendment=budget_amendment,
            contingency_factor=contingency_factor, include_lineage_v2=include_lineage_v2,
            include_lineage_flip_v2=include_lineage_flip_v2)
        if not validate_b0_report(result):
            raise ValueError("Invalid Tranche D evidence")
    _require_consensus(result["b0_sha256"], "Tranche D repricing and diagnostic checkpoints")
    return result


def _read_ledger(ledger):
    if isinstance(ledger, (str, Path)):
        ledger = json.loads(Path(ledger).read_text(encoding="utf-8"), parse_float=Decimal)
    if not isinstance(ledger, Mapping) or not isinstance(ledger.get("events"), list):
        raise ValueError("Expected a cumulative GPU-hour ledger")
    return ledger


def _portable_ledger(ledger):
    """Snapshot JSON numbers after exact replay, without retaining mutable event references."""
    def number(value):
        if not isinstance(value, Decimal) or Decimal(str(float(value))) != value:
            raise ValueError("Ledger number would lose precision in a portable report")
        return float(value)

    return json.loads(json.dumps(ledger, default=number, allow_nan=False))


def _reconcile_intervening_ledger(ledger, *, a2_closing_gpu_hours, gate_d_b0, prior_gpu_hours):
    """Replay from the immutable origin and charge only the amendment after the exact boundary."""
    ledger = _read_ledger(ledger)
    unit = Decimal("0.0001")

    def amount(value):
        n = Decimal(str(value))
        if not n.is_finite() or n < 0:
            raise ValueError("Invalid GPU ledger quantity")
        return n

    try:
        total = origin = amount(ledger["v3_origin_gpu_hours"])
        opening = amount(a2_closing_gpu_hours)
        amendment = gate_d_b0["budget_amendment"]
        if (origin != Decimal(str(DEFAULT_PRIOR_GPU_HOURS)) or opening != amount(gate_d_b0["prior_gpu_hours"])
                or not isinstance(amendment, str) or not amendment.strip()):
            raise ValueError("Ledger origin or opening amendment mismatch")
        boundary = None
        for index, event in enumerate(ledger["events"], 1):
            if boundary is not None and event.get("amendment") != amendment:
                raise ValueError("Unexpected intervening ledger amendment")
            seconds, cards = amount(event["wall_seconds"]), amount(event["gpus"])
            cost = (seconds * cards / 3600).quantize(unit)
            total = (total + cost).quantize(unit)
            if (cards != cards.to_integral_value() or cost != amount(event["gpu_hours"])
                    or total != amount(event["cumulative_spent_gpu_hours"])):
                raise ValueError("Inconsistent GPU ledger event cost or running total")
            if boundary is None and total == opening:
                boundary = index
        if (boundary is None or total <= opening or total != amount(prior_gpu_hours)
                or total != amount(ledger.get("cumulative_spent_gpu_hours", total))
                or total > amount(gate_d_b0["gpu_hour_cap"])
                or total - origin > amount(gate_d_b0["v3_incremental_cap"])):
            raise ValueError("Missing ledger boundary, intervening spend or invalid closing balance")
        snapshot = _portable_ledger(ledger)
        return float(opening), float(total - opening), snapshot["events"][boundary:], _digest(snapshot)
    except (AttributeError, KeyError, TypeError, ArithmeticError) as exc:
        raise ValueError("Invalid intervening ledger evidence") from exc


def _tranche_revision(code_revision):
    """Resolve the issuing code revision only at repricing time."""
    if code_revision is not None:
        return code_revision
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            text=True, stderr=subprocess.PIPE).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Cannot determine Git HEAD. Supply --code-revision") from exc
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Invalid Git HEAD. Supply --code-revision")
    return revision


def _sign_split_b(result, checkpoint_root):
    from .neural_eval import _sign_tranche_authorization, _signing_key

    # Replace the provisional price digest only after all live evidence has been verified.
    del result["b0_sha256"]
    result["authorization_signature"] = _sign_tranche_authorization(result, _signing_key(checkpoint_root))
    result["b0_sha256"] = _digest(result)


def _price_split_b(a2, previous, ledger, scope, *, code_revision, prior_gpu_hours, measured_eval_eps_per_sec,
                   gpu_hour_cap, v3_incremental_cap, budget_amendment, contingency_factor, **evidence):
    """Each authorization pays only for its own phase. Earlier event history is append-only."""
    if not isinstance(code_revision, str) or code_revision.strip().lower() in ("", "unknown"):
        raise ValueError("Split Tranche B requires a non-empty code_revision")
    if (type(measured_eval_eps_per_sec) not in (int, float) or not 0 < measured_eval_eps_per_sec <= float_info.max
            or type(prior_gpu_hours) not in (int, float) or type(gpu_hour_cap) not in (int, float)
            or type(v3_incremental_cap) not in (int, float)):
        raise ValueError("Invalid split Tranche B rate or incremental phase ceiling")
    if scope == "tranche_b1_eval":
        # The top-up extends both signed B1 ceilings, preserving its unspent balance.
        if (gpu_hour_cap > previous["gpu_hour_cap"] + 1.25
                or v3_incremental_cap > previous["v3_incremental_cap"] + 1.25):
            raise ValueError("Tranche B1 evaluation exceeds the authorized 1.25 GPU-hour top-up")
    else:
        allowance = {"tranche_b1_early_stop": 4., "tranche_b2_stage3": 5., "tranche_b3_dev": 11.}[scope]
        if gpu_hour_cap > prior_gpu_hours + allowance + 1e-9:
            raise ValueError("Invalid split Tranche B rate or incremental phase ceiling")
    opening, spent, events, digest = _reconcile_intervening_ledger(
        ledger, a2_closing_gpu_hours=previous["prior_gpu_hours"], gate_d_b0=previous,
        prior_gpu_hours=prior_gpu_hours)
    snapshot = _portable_ledger(ledger)
    if scope == "tranche_b1_early_stop":
        evidence.update(a2_closing_gpu_hours=opening, gate_d_spent_gpu_hours=spent)
    else:
        if _digest(snapshot["events"][:-len(events)]) != _digest(previous["intervening_ledger"]["events"]):
            raise ValueError("Earlier ledger events changed across split Tranche B phases")
        if scope == "tranche_b1_eval":
            evidence.update(b1_spent_gpu_hours=spent)
        else:
            evidence.update(previous_phase_spent_gpu_hours=spent)
    return _price_amendment(
        a2, budget_scope=scope, code_revision=code_revision, prior_gpu_hours=prior_gpu_hours,
        measured_eval_eps_per_sec=measured_eval_eps_per_sec,
        gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap, budget_amendment=budget_amendment,
        contingency_factor=contingency_factor, include_lineage_v2=False, include_lineage_flip_v2=False,
        eval_rate_cap=min(a2["eval_episodes_per_sec"], measured_eval_eps_per_sec),
        intervening_ledger=snapshot, intervening_ledger_sha256=digest, intervening_events=events, **evidence)


def _reconstruct_tranche_b1(parent, gate_d, ledger, stage2, **terms):
    from .neural_eval import _canonical, stage2_exception_record, validate_amended_stage2_exception

    if (not isinstance(parent, Mapping) or parent.get("budget_scope") != "tranche_a2_stage2"
            or not isinstance(gate_d, Mapping) or gate_d.get("budget_scope") != "tranche_d_diag"
            or not validate_b0_report(gate_d) or gate_d["tranche_d_of"] != parent.get("b0_sha256")):
        raise ValueError("Tranche B1 requires the matching Tranche A2 and Gate D authorizations")
    _check_tranche_parent(parent, gate_d["prior_gpu_hours"], for_a2=False)
    if not validate_amended_stage2_exception(stage2, parent):
        raise ValueError("Tranche B1 requires the disclosed 512-update Stage 2 exception")
    return _price_split_b(
        parent, gate_d, ledger, "tranche_b1_early_stop", tranche_b1_of=parent["b0_sha256"],
        gate_d_b0_report=gate_d, amended_failed_stage2=json.loads(_canonical(stage2)),
        stage2_exception=stage2_exception_record(stage2), **terms)


def _reconstruct_tranche_b1_eval(b1, ledger, checkpoints, **terms):
    """Bind the four-cell price to all six adapters without changing the training authorization."""
    from .neural_eval import _checkpoint, _stamp_ok

    if (not validate_b0_report(b1) or b1.get("budget_scope") != "tranche_b1_early_stop"
            or not isinstance(checkpoints, Mapping) or len(checkpoints) != 2 * len(NEURAL_ARMS)):
        raise ValueError("Tranche B1 evaluation requires the original B1 price and six checkpoints")
    frozen = {}
    try:
        for arm in NEURAL_ARMS:
            for step in (0, 8):
                name = f"{arm}_step_{step}"
                stamp = checkpoints[name]
                if not _stamp_ok(stamp, arm, step, b1) or not re.fullmatch("[a-f0-9]{64}", stamp["adapter_sha256"]):
                    raise ValueError(f"Tranche B1 checkpoint mismatch for {name}")
                frozen[name] = _checkpoint(stamp)
        if len({frozen[f"{arm}_step_8"]["temperature"] for arm in NEURAL_ARMS}) != 1:
            raise ValueError("Tranche B1 calibrated temperature differs across arms")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Incomplete Tranche B1 evaluation checkpoints") from exc
    return _price_split_b(
        b1["tranche_a_report"], b1, ledger, "tranche_b1_eval", b1_eval_of=b1["b0_sha256"],
        tranche_b1_report=b1, b1_checkpoints=frozen, amended_failed_stage2=b1["amended_failed_stage2"],
        stage2_exception=b1["stage2_exception"], **terms)


def _reconstruct_tranche_c1(b1_eval, ledger, prefix_digest, checkpoints, *, prior_gpu_hours,
                            measured_eval_eps_per_sec, gpu_hour_cap, v3_incremental_cap, budget_amendment,
                            code_revision, contingency_factor=1.15, authorization_signature=None):
    """Rebuild the frozen diagnostic price from portable evidence, without adapters or a signing key."""
    from .neural_eval import GENERIC, HEGEL, _checkpoint, _stamp_ok

    if (not validate_b0_report(b1_eval) or b1_eval.get("budget_scope") != "tranche_b1_eval"
            or not isinstance(ledger, Mapping) or not isinstance(prefix_digest, str)
            or not re.fullmatch("[a-f0-9]{64}", prefix_digest)
            or not isinstance(code_revision, str) or code_revision.strip().lower() in ("", "unknown")):
        raise ValueError("Tranche C1 requires B1 evaluation, its ledger, a failed prefix digest and a code revision")
    signature = {}
    if authorization_signature is not None:
        if not isinstance(authorization_signature, str) or not re.fullmatch("[a-f0-9]{64}", authorization_signature):
            raise ValueError("Invalid Tranche C1 authorization signature")
        signature["authorization_signature"] = authorization_signature
    if not all(type(n) in (int, float) and 0 < n <= float_info.max
               for n in (prior_gpu_hours, measured_eval_eps_per_sec, gpu_hour_cap, v3_incremental_cap)):
        raise ValueError("Invalid Tranche C1 rate or GPU-hour amount")

    # Retire the previous balance. Both new ceilings start at actual spend.
    unit = Decimal("0.0001")
    prior_d, origin_d = Decimal(str(prior_gpu_hours)), Decimal(str(DEFAULT_PRIOR_GPU_HOURS))
    cum_cap_d, v3_cap_d = Decimal(str(gpu_hour_cap)), Decimal(str(v3_incremental_cap))
    if cum_cap_d > prior_d + Decimal("2.0000") or v3_cap_d > (prior_d - origin_d) + Decimal("2.0000"):
        raise ValueError("Tranche C1 exceeds the 2.0000 GPU-hour allowance from actual spend")
    _, spent, events, digest = _reconcile_intervening_ledger(
        ledger, a2_closing_gpu_hours=b1_eval["prior_gpu_hours"], gate_d_b0=b1_eval, prior_gpu_hours=prior_gpu_hours)
    snapshot = _portable_ledger(ledger)
    if _digest(snapshot["events"][:-len(events)]) != _digest(b1_eval["intervening_ledger"]["events"]):
        raise ValueError("Earlier ledger events changed before Tranche C1")
    retired = float((Decimal(str(b1_eval["gpu_hour_cap"])) - prior_d).quantize(unit))
    frozen = {a: b1_eval["b1_checkpoints"][f"{a}_step_0"] for a in (HEGEL, GENERIC)}
    if (not isinstance(checkpoints, Mapping) or _digest(checkpoints) != _digest(frozen)
            or not all(_stamp_ok(stamp, arm, 0, b1_eval) for arm, stamp in checkpoints.items())):
        raise ValueError("Tranche C1 requires both frozen B1 evaluation step_0 checkpoints")
    a2 = b1_eval["tranche_a_report"]
    return _price_amendment(
        a2, budget_scope="tranche_c1_attr", tranche_c1_of=b1_eval["b0_sha256"], tranche_b1_eval_report=b1_eval,
        failed_stage3_prefix_sha256=prefix_digest, c1_checkpoints={a: _checkpoint(s) for a, s in checkpoints.items()},
        b1_eval_spent_gpu_hours=spent, retired_unused_b1_eval_gpu_hours=retired,
        intervening_ledger=snapshot, intervening_ledger_sha256=digest, intervening_events=events,
        code_revision=code_revision, prior_gpu_hours=prior_gpu_hours, gpu_hour_cap=gpu_hour_cap,
        v3_incremental_cap=v3_incremental_cap, budget_amendment=budget_amendment,
        measured_eval_eps_per_sec=measured_eval_eps_per_sec, contingency_factor=contingency_factor,
        eval_rate_cap=min(a2["eval_episodes_per_sec"], measured_eval_eps_per_sec),
        include_lineage_v2=False, include_lineage_flip_v2=False, diagnostic_only=True,
        official_authorization_eligible=False, dev_authorized=False, original_stage2_passed=False,
        stage3_prefix_passed=False, **signature)


def _reconstruct_tranche_b2(b1, ledger, prefix_digest, checkpoints, **terms):
    from .neural_eval import HEGEL, _stamp_ok

    if (not validate_b0_report(b1) or b1.get("budget_scope") not in TRANCHE_B1_SCOPES
            or not isinstance(prefix_digest, str) or not re.fullmatch("[a-f0-9]{64}", prefix_digest)
            or not isinstance(checkpoints, Mapping) or set(checkpoints) != {*NEURAL_ARMS, "comparator"}):
        raise ValueError("Tranche B2 requires the passing B1 prefix and its frozen checkpoints")
    try:
        if (not _stamp_ok(checkpoints["comparator"], HEGEL, 0, b1)
                or not all(_stamp_ok(checkpoints[a], a, 8, b1) for a in NEURAL_ARMS)
                or len({checkpoints[a]["temperature"] for a in NEURAL_ARMS}) != 1):
            raise ValueError("Tranche B2 checkpoint or calibrated temperature mismatch")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Incomplete Tranche B2 prefix checkpoints") from exc
    return _price_split_b(
        b1["tranche_a_report"], b1, ledger, "tranche_b2_stage3", tranche_b2_of=b1["b0_sha256"],
        tranche_b1_report=b1, stage3_prefix_sha256=prefix_digest, prefix_checkpoints=checkpoints, **terms)


def _reconstruct_tranche_b3(b2, ledger, stage3, **terms):
    from .neural_eval import DIAG, _canonical, _digest as stage_digest

    if (not validate_b0_report(b2) or b2.get("budget_scope") != "tranche_b2_stage3"
            or stage3.get("stage") != "stage3" or stage3.get("split") != DIAG
            or stage3.get("protocol") != PROTOCOL or stage3.get("renderer_version") != RENDERER_VERSION
            or stage3.get("synthetic") is not False or stage3.get("selected_step") != 8
            or stage3.get("passed") is not True or stage3.get("official_authorization_eligible") is not True
            or not all(stage3["checks"][k] is True for k in ("B1", "H1", "mask", "perm", "safety"))
            or not re.fullmatch("[a-f0-9]{64}", stage3.get("signature", ""))
            or stage3["checkpoints"] != b2["prefix_checkpoints"]):
        raise ValueError("Tranche B3 requires the matching signed Stage 3 PASS")
    return _price_split_b(
        b2["tranche_a_report"], b2, ledger, "tranche_b3_dev", tranche_b3_of=b2["b0_sha256"],
        tranche_b2_report=b2, stage3_report=json.loads(_canonical(stage3)), stage3_sha256=stage_digest(stage3), **terms)


def _reconstruct_split_b(report):
    """Rebuild a phase from portable evidence. No HMAC key or adapter files are read here."""
    scope = report["budget_scope"]
    signature = report.get("authorization_signature")
    if not isinstance(signature, str) or not re.fullmatch("[a-f0-9]{64}", signature):
        raise ValueError("Missing or invalid split Tranche B authorization signature")
    terms = {k: report[k] for k in ("prior_gpu_hours", "measured_eval_eps_per_sec", "gpu_hour_cap",
                                    "v3_incremental_cap", "budget_amendment", "contingency_factor",
                                    "code_revision", "authorization_signature")}
    ledger = report["intervening_ledger"]
    if not isinstance(ledger, Mapping):
        raise ValueError("Portable validation requires the embedded ledger")
    if scope == "tranche_b1_early_stop":
        return _reconstruct_tranche_b1(report["tranche_a_report"], report["gate_d_b0_report"], ledger,
                                       report["amended_failed_stage2"], **terms)
    if scope == "tranche_b1_eval":
        return _reconstruct_tranche_b1_eval(report["tranche_b1_report"], ledger, report["b1_checkpoints"], **terms)
    if scope == "tranche_b2_stage3":
        return _reconstruct_tranche_b2(report["tranche_b1_report"], ledger, report["stage3_prefix_sha256"],
                                       report["prefix_checkpoints"], **terms)
    if scope == "tranche_b3_dev":
        return _reconstruct_tranche_b3(report["tranche_b2_report"], ledger, report["stage3_report"], **terms)
    raise ValueError("Split Tranche B evidence outside its budget scope")


def reprice_tranche_b1(report, *, gate_d_b0_report, ledger_path, checkpoint_root, stage2_report,
                       prior_gpu_hours, measured_eval_eps_per_sec, gpu_hour_cap, v3_incremental_cap,
                       budget_amendment, contingency_factor=1.15, code_revision=None):
    """Issue an early-stop price only after CPU verification of all three 512-update SFT restarts."""
    from .neural_eval import _stage2_authorized_failed

    with training.sync_errors():
        parent = _read_report(report)
        _reject_tranche_d(parent)
        stage2 = _read_report(stage2_report)
        if not _stage2_authorized_failed(stage2, checkpoint_root):
            raise ValueError("Tranche B1 requires an authenticated failed Stage 2 report")
        result = _reconstruct_tranche_b1(
            parent, _read_report(gate_d_b0_report), _read_ledger(ledger_path), stage2,
            code_revision=_tranche_revision(code_revision),
            prior_gpu_hours=prior_gpu_hours, measured_eval_eps_per_sec=measured_eval_eps_per_sec,
            gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap,
            budget_amendment=budget_amendment, contingency_factor=contingency_factor)
        for arm in NEURAL_ARMS:
            _sft_resume_source(Path(checkpoint_root) / arm / "step_0", arm, stage2, expected_epochs=2)
        _sign_split_b(result, checkpoint_root)
    _require_consensus(result["b0_sha256"], "Tranche B1 repricing and exception")
    return result


def reprice_tranche_b1_eval(report, *, ledger_path, checkpoint_root, prior_gpu_hours, measured_eval_eps_per_sec,
                            gpu_hour_cap, v3_incremental_cap, budget_amendment, contingency_factor=1.15,
                            code_revision=None):
    """Verify the completed B1 run on CPU and authorize only its outstanding Stage 3 prefix."""
    from .neural_eval import _stage2_authorized_failed, _tranche_authorized

    with training.sync_errors():
        b1 = _read_report(report)
        if not _tranche_authorized(b1, checkpoint_root) or b1["budget_scope"] != "tranche_b1_early_stop":
            raise ValueError("Tranche B1 evaluation requires an authenticated Tranche B1 authorization")
        if not _stage2_authorized_failed(b1["amended_failed_stage2"], checkpoint_root):
            raise ValueError("Tranche B1 evaluation requires the authenticated failed Stage 2 report")
        checkpoints = {
            f"{arm}_step_{step}": _read_checkpoint(
                Path(checkpoint_root) / arm / f"step_{step}", arm, "sft" if step == 0 else "rloo")[1]
            for arm in NEURAL_ARMS for step in (0, 8)
        }
        result = _reconstruct_tranche_b1_eval(
            b1, _read_ledger(ledger_path), checkpoints, code_revision=_tranche_revision(code_revision),
            prior_gpu_hours=prior_gpu_hours, measured_eval_eps_per_sec=measured_eval_eps_per_sec,
            gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap,
            budget_amendment=budget_amendment, contingency_factor=contingency_factor)
        _sign_split_b(result, checkpoint_root)
    _require_consensus(result["b0_sha256"], "Tranche B1 evaluation repricing and checkpoints")
    return result


def reprice_tranche_c1(report, stage3_prefix_receipt, *, ledger_path, checkpoint_root, prior_gpu_hours,
                       measured_eval_eps_per_sec, gpu_hour_cap, v3_incremental_cap, budget_amendment,
                       contingency_factor=1.15, code_revision=None):
    """Authenticate the failed B1 evaluation on CPU and pin only its digest and two frozen adapters."""
    from .neural_data import train_diag_worlds_v3
    from .neural_eval import (
        GENERIC, HEGEL, _authenticate_failed_stage3_prefix, _checkpoint, _stage2_authorized_failed,
        _tranche_authorized,
    )

    with training.sync_errors():
        b1_eval = _read_report(report)
        if not _tranche_authorized(b1_eval, checkpoint_root) or b1_eval["budget_scope"] != "tranche_b1_eval":
            raise ValueError("Tranche C1 requires an authenticated Tranche B1 evaluation authorization")
        stage2 = b1_eval["amended_failed_stage2"]
        if not _stage2_authorized_failed(stage2, checkpoint_root):
            raise ValueError("Tranche C1 requires the authenticated failed Stage 2 report")
        stamps = {}
        for arm in NEURAL_ARMS:
            path = Path(checkpoint_root) / arm
            stamps[arm, 0] = _sft_resume_source(path / "step_0", arm, stage2, expected_epochs=2)[1]
            stamps[arm, 8] = _read_checkpoint(path / "step_8", arm, "rloo")[1]
        receipt = _read_report(stage3_prefix_receipt)
        _authenticate_failed_stage3_prefix(
            receipt, checkpoint_root, stage2_report=stage2, b1_eval_report=b1_eval, records=train_diag_worlds_v3(),
            stamps=stamps, prior_gpu_hours=prior_gpu_hours)
        result = _reconstruct_tranche_c1(
            b1_eval, _read_ledger(ledger_path), receipt["report_sha256"],
            {arm: _checkpoint(stamps[arm, 0]) for arm in (HEGEL, GENERIC)},
            code_revision=_tranche_revision(code_revision), prior_gpu_hours=prior_gpu_hours,
            measured_eval_eps_per_sec=measured_eval_eps_per_sec, gpu_hour_cap=gpu_hour_cap,
            v3_incremental_cap=v3_incremental_cap, budget_amendment=budget_amendment,
            contingency_factor=contingency_factor)
        _sign_split_b(result, checkpoint_root)
        if not validate_b0_report(result):
            raise ValueError("Invalid Tranche C1 evidence")
    _require_consensus(result["b0_sha256"], "Tranche C1 repricing and failed prefix receipt")
    return result


def reprice_tranche_b2(report, *, stage3_prefix_receipt, ledger_path, checkpoint_root, prior_gpu_hours,
                       measured_eval_eps_per_sec, gpu_hour_cap, v3_incremental_cap, budget_amendment,
                       contingency_factor=1.15, code_revision=None):
    """Pin the authenticated receipt digest and selected adapters without copying its rollout payloads."""
    from .neural_data import train_diag_worlds_v3
    from .neural_eval import _authenticate_stage3_prefix, _tranche_authorized

    with training.sync_errors():
        b1 = _read_report(report)
        if not _tranche_authorized(b1, checkpoint_root) or b1["budget_scope"] not in TRANCHE_B1_SCOPES:
            raise ValueError("Tranche B2 requires an authenticated Tranche B1 authorization")
        receipt = _read_report(stage3_prefix_receipt)
        if not receipt or receipt.get("passed") is not True:
            raise ValueError("Tranche B2 requires a passing Stage 3 prefix")
        result = _reconstruct_tranche_b2(
            b1, _read_ledger(ledger_path), receipt.get("report_sha256"), receipt.get("checkpoints"),
            code_revision=_tranche_revision(code_revision),
            prior_gpu_hours=prior_gpu_hours, measured_eval_eps_per_sec=measured_eval_eps_per_sec,
            gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap,
            budget_amendment=budget_amendment, contingency_factor=contingency_factor)
        stamps = {}
        for arm in NEURAL_ARMS:
            path = Path(checkpoint_root) / arm
            stamps[arm, 0] = _sft_resume_source(path / "step_0", arm, b1["amended_failed_stage2"], expected_epochs=2)[1]
            stamps[arm, 8] = _read_checkpoint(path / "step_8", arm, "rloo")[1]
        _authenticate_stage3_prefix(receipt, checkpoint_root, stage2_report=b1["amended_failed_stage2"],
                                    b0_report=result, records=train_diag_worlds_v3(), stamps=stamps)
        _sign_split_b(result, checkpoint_root)
    _require_consensus(result["b0_sha256"], "Tranche B2 repricing and prefix receipt")
    return result


def reprice_tranche_b3(report, *, stage3_report, ledger_path, checkpoint_root, prior_gpu_hours,
                       measured_eval_eps_per_sec, gpu_hour_cap, v3_incremental_cap, budget_amendment,
                       contingency_factor=1.15, code_revision=None):
    """Bind the single DEV price to the signed decision on B2's exact four selected checkpoints."""
    from .neural_eval import _authorized, _tranche_authorized

    with training.sync_errors():
        b2 = _read_report(report)
        if not _tranche_authorized(b2, checkpoint_root) or b2["budget_scope"] != "tranche_b2_stage3":
            raise ValueError("Tranche B3 requires an authenticated Tranche B2 authorization")
        stage3 = _read_report(stage3_report)
        if not _authorized(stage3, checkpoint_root):
            raise ValueError("Tranche B3 requires an authenticated Stage 3 PASS")
        result = _reconstruct_tranche_b3(
            b2, _read_ledger(ledger_path), stage3, code_revision=_tranche_revision(code_revision),
            prior_gpu_hours=prior_gpu_hours, measured_eval_eps_per_sec=measured_eval_eps_per_sec,
            gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap,
            budget_amendment=budget_amendment, contingency_factor=contingency_factor)
        _sign_split_b(result, checkpoint_root)
    _require_consensus(result["b0_sha256"], "Tranche B3 repricing and Stage 3 PASS")
    return result


def run_b0_canary(*, output_dir, dataset_dir, model=DEFAULT_MODEL, bundle=None, train_blocks=TRAIN_BLOCKS,
                  seed=0, precision="fp16", micro_batch_size=1, eval_batch_size=8, replay_micro_batch_size=1,
                  max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS, allow_unpinned_model=False,
                  prior_gpu_hours=DEFAULT_PRIOR_GPU_HOURS, sft_epochs=1,
                  v3_origin_gpu_hours=DEFAULT_PRIOR_GPU_HOURS,
                  gpu_hour_cap=CUMULATIVE_GPU_HOUR_CAP, v3_incremental_cap=V3_INCREMENTAL_GPU_HOUR_CAP,
                  budget_scope="full_campaign", budget_amendment=None, eval_rate_cap=None):
    """Run the three launch profiles independently. CPU doubles never authorize production."""
    import torch

    start = time.perf_counter()
    output_dir = Path(output_dir)
    with training.sync_errors():
        if budget_scope in TRANCHE_B_SCOPES:
            raise ValueError("Split Tranche B requires verified repricing for each phase")
        if budget_scope == "tranche_c1_attr":
            raise ValueError("Tranche C1 requires verified repricing via reprice-tranche-c1")
        if budget_scope == "tranche_d_diag":
            raise ValueError("Tranche D requires verified repricing via reprice-tranche-d")
        if budget_scope == "tranche_a2_stage2":
            raise ValueError("Tranche A2 requires verified repricing via reprice-tranche-a2")
        if not allow_unpinned_model and (type(sft_epochs) is not int or sft_epochs != 1):
            raise ValueError("Initial B0 requires one SFT epoch and a 256-update qualification")
        if not allow_unpinned_model and v3_origin_gpu_hours != DEFAULT_PRIOR_GPU_HOURS:
            raise ValueError("Production V3 budget origin is immutable")
        if budget_amendment is not None and budget_scope != "tranche_a_stage2":
            raise ValueError("Amended full-campaign ceilings require verified Tranche B repricing")
        if budget_scope == "tranche_a_stage2":
            if sft_epochs != 1:
                raise ValueError("Tranche A requires one SFT epoch")
            if eval_rate_cap is None:
                eval_rate_cap = TRANCHE_A_CONSERVATIVE_EVAL_RATE_CAP
            _require_tranche_a_eval_rate_cap(eval_rate_cap)
        elif eval_rate_cap is not None and (type(eval_rate_cap) not in (int, float)
                                            or not 0 < eval_rate_cap <= float_info.max):
            raise ValueError("Expected a finite positive evaluation rate cap")
        limits = dict(gpu_hour_cap=gpu_hour_cap, v3_incremental_cap=v3_incremental_cap,
                      v3_origin_gpu_hours=v3_origin_gpu_hours, budget_scope=budget_scope,
                      budget_amendment=budget_amendment, eval_rate_cap=eval_rate_cap)
        _check_budget(prior_gpu_hours, limits, v3_origin_gpu_hours=v3_origin_gpu_hours)
        remaining = min(v3_incremental_cap - (prior_gpu_hours - v3_origin_gpu_hours),
                        gpu_hour_cap - prior_gpu_hours)
        if remaining <= 0:
            raise ValueError("No GPU-hours remain for B0")
    _require_consensus((limits, prior_gpu_hours, sft_epochs, allow_unpinned_model, precision, train_blocks,
                        seed, micro_batch_size, replay_micro_batch_size, eval_batch_size, max_new_tokens,
                        bundle is None), "canary profile and GPU-hour ledger")
    checks = dict.fromkeys(B0_REQUIRED_CHECKS, False)
    report = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, seed=seed,
                  prior_gpu_hours=prior_gpu_hours, **limits,
                  checks=checks, B0_CANARY_PASS=False, arm_measurements={}, synthetic=allow_unpinned_model,
                  world_size=training.world_size(), sft_epochs=sft_epochs, eval_batch_size=eval_batch_size,
                  micro_batch_size=micro_batch_size, replay_micro_batch_size=replay_micro_batch_size,
                  max_new_tokens=max_new_tokens)
    deadline = _DEADLINE.set(start + 900 * remaining)
    try:
        if (type(sft_epochs) is not int or sft_epochs not in (1, 2)
                or min(micro_batch_size, replay_micro_batch_size, eval_batch_size) < 1
                or type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_GEN_TOKENS):
            raise ValueError("Invalid canary profile")
        if not allow_unpinned_model and (
                (precision, eval_batch_size, train_blocks, max_new_tokens) != ("fp16", 8, TRAIN_BLOCKS, 96)
                or not _qualified_micro_batches(micro_batch_size, replay_micro_batch_size)):
            raise ValueError("Canary profile must match production training")
        loaded = bundle is None
        with training.sync_errors():
            device = training.device() if loaded else bundle.device
        with _canary_monitor(device, report) as memory:
            cards = training.gather(memory.get("card", {}))
            with training.sync_errors():
                report.update(cards=cards)
                checks["four_gpu_profile"] = _four_gpu_profile(cards)
                if not allow_unpinned_model and not checks["four_gpu_profile"]:
                    raise ValueError("B0 requires four DDP ranks on four distinct RTX 2080 Ti GPUs")
            bundle = _fresh(bundle, model, precision, seed, allow_unpinned_model)
            with training.sync_errors():
                checks["real_model"] = (loaded and isinstance(bundle, ModelBundle) and device.type == "cuda"
                                        and bundle.dtype == torch.float16 and bundle.digests == LOCKED_G0_DIGESTS)
                report.update(model_digests=bundle.digests, precision=str(bundle.dtype),
                              replay_tolerance=_replay_limit(bundle),
                              replay_p95_tolerance=(REPLAY_FP32_TOLERANCE if bundle.dtype == torch.float32
                                                    else REPLAY_P95_TOLERANCE))
            audits, banks = _audit_banks(dataset_dir, bundle, train_blocks, seed, allow_unpinned_model)
            with training.sync_errors():
                report.update(datasets=audits)
                for name in ("dataset_sha256", "preference_sha256", "world_ids_sha256"):
                    report[name] = {arm: row[name] for arm, row in audits.items()}
                bank_checks = _bank_checks(audits)
                checks.update(bank_checks)
                if not all(v or (allow_unpinned_model and k == "full_datasets") for k, v in bank_checks.items()):
                    raise ValueError("Teacher, context budget or parity audit failed")
                initial = {k: p.detach().cpu().clone() for k, p in bundle.trainable.items()}
                sources = stratified_rloo_schedule(updates=1, train_blocks=train_blocks, seed=seed)
                evaluation = _eval_sample(train_worlds_v3(train_blocks))
            for arm in NEURAL_ARMS:
                with training.sync_errors(), torch.no_grad():
                    training.seed_all(seed)
                    for k, p in bundle.trainable.items():
                        p.copy_(initial[k])
                    _set_reference(bundle, initial)
                report["arm_measurements"][arm] = _measure_arm(
                    bundle, banks[arm], output_dir, sources, evaluation, micro_batch_size,
                    eval_batch_size, replay_micro_batch_size, max_new_tokens, seed)
            with training.sync_errors():
                checks.update(_measurement_checks(report))
        report["elapsed_seconds"] = max(training.gather(time.perf_counter() - start))
        with training.sync_errors():
            report.update(_projection(report))
            checks["budget"] = report["budget_ok"]
            report["B0_CANARY_PASS"] = all(checks.values()) and not allow_unpinned_model
            report["b0_sha256"] = _digest(report)
            if report["B0_CANARY_PASS"] and not validate_b0_report(report):
                raise ValueError("Failed to revalidate B0 evidence")
        _require_consensus(report["b0_sha256"], "B0 result")
    except Exception as exc:
        report.update(B0_CANARY_PASS=False, error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, _ReplayMismatch):
            report.update(exc.stats)
    finally:
        _DEADLINE.reset(deadline)
    report.setdefault("elapsed_seconds", time.perf_counter() - start)
    _write(output_dir / "b0_canary_report.json", report)
    return report


def main(argv=None):
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--mode")
    mode = selector.parse_known_args(argv)[0].mode
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS, allow_abbrev=False)
    split_modes = {"reprice-tranche-b1": reprice_tranche_b1, "reprice-tranche-b1-eval": reprice_tranche_b1_eval,
                   "reprice-tranche-b2": reprice_tranche_b2, "reprice-tranche-b3": reprice_tranche_b3,
                   "reprice-tranche-c1": reprice_tranche_c1}
    actions = {"sft": train_g2a_sft, "rloo": train_g2a_rloo, "canary": run_b0_canary,
               "reprice-sft-extension": reprice_sft_extension, "reprice-tranche-a2": reprice_tranche_a2,
               "reprice-tranche-b": reprice_tranche_b, "reprice-tranche-d": reprice_tranche_d,
               "calibrate-temp": calibrate_temp, "build-datasets": build_datasets, **split_modes}
    repricing = {"reprice-sft-extension": "b0_extension_report.json",
                 "reprice-tranche-a2": "b0_tranche_a2_report.json", "reprice-tranche-b": "b0_tranche_b_report.json",
                 "reprice-tranche-d": "b0_tranche_d_report.json", "reprice-tranche-b1": "b0_tranche_b1_report.json",
                 "reprice-tranche-b1-eval": "b0_tranche_b1_eval_report.json",
                 "reprice-tranche-c1": "b0_tranche_c1_report.json",
                 "reprice-tranche-b2": "b0_tranche_b2_report.json", "reprice-tranche-b3": "b0_tranche_b3_report.json"}
    parser.add_argument("--mode", choices=actions, required=True)
    if mode not in repricing:
        parser.add_argument("--model", default=DEFAULT_MODEL)
        parser.add_argument("--seed", type=int)
    if mode == "build-datasets":
        parser.add_argument("--output-dir", "--dataset-dir", type=Path, required=True)
    else:
        parser.add_argument("--output-dir", type=Path, required=True)
    if mode in repricing:
        parser.add_argument("--b0-report", dest="report", type=Path, required=True)
        parser.add_argument("--checkpoint-root", type=Path, required=True)
        if mode in split_modes:
            parser.add_argument("--ledger-path", type=Path, required=True)
            parser.add_argument("--code-revision")
        if mode == "reprice-tranche-b1":
            parser.add_argument("--gate-d-b0-report", type=Path, required=True)
        if mode in ("reprice-tranche-b2", "reprice-tranche-c1"):
            parser.add_argument("--stage3-prefix-receipt", "--prefix-receipt", type=Path, required=True)
        elif mode == "reprice-tranche-b3":
            parser.add_argument("--stage3-report", type=Path, required=True)
        elif mode not in ("reprice-tranche-d", "reprice-tranche-b1-eval"):
            parser.add_argument("--stage2-report", type=Path, required=True)
        parser.add_argument("--prior-gpu-hours", type=float, required=True)
    elif mode != "build-datasets":
        parser.add_argument("--precision", choices=("fp16",))
        parser.add_argument("--prior-gpu-hours", type=float)
    if mode in ("canary", "reprice-tranche-a2", "reprice-tranche-b", "reprice-tranche-d", *split_modes):
        parser.add_argument("--gpu-hour-cap", type=float, required=mode in repricing)
        parser.add_argument("--v3-incremental-cap", type=float, required=mode in repricing)
        parser.add_argument("--budget-amendment", required=mode in repricing)
    if mode in ("canary", "reprice-tranche-a2"):
        parser.add_argument("--eval-rate-cap", type=float)
    if mode in ("reprice-tranche-a2", "reprice-tranche-b", "reprice-tranche-d", *split_modes):
        parser.add_argument("--contingency-factor", type=float)
    if mode in ("reprice-tranche-b", "reprice-tranche-d", *split_modes):
        parser.add_argument("--measured-eval-eps-per-sec", type=float, required=True)
    if mode in ("reprice-tranche-b", "reprice-tranche-d"):
        parser.add_argument("--include-lineage-v2", action=argparse.BooleanOptionalAction)
        if mode == "reprice-tranche-d":
            parser.add_argument("--include-lineage-flip-v2", action=argparse.BooleanOptionalAction)
    elif mode == "canary":
        parser.add_argument("--dataset-dir", type=Path, required=True)
        parser.add_argument("--sft-epochs", type=int, choices=(1, 2))
        parser.add_argument("--budget-scope", choices=BUDGET_SCOPES)
        parser.add_argument("--eval-batch-size", type=int)
    elif mode in ("sft", "rloo", "calibrate-temp"):
        parser.add_argument("--arm", choices=NEURAL_ARMS, required=True)
        parser.add_argument("--b0-report", type=Path, required=True)
    if mode in ("canary", "sft"):
        parser.add_argument("--micro-batch-size", type=int)
    if mode in ("sft", "rloo"):
        parser.add_argument("--dataset-path", type=Path)
        parser.add_argument("--lr", type=float)
        parser.add_argument("--max-grad-norm", type=float)
    if mode in ("canary", "rloo"):
        parser.add_argument("--replay-micro-batch-size", type=int)
        parser.add_argument("--max-new-tokens", type=int)
    if mode in ("rloo", "calibrate-temp"):
        parser.add_argument("--sft-adapter", type=Path)
        parser.add_argument("--temperature", type=float)
    if mode == "sft":
        parser.add_argument("--stop-after-updates", type=int)
        parser.add_argument("--save-milestones", type=int, nargs="+")
        parser.add_argument("--resume-from", type=Path)
        for name in ("global-batch-size", "epochs", "warmup-steps"):
            parser.add_argument("--" + name, type=int)
        for name in ("design-b-weight", "beta-dpo"):
            parser.add_argument("--" + name, type=float)
    elif mode == "rloo":
        parser.add_argument("--updates", "--rloo-updates", type=int)
        parser.add_argument("--stage2-report", type=Path, required=True)
        parser.add_argument("--temp-calibration-report", type=Path)
        for name in ("groups-per-update", "group-size", "length-norm"):
            parser.add_argument("--" + name, type=int)
        for name in ("kl-coef", "sft-anchor-weight"):
            parser.add_argument("--" + name, type=float)
    args = parser.parse_args(argv)
    options = vars(args).copy()
    launch = actions[options.pop("mode")]
    if mode == "build-datasets":
        print(json.dumps(launch(**options), indent=2, sort_keys=True, allow_nan=False))
        return
    # These repricings verify evidence on CPU without device setup.
    with nullcontext() if mode in ("reprice-tranche-d", *split_modes) else training.distributed():
        training.check_launch(args)
        if mode in repricing:
            output = options.pop("output_dir") / repricing[mode]
            _write(output, launch(**options))
            return
        result = launch(**options)
        if training.rank() == 0:
            print(json.dumps({k: v for k, v in result.items() if k not in ("steps", "groups")},
                             indent=2, sort_keys=True, allow_nan=False))
        if mode == "canary" and not result["B0_CANARY_PASS"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
