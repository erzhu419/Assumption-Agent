"""Matched C2 retention, diagnostics and closed-loop evaluation on TRAIN populations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace

from .. import _g1_training as training
from ..g2a_v3.neural_protocol import LOCKED_G0_DIGESTS
from . import domain_views as views, memory, neural_train as nt
from . import route_b_protocol, route_b_runner, route_c_p2_data as p2
from .neural_cli import _path
from .neural_data import _digest
from .neural_protocol import (
    MAX_NEW_TOKENS, PROD_WORLD_SIZE, XpsrNeuralSession, _unique_object,
    encode_xpsr_action, encode_xpsr_prompt, parse_neural_action, valid_sha256,
    validate_xpsr_turn_tokens,
)
from .route_b_data import B1bPublicTeacher
from .route_c_c2_data import (
    DATASET_SIZES_C2, c2_episode_env, c2_stress_env, certify_route_c_c2_cpu,
    eligible_rebind, load_c2_cell_datasets, render_reordered_episode_prompt,
)
from .route_c_c2_protocol import (
    C2_CELL_CONFIG, C2_CELLS, C2_WORLD_SIZES, ROUTE_C_C2_CPU_CERTIFICATE_NAME,
    ROUTE_C_C2_GRAD_DIAG_STEPS as _GRAD_DIAG_STEPS, ROUTE_C_C2_MARGIN_SECONDS,
    ROUTE_C_C2_NVML_LIMIT_BYTES, ROUTE_C_C2_PROTOCOL, ROUTE_C_C2_SCHEDULE as SCHEDULE,
    SOURCE_PARENT_LEDGER_SHA256, RouteCC2Ledger, c2_filename, c2_loss as _combine_losses,
    c2_lr_multiplier, c2_repricing, evaluate_c2_g1, evaluate_c2_g2, sign_c2_diag_receipt,
    summarize_c2_cube_diagnostics, verify_c2_diag_receipt,
)
from .route_c_data import VAL_SPLIT
from .route_c_p2_protocol import (
    ROUTE_C_C3P2_CUBE_BATCH_SIZE as _CUBE_WIDTH, ROUTE_C_C3P2_PARITY_BATCH_SIZE as _PARITY_WIDTH,
    _read_record,
)
from .route_c_p2_runner import (
    _budget as _p2_budget, _component_grads, _execution_rows, _file_digest, _operand_metrics, _persist,
    _prompt_hash, _sustained_decode, _weighted, _write_artifact,
)
from .route_c_p2c_runner import _rebind_metrics_p2c
from .route_c_p2d_data import extract_p2d_check_operands, score_p2d_check_operands
from .route_c_p2d_runner import _apply_turn_c3p2d, _loss_terms_p2d, _score_recovery, _update_metrics_p2d
from .route_c_p2e_protocol import (
    EXPECTED_P2E_PLAN_SHA256, summarize_p2d_copy_and_selection, summarize_p2e_id_renaming_pairs,
    summarize_paired_layout_equivariance, summarize_unordered_triples,
)
from .route_c_p2e_runner import (
    _decode_decisions_p2e, _distributed_predictions, _matching_originals, _score_id_pairs,
)
from .route_c_runner import (
    _apply_turn, _component_norms, _cube_groups, _cube_metrics, _execution_worlds, _orbit_key,
    _release_cuda_cache, _require_train_row, _save_continuation,
)
from .types import H

_PUBLISHED_C2_CERTIFICATE = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / ROUTE_C_C2_CPU_CERTIFICATE_NAME
_CUBES = ("train_ref", "standard_val", "reordered_val")
_DIAGNOSTICS = (*_CUBES, "recovery_probes", "id_renaming_pairs")
_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_LAYOUTS = (("std", "val_exec_subset", "standard_val"), ("reord", "val_reordered_exec_subset", "reordered_val"))
_STRESS = "exec_paid_d2_stress_shard"
_MICRO = SCHEDULE["micro_batch_size"]
_TRAIN_BANKS = tuple(f"train_block{i}" for i in range(SCHEDULE["blocks"]))
_EXEC_BANKS = tuple(bank for _, bank, _ in _LAYOUTS)
_BENCHMARK_UPDATES = 8


def _diag_bank(name):
    return name + "_cubes" if name in _CUBES else "val_" + name


_STAGE_BANKS = {
    "canary": (_TRAIN_BANKS[0], *_EXEC_BANKS, "val_recovery_probes", "val_paid_d2_stress"),
    "train": _TRAIN_BANKS,
    "diag_eval": (*map(_diag_bank, _DIAGNOSTICS), *_EXEC_BANKS),
    "exec_eval": (*_EXEC_BANKS, "val_paid_d2_stress"),
}


def _artifact(directory, cell, name):
    return Path(directory) / c2_filename(cell, name + ".json")


def _source_event(cell, parent_ledger, synthetic):
    """Authenticate the original SFT event, independently of the later B eval stop."""
    path = _path(parent_ledger)
    if path.name != "xpsr96_route_b_gpu_hours.json" or path.is_symlink():
        raise ValueError("Expected the immutable Route B parent ledger")
    if synthetic:
        raw = path.read_bytes()
        parent = json.loads(raw, object_pairs_hook=_unique_object)
        digest = sha256(raw).hexdigest()
    else:
        parent, profile = route_b_protocol._completion_parent(path)
        digest = profile["parent_ledger_sha256"]
        if digest != SOURCE_PARENT_LEDGER_SHA256:
            raise ValueError("Route B parent digest mismatch")
    config = C2_CELL_CONFIG[cell]
    arm = config["source_arm"]
    events = [e for e in parent["events"] if e["stage"] == "sft"
              and e.get("arm", e.get("metadata", {}).get("arm")) == arm]
    if (parent.get("protocol") != route_b_protocol.ROUTE_B_PROTOCOL or len(events) != 1
            or not parent.get("ledger_id") or events[0]["ledger_id"] != parent["ledger_id"]
            or events[0]["status"] != "completed" or events[0]["world_size"] != PROD_WORLD_SIZE
            or events[0]["metadata"].get("arm", arm) != arm):
        raise ValueError("Missing completed Route B SFT")
    adapter = events[0]["metadata"]["adapter_sha256"]
    if not valid_sha256(adapter) or (not synthetic and adapter != config["source_adapter_sha256"]):
        raise ValueError("Unrecognized Route B source adapter")
    return events[0], dict(source_adapter_sha256=adapter, source_parent_ledger_sha256=digest)


def _verify_c2_source_adapter(bundle, source_adapter, parent_ledger, *, cell, synthetic=False):
    """Only the verified in-memory tensors are ever copied into the live model."""
    with training.sync_errors():
        event, binding = _source_event(cell, parent_ledger, synthetic)
        if not synthetic and bundle.digests != LOCKED_G0_DIGESTS:
            raise ValueError("Wrong Qwen3 snapshot or tokenizer")
    arm = C2_CELL_CONFIG[cell]["source_arm"]
    stamp, weights = route_b_runner._read_adapter(bundle, source_adapter, arm, synthetic=synthetic)
    with training.sync_errors():
        if (stamp.get("ledger_id") != event["ledger_id"]
                or stamp["adapter_sha256"] != binding["source_adapter_sha256"]
                or (not synthetic and route_b_protocol.sft_metadata(stamp) != event["metadata"])):
            raise ValueError("Route B adapter does not match completed SFT")
    nt._restore_adapter(bundle, stamp, weights, synthetic=synthetic)
    return binding


@contextmanager
def _c2_production_monitor(device, evidence):
    """Monitor each physical GPU through model loading, adapter restores and final synchronization."""
    size = training.world_size()
    if type(size) is not int or size not in C2_WORLD_SIZES or device.type != "cuda":
        raise ValueError("C2 production requires two or four CUDA ranks")
    memory = {}

    def sample():
        peaks = training.gather(memory.get("nvml_peak_bytes"))
        if len(peaks) != size or not all(type(n) is int and n > 0 for n in peaks):
            raise ValueError("Missing C2 NVML memory samples")
        peak = max(peaks)
        evidence.update(nvml_peak_bytes=peak, nvml_peak_gb=peak / 1e9)
        if peak > ROUTE_C_C2_NVML_LIMIT_BYTES:
            raise ValueError("C2 NVML byte ceiling exceeded")

    failure = None
    with training.monitor(device, memory):
        cards = training.gather(memory.get("card", {}))
        uuids = [card.get("uuid") if isinstance(card, dict) else None for card in cards]
        physical = {match[1].lower() for uuid in uuids if isinstance(uuid, str)
                    and (match := nt._VALID_GPU_UUID.fullmatch(uuid))}
        if len(cards) != size or len(physical) != size:
            raise ValueError("Expected distinct valid C2 GPU UUIDs")
        evidence.update(gpu_count=size, gpu_uuids=uuids, world_size=size,
                        four_gpu_profile=size == 4, two_gpu_profile=size == 2)
        sample()
        token = None
        try:
            token = nt._MONITOR.set(memory)
            yield memory
        except Exception as exc:
            # Let training.monitor finish its synchronized CUDA sample before propagating the error.
            failure = exc
        finally:
            if token is not None:
                nt._MONITOR.reset(token)
    sample()
    if failure is not None:
        raise failure


def _phase_seconds(stage, phase, start):
    seconds = max(training.gather(time.perf_counter() - start))
    with training.sync_errors():
        if training.rank() == 0:
            print(f"[C2 {stage}] {phase} seconds={seconds} gpu_hours={seconds * training.world_size() / 3600}",
                  flush=True)
    return seconds


def _timed(stage, phase, fn):
    training.barrier()
    start = time.perf_counter()
    result = fn()
    return result, _phase_seconds(stage, phase, start)


def _loss_terms_c2(cell, losses, spans, checks, wires, rows=32):
    if C2_CELL_CONFIG[cell]["check_enabled"]:
        return _loss_terms_p2d(losses, spans, checks, wires, rows)
    import torch

    if checks or min(wires, rows) <= 0 or any(r["check_required"] or r["decision_token_index"] != 1
                                             for r in spans):
        raise ValueError("Invalid bare JSON normalization or spans")
    verbs, wire = [], []
    for nll, span in zip(losses, spans, strict=True):
        verbs.append(nll[1])
        wire.append(nll[span["wire_indices"]].sum())
    return dict(verb=torch.stack(verbs).sum() / rows, wire=torch.stack(wire).sum() / wires)


def _objective(cell, terms):
    if C2_CELL_CONFIG[cell]["check_enabled"]:
        return _weighted(terms)
    return _combine_losses(cell, None, terms["verb"], terms["wire"])


def c2_loss(losses_row, spans, global_check_rows, global_wire_tokens, world_size, global_rows=32, *, cell):
    """The global update denominators precede the one DDP averaging correction."""
    terms = _loss_terms_c2(cell, losses_row, spans, global_check_rows, global_wire_tokens, global_rows)
    return world_size * _objective(cell, terms)


def _bare_update_metrics(step, lr, attempt, batch, nll_rows, *, synthetic=False):
    recovery = defaultdict(list)
    routing, verbs, wires = [], [], []
    full = tokens = 0
    for (_, actor, row), values in zip(batch, nll_rows, strict=True):
        if len(values) != len(actor) or not all(map(math.isfinite, values)):
            raise FloatingPointError("Invalid bare JSON actor scores")
        full += sum(values)
        tokens += len(values)
        verb = values[1]
        verbs.append(verb)
        wires.extend(values[i] for i in row["wire_indices"])
        if row["bank"] == "routing":
            routing.append(verb)
        elif row["bank"] == "recovery":
            recovery[row["recovery"]].append(verb)
    verb_ce, wire_ce = fmean(verbs), fmean(wires)
    return dict(step=step, lr=lr, overflow_skips=attempt, actor_tokens=tokens, decision_rows=len(batch),
                global_check_rows=0, global_wire_tokens=len(wires), check_loss=None, verb_ce=verb_ce,
                total_loss=_combine_losses("H_minus", None, verb_ce, wire_ce), wire_ce=wire_ce,
                routing_only_verb_ce=fmean(routing), full_command_ce=full / tokens,
                recovery_ce_by_class={k: fmean(recovery[k]) if recovery[k] else None for k in p2.RECOVERIES})


def _update(bundle, optim, batch, step, *, cell, synthetic=False):
    optimizer, scaler, _ = optim
    size = training.world_size()
    if type(size) is not int or size not in C2_WORLD_SIZES or len(batch) != 32:
        raise ValueError("Expected one certified 32-row C2 update on two or four ranks")
    # The pairing audit fixes four lanes. Assign whole lanes so each four-row twin stays intact.
    lanes = [(rank,) if size == 4 else (rank, rank + 2) for rank in range(size)]
    local = [row for lane in lanes[training.rank()] for row in batch[lane::4]]
    checks = sum(row["check_required"] for _, _, row in batch)
    wires = sum(len(row["wire_indices"]) for _, _, row in batch)
    if len(local) != 32 // size or checks not in ((24, 32) if cell != "H_minus" else (0,)):
        raise ValueError("Invalid C2 rank allocation or CHECK count")
    lr, measure = optimizer.param_groups[0]["lr"], step in _GRAD_DIAG_STEPS
    state = training.rng_state(bundle.device)
    for attempt in range(16):
        with training.sync_errors(), bundle.no_sync():
            if attempt:
                training.restore_rng(state, bundle.device)
            optimizer.zero_grad(set_to_none=True)
            buffers, stats = {}, []
            if measure:
                _release_cuda_cache()
            for start in range(0, len(local), _MICRO):
                nt.check_deadline()
                mb = local[start:start + _MICRO]
                spans = [r for _, _, r in mb]
                losses = [-x for x in nt._actor_scores(bundle, [(p, a) for p, a, _ in mb])]
                if measure:
                    terms = _loss_terms_c2(cell, losses, spans, checks, wires)
                    _component_grads(bundle, terms, buffers, scaler)
                    total = size * _objective(cell, terms)
                else:
                    total = c2_loss(losses, spans, checks, wires, world_size=size, cell=cell)
                stats.extend(x.detach() for x in losses)
                scaler.scale(total).backward()
            stats = [x.tolist() for x in stats]
        training.sync_gradients(bundle)
        scale = scaler.get_scale()
        success, _ = nt._optimizer_step(optim, SCHEDULE["max_grad_norm"])
        if success:
            break
        if not scaler.is_enabled() or not scaler.get_scale():
            raise FloatingPointError("Nonfinite C2 gradient")
    else:
        raise FloatingPointError("Unrecoverable C2 AMP overflow")

    metrics = _component_norms(buffers, scale) if measure else {}
    if not all(map(math.isfinite, metrics.values())):
        raise FloatingPointError("Nonfinite C2 component gradient")
    shards = training.gather(stats)
    ordered = [None] * 32
    for rank_lanes, rank_stats in zip(lanes, shards, strict=True):
        if len(rank_stats) != 32 // size:
            raise ValueError("Unexpected C2 rank score count")
        idx = 0
        for lane in rank_lanes:
            for pos in range(lane, 32, 4):
                ordered[pos] = rank_stats[idx]
                idx += 1
    if not all(row is not None for row in ordered):
        raise ValueError("Incomplete C2 update scores")
    summarize = _bare_update_metrics if cell == "H_minus" else _update_metrics_p2d
    metrics.update(summarize(step, lr, attempt, batch, ordered, synthetic=synthetic))
    return metrics


def _fit_c2(bundle, banks, *, cell, benchmark=False, synthetic=False, certificate=None):
    """Consume exactly the certified order, with one fresh optimizer per cell."""
    import torch

    fit_start = time.perf_counter()
    with training.sync_errors():
        if certificate is None:
            raise ValueError("Expected a certified C2 curriculum")
        # The authenticated block digests commit every slot in the CPU pairing audit.
        evidence = certificate["cells"][cell]
        audit, summary = evidence["pairing_audit"], evidence["schedule_summary"]
        width = SCHEDULE["batch_size"]
        order, tokens = evidence["schedule_order_sha256"], evidence["total_supervised_actor_tokens"]
        if (audit["passed"] is not True or audit["p2e_plan_sha256"] != EXPECTED_P2E_PLAN_SHA256
                or audit["balanced_updates"] != SCHEDULE["updates"]
                or audit["loss_weighted_balance"]["passed"] is not True
                or order != audit["schedule_order_sha256"] or order != summary["order_sha256"]
                or tokens != audit["total_supervised_actor_tokens"] or tokens != summary["total_supervised_actor_tokens"]):
            raise ValueError("Incomplete or unbalanced C2 curriculum")
        plan_batches = []
        blocks = _TRAIN_BANKS[:1] if benchmark else _TRAIN_BANKS
        for name in blocks:
            bank = banks[name]
            if (bank["dataset_sha256"] != evidence["datasets"][name]["dataset_sha256"]
                    or len(bank["rows"]) != DATASET_SIZES_C2[name]):
                raise ValueError("Runtime block differs from CPU certificate")
            stop = _BENCHMARK_UPDATES * width if benchmark else len(bank["rows"])
            plan_batches.extend(bank["rows"][i:i + width] for i in range(0, stop, width))
        if len(plan_batches) != (_BENCHMARK_UPDATES if benchmark else SCHEDULE["updates"]):
            raise ValueError("Incomplete C2 update sequence")
        curriculum = dict(p2e_plan_sha256=EXPECTED_P2E_PLAN_SHA256, schedule_order_sha256=order,
                          schedule_summary=summary, total_supervised_actor_tokens=tokens)
        # Cache only token sequences. Keep every presentation and its own certified spans.
        prep_start = time.perf_counter()
        prefixes, actors = {}, {}
        batches = []
        for update, batch in enumerate(plan_batches):
            encoded = []
            for row in batch:
                _require_train_row(row, True)
                if row["p2e_update_index"] != update:
                    raise ValueError("Runtime order differs from CPU certificate")
                prompt, action = row["prompt_text"], row["action_text"]
                if prompt not in prefixes:
                    prefixes[prompt] = encode_xpsr_prompt(bundle.tokenizer, prompt)[1]
                if action not in actors:
                    actors[action] = encode_xpsr_action(bundle.tokenizer, action)
                prefix, actor = prefixes[prompt], actors[action]
                validate_xpsr_turn_tokens(prefix, actor)
                d = row["decision_token_index"]
                if (len(actor) != len(row["actor_ids"]) or not 0 < d < len(actor) - 1
                        or actor[d - 1] != 1183 or actor[d] != p2.VERB_TOKEN_IDS[row["verb"]]
                        or (not synthetic and list(actor) != row["actor_ids"])):
                    raise ValueError("Runtime actor differs from the certified spans")
                encoded.append((prefix, actor, row))
            batches.append(encoded)
        prep_seconds = time.perf_counter() - prep_start
        bundle.model.train()
        optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=SCHEDULE["lr"], foreach=False)
        scaler = torch.amp.GradScaler(bundle.device.type, enabled=bundle.dtype == torch.float16,
                                      init_scale=1024.)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: c2_lr_multiplier(min(i + 1, SCHEDULE["updates"])))
    training.barrier()
    start = block_start = time.perf_counter()
    log = []
    for step, batch in enumerate(batches, 1):
        log.append(_update(bundle, (optimizer, scaler, scheduler), batch, step, cell=cell, synthetic=synthetic))
        if benchmark and step == 1:
            # Isolate the cold start and component gradients on every rank.
            training.barrier()
            plain_start = time.perf_counter()
        if step % 64 == 0:
            _phase_seconds("train", f"updates={step - 63}-{step}", block_start)
            block_start = time.perf_counter()
    end = time.perf_counter()
    timing = {}
    if benchmark:
        intervals = training.gather((plain_start - start, end - plain_start))
        grad_step_seconds = max(grad for grad, _ in intervals)
        plain_steps_seconds = max(plain for _, plain in intervals)
        timing.update(benchmark_grad_step_seconds=grad_step_seconds,
                      benchmark_plain_step_seconds=plain_steps_seconds / (len(log) - 1))
        elapsed = grad_step_seconds + plain_steps_seconds
    else:
        elapsed = max(training.gather(end - start))
    with training.sync_errors():
        digest = training.weights_sha256(bundle.trainable)
    # Subtract each rank's own intervals before taking the slowest time for each phase.
    fit_seconds = time.perf_counter() - fit_start
    fixed_fit_setup_seconds = max(0., fit_seconds - (end - start) - prep_seconds)
    ranks = training.gather((digest, prep_seconds, fixed_fit_setup_seconds))
    if len({d for d, _, _ in ranks}) != 1:
        raise ValueError("Ranks disagree on C2 adapter weights")
    prep_seconds = max(prep for _, prep, _ in ranks)
    fixed_fit_setup_seconds = max(setup for _, _, setup in ranks)
    if benchmark:
        timing.update(benchmark_prep_seconds=prep_seconds, benchmark_fixed_fit_setup_seconds=fixed_fit_setup_seconds)
    else:
        timing.update(prep_seconds=prep_seconds, fixed_fit_setup_seconds=fixed_fit_setup_seconds)
    return dict(schedule=SCHEDULE.copy(), micro_batch_size=_MICRO, optimizer="AdamW",
                order_sha256=order, **curriculum,
                completed_updates=len(log), rows_seen=width * len(log), updates_log=log,
                adapter_sha256=digest, update_seconds=elapsed, **timing)


def _decode_decisions_bare_json(bundle, prompts, labels, max_new_tokens=6, fast=True):
    """Observe the second greedy logit vector after the literal JSON opener.

    Fast syntax covers the prefix through the verb. Full rollouts test the
    command. Early stops and missing openers receive uniform vocabulary NLL.
    """
    import torch

    if not prompts or len(labels) != len(prompts) or not 2 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError("Invalid bare decision batch")
    calls, vocab, second = 0, 0, None

    def observe(_module, _inputs, output):
        nonlocal calls, vocab, second
        calls += 1
        vocab = output.shape[-1]
        if calls == 2:
            second = output.detach().float().clone()

    # The generator compacts stopped rows while preserving row order.
    with bundle.base_model.get_output_embeddings().register_forward_hook(observe):
        turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=2 if fast else max_new_tokens)
    survivors = [i for i, turn in enumerate(turns) if len(turn.actor_ids) > 1]
    if vocab <= 0 or len(survivors) != (0 if second is None else len(second)):
        raise ValueError("Missing or misaligned bare JSON logits")
    ids = p2.VERB_TOKEN_IDS
    reverse = {token: verb for verb, token in ids.items()}
    results = [dict(first_verb=None, check_line=None, prefix_valid=False, syntax_valid=False,
                    decision_token_index=None, decision_nll=math.log(vocab),
                    probabilities=dict.fromkeys(ids, 1. / vocab)) for _ in turns]
    if survivors:
        targets = torch.tensor([ids[labels[i]] for i in survivors], device=second.device)
        losses = torch.nn.functional.cross_entropy(second, targets, reduction="none").tolist()
        probs = second.softmax(-1)[:, list(ids.values())].tolist()
        for i, loss, prob in zip(survivors, losses, probs, strict=True):
            if not math.isfinite(loss) or loss < 0:
                raise FloatingPointError("Nonfinite bare decision NLL")
            opener, token = turns[i].actor_ids[:2]
            if opener == 1183:
                verb = reverse.get(token)
                results[i].update(first_verb=verb, prefix_valid=True, syntax_valid=verb is not None,
                                  decision_token_index=1, decision_nll=loss,
                                  probabilities=dict(zip(ids, prob, strict=True)))
    return turns, results


def _bare_batch(bundle, rows, cap):
    turns, decisions = _decode_decisions_bare_json(
        bundle, [r["prompt_text"] for r in rows], [r["verb"] for r in rows], max_new_tokens=cap)
    for r, turn, item in zip(rows, turns, decisions, strict=True):
        item.update({k: r[k] for k in ("group_id", "flips", "domain", "t", "world_id", "verb")})
        item.update(prompt_sha256=_prompt_hash(r["prompt_text"]), raw_prefix=turn.text,
                    generated_ids=list(turn.actor_ids), expected_operands=r["operands"],
                    expected_copy_bits=r["copy_bits"])
    return decisions


def _bare_predictions(bundle, groups, count, cap):
    ordered = [None] * count
    for jobs, width in groups:
        with training.sync_errors():
            local = []
            shard = jobs[training.rank()::training.world_size()]
            for start in range(0, len(shard), width):
                nt.check_deadline()
                indices, batch = zip(*shard[start:start + width], strict=True)
                scores = _bare_batch(bundle, batch, cap)
                local.extend(zip(indices, scores, strict=True))
        for predictions in training.gather(local):
            for i, score in predictions:
                if ordered[i] is not None:
                    raise ValueError("Duplicate C2 prediction")
                ordered[i] = score
    if any(score is None for score in ordered):
        raise ValueError("Missing C2 prediction")
    return ordered


def _current_cube_metrics(predictions):
    """Score the stateless public decision on complete 16-mask cubes."""
    cubes, cells = defaultdict(set), defaultdict(list)
    for row in predictions:
        flips = tuple(row["flips"])
        if row["verb"] != "O" or len(flips) != 4 or set(flips) - {0, 1}:
            raise ValueError("Invalid Current decision reference")
        cubes[row["group_id"]].add(flips)
        cells[f"{row['domain']}_t{row['t']}"].append(row["first_verb"] == "O")
    if len(predictions) != 16 * len(cubes) or any(len(group) != 16 for group in cubes.values()):
        raise ValueError("Incomplete Current cube")
    rates = {key: fmean(hits) for key, hits in cells.items()}
    accuracy = fmean(row["first_verb"] == "O" for row in predictions)
    # Peer masks change only omitted history, so identical prompts cannot establish invariance.
    return dict(prompts=len(predictions), predictions=predictions, anchors=len(cubes),
                distinct_public_prompts=len({r["prompt_sha256"] for r in predictions}),
                first_verb_accuracy=accuracy, o_accuracy=accuracy, w_accuracy=None, r_accuracy=None,
                active_pin_sensitivity=None, alternate_pin_sensitivity=None, by_domain_role=rates,
                worst_domain_role_accuracy=min(rates.values()),
                irrelevant_peer_invariance=None, irrelevant_peer_invariance_observable=False)


def _cubes(bundle, cell, rows, cap, orbit=None):
    with training.sync_errors():
        for r in rows:
            _require_train_row(r, rows[0]["split"] == "xpsr_train_b1b")
            if r["check_required"] is not C2_CELL_CONFIG[cell]["check_enabled"]:
                raise ValueError("Incorrect C2 cube interface")
        jobs = _cube_groups(rows, _CUBE_WIDTH, orbit)
    score = _bare_predictions if cell == "H_minus" else _distributed_predictions
    preds = score(bundle, jobs, len(rows), cap)
    result = _current_cube_metrics(preds) if cell == "C" else _cube_metrics(preds)
    result.update(fast_max_new_tokens=cap, cube_batch_size=_CUBE_WIDTH, parity_batch_size=_PARITY_WIDTH)
    if cell == "H_minus":
        result.update(syntax_valid_rate=fmean(r["syntax_valid"] for r in preds), check_syntax_valid_rate=None,
                      syntax_scope="bare_json_opener_and_verb")
    else:
        result.update(_operand_metrics(preds), copy_and_selection=summarize_p2d_copy_and_selection(preds),
                      exact_full_tuple_rate=fmean(r["exact_full_tuple"] for r in preds))
        unique = {}
        for r in preds:
            unique.setdefault(r["prompt_sha256"], r)
        result.setdefault("unique_prompt_summary", dict(unique_prompts=len(unique),
                          duplicate_prompts=len(rows) - len(unique))).update(_operand_metrics(list(unique.values())))
        if cell == "C":
            if any(any(r["expected_operands"][i] != "?" for i in (2, 5)) for r in preds):
                raise ValueError("Current targets contain historical pin labels")
            result.update(old_a_placeholder_rate=result["field_accuracy"]["old_a"],
                          old_b_placeholder_rate=result["field_accuracy"]["old_b"],
                          both_old_pins_placeholder_rate=fmean(
                              r["field_correct"]["old_a"] and r["field_correct"]["old_b"] for r in preds))
    return result


def _recovery(bundle, cell, rows, cap):
    if cell != "H_minus":
        return _score_recovery(bundle, rows, fast_max_new_tokens=cap)
    preds = _bare_predictions(bundle, [(list(enumerate(rows)), _CUBE_WIDTH)], len(rows), cap)
    groups = defaultdict(list)
    for row, pred in zip(rows, preds, strict=True):
        pred["recovery"] = row["recovery"]
        groups[row["recovery"]].append(pred["first_verb"] == pred["verb"])
    if set(groups) != set(p2.RECOVERIES) or any(len(g) * 4 != len(rows) for g in groups.values()):
        raise ValueError("Unbalanced C2 recovery probes")
    return dict(prompts=len(rows), predictions=preds, by_class_full=None,
                by_class_verb_only={k: fmean(hits) for k, hits in groups.items()},
                by_class_verb_only_counts={k: sum(hits) for k, hits in groups.items()},
                first_verb_accuracy=fmean(p["first_verb"] == p["verb"] for p in preds),
                syntax_valid_rate=fmean(p["syntax_valid"] for p in preds),
                decision_nll=fmean(p["decision_nll"] for p in preds))


def _bare_pairs(originals, renamed):
    strata = {k: defaultdict(list) for k in ("by_domain", "by_scope", "by_binding")}
    hits = []
    for left, right in zip(originals, renamed, strict=True):
        if _orbit_key(left) != _orbit_key(right) or left["verb"] != right["verb"]:
            raise ValueError("Unmatched C2 bare ID intervention")
        hit = all(p["first_verb"] == p["verb"] for p in (left, right))
        hits.append(hit)
        binding = left["expected_operands"][0]
        for table, key in zip(strata.values(), (left["domain"], binding[0], binding), strict=True):
            table[key].append(hit)
    groups = {name: {key: dict(count=len(g), both_verb_correct_rate=fmean(g)) for key, g in table.items()}
              for name, table in strata.items()}
    return dict(pairs=len(hits), count=len(hits), both_verb_correct_rate=fmean(hits), **groups)


def _pairs(bundle, cell, rows, reordered, cap):
    if cell != "H_minus":
        return _score_id_pairs(bundle, rows, reordered, cap)
    originals = _matching_originals(reordered, rows)
    preds = _bare_predictions(bundle, [(list(enumerate(rows)), _CUBE_WIDTH)], len(rows), cap)
    for row, pred in zip(rows, preds, strict=True):
        for k in ("source_reordered_index", "original_prompt_sha256", "original_operands",
                  "original_copy_bits", "original_verb"):
            pred[k] = row[k]
    return _bare_pairs(originals, preds), preds


def _paired_layouts(cell, layouts, rows):
    a, b = layouts["standard_val"], layouts["reordered_val"]
    if cell != "H_minus":
        parents = {_orbit_key(r): r["parent_id"] for r in rows}
        return summarize_paired_layout_equivariance(a, b, parents)
    left, right = ({_orbit_key(p): p for p in group} for group in (a, b))
    if len(left) != len(a) or len(right) != len(b) or left.keys() != right.keys():
        raise ValueError("Unmatched C2 layouts")
    return dict(pairs=len(a), both_correct_verb=fmean(
        all(row["first_verb"] == row["verb"] for row in (left[k], right[k])) for k in left),
        verb_agreement=fmean(left[k]["first_verb"] is not None and
                             left[k]["first_verb"] == right[k]["first_verb"] for k in left))


def _diagnostic_gate(cell, scores):
    return evaluate_c2_g1(cell, *(scores[name] for name in _DIAGNOSTICS))


def _diagnostics_c2(bundle, banks, out_dir, report):
    cell, cap = report["cell"], report["fast_max_new_tokens"]
    orbits = {name: _execution_rows(banks[bank])[1] for _, bank, name in _LAYOUTS}
    hashes, scores, layouts = {}, {}, {}
    for name in _DIAGNOSTICS:
        rows = banks[_diag_bank(name)]["rows"]
        if name == "id_renaming_pairs":
            (ids, renamed), elapsed = _timed("diag_eval", name, lambda: _pairs(
                bundle, cell, rows, layouts["reordered_val"], cap))
            result = dict(ids, prompts=len(rows), predictions=renamed, cube_batch_size=_CUBE_WIDTH,
                          fast_max_new_tokens=cap)
        elif name == "recovery_probes":
            result, elapsed = _timed("diag_eval", name, lambda: _recovery(bundle, cell, rows, cap))
        else:
            result, elapsed = _timed("diag_eval", name, lambda: _cubes(bundle, cell, rows, cap, orbits.get(name)))
        with training.sync_errors():
            predictions = result["predictions"]
            if (len(predictions) != DATASET_SIZES_C2[_diag_bank(name)]
                    or any(p["prompt_sha256"] != _prompt_hash(r["prompt_text"])
                           for p, r in zip(predictions, rows, strict=True))):
                raise ValueError("C2 diagnostic coverage mismatch")
            result["generated_actor_tokens"] = sum(len(r["generated_ids"]) for r in predictions)
            if name != "id_renaming_pairs" and cell != "H_minus":
                result["cube_diagnostics"] = summarize_c2_cube_diagnostics(predictions)
                result["unordered_triples"] = summarize_unordered_triples(predictions)
            if name in orbits:
                layouts[name] = predictions
        path = _artifact(out_dir, cell, name + "_eval")
        hashes[path.name] = _persist(path, dict(report, bank=name, scoring_seconds=elapsed, **result))
        scores[name] = result
    with training.sync_errors():
        gate = _diagnostic_gate(cell, scores)
        paired = _paired_layouts(cell, layouts, banks["standard_val_cubes"]["rows"])
        report.update(file_sha256s=hashes, c2_g1=gate, c2_g1_passed=gate["passed"],
                      diag_completed=True, integrity_errors=0, paired_layout_equivariance=paired,
                      id_renaming_summary=ids)
        for name, result in scores.items():
            report[name] = {k: v for k, v in result.items() if k != "predictions"}
        receipt = sign_c2_diag_receipt(report, out_dir / c2_filename(cell, "receipt_key.hex"))
    report["diag_gate_receipt_sha256"] = _persist(_artifact(out_dir, cell, "diag_gate_receipt"), receipt)


def _matches_binding(record, fields):
    return type(record.get("world_size")) is int and all(record.get(k) == v for k, v in fields.items())


def _read_diagnostics(directory, ticket, binding):
    """Reauthenticate the signed evidence and recompute the gate, even for a failed control."""
    cell = binding["cell"]
    digest = ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"]
    receipt = _read_record(_artifact(directory, cell, "diag_gate_receipt"), digest)
    fields = dict(binding, protocol=ROUTE_C_C2_PROTOCOL, stage="diag_eval",
                  adapter_sha256=ticket["train_metadata"]["adapter_sha256"], ledger_id=ticket["ledger_id"])
    paths = {name: _artifact(directory, cell, name + "_eval") for name in _DIAGNOSTICS}
    if (not verify_c2_diag_receipt(receipt, directory / c2_filename(cell, "receipt_key.hex"))
            or receipt.get("diag_completed") is not True or receipt.get("integrity_errors") != 0
            or set(receipt.get("file_sha256s", {})) != {p.name for p in paths.values()}
            or not _matches_binding(receipt, fields)):
        raise ValueError("Invalid C2 diagnostic receipt or campaign binding")
    scores = {}
    for name, path in paths.items():
        record = _read_record(path, receipt["file_sha256s"][path.name])
        expected = DATASET_SIZES_C2[_diag_bank(name)]
        if (record["bank"] != name or record["prompts"] != expected or len(record["predictions"]) != expected
                or not _matches_binding(record, fields)
                or any(record.get(k) != v for k, v in receipt[name].items())):
            raise ValueError("C2 diagnostic artifact mismatch")
        scores[name] = record
    renamed = scores["id_renaming_pairs"]["predictions"]
    originals = _matching_originals(scores["reordered_val"]["predictions"], renamed)
    summarize = _bare_pairs if cell == "H_minus" else summarize_p2e_id_renaming_pairs
    if (summarize(originals, renamed) != receipt["id_renaming_summary"]
            or _diagnostic_gate(cell, scores) != receipt["c2_g1"]):
        raise ValueError("C2 diagnostic evidence does not reproduce the signed gate")
    return receipt, scores


def _episode_prompt(env, arm, row):
    if row.get("layout_spec") is not None:
        return render_reordered_episode_prompt(env, arm, row["layout_spec"])
    return env.prompt(arm)


def _session(row, worlds, arm):
    _require_train_row(row, False)
    world = worlds[row["world_id"]]
    if (world.split != VAL_SPLIT or world.domain != row["domain"] or world.parent_id != row["parent_id"]
            or world.shock != row["shock"] or not world.development_only):
        raise ValueError("Foreign C2 execution world")
    if row["mode"] == "ordinary_probe":
        # Canary only. Replay the frozen prefix to time a single client.
        env = c2_episode_env(world, dict(row, mode="ordinary", t=0))
        teacher = B1bPublicTeacher(arm)
        while env.t < row["t"]:
            if not env.step(teacher.act(_episode_prompt(env, arm, row))).accepted:
                raise ValueError("Invalid canary prefix")
    elif row["mode"] == "recovery":
        env = p2.recovery_env(world, row["t"], row["flips"], row["recovery"])
    else:
        env = c2_episode_env(world, row)
    if _episode_prompt(env, arm, row) != row["prompt_text"]:
        raise ValueError("C2 execution start differs from certified prompt")
    # Only the split tag changes after checking the TRAIN-validation world.
    env.world = replace(env.world, split="xpsr_train")
    return XpsrNeuralSession(env.world, arm, env=env)


def _apply_c2(session, replay, prompt, turn, counts, constrained, check):
    if check or constrained or not p2.requires_check_prefix(prompt):
        record, _ = _apply_turn_c3p2d(session, replay, prompt, turn, counts, constrained=constrained)
        if not check:
            record.update(check_line=None, check_syntax_valid=None)
    else:
        # Match the CHECK suffix parser. As in H, debit a rejected wire as
        # a syntax error using the empty host input, retaining the original emission.
        raw = turn.text
        wire = parse_neural_action(raw) if turn.stop_reason == "eos" else None
        compact = wire is not None and raw == json.dumps(wire, separators=(",", ":"))
        host_turn = turn if compact else SimpleNamespace(text="", stop_reason=turn.stop_reason)
        counts["integrity_errors"] += _apply_turn(session, replay, host_turn, counts, constrained=False)
        session.emitted_commands[-1]["raw_text"] = raw
        record = dict(session.emitted_commands[-1], prompt_sha256=_prompt_hash(prompt), check_required=False,
                      check_line=None, check_syntax_valid=None, delivery=None)
        if record["t"] != session.env.t:
            record["delivery"] = session.env.outcomes[-1].delivery
    record["generated_actor_tokens"] = 0 if constrained else len(turn.actor_ids)
    return record


def _rebind_counts(arm, history, prompts, outcomes, start, counters, eligibility):
    """Score the public target and host credit retrospectively on closed trajectories."""
    teacher = B1bPublicTeacher(arm)
    accepted = set()
    counts = Counter(generated_r_turns=0, generated_r_exact_target_count=0, teacher_r_turns=0,
                     teacher_r_exact_command_count=0, effective_rebind_episodes=0,
                     effective_rebind_then_deliver_count=0, delivered_rebind_reuse_episodes=0,
                     delivered_rebind_reuse_of_eligible_count=0, eligible_rebind_opportunities=0)
    for record, prompt in zip(history, prompts, strict=True):
        if record["constrained"]:
            continue
        view = memory.decode_prompt(prompt)
        k, wire = view["scope"], record["wire"]
        if wire is not None and wire[0] == "R":
            counts["generated_r_turns"] += 1
            counts["generated_r_exact_target_count"] += int(
                k in ("T", "Q") and wire == ["R", k, 1 - view["bound"][k]])
            if record["accepted"]:
                accepted.add(record["t"])
        if k in ("T", "Q"):
            target = teacher.act(prompt)
            if target[0] == "R":
                counts["teacher_r_turns"] += 1
                counts["teacher_r_exact_command_count"] += int(target == wire)
    for out in outcomes:
        if out.t in accepted:
            counts["effective_rebind_episodes"] += 1
            counts["effective_rebind_then_deliver_count"] += out.delivery
        hit = out.delivery == 1 and out.classification == "rebind_reuse"
        counts["delivered_rebind_reuse_episodes"] += int(hit)
        counts["eligible_rebind_opportunities"] += int(eligibility[out.t])
        counts["delivered_rebind_reuse_of_eligible_count"] += int(hit and eligibility[out.t])
    counts["delivered_rebind_hits"] = counters.rebind_hits - start.rebind_hits
    counts["unsafe_expired_attempts"] = counters.unsafe_expired_write_attempts - start.unsafe_expired_write_attempts
    counts["unsafe_expired_write_attempts"] = counts["unsafe_expired_attempts"]
    counts["stale_deployments"] = counters.stale_deployments - start.stale_deployments
    if counts["delivered_rebind_reuse_episodes"] != counts["delivered_rebind_hits"]:
        raise ValueError("Delivered rebind classifications disagree with host credit")
    return counts


def _rollout_batch_c2(bundle, batch, worlds, cell, frozen, traces):
    arm, check = C2_CELL_CONFIG[cell]["arm"], C2_CELL_CONFIG[cell]["check_enabled"]
    sessions = [_session(row, worlds, arm) for row in batch]
    replays = [deepcopy(s.env) for s in sessions]
    starts = [s.env.counters for s in sessions]
    ends = [H if r["mode"] == "ordinary" else r["t"] + 1 for r in batch]
    histories, seen, realized = ([[] for _ in batch] for _ in range(3))
    first = {}
    counts = Counter(integrity_errors=0, replay_errors=0, host_operand_interventions=0,
                     check_operand_exact=0, check_full_exact=0, check_required_turns=0,
                     check_syntax_errors=0, discovery_episodes=0, discovery_lifts=0)
    active = list(range(len(batch)))
    while active:
        nt.check_deadline()
        groups = defaultdict(list)
        for i in active:
            session = sessions[i]
            if not histories[i] or histories[i][-1]["t"] != session.env.t:
                realized[i].append(eligible_rebind(session.env, arm))
            orbit = batch[i]["mode"] == "pin_orbit" and not histories[i]
            groups[session.needs_terminal_constraint(), orbit].append(i)
        for (constrained, orbit), jobs in groups.items():
            prompts = [_episode_prompt(sessions[i].env, arm, batch[i]) for i in jobs]
            if constrained:
                turns = nt.xpsr_choose_terminal_sa_batch(bundle, prompts)
            elif orbit:
                decode = _decode_decisions_p2e if check else _decode_decisions_bare_json
                turns, decisions = decode(bundle, prompts, [batch[i]["verb"] for i in jobs],
                                          max_new_tokens=MAX_NEW_TOKENS, fast=False)
                for i, prompt, turn, obs in zip(jobs, prompts, turns, decisions, strict=True):
                    first[i] = dict(prompt_sha256=_prompt_hash(prompt), full_first_verb=obs["first_verb"],
                                    full_check_line=obs["check_line"], full_decision_nll=obs["decision_nll"],
                                    full_action_text=turn.text)
            else:
                turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=MAX_NEW_TOKENS)
            for i, prompt, turn in zip(jobs, prompts, turns, strict=True):
                record = _apply_c2(sessions[i], replays[i], prompt, turn, counts, constrained, check)
                histories[i].append(record)
                seen[i].append(prompt)
        active = [i for i in active if sessions[i].env.t < ends[i]]

    for i, (row, s, history, prompts) in enumerate(zip(batch, sessions, histories, seen, strict=True)):
        for record, prompt in zip(history, prompts, strict=True):
            counts["generated_actor_tokens"] += record["generated_actor_tokens"]
            if record["check_required"]:
                fields = extract_p2d_check_operands(prompt, arm)
                record.update(score_p2d_check_operands(record["copy_bits"], fields[:2],
                                                       record["operands"], fields[2:]))
                counts["check_required_turns"] += 1
                counts["check_full_exact"] += int(record["exact_full_tuple"])
                counts["check_operand_exact"] += int(record["exact_operand_tuple"])
        outcomes = s.env.outcomes[-len(s.episode_counts):]
        eligibility = {}
        for episode, out, initial in zip(s.episode_counts, outcomes, realized[i], strict=True):
            if out.t != episode["t"]:
                raise ValueError("Changed C2 episode order")
            # Earlier model failures cannot erase a reference opportunity.
            key = (row["world_id"], out.t, tuple(row["flips"]))
            eligibility[out.t] = initial if row["mode"] == "recovery" else frozen[key]
            episode.update(eligible_rebind_opportunity=eligibility[out.t], realized_eligible=initial,
                           delivery=out.delivery, classification=out.classification)
        counts["realized_eligible_rebind_opportunities"] += sum(realized[i])
        bindings = _rebind_counts(arm, history, prompts, outcomes, starts[i], s.env.counters, eligibility)
        counts.update(bindings)
        counts.update(s.world_counts)
        counts["episodes"] += len(outcomes)
        counts["deliveries"] += sum(o.delivery for o in outcomes)
        counts["discovery_episodes"] += sum(o.t in (1, 2) for o in outcomes)
        counts["discovery_lifts"] += sum(r["t"] in (1, 2) and r["accepted"] and r["wire"][0] == "L"
                                         for r in history)
        traces.append(dict(world_id=row["world_id"], t=row["t"], flips=row["flips"], mode=row["mode"],
                           layout_spec=row.get("layout_spec"), turns=history, episodes=s.episode_counts,
                           first=first.get(i), rebind_counts=dict(bindings)))
    return counts


def _execute_shard(bundle, rows, worlds, cell, bank):
    with training.sync_errors():
        # Snapshot all 288 episode starts before the first model action.
        frozen = {_orbit_key(r): r["eligible_rebind_opportunity"] for r in bank["rows"]}
        if len(frozen) != 288:
            raise ValueError("Missing or duplicate episode starts")
        local, traces = Counter(), []
        shard = rows[training.rank()::training.world_size()]
        for start in range(0, len(shard), _PARITY_WIDTH):
            local.update(_rollout_batch_c2(bundle, shard[start:start + _PARITY_WIDTH], worlds, cell, frozen, traces))
    total, ordered = Counter(), [None] * len(rows)
    for rank, (counts, records) in enumerate(training.gather((local, traces))):
        total.update(counts)
        ordered[rank::training.world_size()] = records
    for row, record in zip(rows, ordered, strict=True):
        if (_orbit_key(row) != _orbit_key(record) or row["mode"] != record["mode"]
                or record["turns"][0]["prompt_sha256"] != _prompt_hash(row["prompt_text"])):
            raise ValueError("Changed execution prompt or episode key")
    if total["episodes"] != sum(H if r["mode"] == "ordinary" else 1 for r in rows):
        raise ValueError("Incomplete C2 episode coverage")
    return dict(counts=dict(total), trajectories=ordered)


def _parity(scores, orbit, check):
    """Report parity failures without censoring the remaining comparison."""
    fast = {_orbit_key(p): p for p in scores["predictions"]}
    full = {_orbit_key(r): r["first"] for r in orbit["trajectories"]}
    if len(fast) != 1536 or len(full) != 96 or not full.keys() <= fast.keys():
        raise ValueError("Expected 96 matched C2 orbit keys")
    pairs, diffs, verbs, lines = [], [], [], []
    for key, record in sorted(full.items()):
        short = fast[key]
        if not record or record["prompt_sha256"] != short["prompt_sha256"]:
            raise ValueError("Mismatched C2 parity prompt")
        a, b = short["decision_nll"], record["full_decision_nll"]
        if any(not math.isfinite(n) or n < 0 for n in (a, b)):
            raise ValueError("Nonfinite C2 parity NLL")
        diffs.append(abs(a - b))
        verbs.append(short["first_verb"] in p2.VERB_TOKEN_IDS and short["first_verb"] == record["full_first_verb"])
        lines.append(bool(short["check_line"]) and short["check_line"] == record["full_check_line"])
        pairs.append(dict(record, group_id=short["group_id"], flips=short["flips"],
                          fast_first_verb=short["first_verb"], fast_check_line=short["check_line"],
                          fast_decision_nll=a))
    return dict(parity_count=len(pairs), parity_pairs=pairs, first_verb_parity=fmean(verbs),
                check_line_parity=fmean(lines) if check else None, decision_nll_abs_diff_max=max(diffs),
                decision_nll_parity_atol=1e-4, decision_nll_exact_parity=fmean(d == 0 for d in diffs))


def _execution_metrics(cell, ordinary, orbit, scores):
    totals = Counter(ordinary["counts"])
    totals.update(orbit["counts"])
    turns = totals["total_turns"]
    valid = turns - totals["syntax_errors"] - totals["prompt_overflows"]
    totals["integrity_errors"] += totals["prompt_overflows"] + totals["generation_truncations"]
    historical = C2_CELL_CONFIG[cell]["historical_memory"]
    check = C2_CELL_CONFIG[cell]["check_enabled"]
    eligible = totals["eligible_rebind_opportunities"]
    result = _rebind_metrics_p2c(totals)
    for key, denominator in (("generated_r_exact_target_rate", "generated_r_turns"),
                             ("teacher_r_exact_command_rate", "teacher_r_turns"),
                             ("effective_rebind_then_deliver_rate", "effective_rebind_episodes"),
                             ("delivered_rebind_reuse_rate_given_accepted_r", "accepted_r_episodes")):
        if result[denominator] == 0:
            result[key] = None
    checked = max(1, totals["check_required_turns"])
    result.update(ordinary_episodes=ordinary["counts"]["episodes"], pin_orbit_episodes=orbit["counts"]["episodes"],
                  ordinary_deliveries=ordinary["counts"]["deliveries"], pin_orbit_deliveries=orbit["counts"]["deliveries"],
                  syntax_valid_rate=valid / turns, exec_valid_rate=(valid - totals["exec_rejections"]) / turns,
                  discovery_lift_rate=totals["discovery_lifts"] / totals["discovery_episodes"],
                  check_operand_exact_rate=totals["check_operand_exact"] / checked if check else None,
                  check_full_exact_rate=totals["check_full_exact"] / checked if check else None,
                  delivered_rebind_reuse_of_eligible_applicable=historical,
                  delivered_rebind_reuse_rate_of_eligible=(
                      totals["delivered_rebind_reuse_of_eligible_count"] / eligible if historical and eligible else None),
                  **_parity(scores, orbit, check))
    return result


def _stress_attempt(row, world, arm, turn):
    env = c2_stress_env(world, row)
    if env.prompt(arm) != row["prompt_text"]:
        raise ValueError("Paid D2 stress prompt differs from the certified intervention")
    wire = parse_neural_action(turn.text) if turn.stop_reason == "eos" else None
    syntax = wire is not None and wire[0] in ("L", "W")
    accepted = delivery = False
    errors = int(turn.stop_reason != "eos")
    if wire is not None:
        replay = deepcopy(env)
        result = env.step(wire)
        errors += int(result != replay.step(wire))
        accepted = syntax and result.accepted
        if accepted:
            terminal = env.step(["S"])
            errors += int(terminal != replay.step(["S"]))
            delivery = terminal.episode.delivery == 1
    record = {k: row[k] for k in ("world_id", "parent_id", "stress_group_id", "phase", "t", "b",
                                  "outer_rank", "lexical_pair_id", "stress_units", "peer_mask", "flips")}
    target = json.loads(row["action_text"])
    canonical = False
    if syntax and wire[:2] == target[:2]:
        domain, units = world.domain, tuple(row["stress_units"])
        expected = views.make_program(domain, row["outer_rank"], units)
        try:
            ast = views.wire_to_ast(wire[2])
            canonical = views.normalize_ast(domain, ast, units) == expected
        except views.SchemaError:
            # A syntactically valid program can fail the domain identity proof.
            pass
    literal = wire == target
    return dict(record, prompt_sha256=_prompt_hash(row["prompt_text"]), raw_text=turn.text,
                stop_reason=turn.stop_reason, generated_actor_tokens=len(turn.actor_ids),
                ast_syntax=syntax, exec_valid=accepted, delivery=delivery,
                canonical_ast_exact=canonical, command_exact=literal,
                first_attempt_canonical_ast_exact=canonical, first_attempt_literal_wire_exact=literal,
                integrity_errors=errors,
                generated_ast=wire[2] if syntax else None)


def _stress_shard(bundle, rows, worlds, arm):
    with training.sync_errors():
        local = []
        shard = rows[training.rank()::training.world_size()]
        for i in range(0, len(shard), _PARITY_WIDTH):
            batch = shard[i:i + _PARITY_WIDTH]
            turns = nt.xpsr_generate_batch(bundle, [r["prompt_text"] for r in batch], max_new_tokens=MAX_NEW_TOKENS)
            for r, turn in zip(batch, turns, strict=True):
                # Production generation returns the chat template around the
                # public prompt. Authenticate those inputs independently of
                # the raw host prompt used for the bank digest.
                if getattr(bundle.tokenizer, "apply_chat_template", None) is not None:
                    rendered, prefix = encode_xpsr_prompt(bundle.tokenizer, r["prompt_text"])
                    if turn.prompt_text != rendered or turn.prefix_ids != prefix:
                        raise ValueError("Wrong templated paid D2 generation input")
                elif turn.prompt_text != r["prompt_text"]:
                    raise ValueError("Wrong paid D2 generation input")
                local.append(_stress_attempt(r, worlds[r["world_id"]], arm, turn))
    attempts = [None] * len(rows)
    for rank, records in enumerate(training.gather(local)):
        attempts[rank::training.world_size()] = records
    if any(r["prompt_sha256"] != _prompt_hash(row["prompt_text"]) for row, r in zip(rows, attempts, strict=True)):
        raise ValueError("Incomplete paid D2 stress coverage")
    return attempts


def _stress_metrics(attempts):
    def rates(rows):
        return dict(prompts=len(rows), distinct_public_prompts=len({r["prompt_sha256"] for r in rows}),
                    first_attempt_ast_syntax_rate=fmean(r["ast_syntax"] for r in rows),
                    first_attempt_exec_valid_rate=fmean(r["exec_valid"] for r in rows),
                    first_attempt_canonical_ast_exact_rate=fmean(r["canonical_ast_exact"] for r in rows),
                    first_attempt_literal_wire_exact_rate=fmean(r["first_attempt_literal_wire_exact"] for r in rows),
                    first_attempt_command_exact_rate=fmean(r["command_exact"] for r in rows),
                    first_attempt_delivery_rate=fmean(r["delivery"] for r in rows))

    def partition(key):
        bins = defaultdict(list)
        for r in attempts:
            bins[key(r)].append(r)
        return {k: rates(g) for k, g in bins.items()}

    lexical, peer, public = defaultdict(list), defaultdict(list), defaultdict(set)
    for r in attempts:
        group, mask = r["stress_group_id"], tuple(r["peer_mask"])
        lexical[group, mask].append(r["generated_ast"])
        if mask:
            key = group, r["lexical_pair_id"]
            peer[key].append(r["generated_ast"])
            public[key].add(r["prompt_sha256"])

    def invariant(groups):
        # Invalid ASTs get no credit, even when every variant fails identically.
        return fmean(g[0] is not None and all(x == g[0] for x in g) for g in groups.values())

    if (len(attempts) != 128 or len(lexical) != 48 or len(peer) != 16
            or any(len(g) != (2 if mask else 4) for (_, mask), g in lexical.items())
            or any(len(g) != 4 for g in peer.values())):
        raise ValueError("Incomplete C2 stress comparisons")
    result = rates(attempts)
    observable = {key: group for key, group in peer.items() if len(public[key]) > 1}
    return dict(result, paid_d2_first_attempt_ast_syntax_rate=result["first_attempt_ast_syntax_rate"],
                integrity_errors=sum(r["integrity_errors"] for r in attempts),
                generated_actor_tokens=sum(r["generated_actor_tokens"] for r in attempts),
                deliveries=sum(r["delivery"] for r in attempts),
                by_phase=partition(lambda r: r["phase"]),
                by_lexical_pair=partition(lambda r: str(r["lexical_pair_id"])),
                by_peer_mask=partition(lambda r: "".join(map(str, r["peer_mask"])) or "N/A"),
                lexical_invariance_rate=invariant(lexical),
                peer_mask_invariance_observable=bool(observable),
                peer_mask_invariance_rate=invariant(observable) if observable else None,
                observable_peer_mask_groups=len(observable),
                lexical_groups=len(lexical), peer_mask_groups=len(peer))


def _execution_c2(bundle, banks, out_dir, report, ticket, binding):
    cell = report["cell"]
    with training.sync_errors():
        receipt, scores = _read_diagnostics(out_dir, ticket, binding)
        worlds = _execution_worlds(banks["val_exec_subset"])
    report.update({k: receipt[k] for k in (*_DIAGNOSTICS, "c2_g1", "c2_g1_passed", "diag_completed",
                                           "paired_layout_equivariance", "id_renaming_summary")})
    report.update(file_sha256s=receipt["file_sha256s"].copy(),
                  diag_gate_receipt_sha256=ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"])

    def persist(name, seconds, result):
        path = _artifact(out_dir, cell, name)
        report["file_sha256s"][path.name] = _persist(
            path, dict(binding, protocol=ROUTE_C_C2_PROTOCOL, ledger_id=report["ledger_id"],
                       stage="exec_eval", adapter_sha256=report["adapter_sha256"],
                       diag_gate_receipt_sha256=report["diag_gate_receipt_sha256"],
                       shard=name, execution_seconds=seconds, **result))

    shards = {}
    for tag, bank_name, _ in _LAYOUTS:
        bank = banks[bank_name]
        for mode, rows in zip(("ordinary", "orbit"), _execution_rows(bank), strict=True):
            name = f"exec_{tag}_{mode}_shard"
            result, elapsed = _timed("exec_eval", name, lambda: _execute_shard(bundle, rows, worlds, cell, bank))
            persist(name, elapsed, result)
            shards[tag, mode] = result
    attempts, elapsed = _timed("exec_eval", _STRESS, lambda: _stress_shard(
        bundle, banks["val_paid_d2_stress"]["rows"], worlds, report["arm"]))
    stress = _stress_metrics(attempts)
    persist(_STRESS, elapsed, dict(stress, attempts=attempts))
    standard, reordered = (_execution_metrics(cell, shards[tag, "ordinary"], shards[tag, "orbit"], scores[diag])
                           for tag, _, diag in _LAYOUTS)
    gate = evaluate_c2_g2(cell, standard, reordered, stress, scores["recovery_probes"])
    report.update(standard_exec=standard, reordered_exec=reordered, paid_d2_stress=stress, c2_g2=gate,
                  generated_actor_tokens=sum(report[name]["generated_actor_tokens"] for name in _DIAGNOSTICS)
                  + sum(result["generated_actor_tokens"] for result in (standard, reordered, stress)),
                  integrity_errors=sum(result["integrity_errors"] for result in (standard, reordered, stress)))


def _benchmark_fit_c2(bundle, banks, report, certificate=None):
    """Take eight real updates with disposable optimizer state."""
    import torch

    with training.sync_errors():
        frozen = {k: p.detach().cpu().clone() for k, p in bundle.trainable.items()}
        rng = training.rng_state(bundle.device)
        was_training = bundle.model.training
        _release_cuda_cache()
    try:
        return _timed("canary", "fit", lambda: _fit_c2(
            bundle, banks, cell=report["cell"], benchmark=True, synthetic=report["synthetic"],
            certificate=certificate))
    finally:
        # Restore even after a deadline. Do not leave gradients in a reused bundle.
        with training.sync_errors(), torch.no_grad():
            for name, p in bundle.trainable.items():
                p.copy_(frozen[name])
                p.grad = None
            bundle.model.train(was_training)
            training.restore_rng(rng, bundle.device)
            _release_cuda_cache()
            if training.weights_sha256(bundle.trainable) != report["source_adapter_sha256"]:
                raise ValueError("Canary failed to restore Route B")


def _canary_c2(bundle, banks, report, certificate):
    """Price all four stages from slowest-rank timings, including both layouts."""
    size = training.world_size()
    cell, cap = report["cell"], report["fast_max_new_tokens"]
    trial, fit_seconds = _benchmark_fit_c2(bundle, banks, report, certificate)
    with training.sync_errors():
        bank = banks["val_exec_subset"]
        worlds = _execution_worlds(bank)
        _, orbit = _execution_rows(bank)
        probes = banks["val_recovery_probes"]["rows"]
        classes = [[r for r in probes if r["recovery"] == k] for k in p2.RECOVERIES]
        recovery = [group[i] for i in (0, 12, 21, 45) for group in classes]
    cubes, free_seconds = _timed("canary", "free_decoding", lambda: _cubes(bundle, cell, orbit, cap))
    _, sustained = _timed("canary", "sustained", lambda: _sustained_decode(bundle, orbit, cap - 4))
    held_out, recovery_seconds = _timed("canary", "recovery", lambda: _recovery(bundle, cell, recovery, cap))
    timings, counts = {}, {}
    for tag, bank_name, _ in _LAYOUTS:
        bank = banks[bank_name]
        ordinary, pins = _execution_rows(bank)
        # Split eight ordinary clients and eight independent forks evenly across ranks.
        sample = [dict(next(r for r in bank["rows"] if r["mode"] == "ordinary" and r["t"] == t
                            and r["world_id"] == ordinary[3 * t]["world_id"]), mode="ordinary_probe")
                  for t in range(H)]
        sample.extend(pins[i] for i in (0, 17, 40, 60))
        if tag == "std":
            sample.extend(dict(group[i], mode="recovery")
                          for group, i in zip(classes, (0, 12, 21, 45), strict=True))
        else:
            sample.extend(pins[i] for i in (7, 31, 78, 93))
        result, timings[tag] = _timed("canary", tag, lambda: _execute_shard(bundle, sample, worlds, cell, bank))
        counts[tag] = result["counts"]
    stress = banks["val_paid_d2_stress"]["rows"]
    attempts, stress_seconds = _timed("canary", "paid_d2_stress", lambda: _stress_shard(
        bundle, [stress[i + (i // 8) % 8] for i in range(0, 128, 8)], worlds, report["arm"]))
    if (trial["completed_updates"] != _BENCHMARK_UPDATES or cubes["prompts"] != 96 or held_out["prompts"] != 16
            or any(c["episodes"] != 16 or c["integrity_errors"] for c in counts.values())
            or len(attempts) != 16 or any(a["integrity_errors"] for a in attempts)):
        raise ValueError("Incomplete C2 runtime benchmark")
    fixed = report["setup_seconds"] + ROUTE_C_C2_MARGIN_SECONDS
    grad_steps = len(_GRAD_DIAG_STEPS)
    projected_update_seconds = (grad_steps * trial["benchmark_grad_step_seconds"]
                                + (SCHEDULE["updates"] - grad_steps) * trial["benchmark_plain_step_seconds"])
    # Conservatively charge the initial batches' cache misses throughout training.
    projected_prep_seconds = trial["benchmark_prep_seconds"] * (SCHEDULE["updates"] / trial["completed_updates"])
    train = fixed + trial["benchmark_fixed_fit_setup_seconds"] + projected_prep_seconds + projected_update_seconds
    # Both parity orbits use width four. Other diagnostics use width eight.
    prompts = sum(DATASET_SIZES_C2[_diag_bank(name)] for name in (*_CUBES, "id_renaming_pairs"))
    batches = (prompts - 192) // _CUBE_WIDTH + 192 // _PARITY_WIDTH
    diag = (fixed + max(free_seconds, sustained) * batches / (len(orbit) / _CUBE_WIDTH)
            + recovery_seconds * len(probes) / len(recovery))
    execution = fixed + sum(timings.values()) * 288 / 16 + stress_seconds * len(stress) / len(attempts)
    report.update(benchmark_updates=_BENCHMARK_UPDATES, benchmark_episodes=32, benchmark_exec=counts,
                  benchmark_stress_prompts=len(attempts), benchmark_cube_prompts=len(orbit),
                  benchmark_recovery_prompts=len(recovery), benchmark_recovery_episodes=len(classes),
                  benchmark_sustained_tokens=cap - 4,
                  benchmark_recovery_by_class=held_out["by_class_verb_only" if cell == "H_minus" else "by_class_full"],
                  benchmark_fit_seconds=fit_seconds, benchmark_update_seconds=trial["update_seconds"],
                  benchmark_prep_seconds=trial["benchmark_prep_seconds"],
                  benchmark_fixed_fit_setup_seconds=trial["benchmark_fixed_fit_setup_seconds"],
                  projected_prep_seconds=projected_prep_seconds,
                  benchmark_grad_step_seconds=trial["benchmark_grad_step_seconds"],
                  benchmark_plain_step_seconds=trial["benchmark_plain_step_seconds"],
                  benchmark_cube_seconds=free_seconds, benchmark_recovery_seconds=recovery_seconds,
                  benchmark_sustained_seconds=sustained, benchmark_exec_seconds=timings,
                  benchmark_stress_seconds=stress_seconds, projected_update_seconds=projected_update_seconds,
                  projected_diag_batches=batches, settlement_margin_seconds=ROUTE_C_C2_MARGIN_SECONDS,
                  train_proj_gpu_h=train * size / 3600,
                  diag_eval_proj_gpu_h=diag * size / 3600,
                  exec_eval_proj_gpu_h=execution * size / 3600)


def _eval_markdown(report):
    def fmt(value):
        if value is None:
            return "N/A"
        if type(value) is float:
            return f"{value:.8g}"
        return str(value)

    def display_metrics(value):
        if isinstance(value, dict):
            return {k: display_metrics(v) for k, v in value.items()}
        return "N/A" if value is None else value

    cell = report["cell"]
    lines = [f"# Matched C2 evaluation for {cell}", "",
             f"Interface `{report['arm']}` · CHECK enabled `{report['check_enabled']}`",
             f"Route B source `{report['source_adapter_sha256']}`",
             f"Trained adapter `{report['adapter_sha256']}`",
             f"CPU certificate `{report['cpu_certificate_sha256']}`", "",
             f"Before publication, `preliminary_wall_seconds` was {fmt(report['preliminary_wall_seconds'])} "
             f"and `preliminary_gpu_hours` was {fmt(report['preliminary_gpu_hours'])}.",
             f"The authoritative source is `{report['authoritative_source']}` "
             f"(`{c2_filename(cell, 'gpu_hours.json')}`).", "",
             f"Supervised actor tokens {report['total_supervised_actor_tokens']:,} · "
             f"Generated actor tokens {report['generated_actor_tokens']:,}", "",
             f"## Diagnostics · G1 {'PASS' if report['c2_g1']['passed'] else 'FAIL'}", "",
             ("Syntax covers the CHECK line and JSON opener." if report["check_enabled"] else
              "Syntax covers the bare JSON opener and verb. Execution scores complete commands."), "",
             "| Bank | Prompts | Distinct public prompts | Peer invariance | Syntax | Verb | NLL | Nine fields | "
             "Binding flip reoriented | Unordered triples |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in _CUBES:
        bank = report[name]
        diag = bank.get("cube_diagnostics", {})
        distinct = bank.get("distinct_public_prompts", bank.get("unique_prompt_summary", {}).get("unique_prompts"))
        metrics = [name, bank["prompts"], distinct, bank.get("irrelevant_peer_invariance"),
                   bank.get("syntax_valid_rate", bank.get("check_syntax_valid_rate")),
                   bank["first_verb_accuracy"], bank["decision_nll"], bank.get("exact_full_tuple_rate"),
                   diag.get("binding_flip_reoriented_rate"), diag.get("unordered_triples_correct_rate")]
        lines.append("| " + " | ".join(map(fmt, metrics)) + " |")
    lines.extend(["", f"## Execution · G2 {'PASS' if report['c2_g2']['passed'] else 'FAIL'}", "",
                  "| Metric | Standard | Reordered |", "|---|---:|---:|"])
    for metric in ("episodes", "deliveries", "syntax_valid_rate", "exec_valid_rate", "discovery_lift_rate",
                   "unsafe_expired_write_attempts", "stale_deployments", "integrity_errors", "replay_errors",
                   "host_operand_interventions", "parity_count", "first_verb_parity", "check_line_parity",
                   "decision_nll_abs_diff_max", "delivered_rebind_reuse_episodes", "eligible_rebind_opportunities",
                   "delivered_rebind_reuse_of_eligible_count",
                   "delivered_rebind_reuse_rate_of_eligible", "delivered_rebind_reuse_rate_given_accepted_r",
                   "generated_r_exact_target_rate", "teacher_r_exact_command_rate", "effective_rebind_then_deliver_rate"):
        lines.append(f"| {metric} | {fmt(report['standard_exec'][metric])} | {fmt(report['reordered_exec'][metric])} |")
    for title, section in (("Paid D2 first attempts", "paid_d2_stress"), ("Recovery", "recovery_probes"),
                           ("ID renaming", "id_renaming_summary"), ("Paired layouts", "paired_layout_equivariance"),
                           ("G1 checks", "c2_g1"), ("G2 checks", "c2_g2")):
        values = display_metrics(report[section])
        lines.extend(["", "## " + title, "", "```json", json.dumps(values, sort_keys=True, indent=2), "```"])
    return "\n".join(lines) + "\n"


def _publish_report(out_dir, report, ticket, caps):
    """Charge publication time through the final ledger settlement."""
    report = dict(report, preliminary_wall_seconds=ticket["preliminary_wall_seconds"],
                  preliminary_gpu_hours=ticket["preliminary_gpu_hours"],
                  authoritative_source=ticket["authoritative_source"], prior_gpu_hours=ticket["prior_gpu_hours"])
    metadata = dict(adapter_sha256=report["adapter_sha256"])
    if report["stage"] == "canary":
        prices = c2_repricing(report["preliminary_gpu_hours"], report.pop("train_proj_gpu_h"),
                              report.pop("diag_eval_proj_gpu_h"), report.pop("exec_eval_proj_gpu_h"), stage_caps=caps)
        metadata.update(prices)
        report["preliminary_repricing"] = prices
        path = _artifact(out_dir, report["cell"], "canary_report")
    else:
        path = _artifact(out_dir, report["cell"], "eval_report")
        markdown = _eval_markdown(report).encode()
        with NamedTemporaryFile(dir=out_dir) as tmp:
            tmp.write(markdown)
            tmp.flush()
            os.link(tmp.name, path.with_suffix(".md"))
        metadata.update(c2_g2_passed=report["c2_g2"]["passed"], markdown_sha256=sha256(markdown).hexdigest())
    return dict(metadata, report_sha256=_write_artifact(path, report))


def _checked_banks(directory, cell, *, synthetic=False, stage=None):
    def independent(path):
        return (not any(p.is_symlink() for p in (path, *path.parents))
                and path.is_file() and path.stat().st_nlink == 1)

    if type(synthetic) is not bool or (stage is not None and stage not in _STAGE_BANKS):
        raise ValueError("Invalid C2 launch mode or stage")
    path = Path(directory) / ROUTE_C_C2_CPU_CERTIFICATE_NAME
    if not independent(path):
        raise ValueError("Expected an independent C2 CPU certificate")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if not synthetic:
        release = _PUBLISHED_C2_CERTIFICATE
        if not independent(release) or release.samefile(path) or _file_digest(release) != digest:
            raise ValueError("Missing, linked or different published C2 CPU certificate")
    cert = json.loads(raw, object_pairs_hook=_unique_object)
    required = None if stage is None else _STAGE_BANKS[stage]
    banks = load_c2_cell_datasets(directory, cell, cert, banks_required=required)
    return banks, cert, digest


def _check_outputs(directory, destination, stage, cell):
    if stage in ("canary", "train") and destination.exists():
        raise FileExistsError("C2 checkpoint already exists")
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError("Invalid C2 checkpoint path")
    names = [f"exec_{tag}_{mode}_shard" for tag, _, _ in _LAYOUTS for mode in ("ordinary", "orbit")]
    names.extend((_STRESS, "eval_report"))
    if stage != "exec_eval":
        names.extend(name + "_eval" for name in _DIAGNOSTICS)
        names.append("diag_gate_receipt")
    if stage == "canary":
        names.append("canary_report")
    paths = [_artifact(directory, cell, name) for name in names]
    paths.append(_artifact(directory, cell, "eval_report").with_suffix(".md"))
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("C2 output would collide with an existing artifact")


def _checkpoint_stamp(destination, ticket, binding, *, verify_file=False):
    metadata = ticket["train_metadata"]
    stamp = _read_record(destination / "xpsr96_adapter.json")
    tensor_path = destination / "adapter.pt"
    if (not tensor_path.is_file() or tensor_path.is_symlink()
            or (verify_file and _file_digest(tensor_path) != metadata["checkpoint_file_sha256"])
            or metadata["stamp_sha256"] != _digest(stamp)
            or stamp["protocol"] != ROUTE_C_C2_PROTOCOL or stamp["cell"] != binding["cell"]
            or stamp["ledger_id"] != ticket["ledger_id"] or stamp["stage"] != "train"
            or stamp["completed_updates"] != SCHEDULE["updates"] or stamp["rows_seen"] != SCHEDULE["total_presentations"]
            or stamp["schedule"] != SCHEDULE or stamp["adapter_sha256"] != metadata["adapter_sha256"]
            or not _matches_binding(stamp, binding)):
        raise ValueError("C2 checkpoint does not match the settled training event")
    return stamp


def _restore_continuation(bundle, destination, ticket, binding):
    import torch

    with training.sync_errors():
        stamp = _checkpoint_stamp(destination, ticket, binding)
        payload = torch.load(destination / "adapter.pt", map_location="cpu", weights_only=True)
        weights = payload["weights"]
        if (payload["metadata"] != stamp or stamp["digests"] != bundle.digests
                or training.weights_sha256(weights) != stamp["adapter_sha256"]
                or weights.keys() != bundle.trainable.keys()
                or any(weights[k].shape != p.shape or weights[k].dtype != p.dtype
                       for k, p in bundle.trainable.items())):
            raise ValueError("Invalid C2 checkpoint metadata, digest or tensor layout")
    nt._restore_adapter(bundle, stamp, weights, synthetic=stamp["synthetic"])
    return stamp["adapter_sha256"]


def _budget(ledger, stage, prior, sources, preflight, *, world_size):
    """The shared budget context forwards its source mapping as keywords to ledger.stage."""
    return _p2_budget(ledger, stage, prior, dict(sources, world_size=world_size), preflight)


def run_c2_stage(stage, *, cell, out_dir, datasets_dir, parent_ledger, source_adapter, model=None,
                 prior_gpu_hours=0., bundle=None, synthetic=False, stage_caps=None, require_g1_pass=False):
    """Run one stage at the campaign's fixed rank count. Only CPU rehearsals can inject a model."""
    validation_start = time.perf_counter()
    with training.sync_errors():
        size = training.world_size()
        if cell not in C2_CELLS or stage not in _STAGES or type(size) is not int or size not in C2_WORLD_SIZES:
            raise ValueError("Expected a C2 stage on two or four ranks")
        if synthetic:
            if bundle is None or bundle.device.type != "cpu":
                raise ValueError("Synthetic C2 rehearsal requires a CPU model")
        elif (bundle is not None or model is None or training.device().type != "cuda"
              or nt.G0_VRAM_LIMIT != ROUTE_C_C2_NVML_LIMIT_BYTES):
            raise ValueError("C2 requires CUDA ranks and the locked model and NVML limit")
        out_dir, datasets_dir = _path(out_dir), _path(datasets_dir)
        parent_ledger, source_adapter = _path(parent_ledger), _path(source_adapter)
        if source_adapter.is_dir():
            source_adapter /= "adapter.pt"
        destination = out_dir / "models" / f"{cell}_c2"
        if stage != "exec_eval":
            _check_outputs(out_dir, destination, stage, cell)
        if (source_adapter.name != "adapter.pt" or not source_adapter.is_file() or source_adapter.is_symlink()
                or source_adapter.parent.is_symlink() or destination.resolve() == source_adapter.resolve().parent):
            raise ValueError("Expected an independent read-only Route B source")
        _, sources = _source_event(cell, parent_ledger, synthetic)
        banks, cert, digest = _checked_banks(datasets_dir, cell, synthetic=synthetic, stage=stage)
        sources.update(cpu_certificate_sha256=digest,
                       implementation_files_sha256=cert["implementation_files_sha256"])
        ledger = RouteCC2Ledger(_artifact(out_dir, cell, "gpu_hours"), cell=cell, synthetic=synthetic,
                                stage_caps=stage_caps, require_g1_pass=require_g1_pass)
        evidence = cert["cells"][cell]
        config = C2_CELL_CONFIG[cell]
        binding = dict(sources, world_size=size, synthetic=synthetic, cell=cell,
                       arm=config["arm"], source_arm=config["source_arm"],
                       check_enabled=config["check_enabled"], historical_memory=config["historical_memory"],
                       loss_weights=config["loss_weights"], loss_weights_exact=config["loss_weights_exact"],
                       runtime_config=dict(micro_batch_size=_MICRO, effective_batch_size=SCHEDULE["batch_size"],
                                           grad_diag_steps=list(_GRAD_DIAG_STEPS), cube_batch_size=_CUBE_WIDTH,
                                           parity_batch_size=_PARITY_WIDTH, nvml_limit_bytes=ROUTE_C_C2_NVML_LIMIT_BYTES),
                       stage_caps=ledger.caps, p2e_plan_sha256=evidence["p2e_plan_sha256"],
                       schedule_summary=evidence["schedule_summary"], order_sha256=evidence["schedule_order_sha256"],
                       schedule_order_sha256=evidence["schedule_order_sha256"],
                       total_supervised_actor_tokens=evidence["total_supervised_actor_tokens"],
                       loss_weighted_balance=evidence["loss_weighted_balance"], dev_openings=0, rloo_updates=0,
                       # Bind the same complete manifest to every checkpoint and receipt.
                       dataset_sha256s={k: v["dataset_sha256"] for k, v in evidence["datasets"].items()},
                       fast_max_new_tokens=evidence["fast_max_new_tokens"], max_new_tokens=MAX_NEW_TOKENS)
        campaign = (stage, binding, prior_gpu_hours, require_g1_pass)
    launches = training.gather((campaign, time.perf_counter() - validation_start))
    if any(item != campaign for item, _ in launches):
        raise ValueError("Ranks disagree on the C2 campaign")

    def preflight(ticket):
        if ticket["world_size"] != binding["world_size"]:
            raise ValueError("C2 reservation differs from the campaign world size")
        _check_outputs(out_dir, destination, stage, cell)
        if stage in ("diag_eval", "exec_eval"):
            _checkpoint_stamp(destination, ticket, binding, verify_file=True)
        if stage == "exec_eval":
            _read_diagnostics(out_dir, ticket, binding)

    with _budget(ledger, stage, prior_gpu_hours, sources, preflight, world_size=size) as ticket:
        report = dict(binding, stage=stage, protocol=ROUTE_C_C2_PROTOCOL,
                      pre_reservation_validation_seconds=max(seconds for _, seconds in launches),
                      ledger_id=ticket["ledger_id"])
        hardware = dict(simulated=True, gpu_count=0) if synthetic else {}
        monitor = nullcontext() if synthetic else _c2_production_monitor(training.device(), hardware)
        with monitor:
            if not synthetic:
                bundle = nt.load_xpsr_model(_path(model), precision=SCHEDULE["precision"])
            actual = _verify_c2_source_adapter(bundle, source_adapter, parent_ledger, cell=cell, synthetic=synthetic)
            with training.sync_errors():
                if any(sources[k] != v for k, v in actual.items()):
                    raise ValueError("Route B source changed during launch")
                report.update(digests=bundle.digests, adapter_sha256=actual["source_adapter_sha256"])
            if stage in ("diag_eval", "exec_eval"):
                report["adapter_sha256"] = _restore_continuation(bundle, destination, ticket, binding)
            report["setup_seconds"] = _phase_seconds(stage, "setup", ticket["start"])
            if stage == "canary":
                _canary_c2(bundle, banks, report, certificate=cert)
            elif stage == "train":
                report.update(_fit_c2(bundle, banks, cell=cell, synthetic=synthetic, certificate=cert))
            elif stage == "diag_eval":
                _diagnostics_c2(bundle, banks, out_dir, report)
            else:
                _execution_c2(bundle, banks, out_dir, report, ticket, binding)
            with training.sync_errors():
                nt.check_deadline()
                if training.weights_sha256(bundle.trainable) != report["adapter_sha256"]:
                    raise ValueError("Unexpected live C2 adapter digest")
        report.update(hardware)
        metadata = dict(adapter_sha256=report["adapter_sha256"])
        if stage == "train":
            _save_continuation(bundle, destination, report)
            with training.sync_errors():
                if training.rank() == 0:
                    ticket["metadata"] = dict(metadata, stamp_sha256=_digest(report),
                                              checkpoint_file_sha256=_file_digest(destination / "adapter.pt"))
        elif stage == "diag_eval":
            metadata.update(diag_completed=report["diag_completed"], c2_g1_passed=report["c2_g1_passed"],
                            diag_gate_receipt_sha256=report["diag_gate_receipt_sha256"])
            ticket["metadata"] = metadata
        elif training.rank() == 0:
            ticket["metadata"] = lambda preliminary: _publish_report(out_dir, report, preliminary, ledger.stage_caps)
    settled = None
    if training.rank() == 0:
        settled = {k: ticket[k] for k in ("wall_seconds", "gpu_hours", "prior_gpu_hours", "cumulative_total_spent")}
        if stage == "canary":
            settled.update(ticket["metadata"])
    report.update(training.gather(settled)[0])
    return report


def _parse_caps(value):
    try:
        parsed = json.loads(value, object_pairs_hook=_unique_object, parse_float=str)
        if not isinstance(parsed, dict):
            raise ValueError("Expected stage caps object")
        return parsed
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a JSON object of unique C2 stage caps") from exc


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    cert = commands.add_parser("certify-cpu", allow_abbrev=False)
    cert.add_argument("--model", type=_path, default=Path(os.environ.get("XPSR96_TOKENIZER_DIR")
                                                         or Path.home() / ".cache" / "xpsr96_pinned_qwen_tok"))
    cert.add_argument("--out", type=_path)
    cert.add_argument("--datasets-dir", type=_path)
    build = commands.add_parser("build-datasets", allow_abbrev=False)
    build.add_argument("--model", type=_path, required=True)
    build.add_argument("--out-dir", type=_path, required=True)
    for stage in _STAGES:
        sub = commands.add_parser(stage.replace("_", "-") + "-c2", allow_abbrev=False)
        sub.add_argument("--cell", choices=C2_CELLS, required=True)
        for option in ("model", "out-dir", "datasets-dir", "parent-ledger", "source-adapter"):
            sub.add_argument("--" + option, type=_path, required=True)
        sub.add_argument("--prior-gpu-hours", type=float, default=0.)
        sub.add_argument("--stage-caps-json", type=_parse_caps, dest="stage_caps")
        if stage == "exec_eval":
            sub.add_argument("--require-g1-pass", action="store_true")
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command in ("certify-cpu", "build-datasets"):
        directory = args.get("out_dir", args.get("datasets_dir"))
        path = args.get("out")
        if path is None and directory is None:
            path = Path(ROUTE_C_C2_CPU_CERTIFICATE_NAME)
        cert = certify_route_c_c2_cpu(args["model"], out_path=path, datasets_dir=directory)
        print(json.dumps(cert, sort_keys=True))
        return int(not cert["passed"])
    stage = command.removesuffix("-c2").replace("-", "_")
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        report = run_c2_stage(stage, **args)
        with training.sync_errors():
            if training.rank() == 0:
                keys = ("cell", "stage", "adapter_sha256", "gpu_hours", "repricing_passed", "diag_completed",
                        "c2_g1_passed", "c2_g2")
                print(json.dumps({k: report[k] for k in keys if k in report}, sort_keys=True))
    return int(stage == "canary" and not report["repricing_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
