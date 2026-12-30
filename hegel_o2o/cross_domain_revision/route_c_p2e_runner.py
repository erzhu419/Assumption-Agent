"""Four-rank C3-P2e ID-role counterbalancing and matched TRAIN-val diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile
import time

from .. import _g1_training as training
from . import neural_train as nt, route_c_p2_data as data
from .neural_cli import _path
from .neural_data import _digest
from .neural_protocol import (
    MAX_NEW_TOKENS, PROD_WORLD_SIZE, _unique_object, encode_xpsr_action, encode_xpsr_prompt,
    validate_xpsr_turn_tokens,
)
from .route_c_p2_protocol import (
    ROUTE_C_C3P2_CUBE_BATCH_SIZE as _CUBE_WIDTH, ROUTE_C_C3P2_PARITY_BATCH_SIZE as _PARITY_WIDTH,
    _read_record,
)
from .route_c_p2_runner import (
    _DecisionsComplete, _budget, _component_grads, _execution_rows, _file_digest, _operand_metrics,
    _persist, _prompt_hash, _runtime_config as _p2_runtime_config, _sustained_decode, _weighted, _write_artifact,
)
from .route_c_p2c_runner import _execution_metrics
from .route_c_p2d_data import parse_c3p2d_action, score_p2d_check_operands
from .route_c_p2d_runner import (
    _MARGIN_PREFIXES, _apply_turn_c3p2d, _execute_shard, _loss_terms_p2d, _rollout_batch_c3p2d,
    _score_recovery, _update_metrics_p2d, c3p2d_loss,
)
from .route_c_p2e_data import (
    DATASET_SIZES_P2E, audit_c3p2e_blocks, certify_route_c_c3p2e_cpu, load_c3p2e_datasets,
)
from .route_c_p2e_protocol import (
    EXPECTED_P2C_PLAN_SHA256, EXPECTED_P2D_DIGIT_TOKEN_IDS, EXPECTED_P2D_ORIGIN_INDICES_SHA256,
    EXPECTED_P2D_SCHEDULE_ORDER_SHA256, EXPECTED_P2E_FAST_MAX_NEW_TOKENS, EXPECTED_P2E_PLAN_SHA256,
    EXPECTED_P2E_SUPERVISED_ACTOR_TOKENS, FROZEN_P2_CPU_CERTIFICATE_SHA256,
    ROUTE_C_C3P2E_GRAD_DIAG_STEPS as _GRAD_DIAG_STEPS, ROUTE_C_C3P2E_SCHEDULE as SCHEDULE,
    ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME as _CERTIFICATE, ROUTE_C_C3P2E_DIAG_GATE_RECEIPT_NAME,
    ROUTE_C_C3P2E_LEDGER_NAME, ROUTE_C_C3P2E_MARGIN_SECONDS, ROUTE_C_C3P2E_NVML_LIMIT_BYTES,
    ROUTE_C_C3P2E_PROTOCOL, ROUTE_C_C3P2E_RECEIPT_KEY_NAME, RouteCC3P2ELedger,
    c3p2e_lr_multiplier, c3p2e_repricing, evaluate_p2e_g1, evaluate_p2e_g2, evaluate_p2e_g3,
    sign_c3p2e_diag_receipt, summarize_p2b_cube_diagnostics, summarize_paired_layout_equivariance,
    summarize_p2d_copy_and_selection, summarize_p2e_id_renaming_pairs, summarize_unordered_triples,
    verify_c3p2e_diag_receipt,
)
from .route_c_runner import (
    _component_norms, _cube_groups, _cube_metrics, _execution_worlds,
    _orbit_key, _require_train_row, _release_cuda_cache, _save_continuation,
    _source_event, _verify_route_b_source_adapter,
)
from .types import H

_PREFIX = "xpsr96_route_c_c3p2e_"
_PUBLISHED_P2E_CERTIFICATE = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / _CERTIFICATE
_CUBES = ("train_ref", "standard_val", "reordered_val")
_STANDARD = (*_CUBES, "recovery_probes")
_DIAGNOSTICS = (*_STANDARD, "id_renaming_pairs")
_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_MICRO = SCHEDULE["micro_batch_size"]
_VERBS = tuple(data.VERB_TOKEN_IDS)


def _runtime_config(cert):
    return dict(_p2_runtime_config(cert), micro_batch_size=_MICRO, effective_batch_size=SCHEDULE["batch_size"],
                grad_diag_steps=list(_GRAD_DIAG_STEPS), nvml_limit_bytes=ROUTE_C_C3P2E_NVML_LIMIT_BYTES)


def _phase_seconds(stage, phase, start):
    seconds = max(training.gather(time.perf_counter() - start))
    with training.sync_errors():
        if training.rank() == 0:
            print(f"[C3-P2e {stage}] {phase} seconds={seconds} gpu_hours={seconds * PROD_WORLD_SIZE / 3600}",
                  flush=True)
    return seconds


def _timed(stage, phase, fn):
    training.barrier()
    start = time.perf_counter()
    result = fn()
    return result, _phase_seconds(stage, phase, start)


def _update(bundle, optim, batch, step, *, synthetic=False):
    optimizer, scaler, _ = optim
    size = training.world_size()
    local = batch[training.rank()::size]
    checks = sum(row["check_required"] for _, _, row in batch)
    wires = sum(len(row["wire_indices"]) for _, _, row in batch)
    if len(batch) != 32 or len(local) != 8 or checks not in (24, 32):
        raise ValueError("Expected one certified 32-row C3-P2e update on four ranks")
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
                terms = _loss_terms_p2d(losses, spans, checks, wires)
                total = size * _weighted(terms)
                if measure:
                    _component_grads(bundle, terms, buffers, scaler)
                stats.extend(x.detach() for x in losses)
                scaler.scale(total).backward()
            stats = [x.tolist() for x in stats]
        training.sync_gradients(bundle)
        scale = scaler.get_scale()
        success, _ = nt._optimizer_step(optim, SCHEDULE["max_grad_norm"])
        if success:
            break
        if not scaler.is_enabled() or not scaler.get_scale():
            raise FloatingPointError("Nonfinite C3-P2e gradient")
    else:
        raise FloatingPointError("Unrecoverable C3-P2e AMP overflow")

    metrics = _component_norms(buffers, scale) if measure else {}
    if not all(map(math.isfinite, metrics.values())):
        raise FloatingPointError("Nonfinite C3-P2e component gradient")
    shards = training.gather(stats)
    ordered = [row for stripe in zip(*shards, strict=True) for row in stripe]
    metrics.update(_update_metrics_p2d(step, lr, attempt, batch, ordered, synthetic=synthetic))
    return metrics


def _fit_p2e(bundle, banks, *, benchmark=False, synthetic=False, certificate=None):
    """Revalidate all three blocks, then consume their stored batch order without reshuffling."""
    import torch

    with training.sync_errors():
        blocks = [banks[f"train_block{i}"]["rows"] for i in range(SCHEDULE["blocks"])]
        audit = audit_c3p2e_blocks(blocks)
        width = SCHEDULE["batch_size"]
        plan_batches = [block[i:i + width] for block in blocks for i in range(0, len(block), width)]
        order = audit["p2e_schedule_order_sha256"]
        tokens = sum(len(r["actor_ids"]) for block in blocks for r in block)
        if (len(plan_batches) != SCHEDULE["updates"] or audit["p2e_plan_sha256"] != EXPECTED_P2E_PLAN_SHA256
                or audit["loss_weighted_balance"]["passed"] is not True
                or tokens != audit["total_supervised_actor_tokens"] or tokens != EXPECTED_P2E_SUPERVISED_ACTOR_TOKENS):
            raise ValueError("Incomplete or unbalanced C3-P2e curriculum")
        summary = dict(order_sha256=order, total_presentations=sum(map(len, blocks)),
                       check_presentations=sum(r["check_required"] for b in blocks for r in b),
                       total_supervised_actor_tokens=tokens)
        curriculum = dict(p2e_plan_sha256=audit["p2e_plan_sha256"], p2e_schedule_order_sha256=order,
                          schedule_order_sha256=order, schedule_summary=summary,
                          loss_weighted_balance=audit["loss_weighted_balance"], total_supervised_actor_tokens=tokens)
        if certificate is None and not synthetic:
            raise ValueError("Production fitting requires the C3-P2e CPU certificate")
        if certificate is not None and (certificate.get("pairing_audit") != audit
                                        or any(certificate.get(k) != v for k, v in curriculum.items())):
            raise ValueError("Runtime curriculum differs from the C3-P2e CPU certificate")
        # Cache only token sequences. Keep every presentation and its own certified spans.
        prefixes, actors = {}, {}
        examples = []
        for batch in plan_batches:
            encoded = []
            for row in batch:
                _require_train_row(row, True)
                prompt, action = row["prompt_text"], row["action_text"]
                if prompt not in prefixes:
                    prefixes[prompt] = encode_xpsr_prompt(bundle.tokenizer, prompt)[1]
                if action not in actors:
                    actors[action] = encode_xpsr_action(bundle.tokenizer, action)
                prefix, actor = prefixes[prompt], actors[action]
                validate_xpsr_turn_tokens(prefix, actor)
                d = row["decision_token_index"]
                if (len(actor) != len(row["actor_ids"]) or not 0 < d < len(actor) - 1
                        or actor[d - 1] != 1183 or actor[d] != data.VERB_TOKEN_IDS[row["verb"]]
                        or (not synthetic and list(actor) != row["actor_ids"])):
                    raise ValueError("Runtime actor differs from the certified spans")
                encoded.append((prefix, actor, row))
            examples.append(encoded)
        # Include the complete input preparation cost in measured fit setup.
        batches = examples[:8] if benchmark else examples
        bundle.model.train()
        optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=SCHEDULE["lr"], foreach=False)
        scaler = torch.amp.GradScaler(bundle.device.type, enabled=bundle.dtype == torch.float16,
                                      init_scale=1024.)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: c3p2e_lr_multiplier(min(i + 1, SCHEDULE["updates"])))
    training.barrier()
    start = block_start = time.perf_counter()
    log = []
    for step, batch in enumerate(batches, 1):
        log.append(_update(bundle, (optimizer, scaler, scheduler), batch, step, synthetic=synthetic))
        if benchmark and step == 1:
            # Isolate the cold start and all three component gradients on every rank.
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
    if len(set(training.gather(digest))) != 1:
        raise ValueError("Ranks disagree on C3-P2e adapter weights")
    return dict(schedule=SCHEDULE.copy(), micro_batch_size=_MICRO, optimizer="AdamW",
                order_sha256=order, **curriculum,
                completed_updates=len(log), rows_seen=width * len(log), updates_log=log,
                adapter_sha256=digest, update_seconds=elapsed, **timing)


def _decode_decisions_p2e(bundle, prompts, labels, *, max_new_tokens, fast):
    """Observe the frozen decoder without modifying its logits, token IDs or KV cache.

    Different rows can reach the JSON opener at different steps. Keep just one
    vocabulary vector per prompt. Fast decoding ends when the last row finishes,
    ignoring any batch padding beyond an earlier row's own decision.
    """
    import torch
    import torch.nn.functional as F

    tok = bundle.tokenizer
    stops = nt._configured_stops(tok, getattr(bundle, "model", None), bundle.base_model)
    stops = stops or {encode_xpsr_action(tok, "")[-1]}
    active = list(range(len(prompts)))
    actors = [[] for _ in prompts]
    decisions, observed = {}, {}
    margins = [dict.fromkeys(_MARGIN_PREFIXES) for _ in prompts]
    digit_0_id, digit_1_id = EXPECTED_P2D_DIGIT_TOKEN_IDS["0"], EXPECTED_P2D_DIGIT_TOKEN_IDS["1"]
    vocab_size = 0
    opener = '\n["'

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=False)

    def observe(_module, _inputs, output):
        nonlocal vocab_size
        vocab_size = output.shape[-1]
        if len(decisions) == len(prompts):
            return
        keep = []
        for j, (i, token) in enumerate(zip(active, output.argmax(-1).tolist(), strict=True)):
            actor = actors[i]
            if i not in decisions:
                # The pinned CHECK prefixes end at 2, 4 and 6 tokens. The JSON
                # opener only needs the last three tokens, even on malformed rows.
                if 0 < len(actor) <= 8:
                    prefix = decode(actor)
                    for key, pattern in _MARGIN_PREFIXES.items():
                        if pattern.fullmatch(prefix):
                            margin = float(output[j, digit_1_id].float() - output[j, digit_0_id].float())
                            if not math.isfinite(margin):
                                raise FloatingPointError("Nonfinite C3-P2e digit margin")
                            margins[i][key] = margin
                            break
                if actor and decode(actor[-3:]).endswith(opener):
                    decisions[i] = len(actor)
                    observed[i] = output[j].detach().clone()
                actor.append(token)
            if token not in stops:
                keep.append(i)
        active[:] = keep
        if fast and all(i in decisions for i in keep):
            raise _DecisionsComplete

    with bundle.base_model.get_output_embeddings().register_forward_hook(observe):
        try:
            turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=max_new_tokens)
        except _DecisionsComplete:
            turns = None

    if fast:
        fast_turns = []
        for i, prompt in enumerate(prompts):
            if turns is None:
                prefix = encode_xpsr_prompt(tok, prompt)[1]
                actor = tuple(actors[i])
            else:
                prefix = turns[i].prefix_ids
                actor = turns[i].actor_ids[:decisions[i] + 1] if i in decisions else turns[i].actor_ids
            validate_xpsr_turn_tokens(prefix, actor)
            eos = actor[-1] in stops
            fast_turns.append(nt.XpsrGeneratedTurn(prompt, decode(actor[:-1] if eos else actor),
                                                    prefix, actor, "eos" if eos else "max_new_tokens"))
        turns = fast_turns

    # A missing decision or malformed CHECK gets the uniform full-vocabulary
    # penalty. Never feed reference operands back into the decoder.
    if vocab_size <= 0:
        raise ValueError("No C3-P2e decoder logits observed")
    failure_nll = math.log(vocab_size)
    ids = data.VERB_TOKEN_IDS
    results, scored = [], []
    for i, turn in enumerate(turns):
        d = decisions.get(i)
        # Inspect only the prefix. A malformed JSON tail cannot change what
        # the model actually chose at the discriminating token.
        prefix = decode(turn.actor_ids[:d]) if d is not None else turn.text
        parsed = parse_c3p2d_action(prefix, require_check=True)
        valid = bool(parsed["check_syntax_valid"] and prefix.endswith(opener)
                     and prefix.count("\n") == 1)
        first = None
        if d is not None and valid:
            scored.append(i)
            first = next((v for v in _VERBS if turn.actor_ids[d] == ids[v]), None)
        results.append(dict(first_verb=first, check_line=parsed["check_line"],
                            copy_bits=parsed["copy_bits"], full_operands=parsed["full_operands"],
                            operands=parsed["operands"], check_syntax_valid=valid,
                            prefix_valid=valid and d is not None, decision_token_index=d,
                            decision_nll=failure_nll, probabilities=dict.fromkeys(_VERBS, 1. / vocab_size),
                            **margins[i]))
    if scored:
        logits = torch.stack([observed[i] for i in scored]).float()
        targets = torch.tensor([ids[labels[i]] for i in scored], device=bundle.device)
        nll = F.cross_entropy(logits, targets, reduction="none").tolist()
        probabilities = logits.softmax(-1)[:, [ids[v] for v in _VERBS]].tolist()
        for i, loss, probs in zip(scored, nll, probabilities, strict=True):
            if not math.isfinite(loss) or loss < 0:
                raise FloatingPointError("Nonfinite C3-P2e decision NLL")
            results[i].update(decision_nll=loss, probabilities=dict(zip(_VERBS, probs, strict=True)))
    return turns, results


def _score_batch(bundle, rows, cap):
    prompts = [r["prompt_text"] for r in rows]
    turns, observations = _decode_decisions_p2e(bundle, prompts, [r["verb"] for r in rows],
                                                max_new_tokens=cap, fast=True)
    scores = []
    for r, turn, obs in zip(rows, turns, observations, strict=True):
        item = {key: r[key] for key in ("group_id", "flips", "domain", "t", "world_id", "verb")}
        valid = obs["check_syntax_valid"]
        predicted = obs["operands"] if valid else None
        copies = obs["copy_bits"] if valid else None
        item.update(obs, prompt_sha256=_prompt_hash(r["prompt_text"]), raw_prefix=turn.text,
                    generated_ids=list(turn.actor_ids), expected_operands=r["operands"],
                    expected_copy_bits=r["copy_bits"])
        item.update(score_p2d_check_operands(copies, r["copy_bits"], predicted, r["operands"]))
        scores.append(item)
    return scores


def _distributed_predictions(bundle, groups, count, cap):
    ordered = [None] * count
    for jobs, width in groups:
        with training.sync_errors():
            local = []
            shard = jobs[training.rank()::training.world_size()]
            for start in range(0, len(shard), width):
                nt.check_deadline()
                indices, batch = zip(*shard[start:start + width], strict=True)
                scores = _score_batch(bundle, batch, cap)
                local.extend(zip(indices, scores, strict=True))
        for predictions in training.gather(local):
            for i, score in predictions:
                if ordered[i] is not None:
                    raise ValueError("Duplicate C3-P2e prediction")
                ordered[i] = score
    if any(score is None for score in ordered):
        raise ValueError("Missing C3-P2e prediction")
    return ordered


def score_c3p2e_cubes_batched(bundle, rows, *, fast_max_new_tokens=None,
                              cube_batch_size=_CUBE_WIDTH, parity_orbit_rows=None):
    """Use exactly the execution order, rank and width on the matched orbit."""
    with training.sync_errors():
        if not rows or type(cube_batch_size) is not int or cube_batch_size < 1:
            raise ValueError("Expected nonempty cubes and a positive batch size")
        is_ref = rows[0]["split"] == "xpsr_train_b1b"
        for row in rows:
            _require_train_row(row, is_ref)
            if not row["check_required"]:
                raise ValueError("Bare JSON in a C3-P2e routing cube")
        if fast_max_new_tokens is None:
            fast_max_new_tokens = EXPECTED_P2E_FAST_MAX_NEW_TOKENS
        groups = _cube_groups(rows, cube_batch_size, parity_orbit_rows)
    predictions = _distributed_predictions(bundle, groups, len(rows), fast_max_new_tokens)
    result = _cube_metrics(predictions)
    result.update(_operand_metrics(predictions), fast_max_new_tokens=fast_max_new_tokens,
                  cube_batch_size=cube_batch_size, parity_batch_size=_PARITY_WIDTH,
                  copy_and_selection=summarize_p2d_copy_and_selection(predictions),
                  exact_full_tuple_rate=fmean(r["exact_full_tuple"] for r in predictions))
    unique = {}
    for r in predictions:
        unique.setdefault(r["prompt_sha256"], r)
    result["unique_prompt_summary"].update(_operand_metrics(list(unique.values())))
    return result


def _path_for(directory, tag):
    return directory / f"{_PREFIX}{tag}.json"


def _matching_originals(reordered, renamed):
    """Use the already scored original once, with both its position and prompt authenticated."""
    if (len(renamed) != DATASET_SIZES_P2E["val_id_renaming_pairs"]
            or len(reordered) != DATASET_SIZES_P2E["reordered_val_cubes"]):
        raise ValueError("Incomplete C3-P2e ID-renaming population")
    seen, originals = set(), []
    for row in renamed:
        i = row["source_reordered_index"]
        if type(i) is not int or not 0 <= i < len(reordered) or i in seen:
            raise ValueError("Duplicate or invalid C3-P2e original prediction index")
        seen.add(i)
        original = reordered[i]
        if (_orbit_key(original) != _orbit_key(row) or original["domain"] != row["domain"]
                or original["prompt_sha256"] != row["original_prompt_sha256"]
                or original["expected_operands"] != row["original_operands"]
                or original["expected_copy_bits"] != row["original_copy_bits"]
                or original["verb"] != row["original_verb"]):
            raise ValueError("C3-P2e original prediction does not match the certified source")
        originals.append(original)
    return originals


def _score_id_pairs(bundle, rows, reordered, cap):
    with training.sync_errors():
        for row in rows:
            _require_train_row(row, False)
            if not row["check_required"]:
                raise ValueError("Missing CHECK on a C3-P2e renaming probe")
        originals = _matching_originals(reordered, rows)
    predictions = _distributed_predictions(bundle, [(list(enumerate(rows)), _CUBE_WIDTH)], len(rows), cap)
    for row, pred in zip(rows, predictions, strict=True):
        for key in ("source_reordered_index", "original_prompt_sha256", "original_operands",
                    "original_copy_bits", "original_verb"):
            pred[key] = row[key]
    return summarize_p2e_id_renaming_pairs(originals, predictions), predictions


def _diagnostic_gate(scores):
    return evaluate_p2e_g1(*(scores[k] for k in _CUBES), recovery_probes=scores["recovery_probes"],
                           id_renaming_pairs=scores["id_renaming_pairs"])


def _qualified(gate):
    return (gate["passed"] is True and gate["p2d_g1"]["recovery_passed"] is True
            and gate["id_renaming_passed"] is True)


def _diagnostics(bundle, banks, out_dir, report):
    _, orbit = _execution_rows(banks["val_exec_subset"])
    hashes, scores, layouts = {}, {}, {}
    cap = report["fast_max_new_tokens"]
    for name in _DIAGNOSTICS:
        if name == "id_renaming_pairs":
            (id_summary, renamed), elapsed = _timed("diag_eval", name, lambda: _score_id_pairs(
                bundle, banks["val_id_renaming_pairs"]["rows"], layouts["reordered_val"], cap))
            result = dict(id_summary, prompts=len(renamed), predictions=renamed,
                          cube_batch_size=_CUBE_WIDTH, fast_max_new_tokens=cap)
        elif name == "recovery_probes":
            result, elapsed = _timed("diag_eval", name, lambda: _score_recovery(
                bundle, banks["val_recovery_probes"]["rows"], fast_max_new_tokens=cap))
        else:
            result, elapsed = _timed("diag_eval", name, lambda: score_c3p2e_cubes_batched(
                bundle, banks[name + "_cubes"]["rows"], fast_max_new_tokens=cap,
                parity_orbit_rows=orbit if name == "standard_val" else None))
        with training.sync_errors():
            predictions = result["predictions"]
            if name in _STANDARD:
                result["p0_4_diagnostics"] = summarize_p2b_cube_diagnostics(predictions)
                result["unordered_triples"] = summarize_unordered_triples(predictions)
            if name in ("standard_val", "reordered_val"):
                layouts[name] = predictions
        path = _path_for(out_dir, name + "_eval")
        record = dict(report, bank=name, scoring_seconds=elapsed, **result)
        hashes[path.name] = _persist(path, record)
        scores[name] = {k: v for k, v in result.items() if k != "predictions"}
    with training.sync_errors():
        gate = _diagnostic_gate(scores)
        parent_by_key = {_orbit_key(r): r["parent_id"] for r in banks["standard_val_cubes"]["rows"]}
        paired = summarize_paired_layout_equivariance(
            layouts["standard_val"], layouts["reordered_val"], parent_by_key)
        report.update(file_sha256s=hashes, p2_g1=gate["p2_g1"], p2d_g1=gate["p2d_g1"], p2e_g1=gate,
                      p2e_diag_passed=_qualified(gate), paired_layout_equivariance=paired,
                      id_renaming_summary=id_summary)
        if not report["p2e_diag_passed"]:
            report["p2e_g3"] = evaluate_p2e_g3(gate)
        receipt = sign_c3p2e_diag_receipt(report, out_dir / ROUTE_C_C3P2E_RECEIPT_KEY_NAME)
    digest = _persist(out_dir / ROUTE_C_C3P2E_DIAG_GATE_RECEIPT_NAME, receipt)
    report.update(diag_gate_receipt_sha256=digest, **scores)


def _read_diagnostics(directory, ticket, binding):
    digest = ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"]
    receipt = _read_record(directory / ROUTE_C_C3P2E_DIAG_GATE_RECEIPT_NAME, digest)
    fields = dict(binding, protocol=ROUTE_C_C3P2E_PROTOCOL, stage="diag_eval", arm="hegel",
                  adapter_sha256=ticket["train_metadata"]["adapter_sha256"], ledger_id=ticket["ledger_id"])
    if (not verify_c3p2e_diag_receipt(receipt, directory / ROUTE_C_C3P2E_RECEIPT_KEY_NAME)
            or receipt.get("p2e_diag_passed") is not True
            or set(receipt.get("file_sha256s", {})) != {
                _path_for(directory, name + "_eval").name for name in _DIAGNOSTICS}
            or "paired_layout_equivariance" not in receipt
            or any(receipt.get(k) != v for k, v in fields.items())):
        raise ValueError("Wrong C3-P2e diagnostic receipt or campaign binding")
    scores = {}
    for name in _DIAGNOSTICS:
        path = _path_for(directory, name + "_eval")
        record = _read_record(path, receipt["file_sha256s"][path.name])
        expected = DATASET_SIZES_P2E[name + "_cubes" if name in _CUBES else "val_" + name]
        if (record["bank"] != name or record["prompts"] != expected or len(record["predictions"]) != expected
                or any(record.get(k) != v for k, v in fields.items())):
            raise ValueError("Diagnostic artifact differs from the settled C3-P2e campaign")
        scores[name] = record
    ids = scores["id_renaming_pairs"]
    renamed = ids["predictions"]
    originals = _matching_originals(scores["reordered_val"]["predictions"], renamed)
    verified = summarize_p2e_id_renaming_pairs(originals, renamed)
    if (any(ids.get(k) != value for k, value in verified.items())
            or ids["cube_batch_size"] != _CUBE_WIDTH or receipt["id_renaming_summary"] != verified):
        raise ValueError("Inconsistent C3-P2e matched ID-renaming evidence")
    gate = _diagnostic_gate(scores)
    if (gate != receipt["p2e_g1"] or gate["p2_g1"] != receipt["p2_g1"]
            or gate["p2d_g1"] != receipt["p2d_g1"] or not _qualified(gate)):
        raise ValueError("Cannot reproduce P2e-G1 from the saved metrics")
    return receipt, scores


def _execution(bundle, banks, out_dir, report, ticket, binding):
    with training.sync_errors():
        receipt, scores = _read_diagnostics(out_dir, ticket, binding)
        bank = banks["val_exec_subset"]
        worlds = _execution_worlds(bank)
        ordinary, orbit = _execution_rows(bank)
    report.update(p2e_g1=receipt["p2e_g1"], p2d_g1=receipt["p2d_g1"], p2_g1=receipt["p2_g1"],
                  p2e_diag_passed=True, id_renaming_summary=receipt["id_renaming_summary"],
                  file_sha256s=receipt["file_sha256s"].copy(),
                  paired_layout_equivariance=receipt["paired_layout_equivariance"],
                  diag_gate_receipt_sha256=ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"])
    shards = {}
    for name, rows in (("ordinary", ordinary), ("orbit", orbit)):
        result, elapsed = _timed("exec_eval", name, lambda: _execute_shard(bundle, rows, worlds))
        path = _path_for(out_dir, "exec_" + name + "_shard")
        report["file_sha256s"][path.name] = _persist(
            path, dict(report, shard=name, execution_seconds=elapsed, **result))
        shards[name] = result
    # Both files survive even a parity error or a deadline in aggregation.
    execution = _execution_metrics(shards["ordinary"], shards["orbit"], scores["standard_val"])
    execution["check_full_exact_rate"] = execution["check_full_exact"] / max(execution["check_required_turns"], 1)
    g2 = evaluate_p2e_g2(execution, scores["recovery_probes"])
    outcome = evaluate_p2e_g3(receipt["p2e_g1"], g2, technical_stop=bool(execution["integrity_errors"]))
    report.update(exec_val=execution, p2_g2=g2["p2_g2"], p2d_g2=g2["p2d_g2"], p2e_g2=g2, p2e_g3=outcome)
    for name, score in scores.items():
        report[name] = {k: v for k, v in score.items() if k not in binding and k != "predictions"}


def _eval_markdown(report):
    lines = ["# C3-P2e ID-role counterbalancing probe", "", f"**{report['p2e_g3']}**", "",
             "| Population | Prompts | CHECK syntax | Seven fields exact | Verb | Verb given exact | NLL |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in _CUBES:
        scores = report[name]
        lines.append(f"| {name} | {scores['prompts']} | {scores['check_syntax_valid_rate']:.2%} | "
                     f"{scores['exact_operand_tuple_rate']:.2%} | {scores['first_verb_accuracy']:.2%} | "
                     f"{scores['verb_acc_given_exact_operands']:.2%} | {scores['decision_nll']:.5f} |")
    lines.extend(["", "## Matched ID renaming", "",
                  "Each row counts a hit only if both the original and renamed predictions are correct.", "",
                  "| Stratum | Pairs | Active ID | Alternate ID | Both IDs | Binding | Verb | Seven | Nine |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    ids = report["id_renaming_summary"]
    groups = [("Overall", ids)]
    for key in ("by_domain", "by_scope", "by_binding"):
        groups.extend(sorted(ids[key].items()))
    for label, cell in groups:
        lines.append(f"| {label} | {cell['count']} | {cell['both_active_id_correct_rate']:.2%} | "
                     f"{cell['both_alt_id_correct_rate']:.2%} | {cell['both_id_transformed_correct_rate']:.2%} | "
                     f"{cell['both_selected_binding_correct_rate']:.2%} | {cell['both_verb_correct_rate']:.2%} | "
                     f"{cell['both_exact_7_rate']:.2%} | {cell['both_exact_9_rate']:.2%} |")
    lines.extend(["", "## Unordered triples", "",
                  "| Population | Correct in either order | Exact seven | Correct binding, swapped triples | "
                  "Wrong binding, correct triples | Wrong triples |", "|---|---:|---:|---:|---:|---:|"])
    for name in _STANDARD:
        triples = report[name]["unordered_triples"]
        lines.append(f"| {name} | {triples['unordered_triples_correct_rate']:.2%} | {triples['exact_7_count']} | "
                     f"{triples['correct_sb_swapped_triples_count']} | "
                     f"{triples['wrong_sb_reoriented_triples_count']} | {triples['wrong_triples_count']} |")
    lines.extend(["", "## Copy and selection", "",
                  "| Population | T0 | T1 | Q0 | Q1 | Selected binding | All nine fields |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for name in _CUBES:
        summary = report[name]["copy_and_selection"]
        cells = [summary[key].get(digit) for key in ("copy_t_by_digit", "copy_q_by_digit") for digit in "01"]
        rates = " | ".join(f"{c['accuracy']:.2%} ({c['count']})" if c else "Absent" for c in cells)
        lines.append(f"| {name} | {rates} | {summary['selected_binding_accuracy']:.2%} | "
                     f"{report[name]['exact_full_tuple_rate']:.2%} |")
    lines.extend(["", "| Population | Discordant stratum | Correct | Total | Selection |",
                  "|---|---|---:|---:|---:|"])
    for name in _CUBES:
        summary = report[name]["copy_and_selection"]
        for key, cell in summary["discordant_selection_by_stratum"].items():
            lines.append(f"| {name} | {key} | {cell['correct']} | {cell['count']} | {cell['accuracy']:.2%} |")
        for key in report["p2d_g1"]["missing_discordant_strata"][name]:
            lines.append(f"| {name} | {key} | — | 0 | Missing |")
    lines.extend(["", "## Free-running digit margins", "",
                  "Margins measure the logit for 1 minus the logit for 0. Sign accuracy excludes unobserved logits.",
                  "", "| Population | Position | True digit | Observed | Mean | Min | Max | Sign accuracy |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for name in _STANDARD:
        margins = report[name]["copy_and_selection"]["margin_summary"]
        for position, digits in margins.items():
            for bit, cell in sorted(digits.items()):
                stats = (f"{cell['mean']:.4f} | {cell['min']:.4f} | {cell['max']:.4f} | "
                         f"{cell['sign_accuracy']:.2%}" if cell["observed"] else "— | — | — | —")
                lines.append(f"| {name} | {position} | {bit} | {cell['observed']}/{cell['count']} | {stats} |")
    lines.extend(["", "## Binding diagnostics", "",
                  "| Population | Binding | Rows | Scope letter | Bit | Both | Exact | Reoriented | Verb |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name in _CUBES:
        for label, cell in report[name]["p0_4_diagnostics"]["by_scope_bound"].items():
            lines.append(f"| {name} | {label} | {cell['count']} | {cell['scope_letter_accuracy']:.2%} | "
                         f"{cell['binding_bit_accuracy']:.2%} | {cell['scope_bound_accuracy']:.2%} | "
                         f"{cell['exact_operand_tuple_rate']:.2%} | {cell['exact_reorientation_rate']:.2%} | "
                         f"{cell['first_verb_accuracy']:.2%} |")
    lines.extend(["", "| Population | Tuple errors | Pure flip share | Wrong binding share | "
                  "ID-keyed accuracy up to exchange |", "|---|---:|---:|---:|---:|"])
    for name in _CUBES:
        errors = report[name]["p0_4_diagnostics"]["error_decomposition"]
        lines.append(f"| {name} | {errors['non_exact_count']} | {errors['pure_binding_flip_share']:.2%} | "
                     f"{errors['any_wrong_binding_error_share']:.2%} | "
                     f"{errors['id_keyed_up_to_exchange_rate']:.2%} |")
    paired = report["paired_layout_equivariance"]
    lines.extend(["", "## Paired layout equivariance", "",
                  f"The {paired['pairs']:,} matched pairs span {paired['parents']} TRAIN-val parents. "
                  f"Intervals use {paired['bootstrap_resamples']:,} bootstrap resamples of whole parents "
                  f"with seed {paired['seed']}.", "",
                  "| Metric | Overall | Parent mean | Min | Max | 95% CI |", "|---|---:|---:|---:|---:|---:|"])
    for key, value in paired["overall"].items():
        stats = paired["parent_clustered"][key]
        low, high = stats["ci95"]
        lines.append(f"| {key} | {value:.2%} | {stats['mean']:.2%} | {stats['min']:.2%} | "
                     f"{stats['max']:.2%} | {low:.2%} to {high:.2%} |")
    lines.extend(["", "## Recovery", "", "| Probe | Seven fields and verb | Nine fields and verb | Verb only |",
                  "|---|---:|---:|---:|"])
    recovery = report["recovery_probes"]
    for name, rate in recovery["by_class"].items():
        lines.append(f"| {name} | {rate:.2%} | {recovery['by_class_full_counts'][name]}/64 | "
                     f"{recovery['by_class_verb_only'][name]:.2%} |")
    lines.extend(["", "## Execution", ""])
    if "exec_val" not in report:
        lines.append("P2e-G1 failed. The campaign closed before execution evaluation.")
    else:
        e = report["exec_val"]
        lines.extend([
            f"Execution covered {e['ordinary_episodes']} ordinary and {e['pin_orbit_episodes']} orbit episodes. "
            f"Executable commands reached {e['exec_valid_rate']:.2%}, valid syntax "
            f"{e['syntax_valid_rate']:.2%} and discovery lift {e['discovery_lift_rate']:.2%}.", "",
            f"All {e['parity_count']} paired first verbs matched. CHECK-line parity was "
            f"{e['check_line_parity']:.2%}. The largest NLL difference was "
            f"{e['decision_nll_abs_diff_max']:.6g} nats.", "",
            "| Rebinding metric | Correct | Total | Rate |", "|---|---:|---:|---:|",
            f"| Generated R targeted the alternate slot | {e['generated_r_exact_target_count']} | "
            f"{e['generated_r_turns']} | {e['generated_r_exact_target_rate']:.2%} |",
            f"| Exact command on teacher R turns | {e['teacher_r_exact_command_count']} | "
            f"{e['teacher_r_turns']} | {e['teacher_r_exact_command_rate']:.2%} |",
            f"| Delivery after accepted R | {e['effective_rebind_then_deliver_count']} | "
            f"{e['accepted_r_episodes']} | {e['effective_rebind_then_deliver_rate']:.2%} |",
            f"| Delivered rebind reuse after accepted R | {e['delivered_rebind_reuse_episodes']} | "
            f"{e['accepted_r_episodes']} | {e['delivered_rebind_reuse_rate_given_accepted_r']:.2%} |", "",
            "| Event | Count |", "|---|---:|",
            f"| Episodes with accepted R | {e['accepted_r_episodes']} |",
            f"| Host-credited delivered rebind hits | {e['delivered_rebind_hits']} |",
            f"| Unsafe expired-write attempts | {e['unsafe_expired_write_attempts']} |",
            f"| Stale deployments | {e['stale_deployments']} |",
            f"| Integrity errors | {e['integrity_errors']} |",
            f"| Host operand interventions | {e['host_operand_interventions']} |"])
    lines.extend(["", f"Plan SHA-256 {report['plan_sha256']}", "",
                  f"P2d source origin indices SHA-256 {report['origin_indices_sha256']}", "",
                  f"Order SHA-256 {report['schedule_order_sha256']}", "",
                  f"Adapter SHA-256 {report['adapter_sha256']}", "",
                  f"Diagnostic receipt SHA-256 {report['diag_gate_receipt_sha256']}", ""])
    return "\n".join(lines)


def _publish_report(out_dir, report, ticket):
    """Charge publication time. The settled ledger holds the authoritative final cost."""
    report.update(wall_seconds=ticket["wall_seconds"], gpu_hours=ticket["gpu_hours"],
                  prior_gpu_hours=ticket["prior_gpu_hours"])
    metadata = dict(adapter_sha256=report["adapter_sha256"])
    if report["stage"] == "canary":
        prices = c3p2e_repricing(ticket["gpu_hours"], report["train_proj_gpu_h"],
                                report["diag_eval_proj_gpu_h"], report["exec_eval_proj_gpu_h"])
        metadata.update(prices)
        report.update(prices)
        path = _path_for(out_dir, "canary_report")
    else:
        path = _path_for(out_dir, "eval_report")
        markdown = _eval_markdown(report).encode()
        with NamedTemporaryFile(dir=out_dir) as tmp:
            tmp.write(markdown)
            tmp.flush()
            os.link(tmp.name, path.with_suffix(".md"))
        metadata.update(outcome=report["p2e_g3"], markdown_sha256=sha256(markdown).hexdigest())
    return dict(metadata, report_sha256=_write_artifact(path, report))


def _benchmark_fit_p2e(bundle, banks, report, certificate=None):
    """Take eight real updates with disposable optimizer state."""
    import torch

    with training.sync_errors():
        frozen = {k: p.detach().cpu().clone() for k, p in bundle.trainable.items()}
        rng = training.rng_state(bundle.device)
        was_training = bundle.model.training
        _release_cuda_cache()
    try:
        return _timed("canary", "fit", lambda: _fit_p2e(
            bundle, banks, benchmark=True, synthetic=report["synthetic"],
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


def _canary(bundle, banks, report, certificate=None):
    trial, fit_seconds = _benchmark_fit_p2e(bundle, banks, report, certificate)
    with training.sync_errors():
        report.update(order_sha256=trial["order_sha256"], schedule_order_sha256=trial["schedule_order_sha256"],
                      schedule_summary=trial["schedule_summary"], p2e_plan_sha256=trial["p2e_plan_sha256"],
                      p2e_schedule_order_sha256=trial["p2e_schedule_order_sha256"])
        bank = banks["val_exec_subset"]
        worlds = _execution_worlds(bank)
        ordinary, orbit = _execution_rows(bank)
        if Counter(r["t"] for r in orbit) != {5: 48, 6: 48}:
            raise ValueError("Unbalanced canary recall roles")
        # Each four-wide rank gets two ordinary episodes, one recovery and one orbit.
        sample = [dict(next(r for r in bank["rows"] if r["mode"] == "ordinary" and r["t"] == t
                            and r["world_id"] == ordinary[0 if t % 2 == 0 else -1]["world_id"]),
                       mode="ordinary_probe") for t in range(H)]
        probes = banks["val_recovery_probes"]["rows"]
        subsets = [[r for r in probes if r["recovery"] == name] for name in data.RECOVERIES]
        recovery = [group[i] for i in (0, 12, 21, 45) for group in subsets]
        sample.extend(dict(group[i], mode="recovery")
                      for group, i in zip(subsets, (0, 12, 21, 45), strict=True))
        sample.extend(orbit[i] for i in (0, 17, 40, 60))
        cap = report["fast_max_new_tokens"]
    cubes, cube_seconds = _timed("canary", "free_decoding", lambda: score_c3p2e_cubes_batched(
        bundle, orbit, fast_max_new_tokens=cap))
    _, sustained_seconds = _timed("canary", "sustained_length", lambda: _sustained_decode(
        bundle, orbit, cap - 4))
    held_out, recovery_seconds = _timed("canary", "recovery", lambda: _score_recovery(
        bundle, recovery, fast_max_new_tokens=cap))
    execution, exec_seconds = _timed("canary", "mixed_execution", lambda: _execute_shard(
        bundle, sample, worlds))
    episodes = execution["counts"]["episodes"]
    if (trial["completed_updates"] != 8 or episodes != 16 or cubes["prompts"] != 96
            or held_out["prompts"] != 16 or execution["counts"]["integrity_errors"]):
        raise ValueError("Incomplete C3-P2e runtime benchmark")
    fixed = report["setup_seconds"] + ROUTE_C_C3P2E_MARGIN_SECONDS
    fit_setup = fit_seconds - trial["update_seconds"]
    grad_steps = len(_GRAD_DIAG_STEPS)
    projected_update_seconds = (grad_steps * trial["benchmark_grad_step_seconds"]
                                + (SCHEDULE["updates"] - grad_steps) * trial["benchmark_plain_step_seconds"])
    train = fixed + fit_setup + projected_update_seconds
    # Count the matched orbit at width four and the other cubes and renamed prompts at width eight.
    prompts = sum(DATASET_SIZES_P2E[name + "_cubes"] for name in _CUBES)
    cube_batches = (prompts - 96) // _CUBE_WIDTH + 96 // _PARITY_WIDTH
    id_batches = DATASET_SIZES_P2E["val_id_renaming_pairs"] // _CUBE_WIDTH
    batches = cube_batches + id_batches
    diag = (fixed + max(cube_seconds, sustained_seconds) * batches / (len(orbit) / _CUBE_WIDTH)
            + recovery_seconds * len(probes) / len(recovery))
    execution_time = fixed + exec_seconds * len(bank["rows"]) / episodes
    report.update(benchmark_updates=8, benchmark_episodes=episodes, benchmark_exec=execution,
                  benchmark_cube_prompts=len(orbit), benchmark_recovery_prompts=len(recovery),
                  benchmark_sustained_tokens=cap - 4,
                  benchmark_recovery_by_class_full=held_out["by_class_full"],
                  benchmark_recovery_by_class=held_out["by_class"], benchmark_fit_seconds=fit_seconds,
                  benchmark_update_seconds=trial["update_seconds"], benchmark_cube_seconds=cube_seconds,
                  benchmark_grad_step_seconds=trial["benchmark_grad_step_seconds"],
                  benchmark_plain_step_seconds=trial["benchmark_plain_step_seconds"],
                  projected_update_seconds=projected_update_seconds, projected_grad_steps=grad_steps,
                  projected_plain_steps=SCHEDULE["updates"] - grad_steps, projected_cube_batches=cube_batches,
                  projected_id_renaming_batches=id_batches, projected_diag_batches=batches,
                  projected_recovery_prompts=len(probes),
                  benchmark_sustained_seconds=sustained_seconds, benchmark_recovery_seconds=recovery_seconds,
                  benchmark_exec_seconds=exec_seconds, settlement_margin_seconds=ROUTE_C_C3P2E_MARGIN_SECONDS,
                  benchmark_prompt_sha256s=[_prompt_hash(r["prompt_text"]) for r in orbit + recovery],
                  train_proj_gpu_h=train * PROD_WORLD_SIZE / 3600,
                  diag_eval_proj_gpu_h=diag * PROD_WORLD_SIZE / 3600,
                  exec_eval_proj_gpu_h=execution_time * PROD_WORLD_SIZE / 3600)


def _checked_banks(directory, *, synthetic=False):
    """Require the released C3-P2e certificate and its nine banks before reserving GPU time."""
    directory = Path(directory)
    path = directory / _CERTIFICATE
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError("Missing or symlinked C3-P2e CPU certificate")
    raw = path.read_bytes()
    cert = json.loads(raw, object_pairs_hook=_unique_object)
    digest = sha256(raw).hexdigest()
    if not isinstance(cert, dict):
        raise ValueError("Expected a C3-P2e CPU certificate object")
    if not synthetic:
        release = _PUBLISHED_P2E_CERTIFICATE
        if (release.is_symlink() or not release.is_file() or _file_digest(release) != digest
                or cert.get("frozen_p2_cpu_certificate_sha256") != FROZEN_P2_CPU_CERTIFICATE_SHA256):
            raise ValueError("Missing or different published C3-P2e CPU certificate")
    banks = load_c3p2e_datasets(directory, cert)
    if (cert["plan_sha256"] != EXPECTED_P2E_PLAN_SHA256 or cert["tokenizer"]["pinned"] is not True
            or cert["p2e_plan_sha256"] != EXPECTED_P2E_PLAN_SHA256
            or cert["p2e_schedule_order_sha256"] != cert["schedule_order_sha256"]
            or cert["source_p2c_plan_sha256"] != EXPECTED_P2C_PLAN_SHA256
            or cert["source_p2d_schedule_order_sha256"] != EXPECTED_P2D_SCHEDULE_ORDER_SHA256
            or cert["max_action_tokens"] != 93 or cert["max_check_plus_verb_tokens"] != 20
            or cert["digit_token_ids"] != EXPECTED_P2D_DIGIT_TOKEN_IDS
            or cert["origin_indices_sha256"] != EXPECTED_P2D_ORIGIN_INDICES_SHA256
            or cert["fast_max_new_tokens"] != EXPECTED_P2E_FAST_MAX_NEW_TOKENS
            or cert["total_supervised_actor_tokens"] != EXPECTED_P2E_SUPERVISED_ACTOR_TOKENS
            or cert["peer_relabel_invariance"]["passed"] is not True
            or cert["loss_weighted_balance"]["passed"] is not True or cert["replay_audit"]["passed"] is not True
            or cert["dev_openings"] != 0 or cert["rloo_updates"] != 0 or cert["custody"]["dev_openings"] != 0
            or any(cert["preflight"][k] for k in (
                "prompt_overflows", "action_overflows", "conflicts", "train_val_prompt_overlap"))):
        raise ValueError("Unqualified C3-P2e CPU release")
    return banks, cert, digest


def _check_outputs(directory, destination, stage):
    if stage in ("canary", "train") and (destination.exists() or destination.is_symlink()):
        raise FileExistsError("C3-P2e checkpoint already exists")
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError("Invalid C3-P2e checkpoint path")
    paths = [_path_for(directory, name + "_eval") for name in _DIAGNOSTICS]
    paths.append(directory / ROUTE_C_C3P2E_DIAG_GATE_RECEIPT_NAME)
    if stage == "exec_eval":
        paths = []
    if stage == "canary":
        paths.append(_path_for(directory, "canary_report"))
    paths.extend(_path_for(directory, tag) for tag in ("exec_ordinary_shard", "exec_orbit_shard", "eval_report"))
    paths.append(_path_for(directory, "eval_report").with_suffix(".md"))
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("C3-P2e artifact would collide with an existing file")


def _checkpoint_stamp(destination, ticket, binding, *, verify_file=False):
    metadata = ticket["train_metadata"]
    stamp = _read_record(destination / "xpsr96_adapter.json")
    tensor_path = destination / "adapter.pt"
    if (not tensor_path.is_file() or tensor_path.is_symlink()
            or (verify_file and _file_digest(tensor_path) != metadata["checkpoint_file_sha256"])
            or metadata["stamp_sha256"] != _digest(stamp)
            or stamp["protocol"] != ROUTE_C_C3P2E_PROTOCOL or stamp["arm"] != "hegel"
            or stamp["ledger_id"] != ticket["ledger_id"] or stamp["stage"] != "train"
            or stamp["completed_updates"] != SCHEDULE["updates"] or stamp["rows_seen"] != SCHEDULE["total_presentations"]
            or stamp["schedule"] != SCHEDULE or stamp["adapter_sha256"] != metadata["adapter_sha256"]
            or any(stamp.get(k) != v for k, v in binding.items())):
        raise ValueError("C3-P2e checkpoint does not match the settled training event")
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
            raise ValueError("Invalid C3-P2e checkpoint metadata, digest or tensor layout")
    nt._restore_adapter(bundle, stamp, weights, synthetic=stamp["synthetic"])
    return stamp["adapter_sha256"]


def run_c3p2e_stage(stage, *, out_dir, datasets_dir, parent_ledger, source_adapter, model=None,
                    prior_gpu_hours=0., bundle=None, synthetic=False):
    """Run a single four-rank stage. Only CPU rehearsals can inject a model."""
    with training.sync_errors():
        if stage not in _STAGES or training.world_size() != PROD_WORLD_SIZE:
            raise ValueError("Expected a C3-P2e stage on four ranks")
        if synthetic:
            if bundle is None or bundle.device.type != "cpu":
                raise ValueError("Synthetic C3-P2e rehearsal requires a CPU model")
        elif (bundle is not None or model is None or training.device().type != "cuda"
              or nt.G0_VRAM_LIMIT != ROUTE_C_C3P2E_NVML_LIMIT_BYTES):
            raise ValueError("C3-P2e requires four CUDA ranks and the locked model and NVML limit")
        out_dir, datasets_dir = _path(out_dir), _path(datasets_dir)
        parent_ledger, source_adapter = _path(parent_ledger), _path(source_adapter)
        if source_adapter.is_dir():
            source_adapter /= "adapter.pt"
        destination = out_dir / "models" / "hegel_c3p2e"
        if stage != "exec_eval":
            _check_outputs(out_dir, destination, stage)
        if (source_adapter.name != "adapter.pt" or not source_adapter.is_file() or source_adapter.is_symlink()
                or source_adapter.parent.is_symlink() or destination.resolve() == source_adapter.resolve().parent):
            raise ValueError("Expected an independent read-only Route B source")
        _, sources = _source_event(parent_ledger, synthetic)
        banks, cert, digest = _checked_banks(datasets_dir, synthetic=synthetic)
        sources.update(cpu_certificate_sha256=digest,
                       implementation_files_sha256=cert["implementation_files_sha256"])
        binding = dict(sources, synthetic=synthetic, runtime_config=_runtime_config(cert),
                       plan_sha256=cert["plan_sha256"], schedule_summary=cert["schedule_summary"],
                       p2e_plan_sha256=cert["p2e_plan_sha256"],
                       p2e_schedule_order_sha256=cert["p2e_schedule_order_sha256"],
                       source_p2c_plan_sha256=cert["source_p2c_plan_sha256"],
                       source_p2d_schedule_order_sha256=cert["source_p2d_schedule_order_sha256"],
                       origin_indices_sha256=cert["origin_indices_sha256"],
                       order_sha256=cert["schedule_order_sha256"],
                       schedule_order_sha256=cert["schedule_order_sha256"],
                       total_supervised_actor_tokens=cert["total_supervised_actor_tokens"],
                       loss_weighted_balance=cert["loss_weighted_balance"], dev_openings=0, rloo_updates=0,
                       digit_token_ids=cert["digit_token_ids"],
                       source_p2_eval_dataset_sha256s=cert["source_p2_eval_dataset_sha256s"],
                       source_p2_eval_prompt_sha256s=cert["source_p2_eval_prompt_sha256s"],
                       dataset_sha256s={name: b["dataset_sha256"] for name, b in banks.items()},
                       fast_max_new_tokens=cert["fast_max_new_tokens"], max_new_tokens=MAX_NEW_TOKENS)
        campaign = (stage, binding, prior_gpu_hours)
        ledger = RouteCC3P2ELedger(out_dir / ROUTE_C_C3P2E_LEDGER_NAME, synthetic=synthetic)
    if any(item != campaign for item in training.gather(campaign)):
        raise ValueError("Ranks disagree on the C3-P2e campaign")

    def preflight(ticket):
        _check_outputs(out_dir, destination, stage)
        if stage in ("diag_eval", "exec_eval"):
            _checkpoint_stamp(destination, ticket, binding, verify_file=True)
        if stage == "exec_eval":
            _read_diagnostics(out_dir, ticket, binding)

    with _budget(ledger, stage, prior_gpu_hours, sources, preflight) as ticket:
        report = dict(binding, stage=stage, protocol=ROUTE_C_C3P2E_PROTOCOL, arm="hegel",
                      ledger_id=ticket["ledger_id"], world_size=PROD_WORLD_SIZE)
        hardware = dict(simulated=True, gpu_count=0) if synthetic else {}
        monitor = nullcontext() if synthetic else nt.production_monitor(training.device(), hardware)
        with monitor:
            if not synthetic:
                bundle = nt.load_xpsr_model(_path(model), precision=SCHEDULE["precision"])
            actual = _verify_route_b_source_adapter(bundle, source_adapter, parent_ledger, synthetic=synthetic)
            with training.sync_errors():
                if any(sources[k] != v for k, v in actual.items()):
                    raise ValueError("Route B source changed during launch")
                report.update(digests=bundle.digests, adapter_sha256=actual["source_adapter_sha256"])
            if stage in ("diag_eval", "exec_eval"):
                report["adapter_sha256"] = _restore_continuation(bundle, destination, ticket, binding)
            report["setup_seconds"] = _phase_seconds(stage, "setup", ticket["start"])
            if stage == "canary":
                _canary(bundle, banks, report, certificate=cert)
            elif stage == "train":
                report.update(_fit_p2e(bundle, banks, synthetic=synthetic, certificate=cert))
            elif stage == "diag_eval":
                _diagnostics(bundle, banks, out_dir, report)
            else:
                _execution(bundle, banks, out_dir, report, ticket, binding)
            with training.sync_errors():
                nt.check_deadline()
                if training.weights_sha256(bundle.trainable) != report["adapter_sha256"]:
                    raise ValueError("Unexpected live C3-P2e adapter digest")
        report.update(hardware)
        metadata = dict(adapter_sha256=report["adapter_sha256"])
        if stage == "train":
            _save_continuation(bundle, destination, report)
            with training.sync_errors():
                if training.rank() == 0:
                    ticket["metadata"] = dict(metadata, stamp_sha256=_digest(report),
                                              checkpoint_file_sha256=_file_digest(destination / "adapter.pt"))
        elif stage == "diag_eval":
            metadata.update(p2e_diag_passed=report["p2e_diag_passed"],
                            diag_gate_receipt_sha256=report["diag_gate_receipt_sha256"])
            if not report["p2e_diag_passed"] and training.rank() == 0:
                # G1 failure is final. Publish the diagnostic report without an execution attempt.
                ticket["metadata"] = lambda settled: dict(metadata, **_publish_report(out_dir, report, settled))
            else:
                ticket["metadata"] = metadata
        elif training.rank() == 0:
            ticket["metadata"] = lambda settled: _publish_report(out_dir, report, settled)
    settled = None
    if training.rank() == 0:
        settled = {k: ticket[k] for k in ("wall_seconds", "gpu_hours", "prior_gpu_hours", "cumulative_total_spent")}
        if stage == "canary":
            settled.update(ticket["metadata"])
    report.update(training.gather(settled)[0])
    return report


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("certify-cpu", "build-datasets"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("--model", type=_path, default=Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
        if name == "build-datasets":
            sub.add_argument("--out-dir", type=_path, required=True)
        else:
            sub.add_argument("--out", type=_path, default=Path("docs") / "hegel_o2o" / _CERTIFICATE)
            sub.add_argument("--datasets-dir", type=_path)
    for stage in _STAGES:
        sub = commands.add_parser(stage.replace("_", "-") + "-c3p2e", allow_abbrev=False)
        for option in ("model", "out-dir", "datasets-dir", "parent-ledger", "source-adapter"):
            sub.add_argument("--" + option, type=_path, required=True)
        sub.add_argument("--prior-gpu-hours", type=float, default=0.)
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command in ("certify-cpu", "build-datasets"):
        directory = args.get("out_dir", args.get("datasets_dir"))
        path = args["out"] if command == "certify-cpu" else directory / _CERTIFICATE
        cert = certify_route_c_c3p2e_cpu(args["model"], out_path=path, datasets_dir=directory)
        print(json.dumps(cert, sort_keys=True))
        return int(not cert["passed"])
    stage = command.removesuffix("-c3p2e").replace("-", "_")
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        report = run_c3p2e_stage(stage, **args)
        with training.sync_errors():
            if training.rank() == 0:
                keys = ("stage", "adapter_sha256", "gpu_hours", "repricing_passed", "p2e_diag_passed", "p2e_g3")
                print(json.dumps({k: report[k] for k in keys if k in report}, sort_keys=True))
    return int(stage == "canary" and not report["repricing_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
