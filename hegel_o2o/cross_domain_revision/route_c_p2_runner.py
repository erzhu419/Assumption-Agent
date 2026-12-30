"""C3-P2 selective CHECK probe. Only the Hegel TRAIN populations are admitted."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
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
    MAX_NEW_TOKENS, PROD_WORLD_SIZE, _unique_object,
    encode_xpsr_action, encode_xpsr_prompt, valid_sha256, validate_xpsr_turn_tokens,
)
from .neutral_env import common_prefix
from .route_c_p2_protocol import (
    ROUTE_C_C3P2_CUBE_BATCH_SIZE as _CUBE_WIDTH, ROUTE_C_C3P2_DIAG_GATE_RECEIPT_NAME,
    ROUTE_C_C3P2_EVAL_BATCH_SIZE as _WIDTH, ROUTE_C_C3P2_GRAD_DIAG_STEPS as _GRAD_DIAG_STEPS,
    ROUTE_C_C3P2_LEDGER_NAME, ROUTE_C_C3P2_MARGIN_SECONDS,
    ROUTE_C_C3P2_NLL_PARITY_ATOL as _NLL_PARITY_ATOL, ROUTE_C_C3P2_NVML_LIMIT_BYTES,
    ROUTE_C_C3P2_PARITY_BATCH_SIZE as _PARITY_WIDTH, ROUTE_C_C3P2_PROTOCOL,
    ROUTE_C_C3P2_RECEIPT_KEY_NAME,
    ROUTE_C_C3P2_SCHEDULE as SCHEDULE, RouteCC3P2Ledger, _publish_once, _read_record, c3p2_lr_multiplier,
    c3p2_repricing, evaluate_p2_g1, evaluate_p2_g2, evaluate_p2_g3,
    sign_c3p2_diag_receipt, verify_c3p2_diag_receipt,
)
from .route_c_runner import (
    SOURCE_ADAPTER_SHA256, SOURCE_PARENT_LEDGER_SHA256, _capture_component,
    _component_norms, _cube_groups, _cube_metrics, _execution_worlds,
    _orbit_key, _release_cuda_cache, _require_train_row, _save_continuation, _session,
    _source_event, _verify_route_b_source_adapter,
)
from .types import COSTS, H, LAMBDA_C

_PREFIX = "xpsr96_route_c_c3p2_"
_CERTIFICATE = _PREFIX + "cpu_certificate.json"
_CUBES = ("train_ref", "standard_val", "reordered_val")
_DIAGNOSTICS = (*_CUBES, "recovery_probes")
_VERBS = tuple(data.VERB_TOKEN_IDS)
_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_MICRO = 4


def _phase_seconds(stage, phase, start):
    seconds = max(training.gather(time.perf_counter() - start))
    with training.sync_errors():
        if training.rank() == 0:
            print(f"[C3-P2 {stage}] {phase} seconds={seconds} gpu_hours={seconds * PROD_WORLD_SIZE / 3600}",
                  flush=True)
    return seconds


def _timed(stage, phase, fn):
    training.barrier()
    start = time.perf_counter()
    result = fn()
    return result, _phase_seconds(stage, phase, start)


def _loss_terms(losses_row, spans, global_check_rows, global_wire_tokens, global_rows=32):
    """Unweighted local contributions, using the full update's denominators."""
    import torch

    if min(global_check_rows, global_wire_tokens, global_rows) <= 0:
        raise ValueError("Invalid global C3-P2 normalization")
    checks, verbs, wires = [], [], []
    for nll, span in zip(losses_row, spans, strict=True):
        verbs.append(nll[span["decision_token_index"]])
        wires.append(nll[span["wire_indices"]].sum())
        if span["check_required"]:
            fields = [nll[span["check_field_indices"][k]].mean() for k in data.CHECK_FIELDS]
            wrapper = nll[span["wrapper_indices"]].mean()
            checks.append(.875 * torch.stack(fields).mean() + .125 * wrapper)
    verb = torch.stack(verbs).sum() / global_rows
    # A rank-local microbatch can have no CHECK rows at all.
    check = torch.stack(checks).sum() / global_check_rows if checks else verb * 0
    return dict(check=check, verb=verb, wire=torch.stack(wires).sum() / global_wire_tokens)


def _weighted(terms):
    return sum(SCHEDULE[key + "_weight"] * terms[key] for key in ("check", "verb", "wire"))


def c3p2_loss(losses_row, spans, global_check_rows, global_wire_tokens, world_size, global_rows=32):
    """Compensate for DDP averaging once, after all three global normalizations."""
    terms = _loss_terms(losses_row, spans, global_check_rows, global_wire_tokens, global_rows)
    return world_size * _weighted(terms)


def _component_grads(bundle, terms, buffers, scaler):
    """Stream pre-clip component gradients to the frozen host bucket reducer."""
    params = tuple(bundle.trainable.values())
    for key, term in terms.items():
        scaled = scaler.scale(training.world_size() * term)
        buffers[key] = _capture_component(params, scaled, buffers.get(key))


def _update_metrics(step, lr, attempt, batch, nll_rows):
    routing, checks, fields, recovery = [], [], defaultdict(list), defaultdict(list)
    full = tokens = wire = wire_tokens = verbs = 0
    for (_, actor, row), values in zip(batch, nll_rows, strict=True):
        if len(values) != len(actor) or not all(map(math.isfinite, values)):
            raise FloatingPointError("Invalid C3-P2 actor scores")
        full += sum(values)
        tokens += len(values)
        verb = values[row["decision_token_index"]]
        verbs += verb
        wire_tokens += len(row["wire_indices"])
        wire += sum(values[i] for i in row["wire_indices"])
        if row["bank"] == "routing":
            routing.append(verb)
        if row["bank"] == "recovery":
            recovery[row["recovery"]].append(verb)
        if row["check_required"]:
            for k in data.CHECK_FIELDS:
                fields[k].append(fmean(values[i] for i in row["check_field_indices"][k]))
            checks.append(.875 * fmean(fields[k][-1] for k in data.CHECK_FIELDS)
                          + .125 * fmean(values[i] for i in row["wrapper_indices"]))
    terms = dict(check=fmean(checks), verb=verbs / len(batch), wire=wire / wire_tokens)
    return dict(step=step, lr=lr, overflow_skips=attempt, actor_tokens=tokens, decision_rows=len(batch),
                global_check_rows=len(checks), global_wire_tokens=wire_tokens,
                total_loss=_weighted(terms), check_loss=terms["check"],
                check_field_ce={k: fmean(v) for k, v in fields.items()}, verb_ce=terms["verb"],
                routing_only_verb_ce=fmean(routing), wire_ce=terms["wire"], full_command_ce=full / tokens,
                recovery_ce_by_class={k: fmean(recovery[k]) if recovery[k] else None for k in data.RECOVERIES})


def _update(bundle, optim, batch, step):
    optimizer, scaler, _ = optim
    size = training.world_size()
    local = batch[training.rank()::size]
    checks = sum(row["check_required"] for _, _, row in batch)
    wires = sum(len(row["wire_indices"]) for _, _, row in batch)
    if len(batch) != 32 or len(local) != 8 or checks not in (24, 32):
        raise ValueError("Expected one certified 32-row C3-P2 update on four ranks")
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
                    terms = _loss_terms(losses, spans, checks, wires)
                    _component_grads(bundle, terms, buffers, scaler)
                    total = size * _weighted(terms)
                else:
                    total = c3p2_loss(losses, spans, checks, wires, size)
                stats.extend(x.detach() for x in losses)
                scaler.scale(total).backward()
            stats = [x.tolist() for x in stats]
        training.sync_gradients(bundle)
        scale = scaler.get_scale()
        success, _ = nt._optimizer_step(optim, SCHEDULE["max_grad_norm"])
        if success:
            break
        if not scaler.is_enabled() or not scaler.get_scale():
            raise FloatingPointError("Nonfinite C3-P2 gradient")
    else:
        raise FloatingPointError("Unrecoverable C3-P2 AMP overflow")

    metrics = _component_norms(buffers, scale) if measure else {}
    if not all(map(math.isfinite, metrics.values())):
        raise FloatingPointError("Nonfinite C3-P2 component gradient")
    shards = training.gather(stats)
    ordered = [row for stripe in zip(*shards, strict=True) for row in stripe]
    metrics.update(_update_metrics(step, lr, attempt, batch, ordered))
    return metrics


def _fit(bundle, banks, *, benchmark=False, synthetic=False):
    import torch

    with training.sync_errors():
        batches = [batch for epoch in range(SCHEDULE["epochs"])
                   for batch in data.make_c3p2_epoch_batches(banks[f"train_epoch{epoch}"]["rows"], epoch)]
        if len(batches) != SCHEDULE["updates"]:
            raise ValueError("Incomplete C3-P2 curriculum")
        examples = {}
        for batch in batches:
            for row in batch:
                prefix = encode_xpsr_prompt(bundle.tokenizer, row["prompt_text"])[1]
                actor = encode_xpsr_action(bundle.tokenizer, row["action_text"])
                validate_xpsr_turn_tokens(prefix, actor)
                d = row["decision_token_index"]
                if (len(actor) != len(row["actor_ids"]) or not 0 < d < len(actor) - 1
                        or actor[d - 1] != 1183 or actor[d] != data.VERB_TOKEN_IDS[row["verb"]]
                        or (not synthetic and list(actor) != row["actor_ids"])):
                    raise ValueError("Runtime actor differs from the certified spans")
                examples[id(row)] = (prefix, actor, row)
        # Include the complete input preparation cost in measured fit setup.
        if benchmark:
            batches = batches[:8]
        bundle.model.train()
        optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=SCHEDULE["lr"], foreach=False)
        scaler = torch.amp.GradScaler(bundle.device.type, enabled=bundle.dtype == torch.float16,
                                      init_scale=1024.)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: c3p2_lr_multiplier(min(i + 1, SCHEDULE["updates"])))
    training.barrier()
    start = block_start = time.perf_counter()
    log = []
    for step, batch in enumerate(batches, 1):
        log.append(_update(bundle, (optimizer, scaler, scheduler), [examples[id(r)] for r in batch], step))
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
        raise ValueError("Ranks disagree on C3-P2 adapter weights")
    return dict(schedule=SCHEDULE.copy(), micro_batch_size=_MICRO, optimizer="AdamW",
                completed_updates=len(log), rows_seen=32 * len(log), updates_log=log,
                adapter_sha256=digest, update_seconds=elapsed, **timing)


class _DecisionsComplete(Exception):
    """The last outstanding greedy trajectory reached its decision or EOS."""


def _decode_decisions(bundle, prompts, labels, *, max_new_tokens, fast):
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
        raise ValueError("No C3-P2 decoder logits observed")
    failure_nll = math.log(vocab_size)
    ids = data.VERB_TOKEN_IDS
    results, scored = [], []
    for i, turn in enumerate(turns):
        d = decisions.get(i)
        # Inspect only the prefix. A malformed JSON tail cannot change what
        # the model actually chose at the discriminating token.
        prefix = decode(turn.actor_ids[:d]) if d is not None else turn.text
        parsed = data.parse_c3p2_action(prefix, require_check=True)
        valid = bool(parsed["check_syntax_valid"] and prefix.endswith(opener)
                     and prefix.count("\n") == 1)
        first = None
        if d is not None and valid:
            scored.append(i)
            first = next((v for v in _VERBS if turn.actor_ids[d] == ids[v]), None)
        results.append(dict(first_verb=first, check_line=parsed["check_line"],
                            operands=parsed["operands"], check_syntax_valid=valid,
                            prefix_valid=valid and d is not None, decision_token_index=d,
                            decision_nll=failure_nll, probabilities=dict.fromkeys(_VERBS, 1. / vocab_size)))
    if scored:
        logits = torch.stack([observed[i] for i in scored]).float()
        targets = torch.tensor([ids[labels[i]] for i in scored], device=bundle.device)
        nll = F.cross_entropy(logits, targets, reduction="none").tolist()
        probabilities = logits.softmax(-1)[:, [ids[v] for v in _VERBS]].tolist()
        for i, loss, probs in zip(scored, nll, probabilities, strict=True):
            if not math.isfinite(loss) or loss < 0:
                raise FloatingPointError("Nonfinite C3-P2 decision NLL")
            results[i].update(decision_nll=loss, probabilities=dict(zip(_VERBS, probs, strict=True)))
    return turns, results


def _prompt_hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _score_batch(bundle, rows, cap):
    prompts = [r["prompt_text"] for r in rows]
    turns, observations = _decode_decisions(bundle, prompts, [r["verb"] for r in rows],
                                            max_new_tokens=cap, fast=True)
    scores = []
    for r, turn, obs in zip(rows, turns, observations, strict=True):
        item = {key: r[key] for key in ("group_id", "flips", "domain", "t", "world_id", "verb")}
        predicted = obs["operands"] if obs["check_syntax_valid"] else None
        item.update(obs, prompt_sha256=_prompt_hash(r["prompt_text"]), raw_prefix=turn.text,
                    generated_ids=list(turn.actor_ids), expected_operands=r["operands"])
        item.update(data.score_check_operands(predicted, r["operands"]))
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
                    raise ValueError("Duplicate C3-P2 prediction")
                ordered[i] = score
    if any(score is None for score in ordered):
        raise ValueError("Missing C3-P2 prediction")
    return ordered


def _operand_metrics(rows):
    exact = [r for r in rows if r["exact_operand_tuple"]]
    return dict(prefix_errors=sum(not r["prefix_valid"] for r in rows),
                decision_nll=fmean(r["decision_nll"] for r in rows),
                check_syntax_valid_rate=fmean(r["check_syntax_valid"] for r in rows),
                exact_operand_tuple_rate=len(exact) / len(rows),
                field_accuracy={k: fmean(r["field_correct"][k] for r in rows) for k in data.CHECK_FIELDS},
                verb_acc_given_exact_operands=fmean(r["first_verb"] == r["verb"] for r in exact) if exact else 0.,
                exact_operand_count=len(exact))


def score_c3p2_cubes_batched(bundle, rows, *, fast_max_new_tokens=None,
                             cube_batch_size=_CUBE_WIDTH, parity_orbit_rows=None):
    """Use exactly the execution order, rank and width on the matched orbit."""
    with training.sync_errors():
        if not rows or type(cube_batch_size) is not int or cube_batch_size < 1:
            raise ValueError("Expected nonempty cubes and a positive batch size")
        is_ref = rows[0]["split"] == "xpsr_train_b1b"
        for row in rows:
            _require_train_row(row, is_ref)
            if not row["check_required"]:
                raise ValueError("Bare JSON in a C3-P2 routing cube")
        if fast_max_new_tokens is None:
            fast_max_new_tokens = max(r["decision_token_index"] for r in rows) + 5
        groups = _cube_groups(rows, cube_batch_size, parity_orbit_rows)
    predictions = _distributed_predictions(bundle, groups, len(rows), fast_max_new_tokens)
    result = _cube_metrics(predictions)
    result.update(_operand_metrics(predictions), fast_max_new_tokens=fast_max_new_tokens)
    unique = {}
    for r in predictions:
        unique.setdefault(r["prompt_sha256"], r)
    result["unique_prompt_summary"].update(_operand_metrics(list(unique.values())))
    return result


def _score_recovery(bundle, rows, *, fast_max_new_tokens):
    """Require both the seven generated operands and the next recovery verb."""
    with training.sync_errors():
        for row in rows:
            _require_train_row(row, False)
            if (not row["check_required"] or row["recovery"] not in data.RECOVERIES
                    or row["verb"] not in ("W", "O", "R", "S")):
                raise ValueError("Invalid recovery probe")
    groups = [(list(enumerate(rows)), _CUBE_WIDTH)]
    preds = _distributed_predictions(bundle, groups, len(rows), fast_max_new_tokens)
    for row, pred in zip(rows, preds, strict=True):
        pred.update(recovery=row["recovery"],
                    correct_check_and_verb=pred["exact_operand_tuple"] and pred["first_verb"] == row["verb"])
    by_class = {k: fmean(r["correct_check_and_verb"] for r in preds if r["recovery"] == k)
                for k in data.RECOVERIES}
    return dict(prompts=len(rows), by_class=by_class, predictions=preds,
                fast_max_new_tokens=fast_max_new_tokens, cube_batch_size=_CUBE_WIDTH,
                first_verb_accuracy=fmean(r["first_verb"] == r["verb"] for r in preds),
                **_operand_metrics(preds))


def _start_session(row, worlds):
    """Whole histories for ordinary execution, prepared single episodes for the canary."""
    session = _session(row, worlds)
    mode = row["mode"]
    if mode == "ordinary_probe":
        session.env = common_prefix(session.world, row["t"])
    elif mode == "recovery":
        session.env = data.recovery_env(session.world, row["t"], row["flips"], row["recovery"])
    elif mode not in ("ordinary", "pin_orbit"):
        raise ValueError("Unknown C3-P2 execution mode")
    if session.prompt() != row["prompt_text"]:
        raise ValueError("C3-P2 starting prompt differs from the certified prompt")
    return session


def _apply_turn_c3p2(session, replay, prompt, response, counts, *, constrained):
    """Only syntax controls stripping. The host never receives or validates operands."""
    if constrained:
        raw, stop = json.dumps(response, separators=(",", ":")), "eos"
    else:
        raw, stop = response.text, response.stop_reason
    req = not constrained and data.requires_check_prefix(prompt)
    parsed = data.parse_c3p2_action(raw, require_check=req)
    wire = parsed["wire"] if parsed["syntax_valid"] and stop == "eos" else None
    stripped = (raw.partition("\n")[2] if req else raw) if wire is not None else ""
    outcome = session.step(stripped, stop_reason=stop, constrained=constrained)
    event = session.emitted_commands[-1]
    errors = int(wire != event["wire"])
    applied = ["A"] if event["forced"] else wire
    if applied is not None:
        result = replay.step(applied)
        errors += result.episode != outcome
        if not event["forced"]:
            errors += result.accepted != event["accepted"]
    if outcome is not None:
        cost = sum(COSTS[cmd.verb] for cmd in outcome.commands)
        errors += outcome.raw_cost != cost or outcome.reward != outcome.delivery - LAMBDA_C * cost
    counts["replay_errors"] += errors
    counts["integrity_errors"] += errors
    counts["check_syntax_errors"] += int((req and not parsed["check_syntax_valid"])
                                         or (not req and parsed["check_present"]))
    return dict(prompt_sha256=_prompt_hash(prompt), t=event["t"], constrained=constrained,
                check_required=req, check_line=parsed["check_line"], raw_text=raw, wire=wire,
                accepted=event["accepted"], forced=event["forced"], stop_reason=stop,
                delivery=None if outcome is None else outcome.delivery), parsed["operands"]


def _rollout_batch_c3p2(bundle, batch, worlds, *, max_new_tokens=MAX_NEW_TOKENS, traces=None):
    sessions = [_start_session(r, worlds) for r in batch]
    replays = [deepcopy(s.env) for s in sessions]
    starts = [s.env.counters for s in sessions]
    ends = [H if r["mode"] == "ordinary" else r["t"] + 1 for r in batch]
    first, pending, histories = {}, [], [[] for _ in sessions]
    counts = Counter(integrity_errors=0, host_operand_interventions=0, check_operand_exact=0,
                     check_required_turns=0, check_syntax_errors=0, discovery_episodes=0, discovery_lifts=0)
    active = list(range(len(batch)))
    while active:
        nt.check_deadline()
        groups = ([], [])
        for i in active:
            groups[sessions[i].needs_terminal_constraint()].append(i)
        for constrained, jobs in zip((False, True), groups, strict=True):
            if not jobs:
                continue
            prompts = [sessions[i].prompt() for i in jobs]
            if constrained:
                turns = nt.xpsr_choose_terminal_sa_batch(bundle, prompts)
            elif not first and all(batch[i]["mode"] == "pin_orbit" and not histories[i] for i in jobs):
                turns, observations = _decode_decisions(
                    bundle, prompts, [batch[i]["verb"] for i in jobs], max_new_tokens=max_new_tokens, fast=False)
                for i, prompt, turn, obs in zip(jobs, prompts, turns, observations, strict=True):
                    first[_orbit_key(batch[i])] = dict(
                        prompt_sha256=_prompt_hash(prompt), full_first_verb=obs["first_verb"],
                        full_check_line=obs["check_line"], full_decision_nll=obs["decision_nll"],
                        full_action_text=turn.text)
            else:
                turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=max_new_tokens)
            for i, prompt, turn in zip(jobs, prompts, turns, strict=True):
                record, operands = _apply_turn_c3p2(sessions[i], replays[i], prompt, turn, counts,
                                                    constrained=constrained)
                histories[i].append(record)
                if record["check_required"]:
                    pending.append((record, prompt, operands))
        active = [i for i in active if sessions[i].env.t < ends[i]]

    # Semantic accuracy is purely retrospective. All trajectories have closed.
    for record, prompt, operands in pending:
        expected = data.extract_check_operands(prompt, "hegel")
        record.update(data.score_check_operands(operands, expected))
        counts["check_required_turns"] += 1
        counts["check_operand_exact"] += int(record["exact_operand_tuple"])
    for row, s, start, history in zip(batch, sessions, starts, histories, strict=True):
        counts.update(s.world_counts)
        counters = s.env.counters
        counts["stale_deployments"] += counters.stale_deployments - start.stale_deployments
        counts["unsafe_expired_attempts"] += (counters.unsafe_expired_write_attempts
                                               - start.unsafe_expired_write_attempts)
        counts["episodes"] += len(s.episode_counts)
        counts["deliveries"] += sum(o.delivery for o in s.env.outcomes[-len(s.episode_counts):])
        counts["discovery_episodes"] += sum(ep["t"] in (1, 2) for ep in s.episode_counts)
        counts["discovery_lifts"] += sum(r["t"] in (1, 2) and r["accepted"] and r["wire"][0] == "L"
                                         for r in history)
        if traces is not None:
            traces.append(dict(world_id=row["world_id"], t=row["t"], flips=row["flips"], mode=row["mode"],
                               turns=history, episodes=s.episode_counts, first=first.get(_orbit_key(row))))
    return counts, first


def _execution_rows(bank):
    ordinary, orbit = defaultdict(list), []
    for r in bank["rows"]:
        _require_train_row(r, False)
        if r["mode"] == "ordinary":
            ordinary[r["world_id"]].append(r)
        elif r["mode"] == "pin_orbit":
            orbit.append(r)
        else:
            raise ValueError("Unknown execution mode")
    if (len(ordinary) != 24 or len(orbit) != 96 or len({_orbit_key(r) for r in orbit}) != 96
            or any([r["t"] for r in group] != list(range(H)) for group in ordinary.values())):
        raise ValueError("Incomplete C3-P2 execution subset")
    return [group[0] for group in ordinary.values()], orbit


def _execute_shard(bundle, rows, worlds):
    with training.sync_errors():
        local, traces = Counter(), []
        shard = rows[training.rank()::training.world_size()]
        for start in range(0, len(shard), _WIDTH):
            counts, _ = _rollout_batch_c3p2(bundle, shard[start:start + _WIDTH], worlds, traces=traces)
            local.update(counts)
    total, ordered = Counter(), [None] * len(rows)
    for rank, (counts, records) in enumerate(training.gather((local, traces))):
        total.update(counts)
        ordered[rank::training.world_size()] = records
    for row, record in zip(rows, ordered, strict=True):
        if (_orbit_key(row) != _orbit_key(record) or row["mode"] != record["mode"]
                or record["turns"][0]["prompt_sha256"] != _prompt_hash(row["prompt_text"])):
            raise ValueError("Changed execution prompt or episode key")
    expected = sum(H if r["mode"] == "ordinary" else 1 for r in rows)
    if total["episodes"] != expected:
        raise ValueError("Incomplete C3-P2 episode coverage")
    return dict(counts=dict(total), trajectories=ordered)


def _verify_parity(standard, orbit):
    fast = {_orbit_key(r): r for r in standard["predictions"]}
    full = {_orbit_key(r): r["first"] for r in orbit["trajectories"]}
    if (len(full) != len(orbit["trajectories"]) or len(full) != 96 or not full.keys() <= fast.keys()
            or len(fast) != len(standard["predictions"])):
        raise ValueError("Expected exactly 96 matched unique C3-P2 orbit keys")
    pairs, diffs = [], []
    for key, record in sorted(full.items()):
        short = fast[key]
        if (not record or not valid_sha256(short.get("prompt_sha256"))
                or record.get("prompt_sha256") != short["prompt_sha256"]):
            raise ValueError("Mismatched C3-P2 parity prompt hashes")
        if (short["first_verb"] not in _VERBS or record["full_first_verb"] not in _VERBS
                or record["full_first_verb"] != short["first_verb"]):
            raise ValueError("Missing or mismatched C3-P2 parity verbs")
        a, b = short["decision_nll"], record["full_decision_nll"]
        if any(type(n) not in (float, int) or not math.isfinite(n) or n < 0 for n in (a, b)):
            raise ValueError("Expected finite nonnegative C3-P2 decision NLLs")
        diffs.append(abs(a - b))
        pairs.append(dict(record, group_id=short["group_id"], flips=short["flips"],
                          fast_first_verb=short["first_verb"], fast_check_line=short.get("check_line"),
                          fast_decision_nll=a))
    if max(diffs) > _NLL_PARITY_ATOL:
        raise ValueError("C3-P2 NLL parity tolerance exceeded")
    line_parity = fmean(bool(p["fast_check_line"]) and p.get("full_check_line") == p["fast_check_line"]
                        for p in pairs)
    return dict(parity_count=len(pairs), parity_pairs=pairs, first_verb_parity=1., check_line_parity=line_parity,
                decision_nll_abs_diff_max=max(diffs), decision_nll_parity_atol=_NLL_PARITY_ATOL,
                decision_nll_exact_parity=fmean(x == 0 for x in diffs))


def _execution_metrics(ordinary, orbit, standard):
    totals = Counter(ordinary["counts"])
    totals.update(orbit["counts"])
    turns = totals["total_turns"]
    valid = turns - totals["syntax_errors"] - totals["prompt_overflows"]
    totals["integrity_errors"] += totals["prompt_overflows"] + totals["generation_truncations"]
    return dict(totals, ordinary_episodes=ordinary["counts"]["episodes"],
                pin_orbit_episodes=orbit["counts"]["episodes"], syntax_valid_rate=valid / turns,
                exec_valid_rate=(valid - totals["exec_rejections"]) / turns,
                discovery_lift_rate=totals["discovery_lifts"] / totals["discovery_episodes"],
                check_operand_exact_rate=totals["check_operand_exact"] / max(totals["check_required_turns"], 1),
                **_verify_parity(standard, orbit))


def _path_for(directory, tag):
    return directory / f"{_PREFIX}{tag}.json"


def _write_artifact(path, record):
    _publish_once(path, record)
    raw = path.read_bytes()
    if _digest(json.loads(raw, object_pairs_hook=_unique_object)) != _digest(record):
        raise ValueError("Published C3-P2 artifact failed verification")
    return sha256(raw).hexdigest()


def _persist(path, record):
    digest = None
    with training.sync_errors():
        if training.rank() == 0:
            digest = _write_artifact(path, record)
    return training.gather(digest)[0]


def _diagnostics(bundle, banks, out_dir, report):
    _, orbit = _execution_rows(banks["val_exec_subset"])
    hashes, scores = {}, {}
    for name in _DIAGNOSTICS:
        if name == "recovery_probes":
            result, elapsed = _timed("diag_eval", name, lambda: _score_recovery(
                bundle, banks["val_recovery_probes"]["rows"], fast_max_new_tokens=report["fast_max_new_tokens"]))
        else:
            result, elapsed = _timed("diag_eval", name, lambda: score_c3p2_cubes_batched(
                bundle, banks[name + "_cubes"]["rows"], fast_max_new_tokens=report["fast_max_new_tokens"],
                parity_orbit_rows=orbit if name == "standard_val" else None))
        path = _path_for(out_dir, name + "_eval")
        record = dict(report, bank=name, scoring_seconds=elapsed, **result)
        hashes[path.name] = _persist(path, record)
        scores[name] = {k: v for k, v in result.items() if k != "predictions"}
    gate = evaluate_p2_g1(*(scores[k] for k in _CUBES))
    receipt = dict(report, file_sha256s=hashes, p2_g1=gate, p2_g1_passed=gate["passed"])
    if not gate["passed"]:
        receipt["p2_g3"] = evaluate_p2_g3(gate)
    with training.sync_errors():
        receipt = sign_c3p2_diag_receipt(receipt, out_dir / ROUTE_C_C3P2_RECEIPT_KEY_NAME)
    digest = _persist(out_dir / ROUTE_C_C3P2_DIAG_GATE_RECEIPT_NAME, receipt)
    report.update(receipt, diag_gate_receipt_sha256=digest, **scores)


def _read_diagnostics(directory, ticket, binding):
    digest = ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"]
    receipt = _read_record(directory / ROUTE_C_C3P2_DIAG_GATE_RECEIPT_NAME, digest)
    fields = dict(binding, protocol=ROUTE_C_C3P2_PROTOCOL, stage="diag_eval", arm="hegel",
                  adapter_sha256=ticket["train_metadata"]["adapter_sha256"], ledger_id=ticket["ledger_id"])
    if (not verify_c3p2_diag_receipt(receipt, directory / ROUTE_C_C3P2_RECEIPT_KEY_NAME)
            or receipt["p2_g1_passed"] is not True or len(receipt["file_sha256s"]) != 4
            or any(receipt.get(k) != v for k, v in fields.items())):
        raise ValueError("Wrong C3-P2 diagnostic receipt or campaign binding")
    scores = {}
    for name in _DIAGNOSTICS:
        path = _path_for(directory, name + "_eval")
        record = _read_record(path, receipt["file_sha256s"][path.name])
        if record["bank"] != name or any(record.get(k) != v for k, v in fields.items()):
            raise ValueError("Diagnostic artifact differs from the settled C3-P2 campaign")
        scores[name] = record
    gate = evaluate_p2_g1(*(scores[k] for k in _CUBES))
    if gate != receipt["p2_g1"] or not gate["passed"]:
        raise ValueError("Cannot reproduce P2-G1 from the saved metrics")
    return receipt, scores


def _execution(bundle, banks, out_dir, report, ticket, binding):
    with training.sync_errors():
        receipt, scores = _read_diagnostics(out_dir, ticket, binding)
        bank = banks["val_exec_subset"]
        worlds = _execution_worlds(bank)
        ordinary, orbit = _execution_rows(bank)
    report.update(p2_g1=receipt["p2_g1"], diag_gate_receipt_sha256=ticket["diag_eval_metadata"][
        "diag_gate_receipt_sha256"], file_sha256s=receipt["file_sha256s"].copy())
    shards = {}
    for name, rows in (("ordinary", ordinary), ("orbit", orbit)):
        result, elapsed = _timed("exec_eval", name, lambda: _execute_shard(bundle, rows, worlds))
        path = _path_for(out_dir, "exec_" + name + "_shard")
        report["file_sha256s"][path.name] = _persist(
            path, dict(report, shard=name, execution_seconds=elapsed, **result))
        shards[name] = result
    # Both files survive even a parity error or a deadline in aggregation.
    execution = _execution_metrics(shards["ordinary"], shards["orbit"], scores["standard_val"])
    g2 = evaluate_p2_g2(execution, scores["recovery_probes"])
    outcome = evaluate_p2_g3(receipt["p2_g1"], g2, technical_stop=bool(execution["integrity_errors"]))
    report.update(exec_val=execution, p2_g2=g2, p2_g3=outcome)
    for name, score in scores.items():
        report[name] = {k: v for k, v in score.items() if k not in binding and k != "predictions"}


def _eval_markdown(report):
    lines = ["# C3-P2 selective CHECK probe", "", f"**{report['p2_g3']}**", "",
             "| Population | Prompts | CHECK syntax | Exact operands | Verb | Verb given exact | NLL |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in _CUBES:
        scores = report[name]
        lines.append(f"| {name} | {scores['prompts']} | {scores['check_syntax_valid_rate']:.2%} | "
                     f"{scores['exact_operand_tuple_rate']:.2%} | {scores['first_verb_accuracy']:.2%} | "
                     f"{scores['verb_acc_given_exact_operands']:.2%} | {scores['decision_nll']:.5f} |")
    e = report["exec_val"]
    lines.extend(["", f"Execution covered {e['ordinary_episodes']} ordinary episodes and "
                  f"{e['pin_orbit_episodes']} orbit episodes. Commands were executable on "
                  f"{e['exec_valid_rate']:.2%} of turns and syntactically valid on "
                  f"{e['syntax_valid_rate']:.2%}. Discovery lift reached {e['discovery_lift_rate']:.2%}.",
                  "", f"All {e['parity_count']} paired first verbs matched. "
                  f"**CHECK-line parity (diagnostic) was {e['check_line_parity']:.2%}.** "
                  f"The largest NLL difference was {e['decision_nll_abs_diff_max']:.6g} nats.",
                  "", f"Unsafe expired attempts totaled {e['unsafe_expired_attempts']}. "
                  f"There were {e['stale_deployments']} stale deployments, {e['integrity_errors']} integrity "
                  f"errors and {e['host_operand_interventions']} host operand interventions.",
                  "", "| Recovery probe | Exact CHECK and first verb |", "|---|---:|"])
    for name, rate in report["recovery_probes"]["by_class"].items():
        lines.append(f"| {name} | {rate:.2%} |")
    return "\n".join([*lines, "", "The frozen Route B mechanism gate still applies to further advancement.",
                      "", f"Adapter SHA-256 {report['adapter_sha256']}",
                      f"Diagnostic receipt SHA-256 {report['diag_gate_receipt_sha256']}", ""])


def _publish_report(out_dir, report, ticket):
    """Charge publication time. The settled ledger holds the authoritative final cost."""
    report.update(wall_seconds=ticket["wall_seconds"], gpu_hours=ticket["gpu_hours"],
                  prior_gpu_hours=ticket["prior_gpu_hours"])
    metadata = dict(adapter_sha256=report["adapter_sha256"])
    if report["stage"] == "canary":
        prices = c3p2_repricing(ticket["gpu_hours"], report["train_proj_gpu_h"],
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
        metadata.update(outcome=report["p2_g3"], markdown_sha256=sha256(markdown).hexdigest())
    return dict(metadata, report_sha256=_write_artifact(path, report))


def _benchmark_fit(bundle, banks, report):
    """Take eight real updates with disposable optimizer state."""
    import torch

    with training.sync_errors():
        frozen = {k: p.detach().cpu().clone() for k, p in bundle.trainable.items()}
        rng = training.rng_state(bundle.device)
        was_training = bundle.model.training
        _release_cuda_cache()
    try:
        return _timed("canary", "fit", lambda: _fit(
            bundle, banks, benchmark=True, synthetic=report["synthetic"]))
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


def _sustained_decode(bundle, sample, cap):
    """Time only. The original adapter may stop before emitting a CHECK-length prefix."""
    with training.sync_errors():
        local = sample[training.rank()::training.world_size()]
        for start in range(0, len(local), _CUBE_WIDTH):
            prompts = [r["prompt_text"] for r in local[start:start + _CUBE_WIDTH]]
            turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=cap, min_new_tokens=cap)
            if any(len(turn.actor_ids) != cap for turn in turns):
                raise ValueError("Canary did not sustain the certified decoding length")


def _canary(bundle, banks, report):
    trial, fit_seconds = _benchmark_fit(bundle, banks, report)
    with training.sync_errors():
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
    cubes, cube_seconds = _timed("canary", "free_decoding", lambda: score_c3p2_cubes_batched(
        bundle, orbit, fast_max_new_tokens=cap))
    sustained_seconds = 0.
    if any(len(r["generated_ids"]) < cap - 4 for r in cubes["predictions"]):
        _, sustained_seconds = _timed("canary", "sustained_length", lambda: _sustained_decode(
            bundle, orbit, cap - 4))
    held_out, recovery_seconds = _timed("canary", "recovery", lambda: _score_recovery(
        bundle, recovery, fast_max_new_tokens=cap))
    execution, exec_seconds = _timed("canary", "mixed_execution", lambda: _execute_shard(
        bundle, sample, worlds))
    episodes = execution["counts"]["episodes"]
    if (trial["completed_updates"] != 8 or episodes != 16 or cubes["prompts"] != 96
            or held_out["prompts"] != 16 or execution["counts"]["integrity_errors"]):
        raise ValueError("Incomplete C3-P2 runtime benchmark")
    fixed = report["setup_seconds"] + ROUTE_C_C3P2_MARGIN_SECONDS
    fit_setup = fit_seconds - trial["update_seconds"]
    grad_steps = len(_GRAD_DIAG_STEPS)
    projected_update_seconds = (grad_steps * trial["benchmark_grad_step_seconds"]
                                + (SCHEDULE["updates"] - grad_steps) * trial["benchmark_plain_step_seconds"])
    train = fixed + fit_setup + projected_update_seconds
    # Count matched width-four batches separately from the width-eight bulk.
    prompts = sum(data.DATASET_SIZES[name + "_cubes"] for name in _CUBES)
    batches = (prompts - 96) / _CUBE_WIDTH + 96 / _PARITY_WIDTH
    diag = (fixed + max(cube_seconds, sustained_seconds) * batches / (len(orbit) / _CUBE_WIDTH)
            + recovery_seconds * len(probes) / len(recovery))
    execution_time = fixed + exec_seconds * len(bank["rows"]) / episodes
    report.update(benchmark_updates=8, benchmark_episodes=episodes, benchmark_exec=execution,
                  benchmark_cube_prompts=len(orbit), benchmark_recovery_prompts=len(recovery),
                  benchmark_recovery_by_class=held_out["by_class"], benchmark_fit_seconds=fit_seconds,
                  benchmark_update_seconds=trial["update_seconds"], benchmark_cube_seconds=cube_seconds,
                  benchmark_grad_step_seconds=trial["benchmark_grad_step_seconds"],
                  benchmark_plain_step_seconds=trial["benchmark_plain_step_seconds"],
                  projected_update_seconds=projected_update_seconds,
                  benchmark_sustained_seconds=sustained_seconds, benchmark_recovery_seconds=recovery_seconds,
                  benchmark_exec_seconds=exec_seconds, settlement_margin_seconds=ROUTE_C_C3P2_MARGIN_SECONDS,
                  benchmark_prompt_sha256s=[_prompt_hash(r["prompt_text"]) for r in orbit + recovery],
                  train_proj_gpu_h=train * PROD_WORLD_SIZE / 3600,
                  diag_eval_proj_gpu_h=diag * PROD_WORLD_SIZE / 3600,
                  exec_eval_proj_gpu_h=execution_time * PROD_WORLD_SIZE / 3600)


def _checked_banks(directory):
    path = directory / _CERTIFICATE
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing C3-P2 CPU certificate")
    raw = path.read_bytes()
    cert = json.loads(raw, object_pairs_hook=_unique_object)
    if (cert["tokenizer"]["pinned"] is not True or cert["max_action_tokens"] > MAX_NEW_TOKENS
            or cert["t7_receipt_only_accuracy"] != .5 or cert["custody"]["dev_openings"] != 0
            or any(cert["preflight"][k] for k in ("prompt_overflows", "action_overflows", "conflicts"))):
        raise ValueError("Unqualified C3-P2 CPU release")
    banks = data.load_c3p2_datasets(directory, cert)
    return banks, cert, sha256(raw).hexdigest()


def _file_digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _runtime_config(cert):
    return dict(cube_batch_size=_CUBE_WIDTH, parity_batch_size=_PARITY_WIDTH, eval_batch_size=_WIDTH,
                micro_batch_size=_MICRO, effective_batch_size=SCHEDULE["batch_size"],
                grad_diag_steps=list(_GRAD_DIAG_STEPS), nll_parity_atol=_NLL_PARITY_ATOL,
                nvml_limit_bytes=ROUTE_C_C3P2_NVML_LIMIT_BYTES, max_new_tokens=MAX_NEW_TOKENS,
                fast_max_new_tokens=cert["fast_max_new_tokens"], greedy=True, rloo_updates=0)


def _check_outputs(directory, destination, stage):
    if stage in ("canary", "train") and (destination.exists() or destination.is_symlink()):
        raise FileExistsError("C3-P2 checkpoint already exists")
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError("Invalid C3-P2 checkpoint path")
    paths = [_path_for(directory, name + "_eval") for name in _DIAGNOSTICS]
    paths.append(directory / ROUTE_C_C3P2_DIAG_GATE_RECEIPT_NAME)
    if stage == "exec_eval":
        paths = []
    if stage == "canary":
        paths.append(_path_for(directory, "canary_report"))
    paths.extend(_path_for(directory, tag) for tag in ("exec_ordinary_shard", "exec_orbit_shard", "eval_report"))
    paths.append(_path_for(directory, "eval_report").with_suffix(".md"))
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("C3-P2 artifact would collide with an existing file")


def _checkpoint_stamp(destination, ticket, binding, *, verify_file=False):
    metadata = ticket["train_metadata"]
    stamp = _read_record(destination / "xpsr96_adapter.json")
    tensor_path = destination / "adapter.pt"
    if (not tensor_path.is_file() or tensor_path.is_symlink()
            or (verify_file and _file_digest(tensor_path) != metadata["checkpoint_file_sha256"])
            or metadata["stamp_sha256"] != _digest(stamp)
            or stamp["protocol"] != ROUTE_C_C3P2_PROTOCOL or stamp["arm"] != "hegel"
            or stamp["ledger_id"] != ticket["ledger_id"] or stamp["stage"] != "train"
            or stamp["completed_updates"] != 256 or stamp["rows_seen"] != 8192
            or stamp["schedule"] != SCHEDULE or stamp["adapter_sha256"] != metadata["adapter_sha256"]
            or any(stamp.get(k) != v for k, v in binding.items())):
        raise ValueError("C3-P2 checkpoint does not match the settled training event")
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
            raise ValueError("Invalid C3-P2 checkpoint metadata, digest or tensor layout")
    nt._restore_adapter(bundle, stamp, weights, synthetic=stamp["synthetic"])
    return stamp["adapter_sha256"]


@contextmanager
def _budget(ledger, stage, prior, sources, preflight):
    """All workers see launch and settlement errors, only rank zero writes."""
    with ExitStack() as stack:
        writer = None
        with training.sync_errors():
            if training.rank() == 0:
                writer = stack.enter_context(ledger.stage(
                    stage, prior_gpu_hours=prior, preflight=preflight, **sources))
        ticket = training.gather(writer)[0]
        if writer is not None:
            ticket = writer
        token = nt._DEADLINE.set(ticket["deadline"])
        try:
            with training.sync_errors():
                nt.check_deadline()
            yield ticket
            with training.sync_errors():
                nt.check_deadline()
        finally:
            nt._DEADLINE.reset(token)
        with training.sync_errors():
            stack.close()


def run_c3p2_stage(stage, *, out_dir, datasets_dir, parent_ledger, source_adapter, model=None,
                   prior_gpu_hours=0., bundle=None, synthetic=False):
    """Run a single four-rank stage. Only CPU rehearsals can inject a model."""
    with training.sync_errors():
        if stage not in _STAGES or training.world_size() != PROD_WORLD_SIZE:
            raise ValueError("Expected a C3-P2 stage on four ranks")
        if synthetic:
            if bundle is None or bundle.device.type != "cpu":
                raise ValueError("Synthetic C3-P2 rehearsal requires a CPU model")
        elif (bundle is not None or model is None or training.device().type != "cuda"
              or nt.G0_VRAM_LIMIT != ROUTE_C_C3P2_NVML_LIMIT_BYTES):
            raise ValueError("C3-P2 requires four CUDA ranks and the locked model and NVML limit")
        out_dir, datasets_dir = _path(out_dir), _path(datasets_dir)
        parent_ledger, source_adapter = _path(parent_ledger), _path(source_adapter)
        if source_adapter.is_dir():
            source_adapter /= "adapter.pt"
        destination = out_dir / "models" / "hegel_c3p2"
        _check_outputs(out_dir, destination, stage)
        if (source_adapter.name != "adapter.pt" or not source_adapter.is_file() or source_adapter.is_symlink()
                or source_adapter.parent.is_symlink() or destination.resolve() == source_adapter.resolve().parent):
            raise ValueError("Expected an independent read-only Route B source")
        _, sources = _source_event(parent_ledger, synthetic)
        banks, cert, digest = _checked_banks(datasets_dir)
        release = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / _CERTIFICATE
        if not synthetic and release.exists() and _file_digest(release) != digest:
            raise ValueError("Dataset release differs from the published C3-P2 CPU certificate")
        sources.update(cpu_certificate_sha256=digest,
                       implementation_files_sha256=cert["implementation_files_sha256"])
        binding = dict(sources, synthetic=synthetic, runtime_config=_runtime_config(cert),
                       dataset_sha256s={name: b["dataset_sha256"] for name, b in banks.items()},
                       fast_max_new_tokens=cert["fast_max_new_tokens"], max_new_tokens=MAX_NEW_TOKENS)
        campaign = (stage, binding, prior_gpu_hours)
        ledger = RouteCC3P2Ledger(out_dir / ROUTE_C_C3P2_LEDGER_NAME, synthetic=synthetic)
    if any(item != campaign for item in training.gather(campaign)):
        raise ValueError("Ranks disagree on the C3-P2 campaign")

    def preflight(ticket):
        _check_outputs(out_dir, destination, stage)
        if stage in ("diag_eval", "exec_eval"):
            _checkpoint_stamp(destination, ticket, binding, verify_file=True)
        if stage == "exec_eval":
            _read_diagnostics(out_dir, ticket, binding)

    with _budget(ledger, stage, prior_gpu_hours, sources, preflight) as ticket:
        report = dict(binding, stage=stage, protocol=ROUTE_C_C3P2_PROTOCOL, arm="hegel",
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
                _canary(bundle, banks, report)
            elif stage == "train":
                report.update(_fit(bundle, banks, synthetic=synthetic))
            elif stage == "diag_eval":
                _diagnostics(bundle, banks, out_dir, report)
            else:
                _execution(bundle, banks, out_dir, report, ticket, binding)
            with training.sync_errors():
                nt.check_deadline()
                if training.weights_sha256(bundle.trainable) != report["adapter_sha256"]:
                    raise ValueError("Unexpected live C3-P2 adapter digest")
        report.update(hardware)
        metadata = dict(adapter_sha256=report["adapter_sha256"])
        if stage == "train":
            _save_continuation(bundle, destination, report)
            with training.sync_errors():
                if training.rank() == 0:
                    ticket["metadata"] = dict(metadata, stamp_sha256=_digest(report),
                                              checkpoint_file_sha256=_file_digest(destination / "adapter.pt"))
        elif stage == "diag_eval":
            ticket["metadata"] = dict(metadata, p2_g1_passed=report["p2_g1_passed"],
                                      diag_gate_receipt_sha256=report["diag_gate_receipt_sha256"])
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
        sub = commands.add_parser(stage.replace("_", "-") + "-c3p2", allow_abbrev=False)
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
        cert = data.certify_route_c_c3p2_cpu(args["model"], out_path=path, datasets_dir=directory)
        if directory is not None and path.resolve() != (directory / _CERTIFICATE).resolve():
            training.write_json(directory / _CERTIFICATE, cert)
        print(json.dumps(cert, sort_keys=True))
        return int(not cert["passed"])
    stage = command.removesuffix("-c3p2").replace("-", "_")
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        report = run_c3p2_stage(stage, **args)
        with training.sync_errors():
            if training.rank() == 0:
                keys = ("stage", "adapter_sha256", "gpu_hours", "repricing_passed", "p2_g1_passed", "p2_g3")
                print(json.dumps({k: report[k] for k in keys if k in report}, sort_keys=True))
    return int(stage == "canary" and not report["repricing_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
