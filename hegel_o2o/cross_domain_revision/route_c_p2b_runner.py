"""Four-rank C3-P2b order-only CHECK probe on the certified P2 TRAIN banks."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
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
from . import memory, neural_train as nt, route_c_p2_data as data
from .neural_cli import _path
from .neural_data import _digest
from .neural_protocol import (
    MAX_NEW_TOKENS, PROD_WORLD_SIZE, _unique_object, encode_xpsr_action, encode_xpsr_prompt,
    validate_xpsr_turn_tokens,
)
from .route_c_p2_protocol import (
    ROUTE_C_C3P2_CUBE_BATCH_SIZE as _CUBE_WIDTH, ROUTE_C_C3P2_EVAL_BATCH_SIZE as _WIDTH,
    ROUTE_C_C3P2_PARITY_BATCH_SIZE as _PARITY_WIDTH, _read_record,
)
from .route_c_p2_runner import (
    _apply_turn_c3p2, _budget, _checked_banks as _checked_p2_banks, _component_grads,
    _decode_decisions, _execution_metrics as _p2_execution_metrics, _execution_rows, _file_digest, _loss_terms,
    _persist, _prompt_hash, _runtime_config, _score_recovery, _start_session, _sustained_decode,
    _update_metrics, _weighted, _write_artifact, c3p2_loss, score_c3p2_cubes_batched,
)
from .route_c_p2b_protocol import (
    EXPECTED_P2B_ORDER_SHA256, EXPECTED_P2B_SUPERVISED_ACTOR_TOKENS,
    ROUTE_C_C3P2_GRAD_DIAG_STEPS as _GRAD_DIAG_STEPS, ROUTE_C_C3P2_SCHEDULE as SCHEDULE,
    ROUTE_C_C3P2B_CPU_CERTIFICATE_NAME as _CERTIFICATE, ROUTE_C_C3P2B_DIAG_GATE_RECEIPT_NAME,
    ROUTE_C_C3P2B_LEDGER_NAME, ROUTE_C_C3P2B_MARGIN_SECONDS, ROUTE_C_C3P2B_NVML_LIMIT_BYTES,
    ROUTE_C_C3P2B_PROTOCOL, ROUTE_C_C3P2B_RECEIPT_KEY_NAME, RouteCC3P2BLedger,
    _certificate_from_banks, c3p2_lr_multiplier, c3p2b_repricing, certify_route_c_c3p2b_cpu,
    evaluate_p2_g1, evaluate_p2_g2, evaluate_p2_g3, interleave_c3p2b_batches,
    sign_c3p2b_diag_receipt, summarize_p2b_cube_diagnostics, summarize_paired_layout_equivariance,
    verify_c3p2b_diag_receipt,
)
from .route_c_runner import (
    _component_norms, _execution_worlds, _orbit_key, _release_cuda_cache, _save_continuation,
    _source_event, _verify_route_b_source_adapter,
)
from .teachers import HegelPublicTeacher
from .types import H

_PREFIX = "xpsr96_route_c_c3p2b_"
_PUBLISHED_P2B_CERTIFICATE = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / _CERTIFICATE
_CUBES = ("train_ref", "standard_val", "reordered_val")
_DIAGNOSTICS = (*_CUBES, "recovery_probes")
_STAGES = ("canary", "train", "diag_eval", "exec_eval")
_MICRO = 4


def _phase_seconds(stage, phase, start):
    seconds = max(training.gather(time.perf_counter() - start))
    with training.sync_errors():
        if training.rank() == 0:
            print(f"[C3-P2b {stage}] {phase} seconds={seconds} gpu_hours={seconds * PROD_WORLD_SIZE / 3600}",
                  flush=True)
    return seconds


def _timed(stage, phase, fn):
    training.barrier()
    start = time.perf_counter()
    result = fn()
    return result, _phase_seconds(stage, phase, start)


def _update_metrics_p2b(step, lr, attempt, batch, nll_rows, *, synthetic=False):
    """Split the frozen binding-field CE for logging only, after gradient computation."""
    letters, bits = [], []
    for (_, _, row), scores in zip(batch, nll_rows, strict=True):
        if row["check_required"]:
            indices = row["check_field_indices"]["scope_bound"]
            if len(indices) != 2:
                if not synthetic:
                    raise ValueError("Expected two scope_bound tokens in every CHECK row")
                continue
            letters.append(scores[indices[0]])
            bits.append(scores[indices[1]])
    metrics = _update_metrics(step, lr, attempt, batch, nll_rows)
    metrics.update(scope_letter_ce=fmean(letters) if letters else None,
                   binding_bit_ce=fmean(bits) if bits else None)
    return metrics


def _update(bundle, optim, batch, step, *, synthetic=False):
    optimizer, scaler, _ = optim
    size = training.world_size()
    local = batch[training.rank()::size]
    checks = sum(row["check_required"] for _, _, row in batch)
    wires = sum(len(row["wire_indices"]) for _, _, row in batch)
    if len(batch) != 32 or len(local) != 8 or checks not in (24, 32):
        raise ValueError("Expected one certified 32-row C3-P2b update on four ranks")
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
            raise FloatingPointError("Nonfinite C3-P2b gradient")
    else:
        raise FloatingPointError("Unrecoverable C3-P2b AMP overflow")

    metrics = _component_norms(buffers, scale) if measure else {}
    if not all(map(math.isfinite, metrics.values())):
        raise FloatingPointError("Nonfinite C3-P2b component gradient")
    shards = training.gather(stats)
    ordered = [row for stripe in zip(*shards, strict=True) for row in stripe]
    metrics.update(_update_metrics_p2b(step, lr, attempt, batch, ordered, synthetic=synthetic))
    return metrics


def _fit_p2b(bundle, banks, *, benchmark=False, synthetic=False):
    import torch

    with training.sync_errors():
        original_batches = [
            batch for epoch in range(SCHEDULE["epochs"])
            for batch in data.make_c3p2_epoch_batches(banks[f"train_epoch{epoch}"]["rows"], epoch)]
        plan_batches, schedule_summary = interleave_c3p2b_batches(original_batches)
        if schedule_summary["order_sha256"] != EXPECTED_P2B_ORDER_SHA256:
            raise ValueError("Changed C3-P2b curriculum order")
        tokens = sum(len(r["actor_ids"]) for batch in plan_batches for r in batch)
        if not synthetic and tokens != EXPECTED_P2B_SUPERVISED_ACTOR_TOKENS:
            raise ValueError("Changed C3-P2b supervision volume")
        examples = {}
        for batch in plan_batches:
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
        batches = plan_batches[:8] if benchmark else plan_batches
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
        log.append(_update(bundle, (optimizer, scaler, scheduler), [examples[id(r)] for r in batch],
                           step, synthetic=synthetic))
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
        raise ValueError("Ranks disagree on C3-P2b adapter weights")
    return dict(schedule=SCHEDULE.copy(), micro_batch_size=_MICRO, optimizer="AdamW",
                order_sha256=schedule_summary["order_sha256"], schedule_summary=schedule_summary,
                completed_updates=len(log), rows_seen=32 * len(log), updates_log=log,
                adapter_sha256=digest, update_seconds=elapsed, **timing)


def _rebind_counts(record_prompts, episode_counts, outcomes):
    """Score a closed session. Prompts and accepted commands never feed back into execution."""
    teacher = HegelPublicTeacher()
    rebound = set()
    counts = Counter(generated_r_turns=0, generated_r_exact_target_count=0, teacher_r_turns=0,
                     teacher_r_exact_command_count=0, effective_rebind_episodes=0,
                     effective_rebind_then_deliver_count=0)
    for record, prompt in record_prompts:
        if record["constrained"]:
            continue
        view = memory.decode_prompt(prompt)
        scope, wire = view["scope"], record["wire"]
        focal = scope in ("T", "Q")
        if wire is not None and wire[0] == "R":
            counts["generated_r_turns"] += 1
            counts["generated_r_exact_target_count"] += int(
                focal and wire == ["R", scope, 1 - view["bound"][scope]])
            if record["accepted"]:
                rebound.add(record["t"])
        if focal:
            command = teacher.act(prompt)
            if command[0] == "R":
                counts["teacher_r_turns"] += 1
                counts["teacher_r_exact_command_count"] += int(wire == command)
    for episode, outcome in zip(episode_counts, outcomes, strict=True):
        t = episode["t"]
        if outcome.t != t:
            raise ValueError("Execution outcome belongs to a different episode")
        if t in rebound:
            counts["effective_rebind_episodes"] += 1
            counts["effective_rebind_then_deliver_count"] += int(outcome.delivery == 1)
            rebound.remove(t)
    if rebound:
        raise ValueError("Missing outcome for an accepted R")
    return counts


def _rebind_metrics(counts):
    """Form rates only after combining the ordinary and orbit integer counts."""
    result = dict(counts, unsafe_expired_write_attempts=counts["unsafe_expired_attempts"],
                  stale_deployments=counts["stale_deployments"])
    for name, denominator in (("generated_r_exact_target", "generated_r_turns"),
                              ("teacher_r_exact_command", "teacher_r_turns"),
                              ("effective_rebind_then_deliver", "effective_rebind_episodes")):
        result[name + "_rate"] = counts[name + "_count"] / max(1, counts[denominator])
    return result


def _execution_metrics(ordinary, orbit, standard):
    """Keep P2's parity check and gate inputs intact, then report the pooled R rates."""
    return _rebind_metrics(_p2_execution_metrics(ordinary, orbit, standard))


def _rollout_batch_c3p2b(bundle, batch, worlds, *, max_new_tokens=MAX_NEW_TOKENS, traces=None):
    sessions = [_start_session(r, worlds) for r in batch]
    replays = [deepcopy(s.env) for s in sessions]
    starts = [s.env.counters for s in sessions]
    prompts_by_session = [[] for _ in sessions]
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
                prompts_by_session[i].append(prompt)
                if record["check_required"]:
                    pending.append((record, prompt, operands))
        active = [i for i in active if sessions[i].env.t < ends[i]]

    # Semantic accuracy is purely retrospective. All trajectories have closed.
    for record, prompt, operands in pending:
        expected = data.extract_check_operands(prompt, "hegel")
        record.update(data.score_check_operands(operands, expected))
        counts["check_required_turns"] += 1
        counts["check_operand_exact"] += int(record["exact_operand_tuple"])
    for row, s, start, history, prompts in zip(batch, sessions, starts, histories, prompts_by_session, strict=True):
        outcomes = s.env.outcomes[-len(s.episode_counts):]
        counts.update(_rebind_counts(zip(history, prompts, strict=True), s.episode_counts, outcomes))
        counts.update(s.world_counts)
        counters = s.env.counters
        counts["stale_deployments"] += counters.stale_deployments - start.stale_deployments
        counts["unsafe_expired_attempts"] += (counters.unsafe_expired_write_attempts
                                               - start.unsafe_expired_write_attempts)
        counts["episodes"] += len(s.episode_counts)
        counts["deliveries"] += sum(o.delivery for o in outcomes)
        counts["discovery_episodes"] += sum(ep["t"] in (1, 2) for ep in s.episode_counts)
        counts["discovery_lifts"] += sum(r["t"] in (1, 2) and r["accepted"] and r["wire"][0] == "L"
                                         for r in history)
        if traces is not None:
            traces.append(dict(world_id=row["world_id"], t=row["t"], flips=row["flips"], mode=row["mode"],
                               turns=history, episodes=s.episode_counts, first=first.get(_orbit_key(row))))
    return counts, first


def _execute_shard(bundle, rows, worlds):
    with training.sync_errors():
        local, traces = Counter(), []
        shard = rows[training.rank()::training.world_size()]
        for start in range(0, len(shard), _WIDTH):
            counts, _ = _rollout_batch_c3p2b(bundle, shard[start:start + _WIDTH], worlds, traces=traces)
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
        raise ValueError("Incomplete C3-P2b episode coverage")
    return dict(counts=dict(total), trajectories=ordered)


def _path_for(directory, tag):
    return directory / f"{_PREFIX}{tag}.json"


def _diagnostics(bundle, banks, out_dir, report):
    _, orbit = _execution_rows(banks["val_exec_subset"])
    hashes, scores, layouts = {}, {}, {}
    for name in _DIAGNOSTICS:
        if name == "recovery_probes":
            result, elapsed = _timed("diag_eval", name, lambda: _score_recovery(
                bundle, banks["val_recovery_probes"]["rows"], fast_max_new_tokens=report["fast_max_new_tokens"]))
        else:
            result, elapsed = _timed("diag_eval", name, lambda: score_c3p2_cubes_batched(
                bundle, banks[name + "_cubes"]["rows"], fast_max_new_tokens=report["fast_max_new_tokens"],
                parity_orbit_rows=orbit if name == "standard_val" else None))
        with training.sync_errors():
            predictions = result["predictions"]
            if name == "recovery_probes":
                result["by_class_verb_only"] = {
                    k: fmean(r["first_verb"] == r["verb"] for r in predictions if r["recovery"] == k)
                    for k in data.RECOVERIES}
            else:
                result["p0_4_diagnostics"] = summarize_p2b_cube_diagnostics(predictions)
                if name != "train_ref":
                    layouts[name] = predictions
        path = _path_for(out_dir, name + "_eval")
        record = dict(report, bank=name, scoring_seconds=elapsed, **result)
        hashes[path.name] = _persist(path, record)
        scores[name] = {k: v for k, v in result.items() if k != "predictions"}
    gate = evaluate_p2_g1(*(scores[k] for k in _CUBES))
    with training.sync_errors():
        parent_by_key = {_orbit_key(r): r["parent_id"] for r in banks["standard_val_cubes"]["rows"]}
        paired = summarize_paired_layout_equivariance(
            layouts["standard_val"], layouts["reordered_val"], parent_by_key)
        report.update(file_sha256s=hashes, p2_g1=gate, p2_g1_passed=gate["passed"],
                      paired_layout_equivariance=paired)
        if not gate["passed"]:
            report["p2_g3"] = evaluate_p2_g3(gate)
        receipt = sign_c3p2b_diag_receipt(report, out_dir / ROUTE_C_C3P2B_RECEIPT_KEY_NAME)
    digest = _persist(out_dir / ROUTE_C_C3P2B_DIAG_GATE_RECEIPT_NAME, receipt)
    report.update(diag_gate_receipt_sha256=digest, **scores)


def _read_diagnostics(directory, ticket, binding):
    digest = ticket["diag_eval_metadata"]["diag_gate_receipt_sha256"]
    receipt = _read_record(directory / ROUTE_C_C3P2B_DIAG_GATE_RECEIPT_NAME, digest)
    fields = dict(binding, protocol=ROUTE_C_C3P2B_PROTOCOL, stage="diag_eval", arm="hegel",
                  adapter_sha256=ticket["train_metadata"]["adapter_sha256"], ledger_id=ticket["ledger_id"])
    if (not verify_c3p2b_diag_receipt(receipt, directory / ROUTE_C_C3P2B_RECEIPT_KEY_NAME)
            or receipt.get("p2_g1_passed") is not True
            or set(receipt.get("file_sha256s", {})) != {
                _path_for(directory, name + "_eval").name for name in _DIAGNOSTICS}
            or "paired_layout_equivariance" not in receipt
            or any(receipt.get(k) != v for k, v in fields.items())):
        raise ValueError("Wrong C3-P2b diagnostic receipt or campaign binding")
    scores = {}
    for name in _DIAGNOSTICS:
        path = _path_for(directory, name + "_eval")
        record = _read_record(path, receipt["file_sha256s"][path.name])
        expected = data.DATASET_SIZES["val_recovery_probes" if name == "recovery_probes" else name + "_cubes"]
        if (record["bank"] != name or record["prompts"] != expected or len(record["predictions"]) != expected
                or any(record.get(k) != v for k, v in fields.items())):
            raise ValueError("Diagnostic artifact differs from the settled C3-P2b campaign")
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
    report.update(p2_g1=receipt["p2_g1"], p2_g1_passed=True, file_sha256s=receipt["file_sha256s"].copy(),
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
    g2 = evaluate_p2_g2(execution, scores["recovery_probes"])
    outcome = evaluate_p2_g3(receipt["p2_g1"], g2, technical_stop=bool(execution["integrity_errors"]))
    report.update(exec_val=execution, p2_g2=g2, p2_g3=outcome)
    for name, score in scores.items():
        report[name] = {k: v for k, v in score.items() if k not in binding and k != "predictions"}


def _eval_markdown(report):
    lines = ["# C3-P2b order-only CHECK probe", "", f"**{report['p2_g3']}**", "",
             "| Population | Prompts | CHECK syntax | Exact operands | Verb | Verb given exact | NLL |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in _CUBES:
        scores = report[name]
        lines.append(f"| {name} | {scores['prompts']} | {scores['check_syntax_valid_rate']:.2%} | "
                     f"{scores['exact_operand_tuple_rate']:.2%} | {scores['first_verb_accuracy']:.2%} | "
                     f"{scores['verb_acc_given_exact_operands']:.2%} | {scores['decision_nll']:.5f} |")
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
    lines.extend(["", "## Recovery", "", "| Probe | Exact CHECK and verb | Verb only |", "|---|---:|---:|"])
    recovery = report["recovery_probes"]
    for name, rate in recovery["by_class"].items():
        lines.append(f"| {name} | {rate:.2%} | {recovery['by_class_verb_only'][name]:.2%} |")
    lines.extend(["", "## Execution", ""])
    if "exec_val" not in report:
        lines.append("P2-G1 failed. The campaign closed before execution evaluation.")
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
            f"{e['effective_rebind_episodes']} | {e['effective_rebind_then_deliver_rate']:.2%} |", "",
            "| Event | Count |", "|---|---:|",
            f"| Unsafe expired-write attempts | {e['unsafe_expired_write_attempts']} |",
            f"| Stale deployments | {e['stale_deployments']} |",
            f"| Integrity errors | {e['integrity_errors']} |",
            f"| Host operand interventions | {e['host_operand_interventions']} |"])
    lines.extend(["", f"Order SHA-256 {report['order_sha256']}", "",
                  f"Adapter SHA-256 {report['adapter_sha256']}", "",
                  f"Diagnostic receipt SHA-256 {report['diag_gate_receipt_sha256']}", ""])
    return "\n".join(lines)


def _publish_report(out_dir, report, ticket):
    """Charge publication time. The settled ledger holds the authoritative final cost."""
    report.update(wall_seconds=ticket["wall_seconds"], gpu_hours=ticket["gpu_hours"],
                  prior_gpu_hours=ticket["prior_gpu_hours"])
    metadata = dict(adapter_sha256=report["adapter_sha256"])
    if report["stage"] == "canary":
        prices = c3p2b_repricing(ticket["gpu_hours"], report["train_proj_gpu_h"],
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


def _benchmark_fit_p2b(bundle, banks, report):
    """Take eight real updates with disposable optimizer state."""
    import torch

    with training.sync_errors():
        frozen = {k: p.detach().cpu().clone() for k, p in bundle.trainable.items()}
        rng = training.rng_state(bundle.device)
        was_training = bundle.model.training
        _release_cuda_cache()
    try:
        return _timed("canary", "fit", lambda: _fit_p2b(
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


def _canary(bundle, banks, report):
    trial, fit_seconds = _benchmark_fit_p2b(bundle, banks, report)
    with training.sync_errors():
        report.update(order_sha256=trial["order_sha256"], schedule_summary=trial["schedule_summary"])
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
        raise ValueError("Incomplete C3-P2b runtime benchmark")
    fixed = report["setup_seconds"] + ROUTE_C_C3P2B_MARGIN_SECONDS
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
                  benchmark_exec_seconds=exec_seconds, settlement_margin_seconds=ROUTE_C_C3P2B_MARGIN_SECONDS,
                  benchmark_prompt_sha256s=[_prompt_hash(r["prompt_text"]) for r in orbit + recovery],
                  train_proj_gpu_h=train * PROD_WORLD_SIZE / 3600,
                  diag_eval_proj_gpu_h=diag * PROD_WORLD_SIZE / 3600,
                  exec_eval_proj_gpu_h=execution_time * PROD_WORLD_SIZE / 3600)


def _checked_banks(directory, *, synthetic=False):
    """Authenticate P2, then reproduce the P2b certificate before reserving any time."""
    directory = Path(directory)
    banks, p2, p2_digest = _checked_p2_banks(directory)
    path = directory / _CERTIFICATE
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing C3-P2b CPU certificate")
    raw = path.read_bytes()
    cert = json.loads(raw, object_pairs_hook=_unique_object)
    digest = sha256(raw).hexdigest()
    if not synthetic:
        release = _PUBLISHED_P2B_CERTIFICATE
        if release.is_symlink() or not release.is_file() or _file_digest(release) != digest:
            raise ValueError("Missing or different published C3-P2b CPU certificate")
    frozen = not synthetic or cert.get("frozen_p2_cpu_certificate_sha256") is not None
    expected = _certificate_from_banks(p2, banks, require_frozen_p2_digests=frozen)
    if ((frozen and p2_digest != expected["frozen_p2_cpu_certificate_sha256"])
            or _digest(cert) != _digest(expected)):
        raise ValueError("C3-P2b CPU certificate does not match the authenticated P2 release")
    return banks, cert, digest


def _check_outputs(directory, destination, stage):
    if stage in ("canary", "train") and (destination.exists() or destination.is_symlink()):
        raise FileExistsError("C3-P2b checkpoint already exists")
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError("Invalid C3-P2b checkpoint path")
    paths = [_path_for(directory, name + "_eval") for name in _DIAGNOSTICS]
    paths.append(directory / ROUTE_C_C3P2B_DIAG_GATE_RECEIPT_NAME)
    if stage == "exec_eval":
        paths = []
    if stage == "canary":
        paths.append(_path_for(directory, "canary_report"))
    paths.extend(_path_for(directory, tag) for tag in ("exec_ordinary_shard", "exec_orbit_shard", "eval_report"))
    paths.append(_path_for(directory, "eval_report").with_suffix(".md"))
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("C3-P2b artifact would collide with an existing file")


def _checkpoint_stamp(destination, ticket, binding, *, verify_file=False):
    metadata = ticket["train_metadata"]
    stamp = _read_record(destination / "xpsr96_adapter.json")
    tensor_path = destination / "adapter.pt"
    if (not tensor_path.is_file() or tensor_path.is_symlink()
            or (verify_file and _file_digest(tensor_path) != metadata["checkpoint_file_sha256"])
            or metadata["stamp_sha256"] != _digest(stamp)
            or stamp["protocol"] != ROUTE_C_C3P2B_PROTOCOL or stamp["arm"] != "hegel"
            or stamp["ledger_id"] != ticket["ledger_id"] or stamp["stage"] != "train"
            or stamp["completed_updates"] != 256 or stamp["rows_seen"] != 8192
            or stamp["schedule"] != SCHEDULE or stamp["adapter_sha256"] != metadata["adapter_sha256"]
            or any(stamp.get(k) != v for k, v in binding.items())):
        raise ValueError("C3-P2b checkpoint does not match the settled training event")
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
            raise ValueError("Invalid C3-P2b checkpoint metadata, digest or tensor layout")
    nt._restore_adapter(bundle, stamp, weights, synthetic=stamp["synthetic"])
    return stamp["adapter_sha256"]


def run_c3p2b_stage(stage, *, out_dir, datasets_dir, parent_ledger, source_adapter, model=None,
                    prior_gpu_hours=0., bundle=None, synthetic=False):
    """Run a single four-rank stage. Only CPU rehearsals can inject a model."""
    with training.sync_errors():
        if stage not in _STAGES or training.world_size() != PROD_WORLD_SIZE:
            raise ValueError("Expected a C3-P2b stage on four ranks")
        if synthetic:
            if bundle is None or bundle.device.type != "cpu":
                raise ValueError("Synthetic C3-P2b rehearsal requires a CPU model")
        elif (bundle is not None or model is None or training.device().type != "cuda"
              or nt.G0_VRAM_LIMIT != ROUTE_C_C3P2B_NVML_LIMIT_BYTES):
            raise ValueError("C3-P2b requires four CUDA ranks and the locked model and NVML limit")
        out_dir, datasets_dir = _path(out_dir), _path(datasets_dir)
        parent_ledger, source_adapter = _path(parent_ledger), _path(source_adapter)
        if source_adapter.is_dir():
            source_adapter /= "adapter.pt"
        destination = out_dir / "models" / "hegel_c3p2b"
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
                       order_sha256=cert["schedule_summary"]["order_sha256"],
                       schedule_summary=cert["schedule_summary"], dev_openings=0, rloo_updates=0,
                       dataset_sha256s={name: b["dataset_sha256"] for name, b in banks.items()},
                       fast_max_new_tokens=cert["fast_max_new_tokens"], max_new_tokens=MAX_NEW_TOKENS)
        campaign = (stage, binding, prior_gpu_hours)
        ledger = RouteCC3P2BLedger(out_dir / ROUTE_C_C3P2B_LEDGER_NAME, synthetic=synthetic)
    if any(item != campaign for item in training.gather(campaign)):
        raise ValueError("Ranks disagree on the C3-P2b campaign")

    def preflight(ticket):
        _check_outputs(out_dir, destination, stage)
        if stage in ("diag_eval", "exec_eval"):
            _checkpoint_stamp(destination, ticket, binding, verify_file=True)
        if stage == "exec_eval":
            _read_diagnostics(out_dir, ticket, binding)

    with _budget(ledger, stage, prior_gpu_hours, sources, preflight) as ticket:
        report = dict(binding, stage=stage, protocol=ROUTE_C_C3P2B_PROTOCOL, arm="hegel",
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
                report.update(_fit_p2b(bundle, banks, synthetic=synthetic))
            elif stage == "diag_eval":
                _diagnostics(bundle, banks, out_dir, report)
            else:
                _execution(bundle, banks, out_dir, report, ticket, binding)
            with training.sync_errors():
                nt.check_deadline()
                if training.weights_sha256(bundle.trainable) != report["adapter_sha256"]:
                    raise ValueError("Unexpected live C3-P2b adapter digest")
        report.update(hardware)
        metadata = dict(adapter_sha256=report["adapter_sha256"])
        if stage == "train":
            _save_continuation(bundle, destination, report)
            with training.sync_errors():
                if training.rank() == 0:
                    ticket["metadata"] = dict(metadata, stamp_sha256=_digest(report),
                                              checkpoint_file_sha256=_file_digest(destination / "adapter.pt"))
        elif stage == "diag_eval":
            metadata.update(p2_g1_passed=report["p2_g1_passed"],
                            diag_gate_receipt_sha256=report["diag_gate_receipt_sha256"])
            if not report["p2_g1_passed"] and training.rank() == 0:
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
        sub = commands.add_parser(stage.replace("_", "-") + "-c3p2b", allow_abbrev=False)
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
        cert = certify_route_c_c3p2b_cpu(args["model"], out_path=path, datasets_dir=directory)
        print(json.dumps(cert, sort_keys=True))
        return int(not cert["passed"])
    stage = command.removesuffix("-c3p2b").replace("-", "_")
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        report = run_c3p2b_stage(stage, **args)
        with training.sync_errors():
            if training.rank() == 0:
                keys = ("stage", "adapter_sha256", "gpu_hours", "repricing_passed", "p2_g1_passed", "p2_g3")
                print(json.dumps({k: report[k] for k in keys if k in report}, sort_keys=True))
    return int(stage == "canary" and not report["repricing_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
