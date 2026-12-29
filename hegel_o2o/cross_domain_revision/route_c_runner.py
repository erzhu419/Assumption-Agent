"""TRAIN-only frozen diagnostics, single Hegel continuation and C3-P1 falsification."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
from statistics import fmean
from tempfile import TemporaryDirectory
import time

from .. import _g1_training as training
from ..g2a_v3.neural_protocol import LOCKED_G0_DIGESTS
from . import neural_train as nt, route_b_protocol, route_b_runner, route_c_data as data
from .neural_cli import _path
from .neural_data import _digest
from .neural_protocol import (
    MAX_NEW_TOKENS, PROD_WORLD_SIZE, XpsrNeuralSession, _unique_object, encode_xpsr_action,
    encode_xpsr_prompt, parse_neural_action, valid_sha256, validate_xpsr_turn_tokens,
)
from .neutral_env import NeutralRevisionEnv
from .route_b_data import world_specs_sha256
from .route_c_protocol import (
    ROUTE_C_C3P1_CHILD_LEDGER_NAME, ROUTE_C_C3P1_CUBE_BATCH_SIZE, ROUTE_C_C3P1_GRAD_DIAG_STEPS,
    ROUTE_C_C3P1_LEDGER_NAME, ROUTE_C_C3P1_MARGIN_SECONDS, ROUTE_C_C3P1_PROTOCOL,
    ROUTE_C_C3P1_NLL_PARITY_ATOL, ROUTE_C_C3P1_PARITY_BATCH_SIZE, ROUTE_C_C3P1_SCHEDULE as SCHEDULE,
    RouteCC3P1ChildLedger, RouteCC3P1Ledger, build_c3p1_child_authorization, c3p1_lr_multiplier,
    c3p1_repricing, evaluate_c3p1_probe_gate, validate_c3p1_child_authorization,
)
from .types import COSTS, H, LAMBDA_C

SOURCE_ADAPTER_SHA256 = "4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8"
SOURCE_PARENT_LEDGER_SHA256 = "904e2b5ae9b4637bc74b51eca494704d03964c2f31640b986f5b04849e4e382a"
CPU_CERTIFICATE_SHA256 = "67e50779262fa1b6bb53d54506519c2cfe6a0cd9c03c15800b724a7f2e74bbc7"
_CERTIFICATE = "xpsr96_route_c_c3p1_cpu_certificate.json"
_SIDECAR = "xpsr96_adapter.json"
_CUBES = ("train_ref", "standard_val", "reordered_val")
_VERBS = "WROLSA"
_WIDTH = 4
_CUBE_WIDTH = ROUTE_C_C3P1_CUBE_BATCH_SIZE
_PARITY_WIDTH = ROUTE_C_C3P1_PARITY_BATCH_SIZE
_GRAD_DIAG_STEPS = frozenset(ROUTE_C_C3P1_GRAD_DIAG_STEPS)
_NLL_PARITY_ATOL = ROUTE_C_C3P1_NLL_PARITY_ATOL
_VAL_SPLIT = "xpsr_train_c3p1_val"


def _release_cuda_cache():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _source_event(parent_ledger, synthetic):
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
    events = [e for e in parent["events"] if e["stage"] == "sft" and e["arm"] == "hegel"]
    if (parent.get("protocol") != route_b_protocol.ROUTE_B_PROTOCOL or len(events) != 1
            or not parent.get("ledger_id") or events[0]["ledger_id"] != parent["ledger_id"]
            or events[0]["status"] != "completed" or events[0]["world_size"] != PROD_WORLD_SIZE):
        raise ValueError("Missing completed Route B Hegel SFT")
    adapter = events[0]["metadata"]["adapter_sha256"]
    if not valid_sha256(adapter) or (not synthetic and adapter != SOURCE_ADAPTER_SHA256):
        raise ValueError("Unrecognized Hegel source adapter")
    return events[0], dict(source_adapter_sha256=adapter, source_parent_ledger_sha256=digest)


def _verify_route_b_source_adapter(bundle, source_adapter, parent_ledger, *, synthetic=False):
    """Only the verified in-memory tensors are ever copied into the live model."""
    with training.sync_errors():
        event, binding = _source_event(parent_ledger, synthetic)
        if not synthetic and bundle.digests != LOCKED_G0_DIGESTS:
            raise ValueError("Wrong Qwen3 snapshot or tokenizer")
    stamp, weights = route_b_runner._read_adapter(bundle, source_adapter, "hegel", synthetic=synthetic)
    with training.sync_errors():
        if (stamp.get("ledger_id") != event["ledger_id"]
                or stamp["adapter_sha256"] != binding["source_adapter_sha256"]
                or (not synthetic and route_b_protocol.sft_metadata(stamp) != event["metadata"])):
            raise ValueError("Route B adapter does not match completed SFT")
    nt._restore_adapter(bundle, stamp, weights, synthetic=synthetic)
    return binding


def _checked_banks(directory):
    raw = (directory / _CERTIFICATE).read_bytes()
    cert = json.loads(raw, object_pairs_hook=_unique_object)
    # A replacement dataset plus a self-consistent replacement manifest must
    # not be able to change the population at the first reservation.
    digest = sha256(raw).hexdigest()
    if digest != CPU_CERTIFICATE_SHA256 or cert.get("passed") is not True:
        raise ValueError("Uncertified C3-P1 dataset release")
    banks = data.load_c3p1_datasets(directory, cert)
    return banks, digest


def _require_train_row(row, training_split):
    split, prefix = (("xpsr_train_b1b", "train-b1b-1001-") if training_split
                     else (_VAL_SPLIT, "train-c3p1-val-2002-"))
    if row["split"] != split or not row["world_id"].startswith(prefix):
        raise ValueError("C3-P1 accepts only its two certified TRAIN populations")


@contextmanager
def _budget(ledger, stage, prior, binding):
    """Only rank zero reserves and settles. Failure settlement needs no collective."""
    with ExitStack() as stack:
        writer = None
        with training.sync_errors():
            if training.rank() == 0:
                writer = stack.enter_context(ledger.stage(
                    stage, world_size=PROD_WORLD_SIZE, prior_gpu_hours=prior, **binding))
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


def _save_continuation(bundle, directory, report):
    """Publish the pair in a single directory rename. Never replace a checkpoint."""
    import torch

    with training.sync_errors():
        if training.rank() == 0:
            directory.parent.mkdir(parents=True, exist_ok=True)
            if directory.exists() or directory.is_symlink():
                raise FileExistsError("C3-P1 checkpoint already exists")
            weights = {k: p.detach().cpu() for k, p in bundle.trainable.items()}
            if training.weights_sha256(weights) != report["adapter_sha256"]:
                raise ValueError("Adapter changed before publication")
            with TemporaryDirectory(dir=directory.parent) as tmp:
                staged = Path(tmp) / "hegel_c3p1"
                staged.mkdir()
                torch.save(dict(metadata=report, weights=weights), staged / "adapter.pt")
                training.write_json(staged / _SIDECAR, report)
                nt.check_deadline()
                staged.rename(directory)


def _restore_continuation(bundle, directory, ticket, binding, synthetic):
    import torch

    with training.sync_errors():
        payload = torch.load(directory / "adapter.pt", map_location="cpu", weights_only=True)
        stamp, weights = payload["metadata"], payload["weights"]
        metadata = ticket["train_metadata"]
        if (stamp != json.loads((directory / _SIDECAR).read_bytes(), object_pairs_hook=_unique_object)
                or metadata["stamp_sha256"] != _digest(stamp)
                or stamp["protocol"] != ROUTE_C_C3P1_PROTOCOL or stamp["arm"] != "hegel"
                or stamp["ledger_id"] != ticket["ledger_id"] or stamp["synthetic"] is not synthetic
                or stamp["completed_updates"] != 256 or stamp["rows_seen"] != 8192
                or stamp["schedule"] != SCHEDULE or stamp["digests"] != bundle.digests
                or any(stamp.get(k) != v for k, v in binding.items())
                or stamp["adapter_sha256"] != metadata["adapter_sha256"]
                or training.weights_sha256(weights) != stamp["adapter_sha256"]
                or weights.keys() != bundle.trainable.keys()
                or any(weights[k].shape != p.shape or weights[k].dtype != p.dtype
                       for k, p in bundle.trainable.items())):
            raise ValueError("C3-P1 adapter does not match the settled continuation")
    nt._restore_adapter(bundle, stamp, weights, synthetic=synthetic)
    return stamp["adapter_sha256"]


def dual_loss(losses_row, decision_indices, global_tokens, global_decisions, world_size):
    """Microbatch contribution before DDP averaging, including EOS in full CE."""
    import torch

    full = torch.cat(losses_row).sum()
    decisions = [row[d] for row, d in zip(losses_row, decision_indices, strict=True) if d is not None]
    decision = torch.stack(decisions).sum() if decisions else full * 0
    return world_size * (SCHEDULE["full_weight"] * full / global_tokens
                         + SCHEDULE["decision_weight"] * decision / global_decisions)


_NORM_BUCKET_FLOATS = 4_000_000


def _capture_component(params, scaled_term, accumulated):
    """Stream leaf gradients into host memory without retaining a GPU gradient tuple."""
    import torch

    device = params[0].device
    sizes = [p.numel() for p in params]
    host = torch.empty(sum(sizes), device="cpu", dtype=torch.float32, pin_memory=device.type == "cuda")
    zero = params[0].new_zeros(())

    def capture(slot):
        def offload(grad):
            slot.view_as(grad).copy_(grad.detach(), non_blocking=True)
            # autograd.grad retains its outputs until the entire traversal ends.
            # These views share one scalar. Remove the hooks before loss.backward().
            return zero.expand_as(grad)

        return offload

    with ExitStack() as hooks:
        for p, slot in zip(params, host.split(sizes), strict=True):
            hooks.enter_context(p.register_hook(capture(slot)))
        torch.autograd.grad(scaled_term, params, retain_graph=True)
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    chunks = host.split(_NORM_BUCKET_FLOATS)
    if accumulated is None:
        return chunks
    for total, chunk in zip(accumulated, chunks, strict=True):
        total.add_(chunk)
    return accumulated


def _component_grads(bundle, losses, indices, tokens, decisions, buffers, scaler):
    """Observe normalized decision and nondecision gradients without writing .grad."""
    import torch

    params = tuple(bundle.trainable.values())
    decision = torch.stack([row[d] for row, d in zip(losses, indices, strict=True)]).sum()
    payload = torch.stack([row.sum() for row in losses]).sum() - decision
    for key, term in (("decision", decision / decisions), ("payload", payload / (tokens - decisions))):
        # Match dual_loss's compensation for the subsequent DDP average.
        scaled = scaler.scale(training.world_size() * term)
        buffers[key] = _capture_component(params, scaled, buffers.get(key))


def _component_norms(buffers, scale):
    """Average each bucket across ranks before squaring, with one FP32 device buffer."""
    import torch
    import torch.distributed as dist

    size = training.world_size()
    with training.sync_errors():
        plan = {k: [chunk for x in buffers[k] for chunk in x.view(-1).split(_NORM_BUCKET_FLOATS)]
                for k in sorted(buffers)}
        layout = tuple((k, tuple(x.numel() for x in chunks)) for k, chunks in plan.items())
        capacity = max((n for _, lengths in layout for n in lengths), default=0)
        scratch = torch.empty(capacity, device=training.device(), dtype=torch.float32)
        squared = {k: scratch.new_zeros(()) for k in plan}
    if any(other != layout for other in training.gather(layout)):
        raise ValueError("Gradient telemetry buckets differ across ranks")
    for key, chunks in plan.items():
        for source in chunks:
            with training.sync_errors():
                bucket = scratch[:source.numel()]
                bucket.copy_(source, non_blocking=True)
            if size > 1:
                dist.all_reduce(bucket)
            with training.sync_errors():
                squared[key].add_(bucket.div_(size * scale).square_().sum())
    with training.sync_errors():
        return {k + "_grad_norm": math.sqrt(float(total)) for k, total in squared.items()}


def _update(bundle, optim, batch, step):
    """Run two four-row microbatches per rank, using the known global denominators."""
    import torch

    optimizer, scaler, _ = optim
    size = training.world_size()
    local = batch[training.rank()::size]
    tokens = sum(len(actor) for _, actor, _, _ in batch)
    decisions = sum(d is not None for _, _, d, _ in batch)
    if decisions != len(batch) or decisions != 32 or len(local) != 8:
        raise ValueError("Every update requires 32 decision rows on four ranks")
    lr = optimizer.param_groups[0]["lr"]
    measure = step in _GRAD_DIAG_STEPS
    state = training.rng_state(bundle.device)
    for attempt in range(16):
        with training.sync_errors(), bundle.no_sync():
            if attempt:
                # A synchronized AMP overflow repeats the identical update and RNG.
                training.restore_rng(state, bundle.device)
            optimizer.zero_grad(set_to_none=True)
            buffers, stats = {}, []
            if measure:
                _release_cuda_cache()
            for start in range(0, len(local), _WIDTH):
                nt.check_deadline()
                mb = local[start:start + _WIDTH]
                pairs = [(prefix, actor) for prefix, actor, _, _ in mb]
                indices = [d for _, _, d, _ in mb]
                losses = [-x for x in nt._actor_scores(bundle, pairs)]
                total = dual_loss(losses, indices, tokens, decisions, size)
                if measure:
                    _component_grads(bundle, losses, indices, tokens, decisions, buffers, scaler)
                stats.extend(torch.stack((row.detach().sum(), row.detach()[d]))
                             for row, d in zip(losses, indices, strict=True))
                scaler.scale(total).backward()
            stats = torch.stack(stats).tolist()
        training.sync_gradients(bundle)
        scale = scaler.get_scale()
        success, _ = nt._optimizer_step(optim, SCHEDULE["max_grad_norm"])
        if success:
            break
        if not scaler.is_enabled() or not scaler.get_scale():
            raise FloatingPointError("Nonfinite dual-loss gradient")
    else:
        raise FloatingPointError("Unrecoverable AMP overflow")

    metrics = _component_norms(buffers, scale) if measure else {}
    shards = training.gather(stats)
    ordered = [item for group in zip(*shards, strict=True) for item in group]
    full_sum = sum(x for x, _ in ordered)
    dec_sum = sum(y for _, y in ordered)
    by_verb = defaultdict(list)
    for (_, _, _, verb), (_, value) in zip(batch, ordered, strict=True):
        by_verb[verb].append(value)
    metrics.update(step=step, lr=lr, overflow_skips=attempt, actor_tokens=tokens,
                   decision_rows=decisions, full_command_ce=full_sum / tokens,
                   decision_ce=dec_sum / decisions, payload_ce=(full_sum - dec_sum) / (tokens - decisions),
                   total_loss=.5 * (full_sum / tokens + dec_sum / decisions),
                   decision_ce_by_verb={k: fmean(by_verb[k]) if by_verb[k] else None for k in _VERBS})
    if not all(math.isfinite(v) for v in metrics.values() if isinstance(v, float)):
        raise FloatingPointError("Invalid update telemetry")
    return metrics


def _fit(bundle, rows, *, benchmark=False):
    import torch

    with training.sync_errors():
        layout = data.verify_decision_token_layout(bundle.tokenizer)
        batches = [batch for epoch in range(SCHEDULE["epochs"])
                   for batch in data.make_c3p1_epoch_batches(rows, epoch, seed=1001)]
        if len(batches) != SCHEDULE["updates"]:
            raise ValueError("Wrong number of continuation updates")
        if benchmark:
            batches = batches[:8]
        examples = {}
        for batch in batches:
            for row in batch:
                if id(row) in examples:
                    continue
                prefix = encode_xpsr_prompt(bundle.tokenizer, row["prompt_text"])[1]
                actor = encode_xpsr_action(bundle.tokenizer, row["action_text"])
                validate_xpsr_turn_tokens(prefix, actor)
                d, verb = row["decision_token_index"], row["verb"]
                if (row["is_decision_row"] is not True or d != layout["decision_token_index"]
                        or actor[:d] != tuple(layout["shared_prefix"])
                        or actor[d] != layout["verb_token_ids"][verb]):
                    raise ValueError("Invalid certified decision position")
                examples[id(row)] = (prefix, actor, d, verb)
        bundle.model.train()
        optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=SCHEDULE["lr"], foreach=False)
        scaler = torch.amp.GradScaler(bundle.device.type, enabled=bundle.dtype == torch.float16,
                                      init_scale=1024.)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: c3p1_lr_multiplier(min(i + 1, SCHEDULE["updates"])))
    training.barrier()
    start = block_start = time.perf_counter()
    log = []
    for step, batch in enumerate(batches, 1):
        log.append(_update(bundle, (optimizer, scaler, scheduler),
                           [examples[id(r)] for r in batch], step))
        if step % 64 == 0:
            _phase_seconds("train", f"updates={step - 63}-{step}", block_start)
            block_start = time.perf_counter()
    elapsed = max(training.gather(time.perf_counter() - start))
    with training.sync_errors():
        digest = training.weights_sha256(bundle.trainable)
    if len(set(training.gather(digest))) != 1:
        raise ValueError("Ranks disagree on adapter weights")
    return dict(schedule=SCHEDULE.copy(), micro_batch_size=_WIDTH, optimizer="AdamW",
                completed_updates=len(log), rows_seen=32 * len(log), updates_log=log,
                adapter_sha256=digest, update_seconds=elapsed)


def _first_verb(actor, layout):
    d = layout["decision_token_index"]
    if len(actor) <= d or tuple(actor[:d]) != tuple(layout["shared_prefix"]):
        return None
    return next((v for v, token in layout["verb_token_ids"].items() if token == actor[d]), None)


def _conditional_logits(bundle, prefixes):
    """Score a missed shared prefix separately, never changing the greedy trajectory."""
    with nt._inference(bundle):
        nt.check_deadline()
        inputs, options = bundle._padded_inputs(prefixes, left=True)
        base = bundle.base_model
        hidden = base.base_model(input_ids=inputs, **options, use_cache=False,
                                 return_dict=True).last_hidden_state
        return base.get_output_embeddings()(hidden[:, -1])


def _decode_decisions(bundle, prompts, labels, layout, *, max_new_tokens):
    """Observe the frozen greedy decoder's unmodified output projection at step d."""
    import torch
    import torch.nn.functional as F

    d = layout["decision_token_index"]
    ids = layout["verb_token_ids"]
    prefix = tuple(layout["shared_prefix"])
    captured = []

    def capture(module, inputs, output):
        captured.append(output.detach() if len(captured) == d else None)

    head = bundle.base_model.get_output_embeddings()
    with head.register_forward_hook(capture):
        turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=max_new_tokens)
    # The frozen decoder removes EOS rows from its KV cache after each step.
    active = [i for i, turn in enumerate(turns) if len(turn.actor_ids) > d]
    observed = {}
    if active:
        observed = dict(zip(active, captured[d], strict=True))
    missed = [i for i, turn in enumerate(turns) if turn.actor_ids[:d] != prefix]
    if missed:
        conditional = _conditional_logits(bundle, [turns[i].prefix_ids + prefix for i in missed])
        observed.update(zip(missed, conditional, strict=True))
    logits = torch.stack([observed[i] for i in range(len(prompts))]).float()
    targets = torch.tensor([ids[verb] for verb in labels], device=bundle.device)
    nll = F.cross_entropy(logits, targets, reduction="none").tolist()
    if not all(map(math.isfinite, nll)):
        raise FloatingPointError("Nonfinite decision score")
    return turns, nll, logits


def _score_batch(bundle, rows, layout):
    turns, nll, logits = _decode_decisions(
        bundle, [r["prompt_text"] for r in rows], [r["verb"] for r in rows], layout,
        max_new_tokens=layout["decision_token_index"] + 1)
    probs = logits.softmax(-1)[:, [layout["verb_token_ids"][k] for k in _VERBS]]
    prefix = tuple(layout["shared_prefix"])
    result = []
    for r, turn, loss, p in zip(rows, turns, nll, probs.tolist(), strict=True):
        item = {k: r[k] for k in ("group_id", "flips", "domain", "t", "world_id", "verb")}
        item.update(prompt_sha256=sha256(r["prompt_text"].encode()).hexdigest(),
                    raw_prefix=turn.text, first_verb=_first_verb(turn.actor_ids, layout),
                    generated_ids=list(turn.actor_ids), prefix_valid=turn.actor_ids[:len(prefix)] == prefix,
                    decision_nll=loss, probabilities=dict(zip(_VERBS, p, strict=True)))
        result.append(item)
    return result


def _cube_metrics(rows):
    """Matched causal edges and four-way peer invariance as in the frozen pin orbit."""
    cubes, by_route, cells = defaultdict(dict), defaultdict(list), defaultdict(list)
    unique = {}
    for r in rows:
        mask = tuple(r["flips"])
        expected = "W" if not mask[0] else "O" if mask[1] else "R"
        if len(mask) != 4 or set(mask) - {0, 1} or r["verb"] != expected:
            raise ValueError("Invalid routing counterfactual")
        if unique.setdefault(r["prompt_sha256"], r)["verb"] != expected:
            raise ValueError("Conflicting labels for one C3-P1 prompt")
        cubes[r["group_id"]][mask] = r["first_verb"]
        by_route[expected].append(r)
        cells[f"{r['domain']}_t{r['t']}"].append(r)
    if not rows or len(rows) != 16 * len(cubes) or any(len(c) != 16 for c in cubes.values()):
        raise ValueError("Incomplete routing cube")
    active, alternate = data.pin_sensitivities(cubes)
    invariant = []
    for cube in cubes.values():
        for (a, b, u, v), verb in cube.items():
            if not u and not v:
                invariant.append(verb in by_route and all(
                    cube[a, b, i, j] == verb for i in (0, 1) for j in (0, 1)))

    def accuracy(subset):
        return fmean(r["first_verb"] == r["verb"] for r in subset)

    def mean_p(verb, expected):
        return fmean(r["probabilities"][verb] for r in by_route[expected])

    by_cell = {key: accuracy(cell) for key, cell in cells.items()}
    # The first occurrence in canonical order defines a separate sensitivity
    # analysis. All gate metrics retain the full certified denominator.
    summary = dict(unique_prompts=len(unique), duplicate_prompts=len(rows) - len(unique),
                   first_verb_accuracy=accuracy(unique.values()),
                   decision_nll=fmean(r["decision_nll"] for r in unique.values()))
    return dict(prompts=len(rows), anchors=len(cubes), first_verb_accuracy=accuracy(rows),
                w_accuracy=accuracy(by_route["W"]), r_accuracy=accuracy(by_route["R"]),
                o_accuracy=accuracy(by_route["O"]), by_domain_role=by_cell,
                worst_domain_role_accuracy=min(by_cell.values()), active_pin_sensitivity=active,
                alternate_pin_sensitivity=alternate, irrelevant_peer_invariance=fmean(invariant),
                decision_nll=fmean(r["decision_nll"] for r in rows),
                prefix_errors=sum(not r["prefix_valid"] for r in rows),
                invalid_verbs=sum(r["first_verb"] is None for r in rows),
                mean_p_W_on_keep=mean_p("W", "W"), mean_p_R_on_rebind=mean_p("R", "R"),
                mean_p_R_on_keep=mean_p("R", "W"),
                delta_p_R_rebind_vs_keep=mean_p("R", "R") - mean_p("R", "W"),
                mean_p_O_on_refresh=mean_p("O", "O"), mean_p_O_on_keep=mean_p("O", "W"),
                delta_p_O_refresh_vs_keep=mean_p("O", "O") - mean_p("O", "W"),
                unique_prompt_summary=summary, predictions=rows)


def _cube_groups(rows, cube_batch_size, parity_orbit_rows):
    """Keep execution order for the overlap and canonical order for the rest."""
    if parity_orbit_rows is None:
        return ((list(enumerate(rows)), cube_batch_size),)
    indices = {_orbit_key(r): i for i, r in enumerate(rows)}
    if len(indices) != len(rows):
        raise ValueError("Duplicate C3-P1 cube key")
    parity = []
    for row in parity_orbit_rows:
        i = indices.pop(_orbit_key(row), None)
        if i is None or any(row[k] != rows[i][k] for k in ("prompt_text", "verb")):
            raise ValueError("Missing, duplicate or mismatched C3-P1 execution orbit")
        parity.append((i, row))
    remaining = [(i, rows[i]) for i in indices.values()]
    return (parity, _PARITY_WIDTH), (remaining, cube_batch_size)


def score_decision_cubes_batched(bundle, rows, *, cube_batch_size=_CUBE_WIDTH, parity_orbit_rows=None):
    """Stop unrestricted decoding immediately after observing the decision token."""
    with training.sync_errors():
        if type(cube_batch_size) is not int or cube_batch_size < 1 or not rows:
            raise ValueError("Expected C3-P1 routing cubes and a positive integer batch size")
        is_ref = rows[0]["split"] == "xpsr_train_b1b"
        for r in rows:
            _require_train_row(r, is_ref)
        layout = data.verify_decision_token_layout(bundle.tokenizer)
        groups = _cube_groups(rows, cube_batch_size, parity_orbit_rows)
    ordered = [None] * len(rows)
    for jobs, width in groups:
        with training.sync_errors():
            shard = jobs[training.rank()::training.world_size()]
            local = []
            for start in range(0, len(shard), width):
                indices, batch = zip(*shard[start:start + width], strict=True)
                local.extend(zip(indices, _score_batch(bundle, batch, layout), strict=True))
        for predictions in training.gather(local):
            for i, score in predictions:
                if ordered[i] is not None:
                    raise ValueError("Duplicate C3-P1 prediction")
                ordered[i] = score
    if any(score is None for score in ordered):
        raise ValueError("Missing C3-P1 prediction")
    return _cube_metrics(ordered)


def _orbit_key(row):
    return row["world_id"], row["t"], tuple(row["flips"])


def _session(row, worlds):
    """Adapt only the split tag for the frozen TRAIN session after checking provenance."""
    _require_train_row(row, False)
    w = worlds[row["world_id"]]
    if (w.split != _VAL_SPLIT or w.domain != row["domain"] or w.parent_id != row["parent_id"]
            or w.shock != row["shock"] or not w.development_only):
        raise ValueError("Foreign execution world")
    train = replace(w, split="xpsr_train")
    if row["mode"] == "pin_orbit":
        env = data.c3p1_orbit_env(train, row["t"], row["flips"])
        if env.prompt("hegel") != row["prompt_text"]:
            raise ValueError("Execution orbit differs from the certified prompt")
    else:
        env = NeutralRevisionEnv(train)
    return XpsrNeuralSession(train, "hegel", env=env)


def _apply_turn(session, replay, response, counts, *, constrained):
    """Run one generated wire and audit its parse, host transition and exact tariff."""
    if constrained:
        raw, stop = json.dumps(response, separators=(",", ":")), "eos"
    else:
        raw, stop = response.text, response.stop_reason
    wire = parse_neural_action(raw) if stop == "eos" else None
    outcome = session.step(raw, stop_reason=stop, constrained=constrained)
    event = session.emitted_commands[-1]
    errors = int(wire != event["wire"])
    applied = ["A"] if event["forced"] else wire
    if applied is not None:
        result = replay.step(applied)
        errors += result.episode != outcome
        if not event["forced"]:
            errors += result.accepted != event["accepted"]
    counts["replay_errors"] += errors
    if outcome is not None:
        cost = sum(COSTS[cmd.verb] for cmd in outcome.commands)
        errors += outcome.raw_cost != cost or outcome.reward != outcome.delivery - LAMBDA_C * cost
    return errors


def _rollout_batch(bundle, batch, worlds, layout):
    """Run whole ordinary histories or one focal episode per prepared orbit prompt."""
    sessions = [_session(r, worlds) for r in batch]
    replays = [deepcopy(s.env) for s in sessions]
    focal = batch[0]["mode"] == "pin_orbit"
    ends = [s.env.t + 1 if focal else H for s in sessions]
    first, counts = {}, Counter(integrity_errors=0)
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
            elif focal and not first:
                # All focal sessions start together. Observe the actual first
                # full-command decode on the prompt verified by _session.
                turns, nll, logits = _decode_decisions(
                    bundle, prompts, [batch[i]["verb"] for i in jobs], layout, max_new_tokens=MAX_NEW_TOKENS)
                del logits
                for i, prompt, turn, loss in zip(jobs, prompts, turns, nll, strict=True):
                    first[_orbit_key(batch[i])] = dict(
                        prompt_sha256=sha256(prompt.encode()).hexdigest(),
                        full_first_verb=_first_verb(turn.actor_ids, layout), full_decision_nll=loss)
            else:
                turns = nt.xpsr_generate_batch(bundle, prompts, max_new_tokens=MAX_NEW_TOKENS)
            for i, turn in zip(jobs, turns, strict=True):
                counts["integrity_errors"] += _apply_turn(
                    sessions[i], replays[i], turn, counts, constrained=constrained)
        active = [i for i in active if sessions[i].env.t < ends[i]]
    for s in sessions:
        counts.update(s.world_counts)
        counts["stale_deployments"] += s.env.counters.stale_deployments
        counts["episodes"] += len(s.episode_counts)
        counts["deliveries"] += sum(o.delivery for o in s.env.outcomes[-len(s.episode_counts):])
    return counts, first


def _execution_worlds(bank):
    """Bind live host state to every field of the population certified on CPU."""
    population = data.generate_c3p1_val_worlds()
    if (len(population) != 192 or any(w.split != _VAL_SPLIT for w in population)
            or world_specs_sha256(population) != bank["world_specs_sha256"]):
        raise ValueError("Execution worlds differ from the certified validation population")
    return {w.world_id: w for w in population}


def _execute(bundle, bank, standard, *, benchmark=False):
    with training.sync_errors():
        worlds = _execution_worlds(bank)
        grouped = defaultdict(list)
        orbit = []
        for row in bank["rows"]:
            _require_train_row(row, False)
            if row["mode"] == "ordinary":
                grouped[row["world_id"]].append(row)
            elif row["mode"] == "pin_orbit":
                orbit.append(row)
            else:
                raise ValueError("Unknown execution mode")
        if (len(grouped) != 24 or len(orbit) != 96
                or any([r["t"] for r in group] != list(range(H)) for group in grouped.values())):
            raise ValueError("Incomplete execution subset")
        ordinary = [group[0] for group in grouped.values()]
        if benchmark:
            # Two focal episodes per rank, covering all six domain/role cells.
            # Even-parity masks give four W, two R and two O targets.
            cells = (0, 1, 2, 3, 4, 5, 0, 2)
            masks = (0, 3, 5, 6, 9, 10, 12, 15)
            ordinary, orbit = [], [orbit[16 * c + m] for c, m in zip(cells, masks, strict=True)]
        layout = data.verify_decision_token_layout(bundle.tokenizer)
        local, verbs = Counter(), {}
        for jobs in (ordinary, orbit):
            shard = jobs[training.rank()::training.world_size()]
            for i in range(0, len(shard), _WIDTH):
                counts, first = _rollout_batch(bundle, shard[i:i + _WIDTH], worlds, layout)
                local.update(counts)
                verbs.update(first)
    totals, full = Counter(), {}
    for counts, first in training.gather((local, verbs)):
        totals.update(counts)
        full.update(first)
    fast = {_orbit_key(r): r for r in standard["predictions"]}
    expected = {_orbit_key(r) for r in orbit}
    if (totals["episodes"] != len(ordinary) * H + len(orbit) or len(full) != len(orbit)
            or len(fast) != len(standard["predictions"])
            or full.keys() != expected or not expected <= fast.keys()):
        raise ValueError("Missing or duplicate execution results")
    pairs = []
    for k, record in sorted(full.items()):
        if record["prompt_sha256"] != fast[k]["prompt_sha256"]:
            raise ValueError("First-verb comparison requires identical prompts")
        pairs.append(dict(record, group_id=fast[k]["group_id"], flips=fast[k]["flips"],
                          fast_first_verb=fast[k]["first_verb"], fast_decision_nll=fast[k]["decision_nll"]))
    parity = fmean(p["full_first_verb"] == p["fast_first_verb"] for p in pairs)
    if not benchmark:
        if len(pairs) != 96 or parity != 1.:
            raise ValueError("Expected 96 valid matching short and full-command first verbs")
        valid_verbs = tuple(_VERBS)
        for p in pairs:
            if p["full_first_verb"] not in valid_verbs or p["fast_first_verb"] not in valid_verbs:
                raise ValueError("Invalid C3-P1 first verb")
            for nll in (p["full_decision_nll"], p["fast_decision_nll"]):
                if type(nll) not in (int, float) or not math.isfinite(nll) or nll < 0:
                    raise ValueError("Expected finite nonnegative decision NLLs")
    exact = fmean(p["full_decision_nll"] == p["fast_decision_nll"] for p in pairs)
    diffs = sorted(abs(p["full_decision_nll"] - p["fast_decision_nll"]) for p in pairs)
    if not benchmark and diffs[-1] > _NLL_PARITY_ATOL:
        raise ValueError("Short and full-command decision NLLs exceed the parity tolerance")
    turns = totals["total_turns"]
    valid = turns - totals["syntax_errors"] - totals["prompt_overflows"]
    totals["integrity_errors"] += totals["generation_truncations"] + totals["prompt_overflows"]
    return dict(totals, syntax_valid_rate=valid / turns,
                exec_valid_rate=(valid - totals["exec_rejections"]) / turns,
                ordinary_episodes=len(ordinary) * H, pin_orbit_episodes=len(orbit),
                max_new_tokens=MAX_NEW_TOKENS, first_verb_parity=parity, parity_count=len(full),
                decision_nll_exact_parity=exact, decision_nll_parity_atol=_NLL_PARITY_ATOL,
                decision_nll_parity=fmean(d <= _NLL_PARITY_ATOL for d in diffs),
                decision_nll_abs_diff_median=statistics.median(diffs),
                decision_nll_abs_diff_p95=diffs[math.ceil(.95 * len(diffs)) - 1],
                decision_nll_abs_diff_max=diffs[-1], parity_pairs=pairs)


def _phase_seconds(stage, phase, start):
    seconds = max(training.gather(time.perf_counter() - start))
    with training.sync_errors():
        if training.rank() == 0:
            print(f"[C3-P1 {stage}] {phase} seconds={seconds} gpu_hours={seconds * PROD_WORLD_SIZE / 3600}",
                  flush=True)
    return seconds


def _timed(stage, phase, fn):
    training.barrier()
    start = time.perf_counter()
    result = fn()
    return result, _phase_seconds(stage, phase, start)


def _diagnostics(bundle, banks, report, setup_seconds):
    """Benchmark the same optimizer and decoder with no persistent weight changes."""
    with training.sync_errors():
        frozen = {k: p.detach().cpu().clone() for k, p in bundle.trainable.items()}
        rng = training.rng_state(bundle.device)
        _release_cuda_cache()
    try:
        trial, fit_seconds = _timed("diag", "benchmark_fit", lambda: _fit(
            bundle, banks["train"]["rows"], benchmark=True))
    finally:
        nt._restore_adapter(bundle, report, frozen, synthetic=report["synthetic"])
        with training.sync_errors():
            training.restore_rng(rng, bundle.device)
            _release_cuda_cache()
    execution, decode_seconds = _timed("diag", "benchmark_exec", lambda: _execute(
        bundle, banks["val_exec_subset"], report["standard_val"], benchmark=True))
    updates, episodes = trial["completed_updates"], execution["episodes"]
    prompts = sum(report[k]["prompts"] for k in _CUBES)
    if updates != 8 or episodes != 8 or prompts != 1536:
        raise ValueError("Incomplete diagnostic benchmarks")
    # Scale the measured work, paying setup and settlement once per launch.
    fixed = setup_seconds + ROUTE_C_C3P1_MARGIN_SECONDS
    fit_setup = fit_seconds - trial["update_seconds"]
    train_seconds = fixed + fit_setup + SCHEDULE["updates"] / updates * trial["update_seconds"]
    eval_prompts = sum(data.DATASET_SIZES[k + "_cubes"] for k in _CUBES)
    eval_seconds = (fixed + eval_prompts / prompts * report["cube_seconds"]
                    + data.DATASET_SIZES["val_exec_subset"] / episodes * decode_seconds)
    report.update(benchmark_updates=updates, benchmark_episodes=episodes, benchmark_exec=execution,
                  benchmark_cube_prompts=prompts, eval_cube_prompts=eval_prompts,
                  benchmark_fit_seconds=fit_seconds, benchmark_update_seconds=trial["update_seconds"],
                  benchmark_decode_seconds=decode_seconds, setup_seconds=setup_seconds,
                  settlement_margin_seconds=ROUTE_C_C3P1_MARGIN_SECONDS, contingency=1.15,
                  train_proj_gpu_h=1.15 * train_seconds * PROD_WORLD_SIZE / 3600,
                  eval_proj_gpu_h=1.15 * eval_seconds * PROD_WORLD_SIZE / 3600)


def _eval_markdown(report):
    gate = report["gate"]
    lines = ["# C3-P1 Hegel decision probe", "", f"**{gate['outcome']}**", "",
             "| TRAIN population | Prompts | First verb | W | R | O | Worst cell | Active | Alternate | Peer | NLL |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in _CUBES:
        s = report[key]
        values = [s[k] for k in ("first_verb_accuracy", "w_accuracy", "r_accuracy", "o_accuracy",
                                 "worst_domain_role_accuracy", "active_pin_sensitivity",
                                 "alternate_pin_sensitivity", "irrelevant_peer_invariance")]
        lines.append(f"| {key} | {s['prompts']} | " + " | ".join(f"{v:.2%}" for v in values)
                     + f" | {s['decision_nll']:.5f} |")
    for key in _CUBES:
        u = report[key]["unique_prompt_summary"]
        if u["duplicate_prompts"]:
            lines.extend(["", f"The {key} gate retains all {u['duplicate_prompts']} duplicate prompts. "
                          f"Across {u['unique_prompts']} unique prompts, first-verb accuracy was "
                          f"{u['first_verb_accuracy']:.2%} and decision NLL was {u['decision_nll']:.5f}."])
    e = report["exec_val"]
    lines.extend(["", f"Full commands ran on {e['ordinary_episodes']} ordinary episodes and "
                  f"{e['pin_orbit_episodes']} pin interventions. Across {e['parity_count']} matched "
                  f"prompts, first verbs agreed on {e['first_verb_parity']:.2%} and decision NLLs "
                  f"agreed exactly on {e['decision_nll_exact_parity']:.2%}. "
                  f"The median absolute NLL difference was {e['decision_nll_abs_diff_median']:.6g}, "
                  f"p95 was {e['decision_nll_abs_diff_p95']:.6g} and the maximum was "
                  f"{e['decision_nll_abs_diff_max']:.6g} (limit {e['decision_nll_parity_atol']}).",
                  "", f"Execution validity was {e['exec_valid_rate']:.2%} and syntax validity was "
                  f"{e['syntax_valid_rate']:.2%} across {e['total_turns']} turns. "
                  f"Integrity errors totaled {e['integrity_errors']} and stale deployments "
                  f"totaled {e['stale_deployments']}.", "",
                  f"Adapter SHA-256 `{report['adapter_sha256']}`", ""])
    return "\n".join(lines)


def _publish_report(out_dir, report, settled):
    stage = report["stage"]
    path = out_dir / f"xpsr96_route_c_c3p1_{stage}_report.json"
    report.update(wall_seconds=settled["wall_seconds"], gpu_hours=settled["gpu_hours"],
                  prior_gpu_hours=settled["prior_gpu_hours"])
    metadata = dict(adapter_sha256=report["adapter_sha256"])
    if stage == "diag":
        prices = c3p1_repricing(settled["prior_gpu_hours"] + settled["gpu_hours"],
                                report["train_proj_gpu_h"], report["eval_proj_gpu_h"])
        report.update(prices, diag_gpu_h=settled["prior_gpu_hours"] + settled["gpu_hours"])
        metadata.update(prices)
    else:
        metadata["outcome"] = report["gate"]["outcome"]
        if "child_auth" in settled:
            report.update(child_continuation=True, carry_in_gpu_hours=settled["carry_in_gpu_hours"],
                          child_spent=settled["child_spent"],
                          cumulative_total_spent=settled["cumulative_total_spent"])
        with training.atomic_file(path.with_suffix(".md")) as tmp:
            tmp.write_text(_eval_markdown(report), encoding="utf-8")
    training.write_json(path, report)
    return dict(metadata, report_sha256=sha256(path.read_bytes()).hexdigest())


def run_c3p1_stage(stage, *, out_dir, datasets_dir, parent_ledger, source_adapter, model=None,
                    prior_gpu_hours=0., bundle=None, synthetic=False):
    """Run inside xpsr_distributed. Only CPU rehearsals may inject a model."""
    with training.sync_errors():
        ledger = RouteCC3P1Ledger(_path(out_dir) / ROUTE_C_C3P1_LEDGER_NAME)
    return _run_c3p1_stage(stage, ledger=ledger, out_dir=out_dir, datasets_dir=datasets_dir,
                           parent_ledger=parent_ledger, source_adapter=source_adapter, model=model,
                           prior_gpu_hours=prior_gpu_hours, bundle=bundle, synthetic=synthetic)


def run_c3p1_child_stage(stage, *, out_dir, datasets_dir, parent_ledger, source_adapter,
                          parent_diag_ledger, parent_diag_report, child_auth, child_ledger=None,
                          model=None, bundle=None, synthetic=False):
    """Launch a single authorized continuation stage without reopening the diagnostic."""
    with training.sync_errors():
        if stage not in ("train", "eval"):
            raise ValueError("C3-P1 child permits only train and eval")
        out_dir, datasets_dir = _path(out_dir), _path(datasets_dir)
        parent_diag_ledger, parent_diag_report = _path(parent_diag_ledger), _path(parent_diag_report)
        child_auth = _path(child_auth)
        path = out_dir / ROUTE_C_C3P1_CHILD_LEDGER_NAME if child_ledger is None else _path(child_ledger)
        ledger = RouteCC3P1ChildLedger(
            path, parent_diag_ledger_path=parent_diag_ledger, parent_diag_report_path=parent_diag_report,
            authorization_path=child_auth, datasets_dir=datasets_dir, synthetic=synthetic)
        auth = validate_c3p1_child_authorization(
            child_auth, parent_diag_ledger, parent_diag_report, datasets_dir=datasets_dir, synthetic=synthetic)
        runtime = dict(cube_batch_size=_CUBE_WIDTH, parity_batch_size=_PARITY_WIDTH,
                       eval_batch_size=_WIDTH, micro_batch_size=_WIDTH, effective_batch_size=SCHEDULE["batch_size"],
                       grad_diag_steps=sorted(_GRAD_DIAG_STEPS), nll_parity_atol=_NLL_PARITY_ATOL,
                       nvml_limit_bytes=nt.G0_VRAM_LIMIT)
        if _digest(runtime) != _digest(auth["runtime_config"]):
            raise ValueError("Runtime differs from the authorized C3-P1 configuration")
        # The reporter uses atomic replacement. Never let it replace a campaign record.
        for suffix in ("json", "md"):
            output = out_dir / f"xpsr96_route_c_c3p1_eval_report.{suffix}"
            if output.exists() or output.is_symlink() or output.resolve() == path.resolve():
                raise ValueError("C3-P1 child evaluation requires independent report paths")
    return _run_c3p1_stage(stage, ledger=ledger, out_dir=out_dir, datasets_dir=datasets_dir,
                           parent_ledger=parent_ledger, source_adapter=source_adapter, model=model,
                           prior_gpu_hours=0., bundle=bundle, synthetic=synthetic, auth=auth)


def _run_c3p1_stage(stage, *, ledger, out_dir, datasets_dir, parent_ledger, source_adapter,
                     model, prior_gpu_hours, bundle, synthetic, auth=None):
    with training.sync_errors():
        if stage not in ("diag", "train", "eval") or training.world_size() != PROD_WORLD_SIZE:
            raise ValueError("Expected a C3-P1 stage on four ranks")
        if synthetic:
            if bundle is None or bundle.device.type != "cpu":
                raise ValueError("Synthetic rehearsal requires a CPU model")
        elif bundle is not None or model is None or training.device().type != "cuda":
            raise ValueError("C3-P1 production requires the locked CUDA model")
        out_dir, datasets_dir = _path(out_dir), _path(datasets_dir)
        source_adapter = _path(source_adapter)
        if source_adapter.is_dir():
            source_adapter /= "adapter.pt"
        destination = out_dir / "models" / "hegel_c3p1"
        if stage == "train" and (destination.exists() or destination.is_symlink()):
            raise FileExistsError("C3-P1 checkpoint already exists")
        if (source_adapter.name != "adapter.pt" or not source_adapter.is_file()
                or destination.resolve() == source_adapter.resolve().parent):
            raise ValueError("Expected an independent, read-only Route B source")
        _, binding = _source_event(parent_ledger, synthetic)
        banks, binding["cpu_certificate_sha256"] = _checked_banks(datasets_dir)
        if auth is not None and any(auth[k] != v for k, v in binding.items()):
            raise ValueError("C3-P1 child source or CPU certificate mismatch")
        if auth is not None and auth["dataset_sha256s"] != {
                k: bank["dataset_sha256"] for k, bank in banks.items()}:
            raise ValueError("Dataset banks differ from the C3-P1 authorization")
        campaign = (stage, binding, synthetic, auth and auth["authorization_sha256"])
    if any(item != campaign for item in training.gather(campaign)):
        raise ValueError("Ranks disagree on the C3-P1 campaign")
    with _budget(ledger, stage, prior_gpu_hours, binding) as ticket:
        if auth is not None:
            if ticket["child_auth"] != auth:
                raise ValueError("C3-P1 authorization changed during reservation")
            # Include these fields in both the published stamp and the restore checks.
            binding.update(child_continuation=True, carry_in_gpu_hours=auth["carry_in_gpu_h"],
                           **{k: auth[k] for k in ("parent_diag_ledger_sha256", "parent_diag_report_sha256",
                                                   "authorization_sha256", "implementation_sha",
                                                   "implementation_files_sha256",
                                                   "cumulative_cap_gpu_h", "dataset_sha256s", "runtime_config")})
        report = dict(stage=stage, protocol=ROUTE_C_C3P1_PROTOCOL, arm="hegel", synthetic=synthetic,
                      ledger_id=ticket["ledger_id"], world_size=PROD_WORLD_SIZE, **binding)
        hardware = dict(simulated=True, gpu_count=0) if synthetic else {}
        monitor = nullcontext() if synthetic else nt.production_monitor(training.device(), hardware)
        with monitor:
            with training.sync_errors():
                nt.check_deadline()
            if not synthetic:
                bundle = nt.load_xpsr_model(_path(model), precision=SCHEDULE["precision"])
            actual = _verify_route_b_source_adapter(bundle, source_adapter, parent_ledger,
                                                    synthetic=synthetic)
            with training.sync_errors():
                if any(binding[k] != v for k, v in actual.items()):
                    raise ValueError("Source changed during launch")
                if auth is not None and _digest(bundle.digests) != _digest(auth["tokenizer_digests"]):
                    raise ValueError("Tokenizer differs from the C3-P1 diagnostic")
                report.update(digests=bundle.digests, adapter_sha256=actual["source_adapter_sha256"],
                              dataset_sha256=banks["train"]["dataset_sha256"],
                              **data.verify_decision_token_layout(bundle.tokenizer))
            if stage == "eval":
                report["adapter_sha256"] = _restore_continuation(
                    bundle, destination, ticket, binding, synthetic)
            setup_seconds = _phase_seconds(stage, "setup", ticket["start"])
            if stage == "train":
                report.update(_fit(bundle, banks["train"]["rows"]))
            else:
                with training.sync_errors():
                    rows = (data.diagnostic_cubes(banks) if stage == "diag" else
                            {k: banks[k + "_cubes"]["rows"] for k in _CUBES})
                    orbit = ([r for r in banks["val_exec_subset"]["rows"] if r["mode"] == "pin_orbit"]
                             if stage == "eval" else None)
                cubes, seconds = _timed(stage, "cube_scoring", lambda: {
                    key: score_decision_cubes_batched(
                        bundle, rows[key], parity_orbit_rows=orbit if key == "standard_val" else None)
                    for key in _CUBES})
                with training.sync_errors():
                    _release_cuda_cache()
                report.update(cubes, eval_batch_size=_WIDTH, cube_batch_size=_CUBE_WIDTH,
                              max_new_tokens=report["decision_token_index"] + 1, cube_seconds=seconds)
                if stage == "diag":
                    _diagnostics(bundle, banks, report, setup_seconds)
                else:
                    report["parity_batch_size"] = _PARITY_WIDTH
                    result, _ = _timed(stage, "execution", lambda: _execute(
                        bundle, banks["val_exec_subset"], cubes["standard_val"]))
                    report.update(exec_val=result, gate=evaluate_c3p1_probe_gate(**cubes, exec_val=result))
            with training.sync_errors():
                nt.check_deadline()
                if training.weights_sha256(bundle.trainable) != report["adapter_sha256"]:
                    raise ValueError("Unexpected live adapter digest")
        report.update(hardware)
        if stage == "train":
            _save_continuation(bundle, destination, report)
            ticket["metadata"] = dict(adapter_sha256=report["adapter_sha256"], stamp_sha256=_digest(report))
        elif training.rank() == 0:
            ticket["metadata"] = lambda settled: _publish_report(out_dir, report, settled)
    if stage != "train":
        # Only the writer has measured settlement and final repricing.
        summary = {k: v for k, v in report.items() if k not in _CUBES}
        report.update(training.gather(summary if training.rank() == 0 else None)[0])
    return report


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    default_model = Path.home() / ".cache" / "xpsr96_pinned_qwen_tok"
    for name in ("certify-cpu", "build-datasets"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("--model", default=default_model, type=_path)
        if name == "build-datasets":
            sub.add_argument("--out-dir", type=_path, required=True)
        else:
            sub.add_argument("--out", type=_path, default=Path("docs") / "hegel_o2o" / _CERTIFICATE)
            sub.add_argument("--datasets-dir", type=_path)
    sub = commands.add_parser("create-child-auth", allow_abbrev=False)
    for option in ("parent-diag-ledger", "parent-diag-report", "datasets-dir", "out"):
        sub.add_argument("--" + option, type=_path, required=True)
    sub.add_argument("--implementation-sha", required=True)
    for name in ("diag-frozen", "train-c3p1", "eval-c3p1", "train-c3p1-child", "eval-c3p1-child"):
        sub = commands.add_parser(name, allow_abbrev=False)
        for option in ("model", "out-dir", "datasets-dir", "parent-ledger", "source-adapter"):
            sub.add_argument("--" + option, type=_path, required=True)
        if name.endswith("-child"):
            for option in ("parent-diag-ledger", "parent-diag-report", "child-auth"):
                sub.add_argument("--" + option, type=_path, required=True)
            sub.add_argument("--child-ledger", type=_path)
        else:
            sub.add_argument("--prior-gpu-hours", type=float, default=0.)
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command in ("certify-cpu", "build-datasets"):
        directory = args.get("out_dir", args.get("datasets_dir"))
        path = args["out"] if command == "certify-cpu" else directory / _CERTIFICATE
        result = data.certify_route_c_c3p1_cpu(args["model"], out_path=path, datasets_dir=directory)
        print(json.dumps(result, sort_keys=True))
        return int(not result["passed"])
    if command == "create-child-auth":
        auth = build_c3p1_child_authorization(
            args["parent_diag_ledger"], args["parent_diag_report"], datasets_dir=args["datasets_dir"],
            implementation_sha=args["implementation_sha"], out_path=args["out"])
        print(json.dumps(auth, sort_keys=True))
        return 0
    stage = command.split("-")[0]
    with nt.xpsr_distributed():
        training.check_launch(argparse.Namespace(command=command, **args))
        run = run_c3p1_child_stage if command.endswith("-child") else run_c3p1_stage
        result = run(stage, **args)
        if training.rank() == 0:
            keys = ("stage", "adapter_sha256", "gpu_hours", "repricing_passed", "gate")
            print(json.dumps({k: result[k] for k in keys if k in result}, sort_keys=True))
    return int(stage == "diag" and not result["repricing_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
