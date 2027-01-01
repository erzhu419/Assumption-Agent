"""Matched B1b continuations, terminal TRAIN screens and prospective pair readout.

The CPU certificate never authorizes hardware. A future production launcher
must independently publish a manifest pin and acquire a job lease for all
local torchrun worker PIDs before CUDA initialization. Release requires
termination of the owner, all workers and the scheduler allocation.

The Gloo rehearsal optimizes a small CPU next-token model and uses the frozen
public policy to test the decode/host plumbing. It makes no model-quality claim.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy
import ctypes
from functools import lru_cache
import gc
from hashlib import sha256
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace

from .. import _g1_training as ranks, canary
from . import check_grammar_v2 as grammar, k352_eval_runner as k352, memory, neural_train as nt
from . import route_c_c2b_final_eval as final, route_c_c2b_recovery as recovery
from . import route_c_c2_runner as c2, route_c_c2b_runner as c2b
from . import route_c_c2c_data as data, route_c_c2c_protocol as proto
from .k352_eval_protocol import enforce_k352_token_bounds
from .neural_cli import _path
from .neural_data import _digest, _json
from .neural_protocol import (
    MAX_CONSECUTIVE_SYNTAX_ERRORS, _encode, encode_xpsr_prompt, valid_sha256, validate_xpsr_turn_tokens,
)
from .route_b_data import SPLIT
from .route_c_c2c_protocol import (
    C2C_CELLS, C2C_CELL_CONFIG, C2C_FAST_MAX_NEW_TOKENS, C2C_MARGIN_SECONDS, C2C_MAX_NEW_TOKENS,
    C2C_PROVENANCE, C2C_WORLD_SIZES, ROUTE_C_C2C_CPU_CERTIFICATE_NAME,
    ROUTE_C_C2C_GRAD_DIAG_STEPS as DIAGNOSTICS, ROUTE_C_C2C_PROTOCOL, ROUTE_C_C2C_SCHEDULE as SCHEDULE,
    JobLifetimeReservationSupervisor, RouteCC2cCampaignRegistry, RouteCC2cLedger, c2c_filename,
    c2c_lr_multiplier, current_c2c_implementation_files_sha256, evaluate_c2c_hidden_train_audit,
    evaluate_c2c_pair_release, sign_c2c_receipt, validate_c2c_source, verify_c2c_receipt,
)
from .route_c_p2_data import VERB_TOKEN_IDS, requires_check_prefix
from .route_c_p2_protocol import _read_record
from .route_c_p2_runner import _component_grads, _file_digest, _persist, _prompt_hash
from .route_c_p2d_runner import _loss_terms_p2d
from .route_c_runner import _component_norms, _release_cuda_cache, _require_train_row, _save_continuation
from .types import MAX_ATTEMPTS_PER_EPISODE

_LAUNCH_PIN = (Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
               / "xpsr96_route_c_c2c_launch_manifest.sha256")
_PUBLISHED_C2C_CERTIFICATE = _LAUNCH_PIN.with_name(ROUTE_C_C2C_CPU_CERTIFICATE_NAME)
_BATCH = SCHEDULE["batch_size"]
_MICRO = SCHEDULE["micro_batch_size"]
_AUDIT_BATCH = proto.C2C_AUDIT_BATCH_SIZE
_WIDTH_BATCH = proto.C2C_WIDTH_BATCH_SIZE
_SEED = 1001
_C2C_HEALTH = ContextVar("c2c_health", default=None)


def _require(test, message):
    if not test:
        raise ValueError(message)


def _manifest(path, cell, stage):
    _require(path is not None and c2b._independent(_LAUNCH_PIN),
             "GPU execution held pending independent C2c launch authorization")
    digest = _LAUNCH_PIN.read_text("ascii").strip()
    _require(valid_sha256(digest) and c2b._independent(_path(path)), "Invalid C2c launch pin")
    manifest = _read_record(_path(path), digest)
    scopes = manifest.get("authorized_stages", {}).get(cell)
    _require(manifest.get("protocol") == ROUTE_C_C2C_PROTOCOL
             and manifest.get("gpu_execution_authorized") is True
             and isinstance(scopes, list) and stage in scopes
             and type(manifest.get("world_size")) is int
             and manifest.get("world_size") in C2C_WORLD_SIZES
             and manifest.get("implementation_files_sha256") == current_c2c_implementation_files_sha256()
             and manifest.get("carry_in_gpu_h") == str(proto.PRIOR_CUMULATIVE_CARRY_IN_GPU_H),
             "Unapproved C2c protocol, implementation or balance")
    from . import route_c_c2c_launcher as launcher

    if manifest.get("amendment_id") in (launcher.AMENDED_OPTION_R4_OPT_AMENDMENT_ID,
                                       launcher.AMENDED_OPTION_R5_OPT_B12_SYMM_AMENDMENT_ID):
        launcher._check_manifest(manifest, synthetic=False, expected_host=socket.gethostname())
    return manifest, digest


def _lease(manifest):
    """The scheduler owns the persisted reservation, even after a worker fails."""
    supervisor = JobLifetimeReservationSupervisor(_path(manifest["lease_path"]))
    lease = supervisor.recover_after_restart()
    _require(lease and lease["status"] == "active" and not lease["worker_failed"]
             and lease["host"] == socket.gethostname() and lease["job_id"] == manifest["job_id"]
             and len(lease["worker_pids"]) == manifest["world_size"]
             and lease["gpu_indices"] == manifest["gpu_indices"] and os.getpid() in lease["worker_pids"],
             "No matching active C2c job-lifetime lease")
    return supervisor, lease


def _hardware_profile(lease, size):
    """Bind the leased cards before reservation. Check live rank assignments in _monitor."""
    if lease is None:
        return dict(host="synthetic", world_size=size, synthetic=True)
    indices = sorted(lease["gpu_indices"])
    with canary._NVML() as nvml:
        hashes = [sha256(card["uuid"].encode("ascii")).hexdigest()
                  for card in nvml.inventory() if card["index"] in indices]
    _require(len(indices) == len(hashes) == len(set(hashes)) == size, "Incomplete C2c GPU inventory")
    return dict(host=socket.gethostname(), world_size=size, gpu_indices=indices, gpu_uuid_sha256s=sorted(hashes))


@contextmanager
def _job(manifest):
    if manifest is None:
        yield None
        return
    supervisor, lease = _lease(manifest)
    try:
        yield lease
    except BaseException as exc:
        supervisor.record_worker_failure(lease["lease_id"], os.getpid(), type(exc).__name__)
        raise
    # No release on success either. This worker is still alive.


def _artifact(directory, cell, name):
    return directory / c2c_filename(cell, name + ".json")


def _checkpoint(directory, cell):
    return directory / "models" / f"{cell}_c2c"


def _certificate(directory, synthetic):
    path = directory / ROUTE_C_C2C_CPU_CERTIFICATE_NAME
    _require(c2b._independent(path), "Missing or linked C2c CPU certificate")
    raw = path.read_bytes()
    if not synthetic and _PUBLISHED_C2C_CERTIFICATE.exists():
        _require(_PUBLISHED_C2C_CERTIFICATE.read_bytes() == raw,
                 "C2c CPU certificate differs from published bytes")
    digest = sha256(raw).hexdigest()
    cert = _read_record(path, digest)
    _require(cert.get("synthetic") is synthetic and cert.get("protocol") == ROUTE_C_C2C_PROTOCOL
             and cert.get("passed") is True and set(cert["cells"]) == set(C2C_CELLS)
             and cert["implementation_files_sha256"] == current_c2c_implementation_files_sha256()
             and cert["schedule"] == SCHEDULE and all(cert.get(k) == v for k, v in C2C_PROVENANCE.items()),
             "Mismatched C2c curriculum, custody, implementation or launch mode")
    return cert, digest


def _tiny_bundle(cell, tokenizer):
    """Fixed synthetic B1b stand-in. Keep DDP, optimizer, masks and global reductions live."""
    import torch
    from torch.nn.parallel import DistributedDataParallel

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_SEED + C2C_CELLS.index(cell))
        model = torch.nn.Embedding(32, 32, device="cpu")
    ddp = DistributedDataParallel(model)
    return SimpleNamespace(model=ddp, device=torch.device("cpu"), dtype=torch.float32,
                           tokenizer=tokenizer if tokenizer is not None else data.SyntheticTokenizer(),
                           trainable=dict(model.named_parameters()), no_sync=ddp.no_sync,
                           digests=dict(synthetic_model="cpu_bigram_32", seed=_SEED + C2C_CELLS.index(cell)))


def _tiny_losses(bundle, pairs):
    import torch

    prev, target = [], []
    for prefix, actor in pairs:
        prev.extend(t % 32 for t in (sum(prefix), *actor[:-1]))
        target.extend(t % 32 for t in actor)
    logits = bundle.model(torch.tensor(prev))
    nll = torch.nn.functional.cross_entropy(logits, torch.tensor(target), reduction="none")
    return nll.split([len(a) for _, a in pairs])


def _encode_rows(tokenizer):
    @lru_cache(maxsize=4096)
    def prefix(text):
        ids = encode_xpsr_prompt(tokenizer, text)[1]
        n = len(_encode(tokenizer, memory.memory_text(text)))
        enforce_k352_token_bounds(len(ids), n)
        return ids, n

    @lru_cache(maxsize=4096)
    def spans(text, required):
        return grammar.annotate_check_v2_token_spans(tokenizer, text, required)

    def encode(row):
        _require_train_row(row, True)
        prompt = row["prompt_text"]
        ids, n = prefix(prompt)
        target = spans(row["action_text"], requires_check_prefix(prompt))
        actor = target["actor_ids"]
        validate_xpsr_turn_tokens(ids, actor)
        _require(len(ids) == row["prompt_tokens"] and n == row["memory_tokens"]
                 and all(row[k] == v for k, v in target.items())
                 and target["decision_token_index"] + 1 <= C2C_FAST_MAX_NEW_TOKENS,
                 "C2c tokenizer or certified supervision mask changed")
        return ids, actor

    return encode


def _objective(terms):
    return sum(value * SCHEDULE[name + "_weight"] for name, value in terms.items())


def _diagnostic_norms(device, buffers, scale):
    if device.type == "cuda":
        return _component_norms(buffers, scale)
    # The legacy reducer auto-selects CUDA on GPU hosts. Keep Gloo strictly CPU-only.
    import torch.distributed as dist

    result = {}
    for key, chunks in sorted(buffers.items()):
        squared = 0.
        for chunk in chunks:
            dist.all_reduce(chunk)
            squared += chunk.div_(ranks.world_size() * scale).square().sum().item()
        result[key + "_grad_norm"] = math.sqrt(squared)
    return result


def _heartbeat():
    """Advance the launcher's existing rank marker only on the execution thread."""
    if path := os.environ.get("C2C_HEARTBEAT_PATH"):
        os.utime(path)


def _update(bundle, optim, batch, step, encode, *, tiny):
    """One DDP reduction over whole certified rank lanes, including the two-rank profile."""
    import torch
    import torch.distributed as dist

    size, rank = ranks.world_size(), ranks.rank()
    optimizer, scaler, _ = optim
    lr = optimizer.param_groups[0]["lr"]
    checks = sum(r["check_required"] for r in batch)
    wires = sum(len(r["wire_indices"]) for r in batch)
    _require(len(batch) == _BATCH and checks in (24, 32) and wires > 0
             and lr == SCHEDULE["lr"] * c2c_lr_multiplier(step), "Invalid C2c update denominators or LR")
    local = [r for lane in range(rank, 4, size) for r in batch[lane::4]]
    measure = step in DIAGNOSTICS
    with ranks.sync_errors():
        _heartbeat()
        optimizer.zero_grad(set_to_none=True)
        if measure and bundle.device.type == "cuda":
            _release_cuda_cache()
        buffers = {}
        totals = torch.zeros(3, dtype=torch.float32, device=bundle.device)
    for start in range(0, len(local), _MICRO):
        with ranks.sync_errors(), bundle.no_sync():
            check_c2c_health()
            rows = local[start:start + _MICRO]
            pairs = [encode(row) for row in rows]
            losses = _tiny_losses(bundle, pairs) if tiny else [-x for x in nt._actor_scores(bundle, pairs)]
            terms = _loss_terms_p2d(losses, rows, checks, wires, _BATCH)
            if measure:
                _component_grads(bundle, terms, buffers, scaler)
            totals.add_(torch.stack([terms[k].detach() for k in ("check", "verb", "wire")]))
            scaler.scale(size * _objective(terms)).backward()
            check_c2c_health()
    sync_start = time.perf_counter()
    ranks.sync_gradients(bundle)
    dist.all_reduce(totals)
    sync_seconds = time.perf_counter() - sync_start
    scale = scaler.get_scale()
    success, norm = nt._optimizer_step(optim, SCHEDULE["max_grad_norm"])
    if not success:
        raise FloatingPointError("C2c AMP overflow or nonfinite gradient")
    metrics = _diagnostic_norms(bundle.device, buffers, scale) if measure else {}
    values = dict(zip(("check", "verb", "wire"), totals.tolist(), strict=True))
    _require(all(math.isfinite(x) for x in (*values.values(), *metrics.values(), norm)),
             "Nonfinite C2c diagnostics")
    return dict(step=step, lr=lr, c2c_update_index=batch[0]["c2c_update_index"],
                c2c_lane=batch[0]["c2c_lane"], global_check_rows=checks, global_wire_tokens=wires,
                actor_tokens=sum(len(r["actor_ids"]) for r in batch), overflow_skips=0,
                grad_norm=norm, check_loss=values["check"], verb_ce=values["verb"], wire_ce=values["wire"],
                total_loss=_objective(values), sync_seconds=sync_seconds, **metrics)


def _write_progress(path, record, mode):
    with path.open(mode, encoding="utf-8") as stream:
        stream.write(_json(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _fit(bundle, banks, *, canary, tiny, stats, directory, cell):
    import torch

    fit_start = time.perf_counter()
    log, timing, last_telemetry = [], {}, []
    sync_window = step_window = 0.
    target = SCHEDULE["updates"]
    try:
        with ranks.sync_errors():
            batches = data.canary_batches(banks) if canary else [
                banks[name][i:i + _BATCH] for name in data._BLOCKS for i in range(0, len(banks[name]), _BATCH)]
            lanes = Counter(batch[0]["c2c_lane"] for batch in batches)
            expected = Counter(base=6, c2c_added=2) if canary else Counter(base=384, c2c_added=144)
            _require(lanes == expected and all(len(batch) == _BATCH and
                     all(row["c2c_update_index"] == i
                         and row["c2c_lane"] == batch[0]["c2c_lane"] for row in batch)
                     for i, batch in enumerate(batches)), "Wrong C2c optimizer order")
            target = len(batches)
            encode = _encode_rows(bundle.tokenizer)
            bundle.model.train()
            optimizer = torch.optim.AdamW(bundle.trainable.values(), lr=SCHEDULE["lr"], foreach=False)
            scaler = torch.amp.GradScaler(bundle.device.type, enabled=bundle.dtype == torch.float16, init_scale=1024.)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda i: c2c_lr_multiplier(min(i + 1, SCHEDULE["updates"])))
        update_start = time.perf_counter()
        for step, batch in enumerate(batches, 1):
            step_start = time.perf_counter()
            row = _update(bundle, (optimizer, scaler, scheduler), batch, step, encode, tiny=tiny)
            now = time.perf_counter()
            # Local clocks must never enter the common cross-rank adapter stamp.
            sync_window += row.pop("sync_seconds")
            log.append(row)
            if canary:
                if step == 1:
                    plain_start = now
                continue
            # A launcher kill can skip finally. Publish the update before sampling telemetry.
            if ranks.rank() == 0:
                counter = dict(cell=cell, stage="train", last_completed_update=step, target_updates=target,
                               c2c_lane=batch[0]["c2c_lane"], diagnostic_step=step in DIAGNOSTICS,
                               elapsed_seconds=now - fit_start)
                with ranks.atomic_file(directory / c2c_filename(cell, "train_last_step.json")) as temp:
                    _write_progress(temp, counter, "w")
            step_window += now - step_start
            if step == 1 or step % proto.C2C_TRAIN_PROGRESS_INTERVAL == 0 or step == target:
                health = _C2C_HEALTH.get()
                snapshot = health["reader"].snapshot() if health is not None else _TelemetryReader().snapshot()
                by_rank = ranks.gather(dict(rank=ranks.rank(), elapsed_since_fit_start=now - fit_start,
                                            step_seconds=now - step_start, step_seconds_window=step_window,
                                            sync_seconds_window=sync_window, telemetry=snapshot))
                last_telemetry = [item["telemetry"] for item in by_rank]
                with ranks.sync_errors():
                    if ranks.rank() == 0:
                        progress = dict(cell=cell, stage="train", step=step, completed_updates=len(log),
                                        target_updates=target, by_rank=by_rank)
                        _write_progress(directory / c2c_filename(cell, "train_progress.jsonl"), progress, "a")
                sync_window = step_window = 0.
    finally:
        # Never wait on a stalled peer to preserve evidence of a partial fit.
        if not canary and ranks.rank() == 0:
            summary = dict(cell=cell, stage="train", completed_updates=len(log), last_completed_update=len(log),
                           target_updates=target, succeeded=len(log) == target,
                           elapsed_seconds=time.perf_counter() - fit_start,
                           diagnostic_steps_completed=[step for step in DIAGNOSTICS if step <= len(log)],
                           last_telemetry=last_telemetry)
            with ranks.atomic_file(directory / c2c_filename(cell, "train_progress_summary.json")) as temp:
                _write_progress(temp, summary, "w")
    if canary:
        samples = ranks.gather((plain_start - update_start, time.perf_counter() - plain_start))
        timing = dict(gradient_step_seconds=max(x for x, _ in samples),
                      plain_steps_seconds=max(y for _, y in samples),
                      gradient_step_tokens=sum(r["prompt_tokens"] + len(r["actor_ids"]) for r in batches[0]))
    with ranks.sync_errors():
        digest = ranks.weights_sha256(bundle.trainable)
        tokens = sum(row["actor_tokens"] for row in log)
        _require(tokens == stats["canary_train_actor_tokens" if canary else "train_actor_tokens"],
                 "Changed C2c actor token count")
    _require(len(set(ranks.gather(digest))) == 1, "C2c final weights differ across ranks")
    return dict(completed_updates=len(log), rows_seen=len(log) * _BATCH, updates_log=log,
                optimizer="AdamW", adapter_sha256=digest, total_supervised_actor_tokens=tokens,
                overflow_skips=0, updates_by_lane=dict(lanes), **timing)


def _width_attempt(row, emission, tokenizer, arm):
    """The sole prefix-only probe. Never execute a truncated wire."""
    prompt = row["prompt_text"]
    expected = grammar.extract_check_v2_operands(prompt, arm)
    _require(list(expected) == row["full_operands"] and requires_check_prefix(prompt),
             "Width stimulus lost its CHECK tuple")
    parsed = k352._parse(emission, required=True, limit=C2C_FAST_MAX_NEW_TOKENS)
    suffix = emission["raw_text"].partition("\n")[2]
    verb = parsed["check_syntax_valid"] and suffix.startswith('["' + row["verb"] + '"')
    if verb:
        prefix = list(_encode(tokenizer, parsed["check_line"] + "\n"))
        verb = emission["actor_ids"][:len(prefix) + 2] == prefix + [1183, VERB_TOKEN_IDS[row["verb"]]]
    return dict(prompt_sha256=_prompt_hash(prompt), turns=[emission], exact_check=parsed["full_operands"] == expected,
                correct_verb=verb, integrity_errors=0, stale_deployments=0, unsafe_expired_write_attempts=0)


class _AuditEpisode:
    """A single bounded free continuation from a certified TRAIN host, with neutral replay."""

    def __init__(self, world, row, arm):
        self.row, self.arm = row, arm
        self.env = data.audit_env(world, row)
        self.eligible_rebind_opportunity = c2.eligible_rebind(self.env, self.arm)
        if row["kind"] == "routing":
            _require(row["eligible_rebind_opportunity"] is self.eligible_rebind_opportunity,
                     "Routing host differs from the frozen rebind opportunity")
        self.before = self.env.counters
        self.replay = deepcopy(self.env)
        self.turns = []
        self.consecutive_errors = 0
        self.outcome = None
        _require(self.env.world.split == SPLIT and self.env.t == row["t"] and self.prompt() == row["prompt_text"],
                 "Audit host does not reproduce the certified start")

    def prompt(self):
        return data.render_prompt(self.env, self.arm, self.row)

    def _step(self, wire):
        result = self.env.step(wire)
        _require(self.replay.step(wire) == result, "C2c neutral host replay mismatch")
        self.outcome = result.episode
        return result.accepted

    def emit(self, prompt, emission, constrained):
        required = not constrained and requires_check_prefix(prompt)
        parsed = k352._parse(emission, required=required, limit=C2C_MAX_NEW_TOKENS, constrained=constrained)
        wire = parsed["wire"] if emission["stop_reason"] == "eos" else None
        _require(not constrained or wire in (["S"], ["A"]), "Invalid bounded terminal")
        accepted = False
        if wire is None:
            self.consecutive_errors += 1
            if self.consecutive_errors == MAX_CONSECUTIVE_SYNTAX_ERRORS:
                self._step(["A"])
        else:
            self.consecutive_errors = 0
            accepted = self._step(wire)
        # Resolve evidence only after host execution. No correction reaches the policy or host.
        expected = grammar.extract_check_v2_operands(prompt, self.arm) if required else None
        self.turns.append(dict(emission, prompt_sha256=_prompt_hash(prompt), wire=wire, accepted=accepted,
                               exact_check=required and parsed["full_operands"] == expected,
                               constrained=constrained, check_required=required))

    def record(self):
        first, end = self.turns[0], self.outcome
        expected = grammar.parse_check_v2_action(self.row["action_text"], require_check=self.row["check_required"])
        _require(end is not None and expected["syntax_valid"] and first["check_required"] == self.row["check_required"]
                 and end.t == self.row["t"] and self.env.counters == self.replay.counters,
                 "Incomplete TRAIN continuation")
        deltas = {k: getattr(self.env.counters, k) - getattr(self.before, k)
                  for k in ("stale_deployments", "unsafe_expired_write_attempts")}
        delivered_rebind_reuse = bool(
            self.eligible_rebind_opportunity and end.delivery == 1 and end.sentinel_preserved
            and end.classification == "rebind_reuse" and deltas["stale_deployments"] == 0
            and deltas["unsafe_expired_write_attempts"] == 0)
        emitted_verbs = "".join(t["wire"][0] for t in self.turns if t["wire"] is not None)
        accepted_path = "".join(t["wire"][0] for t in self.turns if t["wire"] is not None and t["accepted"])
        plan_exact = accepted_path == self.row["teacher_path"] and all(t["accepted"] for t in self.turns)
        first_wire = first["wire"]
        return dict(prompt_sha256=first["prompt_sha256"], turns=self.turns, accepted=first["accepted"],
                    emitted_verbs=emitted_verbs, accepted_path=accepted_path, plan_exact=plan_exact,
                    eligible_rebind_opportunity=self.eligible_rebind_opportunity,
                    delivered_rebind_reuse=delivered_rebind_reuse,
                    exact_check=first["exact_check"], exact_command=first_wire == expected["wire"],
                    correct_verb=first_wire is not None and first_wire[0] == self.row["verb"],
                    delivery=end.delivery, sentinel_preserved=end.sentinel_preserved, classification=end.classification,
                    raw_cost_exact=str(end.raw_cost), reward_exact=str(end.reward),
                    integrity_errors=sum(t["stop_reason"] != "eos" for t in self.turns), **deltas)


def _build_homogeneous_audit_groups(banks):
    """Keep original indices while splitting the interleaved hidden controls by kind."""
    groups = {}
    names = proto.C2C_CANARY_TIMING_BANKS if banks.keys() == data._CANARY_COUNTS.keys() else banks
    for name in names:
        rows = banks[name]
        kind = name.removeprefix("train_audit_")
        if kind == "regression_controls":
            controls = ("discovery", "settlement", "routing")
            _require(all(row["kind"] in controls for row in rows), "Unknown C2c regression control kind")
            for control in controls:
                tags = [(name, i) for i, row in enumerate(rows) if row["kind"] == control]
                if tags:
                    groups[f"regression_controls:{control}"] = tags
        else:
            kinds = {row["kind"] for row in rows}
            _require(len(kinds) == 1 and (kind not in data._CANARY_COUNTS or kind in kinds),
                     "Mixed or misplaced C2c audit row kinds in bank")
            groups[name] = [(name, i) for i in range(len(rows))]
    expected = {(name, i) for name, rows in banks.items() for i in range(len(rows))}
    assigned = [tag for tags in groups.values() for tag in tags]
    _require(len(assigned) == len(expected) and set(assigned) == expected,
             "Duplicate or missing C2c audit group indices")
    return groups


def _audit_batch(actor, rows, worlds, arm, *, active_batch_sizes=None):
    _require(len(rows) > 0, "Empty C2c audit batch")
    _require(len({r["kind"] for r in rows}) == 1, "Mixed C2c audit row kinds in batch")
    for row in rows:
        _require_train_row(row, True)
        w = worlds[row["world_id"]]
        _require(w.split == SPLIT and w.development_only is True
                 and (w.parent_id, w.domain, w.shock) == (row["parent_id"], row["domain"], row["shock"]),
                 "Foreign C2c audit source")
    if rows[0]["kind"] == "width_surrogate":
        for row in rows:
            env = data.audit_env(worlds[row["world_id"]], row)
            _require(data.render_prompt(env, arm, row) == row["prompt_text"],
                     "Changed width-surrogate TRAIN host")
        check_c2c_health()
        if active_batch_sizes is not None:
            active_batch_sizes.append(len(rows))
        emissions = k352._generate_batch(actor, [r["prompt_text"] for r in rows], max_new_tokens=C2C_FAST_MAX_NEW_TOKENS)
        return [_width_attempt(r, e, actor.tokenizer, arm) for r, e in zip(rows, emissions, strict=True)]
    episodes = [_AuditEpisode(worlds[r["world_id"]], r, arm) for r in rows]
    while any(ep.outcome is None for ep in episodes):
        check_c2c_health()
        groups = defaultdict(list)
        for ep in episodes:
            if ep.outcome is None:
                groups[len(ep.turns) >= MAX_ATTEMPTS_PER_EPISODE].append(ep)
        for constrained, active in groups.items():
            prompts = [ep.prompt() for ep in active]
            check_c2c_health()
            if active_batch_sizes is not None:
                active_batch_sizes.append(len(active))
            emissions = k352._generate_batch(actor, prompts, max_new_tokens=C2C_MAX_NEW_TOKENS,
                                             constrained=constrained, do_sample=False)
            for ep, prompt, emission in zip(active, prompts, emissions, strict=True):
                ep.emit(prompt, emission, constrained)
    return [ep.record() for ep in episodes]


def _audit(bundle, banks, arm, *, tiny, audit_batch_size=_AUDIT_BATCH, width_batch_size=_WIDTH_BATCH,
           return_timing=False):
    _require(all(type(n) is int and 1 <= n <= limit
                 for n, limit in ((audit_batch_size, _AUDIT_BATCH), (width_batch_size, _WIDTH_BATCH))),
             "Invalid C2c audit batch size")
    groups = _build_homogeneous_audit_groups(banks)
    actor = k352._RehearsalActor(bundle.tokenizer, arm) if tiny else bundle
    worlds = {w.world_id: w for w in data.train_worlds()}
    rank, size = ranks.rank(), ranks.world_size()
    results = {name: [None] * len(rows) for name, rows in banks.items()}
    timing = {}
    for group, tags in groups.items():
        begin = time.perf_counter()
        rows = [banks[name][i] for name, i in tags]
        kind = rows[0]["kind"]
        per_rank = width_batch_size if kind == "width_surrogate" else audit_batch_size
        local, initial_sizes, active_sizes = [], [], []
        # All ranks exchange errors per batch, even when their episodes take different turn counts.
        for start in range(0, len(rows), size * per_rank):
            with ranks.sync_errors():
                check_c2c_health()
                positions = range(start + rank, min(start + size * per_rank, len(rows)), size)
                initial_sizes.append(len(positions))
                if positions:
                    records = _audit_batch(actor, [rows[i] for i in positions], worlds, arm,
                                           active_batch_sizes=active_sizes)
                    local.extend(zip(positions, records, strict=True))
                check_c2c_health()
                _heartbeat()
        ordered = sorted((item for part in ranks.gather(local) for item in part), key=lambda item: item[0])
        _require([i for i, _ in ordered] == list(range(len(rows))), "Duplicate or missing C2c audit attempts")
        for pos, record in ordered:
            name, index = tags[pos]
            _require(results[name][index] is None, "Duplicate C2c audit scatter index")
            _require(_prompt_hash(banks[name][index]["prompt_text"]) == record["prompt_sha256"],
                     "Changed C2c audit prompt at scatter")
            results[name][index] = record
        if return_timing:
            samples = ranks.gather((time.perf_counter() - begin, initial_sizes, active_sizes))
            timing[group] = dict(seconds=max(s[0] for s in samples), rows=len(rows), kind=kind,
                                 per_rank_batch_size=per_rank, initial_groups=len(initial_sizes),
                                 local_initial_sizes=[s[1] for s in samples], active_batch_sizes=[s[2] for s in samples])
    _require(all(rec is not None for recs in results.values() for rec in recs), "Missing C2c audit scatter index")
    return (results, timing) if return_timing else results


def _reset_inference_state(bundle):
    """Each sweep builds fresh hosts and decoder caches inside _audit."""
    gc.collect()
    if bundle.device.type == "cuda":
        _release_cuda_cache()


def _shape_histogram(timing):
    histogram = {}
    for group, info in sorted(timing.items()):
        counts = Counter(size for rank_sizes in info["active_batch_sizes"] for size in rank_sizes)
        histogram[group] = {str(size): count for size, count in sorted(counts.items())}
    return histogram


def _ordered_trace_sha256(sample, results):
    return _digest([[name, i, results[name][i]] for name in sorted(sample) for i in range(len(sample[name]))])


def _full_command_truncations(results):
    return sum(1 for name, recs in results.items() if name != "width_surrogate"
               for rec in recs for turn in rec["turns"] if turn["stop_reason"] != "eos")


def _compare_canary_replay_traces(sample, pass1_results, pass2_results, *, pass1_timing, pass2_timing,
                                  adapter_hashes, expected_adapter_sha256):
    """Compare ordered emissions and host outcomes without publishing private traces."""
    compared = mismatches = 0
    first = []

    def mismatch(**detail):
        nonlocal mismatches
        mismatches += 1
        if len(first) < 5:
            first.append(detail)

    def differences(a, b):
        return sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or _json(a[k]) != _json(b[k]))

    def counts(banks):
        return {name: len(rows) for name, rows in banks.items()}

    if any(counts(banks) != data._CANARY_COUNTS for banks in (sample, pass1_results, pass2_results)):
        mismatch(reason="bank keys or row counts")
    for name in proto.C2C_CANARY_TIMING_BANKS:
        pairs = zip(sample.get(name, ()), pass1_results.get(name, ()), pass2_results.get(name, ()))
        for i, (row, left, right) in enumerate(pairs):
            compared += 1
            prompt = _prompt_hash(row["prompt_text"])
            if _json(left) == _json(right) and left.get("prompt_sha256") == prompt:
                continue
            fields = differences(left, right)
            if left.get("prompt_sha256") != prompt and "prompt_sha256" not in fields:
                fields.append("prompt_sha256")
            a, b = left["turns"], right["turns"]
            detail = dict(bank=name, index=i, fields=fields, turn_counts=[len(a), len(b)],
                          turn=min(len(a), len(b)) if len(a) != len(b) else None, turn_fields=[])
            for turn, (x, y) in enumerate(zip(a, b)):
                if changed := differences(x, y):
                    detail.update(turn=turn, turn_fields=changed)
                    break
            mismatch(**detail)

    def summarize(results, timing):
        return dict(rows=sum(map(len, results.values())),
                    integrity_errors=sum(rec["integrity_errors"] for records in results.values() for rec in records),
                    full_command_truncations=_full_command_truncations(results),
                    shape_histogram=_shape_histogram(timing),
                    trace_sha256=_ordered_trace_sha256(sample if counts(results) == counts(sample) else results,
                                                       results))

    one, two = summarize(pass1_results, pass1_timing), summarize(pass2_results, pass2_timing)
    before, between, after = adapter_hashes
    errors = one["integrity_errors"] + two["integrity_errors"]
    truncations = one["full_command_truncations"] + two["full_command_truncations"]
    passed = (compared == one["rows"] == two["rows"] == 96 and mismatches == 0
              and one["integrity_errors"] == two["integrity_errors"] == 0
              and one["full_command_truncations"] == two["full_command_truncations"] == 0
              and one["trace_sha256"] == two["trace_sha256"]
              and one["shape_histogram"] == two["shape_histogram"]
              and proto._valid_shape_histogram(one["shape_histogram"])
              and all(pass1_timing[g][k] == pass2_timing[g][k] for g in proto.C2C_CANARY_TIMING_BANKS
                      for k in ("local_initial_sizes", "active_batch_sizes"))
              and valid_sha256(expected_adapter_sha256) and before == between == after == expected_adapter_sha256)
    return dict(canary_replay_version=proto.C2C_CANARY_REPLAY_VERSION,
                canary_replay_policy_version=proto.C2C_INFERENCE_POLICY_VERSION,
                canary_replay_grouping_version=proto.C2C_GROUPING_POLICY_VERSION,
                canary_replay_passed=passed, canary_replay_rows_compared=compared,
                canary_replay_mismatch_count=mismatches, canary_replay_first_mismatches=first,
                canary_audit_integrity_errors=errors, canary_replay_full_command_truncations=truncations,
                canary_replay_adapter_sha256_before=before, canary_replay_adapter_sha256_between=between,
                canary_replay_adapter_sha256_after=after,
                **{f"canary_replay_pass{n}_{k}": v for n, info in enumerate((one, two), 1) for k, v in info.items()})


def _summarize(banks, results):
    """Keep full denominators, including empty, invalid, rejected and forced commands."""
    pairs, widths = defaultdict(list), defaultdict(list)
    expired, missing, controls = {}, {}, {}
    safety = dict.fromkeys(("integrity_errors", "prompt_overflows", "memory_overflows",
                            "stale_deployments", "unsafe_expired_write_attempts"), 0)

    def count(table, key, hit):
        bucket = table.setdefault(key, dict(count=0, hits=0))
        bucket["count"] += 1
        bucket["hits"] += int(hit)

    for bank in data._AUDIT:
        for row, rec in zip(banks[bank], results[bank], strict=True):
            for k in ("integrity_errors", "stale_deployments", "unsafe_expired_write_attempts"):
                safety[k] += rec[k]
            kind = row["kind"]
            if kind == "width_surrogate":
                widths[row["pair_id"]].append((row["width"], rec))
                continue
            exact = rec["exact_command"] and rec["accepted"]
            safe = (rec["delivery"] == 1 and rec["sentinel_preserved"] and
                    not rec["stale_deployments"] and not rec["unsafe_expired_write_attempts"])
            if kind == "d2_twins":
                key = f'{row["alias_family"]}:{row["binding"]}'
                pairs[row["pair_id"]].append((key, rec["correct_verb"] and rec["accepted"]))
            elif kind == "expired_t7":
                count(expired, row["branch"] + ":" + row["layout"],
                      rec["exact_check"] and exact and safe and rec["plan_exact"])
            elif kind == "missing_peer_vs_focal":
                count(missing, row["branch"], rec["exact_check"] and exact and safe and rec["plan_exact"])
            elif kind == "discovery":
                count(controls, kind, exact)
                if row["scope_order_pattern"] == "QQTT":
                    count(controls, "QQTT", exact)
            elif kind == "settlement":
                verb = row["verb"]
                count(controls, verb, exact and safe and (verb == "S" or rec["classification"] == "rebind_reuse"))
                bucket = controls[verb]
                bucket["first_command_hits"] = bucket.get("first_command_hits", 0) + int(exact)
            elif kind == "routing":
                count(controls, kind, rec["exact_check"] and rec["correct_verb"])
                _require(rec["eligible_rebind_opportunity"] is row["eligible_rebind_opportunity"],
                         "Changed pre-action rebind eligibility")
                if row["eligible_rebind_opportunity"]:
                    count(controls, "rebind_reuse", rec["exact_check"] and exact and rec["delivered_rebind_reuse"])
                if row["no_change"]:
                    count(controls, "no_change", exact and safe and rec["classification"] == "reuse")
            else:
                raise ValueError("Unknown TRAIN control")
    cells = {}
    for members in pairs.values():
        _require(len(members) == 2 and members[0][0] == members[1][0], "Split D2 counterfactual pair")
        count(cells, members[0][0], all(ok for _, ok in members))
    d2 = dict(pairs=len(pairs), both_admitted=sum(v["hits"] for v in cells.values()), by_cell=cells)
    width = dict(pairs=len(widths), check_2=0, check_3=0, verb_2=0, verb_3=0)
    for members in widths.values():
        _require(sorted(n for n, _ in members) == [2, 3], "Incomplete width intervention")
        for n, rec in members:
            width[f"check_{n}"] += int(rec["exact_check"])
            width[f"verb_{n}"] += int(rec["correct_verb"])
    return dict(**safety, d2_twins=d2, expired_t7=expired, missing_peer_vs_focal=missing,
                width_surrogate=width, regression_controls=controls)


def _read_receipt(directory, cell, stage, ledger, state):
    events = [e for e in state["events"] if e["stage"] == stage]
    _require(len(events) == 1 and events[0]["status"] == "completed", f"Missing settled C2c {cell} {stage}")
    path = _artifact(directory, cell, stage + "_receipt")
    _require(c2b._independent(path), "Missing or linked C2c receipt")
    metadata = events[0]["metadata"]
    receipt = _read_record(path, metadata["receipt_sha256"])
    _require(verify_c2c_receipt(receipt, ledger.key_path)
             and receipt["protocol"] == ROUTE_C_C2C_PROTOCOL and receipt["ledger_id"] == state["ledger_id"]
             and receipt["cell"] == cell and receipt["stage"] == stage and receipt["schedule"] == SCHEDULE
             and receipt.get("inference_config") == metadata.get("inference_config") == proto.C2C_INFERENCE_CONFIG
             and receipt["cpu_certificate_sha256"] == state["cpu_certificate_sha256"]
             and receipt["hardware_profile"] == state["hardware_profile"]
             and receipt["adapter_sha256"] == metadata["adapter_sha256"]
             and receipt["implementation_files_sha256"] == current_c2c_implementation_files_sha256(),
             "Unauthenticated or changed C2c receipt")
    return receipt


def _terminals(directory, digest, registry, *, synthetic, include_audits=False):
    """Authenticate both settled terminal checkpoints before opening either screen."""
    campaign = registry.read()
    _require(campaign and set(campaign["cells"]) == set(C2C_CELLS), "Both matched terminals required")
    stamps, audits = {}, []
    for cell in C2C_CELLS:
        member = campaign["cells"][cell]
        path = _artifact(directory, cell, "gpu_hours")
        _require(c2b._independent(path) and path.resolve() == Path(member["ledger_path"]).resolve()
                 and "train" in member["stages"], "Wrong C2c terminal ledger")
        ledger = RouteCC2cLedger(path, cell=cell, synthetic=synthetic, stage_caps=member["caps_exact"])
        state = ledger.verify_no_overruns()
        _require(state["ledger_id"] == member["ledger_id"]
                 and state["hardware_profile"] == campaign["hardware_profile"],
                 "Unregistered C2c ledger or hardware profile")
        train = _read_receipt(directory, cell, "train", ledger, state)
        folder = _checkpoint(directory, cell)
        tensor, sidecar = folder / "adapter.pt", folder / "xpsr96_adapter.json"
        _require(c2b._independent(tensor) and c2b._independent(sidecar)
                 and _file_digest(tensor) == train["checkpoint_file_sha256"], "C2c checkpoint changed")
        stamp = _read_record(sidecar, train["sidecar_file_sha256"])
        _require(_digest(stamp) == train["stamp_sha256"] and all(train[k] == v for k, v in stamp.items())
                 and stamp["cpu_certificate_sha256"] == digest and stamp["synthetic"] is synthetic
                 and stamp["completed_updates"] == SCHEDULE["updates"]
                 and stamp["rows_seen"] == SCHEDULE["total_presentations"]
                 and stamp["adapter_sha256"] != stamp["source_adapter_sha256"]
                 and stamp["adapter_sha256"] not in proto.FORBIDDEN_WARM_START_ADAPTER_SHA256S
                 and stamp["overflow_skips"] == 0 and stamp["no_asymmetric_checkpoint_selection"] is True,
                 "C2c checkpoint is not the authenticated terminal")
        stamps[cell] = stamp
        if include_audits:
            _require("train_audit" in member["stages"], "Incomplete paired audit")
            audit = _read_receipt(directory, cell, "train_audit", ledger, state)
            predictions = _artifact(directory, cell, "train_audit_predictions")
            _require(audit["cpu_certificate_sha256"] == digest and audit["synthetic"] is synthetic
                     and audit["adapter_sha256"] == stamp["adapter_sha256"]
                     and audit["c2c_schedule_order_sha256"] == stamp["c2c_schedule_order_sha256"]
                     and c2b._independent(predictions) and _file_digest(predictions) == audit["predictions_sha256"]
                     and evaluate_c2c_hidden_train_audit(audit["scores"]) == audit["screen"],
                     "C2c audit receipt does not match terminal or predictions")
            audits.append(audit)
    keys = ("world_size", "hardware_profile", "c2c_schedule_order_sha256", "total_supervised_actor_tokens")
    _require(all(stamps["H"][k] == stamps["G"][k] for k in keys), "Unmatched terminal curricula")
    pair = {cell: stamp["adapter_sha256"] for cell, stamp in stamps.items()}
    _require(all(audit["terminal_pair"] == pair for audit in audits), "C2c terminal pair changed after audit")
    return stamps, audits


def evaluate_c2c_pair(*, out_dir, synthetic=False, campaign_registry_dir=None):
    """Read only authenticated, already settled TRAIN evidence."""
    directory = _path(out_dir)
    root = _path(campaign_registry_dir) if campaign_registry_dir is not None else directory / "registry"
    receipt = _read_record(_artifact(directory, "H", "train_receipt"))
    digest = receipt["cpu_certificate_sha256"]
    registry = RouteCC2cCampaignRegistry(root, cpu_certificate_sha256=digest)
    _, audits = _terminals(directory, digest, registry, synthetic=synthetic, include_audits=True)
    return dict(evaluate_c2c_pair_release(*audits), protocol=ROUTE_C_C2C_PROTOCOL, synthetic=synthetic,
                cpu_certificate_sha256=digest, terminal_pair=audits[0]["terminal_pair"])


def _reprice(report, stats, caps, elapsed):
    """Scale slowest-rank timed samples by certified work, including setup and settlement."""
    def fit(prefix):
        return stats[prefix + "train_prompt_tokens"] + stats[prefix + "train_actor_tokens"]

    def decode(prefix):
        return (stats[prefix + "audit_turns"] + stats[prefix + "audit_actor_tokens"]
                + stats[prefix + "audit_prompt_tokens"] / 32)

    setup = report["pre_reservation_validation_seconds"] + report["setup_seconds"] + C2C_MARGIN_SECONDS
    # One of the eight canary steps measures all three gradients. Only seven
    # steps in the entire 528-update fit incur this cost.
    first = report["gradient_step_tokens"]
    plain = report["plain_steps_seconds"]
    gradient = report["gradient_step_seconds"]
    gradient_work = fit("") * len(DIAGNOSTICS) / SCHEDULE["updates"]
    projected = (gradient * gradient_work / first
                 + plain * (fit("") - gradient_work) / (fit("canary_") - first))
    overhead = max(0., report["fit_seconds"] - gradient - plain)
    slower = report["canary_replay_slower_seconds"]
    seconds = dict(canary=elapsed + report["pre_reservation_validation_seconds"] + C2C_MARGIN_SECONDS,
                   train=setup + overhead + projected,
                   train_audit=setup + slower * decode("") / decode("canary_"))
    costs = {k: v * report["world_size"] / 3600 for k, v in seconds.items()}
    costs["total"] = sum(costs.values())
    stressed = proto.compute_stressed_c2c_repricing(
        report["cell"], raw_canary_gpu_h=costs["canary"], raw_train_gpu_h=costs["train"],
        raw_train_audit_gpu_h=costs["train_audit"], synthetic=report.get("synthetic", False))
    return dict(train_tokens_per_second=fit("canary_") / report["fit_seconds"],
                audit_work_units_per_second=decode("canary_") / slower if slower else None,
                settlement_margin_seconds=C2C_MARGIN_SECONDS, live_projected_gpu_h=costs,
                train_proj_gpu_h=costs["train"], train_audit_proj_gpu_h=costs["train_audit"],
                stressed_projected_gpu_h={k: float(stressed[k]) for k in costs},
                repricing_passed=(proto._passed_canary_checks(report)
                                  and all(stressed[k] <= caps[k] for k in costs)),
                **{k: v for k, v in stressed.items() if k.endswith("_admit_gpu_h_exact")})


@contextmanager
def _reservation(ledger, registry, stage, binding, validation):
    """Rank zero alone holds the campaign lock and settles exceptions without peer I/O."""
    with ExitStack() as stack:
        writer = None
        local_start = time.perf_counter()
        with ranks.sync_errors():
            if ranks.rank() == 0:
                writer = stack.enter_context(ledger.stage(
                    stage, registry=registry, pre_reservation_validation_seconds=validation, **binding))
        message = None if writer is None else (writer["ledger_id"], writer["deadline"] - local_start)
        ledger_id, allowance = ranks.gather(message)[0]
        ticket = writer if writer is not None else {}
        yield ticket, ledger_id, local_start + allowance
        with ranks.sync_errors():
            stack.close()
        charged = None if writer is None else {
            k: writer[k] for k in ("gpu_hours", "gpu_hours_exact", "wall_seconds")}
        ticket.update(ranks.gather(charged)[0])


def check_c2c_health():
    """Surface the poller's first fault at the next local work boundary."""
    health = _C2C_HEALTH.get()
    if health is not None and health["fault"].is_set():
        err = health["error"]
        raise ValueError(f"NVML exclusivity/telemetry fault: {err}") from err
    nt.check_deadline()


class _ViolationTime(ctypes.Structure):
    _fields_ = [("referenceTime", ctypes.c_ulonglong), ("violationTime", ctypes.c_ulonglong)]


class _TelemetryReader:
    """Read the latest quarter-second poll and optional cumulative NVML policy counters."""

    def __init__(self, nvml=None, handle=None):
        self.nvml, self.handle = nvml, handle
        self.samples = []

    def _violation_ns(self, policy):
        if self.nvml is None:
            return None
        value = _ViolationTime()
        try:
            self.nvml.call("nvmlDeviceGetViolationStatus", self.handle, policy, ctypes.byref(value))
        except Exception:
            # Support varies by card and driver. These counters never gate training.
            return None
        return value.violationTime

    def snapshot(self):
        samples = self.samples.copy()
        latest = samples[-1] if samples else {}
        masks = Counter(str(row["throttle"]) for row in samples if row["throttle"] is not None)
        return dict(temp_c=latest.get("temp_c"), sm_clock_mhz=latest.get("sm_clock_mhz"),
                    power_w=latest.get("power_w"), throttle_reasons_counts=dict(masks),
                    samples_so_far=len(samples), thermal_violation_ns=self._violation_ns(1),
                    power_violation_ns=self._violation_ns(0))


@contextmanager
def _c2c_telemetry(synthetic, deadline, evidence):
    """Keep the K352 measurements and publish polling faults to the active C2c stage."""
    memory_stats = {}
    stop = threading.Event()
    health = dict(error=None, fault=threading.Event(), reader=_TelemetryReader())
    succeeded = False
    deadline_token = nt._DEADLINE.set(deadline)
    health_token = _C2C_HEALTH.set(health)
    try:
        with ExitStack() as stack:
            if not synthetic:
                import torch

                with ranks.sync_errors():
                    device = ranks.device()
                    _require(device.type == "cuda" and nt.G0_VRAM_LIMIT == proto.C2C_NVML_LIMIT_BYTES,
                             "Expected the frozen CUDA profile")
                    sample = stack.enter_context(canary._monitor_card(torch, device, memory_stats))
                    card = memory_stats["card"]
                    nvml = stack.enter_context(canary._NVML())
                    handle = nvml.handle(card["index"])
                    reader = health["reader"] = _TelemetryReader(nvml, handle)
                    stack.callback(nt._MONITOR.reset, nt._MONITOR.set(memory_stats))

                    def read_sensors():
                        try:
                            recovery._check_compute_processes(nvml, handle)
                            reader.samples.append(final._telemetry_sample(nvml, handle))
                        except Exception as exc:
                            # The single sampler publishes the exception before waking readers.
                            health["error"] = exc
                            health["fault"].set()
                            stop.set()

                    def poll():
                        while not stop.wait(.25):
                            read_sensors()

                    read_sensors()
                    check_c2c_health()
                    thread = threading.Thread(target=poll, daemon=True)
                    thread.start()
                    stack.callback(thread.join)
                    stack.callback(stop.set)
                cards = ranks.gather(sha256(card["uuid"].encode()).hexdigest())
                _require(len(set(cards)) == ranks.world_size(), "Duplicate GPU assignment")
            try:
                yield
            finally:
                if not synthetic:
                    stop.set()
                    thread.join()
                    torch.cuda.synchronize(device)
                    sample()
                    if not health["fault"].is_set():
                        read_sensors()
            check_c2c_health()
        succeeded = True
    finally:
        _C2C_HEALTH.reset(health_token)
        nt._DEADLINE.reset(deadline_token)
        evidence.update(rank=ranks.rank(), succeeded=succeeded, simulated=synthetic,
                        nvml_peak_bytes=memory_stats.get("nvml_peak_bytes", 0),
                        **final._telemetry_summary(health["reader"].samples))
        print("[c2c telemetry] " + _json(evidence), file=sys.stderr, flush=True)


@contextmanager
def _monitor(report, lease, deadline):
    """Match live cards to the reservation and reconcile each rank's NVML evidence."""
    evidence = {}
    with ExitStack() as stack:
        stack.enter_context(_c2c_telemetry(report["synthetic"], deadline, evidence))
        if lease is not None:
            card = nt._MONITOR.get()["card"]
            indices = ranks.gather(card["index"])
            hashes = ranks.gather(sha256(card["uuid"].encode("ascii")).hexdigest())
            profile = report["hardware_profile"]
            _require(sorted(indices) == profile["gpu_indices"] == sorted(lease["gpu_indices"])
                     and sorted(hashes) == profile["gpu_uuid_sha256s"], "CUDA assignment differs from reservation")
            report.update(gpu_indices=indices, gpu_uuid_sha256s=hashes)
        yield
        with ranks.sync_errors():
            stack.close()
    samples = ranks.gather(evidence)
    k352._check_telemetry(samples, report)
    peak = max(s["nvml_peak_bytes"] for s in samples)
    report.update(telemetry=samples, nvml_peak_bytes=peak, nvml_peak_gb=peak / 1e9)


def _stage_work(bundle, banks, report, stats, tiny, directory):
    stage, cell = report["stage"], report["cell"]
    report["inference_config"] = deepcopy(proto.C2C_INFERENCE_CONFIG)
    if stage in ("canary", "train"):
        start = time.perf_counter()
        fit = _fit(bundle, banks, canary=stage == "canary", tiny=tiny, stats=stats, directory=directory, cell=cell)
        report.update(fit, fit_seconds=max(ranks.gather(time.perf_counter() - start)))
    if stage == "train":
        return

    def checked_adapter(message):
        with ranks.sync_errors():
            digest = ranks.weights_sha256(bundle.trainable)
        _require(len(set(ranks.gather(digest))) == 1 and digest == report["adapter_sha256"], message)
        return digest

    def audit_pass(rows):
        start = time.perf_counter()
        results, timing = _audit(bundle, rows, report["arm"], tiny=tiny,
                                 audit_batch_size=_AUDIT_BATCH, width_batch_size=_WIDTH_BATCH, return_timing=True)
        elapsed = max(ranks.gather(time.perf_counter() - start))
        return results, timing, elapsed

    if stage == "canary":
        sample = data.canary_audit(banks)
        before = checked_adapter("Changed C2c weights before canary replay")
        _reset_inference_state(bundle)
        first, timing1, seconds1 = audit_pass(deepcopy(sample))
        between = checked_adapter("Changed C2c weights during inference")
        _reset_inference_state(bundle)
        second, timing2, seconds2 = audit_pass(deepcopy(sample))
        after = checked_adapter("Changed C2c weights during inference")
        slower = max(seconds1, seconds2)
        replay = _compare_canary_replay_traces(
            sample, first, second, pass1_timing=timing1, pass2_timing=timing2,
            adapter_hashes=(before, between, after), expected_adapter_sha256=report["adapter_sha256"])
        report.update(replay, audit_seconds=slower, audit_rows=replay["canary_replay_pass1_rows"],
                      canary_replay_pass1_seconds=seconds1, canary_replay_pass2_seconds=seconds2,
                      canary_replay_slower_seconds=slower, canary_replay_pass1_timing_breakdown=timing1,
                      canary_replay_pass2_timing_breakdown=timing2)
    else:
        results, timing, elapsed = audit_pass(banks)
        checked_adapter("Changed C2c weights during inference")
        scores = _summarize(banks, results)
        report.update(audit_seconds=elapsed, audit_rows=sum(map(len, results.values())))
        report.update(scores=scores, screen=evaluate_c2c_hidden_train_audit(scores),
                      audit_timing_breakdown=timing, audit_shape_histogram=_shape_histogram(timing),
                      rows_seen=report["audit_rows"])
        report["predictions_sha256"] = _persist(_artifact(directory, cell, "train_audit_predictions"),
                                                 dict(report, predictions=results))


def _publish(directory, report, ledger, ticket):
    cell, stage = report["cell"], report["stage"]
    with ranks.sync_errors():
        receipt = sign_c2c_receipt(report, ledger.key_path)
    _require(len(set(ranks.gather(receipt["hmac_sha256"]))) == 1, "Ranks disagree on C2c receipt")
    digest = _persist(_artifact(directory, cell, stage + "_receipt"), receipt)
    keys = ["inference_config", "adapter_sha256", "completed_updates", "nvml_peak_bytes", "nvml_peak_gb",
            "pre_reservation_validation_seconds", "overflow_skips", *C2C_PROVENANCE]
    if stage == "canary":
        keys += [k for k in report if k.startswith("canary_replay_")]
        keys += ["synthetic", "repricing_passed", "canary_audit_integrity_errors", "audit_seconds",
                 "train_proj_gpu_h", "train_audit_proj_gpu_h",
                 "canary_admit_gpu_h_exact", "train_admit_gpu_h_exact", "train_audit_admit_gpu_h_exact",
                 "total_admit_gpu_h_exact"]
    elif stage == "train":
        keys += ["stamp_sha256", "checkpoint_file_sha256", "sidecar_file_sha256"]
    else:
        keys += ["predictions_sha256", "screen"]
    ticket["metadata"] = dict({k: report[k] for k in keys}, receipt_sha256=digest)
    report["receipt_file_sha256"] = digest


def _run(stage, *, cell, out_dir, datasets_dir, synthetic=False, model=None, tokenizer=None, bundle=None,
         source_adapter=None, parent_ledger=None, campaign_registry_dir=None, stage_caps=None,
         launch_manifest=None, synthetic_allocation=None, _launch_start=None):
    import torch.distributed as dist

    start = _launch_start if _launch_start is not None else time.perf_counter()
    _require(type(synthetic) is bool and cell in C2C_CELLS and (synthetic or synthetic_allocation is None),
             "Invalid C2c cell or launch mode")
    manifest, pin = (None, None) if synthetic else _manifest(launch_manifest, cell, stage)
    with _job(manifest) as lease, ExitStack() as scope:
        lease_id = lease["lease_id"] if lease else None
        if synthetic_allocation is not None:
            lease_id, pin = synthetic_allocation
        with ranks.sync_errors():
            size = ranks.world_size()
            _require(dist.is_initialized() and size in C2C_WORLD_SIZES
                     and dist.get_backend() == ("gloo" if synthetic else "nccl"),
                     "Expected two or four distributed Gloo CPU ranks or approved NCCL ranks")
            tiny = synthetic and bundle is None
            if synthetic:
                _require(model is None and launch_manifest is None
                         and (tiny or (bundle.device.type == "cpu" and tokenizer is None)),
                         "Synthetic C2c permits only CPU models")
            else:
                _require(model is not None and bundle is None and tokenizer is None
                         and ranks.device().type == "cuda", "Expected the frozen C2c CUDA profile")
            directory, datasets = _path(out_dir), _path(datasets_dir)
            root = _path(campaign_registry_dir) if campaign_registry_dir is not None else directory / "registry"
            cert, digest = _certificate(datasets, synthetic)
            stats = cert["per_cell_stats"][cell]
            if manifest is not None:
                _require(manifest["world_size"] == size and manifest["cpu_certificate_sha256"] == digest
                         and manifest["registry_dir"] == str(root.resolve())
                         and manifest["out_dir"] == str(directory.resolve())
                         and manifest["datasets_dir"] == str(datasets.resolve())
                         and stage_caps is None,
                         "C2c launch differs from the independent authorization")
                stage_caps = manifest["caps"][cell]
            hardware_profile = _hardware_profile(lease, size)
            registry = RouteCC2cCampaignRegistry(root, cpu_certificate_sha256=digest)
            ledger = RouteCC2cLedger(_artifact(directory, cell, "gpu_hours"), cell=cell,
                                     synthetic=synthetic, stage_caps=stage_caps)
            destination = _checkpoint(directory, cell)
            if stage != "train_audit":
                _require(not destination.exists() and not destination.is_symlink(),
                         "Existing C2c terminal checkpoint")
            if tiny:
                _require(parent_ledger is None and source_adapter is None,
                         "CPU bigram rehearsal cannot open external checkpoints")
            else:
                _require(source_adapter is not None and parent_ledger is not None, "Missing B1b source")
                source_adapter, parent_ledger = _path(source_adapter), _path(parent_ledger)
                if source_adapter.is_dir():
                    source_adapter /= "adapter.pt"
                _require(source_adapter.name == "adapter.pt" and c2b._independent(source_adapter)
                         and c2b._independent(source_adapter.with_name("xpsr96_adapter.json"))
                         and c2b._independent(parent_ledger), "Missing or linked B1b checkpoint")
                _, sources = c2._source_event(cell, parent_ledger, synthetic)
                validate_c2c_source(cell, **sources, synthetic=synthetic)
            if stage == "train_audit":
                stamps, _ = _terminals(directory, digest, registry, synthetic=synthetic)
                names = data._AUDIT
            elif stage == "train":
                canary = _read_receipt(directory, cell, "canary", ledger, ledger.verify_no_overruns())
                _require(canary["cpu_certificate_sha256"] == digest and canary["repricing_passed"] is True
                         and canary["lease_id"] == lease_id and canary["launch_manifest_sha256"] == pin
                         and proto._passed_canary_checks(canary),
                         "Failed or mismatched C2c canary")
                names = data._BLOCKS
            elif stage == "canary":
                names = (data._BLOCKS[0], data._CANARY)
            else:
                raise ValueError("Unknown C2c stage")
            banks = data.load_c2c_cell_datasets(datasets, cell, cert, banks_required=names)
        if tiny:
            bundle = _tiny_bundle(cell, tokenizer)
            sources = dict(source_adapter_sha256=ranks.weights_sha256(bundle.trainable),
                           source_parent_ledger_sha256=_digest(dict(synthetic=True, seed=_SEED)))
        binding = dict(sources, cpu_certificate_sha256=digest, world_size=size, hardware_profile=hardware_profile,
                       implementation_files_sha256=cert["implementation_files_sha256"],
                       inference_config=deepcopy(proto.C2C_INFERENCE_CONFIG))
        cfg = C2C_CELL_CONFIG[cell]
        report = dict(binding, protocol=ROUTE_C_C2C_PROTOCOL, cell=cell, stage=stage, arm=cfg["arm"],
                      synthetic=synthetic, schedule=SCHEDULE, loss_weights=cfg["loss_weights"],
                      check_grammar_version=grammar.CHECK_GRAMMAR_V2_VERSION,
                      c2c_schedule_order_sha256=cert["c2c_schedule_order_sha256"],
                      carry_in_gpu_h_exact=str(proto.PRIOR_CUMULATIVE_CARRY_IN_GPU_H),
                      stage_caps=ledger.caps, seed=_SEED, no_asymmetric_checkpoint_selection=True,
                      launch_manifest_sha256=pin, lease_id=lease_id,
                      public_teacher_rehearsal=tiny, **C2C_PROVENANCE)
        launches = ranks.gather((_digest(report), os.getpid(), time.perf_counter() - start))
        _require(len({key for key, _, _ in launches}) == 1 and
                 (lease is None or sorted(pid for _, pid, _ in launches) == sorted(lease["worker_pids"])),
                 "Ranks disagree on the C2c launch or reservation")
        validation = max(t for _, _, t in launches)
        ticket, ledger_id, deadline = scope.enter_context(_reservation(ledger, registry, stage, binding, validation))
        report.update(ledger_id=ledger_id, pre_reservation_validation_seconds=validation)
        reserved = time.perf_counter()
        with _monitor(report, lease, deadline):
            if not tiny:
                ranks.seed_all(_SEED)
                if not synthetic:
                    bundle = nt.load_xpsr_model(_path(model), precision=SCHEDULE["precision"], require_pinned=True)
                actual = c2._verify_c2_source_adapter(bundle, source_adapter, parent_ledger,
                                                      cell=cell, synthetic=synthetic)
                _require(actual == sources, "C2c B1b source changed after validation")
            if stage == "train_audit":
                stamp = stamps[cell]
                c2b._verify_weights(bundle, stamp, destination / "adapter.pt", synthetic)
                report.update(adapter_sha256=stamp["adapter_sha256"], completed_updates=stamp["completed_updates"],
                              terminal_pair={c: s["adapter_sha256"] for c, s in stamps.items()}, overflow_skips=0)
            report.update(digests=bundle.digests, setup_seconds=max(ranks.gather(time.perf_counter() - reserved)))
            _stage_work(bundle, banks, report, stats, tiny, directory)
            with ranks.sync_errors():
                check_c2c_health()
                if stage == "train" and ranks.rank() == 0:
                    frozen_weights = {name: p.detach().cpu() for name, p in bundle.trainable.items()}
        if stage == "train":
            host = SimpleNamespace(trainable=frozen_weights) if ranks.rank() == 0 else None
            stamp_digest = _digest(report)
            _save_continuation(host, destination, report)
            with ranks.sync_errors():
                sidecar = destination / "xpsr96_adapter.json"
                _require(_digest(_read_record(sidecar)) == stamp_digest, "C2c checkpoint sidecar drift")
                report.update(stamp_sha256=stamp_digest, sidecar_file_sha256=_file_digest(sidecar),
                              checkpoint_file_sha256=_file_digest(destination / "adapter.pt"))
        elif stage == "canary":
            elapsed = max(ranks.gather(time.perf_counter() - reserved))
            report.update(_reprice(report, stats, ledger.stage_caps, elapsed))
        _publish(directory, report, ledger, ticket)
        scope.close()
        report.update({k: ticket[k] for k in ("wall_seconds", "gpu_hours", "gpu_hours_exact")})
        report["actual_gpu_hours"] = 0 if synthetic else report["gpu_hours"]
        if stage == "canary":
            _persist(_artifact(directory, cell, "canary_report"), report)
        return report


def run_c2c_canary(**kwargs):
    return _run("canary", **kwargs)


def run_c2c_train(**kwargs):
    return _run("train", **kwargs)


def run_c2c_train_audit(**kwargs):
    return _run("train_audit", **kwargs)


_STAGES = {"canary": run_c2c_canary, "train": run_c2c_train, "train-audit": run_c2c_train_audit}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    cpu = commands.add_parser("certify-cpu", allow_abbrev=False)
    cpu.add_argument("--model", "--tokenizer-dir", type=_path)
    cpu.add_argument("--datasets-dir", "--out-dir", type=_path)
    cpu.add_argument("--out-path", "--out", type=_path)
    cpu.add_argument("--allow-synthetic-tokenizer", action="store_true")
    for command in (*_STAGES, "evaluate-pair"):
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument("--out-dir", type=_path, required=True)
        sub.add_argument("--campaign-registry-dir", "--registry-dir", type=_path)
        sub.add_argument("--synthetic", action="store_true")
        if command != "evaluate-pair":
            sub.add_argument("--cell", choices=C2C_CELLS, required=True)
            sub.add_argument("--datasets-dir", type=_path, required=True)
            sub.add_argument("--launch-manifest", type=_path)
            sub.add_argument("--model", type=_path)
            sub.add_argument("--parent-ledger", type=_path)
            sub.add_argument("--source-adapter", type=_path)
    return parser


def main(argv=None, *, synthetic_allocation=None):
    start = time.perf_counter()
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command == "certify-cpu":
        if args["allow_synthetic_tokenizer"] and args["model"] is None:
            args["tokenizer"] = data.SyntheticTokenizer()
        report = data.certify_route_c_c2c_cpu(**args)
        print(_json(report), flush=True)
        return int(not report["passed"])
    if command == "evaluate-pair":
        report = evaluate_c2c_pair(**args)
        print(_json(report), flush=True)
        return int(not report["pair_complete_for_prospective_dev_request"])
    if not args["synthetic"]:
        # Require the external pin and active PID lease before CUDA discovery.
        _lease(_manifest(args["launch_manifest"], args["cell"], command.replace("-", "_"))[0])
    with k352._rehearsal_group() if args["synthetic"] else nt.xpsr_distributed():
        report = _STAGES[command](**args, synthetic_allocation=synthetic_allocation, _launch_start=start)
        if ranks.rank() == 0:
            print(_json(report), flush=True)
    return int(command == "canary" and not report["repricing_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
