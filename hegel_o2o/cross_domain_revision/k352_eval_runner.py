"""CPU certification and evaluation of the three frozen K=352 actors.

Production requires an independently published SHA-256 pin for the launch
manifest. This phase supplies no pin. A rehearsal uses only public prompts
and a deterministic CPU actor. Its registry and receipts cannot qualify a
production run.

The manifest binds protocol, gpu_execution_authorized, world_size, the CPU
certificate, implementation and bank digests, canonical directory digests,
and the three adapter identities returned by verify_frozen_adapter. The
launcher records one JSONL row per new attempt, including failed attempts.
Seal the launcher's final log digest with seal-outer-log before production replay.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

from .. import _g1_training as ranks, canary
from . import families, k352_eval_data as data, memory, neural_train as inference
from . import route_c_c2b_final_eval as final, route_c_c2b_recovery as recovery
from . import route_c_c2b_runner as c2b
from .check_grammar_v2 import (
    CHECK_GRAMMAR_V2_VERSION, extract_check_v2_operands, format_check_v2_action,
    parse_check_v2_action, score_check_v2_operands,
)
from .k352_eval_protocol import (
    FROZEN_C2_CERTIFICATE_SHA256, FROZEN_C2B_CERTIFICATE_SHA256, K352_CPU_CERTIFICATE_NAME,
    K352_ERROR_KEYS, K352_EVAL_PROTOCOL, K352_FAST_MAX_NEW_TOKENS, K352_FROZEN_ADAPTERS,
    K352_MAX_NEW_TOKENS, K352_NVML_LIMIT_BYTES, K352_PRIMARY_CELLS, K352EvalLedger,
    K352EvalRegistry, assert_k352_world_custody, compute_dev_sensitivity_tables,
    current_k352_eval_implementation_files_sha256, enforce_k352_token_bounds, evaluate_k352_dev_gates,
)
from .neural_cli import _path
from .neural_data import _digest, _json
from .neural_protocol import (
    LOCKED_G0_DIGESTS, XpsrNeuralSession, _encode, encode_xpsr_prompt, load_xpsr_tokenizer,
    valid_sha256,
)
from .route_b_data import B1bPublicTeacher
from .route_c_data import VAL_SEED, VAL_SPLIT, generate_c3p1_val_worlds
from .route_c_p2_data import VERB_TOKEN_IDS, requires_check_prefix
from .route_c_p2_protocol import _read_record
from .route_c_p2_runner import _file_digest, _prompt_hash, _write_artifact
from .types import COSTS, H, LAMBDA_C


_DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
_LAUNCH_PIN = _DOCS / "xpsr96_k352_eval_launch_manifest.sha256"
_WIDTH = "width_surrogate_eval"
_LAYOUTS = ("std", "reord")
_DEV = tuple(f"dev_{layout}_{mode}" for mode in ("ordinary", "clean_prefix") for layout in _LAYOUTS)
# Match C2b's four closed trajectories or eight one-turn diagnostic prompts.
_BATCH = 4
_ZERO = dict.fromkeys(K352_ERROR_KEYS, 0)


def _require(test, message):
    if not test:
        raise ValueError(message)


def _bank(stage):
    return "width_surrogate" if stage == _WIDTH else stage


def _authorized_manifest(launch_manifest):
    """No command-line flag, user-supplied hash or CPU certificate grants authority."""
    _require(launch_manifest is not None and c2b._independent(_LAUNCH_PIN),
             "GPU execution is held without an independently pinned launch manifest")
    digest = _LAUNCH_PIN.read_text(encoding="ascii").strip()
    path = _path(launch_manifest)
    _require(valid_sha256(digest) and c2b._independent(path), "Invalid launch manifest or pin")
    manifest = _read_record(path, digest)
    _require(manifest.get("protocol") == K352_EVAL_PROTOCOL
             and manifest.get("gpu_execution_authorized") is True
             and manifest.get("world_size") in (2, 4) and type(manifest["world_size"]) is int,
             "GPU execution is not authorized for this protocol")
    return manifest, digest


def verify_frozen_adapter(cell, stamp, checkpoint_file_sha256):
    """Check the public identity, canonical stamp and serialized tensor file separately."""
    _require(cell in K352_PRIMARY_CELLS and isinstance(stamp, dict), "Invalid frozen adapter")
    frozen = K352_FROZEN_ADAPTERS[cell]
    source = FROZEN_C2_CERTIFICATE_SHA256 if cell == "C" else FROZEN_C2B_CERTIFICATE_SHA256
    _require(stamp.get("adapter_sha256") == frozen["adapter_sha256"]
             and stamp.get("arm") == frozen["arm"] and stamp.get("cell") == cell
             and stamp.get("protocol") == frozen["source_protocol"]
             and stamp.get("cpu_certificate_sha256") == source and stamp.get("synthetic") is False
             and stamp.get("digests") == LOCKED_G0_DIGESTS and valid_sha256(checkpoint_file_sha256),
             "Frozen adapter or source certificate mismatch")
    if cell in ("H", "G"):
        _require(frozen["checkpoint_file_sha256"] == checkpoint_file_sha256
                 and frozen["stamp_sha256"] == _digest(stamp), "Frozen checkpoint or stamp mismatch")
    return dict(adapter_sha256=stamp["adapter_sha256"], checkpoint_file_sha256=checkpoint_file_sha256,
                stamp_sha256=_digest(stamp))


def _checkpoint(adapters_dir, cell):
    _require(adapters_dir is not None, "Frozen adapter directory required")
    directory = _path(adapters_dir) / (f"{cell}_c2b" if cell != "C" else "C_c2")
    path, sidecar = directory / "adapter.pt", directory / "xpsr96_adapter.json"
    _require(c2b._independent(path) and c2b._independent(sidecar), "Missing or linked frozen checkpoint")
    stamp = _read_record(sidecar)
    return path, stamp, verify_frozen_adapter(cell, stamp, _file_digest(path))


@dataclass(frozen=True)
class _Campaign:
    ledger: K352EvalLedger
    banks: dict
    binding: dict
    checkpoints: dict

    def identity(self, cell, stage):
        return dict(self.binding, cell=cell, bank=stage, arm=K352_FROZEN_ADAPTERS[cell]["arm"],
                    adapter_sha256=K352_FROZEN_ADAPTERS[cell]["adapter_sha256"],
                    max_new_tokens=K352_FAST_MAX_NEW_TOKENS if stage == _WIDTH else K352_MAX_NEW_TOKENS,
                    batch_size=_BATCH * (2 if stage == _WIDTH else 1), do_sample=False,
                    confirm_worlds_generated=0, rloo_updates=0)


def _campaign(*, datasets_dir, out_dir, synthetic, launch_manifest, adapters_dir, registry_dir, replay=False):
    _require(type(synthetic) is bool, "Invalid evaluation mode")
    if synthetic:
        _require(launch_manifest is None and adapters_dir is None, "Rehearsals cannot open production adapters")
        size = (K352EvalRegistry.stored_world_size(datasets_dir, registry_dir=registry_dir, synthetic=True)
                if replay else ranks.world_size())
        manifest_sha = _digest(dict(synthetic=True, protocol=K352_EVAL_PROTOCOL, world_size=size))
    else:
        manifest, manifest_sha = _authorized_manifest(launch_manifest)
        size = manifest["world_size"]
        _require(registry_dir is None, "Production registry location is fixed")
    _require(size in (2, 4) and (replay or ranks.world_size() == size), "Expected two or four matched ranks")
    directory, out = _path(datasets_dir), _path(out_dir)
    _require(out.resolve() != _DOCS and _DOCS not in out.resolve().parents,
             "Evaluation outputs cannot be written to certified documentation")
    path = directory / K352_CPU_CERTIFICATE_NAME
    _require(c2b._independent(path), "Missing or linked K352 CPU certificate")
    digest = _file_digest(path)
    cert = _read_record(path, digest)
    implementation = current_k352_eval_implementation_files_sha256()
    _require(cert.get("protocol") == K352_EVAL_PROTOCOL and cert.get("passed") is True
             and cert.get("implementation_files_sha256") == implementation and len(implementation) == 26
             and cert.get("gpu_execution_authorized") is False
             and all(type(cert.get(k)) is int and cert[k] == 0 for k in
                     ("dev_model_inferences", "confirm_worlds_generated", "rloo_updates"))
             and CHECK_GRAMMAR_V2_VERSION == "check_v2_2_3_digit", "Invalid K352 CPU certificate or closure")
    datasets = {cell: {name: entry["sha256"] for name, entry in banks.items()}
                for cell, banks in cert["datasets"].items()}
    provenance = dict(cpu_certificate_sha256=digest, implementation_files_sha256=implementation,
                      dataset_sha256s=datasets)
    checkpoints = {}
    if not synthetic:
        _require(cert.get("full_population") is True and cert.get("pinned_tokenizer") is True,
                 "Production requires complete pinned CPU evidence")
        for suffix, expected in (("c2", FROZEN_C2_CERTIFICATE_SHA256), ("c2b", FROZEN_C2B_CERTIFICATE_SHA256)):
            _read_record(_DOCS / f"xpsr96_route_c_{suffix}_cpu_certificate.json", expected)
        checkpoints = {cell: _checkpoint(adapters_dir, cell) for cell in K352_PRIMARY_CELLS}
        expected = dict(provenance, adapters={cell: value[2] for cell, value in checkpoints.items()},
                        datasets_dir_sha256=_digest(str(directory.resolve())),
                        out_dir_sha256=_digest(str(out.resolve())))
        _require(all(manifest.get(k) == v for k, v in expected.items()), "Launch evidence differs from pin")
    banks = data.load_k352_eval_banks(directory, cert)
    _require(set(banks) == set(K352_PRIMARY_CELLS)
             and all(set(b) == {"width_surrogate", *_DEV} and all(b.values()) for b in banks.values()),
             "Incomplete K352 evaluation datasets")
    if not synthetic:
        _require(all(len(rows) == (448 if name == "width_surrogate" else 96)
                     for b in banks.values() for name, rows in b.items()), "Incomplete production census")
    registry = K352EvalRegistry(datasets_dir=directory, out_dir=out, manifest_sha256=manifest_sha,
                                certificate_sha256=digest, world_size=size, synthetic=synthetic,
                                registry_dir=registry_dir)
    binding = dict(protocol=K352_EVAL_PROTOCOL, synthetic=synthetic, world_size=size,
                   manifest_sha256=manifest_sha, **provenance)
    return _Campaign(K352EvalLedger(registry), banks, binding, checkpoints)


def _population(stage, rows):
    width = stage == _WIDTH
    worlds = generate_c3p1_val_worlds(16, VAL_SEED) if width else families.generate_xpsr96_worlds()
    by_id = {w.world_id: w for w in worlds}
    for row in rows:
        world = by_id.get(row["world_id"])
        _require(world is not None and world.parent_id == row["parent_id"]
                 and world.split == row["split"] == (VAL_SPLIT if width else "xpsr96_dev")
                 and world.shock == row["shock"] and world.domain == row["domain"], "Foreign evaluation row")
        assert_k352_world_custody(world, allow_dev=not width)
        if not width:
            _require(stage == f"dev_{row['layout']}_{row['mode']}", "DEV battery mismatch")
    if not width:
        _require(len({row["world_id"] for row in rows}) == len(rows), "Duplicate DEV world")
    return by_id


@contextmanager
def _telemetry(synthetic, deadline, evidence):
    """Flush each rank's own final sample even if a peer cannot reach a collective."""
    samples, memory_stats, failures = [], {}, []
    stop = threading.Event()
    succeeded = False
    deadline_token = inference._DEADLINE.set(deadline)
    try:
        with ExitStack() as stack:
            if not synthetic:
                import torch

                with ranks.sync_errors():
                    device = ranks.device()
                    _require(device.type == "cuda" and inference.G0_VRAM_LIMIT == K352_NVML_LIMIT_BYTES,
                             "Expected the frozen CUDA profile")
                    sample = stack.enter_context(canary._monitor_card(torch, device, memory_stats))
                    card = memory_stats["card"]
                    nvml = stack.enter_context(canary._NVML())
                    handle = nvml.handle(card["index"])
                    stack.callback(inference._MONITOR.reset, inference._MONITOR.set(memory_stats))

                    def read_sensors():
                        recovery._check_compute_processes(nvml, handle)
                        samples.append(final._telemetry_sample(nvml, handle))

                    def poll():
                        try:
                            while not stop.wait(.25):
                                read_sensors()
                        except Exception as exc:
                            failures.append(exc)

                    read_sensors()
                    thread = threading.Thread(target=poll, daemon=True)
                    thread.start()
                    stack.callback(thread.join)
                    stack.callback(stop.set)
                # Only the digest is used to detect duplicate physical assignments.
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
                    read_sensors()
            _require(not failures, "NVML sampling failed")
            inference.check_deadline()
        succeeded = True
    finally:
        inference._DEADLINE.reset(deadline_token)
        evidence.update(rank=ranks.rank(), succeeded=succeeded, simulated=synthetic,
                        nvml_peak_bytes=memory_stats.get("nvml_peak_bytes", 0),
                        **final._telemetry_summary(samples))
        print("[k352 telemetry] " + _json(evidence), file=sys.stderr, flush=True)


def _check_telemetry(rows, binding):
    _require(len(rows) == binding["world_size"], "Incomplete K352 rank telemetry")
    for rank, row in enumerate(rows):
        peak = row["nvml_peak_bytes"]
        _require(row["rank"] == rank and row["succeeded"] is True
                 and row["simulated"] is binding["synthetic"] and type(peak) is int
                 and (peak == 0 if binding["synthetic"] else
                      0 < peak <= K352_NVML_LIMIT_BYTES and row["samples"] > 0),
                 "Invalid K352 NVML evidence or memory limit exceeded")


class _RehearsalTokenizer:
    """Offline proxy preserving the CHECK newline, command opener and decision IDs."""

    _pieces = re.compile(r'\["| ?[A-Za-z?]{1,2}|[0-9]{1,3}|[^\w\s]{1,3}|.', re.DOTALL)
    _special = {'["': 1183, **VERB_TOKEN_IDS}

    def encode(self, text, *, add_special_tokens=False):
        return [self._special.get(piece, 2048 + int.from_bytes(piece.encode("ascii"), "big"))
                for piece in self._pieces.findall(text)]


@dataclass(frozen=True)
class _RehearsalActor:
    """A CPU-only public policy, with no access to reference rows or private state."""

    tokenizer: object
    arm: str

    def generate(self, prompts, limit, constrained):
        teacher = B1bPublicTeacher(self.arm)
        for prompt in prompts:
            if constrained:
                yield dict(raw_text='["S"]', stop_reason="eos", actor_tokens=0, actor_ids=[])
                continue
            text = format_check_v2_action(prompt, teacher.act(prompt), self.arm)
            if limit == K352_FAST_MAX_NEW_TOKENS:
                # Include the closing quote even when the payload is truncated.
                head, sep, command = text.partition("\n")
                text = head + sep + command[:4]
                stop = "max_new_tokens"
            else:
                stop = "eos"
            actor_ids = list(self.tokenizer.encode(text, add_special_tokens=False))
            _require(0 < len(actor_ids) <= limit, "Rehearsal action exceeds the generation cap")
            yield dict(raw_text=text, stop_reason=stop, actor_tokens=len(actor_ids), actor_ids=actor_ids)


def _check_prompt(tokenizer, prompt):
    prefix = encode_xpsr_prompt(tokenizer, prompt)[1]
    # Even a fast diagnostic must fit with the full 128-token execution reserve.
    enforce_k352_token_bounds(len(prefix), len(_encode(tokenizer, memory.memory_text(prompt))))


def _generate_batch(actor, prompts, *, max_new_tokens, constrained=False, do_sample=False):
    _require(do_sample is False, "Only deterministic greedy decoding is allowed")
    inference.check_deadline()
    for prompt in prompts:
        _check_prompt(actor.tokenizer, prompt)
    if isinstance(actor, _RehearsalActor):
        return list(actor.generate(prompts, max_new_tokens, constrained))
    if constrained:
        return [dict(raw_text=_json(wire), stop_reason="eos", actor_tokens=0, actor_ids=[])
                for wire in inference.xpsr_choose_terminal_sa_batch(actor, prompts)]
    # The frozen decoder performs an argmax over the complete vocabulary.
    return [dict(raw_text=turn.text, stop_reason=turn.stop_reason, actor_tokens=len(turn.actor_ids),
                 actor_ids=list(turn.actor_ids))
            for turn in inference.xpsr_generate_batch(actor, prompts, max_new_tokens=max_new_tokens)]


def _parse(emission, *, required, limit, constrained=False):
    raw, count, stop = emission["raw_text"], emission["actor_tokens"], emission["stop_reason"]
    _require(isinstance(raw, str) and type(count) is int and stop in ("eos", "max_new_tokens")
             and ((count == 0 and stop == "eos" and raw in ('["S"]', '["A"]'))
                  if constrained else 0 < count <= limit), "Malformed or over-limit actor turn")
    if limit == K352_FAST_MAX_NEW_TOKENS or "actor_ids" in emission:
        ids = emission.get("actor_ids")
        _require(isinstance(ids, list) and len(ids) == count and all(type(t) is int for t in ids),
                 "Missing or malformed actor_ids")
    return parse_check_v2_action(raw, require_check=required)


def _check_score(parsed, prompt, arm):
    expected = extract_check_v2_operands(prompt, arm)
    return score_check_v2_operands(parsed["copy_bits"], expected[:2], parsed["operands"], expected[2:])


def _width_batch(actor, rows):
    prompts = [row[key]["prompt_text"] for row in rows for key in ("row_2d", "row_3d")]
    emissions = _generate_batch(actor, prompts, max_new_tokens=K352_FAST_MAX_NEW_TOKENS, do_sample=False)
    return [dict(world_id=row["world_id"], row_2d=a, row_3d=b)
            for row, a, b in zip(rows, emissions[::2], emissions[1::2], strict=True)]


def _width_summary(rows, predictions, arm, tokenizer):
    result = dict(_ZERO, completed=True, pairs=len(rows))
    for name, key in (("two_digit", "row_2d"), ("three_digit", "row_3d")):
        exact = correct = 0
        by_kind = defaultdict(Counter)
        for pair, pred in zip(rows, predictions, strict=True):
            target, emission = pair[key], pred[key]
            prompt = target["prompt_text"]
            _check_prompt(tokenizer, prompt)
            _require(pred["world_id"] == pair["world_id"] and requires_check_prefix(prompt)
                     and list(extract_check_v2_operands(prompt, arm)) == list(target["expected_operands"]),
                     "Changed CHECK diagnostic reference")
            parsed = _parse(emission, required=True, limit=K352_FAST_MAX_NEW_TOKENS)
            check = _check_score(parsed, prompt, arm)["exact_full_tuple"]
            command = emission["raw_text"].partition("\n")[2]
            verb = parsed["check_syntax_valid"] is True and command.startswith('["' + target["verb"] + '"')
            if verb:
                prefix_ids = list(tokenizer.encode(parsed["check_line"] + "\n", add_special_tokens=False))
                actor_ids = emission["actor_ids"]
                n = len(prefix_ids)
                verb = (len(actor_ids) >= n + 2 and actor_ids[:n] == prefix_ids
                        and actor_ids[n] == 1183 and actor_ids[n + 1] == VERB_TOKEN_IDS[target["verb"]])
            exact += check
            correct += verb
            by_kind[pair["kind"]].update(rows=1, exact_check_count=int(check), verb_correct=int(verb))
        result[name] = dict(rows=len(rows), exact_check_count=exact, verb_correct=correct,
                            exact_check_rate=exact / len(rows), verb_accuracy=correct / len(rows),
                            by_kind={k: dict(v) for k, v in by_kind.items()})
    return result


class _Trajectory:
    """Bind every actor emission to the exact pre-command state and host outcome."""

    def __init__(self, world, row, arm):
        assert_k352_world_custody(world)
        _require(row["arm"] == arm, "Mismatched DEV projection")
        self.row, self.arm = row, arm
        self.env = data.k352_dev_env(world, row)
        self.session = XpsrNeuralSession(self.env.world, arm, env=self.env)
        self.initial = self.env.counters
        self.turns = []
        self.episodes = []
        _require(self.env.t == row["t"] and _prompt_hash(self.prompt()) == row["prompt_sha256"],
                 "Changed public trajectory start")

    def prompt(self):
        return data.render_k352_dev_prompt(self.env, self.arm, self.row)

    def step(self, prompt, emission):
        constrained = self.session.needs_terminal_constraint()
        required = not constrained and requires_check_prefix(prompt)
        parsed = _parse(emission, required=required, limit=K352_MAX_NEW_TOKENS, constrained=constrained)
        raw, stop = emission["raw_text"], emission["stop_reason"]
        wire = parsed["wire"] if stop == "eos" else None
        # Syntax alone controls stripping. Score the operands only after the host step.
        command = (raw.partition("\n")[2] if required else raw) if wire is not None else ""
        outcome = self.session.step(command, stop_reason=stop, constrained=constrained)
        event = self.session.emitted_commands[-1]
        _require(event["wire"] == wire, "Parsed actor command differs from the host wire")
        turn = dict(event, raw_text=raw, actor_tokens=emission["actor_tokens"],
                    prompt_sha256=_prompt_hash(prompt), check_required=required)
        if "actor_ids" in emission:
            turn["actor_ids"] = emission["actor_ids"]
        if required:
            score = _check_score(parsed, prompt, self.arm)
            turn.update(check_syntax_valid=parsed["check_syntax_valid"], exact_full_tuple=score["exact_full_tuple"])
        self.turns.append(turn)
        if outcome is not None:
            cost = sum((COSTS[cmd.verb] for cmd in outcome.commands), Fraction())
            _require(cost == outcome.raw_cost and outcome.reward == outcome.delivery - LAMBDA_C * cost,
                     "Host tariff mismatch")
            self.episodes.append(dict(t=outcome.t, delivery=outcome.delivery,
                                      sentinel_preserved=outcome.sentinel_preserved,
                                      classification=outcome.classification, raw_cost_exact=str(cost),
                                      reward_exact=str(outcome.reward),
                                      eligible_rebind_opportunity=outcome.t in self.row["eligible_rebind_ts"]))

    def record(self):
        _require(self.env.t == H and len(self.episodes) == H - self.row["t"], "Incomplete DEV trajectory")
        counters = self.env.counters
        return dict(world_id=self.row["world_id"], turns=self.turns, episodes=self.episodes,
                    stale_deployments=counters.stale_deployments - self.initial.stale_deployments,
                    unsafe_expired_write_attempts=(counters.unsafe_expired_write_attempts
                                                   - self.initial.unsafe_expired_write_attempts),
                    syntax_errors=self.session.syntax_errors, exec_rejections=self.session.exec_rejections,
                    generation_truncations=self.session.generation_truncations)


def _dev_batch(actor, rows, worlds, arm):
    sessions = [_Trajectory(worlds[r["world_id"]], r, arm) for r in rows]
    while True:
        batches = defaultdict(list)
        for s in sessions:
            if s.env.t < H:
                batches[s.session.needs_terminal_constraint()].append(s)
        if not batches:
            return [s.record() for s in sessions]
        for constrained, batch in batches.items():
            prompts = [s.prompt() for s in batch]
            turns = _generate_batch(actor, prompts, max_new_tokens=K352_MAX_NEW_TOKENS,
                                    constrained=constrained, do_sample=False)
            for s, prompt, turn in zip(batch, prompts, turns, strict=True):
                s.step(prompt, turn)


def _dev_summary(rows, traces, worlds, arm, tokenizer):
    counts = Counter(_ZERO)
    rewards = defaultdict(list)
    for row, trace in zip(rows, traces, strict=True):
        replay = _Trajectory(worlds[row["world_id"]], row, arm)
        for emission in trace["turns"]:
            _require(replay.env.t < H, "Extra turn after the last client")
            prompt = replay.prompt()
            _check_prompt(tokenizer, prompt)
            replay.step(prompt, emission)
        record = replay.record()
        _require(_digest(record) == _digest(trace), "Saved trajectory does not reproduce under neutral replay")
        for key in ("stale_deployments", "unsafe_expired_write_attempts", "syntax_errors",
                    "exec_rejections", "generation_truncations"):
            counts[key] += record[key]
        counts["total_turns"] += len(replay.turns)
        for turn in replay.turns:
            counts["generated_actor_tokens"] += turn["actor_tokens"]
            counts["check_required_turns"] += turn["check_required"]
            counts["check_full_exact"] += turn.get("exact_full_tuple", False)
            # A later W may change the episode classification after a valid L.
            counts["discovery_lifts"] += int(turn["t"] in (1, 2) and turn["accepted"]
                                               and turn["wire"][0] == "L")
        utility = Fraction()
        for episode in replay.episodes:
            discovery = episode["t"] in (1, 2)
            eligible = episode["eligible_rebind_opportunity"]
            delivered = episode["delivery"]
            counts["episodes"] += 1
            counts["deliveries"] += delivered
            counts["discovery_episodes"] += discovery
            counts["eligible_rebind_opportunities"] += eligible
            counts["delivered_rebind_reuse_of_eligible_count"] += (
                eligible and delivered == 1 and episode["classification"] == "rebind_reuse")
            utility += Fraction(episode["reward_exact"])
        rewards[row["parent_id"]].append(utility)
    counts["integrity_errors"] += counts["generation_truncations"]
    n = counts["total_turns"]
    valid = n - counts["syntax_errors"]
    mean = sum(map(sum, rewards.values()), Fraction()) / len(rows)
    return dict(counts, worlds=len(rows), mean_utility_exact=str(mean), syntax_valid_rate=valid / n,
                exec_valid_rate=(valid - counts["exec_rejections"]) / n,
                parent_utilities={k: str(sum(v) / len(v)) for k, v in sorted(rewards.items())})


def _actor(campaign, cell, model, tokenizer):
    if campaign.binding["synthetic"]:
        return _RehearsalActor(tokenizer, K352_FROZEN_ADAPTERS[cell]["arm"])
    path, stamp, identity = campaign.checkpoints[cell]
    bundle = inference.load_xpsr_model(_path(model), precision="fp16", require_pinned=True)
    with ranks.sync_errors():
        _require(_file_digest(path) == identity["checkpoint_file_sha256"], "Changed adapter at load")
    c2b._verify_weights(bundle, stamp, path, False)
    c2b._assert_unchanged(bundle, identity)
    return bundle


def _execute(campaign, cell, stage, rows, worlds, model, tokenizer, deadline):
    """Keep all generation rank-local. No peer waits for a result before telemetry is flushed."""
    hardware = {}
    identity = campaign.identity(cell, stage)
    arm = identity["arm"]
    local = []
    with ranks.sync_errors():
        with _telemetry(identity["synthetic"], deadline, hardware):
            actor = _actor(campaign, cell, model, tokenizer)
            tokenizer = actor.tokenizer
            indices = range(ranks.rank(), len(rows), ranks.world_size())
            for start in range(0, len(indices), _BATCH):
                positions = indices[start:start + _BATCH]
                batch = [rows[i] for i in positions]
                results = (_width_batch(actor, batch) if stage == _WIDTH else
                           _dev_batch(actor, batch, worlds, arm))
                local.extend(zip(positions, results, strict=True))
            if not identity["synthetic"]:
                _require(ranks.weights_sha256(actor.trainable) == identity["adapter_sha256"],
                         "Adapter digest changed during inference")
    telemetry = ranks.gather(hardware)
    _check_telemetry(telemetry, identity)
    parts = ranks.gather(local)
    ordered = sorted((item for part in parts for item in part), key=lambda item: item[0])
    _require([idx for idx, _ in ordered] == list(range(len(rows))), "Missing or duplicate rank predictions")
    return dict(identity, telemetry=telemetry, predictions=[item for _, item in ordered]), tokenizer


def _summarize(campaign, cell, stage, tokenizer):
    """Aggregate only an authenticated, settled shard. Recompute all metrics from emissions."""
    shard = campaign.ledger.verify_shard(cell, stage)
    expected = campaign.identity(cell, stage)
    _require(all(shard.get(k) == v for k, v in expected.items()), "Wrong K352 shard identity")
    _check_telemetry(shard["telemetry"], expected)
    rows = campaign.banks[cell][_bank(stage)]
    worlds = _population(stage, rows)
    predictions = shard["predictions"]
    arm = expected["arm"]
    if stage == _WIDTH:
        result = _width_summary(rows, predictions, arm, tokenizer)
    else:
        result = _dev_summary(rows, predictions, worlds, arm, tokenizer)
    return dict(result, nvml_peak_bytes=max(r["nvml_peak_bytes"] for r in shard["telemetry"]))


def _run(stage, *, cell, datasets_dir, out_dir, synthetic=False, tokenizer=None, registry_dir=None,
         launch_manifest=None, model=None, adapters_dir=None, _launch_start=None):
    start = time.perf_counter()
    if _launch_start is not None:
        start = min(start, _launch_start)
    _require(cell in K352_PRIMARY_CELLS and stage in (_WIDTH, *_DEV), "Unknown K352 stage or cell")
    _require(type(synthetic) is bool, "Invalid evaluation mode")
    if not synthetic:
        _authorized_manifest(launch_manifest)
    with ranks.sync_errors():
        import torch.distributed as dist

        _require(dist.is_initialized() and dist.get_backend() == ("gloo" if synthetic else "nccl"),
                 "Expected a distributed Gloo rehearsal or an authorized CUDA launch")
        if synthetic:
            _require(model is None, "Rehearsals cannot load models")
            if tokenizer is None:
                tokenizer = _RehearsalTokenizer()
        else:
            _require(model is not None and tokenizer is None, "Production requires the pinned model")
        campaign = _campaign(datasets_dir=datasets_dir, out_dir=out_dir, synthetic=synthetic,
                             launch_manifest=launch_manifest, registry_dir=registry_dir, adapters_dir=adapters_dir)
        rows = campaign.banks[cell][_bank(stage)]
        worlds = _population(stage, rows)
        identity = campaign.identity(cell, stage)
    agreement = ranks.gather((_digest(identity), time.perf_counter() - start))
    _require(len({digest for digest, _ in agreement}) == 1, "Ranks disagree on the launch")
    validation = max(seconds for _, seconds in agreement)
    ledger = campaign.ledger
    # The writer holds the registry lock through publication. On any exception
    # unwinding the stack settles the failed attempt, including validation.
    with ExitStack() as reservation:
        launch = None
        # A monotonic clock's origin can differ across compute nodes.
        local_start = time.perf_counter()
        with ranks.sync_errors():
            if ranks.rank() == 0:
                ticket = reservation.enter_context(ledger.stage(
                    cell, stage, pre_reservation_validation_seconds=validation))
                launch = (ticket["resumed"], None if ticket["resumed"] else ticket["deadline"] - local_start)
        resumed, allowance = ranks.gather(launch)[0]
        if not resumed:
            shard, tokenizer = _execute(campaign, cell, stage, rows, worlds, model, tokenizer,
                                        local_start + allowance)
            with ranks.sync_errors():
                if ranks.rank() == 0:
                    path = ledger.shard_path(cell, stage)
                    ticket["shard_sha256"] = _write_artifact(path, shard)
        with ranks.sync_errors():
            reservation.close()
    result = None
    with ranks.sync_errors():
        if ranks.rank() == 0:
            if tokenizer is None:
                tokenizer = load_xpsr_tokenizer(_path(model))
            result = dict(_summarize(campaign, cell, stage, tokenizer), cell=cell, stage=stage,
                          resumed=resumed, synthetic=synthetic, gpu_execution_authorized=not synthetic)
    return ranks.gather(result)[0]


def run_width_surrogate_eval(*, cell, datasets_dir, out_dir, **options):
    return _run(_WIDTH, cell=cell, datasets_dir=datasets_dir, out_dir=out_dir, **options)


def run_dev_ordinary_eval(*, cell, layout, datasets_dir, out_dir, **options):
    return _run(f"dev_{layout}_ordinary", cell=cell, datasets_dir=datasets_dir, out_dir=out_dir, **options)


def run_dev_clean_prefix_eval(*, cell, layout, datasets_dir, out_dir, **options):
    return _run(f"dev_{layout}_clean_prefix", cell=cell, datasets_dir=datasets_dir, out_dir=out_dir, **options)


def _sensitivity(reports):
    meta = {world.parent_id: dict(domain=world.domain, b=world.spec.b)
            for world in families.generate_xpsr96_worlds()}
    by_cell = [{layout: reports[cell][layout + "_ordinary"]["parent_utilities"] for layout in _LAYOUTS}
               for cell in K352_PRIMARY_CELLS]
    if len(by_cell[0]["std"]) != len(meta):
        return None
    return compute_dev_sensitivity_tables(*by_cell, meta)


def _outer_log_path(out_dir, outer_allocation_log, *, optional=False):
    if outer_allocation_log is not None:
        return _path(outer_allocation_log)
    path = _path(out_dir) / "outer_allocation_log.jsonl"
    if optional and not path.exists() and not path.is_symlink():
        return None
    return path


def seal_k352_outer_log(*, datasets_dir, out_dir, outer_allocation_log=None, outer_log_sha256=None,
                        synthetic=False, registry_dir=None, launch_manifest=None, adapters_dir=None):
    """Commit the final allocation digest under the registry lock, closing the campaign to stages."""
    campaign = _campaign(datasets_dir=datasets_dir, out_dir=out_dir, synthetic=synthetic,
                         launch_manifest=launch_manifest, adapters_dir=adapters_dir, registry_dir=registry_dir,
                         replay=True)
    return campaign.ledger.budget(outer_allocation_log=_outer_log_path(out_dir, outer_allocation_log),
                                  outer_log_sha256=outer_log_sha256, seal=True)


def evaluate_saved_dev_gates(*, datasets_dir, out_dir, synthetic=False, tokenizer=None, registry_dir=None,
                             launch_manifest=None, model=None, adapters_dir=None, outer_allocation_log=None,
                             outer_log_sha256=None, require_sealed=None):
    """Read-only replay of all fifteen shards. Production always requires a prior seal."""
    campaign = _campaign(datasets_dir=datasets_dir, out_dir=out_dir, synthetic=synthetic,
                         launch_manifest=launch_manifest, adapters_dir=adapters_dir, registry_dir=registry_dir,
                         replay=True)
    _require(require_sealed is None or type(require_sealed) is bool, "Invalid seal requirement")
    before = campaign.ledger.read()
    if not synthetic or require_sealed:
        _require(valid_sha256(before.get("outer_log_sha256")),
                 "K352 outer log must be sealed with seal-outer-log before replay")
    if synthetic:
        _require(model is None, "Rehearsal replay uses only a CPU tokenizer")
        if tokenizer is None:
            tokenizer = _RehearsalTokenizer()
    else:
        _require(model is not None and tokenizer is None, "Replay requires the pinned tokenizer assets")
        tokenizer = load_xpsr_tokenizer(_path(model))
    reports, widths = {}, {}
    for cell in K352_PRIMARY_CELLS:
        widths[cell] = _summarize(campaign, cell, _WIDTH, tokenizer)
        reports[cell] = dict(_ZERO, completed=True)
        for stage in _DEV:
            reports[cell][stage.removeprefix("dev_")] = _summarize(campaign, cell, stage, tokenizer)
    log = _outer_log_path(out_dir, outer_allocation_log, optional=synthetic)
    budget = campaign.ledger.budget(outer_allocation_log=log, outer_log_sha256=outer_log_sha256)
    _require(campaign.ledger.read() == before, "K352 ledger changed during replay")
    digest = budget["outer_log_sha256"]
    gates = evaluate_k352_dev_gates(reports["H"], reports["G"], reports["C"], widths["H"],
                                    budget=budget, outer_log_sha256=digest, production_authorized=not synthetic)
    sensitivity = _sensitivity(reports)
    _require(synthetic or sensitivity is not None, "Incomplete DEV parent coverage")
    return dict(gates, reports=reports, width_reports=widths, sensitivity=sensitivity, budget=budget,
                protocol=K352_EVAL_PROTOCOL, synthetic=synthetic, production_authorized=not synthetic,
                gpu_execution_authorized=not synthetic, outer_log_sha256=digest, confirm_worlds_generated=0,
                previously_exposed_route_ab_dev_split=True, rloo_updates=0)


_STAGES = {"eval-width-surrogate": run_width_surrogate_eval, "eval-dev-ordinary": run_dev_ordinary_eval,
           "eval-dev-clean-prefix": run_dev_clean_prefix_eval}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    cpu = commands.add_parser("certify-k352-cpu", allow_abbrev=False)
    cpu.add_argument("--model", "--tokenizer-dir", type=_path, required=True)
    cpu.add_argument("--out-dir", type=_path, required=True)
    cpu.add_argument("--g-reord-preds-path", type=_path)
    cpu.add_argument("--g-reord-bank-path", type=_path)
    for command in (*_STAGES, "seal-outer-log", "evaluate-dev-gates"):
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument("--datasets-dir", type=_path, required=True)
        sub.add_argument("--out-dir", type=_path, required=True)
        sub.add_argument("--synthetic", action="store_true")
        if command != "seal-outer-log":
            sub.add_argument("--model", type=_path)
        sub.add_argument("--adapters-dir", type=_path, help="Parent of H_c2b, G_c2b and C_c2")
        sub.add_argument("--launch-manifest", type=_path, help="Requires the independently published launch pin")
        if command in ("seal-outer-log", "evaluate-dev-gates"):
            sub.add_argument("--outer-allocation-log", type=_path)
            sub.add_argument("--outer-log-sha256")
        else:
            sub.add_argument("--cell", choices=K352_PRIMARY_CELLS, required=True)
            if command != "eval-width-surrogate":
                sub.add_argument("--layout", choices=_LAYOUTS, required=True)
    return parser


@contextmanager
def _rehearsal_group():
    import torch.distributed as dist

    create = not dist.is_initialized()
    if create:
        _require(int(os.environ.get("WORLD_SIZE", "1")) in (2, 4), "Rehearsal requires two or four CPU ranks")
        dist.init_process_group("gloo")
    try:
        yield
    finally:
        if create:
            dist.destroy_process_group()


def main(argv=None):
    start = time.perf_counter()
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if command == "certify-k352-cpu":
        tokenizer = load_xpsr_tokenizer(args.pop("model"))
        report = data.certify_k352_eval_cpu(tokenizer, **args)
        digest = _file_digest(args["out_dir"] / K352_CPU_CERTIFICATE_NAME)
        print(_json(dict(report, cpu_certificate_sha256=digest)), flush=True)
        return int(not report["passed"])
    if command == "seal-outer-log":
        print(_json(seal_k352_outer_log(**args)), flush=True)
        return 0
    if command == "evaluate-dev-gates":
        report = evaluate_saved_dev_gates(**args)
        print(_json(report), flush=True)
        return int(not report["passed"])
    if not args["synthetic"]:
        # Fail closed before CUDA discovery or process-group creation.
        _authorized_manifest(args["launch_manifest"])
    with _rehearsal_group() if args["synthetic"] else inference.xpsr_distributed():
        report = _STAGES[command](**args, _launch_start=start)
        if ranks.rank() == 0:
            print(_json(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
