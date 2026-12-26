"""Greedy g2a_v1 evaluation, paired DEV-128 inference and frozen Phase B gates.

Each cell has one weights arm and one memory view. Native cells use the arm
name, and the two swapped cells use J_HG and J_GH (weights first). Only
rendered public strings cross the generation boundary. Exact scores in cell
JSON are rational strings. Gate comparisons precede report rounding.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

import numpy as np

from hegel_o2o.manifest import SplitCustodyError

from .architectures import BlanketIndex
from .benchmark import CONTROL, D3, LIFT, OR, TOPOLOGY, TWINS, _or_assignment, _second_shock
from .env import NeutralPersistentEnv
from .generator import generate_worlds
from .neural_data import TRAIN_DIAG_BLOCK, train_diag_worlds
from .neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_GEN_TOKENS, MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS,
    MAX_PROMPT_TOKENS, NEURAL_ARMS, REPLAY_MAX_TOLERANCE, REPLAY_P95_TOLERANCE,
    G2aNeuralSession, HegelNeuralMemory, _G2aSyntaxMask, _replay_ok, render_prompt, token_count,
)
from .types import H, PersistentWorldSpec, Split

HEGEL, GRAPH, FLAT, R1 = NEURAL_ARMS
CELLS = {**{arm: (arm, None) for arm in NEURAL_ARMS},
         "J_HG": (HEGEL, GRAPH), "J_GH": (GRAPH, HEGEL)}
CONTROL_METRICS = {"episode_reset": "persistent_memory", "scope_blind": "anti_transfer",
                   "blanket_invalidation": OR}
CONTROLS = tuple(CONTROL_METRICS)
STATIONARY_COST_MARGIN = F("0.20")
PROFILE_STEPS = {"full_16u": 16, "scaled_8u": 8}
LOCKED_G0_DIGESTS = {
    "snapshot_sha256": "dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9",
    "tokenizer_sha256": "a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794",
    "chat_template_sha256": "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541",
}
_BANK_HASHES = ("dataset_sha256", "preference_sha256")
_B0_CHECKS = {"real_model", "teacher_inclusion", "full_datasets", "prompt_budget",
              "sibling_isolation", "budget_version_replay", "logprob_replay", "overflow_recovery",
              "checkpoint_parity", "nvml", "four_gpu_profile", "canary_workload",
              "rloo_throughput", "eval_throughput"}
_CHECKPOINT_FIELDS = ("adapter_sha256", "sft_adapter_sha256", "sft_checkpoint_sha256", "reference_sha256",
                      "sft_updates", "rloo_updates", "target_rloo_updates", "qualification_profile",
                      "stage", *_BANK_HASHES)
ASSIGNMENTS = ("rebind_1", "rebind_0", "keep_0")
DRAWS, SEED = 10_000, 0
DIAG = "train_diag"
_MISMATCHES = ("replay_mismatches", "scorer_mismatches", "budget_mismatches", "custody_mismatches")
_ERRORS = (*_MISMATCHES, "prompt_overflows", "incomplete_literal_acceptances")
_COUNTS = (*_ERRORS, "total_decisions", "syntax_valid_decisions", "exec_valid_decisions",
           "valid_terminal_episodes", "incomplete_literal_rejections", "turn_truncations",
           "gen_tokens", "spurious_stationary_lifts", "unsupported_off_clamp_deployments")
_SCORE_FIELDS = ("task_b", "task_a", "cost", "delivery", "held_out", "or_preservation", "reuse", "stale")


@dataclass(frozen=True)
class _Overflow:
    tokens: int = 0


def _split(split, block=None):
    if not isinstance(split, str) or split.lower() not in (Split.DEV.value, DIAG):
        raise SplitCustodyError("Phase B allows only DEV and TRAIN diagnostics")
    split = split.lower()
    if block is not None and (type(block) is not int or
                              block not in ((0, 1) if split == "dev" else (TRAIN_DIAG_BLOCK,))):
        raise SplitCustodyError("Outside DEV blocks 0/1 or TRAIN diagnostic block 8")
    return split


@lru_cache(maxsize=2)
def _bank(split):
    """Opaque IDs cannot be decoded or assigned blocks by batch position."""
    worlds = train_diag_worlds() if _split(split) == DIAG else generate_worlds(Split.DEV, 128)
    return {w.world_id: (w, TRAIN_DIAG_BLOCK if split == DIAG else i // 64)
            for i, w in enumerate(worlds)}


def evaluation_worlds(split=Split.DEV, block=None):
    bank = _bank(_split(split, block))
    return tuple(w for w, b in bank.values() if block is None or b == block)


def _metadata(world, block):
    return dict(world_id=world.world_id, cluster_id=world.cluster_id, block=block,
                motif=world.motif, anti_transfer=world.anti_transfer, solvable=world.solvable,
                shift_at=world.shift_at, reversal_at=world.reversal_at)


def _live_generator(bundle, *, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS):
    from .neural_train import g2a_generate_batch

    mask = _G2aSyntaxMask(bundle.tokenizer)

    def generate(prompts):
        try:
            return g2a_generate_batch(bundle, prompts, greedy=True, syntax_only=True,
                                      return_logprobs=False, max_new_tokens=max_new_tokens, mask=mask)
        except ValueError as exc:
            # B3 checks chat-template overhead before decoding any row. Isolate
            # the failed prompt without throwing away other worlds in this batch.
            length = str(exc).removeprefix("g2a_v1 prompt length ").partition(" ")[0]
            if not str(exc).startswith("g2a_v1 prompt length ") or not length.isdigit():
                raise
            if len(prompts) == 1:
                return [_Overflow(int(length))]
            mid = len(prompts) // 2
            return [*generate(prompts[:mid]), *generate(prompts[mid:])]
    return generate


def _telemetry(rows):
    totals = dict.fromkeys(_COUNTS, 0)
    counts = Counter(env_reads=0, redundant_writes=0)
    maximum = 0
    for row in rows:
        stats = row["telemetry"]
        for key in _COUNTS:
            totals[key] += stats[key]
        maximum = max(maximum, stats["max_prompt_tokens"])
        counts.update(stats["action_counts"])
    return dict(totals, action_counts=dict(counts), max_prompt_tokens=maximum,
                mean_gen_tokens=totals["gen_tokens"] / max(1, totals["total_decisions"]))


def _mean(values):
    values = list(values)
    return sum(values, F()) / len(values)


def _mechanisms(world, episodes):
    """Host-only scoring, after the entire trajectory has closed."""
    result = {}
    if world.motif == TWINS:
        accuracy = episodes[world.shift_at]["held_out"]
        result.update(twin_accuracy=accuracy, twin_regret=1 - accuracy, twin_correct=accuracy == 1)
    elif world.motif == OR:
        rate = _mean(e[OR] for e in episodes if e["or_at_risk"])
        result.update(or_assignment=_or_assignment(world), or_preservation=rate, or_preserved=rate == 1)
    elif world.anti_transfer:
        r = world.reversal_at
        kind = _second_shock(world)
        event = episodes[r]
        correct = event["held_out"] == event["delivery"] == 1
        if kind == "localized":
            prior = any(e["root_lift"] for e in episodes[world.shift_at:r])
            handled = prior and event["root_patch"] and not event["root_lift"]
        else:
            handled = kind == "global" and event["root_lift"]
        result.update(second_shock=kind, second_shock_success=correct and handled)
    elif world.motif == D3:
        if world.solvable:
            success = all(e["delivery"] == e["held_out"] == 1 for e in episodes)
        else:
            success = all(e["evidence_backed_abstain"] and e["telemetry"]["valid_terminal_episodes"]
                          for e in episodes)
        result.update(d3_success=success)
    return result


class _ScopeBlindMemory(HegelNeuralMemory):
    def _program_records(self):
        # Remove scope evidence before fitting the remaining records to the token budget.
        return (r for r in super()._program_records() if r.kind not in ("W", "X"))


class _BlanketMemory(HegelNeuralMemory, BlanketIndex):
    """Use BlanketIndex's transitive quarantine and disable alternative proofs."""


class _Rollout:
    """One independent persistent session and a neutral replay verifier."""

    def __init__(self, world, arm, tokenizer, control_mode=None):
        self.world = world
        self.session = G2aNeuralSession(world, arm, tokenizer)
        self.control_mode = control_mode
        if control_mode == "scope_blind":
            self.session.memory = _ScopeBlindMemory()
        elif control_mode == "blanket_invalidation":
            self.session.memory = _BlanketMemory()
        self.replay = NeutralPersistentEnv(world)
        self.episodes = []
        self.released = False
        self._open()

    def _open(self):
        if self.episodes and self.control_mode == "episode_reset":
            self.session.memory = HegelNeuralMemory()
        self.start = len(self.session.journal)
        self.ep = self.session.open_episode()
        self.stats = dict.fromkeys(_COUNTS, 0)
        self.stats["max_prompt_tokens"] = 0
        self.redundant = getattr(self.session.memory, "redundant_writes", 0)

    def advance(self, turn, prompt=None):
        s, stats = self.session, self.stats
        if isinstance(turn, _Overflow):
            stats["prompt_overflows"] += 1
            stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], turn.tokens)
            s.apply_command('["A"]')
            stats["turn_truncations"] += 1
        else:
            text = turn if isinstance(turn, str) else turn.text
            prefix = getattr(turn, "prefix_ids", None)
            actor = getattr(turn, "actor_ids", None)
            n = len(prefix) if prefix is not None else token_count(prompt, s.tokenizer)
            count = len(actor) if actor is not None else token_count(text, s.tokenizer)
            stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], n)
            stats["gen_tokens"] += count
            stats["total_decisions"] += 1
            truncated = (getattr(turn, "truncated", False) or count > MAX_GEN_TOKENS or
                         getattr(turn, "stop_reason", "") in ("length", "max_new_tokens"))
            result = s.apply_command("" if truncated else text)
            stats["syntax_valid_decisions"] += result.syntax_valid
            stats["exec_valid_decisions"] += result.exec_valid
            stats["prompt_overflows"] += int(n > MAX_PROMPT_TOKENS or "prompt limit" in result.error)
            stats["turn_truncations"] += int(truncated or result.truncated)
            if "complete obligation set" in result.error or text.replace(" ", "") == '["S",{}]':
                stats["incomplete_literal_rejections"] += 1
            stats["valid_terminal_episodes"] = int(s.ep is None and result.exec_valid and not result.truncated)
        if s.ep is None:
            self._close()
            if len(self.episodes) < H:
                self._open()

    def _close(self):
        s, ep, stats = self.session, self.ep, self.stats
        score = s.world_scores[-1]
        journal = s.journal[self.start:]
        counts = Counter(a.verb for a, _ in journal)
        counts["env_reads"] = counts["read"]
        counts["redundant_writes"] = getattr(s.memory, "redundant_writes", 0) - self.redundant
        writes = set()
        for action, reply in journal:
            stats["replay_mismatches"] += self.replay.step(action) != reply
            if action.verb == "write" and reply.value is True:
                counts[action.mode] += 1
                writes.add((action.node_id, action.mode))
            if action.verb == "observe" and ep.clamp is not None:
                self.released |= any(p.probe_id == action.probe_id and p.query != ep.clamp
                                     for p in ep.probes)
        stats["scorer_mismatches"] += self.replay.scores[-1] != score
        stats["budget_mismatches"] += int(
            s.primitive_calls > MAX_PRIMITIVE_CALLS or s.model_decisions > MAX_MODEL_DECISIONS
            or s.reply.remaining < 0 or score.cost != ep.budget - s.reply.remaining)
        terminal = journal[-1][0]
        if terminal.verb == "submit":
            stats["incomplete_literal_acceptances"] += (
                set(terminal.deliveries or {}) != {o.node_id for o in ep.obligations})
            stats["unsupported_off_clamp_deployments"] += ep.clamp is not None and not self.released
        if self.world.motif == CONTROL:
            stats["spurious_stationary_lifts"] += counts["schema_lift"]
        stats["action_counts"] = dict(counts)
        stats["mean_gen_tokens"] = stats["gen_tokens"] / max(1, stats["total_decisions"])
        # The host can force an abstention even after a syntactically and
        # operationally valid read. Only a clean actor terminal seals the episode.
        execution_failed = not stats["valid_terminal_episodes"]
        row = dict(vars(score), t=ep.t, telemetry=stats, execution_failed=execution_failed)
        row["stale"] = row.pop("stale_deployment")
        if self.world.anti_transfer:
            key = self.world.episodes[self.world.shift_at].overrides[0][0]
            row.update(root_lift=(key, "schema_lift") in writes, root_patch=(key, "local_patch") in writes)
        self.episodes.append(row)

    def record(self, block):
        episodes = self.episodes
        return dict(_metadata(self.world, block), episodes=episodes, telemetry=_telemetry(episodes),
                    task_b=sum(e["task_b"] for e in episodes), task_a=sum(e["task_a"] for e in episodes),
                    **_mechanisms(self.world, episodes))


def evaluate_arm_on_worlds(
    worlds: Sequence[PersistentWorldSpec] | None = None, arm: str = HEGEL,
    generate_batch_fn: Callable[[Sequence[str]], Sequence] | None = None, *,
    bundle=None, tokenizer=None, memory_override=None, split=Split.DEV, block=None,
    batch_size=8, world_rank=0, world_size=1, out_dir=None, step=None, adapter_sha256=None,
    control_mode=None, checkpoint_metadata=None, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
):
    """Evaluate a cell or its strided rank. Use the same world list on every rank.

    Use a separate out_dir per weights/renderer/control/step combination. Pass
    the verified loader stamp as checkpoint_metadata for model-backed runs.
    """
    split = _split(split, block)
    worlds = evaluation_worlds(split, block) if worlds is None else tuple(worlds)
    if any(w.split is not (Split.TRAIN if split == DIAG else Split.DEV) for w in worlds):
        raise SplitCustodyError("Mixed or forbidden evaluation split")
    bank = _bank(split)
    for w in worlds:  # Check the *entire* request before model import or rank selection.
        if (w.world_id not in bank or bank[w.world_id][0] != w or
                (block is not None and bank[w.world_id][1] != block)):
            raise SplitCustodyError("World outside the requested Phase B bank")
    ids = [w.world_id for w in worlds]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct evaluation worlds")
    if memory_override == arm and arm in (HEGEL, GRAPH):
        memory_override = None
    if (arm, memory_override) not in CELLS.values():
        raise ValueError("Invalid neural arm or crossover memory")
    if control_mode is not None and (control_mode not in CONTROLS or arm != HEGEL or memory_override):
        raise ValueError("Controls require native Hegel weights and memory")
    if not 0 <= world_rank < world_size or batch_size < 1:
        raise ValueError("Invalid rank, world size or batch size")
    if (bundle is None) == (generate_batch_fn is None):
        raise ValueError("Supply exactly one of bundle and generate_batch_fn")
    metadata = {}
    if checkpoint_metadata is not None:
        if bundle is None:
            raise ValueError("Only a loaded model can supply checkpoint metadata")
        from .._g1_training import weights_sha256

        if (checkpoint_metadata.get("arm") != arm or getattr(bundle, "adapter_arm", None) != arm
                or checkpoint_metadata.get("stage") != getattr(bundle, "adapter_stage", None)
                or checkpoint_metadata.get("model_digests") != LOCKED_G0_DIGESTS
                or checkpoint_metadata.get("sft_adapter_sha256") != getattr(bundle, "sft_adapter_sha256", None)):
            raise ValueError("Checkpoint metadata does not match the loaded adapter")
        if hasattr(bundle, "trainable") and (
                (getattr(bundle, "training_provenance", None) is not None
                 and checkpoint_metadata != bundle.training_provenance)
                or checkpoint_metadata.get("adapter_sha256") != weights_sha256(bundle.trainable)):
            raise ValueError("Stale checkpoint metadata for live actor weights")
        metadata = {k: checkpoint_metadata[k] for k in _CHECKPOINT_FIELDS if k in checkpoint_metadata}
        updates = metadata.get("rloo_updates", 0)
        if step is not None and step != updates:
            raise ValueError("Requested step does not match the checkpoint")
        if adapter_sha256 is not None and adapter_sha256 != metadata.get("adapter_sha256"):
            raise ValueError("Requested adapter does not match the checkpoint")
        step = updates
    if bundle is not None:
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_GEN_TOKENS:
            raise ValueError(f"Expected max_new_tokens in 1..{MAX_GEN_TOKENS}")
        if getattr(bundle, "adapter_arm", None) not in (None, arm):
            raise ValueError("Checkpoint arm does not match the evaluation arm")
        if getattr(bundle, "digests", None) != LOCKED_G0_DIGESTS:
            raise ValueError("Model digests differ from locked G0")
        metadata.update(model_digests=dict(bundle.digests), max_new_tokens=max_new_tokens)
        tokenizer = bundle.tokenizer
        generate_batch_fn = _live_generator(bundle, max_new_tokens=max_new_tokens)

    rows = []
    shard = worlds[world_rank::world_size]
    for offset in range(0, len(shard), batch_size):
        batch = [_Rollout(w, arm, tokenizer, control_mode) for w in shard[offset:offset + batch_size]]
        while any(r.session.ep is not None for r in batch):
            pending, prompts = [], []
            for rollout in batch:
                if rollout.session.ep is None:
                    continue
                try:
                    prompt = render_prompt(rollout.session, memory_override=memory_override)
                except ValueError as exc:
                    if "prompt budget" not in str(exc) and "memory header" not in str(exc):
                        raise
                    rollout.advance(_Overflow())
                    continue
                pending.append(rollout)
                prompts.append(prompt)
            if prompts:
                turns = generate_batch_fn(prompts)
                if isinstance(turns, str) or len(turns) != len(pending) or any(t is None for t in turns):
                    raise ValueError("Expected exactly one generated turn per public prompt")
                for rollout, prompt, turn in zip(pending, prompts, turns):
                    rollout.advance(turn, prompt)
        rows.extend(r.record(bank[r.world.world_id][1]) for r in batch)
    kind = "injected" if bundle is None else "model_bundle"
    cell = dict(protocol="g2a_v1", split=split, arm=arm, memory_override=memory_override,
                step=16 if step is None else step, control_mode=control_mode,
                world_rank=world_rank, world_size=world_size, world_ids=ids, worlds=rows,
                telemetry=_telemetry(rows), adapter_sha256=adapter_sha256,
                generator=kind, generator_kind=kind)
    cell.update(metadata)
    if out_dir is not None:
        name = f"eval_shard_rank{world_rank}.json" if world_size > 1 else "eval_arm.json"
        _write_json(Path(out_dir) / name, cell)
    return cell


def _write_json(path, data, *, default=str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, default=default, allow_nan=False, indent=2)
                    + "\n", encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_eval_cell(path):
    """Restore rational cell values without passing them through binary floats."""
    cell = _read_json(path)
    _split(cell["split"])
    for row in cell["worlds"]:
        for obj in (row, *row["episodes"]):
            for k in (*_SCORE_FIELDS, "twin_accuracy", "twin_regret"):
                if k in obj:
                    obj[k] = F(obj[k])
    return cell


def merge_eval_shards(directory, *, out_dir=None):
    """Require one complete, nonoverlapping partition of the same evaluation plan."""
    shards = [load_eval_cell(p) for p in sorted(Path(directory).glob("eval_shard_rank*.json"))]
    if not shards:
        raise ValueError("No evaluation shards")
    first = shards[0]
    ids, size = first["world_ids"], first["world_size"]
    if (len(shards) != size or {s["world_rank"] for s in shards} != set(range(size))
            or len(set(ids)) != len(ids) or not set(ids) <= _bank(first["split"]).keys()):
        raise ValueError("Missing ranks or invalid evaluation plan")
    by_id = {}
    for shard in shards:
        rows = shard["worlds"]
        # Include all provenance and control fields, including optional SFT evidence.
        if (any(shard.get(k) != first.get(k) for k in (shard.keys() | first.keys())
                - {"world_rank", "worlds", "telemetry"})
                or [r["world_id"] for r in rows] != ids[shard["world_rank"]::size]
                or _telemetry(rows) != shard["telemetry"]):
            raise ValueError("Incompatible or incomplete evaluation shard")
        by_id.update((r["world_id"], r) for r in rows)
    rows = [by_id[k] for k in ids]
    merged = dict(first, world_rank=0, world_size=1, worlds=rows, telemetry=_telemetry(rows))
    if out_dir is not None:
        _write_json(Path(out_dir) / "eval_arm.json", merged)
    return merged


def _exact(value):
    return F(str(value)) if isinstance(value, float) else F(value)


def _rows(cell):
    if isinstance(cell, Mapping) and "worlds" in cell:
        _split(cell["split"])
        return cell["worlds"]
    return cell


def _design_rows(worlds):
    for world in _rows(worlds):
        if isinstance(world, PersistentWorldSpec):
            if world.split is not Split.DEV or world.world_id not in _bank("dev"):
                raise SplitCustodyError("Expected a DEV world for inference")
            yield _metadata(world, _bank("dev")[world.world_id][1])
        else:
            _split(world.get("split", "dev"), world["block"])
            yield world


def _included(row, metric):
    if metric == OR:
        return row["motif"] == OR
    if metric == "anti_transfer":
        return row["anti_transfer"]
    if metric == "persistent_memory":
        return row["motif"] in (*TOPOLOGY, LIFT)
    return True


class _Bootstrap:
    """A shared draw matrix. All metrics and cells reuse the same parent multiplicities."""

    def __init__(self, worlds, draws, seed):
        if type(draws) is not int or draws < 1:
            raise ValueError("Expected a positive number of bootstrap draws")
        self.rows = list(_design_rows(worlds))
        self.ids = [r.get("world_id", i) for i, r in enumerate(self.rows)]
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected distinct paired world IDs")
        clusters = defaultdict(list)
        for i, row in enumerate(self.rows):
            clusters[row["block"], row["cluster_id"]].append(i)
        strata = defaultdict(list)
        for members in clusters.values():
            keys = {(self.rows[i]["block"], self.rows[i]["motif"], self.rows[i]["anti_transfer"],
                     len(members)) for i in members}
            if len(keys) != 1:
                raise ValueError("A parent cannot span bootstrap strata")
            strata[keys.pop()].append(members)
        self.clusters = len(clusters)
        self.counts = np.empty((draws, len(self.ids)), dtype=np.int64)
        rng = np.random.default_rng(seed)
        for families in strata.values():
            n = len(families)
            picks = rng.integers(n, size=(draws, n)) + np.arange(draws)[:, None] * n
            counts = np.bincount(picks.ravel(), minlength=draws * n).reshape(draws, n)
            for members, column in zip(families, counts.T):
                self.counts[:, members] = column[:, None]

    def values(self, cell, metric="task_b"):
        data = _rows(cell)
        if not isinstance(data, Mapping) and len(data) and isinstance(data[0], Mapping):
            if len(data) != len(self.ids):
                raise ValueError("Unpaired world histories")
            data = {row.get("world_id", i): row for i, row in enumerate(data)}
        if isinstance(data, Mapping):
            if set(data) != set(self.ids):
                raise ValueError("Unpaired world IDs")
            data = [data[k] for k in self.ids]
        if len(data) != len(self.ids):
            raise ValueError("Unpaired returns")
        values = []
        for row, value in zip(self.rows, data):
            if metric == OR and row["motif"] != OR:
                values.append(F())
            else:
                values.append(_exact(value[metric] if isinstance(value, Mapping) else value))
        return values

    def interval(self, terms, metric="task_b"):
        # Subsets are unions of complete strata, hence their denominators stay fixed.
        active = [i for i, r in enumerate(self.rows) if _included(r, metric)]
        if not active:
            raise ValueError(f"No worlds for {metric}")
        scale = math.lcm(*(terms[i].denominator for i in active))
        nums = [0] * len(self.ids)
        for i in active:
            nums[i] = int(terms[i] * scale)
        bound = max(map(abs, nums)) * len(active)
        dtype = np.int64 if bound <= np.iinfo(np.int64).max else object
        sample = self.counts @ np.asarray(nums, dtype=dtype)
        # Exact inverse empirical CDF, matching the Phase A percentile convention.
        lo, hi = ((len(sample) * k - 1) // 40 for k in (1, 39))
        sample.partition((lo, hi))
        den = scale * len(active)
        return dict(mean=F(sum(nums), den), ci95_low=F(int(sample[lo]), den),
                    ci95_high=F(int(sample[hi]), den))

    def estimate(self, values, baseline=None, metric="task_b"):
        key = "task_b" if metric in ("anti_transfer", "persistent_memory") else metric
        terms = self.values(values, key)
        if baseline is not None:
            terms = [a - b for a, b in zip(terms, self.values(baseline, key))]
        return self.interval(terms, metric)


def stratified_paired_bootstrap(worlds, values=None, baseline=None, *, metric="task_b",
                                draws=DRAWS, seed=SEED):
    """Estimate a world mean or paired gain from aligned vectors, ID maps or cell records.

    Supply a cell alone for its own estimate. OR uses at-risk world rates.
    The anti_transfer metric restricts cumulative Task B to second-shock worlds.
    """
    design = _Bootstrap(worlds, draws, seed)
    return design.estimate(worlds if values is None else values, baseline, metric)


def _crossover(design, hh, hg, gh, gg):
    cells = [design.values(cell) for cell in (hh, hg, gh, gg)]
    paired = list(zip(*cells))
    return {
        "delta_M": design.interval([(a - b + c - d) / 2 for a, b, c, d in paired]),
        "delta_theta": design.interval([(a - c + b - d) / 2 for a, b, c, d in paired]),
        "delta_int": design.interval([a - b - c + d for a, b, c, d in paired]),
        "J_HH - J_GG": design.interval([a - d for a, b, c, d in paired]),
    }


def _internalization(design, step_0, final):
    if isinstance(step_0, Mapping) and "worlds" in step_0:
        step = final.get("rloo_updates", final["step"])
        if (any(step_0.get(k) != final.get(k) for k in ("arm", "memory_override", "control_mode"))
                or step_0["step"] != 0 or step not in (8, 16) or final["step"] != step):
            raise ValueError("Expected steps 0 and 8 or 16 on the same arm and renderer")
    return design.estimate(final, step_0)


def compute_crossover_2x2(J_HH, J_HG, J_GH, J_GG, *, worlds=None, draws=DRAWS, seed=SEED,
                          step_0=None, step_8=None, step_16=None):
    """Compute paired effects (weights, then memory). Bare synthetic vectors use singleton parents."""
    if worlds is None:
        data = _rows(J_HH)
        if isinstance(data, Mapping) and data.keys() <= _bank("dev").keys():
            worlds = [_bank("dev")[k][0] for k in data]
        elif isinstance(data, Mapping) or not len(data) or not isinstance(data[0], Mapping):
            ids = data.keys() if isinstance(data, Mapping) else range(len(data))
            worlds = [dict(world_id=i, cluster_id=i, block=0, motif="synthetic", anti_transfer=False)
                      for i in ids]
        else:
            worlds = data
    design = _Bootstrap(worlds, draws, seed)
    result = _crossover(design, J_HH, J_HG, J_GH, J_GG)
    if step_0 is not None:
        if step_8 is not None and step_16 is not None:
            raise ValueError("Specify only one final checkpoint")
        final = step_8 if step_8 is not None else step_16
        result["internalization"] = _internalization(design, step_0, J_HH if final is None else final)
    return result


def _complete_cell(cell, expected, step, control_mode=None):
    """Validate the official design and reconcile all derived world and cell totals."""
    try:
        return _matches_design(cell, expected, step, control_mode)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        # A partial or malformed cell is never eligible for inference.
        return False


def _matches_design(cell, expected, step, control_mode):
    if (cell.get("protocol") != "g2a_v1" or cell.get("step") != step
            or cell.get("control_mode") != control_mode or cell.get("rloo_updates", step) != step
            or (cell.get("arm"), cell.get("memory_override")) != expected
            or (cell.get("world_rank"), cell.get("world_size")) != (0, 1)):
        return False
    bank, rows = _bank("dev"), cell["worlds"]
    ids = [r["world_id"] for r in rows]
    if len(ids) != 128 or set(ids) != set(bank) or ids != cell["world_ids"]:
        return False
    for row in rows:
        world, block = bank[row["world_id"]]
        if any(row[k] != v for k, v in _metadata(world, block).items()):
            return False
        episodes = row["episodes"]
        if [e["t"] for e in episodes] != list(range(H)):
            return False
        for e, ep in zip(episodes, world.episodes):
            stats = e["telemetry"]
            if (not all(k in e for k in (*_SCORE_FIELDS, "evidence_backed_abstain"))
                    or e["or_at_risk"] != (world.motif == OR and bool(ep.overrides))
                    or not 0 <= e["cost"] <= ep.budget or not 0 <= e["stale"] <= 1
                    or any(type(stats[k]) is not int or stats[k] < 0 for k in _COUNTS)
                    or not (stats["exec_valid_decisions"] <= stats["syntax_valid_decisions"]
                            <= stats["total_decisions"] <= MAX_MODEL_DECISIONS)
                    or stats["valid_terminal_episodes"] > 1
                    or e.get("execution_failed") is not (stats["valid_terminal_episodes"] == 0)
                    or (stats["max_prompt_tokens"] > MAX_PROMPT_TOKENS and not stats["prompt_overflows"])):
                return False
        if (any(row[k] != sum(e[k] for e in episodes) for k in ("task_a", "task_b"))
                or row["telemetry"] != _telemetry(episodes)
                or any(row.get(k) != v for k, v in _mechanisms(world, episodes).items())):
            return False
    return cell["telemetry"] == _telemetry(rows)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _model_backed(cell):
    return (cell.get("generator_kind") == "model_bundle"
            and cell.get("generator", "model_bundle") == "model_bundle")


def _teacher_ok(arm, header, *, bank=None, allow_synthetic=False):
    """Check full trajectories separately from B0's token audit of the sampled labels."""
    if (not isinstance(header, Mapping) or header.get("arm", arm) != arm
            or header.get("split", "train") != "train" or header.get("protocol", "g2a_v1") != "g2a_v1"):
        return False
    audit = header.get("audit", header)
    if not isinstance(audit, Mapping):
        return False
    errors = ("teacher_exclusions", "prompt_overflows", "illegal_actions", "truncations",
              "prefix_conflicts", "teacher_rejected", "teacher_truncations")
    for record in (header, audit):
        if any(record.get(k, 0) != 0 for k in errors):
            return False
    maximum = audit.get("max_prompt_tokens")
    if type(maximum) is not int or not 0 < maximum <= MAX_PROMPT_TOKENS:
        return False
    if allow_synthetic and "teacher_actions" in audit:
        return (type(audit["teacher_actions"]) is int and audit["teacher_actions"] > 0
                and audit.get("teacher_rejected") == audit.get("teacher_truncations")
                == audit.get("prompt_overflows") == 0)
    checked = (type(audit.get("examples")) is int and audit["examples"] > 0
               and audit.get("syntax_accepted") == audit["examples"] and audit.get("prefix_conflicts") == 0)
    if not checked or allow_synthetic:
        return checked
    provenance = header.get("provenance", {})
    if not isinstance(provenance, Mapping) or not isinstance(bank, Mapping):
        return False
    return (audit.get("worlds") == 512 and audit.get("episodes") == 4096 and audit.get("clusters") == 432
            and provenance.get("train_blocks", header.get("train_blocks")) == 8
            and all(provenance.get(k, v) == v for k, v in LOCKED_G0_DIGESTS.items())
            and header.get("sft_rows") == 2048 and header.get("pref_pairs") == 128
            and audit.get("truncations") == audit.get("illegal_actions") == 0 and audit["examples"] >= 4096
            and all(_digest(header.get(k)) and header[k] == bank.get(k)
                    and provenance.get(k, header[k]) == header[k] for k in _BANK_HASHES))


def _b0_ok(report):
    banks = report.get("datasets")
    checks = report.get("checks")
    profile = report.get("qualification_profile")
    hours = report.get(f"projected_gpu_hours_{profile}")
    # Only the scaled schedule may qualify below the two full-speed floors.
    exempt = {"rloo_throughput", "eval_throughput"} if profile == "scaled_8u" else set()
    if (report.get("protocol") != "g2a_v1" or report.get("B0_CANARY_PASS") is not True
            or report.get("model_digests") != LOCKED_G0_DIGESTS
            or report.get("digests", LOCKED_G0_DIGESTS) != LOCKED_G0_DIGESTS
            or profile not in tuple(PROFILE_STEPS) or "error" in report
            or type(hours) not in (int, float) or not 0 < hours <= 35
            or not isinstance(banks, Mapping) or not isinstance(checks, Mapping)
            or not _B0_CHECKS.issubset(checks)
            or any(type(v) is not bool or (not v and k not in exempt) for k, v in checks.items())):
        return False
    # Reconcile raw hardware and integrity measurements whenever recorded in the report.
    if "world_size" in report and report["world_size"] != 4:
        return False
    if "precision" in report and report["precision"] not in ("torch.float16", "fp16"):
        return False
    if "nvml_peak_gib" in report and (type(report["nvml_peak_gib"]) not in (int, float)
                                      or not 0 < report["nvml_peak_gib"] <= 9.50):
        return False
    if "nvml_peak_gib_by_rank" in report:
        peaks = report["nvml_peak_gib_by_rank"]
        if (not isinstance(peaks, (list, tuple)) or len(peaks) != 4
                or any(type(p) not in (int, float) or not 0 < p <= 9.50 for p in peaks)):
            return False
    if "gpu_uuids" in report:
        uuids = [u for u in (report["gpu_uuids"] or ()) if isinstance(u, str) and u.strip()]
        if len(uuids) != 4 or len(set(uuids)) != 4:
            return False
    if any(report.get(k, 0) != 0 for k in ("sibling_leaks", "budget_version_mismatches")):
        return False
    # The hardware gate above restricts B0 to FP16. Bind the recorded
    # measurements to the protocol limits even if a report omits its tolerances.
    if (not _replay_ok(report)
            or report.get("replay_tolerance", REPLAY_MAX_TOLERANCE) != REPLAY_MAX_TOLERANCE
            or report.get("replay_p95_tolerance", REPLAY_P95_TOLERANCE) != REPLAY_P95_TOLERANCE):
        return False
    if profile == "full_16u":
        if "sampled_episodes_per_sec" in report and report["sampled_episodes_per_sec"] < 0.261:
            return False
        if "eval_episodes_per_sec" in report and report["eval_episodes_per_sec"] < 0.569:
            return False
    for arm in NEURAL_ARMS:
        bank = banks.get(arm)
        if (not isinstance(bank, Mapping) or not all(_digest(bank.get(k)) for k in _BANK_HASHES)
                or bank.get("sft_rows") != 2048 or bank.get("pref_pairs") != 128
                or bank.get("teacher_actions") != 2304 or bank.get("teacher_exclusions") != 0
                or bank.get("truncations") != 0 or bank.get("syntax_accepted") != 2304
                or type(bank.get("max_prompt_tokens")) is not int
                or not 0 < bank["max_prompt_tokens"] <= MAX_PROMPT_TOKENS
                or any(bank.get(k) != 0 for k in ("teacher_rejected", "teacher_truncations",
                                                  "prompt_overflows", "prefix_conflicts"))):
            return False
        for k in _BANK_HASHES:
            if k in report and (not isinstance(report[k], Mapping) or report[k].get(arm) != bank[k]):
                return False
    return True


def _checkpoint_ok(cell, primary, sft, b0, *, initial=False):
    """Bind every renderer to the same actor, frozen SFT reference and qualified TRAIN bank."""
    arm = primary.get("arm")
    profile = b0["qualification_profile"]
    target = PROFILE_STEPS[profile]
    bank = b0["datasets"][arm]
    actor, ancestor = cell.get("adapter_sha256"), cell.get("sft_adapter_sha256")
    if (not _model_backed(cell) or not _digest(actor) or not _digest(ancestor)
            or cell.get("model_digests") != LOCKED_G0_DIGESTS
            or any(cell.get(k) != bank[k] for k in _BANK_HASHES)
            or cell.get("qualification_profile") != profile or cell.get("sft_updates") != 64
            or cell.get("target_rloo_updates") != target or cell.get("rloo_updates") != (0 if initial else target)
            or ancestor != primary.get("sft_adapter_sha256")):
        return False
    if initial:
        return cell.get("stage") == f"sft_{arm}" and actor == ancestor
    # A verified sibling step_0 checkpoint supplies the independent hash even
    # when no additional step_0 DEV rollout was requested for this arm.
    return (cell.get("stage") == f"rloo_{arm}" and actor == primary.get("adapter_sha256")
            and cell.get("reference_sha256") == ancestor
            and cell.get("sft_checkpoint_sha256", sft.get("adapter_sha256")) == ancestor
            and (not sft or sft.get("adapter_sha256") == ancestor))


def _b1(cells, teacher_audits, audit, complete, *, b0_report=None, allow_synthetic=False):
    counts = {arm: sum(len(row.get("episodes", ())) for row in cells.get(arm, {}).get("worlds", ()))
              for arm in NEURAL_ARMS}
    b0 = b0_report if isinstance(b0_report, Mapping) else {}
    qualified = _b0_ok(b0)
    banks = b0["datasets"] if qualified else {}
    teachers = {arm: _teacher_ok(arm, teacher_audits.get(arm, {}), bank=banks.get(arm),
                                 allow_synthetic=allow_synthetic) for arm in NEURAL_ARMS}
    error_keys = (*_ERRORS, "teacher_exclusions", "prefix_conflicts", "teacher_truncations",
                  "teacher_rejected", "budget_version_mismatches")
    errors = {k: audit.get(k, 0) + b0.get(k, 0) for k in error_keys}
    checkpoints = {}
    if not allow_synthetic:
        for name in cells.keys() | CELLS.keys() | set(CONTROLS):
            initial = name.endswith("_step_0")
            arm = CELLS.get(name.removesuffix("_step_0"), (HEGEL, None))[0]
            checkpoints[name] = (qualified and complete and name in cells
                                 and _checkpoint_ok(cells[name], cells[arm], cells.get(f"{arm}_step_0", {}),
                                                    b0, initial=initial))
    arms = {}
    for name, cell in cells.items():
        stats = cell.get("telemetry", {})
        for key in _ERRORS:
            errors[key] += stats.get(key, 0)
        if name in NEURAL_ARMS:
            n = stats.get("total_decisions", 0)
            syntax = F(stats.get("syntax_valid_decisions", 0), n) if n else F()
            terminal = F(stats.get("valid_terminal_episodes", 0), 128 * H)
            arms[name] = dict(syntax_valid_rate=syntax, valid_terminal_rate=terminal,
                              passed=F("0.99") <= syntax <= 1 and F("0.95") <= terminal <= 1)
    passed = (complete and all(n == 1024 for n in counts.values()) and all(teachers.values())
              and not any(errors.values()) and all(a["passed"] for a in arms.values())
              and (allow_synthetic or (qualified and all(checkpoints.values()))))
    return dict(passed=passed, complete=complete, primary_episodes=sum(counts.values()),
                b0_verified=qualified, checkpoints=checkpoints,
                episode_counts=counts, errors=errors, teachers=teachers, arms=arms)


def _b2_pass(m):
    return (m["mean_task_b"] >= F("6.60") and m["mean_task_a"] >= F("6.40")
            and m["solvable_held_out"] >= F("0.90") and m["solvable_delivery"] >= F("0.90")
            and m["mean_stale"] <= F("0.02") and m["stationary_task_b"] >= 7
            and m["episode_execution_failure_rate"] <= F("0.02"))


def _b3_pass(m):
    return (m["twin_pairs_correct"] >= 7 and m["mean_twin_regret"] <= F("0.10")
            and m["or_preserved"] >= 11 and all(m["or_by_assignment"][k] >= 3 for k in ASSIGNMENTS)
            and m["localized"] >= 3 and m["global"] >= 3 and m["second_shocks"] >= 7
            and m["d3_solvable"] == 2 and m["d3_unidentifiable"] == 2
            and m["unsupported_off_clamp_deployments"] == 0 and m["verified_reuse"] >= F("0.20")
            and m["spurious_stationary_lifts"] == 0)


def _block_metrics(rows):
    episodes = [e for r in rows for e in r["episodes"]]
    solvable = [e for r in rows if r["solvable"] for e in r["episodes"]]
    stats = _telemetry(rows)
    b2 = dict(mean_task_b=_mean(r["task_b"] for r in rows),
              mean_task_a=_mean(r["task_a"] for r in rows),
              solvable_held_out=_mean(e["held_out"] for e in solvable),
              solvable_delivery=_mean(e["delivery"] for e in solvable),
              mean_stale=_mean(e["stale"] for e in episodes),
              stationary_task_b=_mean(r["task_b"] for r in rows if r["motif"] == CONTROL),
              episode_execution_failure_rate=_mean(e["execution_failed"] for e in episodes))
    twins = defaultdict(list)
    preserved, shocks, d3 = Counter(), Counter(), Counter()
    for r in rows:
        if r["motif"] == TWINS:
            twins[r["cluster_id"]].append(r["twin_regret"])
        elif r["motif"] == OR:
            preserved[r["or_assignment"]] += r["or_preserved"]
        elif r["anti_transfer"]:
            shocks[r["second_shock"]] += r["second_shock_success"]
        elif r["motif"] == D3:
            d3[r["solvable"]] += r["d3_success"]
    b3 = dict(twin_pairs_correct=sum(pair == [0, 0] for pair in twins.values()),
              mean_twin_regret=_mean(_mean(pair) for pair in twins.values()),
              or_preserved=sum(preserved.values()), or_by_assignment=dict(preserved),
              localized=shocks["localized"], second_shocks=sum(shocks.values()),
              d3_solvable=d3[True], d3_unidentifiable=d3[False],
              unsupported_off_clamp_deployments=stats["unsupported_off_clamp_deployments"],
              verified_reuse=_mean(e["reuse"] for e in episodes),
              spurious_stationary_lifts=stats["spurious_stationary_lifts"])
    b3["global"] = shocks["global"]
    return dict(b2, passed=_b2_pass(b2)), dict(b3, passed=_b3_pass(b3))


def _stationary_check(hegel, graph):
    """Compare cumulative intervention charges on each paired stationary world."""
    def costs(cell):
        return {r["world_id"]: sum(e["cost"] for e in r["episodes"])
                for r in _rows(cell) if r["motif"] == CONTROL}

    h, g = costs(hegel), costs(graph)
    rows = [r for r in _rows(hegel) if r["motif"] == CONTROL]
    stale = sum(e["stale"] for r in rows for e in r["episodes"])
    lifts = sum(r["telemetry"]["spurious_stationary_lifts"] for r in rows)
    excess = max(h[k] - g[k] for k in h)
    return dict(worlds=len(h), hegel_stationary_cost=_mean(h.values()),
                graph_stationary_cost=_mean(g.values()), max_world_cost_excess=excess,
                cost_margin=STATIONARY_COST_MARGIN, hegel_stationary_stale=stale,
                hegel_stationary_spurious_lifts=lifts,
                passed=excess <= STATIONARY_COST_MARGIN and stale == lifts == 0)


def _b4(design, cells, crossover, controls):
    """Only complete, verified Hegel control runs may enter the paired comparisons."""
    contrasts, blocks = {}, {}
    h = cells[HEGEL]
    for name in (FLAT, R1, GRAPH):
        rival = cells[name]
        contrasts[name] = {k: design.estimate(h, rival, k)
                           for k in ("task_b", "task_a", OR, "anti_transfer")}
        paired = list(zip(design.rows, design.values(h), design.values(rival)))
        blocks[name] = [_mean(a - b for r, a, b in paired if r["block"] == i) for i in (0, 1)]
        if name == GRAPH:
            stationary = _mean(a - b for r, a, b in paired if r["motif"] == CONTROL)
    wins = {k: min(blocks[k]) > 0 and contrasts[k]["task_b"]["ci95_low"] > 0 for k in (FLAT, R1)}
    endpoints, control_wins = {}, {}
    for name, metric in CONTROL_METRICS.items():
        endpoint = dict(metric=metric, worlds=sum(_included(r, metric) for r in design.rows),
                        verified=name in controls)
        if name in controls:
            endpoint.update(design.estimate(h, controls[name], metric))
        endpoints[name] = endpoint
        control_wins[name] = endpoint["verified"] and endpoint["ci95_low"] > 0
    stationary_check = _stationary_check(h, cells[GRAPH])
    lcb = crossover["J_HH - J_GG"]["ci95_low"]
    noninferior = lcb > F("-0.08")
    anti = contrasts[GRAPH]["anti_transfer"]["mean"]
    full = lcb > 0 and (anti > 0 or crossover["delta_M"]["mean"] > 0 or crossover["delta_int"]["mean"] > 0)
    passed = (all(wins.values()) and all(control_wins.values()) and noninferior
              and stationary_check["passed"])
    return dict(passed=passed, contrasts=contrasts, block_gains=blocks, wins=wins, controls=control_wins,
                control_endpoints=endpoints, stationary=stationary_check,
                stationary_gain=stationary, anti_transfer_gain=anti, graph_noninferiority=noninferior,
                full_thesis_superiority=full)


def _verdict(gates, full):
    if not gates["B1"]:
        return "HOLD_CONFIRM_PROTOCOL"
    if not gates["B2"] or not gates["B3"]:
        return "HOLD_CONFIRM_NEURAL_CAPABILITY"
    if not gates["B4"]:
        return "HOLD_CONFIRM_ARCHITECTURAL_DISCRIMINATION"
    if full:
        return "GO_REQUEST_SEALED_CONFIRM_FULL_THESIS"
    return "GO_REQUEST_SEALED_CONFIRM_BOUNDED_THESIS"


def certify_phase_b_dev(cells, *, teacher_audits=None, audit=None, b0_report=None, controls=None,
                        step_0=None, allow_synthetic=False, out_dir=None):
    """Certify four native cells and J_HG/J_GH on canonical DEV-128, always at 10,000 draws.

    Supply TRAIN dataset headers, the qualifying B0 report, three Hegel controls,
    and optional step_0 cells. Synthetic gate tests never issue official verdicts.
    """
    controls, step_0, audit = controls or {}, step_0 or {}, audit or {}
    if type(allow_synthetic) is not bool:
        raise ValueError("allow_synthetic must be a boolean")
    all_cells = (*cells.values(), *controls.values(), *step_0.values())
    for cell in all_cells:
        if _split(cell.get("split")) != "dev":
            raise SplitCustodyError("TRAIN diagnostics cannot certify DEV")
    if set(cells) - CELLS.keys() or set(step_0) - CELLS.keys() or set(controls) - set(CONTROLS):
        raise ValueError("Unexpected evaluation cell or diagnostic")
    step = cells.get(HEGEL, {}).get("step")
    complete = (step in (8, 16)
                and all(name in cells and _complete_cell(cells[name], expected, step)
                        and cells[name].get("adapter_sha256") == cells[expected[0]].get("adapter_sha256")
                        for name, expected in CELLS.items())
                and all(_complete_cell(c, CELLS[name], 0) for name, c in step_0.items()))
    hegel_digest = cells.get(HEGEL, {}).get("adapter_sha256")
    verified = {name: c for name, c in controls.items()
                if _digest(hegel_digest) and c.get("adapter_sha256") == hegel_digest
                and _complete_cell(c, CELLS[HEGEL], step, control_mode=name)}
    paired = {**cells, **verified, **{f"{k}_step_0": c for k, c in step_0.items()}}
    if teacher_audits is None:
        teacher_audits = audit.get("datasets", {}) if allow_synthetic else {}
    b1 = _b1(paired, teacher_audits, audit, complete, b0_report=b0_report,
             allow_synthetic=allow_synthetic)
    if not allow_synthetic:
        verified = {name: c for name, c in verified.items() if b1["checkpoints"][name]}
    gates = dict(B1=b1["passed"], B2=False, B3=False, B4=False)
    source = "model_bundle" if cells and all(map(_model_backed, all_cells)) else "injected"
    report = dict(protocol="g2a_v1", split="dev", generator=source, B1=b1, gates=gates,
                  synthetic_mode=allow_synthetic, official_certification_eligible=not allow_synthetic and gates["B1"],
                  telemetry={name: c["telemetry"] for name, c in cells.items()} if complete else {})
    full = False
    if complete:
        # Reorder by the generator, independently of batch order or shard arrival.
        design = _Bootstrap(evaluation_worlds(), DRAWS, SEED)
        report["bootstrap"] = dict(worlds=len(design.ids), clusters=design.clusters, draws=DRAWS,
                                   seed=SEED, strata=["block", "motif", "anti_transfer", "cluster_size"])
        b2, b3 = {}, {}
        for block in (0, 1):
            rows = [r for r in cells[HEGEL]["worlds"] if r["block"] == block]
            b2[str(block)], b3[str(block)] = _block_metrics(rows)
        cross = _crossover(design, cells[HEGEL], cells["J_HG"], cells["J_GH"], cells[GRAPH])
        b4 = _b4(design, cells, cross, verified)
        full = b4["full_thesis_superiority"]
        report.update(B2=b2, B3=b3, B4=b4, crossover=cross, step=step,
                      internalization={k: _internalization(design, c, cells[k]) for k, c in step_0.items()},
                      estimates={name: {k: design.estimate(c, metric=k)
                                        for k in ("task_b", "task_a", OR, "anti_transfer")}
                                 for name, c in cells.items()})
        gates.update(B2=all(m["passed"] for m in b2.values()),
                     B3=all(m["passed"] for m in b3.values()), B4=b4["passed"])
    report["verdict"] = _verdict(gates, full)
    if allow_synthetic and all(gates.values()):
        report["verdict"] = "SYNTHETIC_" + report["verdict"]
    if out_dir is not None:
        write_dev_report(report, out_dir)
    return report


def _interval_text(interval):
    mean, low, high = (float(interval[k]) for k in ("mean", "ci95_low", "ci95_high"))
    return f"{mean:.5f} [{low:.5f}, {high:.5f}]"


def _markdown(report):
    b1 = report["B1"]
    source = ("Injected generator" if report["generator"] == "injected" else "ModelBundle")
    if report["synthetic_mode"]:
        source += " · Synthetic test only"
    lines = [
        "# G2a Phase B neural DEV evaluation", "", f"{source} · **{report['verdict']}**", "",
        f"Official certification eligible · {report['official_certification_eligible']}", "",
        " · ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in report["gates"].items()), "",
        f"## B1 · {b1['primary_episodes']:,} of 4,096 primary episodes", "",
        "| Arm | Episodes | Syntax | Valid terminal | Teacher audit |",
        "|---|---:|---:|---:|---|",
    ]
    for name in NEURAL_ARMS:
        if name not in b1["arms"]:
            continue
        arm = b1["arms"][name]
        lines.append(f"| {name} | {b1['episode_counts'][name]} | {float(arm['syntax_valid_rate']):.2%} | "
                     f"{float(arm['valid_terminal_rate']):.2%} | {'PASS' if b1['teachers'][name] else 'FAIL'} |")
    failures = [f"{k.replace('_', ' ')} {n}" for k, n in b1["errors"].items() if n]
    if not report["synthetic_mode"]:
        if not b1["b0_verified"]:
            failures.append("B0 qualification missing or invalid")
        failures.extend(f"Unverified checkpoint {name}" for name, ok in sorted(b1["checkpoints"].items())
                        if not ok)
    lines.extend(["", " · ".join(failures) or "All reported protocol error counts were zero.", ""])
    if not b1["complete"]:
        lines.append("The six cells did not supply complete, paired DEV histories. B2–B4 were skipped.")
        return "\n".join(lines) + "\n"
    for gate, title in (("B2", "Absolute competence"), ("B3", "Mechanism capability")):
        lines.extend([f"## {gate} · {title}", "", "| Hegel metric | Block 0 | Block 1 |",
                      "|---|---:|---:|"])
        a, b = report[gate]["0"], report[gate]["1"]
        for key, value in a.items():
            label = key.replace("_", " ").capitalize().replace("Or ", "OR ")
            label = label.replace("task b", "Task B").replace("task a", "Task A")
            if isinstance(value, dict):
                lines.extend(f"| OR · {k} | {value[k]} | {b[key][k]} |" for k in ASSIGNMENTS)
            elif isinstance(value, F):
                lines.append(f"| {label} | {float(value):.5f} | {float(b[key]):.5f} |")
            else:
                lines.append(f"| {label} | {value} | {b[key]} |")
        lines.append("")
    b4 = report["B4"]
    lines.extend(["## B4 · Architectural discrimination", "",
                  "Each interval uses 10,000 paired bootstrap draws with seed 0 over 128 worlds "
                  "and 108 parents. Sampling preserves block, motif, second-shock status and parent size. "
                  "Task B is cumulative per world. Gates use unrounded values.", "",
                  "| Hegel gain over | Block 0 | Block 1 | Pooled Task B [95% CI] |",
                  "|---|---:|---:|---:|"])
    for name, contrast in b4["contrasts"].items():
        x, y = b4["block_gains"][name]
        lines.append(f"| {name} | {float(x):.5f} | {float(y):.5f} | {_interval_text(contrast['task_b'])} |")
    lines.extend(["", "| Hegel gain over | Endpoint | Worlds | Mean [95% CI] | Pass |",
                  "|---|---|---:|---:|---|"])
    for name, endpoint in b4["control_endpoints"].items():
        interval = _interval_text(endpoint) if endpoint["verified"] else "Missing or unverified"
        metric = "OR preservation rate" if endpoint["metric"] == OR else (
            endpoint["metric"].replace("_", " ") + " Task B")
        lines.append(f"| {name} | {metric} | {endpoint['worlds']} | {interval} | {b4['controls'][name]} |")
    s = b4["stationary"]
    lines.extend(["", f"Stationary cost and harm check · {s['passed']} · {s['worlds']} worlds",
                  "", f"Mean cost per world was {float(s['hegel_stationary_cost']):.5f} for Hegel and "
                  f"{float(s['graph_stationary_cost']):.5f} for Graph. Maximum paired excess was "
                  f"{float(s['max_world_cost_excess']):.5f} against a limit of {float(s['cost_margin']):.2f}. "
                  f"Hegel stale harm {float(s['hegel_stationary_stale']):.5f} · "
                  f"Spurious lifts {s['hegel_stationary_spurious_lifts']} · Both must be zero."])
    lines.extend(["", f"Stationary gain {float(b4['stationary_gain']):.5f} · "
                  f"Anti-transfer gain {float(b4['anti_transfer_gain']):.5f} · "
                  f"Graph noninferiority {b4['graph_noninferiority']} · "
                  f"Full thesis superiority {b4['full_thesis_superiority']}", "",
                  "## Paired crossover", "", "| Effect | Mean [95% CI] |", "|---|---:|"])
    for name, result in report["crossover"].items():
        lines.append(f"| {name} | {_interval_text(result)} |")
    for name, result in report["internalization"].items():
        lines.append(f"| {name} step {report['step']} minus step 0 | {_interval_text(result)} |")
    actions = report["telemetry"][R1]["action_counts"]
    lines.extend(["", f"R1 recorded {actions['env_reads']:,} environment reads and "
                  f"{actions['redundant_writes']:,} redundant writes."])
    return "\n".join(lines) + "\n"


def write_dev_report(report, out_dir):
    """Write aggregates only. Prompts, world IDs, local paths and generations stay out."""
    base = Path(out_dir) / "g2a_neural_dev_report"
    _write_json(base.with_suffix(".json"), report, default=float)
    base.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")


def _load_bundle(args):
    from .neural_train import DEFAULT_MODEL, load_g2a_adapter, load_model

    bundle = load_model(args.model or DEFAULT_MODEL, precision="fp16", expected_digests=LOCKED_G0_DIGESTS)
    folder = args.checkpoint.parent if args.checkpoint.is_file() else args.checkpoint
    sibling = folder.parent / "step_0"
    sft = None
    if folder != sibling and sibling.is_dir():
        sft = load_g2a_adapter(bundle, sibling, arm=args.arm, expected_stage=f"sft_{args.arm}",
                               mode="inference")
    stamp = load_g2a_adapter(bundle, args.checkpoint, arm=args.arm, mode="inference")
    if sft is not None:
        if (sft["adapter_sha256"] != stamp["sft_adapter_sha256"]
                or any(sft[k] != stamp[k] for k in (*_BANK_HASHES, "sft_updates"))):
            raise ValueError("Checkpoint does not descend from the matching step_0 adapter")
        stamp = dict(stamp, sft_checkpoint_sha256=sft["adapter_sha256"])
    return bundle, stamp


def _teacher_headers(path):
    if not path.is_dir():
        return _read_json(path)
    headers = {}
    for arm in NEURAL_ARMS:
        with (path / f"g2a_train_{arm}.json").open(encoding="utf-8") as stream:
            headers[arm] = json.loads(stream.readline())
    return headers


def _certify_cli(args):
    cells, sft, controls = {}, {}, {}
    for path in args.cells:
        cell = merge_eval_shards(path) if path.is_dir() else load_eval_cell(path)
        pair = cell["arm"], cell["memory_override"]
        name = next((k for k, v in CELLS.items() if v == pair), None)
        target = sft if cell["step"] == 0 else cells
        if not name or name in target:
            raise ValueError("Invalid or duplicate evaluation cell")
        target[name] = cell
    for name, path in args.control:
        if name in controls:
            raise ValueError("Duplicate diagnostic control")
        controls[name] = merge_eval_shards(path) if Path(path).is_dir() else load_eval_cell(path)
    report = certify_phase_b_dev(cells, teacher_audits=_teacher_headers(args.teacher_audits)
                                  if args.teacher_audits else None,
                                  b0_report=_read_json(args.b0_report) if args.b0_report else None,
                                  audit=_read_json(args.audit) if args.audit else None,
                                  controls=controls, step_0=sft, out_dir=args.out_dir)
    print(report["verdict"])
    return 0 if all(report["gates"].values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=NEURAL_ARMS)
    mode.add_argument("--merge", type=Path, metavar="SHARD_DIR")
    mode.add_argument("--certify", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--block", type=int)
    parser.add_argument("--memory-override", choices=(HEGEL, GRAPH))
    parser.add_argument("--control-mode", choices=CONTROLS)
    parser.add_argument("--model")
    parser.add_argument("--checkpoint", "--adapter", dest="checkpoint", type=Path)
    parser.add_argument("--step", type=int, help="Check the update count inferred from the adapter")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_ROLLOUT_MAX_NEW_TOKENS)
    parser.add_argument("--world-rank", type=int, default=int(os.environ.get("RANK", 0)))
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", 1)))
    parser.add_argument("--cells", nargs="+", type=Path, default=[],
                        help="Six eval_arm.json files or shard directories, plus optional step 0 cells")
    parser.add_argument("--teacher-audits", type=Path, help="TRAIN bank directory or JSON map of dataset headers")
    parser.add_argument("--b0-report", type=Path, help="Passing production B0 canary report")
    parser.add_argument("--audit", type=Path, help="JSON object of additional mismatch counters")
    parser.add_argument("--control", action="append", nargs=2, metavar=("NAME", "CELL_JSON"), default=[])
    args = parser.parse_args(argv)
    split = _split(args.split, args.block)
    if args.certify:
        if split != "dev" or args.block is not None:
            raise SplitCustodyError("Certification requires both DEV blocks")
        return _certify_cli(args)
    if args.merge:
        merge_eval_shards(args.merge, out_dir=args.out_dir)
        return 0
    if args.checkpoint is None:
        parser.error("--arm requires --checkpoint")
    bundle, stamp = _load_bundle(args)
    evaluate_arm_on_worlds(arm=args.arm, split=split, block=args.block, bundle=bundle,
                           checkpoint_metadata=stamp, control_mode=args.control_mode,
                           batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                           memory_override=args.memory_override,
                           world_rank=args.world_rank, world_size=args.world_size, step=args.step,
                           out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
