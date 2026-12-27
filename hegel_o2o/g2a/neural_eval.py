"""Greedy g2a_v2 evaluation, staged TRAIN_DIAG screens and paired DEV-128 gates.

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
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from hegel_o2o.manifest import SplitCustodyError

from .architectures import BlanketIndex
from .benchmark import CONTROL, D3, LIFT, OR, TOPOLOGY, TWINS, _or_assignment, _second_shock
from .env import NeutralPersistentEnv
from .generator import generate_worlds
from .neural_data import (
    FROZEN_TRAIN_DIAG_SCREEN_INDICES, GPU_HOUR_CAP, LOCKED_G0_DIGESTS, REPAIR_MODES, TRAIN_BLOCKS, TRAIN_DIAG_BLOCK,
    _json_line, _positive_finite, _train_coverage, _world_ids_sha256, train_diag_screen_worlds, train_diag_worlds,
    validate_b0_report,
)
from .neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_GEN_TOKENS, MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS,
    MAX_PROMPT_TOKENS, NEURAL_ARMS, PROTOCOL, RENDERER_VERSION, G2aNeuralSession,
    HegelNeuralMemory, _G2aSyntaxMask, _rejection_marker, render_prompt, token_count,
)
from .types import (
    ABSTAIN_CREDIT, COLLATERAL_PENALTY, H, LAMBDA_C, STALE_PENALTY, PersistentWorldSpec, Split,
)

HEGEL, GRAPH, FLAT, R1 = NEURAL_ARMS
CELLS = {**{arm: (arm, None) for arm in NEURAL_ARMS},
         "J_HG": (HEGEL, GRAPH), "J_GH": (GRAPH, HEGEL)}
CONTROL_METRICS = {"episode_reset": "persistent_memory", "scope_blind": "anti_transfer",
                   "blanket_invalidation": OR}
CONTROLS = tuple(CONTROL_METRICS)
STATIONARY_COST_MARGIN = F("0.20")
PROFILE_STEPS = {"full_16u": 16, "scaled_8u": 8}
_BANK_HASHES = ("dataset_sha256", "preference_sha256")
_CHECKPOINT_HASHES = ("adapter_sha256", "sft_adapter_sha256", "sft_checkpoint_sha256", "reference_sha256")
_CHECKPOINT_FIELDS = (*_CHECKPOINT_HASHES,
                      "repair_mode", "sft_rows", "pref_pairs", "sft_updates", "sft_target_updates", "rloo_updates",
                      "target_rloo_updates", "qualification_profile", "diagnostic_proof",
                      "stage", *_BANK_HASHES)
_SFT_TARGETS = (256, 512)
ASSIGNMENTS = ("rebind_1", "rebind_0", "keep_0")
DRAWS, SEED = 10_000, 0
DIAG = "train_diag"
DIAG_STAGES = ("stage1", "stage2", "stage3")
SCREEN_BASELINE = F("3.0703125")
_MISMATCHES = ("replay_mismatches", "scorer_mismatches", "budget_mismatches", "custody_mismatches")
_ERRORS = (*_MISMATCHES, "prompt_overflows", "incomplete_literal_acceptances")
_TERMINALS = ("valid_terminal_episodes", "clean_no_rejection_episodes", "recovered_terminal_episodes",
              "forced_abstention_episodes")
_REPAIRS = ("accepted_lifts", "accepted_patches", "post_commissioning_patches", "accepted_rebinds",
            "genuine_lifts", "genuine_post_commissioning_patches", "genuine_selective_rebinds")
_HISTOGRAMS = ("action_counts", "first_error_counts", "terminal_forcing_reasons")
_LIFT_COUNTS = ("attempted_lifts", "rejected_lifts", "recovered_after_rejected_lift")
_ACTIONS = {"start", "observe", "inspect_dep", "read", "evaluate", "write", "rebind", "submit",
            "abstain", "schema_lift", "local_patch", "env_reads", "redundant_writes", *_LIFT_COUNTS}
_REJECTIONS = {"probe", "node", "budget", "dup", "eval", "write", "rebind", "syntax", "limit"}
_FORCING = {"prompt_overflow", "decision_limit", "repeat_limit", "primitive_limit"}
_COUNTS = (*_ERRORS, "total_decisions", "syntax_valid_decisions", "exec_valid_decisions",
           *_TERMINALS, *_REPAIRS, "incomplete_literal_rejections", "turn_truncations",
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


@lru_cache(maxsize=1)
def _screen():
    return tuple(train_diag_screen_worlds())


def evaluation_worlds(split=Split.DEV, block=None, *, screen_16=False):
    split = _split(split, block)
    if screen_16:
        if split != DIAG:
            raise SplitCustodyError("The frozen screen requires TRAIN_DIAG")
        return _screen()
    bank = _bank(split)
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
            prefix = f"{PROTOCOL} prompt length "
            length = str(exc).removeprefix(prefix).partition(" ")[0]
            if not str(exc).startswith(prefix) or not length.isdigit():
                raise
            if len(prompts) == 1:
                return [_Overflow(int(length))]
            mid = len(prompts) // 2
            return [*generate(prompts[:mid]), *generate(prompts[mid:])]
    return generate


def _summary(rows):
    """Mean per-world return for a motif, or per-episode return at a fixed t."""
    counts = {k: sum(r["telemetry"][k] for r in rows) for k in _TERMINALS}
    n = counts["valid_terminal_episodes"] + counts["forced_abstention_episodes"]
    return dict(counts, episodes=n, valid_terminal_rate=F(counts["valid_terminal_episodes"], n),
                mean_task_b=_mean(r["task_b"] for r in rows))


def _telemetry(rows):
    totals = dict.fromkeys(_COUNTS, 0)
    histograms = {k: Counter() for k in _HISTOGRAMS}
    histograms["action_counts"].update(env_reads=0, redundant_writes=0)
    maximum = 0
    by_episode = defaultdict(list)
    for row in rows:
        stats = row["telemetry"]
        for key in _COUNTS:
            totals[key] += stats[key]
        maximum = max(maximum, stats["max_prompt_tokens"])
        for key, counts in histograms.items():
            counts.update(stats[key])
        for episode in row.get("episodes", ()):
            by_episode[str(episode["t"])].append(episode)
    totals.update({k: dict(sorted(v.items())) for k, v in histograms.items()})
    if by_episode:
        totals["by_episode"] = {t: _summary(group) for t, group in sorted(by_episode.items())}
    return dict(totals, max_prompt_tokens=maximum,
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
        self.stats.update(first_error_counts={}, terminal_forcing_reasons={})
        self.stats["max_prompt_tokens"] = 0
        self.redundant = getattr(self.session.memory, "redundant_writes", 0)
        self.rejected_lifts = 0

    def advance(self, turn, prompt=None):
        s, stats = self.session, self.stats
        if isinstance(turn, _Overflow):
            stats["prompt_overflows"] += 1
            stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], turn.tokens)
            s.apply_command('["A"]')
            stats["turn_truncations"] += 1
            stats["terminal_forcing_reasons"] = {"prompt_overflow": 1}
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
            command = "" if truncated else text
            result = s.apply_command(command)
            # Count selected lifts even if rejected before entering the paid journal.
            if not result.exec_valid and re.match(r'\[ *"L"', text):
                self.rejected_lifts += 1
            if not result.exec_valid and not stats["first_error_counts"]:
                # Only retain the protocol code, never the echoed arguments.
                reason = _rejection_marker(command, result.error).rsplit(":", 1)[1]
                stats["first_error_counts"] = {reason: 1}
            if result.truncated:
                reason = {"Repeated command limit": "repeat_limit", "Primitive call limit": "primitive_limit",
                          "Essential evidence exceeds prompt limit": "prompt_overflow"}.get(
                              result.error, "decision_limit")
                stats["terminal_forcing_reasons"] = {reason: 1}
            stats["syntax_valid_decisions"] += result.syntax_valid
            stats["exec_valid_decisions"] += result.exec_valid
            stats["prompt_overflows"] += int(n > MAX_PROMPT_TOKENS or "prompt limit" in result.error)
            stats["turn_truncations"] += int(truncated or result.truncated)
            if "complete obligation set" in result.error or text.replace(" ", "") == '["S",{}]':
                stats["incomplete_literal_rejections"] += 1
            stats["valid_terminal_episodes"] = int(s.ep is None and result.exec_valid and not result.truncated
                                                    and s.journal[-1][0].verb in ("submit", "abstain"))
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
            # The actor's episode is closed. Inspect only the host replay, at the
            # exact action boundary, without adding calls to the paid journal.
            key = action.node_id
            write = action.verb == "write" and reply.value is True
            rebind = action.verb == "rebind" and reply.value is True
            if write or rebind:
                truth = self.replay._run(key, ep.query, "truth").value
                # Only deployment connects an OR monitor to the selected physical feed.
                store = "deploy" if rebind else "installed"
                wrong = self.replay._run(key, ep.query, store).value != truth
            if rebind:
                previous = self.replay._active_clause_idx[key]
            stats["replay_mismatches"] += self.replay.step(action) != reply
            if write:
                counts[action.mode] += 1
                writes.add((key, action.mode))
                if wrong and self.replay._run(key, ep.query).value == truth:
                    if action.mode == "schema_lift" and self.world.motif != CONTROL:
                        stats["genuine_lifts"] += 1
                    elif action.mode == "local_patch" and ep.t > 0:
                        stats["genuine_post_commissioning_patches"] += 1
            if rebind:
                stats["accepted_rebinds"] += 1
                if (action.clause_idx != previous and wrong
                        and self.replay._run(key, ep.query, "deploy").value == truth):
                    stats["genuine_selective_rebinds"] += 1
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
        stats["accepted_lifts"] = counts["schema_lift"]
        counts["attempted_lifts"] = stats["accepted_lifts"] + self.rejected_lifts
        counts["rejected_lifts"] = self.rejected_lifts
        counts["recovered_after_rejected_lift"] = int(self.rejected_lifts > 0 and stats["valid_terminal_episodes"])
        stats["accepted_patches"] = counts["local_patch"]
        stats["post_commissioning_patches"] = counts["local_patch"] if ep.t > 0 else 0
        stats["action_counts"] = dict(counts)
        stats["mean_gen_tokens"] = stats["gen_tokens"] / max(1, stats["total_decisions"])
        # The host can force an abstention even after a syntactically and
        # operationally valid read. Only a clean actor terminal seals the episode.
        execution_failed = not stats["valid_terminal_episodes"]
        stats["clean_no_rejection_episodes"] = int(not execution_failed and not s.had_rejection)
        stats["recovered_terminal_episodes"] = int(not execution_failed and s.had_rejection)
        stats["forced_abstention_episodes"] = int(execution_failed)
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


def _attribution_options(header, current, history):
    if header is not None and (not isinstance(header, str) or not re.fullmatch(r"M [A-Z]", header)):
        raise ValueError("Expected a single memory header")
    if type(current) is not bool or type(history) is not bool:
        raise ValueError("Expected boolean witness masks")
    return dict(memory_header_override=header, mask_current_witnesses=current, mask_historical_scope=history)


def _diagnostic_only(record):
    """Legacy stamps omit the flag. Only an explicit false is equivalent."""
    return isinstance(record, Mapping) and record.get("diagnostic_proof", False) is not False


def evaluate_arm_on_worlds(
    worlds: Sequence[PersistentWorldSpec] | None = None, arm: str = HEGEL,
    generate_batch_fn: Callable[[Sequence[str]], Sequence] | None = None, *,
    bundle=None, tokenizer=None, memory_override=None, split=Split.DEV, block=None,
    batch_size=8, world_rank=0, world_size=1, out_dir=None, step=None, adapter_sha256=None,
    control_mode=None, checkpoint_metadata=None, max_new_tokens=DEFAULT_ROLLOUT_MAX_NEW_TOKENS,
    screen_16=False, memory_header_override=None, mask_current_witnesses=False, mask_historical_scope=False,
    header_controlled=False, stage3_report=None, b0_report=None, prior_gpu_hours=0.0,
):
    """Evaluate a cell or its strided rank. Use the same world list on every rank.

    Use a separate out_dir per weights/renderer/control/step combination. Pass
    the verified loader stamp as checkpoint_metadata for model-backed runs
    and the matching Stage 3 report for model-backed DEV.
    """
    split = _split(split, block)
    options = _attribution_options(memory_header_override, mask_current_witnesses, mask_historical_scope)
    if split != DIAG and (screen_16 or any(options.values())):
        raise SplitCustodyError("Screens and attribution interventions require TRAIN_DIAG")
    if header_controlled:
        if (split != "dev" or arm not in (HEGEL, GRAPH) or block is not None
                or memory_override is not None or control_mode is not None):
            raise SplitCustodyError("Header-controlled DEV requires native Hegel or Graph on both blocks")
        options["memory_header_override"] = "M X"
    provenance = getattr(bundle, "training_provenance", None)
    if checkpoint_metadata is None:
        checkpoint_metadata = provenance
    proof = _diagnostic_only(checkpoint_metadata) or _diagnostic_only(provenance)
    if proof and split != DIAG:
        raise SplitCustodyError("Diagnostic proof checkpoints require TRAIN_DIAG")
    if split == "dev" and bundle is not None:
        if (not isinstance(checkpoint_metadata, Mapping)
                or not _stage3_ok(stage3_report, arm, checkpoint_metadata,
                                  checkpoint_metadata.get("rloo_updates"), max_new_tokens)):
            raise SplitCustodyError("Stage 3 did not authorize this DEV checkpoint, mode or max_new_tokens")
    worlds = evaluation_worlds(split, block, screen_16=screen_16) if worlds is None else tuple(worlds)
    if screen_16 and worlds != _screen():
        raise SplitCustodyError("Expected the frozen 16-world TRAIN_DIAG screen")
    if any(w.split is not (Split.TRAIN if split == DIAG else Split.DEV) for w in worlds):
        raise SplitCustodyError("Mixed or forbidden evaluation split")
    bank = _bank(split)
    for w in worlds:  # Check the *entire* request before model import or rank selection.
        if (w.world_id not in bank or bank[w.world_id][0] != w or
                (block is not None and bank[w.world_id][1] != block)):
            raise SplitCustodyError("World outside the requested Phase B bank")
    ids = [w.world_id for w in worlds]
    if header_controlled and set(ids) != set(bank):
        raise SplitCustodyError("Header-controlled DEV requires the full paired bank")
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
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_GEN_TOKENS:
        raise ValueError(f"Expected max_new_tokens in 1..{MAX_GEN_TOKENS}")
    if type(prior_gpu_hours) not in (int, float) or not 0 <= prior_gpu_hours < math.inf:
        raise ValueError("Prior GPU-hours must be finite and nonnegative")
    if proof and prior_gpu_hours >= GPU_HOUR_CAP:
        raise ValueError("Aggregate 48 GPU-hour cap exceeded")
    if b0_report is not None and prior_gpu_hours > 0:
        if not isinstance(b0_report, Mapping) or not _positive_finite(b0_report.get("eval_episodes_per_sec")):
            raise ValueError("Expected a finite positive B0 evaluation rate")
        # B0 measures aggregate throughput. Charge the whole cell before rank selection.
        pending_gpu_hours = 4 * (len(worlds) * H / b0_report["eval_episodes_per_sec"]) / 3600
        cap = b0_report.get("gpu_hour_cap", GPU_HOUR_CAP)
        if cap != GPU_HOUR_CAP and not _b0_ok(b0_report):
            raise ValueError("Unqualified B0 GPU-hour cap")
        if proof:
            cap = min(cap, GPU_HOUR_CAP)
        if prior_gpu_hours + pending_gpu_hours > cap:
            raise ValueError(f"Aggregate {cap:g} GPU-hour cap exceeded")
    metadata = dict(max_new_tokens=max_new_tokens)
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
        if (checkpoint_metadata.get("protocol") != PROTOCOL
                or checkpoint_metadata.get("renderer_version") != RENDERER_VERSION
                or checkpoint_metadata.get("repair_mode") not in REPAIR_MODES):
            raise ValueError("Checkpoint protocol, renderer or repair mode mismatch")
        metadata.update({k: checkpoint_metadata[k] for k in _CHECKPOINT_FIELDS if k in checkpoint_metadata})
        if proof:
            metadata["diagnostic_proof"] = True
        # A loaded SFT actor is itself the SFT checkpoint. For RLOO only the
        # loader's independently verified sibling can supply this evidence.
        if metadata["stage"] == f"sft_{arm}" and hasattr(bundle, "trainable"):
            if ("sft_checkpoint_sha256" in metadata
                    and metadata["sft_checkpoint_sha256"] != metadata["adapter_sha256"]):
                raise ValueError("SFT checkpoint digest mismatch")
            metadata["sft_checkpoint_sha256"] = metadata["adapter_sha256"]
        updates = metadata["rloo_updates"]
        if step is not None and step != updates:
            raise ValueError("Requested step does not match the checkpoint")
        if adapter_sha256 is not None and adapter_sha256 != metadata.get("adapter_sha256"):
            raise ValueError("Requested adapter does not match the checkpoint")
        step = updates
    if out_dir is not None:
        name = f"eval_shard_rank{world_rank}.json" if world_size > 1 else "eval_arm.json"
        output = Path(out_dir) / name
        if split == "dev" and output.exists():
            raise FileExistsError("Refusing to overwrite completed DEV evaluation artifact (once-only custody guard)")
    if bundle is not None:
        if getattr(bundle, "adapter_arm", None) not in (None, arm):
            raise ValueError("Checkpoint arm does not match the evaluation arm")
        if getattr(bundle, "digests", None) != LOCKED_G0_DIGESTS:
            raise ValueError("Model digests differ from locked G0")
        metadata.update(model_digests=dict(bundle.digests))
        tokenizer = bundle.tokenizer
        generate_batch_fn = _live_generator(bundle, max_new_tokens=max_new_tokens)

    if header_controlled and step not in (None, 8, 16):
        raise ValueError("Header-controlled DEV requires a final checkpoint")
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
                    prompt = render_prompt(rollout.session, memory_override=memory_override, **options)
                except ValueError as exc:
                    if not any(key in str(exc) for key in ("prompt budget", "memory header",
                                                          "Attribution control exceeds token limit")):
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
    cell = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, split=split, arm=arm,
                memory_override=memory_override, screen_16=screen_16, **options,
                step=16 if step is None else step, control_mode=control_mode,
                world_rank=world_rank, world_size=world_size, world_ids=ids, worlds=rows,
                telemetry=_telemetry(rows), adapter_sha256=adapter_sha256,
                generator=kind, generator_kind=kind)
    cell.update(metadata)
    if out_dir is not None:
        _write_json(output, cell, exclusive=split == "dev")
    return cell


def _write_json(path, data, *, default=str, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, sort_keys=True, default=default, allow_nan=False, indent=2)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(text + "\n")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_eval_cell(path, *, expected_split=None):
    """Restore rational cell values without passing them through binary floats."""
    return _restore_cell(_read_json(path), expected_split)


def _restore_cell(cell, expected_split):
    _split(cell["split"])
    if expected_split is not None and cell["split"] != expected_split:
        raise SplitCustodyError("Unexpected evaluation split")
    for summary in cell["telemetry"].get("by_episode", {}).values():
        for k in ("mean_task_b", "valid_terminal_rate"):
            summary[k] = F(summary[k])
    for row in cell["worlds"]:
        for obj in (row, *row["episodes"]):
            for k in (*_SCORE_FIELDS, "twin_accuracy", "twin_regret"):
                if k in obj:
                    obj[k] = F(obj[k])
    return cell


def merge_eval_shards(directory, *, out_dir=None, expected_split=None):
    """Require one complete, nonoverlapping partition of the same evaluation plan."""
    shards = [load_eval_cell(p, expected_split=expected_split)
              for p in sorted(Path(directory).glob("eval_shard_rank*.json"))]
    if not shards:
        raise ValueError("No evaluation shards")
    first = shards[0]
    if first.get("protocol") != PROTOCOL or first.get("renderer_version") != RENDERER_VERSION:
        raise ValueError("Incompatible evaluation protocol")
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
                or any(r["telemetry"] != _telemetry(r["episodes"]) for r in rows)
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


def _complete_cell(cell, expected, step, control_mode=None, **design):
    """Validate the official design and reconcile all derived world and cell totals."""
    try:
        return _matches_design(cell, expected, step, control_mode, **design)
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        # A partial or malformed cell is never eligible for inference.
        return False


def _episode_ok(e, ep, motif, redundant):
    """Reconcile episode counters and the two exact Phase A reward identities."""
    stats = e["telemetry"]
    if (any(type(stats[k]) is not int or stats[k] < 0 for k in (*_COUNTS, "max_prompt_tokens"))
            or not (stats["exec_valid_decisions"] <= stats["syntax_valid_decisions"]
                    <= stats["total_decisions"] <= MAX_MODEL_DECISIONS)
            or stats["mean_gen_tokens"] != stats["gen_tokens"] / max(1, stats["total_decisions"])
            or (stats["max_prompt_tokens"] > MAX_PROMPT_TOKENS and not stats["prompt_overflows"])):
        return False
    actions, first, forcing = (stats[k] for k in _HISTOGRAMS)
    if (not actions.keys() <= _ACTIONS or not first.keys() <= _REJECTIONS or not forcing.keys() <= _FORCING
            or any(type(n) is not int or n < 0 for n in actions.values())
            or any(type(n) is not int or n != 1 for n in (*first.values(), *forcing.values()))):
        return False
    valid, clean, recovered, forced = (stats[k] for k in _TERMINALS)
    if any(k in actions for k in _LIFT_COUNTS):
        attempts, failures, recovered_lift = (actions[k] for k in _LIFT_COUNTS)
        if (attempts != failures + stats["accepted_lifts"]
                or failures > stats["total_decisions"] - stats["exec_valid_decisions"]
                or recovered_lift != int(failures > 0 and valid)):
            return False
    rejected = stats["exec_valid_decisions"] < stats["total_decisions"]
    abstain = actions.get("abstain", 0)
    if (valid + forced != 1 or clean + recovered != valid or recovered != valid * rejected
            or len(first) != int(rejected) or len(forcing) != forced
            or actions.get("start") != 1 or abstain + actions.get("submit", 0) != 1
            or forced > min(abstain, stats["turn_truncations"]) or valid > stats["exec_valid_decisions"]
            or e["execution_failed"] is not bool(forced)
            or stats["accepted_lifts"] != actions.get("schema_lift", 0)
            or stats["accepted_patches"] != actions.get("local_patch", 0)
            or stats["accepted_lifts"] + stats["accepted_patches"] > actions.get("write", 0)
            or stats["post_commissioning_patches"] != (stats["accepted_patches"] if ep.t else 0)
            or stats["accepted_rebinds"] > actions.get("rebind", 0)
            or stats["genuine_lifts"] > (0 if motif == CONTROL else stats["accepted_lifts"])
            or stats["genuine_post_commissioning_patches"] > stats["post_commissioning_patches"]
            or stats["genuine_selective_rebinds"] > stats["accepted_rebinds"]
            or stats["spurious_stationary_lifts"] != (stats["accepted_lifts"] if motif == CONTROL else 0)):
        return False
    if (any(type(e[k]) not in (int, F) for k in _SCORE_FIELDS)
            or any(not 0 <= e[k] <= 1 for k in ("delivery", "held_out", OR, "reuse", "stale"))
            or not 0 <= e["cost"] <= ep.budget or e["reuse"] > e["held_out"]
            or e["or_at_risk"] is not (motif == OR and bool(ep.overrides))
            or type(e["evidence_backed_abstain"]) is not bool):
        return False
    charge = LAMBDA_C * e["cost"]
    if abstain:
        return (e["task_a"] == e["task_b"] == ABSTAIN_CREDIT * e["evidence_backed_abstain"] - charge
                and e["delivery"] == e["held_out"] == e["reuse"] == e["stale"] == 0
                and e[OR] == int(not e["or_at_risk"]))
    weight = sum(o.weight for o in ep.obligations if o.node_id in redundant)
    harm = STALE_PENALTY * e["stale"] + COLLATERAL_PENALTY * weight * (1 - e[OR])
    return (not e["evidence_backed_abstain"] and (weight > 0 or e[OR] == 1)
            and e["task_a"] == e["delivery"] - charge and e["task_b"] == e["held_out"] - charge - harm)


def _matches_design(cell, expected, step, control_mode, *, split="dev", screen_16=False, attribution_ids=None):
    options = _attribution_options(cell.get("memory_header_override"), cell.get("mask_current_witnesses", False),
                                   cell.get("mask_historical_scope", False))
    if (cell.get("protocol") != PROTOCOL or cell.get("renderer_version") != RENDERER_VERSION
            or cell.get("split") != split or cell.get("step") != step
            or ("repair_mode" in cell and cell["repair_mode"] not in REPAIR_MODES)
            or cell.get("screen_16", False) is not screen_16
            or (any(options.values()) and attribution_ids is None)
            or cell.get("control_mode") != control_mode or cell.get("rloo_updates", step) != step
            or (cell.get("arm"), cell.get("memory_override")) != expected
            or (cell.get("world_rank"), cell.get("world_size")) != (0, 1)):
        return False
    bank, rows = _bank(split), cell["worlds"]
    ids = [r["world_id"] for r in rows]
    required = set(bank) if attribution_ids is None else attribution_ids
    if screen_16:
        required = {w.world_id for w in _screen()}
    if len(ids) != len(required) or set(ids) != required or ids != cell["world_ids"]:
        return False
    for row in rows:
        world, block = bank[row["world_id"]]
        if any(row[k] != v for k, v in _metadata(world, block).items()):
            return False
        episodes = row["episodes"]
        if [e["t"] for e in episodes] != list(range(H)):
            return False
        redundant = {n.node_id for n in world.nodes if len(n.support_clauses) > 1}
        for e, ep in zip(episodes, world.episodes):
            if not _episode_ok(e, ep, world.motif, redundant):
                return False
        if (any(type(row[k]) not in (int, F) or row[k] != sum(e[k] for e in episodes) for k in ("task_a", "task_b"))
                or row["telemetry"] != _telemetry(episodes)
                or any(row.get(k) != v for k, v in _mechanisms(world, episodes).items())):
            return False
    return cell["telemetry"] == _telemetry(rows)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _model_backed(cell):
    return (cell.get("generator_kind") == "model_bundle"
            and cell.get("generator") == "model_bundle")


def _teacher_ok(arm, header, *, bank=None, allow_synthetic=False):
    """Check full trajectories separately from B0's token audit of the sampled labels."""
    if (not isinstance(header, Mapping) or header.get("arm", arm if allow_synthetic else None) != arm
            or header.get("split", "train" if allow_synthetic else None) != "train"
            or header.get("protocol", PROTOCOL if allow_synthetic else None) != PROTOCOL):
        return False
    audit = header.get("audit", header if allow_synthetic else None)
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
    provenance = header.get("provenance")
    if not isinstance(provenance, Mapping) or not isinstance(bank, Mapping):
        return False
    try:
        if header.get("provenance_sha256") != sha256(_json_line(provenance).encode()).hexdigest():
            return False
    except (TypeError, ValueError):
        return False
    mode = bank.get("repair_mode")
    # The TRAIN writer puts renderer and tokenizer evidence in the hashed
    # provenance record, and the full-trajectory counts in the separate audit.
    return (mode in REPAIR_MODES and all(r.get("repair_mode") == mode for r in (header, audit, provenance))
            and provenance.get("arm") == arm and provenance.get("protocol") == PROTOCOL
            and provenance.get("renderer_version") == RENDERER_VERSION
            and type(provenance.get("seed")) is int
            and type(provenance.get("alt_view_fraction")) is float
            and provenance["alt_view_fraction"] == (.1 if arm in (HEGEL, GRAPH) else 0.0)
            and all(("protocol" not in r or r["protocol"] == PROTOCOL)
                    and ("renderer_version" not in r or r["renderer_version"] == RENDERER_VERSION)
                    for r in (header, audit))
            and audit.get("worlds") == 512 and audit.get("episodes") == 4096 and audit.get("clusters") == 432
            and provenance.get("train_blocks") == TRAIN_BLOCKS
            and provenance.get("world_count") == 512 and provenance.get("cluster_count") == 432
            and provenance.get("world_ids_sha256") == audit.get("world_ids_sha256")
            == _world_ids_sha256(_train_coverage(TRAIN_BLOCKS)[0])
            and provenance.get("tokenizer_kind") == "hf"
            and all(provenance.get(k) == LOCKED_G0_DIGESTS[k]
                    for k in ("tokenizer_sha256", "chat_template_sha256"))
            and all(r.get("sft_rows") == 8192 and r.get("pref_pairs") == 128 for r in (header, provenance, bank))
            and audit.get("truncations") == audit.get("illegal_actions") == 0 and audit["examples"] >= 4096
            and all(_digest(header.get(k)) and header[k] == bank.get(k) == provenance.get(k)
                    for k in _BANK_HASHES))


def _b0_ok(report, *, allow_synthetic=False):
    return validate_b0_report(report, allow_synthetic=allow_synthetic)


def _tokens_match(cell, expected):
    limit = cell.get("max_new_tokens")
    return type(limit) is int and type(expected) is int and 1 <= limit <= MAX_GEN_TOKENS and limit == expected


def _model_provenance_ok(cell, *, initial):
    """Require the checkpoint's own evidence, even with a separate step_0 rollout."""
    return (_model_backed(cell) and cell.get("model_digests") == LOCKED_G0_DIGESTS
            and cell.get("protocol") == PROTOCOL and cell.get("renderer_version") == RENDERER_VERSION
            and cell.get("repair_mode") in REPAIR_MODES
            and cell.get("sft_rows") == 8192 and cell.get("pref_pairs") == 128
            and all(_digest(cell.get(k)) for k in (*_CHECKPOINT_HASHES, *_BANK_HASHES))
            and cell["sft_checkpoint_sha256"] == cell["sft_adapter_sha256"]
            == cell["adapter_sha256" if initial else "reference_sha256"])


def _checkpoint_ok(cell, primary, sft, b0, *, initial=False, sft_updates=None):
    """Bind every renderer to the same actor, frozen SFT reference and qualified TRAIN bank."""
    if any(map(_diagnostic_only, (cell, primary, sft))):
        return False
    sft_target = b0.get("sft_target_updates", 256)
    if sft_target not in _SFT_TARGETS:
        return False
    if sft_updates is None:
        sft_updates = sft_target
    arm = primary.get("arm")
    profile = b0["qualification_profile"]
    target = PROFILE_STEPS[profile]
    bank = b0["datasets"][arm]
    ancestor = cell.get("sft_adapter_sha256")
    if (not _model_provenance_ok(cell, initial=initial)
            or not _tokens_match(cell, b0["max_new_tokens"])
            or cell.get("repair_mode") != b0["repair_mode"] or cell.get("repair_mode") != bank["repair_mode"]
            or cell.get("arm") != arm or any(cell.get(k) != bank[k] for k in _BANK_HASHES)
            or cell.get("qualification_profile") != profile or cell.get("sft_updates") != sft_updates
            or cell.get("sft_target_updates") != sft_target or cell.get("step") != (0 if initial else target)
            or cell.get("target_rloo_updates") != target or cell.get("rloo_updates") != (0 if initial else target)
            or ancestor != primary.get("sft_adapter_sha256")):
        return False
    if initial:
        return cell.get("stage") == f"sft_{arm}"
    return (cell.get("stage") == f"rloo_{arm}" and cell["adapter_sha256"] == primary.get("adapter_sha256")
            and (not sft or sft.get("adapter_sha256") == ancestor))


def _stage3_attribution_complete(summary):
    if (not isinstance(summary, Mapping) or summary.get("protocol") != PROTOCOL
            or summary.get("split") != DIAG or summary.get("worlds") != 64):
        return False

    def measured(record):
        return isinstance(record, Mapping) and all(record.get(k) is not None for k in (
            "task_b", "verified_reuse", "clean_no_rejection_episodes", *_REPAIRS))

    for key in ("header_swap", "content_swap", "witness_matrix"):
        entries = summary.get(key)
        if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], Mapping):
            return False
        entry = entries[0]
        if entry.get("arm") != HEGEL:
            return False
        if key != "witness_matrix" and (entry.get("visibility") != "11"
                or not all(measured(entry.get(k)) for k in ("baseline", "intervention", "delta"))):
            return False
    matrix = summary["witness_matrix"][0]
    cells, deltas = matrix.get("cells"), matrix.get("deltas")
    return (isinstance(cells, Mapping) and set(cells) == {"00", "01", "10", "11"}
            and isinstance(deltas, Mapping) and set(deltas) == {"00", "01", "10"}
            and all(map(measured, (*cells.values(), *deltas.values(), matrix.get("interaction")))))


def _stage3_ok(report, arm, checkpoint, step, max_new_tokens):
    """Check one final actor or its authorized SFT ancestor before DEV access."""
    if (not isinstance(report, Mapping) or report.get("stage") != "stage3" or report.get("split") != DIAG
            or report.get("worlds") != 64 or arm not in NEURAL_ARMS or not isinstance(checkpoint, Mapping)
            or _diagnostic_only(checkpoint)
            or checkpoint.get("sft_target_updates") not in _SFT_TARGETS
            or checkpoint.get("sft_updates") != checkpoint["sft_target_updates"]
            or checkpoint["sft_target_updates"] != report.get("sft_target_updates", 256)
            or report.get("protocol") != PROTOCOL or report.get("renderer_version") != RENDERER_VERSION
            or report.get("passed") is not True or report.get("official_authorization_eligible") is not True
            or report.get("synthetic_mode") is not False or report.get("verdict") != "PASS"
            or report.get("b0_verified") is not True or report.get("attribution_verified") is not True
            or report.get("repair_mode") not in REPAIR_MODES or report["repair_mode"] != checkpoint.get("repair_mode")
            or report.get("qualification_profile") not in tuple(PROFILE_STEPS)
            or report.get("qualification_profile") != checkpoint.get("qualification_profile")
            or checkpoint.get("arm") != arm or type(step) is not int
            or not _tokens_match(report, max_new_tokens)):
        return False
    arms, identities, attribution = report.get("arms"), report.get("checkpoints"), report.get("attribution")
    if (not isinstance(arms, Mapping) or set(arms) != set(NEURAL_ARMS)
            or not isinstance(identities, Mapping) or set(identities) != set(NEURAL_ARMS)
            or not _stage3_attribution_complete(attribution) or attribution.get("passed") is not True):
        return False
    for name, identity in identities.items():
        metrics = arms[name]
        if (not isinstance(metrics, Mapping) or metrics.get("complete") is not True
                or metrics.get("passed") is not True or not isinstance(identity, Mapping)
                or identity.get("repair_mode") != report["repair_mode"]
                or identity.get("step") != PROFILE_STEPS[report["qualification_profile"]]
                or not all(_digest(identity.get(k)) for k in _CHECKPOINT_HASHES)
                or identity["reference_sha256"] != identity["sft_adapter_sha256"]
                or identity["sft_checkpoint_sha256"] != identity["sft_adapter_sha256"]
                or any(metrics.get(k) != identity[k] for k in ("adapter_sha256", "repair_mode", "step"))):
            return False
    hegel = arms[HEGEL]
    if not isinstance(hegel.get("checks"), Mapping) or any(
            hegel["checks"].get(gate) is not True or not isinstance(hegel.get(gate), Mapping)
            or hegel[gate].get("passed") is not True for gate in ("B2", "B3")):
        return False
    approved = identities[arm]
    if step == 0:
        return (arm in (HEGEL, GRAPH) and checkpoint.get("stage") == f"sft_{arm}"
                and checkpoint.get("adapter_sha256") == checkpoint.get("sft_adapter_sha256")
                == approved["sft_adapter_sha256"])
    return (step == approved["step"] and checkpoint.get("stage") == f"rloo_{arm}"
            and all(checkpoint.get(k) == approved[k] for k in _CHECKPOINT_HASHES))


def _b1(cells, teacher_audits, audit, complete, *, b0_report=None, allow_synthetic=False, stage3_report=None,
        submitted_controls=None):
    counts = {arm: sum(len(row.get("episodes", ())) for row in cells.get(arm, {}).get("worlds", ()))
              for arm in NEURAL_ARMS}
    b0 = b0_report if isinstance(b0_report, Mapping) else {}
    qualified = _b0_ok(b0, allow_synthetic=allow_synthetic)
    stage3_verified = all(cells.get(arm, {}).get("step") in (8, 16)
                          and _stage3_ok(stage3_report, arm, cells[arm], cells[arm]["step"],
                                         cells[arm].get("max_new_tokens")) for arm in NEURAL_ARMS)
    limit = cells.get(HEGEL, {}).get("max_new_tokens") if allow_synthetic else b0.get("max_new_tokens")
    # Invalid controls still count against budget parity, even when excluded from inference.
    token_checks = {name: _tokens_match(c, limit) for name, c in {**cells, **(submitted_controls or {})}.items()}
    banks = b0["datasets"] if qualified else {}
    teachers = {arm: _teacher_ok(arm, teacher_audits.get(arm, {}), bank=banks.get(arm),
                                 allow_synthetic=allow_synthetic) for arm in NEURAL_ARMS}
    error_keys = (*_ERRORS, "teacher_exclusions", "prefix_conflicts", "teacher_truncations",
                  "teacher_rejected", "budget_version_mismatches")
    errors = dict.fromkeys(error_keys, 0)

    def add_errors(record, keys):
        for key in keys:
            count = record.get(key, 0)
            if type(count) is not int or count < 0:
                errors["invalid_error_counts"] = errors.get("invalid_error_counts", 0) + 1
            else:
                errors[key] += count

    add_errors(audit, error_keys)
    add_errors(b0, error_keys)
    checkpoints = {}
    if not allow_synthetic:
        for name in cells.keys() | CELLS.keys() | set(CONTROLS) | {f"{HEGEL}_step_0", f"{GRAPH}_step_0"}:
            initial = name.endswith("_step_0")
            arm = CELLS.get(name.removesuffix("_step_0"), (HEGEL, None))[0]
            checkpoints[name] = (qualified and complete and name in cells
                                 and _checkpoint_ok(cells[name], cells[arm], cells.get(f"{arm}_step_0", {}),
                                                    b0, initial=initial))
    arms = {}
    for name, cell in cells.items():
        stats = cell.get("telemetry", {})
        add_errors(stats, _ERRORS)
        if name in NEURAL_ARMS:
            n = stats.get("total_decisions", 0)
            syntax = F(stats.get("syntax_valid_decisions", 0), n) if n else F()
            terminal = F(stats.get("valid_terminal_episodes", 0), 128 * H)
            arms[name] = dict(syntax_valid_rate=syntax, valid_terminal_rate=terminal,
                              passed=F("0.99") <= syntax <= 1 and F("0.95") <= terminal <= 1)
    passed = (complete and all(token_checks.values()) and all(n == 1024 for n in counts.values())
              and all(teachers.values()) and not any(errors.values()) and all(a["passed"] for a in arms.values())
              and (allow_synthetic or (qualified and stage3_verified and all(checkpoints.values()))))
    return dict(passed=passed, complete=complete, primary_episodes=sum(counts.values()),
                b0_verified=qualified, stage3_verified=stage3_verified, checkpoints=checkpoints,
                token_budget_verified=token_checks,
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


def _require_diag(cells):
    # Check the entire request before opening a design bank.
    if any(c.get("split") != DIAG for c in cells):
        raise SplitCustodyError("Only TRAIN_DIAG histories may enter this diagnostic")


def _diag_checkpoint_ok(cell, arm, stage, profile, mode, *, b0=None):
    target = PROFILE_STEPS[profile]
    step = target if stage == "stage3" else 0
    sft_target = cell.get("sft_target_updates")
    updates = 128 if stage == "stage1" else sft_target
    if (sft_target not in _SFT_TARGETS or cell.get("arm") != arm or cell.get("repair_mode") != mode
            or cell.get("qualification_profile") != profile):
        return False
    if b0 is not None:
        if not _checkpoint_ok(cell, cell, {}, b0, initial=not step, sft_updates=updates):
            return False
    else:
        if (cell.get("sft_updates") != updates
                or cell.get("target_rloo_updates") != target or cell.get("rloo_updates") != step
                or cell.get("stage") != (f"rloo_{arm}" if step else f"sft_{arm}")):
            return False
        if _model_backed(cell):
            if not _model_provenance_ok(cell, initial=not step):
                return False
        elif cell.get("generator_kind") != "injected" or cell.get("generator") != "injected":
            return False
    return _complete_cell(cell, CELLS[arm], step, split=DIAG, screen_16=stage == "stage1")


def _semantic_repair_rate(metrics):
    """Equally weight genuine repairs per shifted opportunity and shifted held-out accuracy."""
    repairs = metrics["genuine_lifts"] + metrics["genuine_post_commissioning_patches"]
    return (F(repairs, metrics["shifted_opportunities"]) + _exact(metrics["shifted_held_out"])) / 2


def _diag_metrics(stage, arm, cell):
    rows, stats = cell["worlds"], cell["telemetry"]
    n = stats["total_decisions"]
    clean = stats["clean_no_rejection_episodes"]
    first = stats["by_episode"]["0"]["clean_no_rejection_episodes"]
    syntax = F(stats["syntax_valid_decisions"], n) if n else F()
    valid = F(stats["exec_valid_decisions"], n) if n else F()
    task_b = _mean(r["task_b"] for r in rows)
    errors = {key: stats[key] for key in _ERRORS}
    metrics = dict(complete=True, errors=errors, mean_task_b=task_b, syntax_valid_rate=syntax,
                   exec_valid_rate=valid, t0_clean=first, mean_cost=_mean(
                       sum(e["cost"] for e in r["episodes"]) for r in rows),
                   **{k: stats[k] for k in (*_TERMINALS, *_REPAIRS)})
    checks = dict(protocol=not any(errors.values()))
    if stage in ("stage1", "stage2"):
        screen = stage == "stage1"
        checks.update(clean=clean >= (103 if screen else 461), t0_clean=first >= (13 if screen else 58),
                      syntax=syntax >= (F(".99") if screen else F(".995")),
                      lift=stats["genuine_lifts"] >= 1, patch=stats["genuine_post_commissioning_patches"] >= 1,
                      task_b=task_b > SCREEN_BASELINE if screen else task_b >= F("5.50"))
        if screen:
            # Only solvable episodes from the onset of a shift can require repair.
            shifted = [e for r in rows if r["solvable"] and r["shift_at"] is not None
                       for e in r["episodes"] if e["t"] >= r["shift_at"]]
            metrics.update(worlds=len(rows), episodes=sum(len(r["episodes"]) for r in rows),
                           shifted_opportunities=len(shifted), shifted_held_out=_mean(e["held_out"] for e in shifted))
            metrics["semantic_repair_success_rate"] = _semantic_repair_rate(metrics)
        else:
            held = _mean(e["held_out"] for r in rows if r["solvable"] for e in r["episodes"])
            unseen = sum(r["d3_success"] for r in rows if r["motif"] == D3 and not r["solvable"])
            metrics.update(solvable_held_out=held, d3_unidentifiable=unseen)
            checks.update(exec_valid=valid >= F(".95"), held_out=held >= F(".75"),
                          d3_unidentifiable=unseen == 2, rebind=stats["genuine_selective_rebinds"] >= 1)
    else:
        checks.update(clean=clean >= 487)
        metrics.update(adapter_sha256=cell.get("adapter_sha256"), repair_mode=cell["repair_mode"], step=cell["step"])
        if arm == HEGEL:
            b2, b3 = _block_metrics(rows)
            metrics.update(B2=b2, B3=b3)
            checks.update(B2=b2["passed"], B3=b3["passed"])
    return dict(metrics, checks=checks, passed=all(checks.values()))


def _actor_identity(cell):
    return tuple(cell.get(k) for k in ("arm", "step", "model_digests", "generator", "generator_kind",
                                      "max_new_tokens", *_CHECKPOINT_FIELDS))


def _stage3_matrix(h, attribution):
    """Pair the fixed interventions with the complete native Hegel trajectory."""
    conditions = {
        "attr_native": (None, (None,), False, False),
        "attr_mask_current_w": (None, (None,), True, False),
        "attr_mask_historical": (None, (None,), False, True),
        "attr_mask_both": (None, (None,), True, True),
        "attr_header_only": (None, ("M G", "M X"), False, False),
        "attr_content_only": (GRAPH, ("M H",), False, False),
    }
    runs = {"attr_native": h, **attribution}
    if set(runs) != set(conditions) or not _digest(h.get("adapter_sha256")):
        return None
    for name, (content, headers, current, historical) in conditions.items():
        cell = runs[name]
        if (_actor_identity(cell) != _actor_identity(h) or cell.get("screen_16") is not False
                or cell.get("memory_override") != content or cell.get("memory_header_override") not in headers
                or cell.get("mask_current_witnesses") is not current
                or cell.get("mask_historical_scope") is not historical
                or cell.get("world_ids") != h.get("world_ids")
                or any(cell.get("telemetry", {}).get(k) != 0 for k in _ERRORS)):
            return None
    return runs


def _checkpoint_identity(cell):
    return dict({k: cell.get(k) if _digest(cell.get(k)) else None for k in _CHECKPOINT_HASHES},
                repair_mode=cell.get("repair_mode") if cell.get("repair_mode") in REPAIR_MODES else None,
                step=cell.get("step") if cell.get("step") in (0, 8, 16) else None)


def certify_train_diag_stage(stage, cells, *, attribution=None, allow_synthetic=False, b0_report=None, out_dir=None):
    """Score one common repair mode on the exact frozen screen or full block 8."""
    attribution = attribution or {}
    _require_diag((*cells.values(), *attribution.values()))
    if type(allow_synthetic) is not bool:
        raise ValueError("allow_synthetic must be a boolean")
    if stage not in DIAG_STAGES:
        raise ValueError("Expected stage1, stage2 or stage3")
    if attribution and stage != "stage3":
        raise ValueError("Attribution cells belong to Stage 3")
    screen = stage == "stage1"
    expected = (HEGEL, R1) if screen else NEURAL_ARMS
    h = cells.get(HEGEL, {})
    profile, mode = h.get("qualification_profile"), h.get("repair_mode")
    sft_target = h.get("sft_target_updates")
    synthetic = allow_synthetic or any(not _model_backed(c) for c in cells.values())
    qualified = _b0_ok(b0_report, allow_synthetic=allow_synthetic)
    limit = h.get("max_new_tokens")
    matched = (set(cells) == set(expected) and mode in REPAIR_MODES and profile in tuple(PROFILE_STEPS)
               and (synthetic or qualified)
               and all(c.get("sft_target_updates") == sft_target for c in cells.values())
               and all(_tokens_match(c, limit) for c in cells.values())
               and all(_model_backed(c) == _model_backed(h) for c in cells.values()))
    arms = {}
    for arm in expected:
        if matched and _diag_checkpoint_ok(cells[arm], arm, stage, profile, mode,
                                           b0=None if synthetic else b0_report):
            arms[arm] = _diag_metrics(stage, arm, cells[arm])
        else:
            arms[arm] = dict(complete=False, passed=False)
    report = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, split=DIAG, stage=stage,
                  block=TRAIN_DIAG_BLOCK, worlds=16 if screen else 64, arms=arms,
                  sft_target_updates=sft_target if sft_target in _SFT_TARGETS else None,
                  repair_mode=mode if mode in REPAIR_MODES else None,
                  qualification_profile=profile if profile in tuple(PROFILE_STEPS) else None,
                  max_new_tokens=limit if _tokens_match(h, limit) else None,
                  checkpoints={a: _checkpoint_identity(cells[a]) for a in expected if a in cells},
                  b0_verified=qualified, synthetic_mode=synthetic, passed=all(m["passed"] for m in arms.values()))
    if stage == "stage3":
        runs = _stage3_matrix(h, attribution) if arms[HEGEL]["complete"] else None
        try:
            summary = summarize_attribution_diagnostics(runs) if runs else None
        except (KeyError, TypeError, ValueError):
            summary = None
        verified = _stage3_attribution_complete(summary)
        if summary is not None:
            summary["passed"] = verified
        report.update(attribution=summary, attribution_verified=verified)
        report["passed"] &= report["attribution_verified"]
    report["official_authorization_eligible"] = report["passed"] and not synthetic
    report["verdict"] = ("SYNTHETIC_PASS" if synthetic else "PASS") if report["passed"] else "FAIL"
    if screen:
        report.update(screen_indices=list(FROZEN_TRAIN_DIAG_SCREEN_INDICES), baseline_task_b=SCREEN_BASELINE)
    if out_dir is not None:
        base = Path(out_dir) / f"train_diag_{stage}_report"
        _write_json(base.with_suffix(".json"), report, default=str if screen else float)
        lines = [f"# TRAIN_DIAG {stage} · {report['verdict']}", "",
                 f"{PROTOCOL} · {report['repair_mode']} · {report['worlds']} worlds · "
                 f"{'Synthetic test only' if synthetic else 'ModelBundle'}", "",
                 f"Official authorization eligible · {report['official_authorization_eligible']}", ""]
        if stage == "stage3":
            lines.extend([f"Matched attribution matrix verified · {report['attribution_verified']}", ""])
        if screen:
            lines.extend([f"Task B must exceed the matched always-submit mean of {float(SCREEN_BASELINE)}.", ""])
        lines.extend(["| Arm | Clean | Clean t=0 | Syntax | Exec valid | Task B | Failed checks |",
                      "|---|---:|---:|---:|---:|---:|---|"])
        for arm, m in arms.items():
            if not m["complete"]:
                lines.append(f"| {arm} | — | — | — | — | — | Incomplete or mismatched cell |")
                continue
            failed = ", ".join(k for k, ok in m["checks"].items() if not ok)
            lines.append(f"| {arm} | {m['clean_no_rejection_episodes']} | {m['t0_clean']} | "
                         f"{float(m['syntax_valid_rate']):.3%} | {float(m['exec_valid_rate']):.3%} | "
                         f"{float(m['mean_task_b']):.7f} | {failed or 'PASS'} |")
        base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def summarize_attribution_diagnostics(cells):
    """Compare matched TRAIN_DIAG runs, holding all but the named factor fixed.

    Keys of the input mapping are local labels only. Matrix keys encode visible
    current W and historical W/X, in that order. Deltas subtract the baseline
    from the intervention on exactly the same worlds.
    """
    runs = list(cells.values() if isinstance(cells, Mapping) else cells)
    _require_diag(runs)
    if not runs or not runs[0].get("world_ids"):
        raise ValueError("Expected paired TRAIN_DIAG cells")
    ids = set(runs[0]["world_ids"])
    headers = dict(zip(NEURAL_ARMS, ("M H", "M G", "M F", "M R")))
    groups, actors = defaultdict(dict), {}
    for cell in runs:
        arm, override = cell["arm"], cell.get("memory_override")
        identity = _actor_identity(cell)
        if ((arm, override) not in CELLS.values() or actors.setdefault(arm, identity) != identity
                or set(cell["world_ids"]) != ids
                or not _complete_cell(cell, (arm, override), cell["step"], split=DIAG,
                                      screen_16=cell.get("screen_16", False), attribution_ids=ids)):
            raise ValueError("Unpaired or invalid TRAIN_DIAG attribution cells")
        content = override or arm
        header = cell.get("memory_header_override") or headers[content]
        key = "".join("0" if cell.get(k) else "1" for k in ("mask_current_witnesses", "mask_historical_scope"))
        group = groups[arm, content, header]
        if key in group:
            raise ValueError("Duplicate attribution condition")
        rows, stats = cell["worlds"], cell["telemetry"]
        group[key] = dict(task_b=_mean(r["task_b"] for r in rows),
                          verified_reuse=_mean(e["reuse"] for r in rows for e in r["episodes"]),
                          clean_no_rejection_episodes=stats["clean_no_rejection_episodes"],
                          **{k: stats[k] for k in _REPAIRS})

    def delta(after, before):
        return {k: after[k] - before[k] for k in before}

    matrix, header_swap, content_swap = [], [], []
    for (arm, content, header), group in sorted(groups.items()):
        if len(group) > 1 or "11" not in group:
            changes = {k: delta(v, group["11"]) for k, v in group.items() if k != "11" and "11" in group}
            summary = dict(arm=arm, content=content, header=header, cells=group, deltas=changes)
            if len(group) == 4:
                # Difference in the effect of current W with versus without history.
                summary["interaction"] = delta(delta(group["11"], group["01"]), delta(group["10"], group["00"]))
            matrix.append(summary)
    for a, b in combinations(sorted(groups), 2):
        if a[0] != b[0] or (a[1] != b[1] and a[2] != b[2]):
            continue
        pairs = header_swap if a[1] == b[1] else content_swap
        if (a[1] == b[1] and b[2] == headers[b[1]]) or (a[1] != b[1] and b[1] == b[0]):
            a, b = b, a  # Use the native condition as baseline whenever present.
        for mask in sorted(groups[a].keys() & groups[b].keys()):
            before, after = groups[a][mask], groups[b][mask]
            pairs.append(dict(arm=a[0], visibility=mask, baseline=dict(content=a[1], header=a[2], **before),
                              intervention=dict(content=b[1], header=b[2], **after), delta=delta(after, before)))
    return dict(protocol=PROTOCOL, split=DIAG, worlds=len(ids), header_swap=header_swap,
                content_swap=content_swap, witness_matrix=matrix)


def select_stage1_repair_mode(affine_report, ast_report, *, out_dir=None) -> dict:
    """Choose one representation by the weaker arm, with exact, ordered tie-breaks."""
    reports = {"affine": affine_report, "ast": ast_report}
    modes, ranks = {}, {}
    counts = ("genuine_lifts", "genuine_post_commissioning_patches", "shifted_opportunities")
    for mode, report in reports.items():
        if (not isinstance(report, Mapping) or report.get("stage") != "stage1"
                or report.get("repair_mode") != mode):
            raise ValueError(f"Expected a Stage 1 {mode} report")
        _require_diag([report])
        screen = report.get("arms")
        if (report.get("worlds") != 16 or type(report.get("passed")) is not bool
                or not isinstance(screen, Mapping) or set(screen) != {HEGEL, R1}):
            raise ValueError(f"Expected a complete Stage 1 {mode} screen")
        passed = report["passed"]
        arms, rates, scores, costs = {}, [], [], []
        minimum_count = 1 if passed else 0
        for arm in (HEGEL, R1):
            metrics = screen[arm]
            if (not isinstance(metrics, Mapping) or metrics.get("complete") is not True
                    or metrics.get("worlds") != 16 or metrics.get("episodes") != 128
                    or type(metrics.get("passed")) is not bool):
                raise ValueError(f"Incomplete Stage 1 {mode} screen for {arm}")
            if passed and not metrics["passed"]:
                raise ValueError(f"Stage 1 {mode} PASS requires both arms to pass")
            # Recompute from the genuine counts and held-out observations. The
            # selection must survive a JSON round trip without rounding a tie.
            try:
                if any(type(metrics[k]) is not int or metrics[k] < minimum_count for k in counts):
                    raise ValueError("Invalid repair or opportunity count")
                held_out = _exact(metrics["shifted_held_out"])
                rate = _semantic_repair_rate(metrics)
                task_b, cost = _exact(metrics["mean_task_b"]), _exact(metrics["mean_cost"])
                if not 0 <= held_out <= 1 or cost < 0:
                    raise ValueError("Invalid held-out accuracy or cost")
            except (KeyError, ArithmeticError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid Stage 1 {mode} metrics for {arm}") from exc
            rates.append(rate)
            scores.append(task_b)
            costs.append(cost)
            arms[arm] = dict(passed=metrics.get("passed") is True, semantic_repair_success_rate=str(rate),
                             mean_task_b=str(task_b), mean_cost=str(cost), shifted_held_out=str(held_out),
                             **{k: metrics[k] for k in counts})
        modes[mode] = dict(passed=passed, arms=arms)
        if passed:
            ranks[mode] = min(rates), min(scores), _mean(scores), -_mean(costs), mode == "ast"
    if ranks:
        winner = max(ranks, key=ranks.get)
        report = reports[winner]
        official = (report.get("official_authorization_eligible") is True
                    and all(r.get("synthetic_mode") is False for r in reports.values()))
        checkpoints = {}
        for arm in (HEGEL, R1):
            digest = report.get("checkpoints", {}).get(arm, {}).get("adapter_sha256")
            if (official or digest is not None) and not _digest(digest):
                raise ValueError(f"Invalid Stage 1 {winner} adapter digest for {arm}")
            checkpoints[arm] = dict(adapter_sha256=digest)
        result = dict(selected_mode=winner, passed=True, modes=modes, checkpoints=checkpoints,
                      official_authorization_eligible=official)
    else:
        result = dict(selected_mode=None, passed=False, reason="Neither mode passed Stage 1")
    if out_dir is not None:
        _write_json(Path(out_dir) / "stage1_selection.json", result)
    return result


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


def _header_contrast(evidence, cells=None):
    """Admit only the fixed J_HH_norm, J_GG_norm pair. Scalar attestations have no weight."""
    if isinstance(evidence, Mapping):
        if set(evidence) == {HEGEL, GRAPH}:
            evidence = evidence[HEGEL], evidence[GRAPH]
        elif set(evidence) == {"J_HH_norm", "J_GG_norm"}:
            evidence = evidence["J_HH_norm"], evidence["J_GG_norm"]
    if cells is None or not isinstance(evidence, tuple) or len(evidence) != 2:
        return None
    for arm, cell in zip((HEGEL, GRAPH), evidence):
        native = cells[arm]
        if (not isinstance(cell, Mapping) or not isinstance(native, Mapping)
                or cell.get("split") != "dev" or cell.get("memory_header_override") != "M X"
                or cell.get("mask_current_witnesses") is not False or cell.get("mask_historical_scope") is not False
                or not _digest(cell.get("adapter_sha256")) or _actor_identity(cell) != _actor_identity(native)
                or not _tokens_match(cell, cells[HEGEL].get("max_new_tokens"))
                or not _complete_cell(cell, CELLS[arm], native["step"], attribution_ids=set(_bank("dev")))
                or any(cell["telemetry"][k] for k in _ERRORS)):
            return None
    return evidence


def _b4(design, cells, crossover, controls, header_controlled_cells=None):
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
    passed = (all(wins.values()) and noninferior and stationary_check["passed"]
              and control_wins["episode_reset"] and control_wins["blanket_invalidation"]
              and endpoints["scope_blind"]["verified"])
    header = dict(verified=False, preregistered=False, ci95_low=None)
    pair = _header_contrast(header_controlled_cells, cells)
    if pair is not None:
        hh_norm, gg_norm = pair
        header.update(verified=True, preregistered=True, memory_header_override="M X",
                      worlds=len(design.ids), draws=len(design.counts),
                      **design.estimate(hh_norm, gg_norm, "task_b"))
    full = passed and lcb > 0 and header["verified"] and header["ci95_low"] > 0
    legacy_full = lcb > 0 and (anti > 0 or crossover["delta_M"]["mean"] > 0 or crossover["delta_int"]["mean"] > 0)
    return dict(gate="B4_v2_BOUNDED_THESIS", passed=passed, b4_v2_passed=passed,
                b4_v1_passed=passed and control_wins["scope_blind"], header_controlled_contrast=header,
                contrasts=contrasts, block_gains=blocks, wins=wins, controls=control_wins,
                control_endpoints=endpoints, stationary=stationary_check,
                stationary_gain=stationary, anti_transfer_gain=anti, graph_noninferiority=noninferior,
                full_thesis_superiority=full, legacy_full_thesis_superiority=legacy_full)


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


def _provenance(cells):
    """Whitelist the manifest fields independently of whether certification passed."""
    h = cells.get(HEGEL, {})
    mode, profile, step = h.get("repair_mode"), h.get("qualification_profile"), h.get("step")
    manifest = {}
    for name, cell in cells.items():
        keys = (*_CHECKPOINT_HASHES, *_BANK_HASHES)
        manifest[name] = {k: cell[k] if _digest(cell.get(k)) else None for k in keys}
        manifest[name]["model_digests"] = (dict(LOCKED_G0_DIGESTS)
                                            if cell.get("model_digests") == LOCKED_G0_DIGESTS else None)
    return dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION,
                repair_mode=mode if mode in REPAIR_MODES else None, step=step if step in (8, 16) else None,
                qualification_profile=profile if profile in tuple(PROFILE_STEPS) else None,
                cells=manifest, checkpoints=manifest,
                split_access_ledger=dict(allowed_splits=["dev"],
                                         sealed_splits_untouched=["sealed_confirm", "locked_pilot", "d4"]))


def _diagnostics(cell):
    groups = defaultdict(list)
    for row in cell["worlds"]:
        groups[row["motif"]].append(row)
    return dict(cell["telemetry"], by_motif={k: _summary(v) for k, v in sorted(groups.items())})


_MASTERY_MINIMUM = {
    "task_b": F("6.40"), "clean": 475, "exec_valid": F(".95"), "t0_clean": 62,
    "solvable_held_out": F(".85"), "or_preserved": 10, "twin_pairs_correct": 6,
    "localized": 3, "global": 3, "verified_reuse": F(".20"),
}
_MASTERY_EXACT = dict(d3_solvable=2, d3_unidentifiable=2, protocol_errors=0, spurious_stationary_lifts=0)


def summarize_mastery_diagnostics(cell, *, out_dir=None):
    """Score a complete, native TRAIN_DIAG block without authorizing DEV."""
    _require_diag((cell,))
    arm = cell.get("arm")
    if arm not in NEURAL_ARMS or not _complete_cell(cell, CELLS[arm], cell.get("step"), split=DIAG):
        raise ValueError("Mastery requires a complete native 64-world TRAIN_DIAG cell")
    rows = cell["worlds"]
    b2, b3 = _block_metrics(rows)
    stats = _diagnostics(cell)
    n = stats["total_decisions"]
    values = dict(task_b=b2["mean_task_b"], clean=stats["clean_no_rejection_episodes"],
                  exec_valid=F(stats["exec_valid_decisions"], n) if n else F(),
                  t0_clean=stats["by_episode"]["0"]["clean_no_rejection_episodes"],
                  solvable_held_out=b2["solvable_held_out"], protocol_errors=sum(stats[k] for k in _ERRORS))
    values.update({k: b3[k] for k in (*_MASTERY_MINIMUM, *_MASTERY_EXACT) if k in b3})
    checks = {k: values[k] >= limit for k, limit in _MASTERY_MINIMUM.items()}
    checks.update({k: values[k] == target for k, target in _MASTERY_EXACT.items()})

    # Legacy histories lack attempts. Never infer perfect construction from
    # accepted writes alone. Recovery counts episodes, even after repeated L.
    actions = [e["telemetry"]["action_counts"] for r in rows for e in r["episodes"]]
    recorded = all("attempted_lifts" in a for a in actions)
    lifts = {k: stats["action_counts"][k] if recorded else None for k in _LIFT_COUNTS}
    attempted = lifts["attempted_lifts"]
    rejected_episodes = sum(a["rejected_lifts"] > 0 for a in actions) if recorded else None
    report = dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, split=DIAG, block=TRAIN_DIAG_BLOCK,
                  arm=arm, worlds=len(rows), episodes=len(actions), sft_updates=cell.get("sft_updates"),
                  sft_target_updates=cell.get("sft_target_updates"), checkpoint=_checkpoint_identity(cell),
                  diagnostic_proof=_diagnostic_only(cell), synthetic_mode=not _model_backed(cell),
                  official_authorization_eligible=False, passed=all(checks.values()), checks=checks,
                  **values, B2=b2, B3=b3, telemetry=stats, accepted_lifts=stats["accepted_lifts"], **lifts,
                  p_construct=F(stats["accepted_lifts"], attempted) if attempted else None,
                  rejected_lift_episodes=rejected_episodes,
                  p_recover=F(lifts["recovered_after_rejected_lift"], rejected_episodes) if rejected_episodes else None)
    if out_dir is not None:
        base = Path(out_dir) / "mastery_report"
        _write_json(base.with_suffix(".json"), report, default=float)
        base.with_suffix(".md").write_text(_mastery_markdown(report), encoding="utf-8")
    return report


def _mastery_markdown(report):
    def display(value):
        if value is None:
            return "unavailable"
        return f"{float(value):.6f}" if isinstance(value, F) else str(value)

    lines = [f"# TRAIN_DIAG mastery · {'PASS' if report['passed'] else 'FAIL'}", "",
             f"{report['arm']} · 64 worlds · SFT updates {display(report['sft_updates'])} / "
             f"{display(report['sft_target_updates'])} · "
             f"{'Synthetic test' if report['synthetic_mode'] else 'ModelBundle'} · No DEV authorization", "",
             "| Criterion | Observed | Required | Result |", "|---|---:|---:|---|"]
    for op, limits in (("≥", _MASTERY_MINIMUM), ("=", _MASTERY_EXACT)):
        for key, limit in limits.items():
            status = "PASS" if report["checks"][key] else "FAIL"
            lines.append(f"| {key} | {display(report[key])} | {op} {float(limit):g} | {status} |")
    lift_keys = ("accepted_lifts", *_LIFT_COUNTS, "rejected_lift_episodes", "p_construct", "p_recover")
    lifts = {k: report[k] for k in lift_keys}
    for name, metrics in (("Lift construction and recovery", lifts), ("B2", report["B2"]), ("B3", report["B3"])):
        lines.extend(["", f"## {name}", "", "| Metric | Value |", "|---|---:|"])
        for key, value in metrics.items():
            if isinstance(value, Mapping):
                value = ", ".join(f"{k} = {v}" for k, v in sorted(value.items()))
            lines.append(f"| {key} | {display(value)} |")
    lines.extend(_diagnostic_markdown({report["arm"]: report["telemetry"]}))
    return "\n".join(lines) + "\n"


def certify_phase_b_dev(cells, *, teacher_audits=None, audit=None, b0_report=None, controls=None,
                        step_0=None, stage3_report=None,
                        header_controlled_cells: tuple[Mapping, Mapping] | Mapping | None = None,
                        header_controlled_contrast=None, allow_synthetic=False, out_dir=None):
    """Certify four native cells and J_HG/J_GH on canonical DEV-128, always at 10,000 draws.

    Official runs require TRAIN headers, B0 and Stage 3 evidence, three controls,
    and Hegel and Graph step_0 histories. Only the separate normalized-header
    pair can upgrade the bounded verdict. Synthetic tests cannot authorize DEV.
    """
    controls, step_0, audit = controls or {}, step_0 or {}, audit or {}
    if type(allow_synthetic) is not bool:
        raise ValueError("allow_synthetic must be a boolean")
    # Compatibility with the old keyword never permits caller-provided intervals.
    if header_controlled_cells is None:
        header_controlled_cells = header_controlled_contrast
    headers = (header_controlled_cells.values() if isinstance(header_controlled_cells, Mapping)
               else header_controlled_cells if isinstance(header_controlled_cells, tuple) else ())
    all_cells = (*cells.values(), *controls.values(), *step_0.values())
    if any(map(_diagnostic_only, (*all_cells, *headers))):
        raise SplitCustodyError("Diagnostic proof checkpoints cannot certify DEV")
    if any(c.get("memory_header_override") is not None or c.get("mask_current_witnesses")
           or c.get("mask_historical_scope") for c in all_cells):
        raise SplitCustodyError("Attribution overrides are forbidden in official DEV certification")
    for cell in all_cells:
        if _split(cell.get("split")) != "dev":
            raise SplitCustodyError("TRAIN diagnostics cannot certify DEV")
    if out_dir is not None and (Path(out_dir) / "g2a_neural_dev_report.json").exists():
        raise FileExistsError("DEV report already exists. Use a fresh output directory.")
    if set(cells) - CELLS.keys() or set(step_0) - {HEGEL, GRAPH} or set(controls) - set(CONTROLS):
        raise ValueError("Unexpected evaluation cell or diagnostic")
    step = cells.get(HEGEL, {}).get("step")
    mode = cells.get(HEGEL, {}).get("repair_mode")
    limit = cells.get(HEGEL, {}).get("max_new_tokens")
    complete = (step in (8, 16)
                and (allow_synthetic or set(step_0) == {HEGEL, GRAPH})
                and (allow_synthetic or (isinstance(b0_report, Mapping) and _tokens_match(b0_report, limit)))
                and all(_tokens_match(c, limit) for c in (*cells.values(), *step_0.values()))
                and all(c.get("repair_mode") == mode for c in (*cells.values(), *step_0.values()))
                and all(name in cells and _complete_cell(cells[name], expected, step)
                        and cells[name].get("adapter_sha256") == cells[expected[0]].get("adapter_sha256")
                        for name, expected in CELLS.items())
                and all(_complete_cell(c, CELLS[name], 0) for name, c in step_0.items()))
    hegel_digest = cells.get(HEGEL, {}).get("adapter_sha256")
    verified = {name: c for name, c in controls.items()
                if _digest(hegel_digest) and c.get("adapter_sha256") == hegel_digest
                and c.get("repair_mode") == mode
                and _complete_cell(c, CELLS[HEGEL], step, control_mode=name)}
    paired = {**cells, **verified, **{f"{k}_step_0": c for k, c in step_0.items()}}
    if teacher_audits is None:
        teacher_audits = audit.get("datasets", {}) if allow_synthetic else {}
    b1 = _b1(paired, teacher_audits, audit, complete, b0_report=b0_report, submitted_controls=controls,
             allow_synthetic=allow_synthetic, stage3_report=stage3_report)
    verified = {name: c for name, c in verified.items()
                if b1["token_budget_verified"][name] and (allow_synthetic or b1["checkpoints"][name])
                and not any(c["telemetry"][k] for k in _ERRORS)}
    gates = dict(B1=b1["passed"], B2=False, B3=False, B4=False)
    source = "model_bundle" if cells and all(map(_model_backed, all_cells)) else "injected"
    provenance = _provenance({**paired, **controls})
    report = dict(protocol=PROTOCOL, split="dev", generator=source, B1=b1, gates=gates,
                  development_iteration_label="iterative_development_certification_run2",
                  provenance=provenance, repair_mode=provenance["repair_mode"],
                  synthetic_mode=allow_synthetic, official_certification_eligible=not allow_synthetic and gates["B1"],
                  telemetry={name: _diagnostics(c) for name, c in paired.items()} if complete else {})
    full = legacy_full = legacy_passed = False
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
        b4 = _b4(design, cells, cross, verified, header_controlled_cells)
        full = b4["full_thesis_superiority"]
        legacy_full = b4["legacy_full_thesis_superiority"]
        legacy_passed = b4["b4_v1_passed"]
        report.update(B2=b2, B3=b3, B4=b4, crossover=cross, step=step,
                      internalization={k: _internalization(design, c, cells[k]) for k, c in step_0.items()},
                      estimates={name: {k: design.estimate(c, metric=k)
                                        for k in ("task_b", "task_a", OR, "anti_transfer")}
                                 for name, c in cells.items()})
        gates.update(B2=all(m["passed"] for m in b2.values()),
                     B3=all(m["passed"] for m in b3.values()), B4=b4["passed"])

    def verdict(checks, superior):
        prefix = "SYNTHETIC_" if allow_synthetic and all(checks.values()) else ""
        return prefix + _verdict(checks, superior)

    report["verdict"] = report["B4_v2_verdict"] = verdict(gates, full)
    report["legacy_B4_v1_verdict"] = verdict(dict(gates, B4=legacy_passed), legacy_full)
    if out_dir is not None:
        write_dev_report(report, out_dir)
    return report


def _interval_text(interval):
    mean, low, high = (float(interval[k]) for k in ("mean", "ci95_low", "ci95_high"))
    return f"{mean:.5f} [{low:.5f}, {high:.5f}]"


def _manifest_markdown(report):
    p = report["provenance"]
    ledger = p["split_access_ledger"]
    lines = ["## Provenance", "", f"`{report['development_iteration_label']}`", "",
             f"Protocol `{p['protocol']}` · Renderer `{p['renderer_version']}` · "
             f"Repair mode `{p['repair_mode']}` · Step {p['step']} · Profile `{p['qualification_profile']}`", "",
             f"Allowed splits · {', '.join(ledger['allowed_splits'])}  ",
             f"Sealed splits untouched · {', '.join(ledger['sealed_splits_untouched'])}", "",
             "| Cell | SHA-256 field | Digest |", "|---|---|---|"]
    for name, record in sorted(p["cells"].items()):
        for k, value in record.items():
            if k != "model_digests":
                lines.append(f"| {name} | {k} | `{value or 'unverified'}` |")
    locked = sorted(name for name, c in p["cells"].items() if c["model_digests"])
    if locked:
        lines.extend(["", "Locked model digests apply to " + ", ".join(locked) + ".", ""])
        lines.extend(f"- {k} · `{v}`" for k, v in LOCKED_G0_DIGESTS.items())
    return [*lines, ""]


def _diagnostic_markdown(telemetry):
    def histogram(counts):
        return ", ".join(f"{k} × {n}" for k, n in sorted(counts.items())) or "None"

    lines = ["", "## Terminal outcomes and accepted repairs", "",
             "| Cell | Clean | Recovered | Forced abstention | Lifts | Patches | Later patches | Rebinds | "
             "Genuine lifts | Genuine later patches | Selective rebinds |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, stats in sorted(telemetry.items()):
        values = " | ".join(str(stats[k]) for k in (*_TERMINALS[1:], *_REPAIRS))
        lines.append(f"| {name} | {values} |")
    lines.extend(["", "| Cell | First errors | Terminal forcing reasons |", "|---|---|---|"])
    for name, stats in sorted(telemetry.items()):
        lines.append(f"| {name} | {histogram(stats['first_error_counts'])} | "
                     f"{histogram(stats['terminal_forcing_reasons'])} |")
    for key, label, unit in (("by_motif", "Motif", "world"), ("by_episode", "Episode index t", "episode")):
        lines.extend(["", f"## {label} outcomes", "",
                      f"| Cell | {label} | Valid terminals | Valid rate | Mean Task B per {unit} |",
                      "|---|---|---:|---:|---:|"])
        for name, stats in sorted(telemetry.items()):
            for group, s in sorted(stats[key].items()):
                lines.append(f"| {name} | {group} | {s['valid_terminal_episodes']}/{s['episodes']} | "
                             f"{float(s['valid_terminal_rate']):.2%} | {float(s['mean_task_b']):.6f} |")
    return lines


def _markdown(report):
    b1 = report["B1"]
    source = ("Injected generator" if report["generator"] == "injected" else "ModelBundle")
    if report["synthetic_mode"]:
        source += " · Synthetic test only"
    lines = [
        "# G2a Phase B neural DEV evaluation", "", f"{source} · **{report['verdict']}**", "",
        f"B4_v2_BOUNDED_THESIS · {report['B4_v2_verdict']}  ",
        f"Legacy B4_v1 · {report['legacy_B4_v1_verdict']}", "",
        f"Official certification eligible · {report['official_certification_eligible']}", "",
        " · ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in report["gates"].items()), "",
        *_manifest_markdown(report),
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
        if not b1["stage3_verified"]:
            failures.append("Stage 3 authorization missing or mismatched")
        failures.extend(f"Unverified checkpoint {name}" for name, ok in sorted(b1["checkpoints"].items())
                        if not ok)
    lines.extend(["", " · ".join(failures) or "All reported protocol error counts were zero.", ""])
    if not b1["complete"]:
        lines.append("Required DEV histories or decoding budgets were incomplete or mismatched. B2–B4 were skipped.")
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
    header = b4["header_controlled_contrast"]
    bound = f"{float(header['ci95_low']):.6f}" if header["verified"] else "Missing or unverified"
    lines.extend(["## B4 · Architectural discrimination", "",
                  f"B4_v2_BOUNDED_THESIS · {'PASS' if b4['passed'] else 'FAIL'} · "
                  f"B4_v1 · {'PASS' if b4['b4_v1_passed'] else 'FAIL'}", "",
                  "Both rules require verified scope_blind results. Only B4_v1 requires a win.", "",
                  f"Preregistered header-controlled contrast, pooled 95% lower bound · {bound}", "",
                  "Each interval uses 10,000 paired bootstrap draws with seed 0 over 128 worlds "
                  "and 108 parents. Sampling preserves block, motif, second-shock status and parent size. "
                  "Task B is cumulative per world. Gates use unrounded values.", "",
                  "| Hegel gain over | Block 0 | Block 1 | Pooled Task B [95% CI] |",
                  "|---|---:|---:|---:|"])
    for name, contrast in b4["contrasts"].items():
        x, y = b4["block_gains"][name]
        lines.append(f"| {name} | {float(x):.5f} | {float(y):.5f} | {_interval_text(contrast['task_b'])} |")
    lines.extend(["", "| Hegel gain over | Endpoint | Worlds | Mean [95% CI] | Win |",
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
    lines.extend(_diagnostic_markdown(report["telemetry"]))
    return "\n".join(lines) + "\n"


def write_dev_report(report, out_dir):
    """Write aggregates only. Prompts, world IDs, local paths and generations stay out."""
    base = Path(out_dir) / "g2a_neural_dev_report"
    _write_json(base.with_suffix(".json"), report, default=float, exclusive=True)
    base.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")


def _load_bundle(args):
    from .neural_train import DEFAULT_MODEL, load_g2a_adapter, load_model

    bundle = load_model(args.model or DEFAULT_MODEL, precision="fp16", expected_digests=LOCKED_G0_DIGESTS)
    # The Wave 2A loader checks the step_0 sibling for RLOO only and stamps
    # the verified hash. The mid-SFT screen must keep its own actor identity.
    stamp = load_g2a_adapter(bundle, args.checkpoint, arm=args.arm, mode="inference")
    return bundle, stamp


def _teacher_headers(path, repair_mode=None):
    if not path.is_dir():
        return _read_json(path)
    headers = {}
    for arm in NEURAL_ARMS:
        file = path / f"g2a_train_{arm}.json"
        if repair_mode in REPAIR_MODES:
            qualified = path / f"g2a_train_{arm}_{repair_mode}.json"
            if qualified.is_file():
                file = qualified
        with file.open(encoding="utf-8") as stream:
            headers[arm] = json.loads(stream.readline())
    return headers


def _certify_cli(args):
    cells, sft = {}, {}
    split = DIAG if args.certify_diag else "dev"

    def read(path):
        return (merge_eval_shards(path, expected_split=split) if path.is_dir()
                else load_eval_cell(path, expected_split=split))

    def named(items):
        result = {}
        for name, path in items:
            if name in result:
                raise ValueError("Duplicate diagnostic cell")
            result[name] = read(Path(path))
        return result

    for path in args.cells:
        cell = read(path)
        pair = cell["arm"], cell["memory_override"]
        name = next((k for k, v in CELLS.items() if v == pair), None)
        target = sft if not args.certify_diag and cell["step"] == 0 else cells
        if not name or name in target:
            raise ValueError("Invalid or duplicate evaluation cell")
        target[name] = cell
    b0 = _read_json(args.b0_report) if args.b0_report else {}
    if args.certify_diag:
        report = certify_train_diag_stage(args.certify_diag, cells, attribution=named(args.attribution),
                                          allow_synthetic=args.allow_synthetic, b0_report=b0, out_dir=args.out_dir)
        print(args.certify_diag, report["verdict"])
        return 0 if report["official_authorization_eligible"] or (args.allow_synthetic and report["passed"]) else 1
    pair = None
    if args.header_controlled_contrast:
        path = args.header_controlled_contrast
        evidence = _read_json(path)
        if isinstance(evidence, Mapping) and set(evidence) in ({HEGEL, GRAPH}, {"J_HH_norm", "J_GG_norm"}):
            pair = {k: read(path.parent / v) if isinstance(v, str) else _restore_cell(v, "dev")
                    for k, v in evidence.items()}
    report = certify_phase_b_dev(cells, teacher_audits=_teacher_headers(args.teacher_audits, b0.get("repair_mode"))
                                  if args.teacher_audits else None,
                                  b0_report=b0,
                                  stage3_report=_read_json(args.stage3_report) if args.stage3_report else None,
                                  header_controlled_cells=pair, allow_synthetic=args.allow_synthetic,
                                  audit=_read_json(args.audit) if args.audit else None,
                                  controls=named(args.control), step_0=sft, out_dir=args.out_dir)
    print(report["verdict"])
    return 0 if all(report["gates"].values()) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=NEURAL_ARMS)
    mode.add_argument("--merge", type=Path, metavar="SHARD_DIR")
    mode.add_argument("--certify", action="store_true")
    mode.add_argument("--certify-diag", choices=DIAG_STAGES)
    mode.add_argument("--mastery-report", type=Path, metavar="EVAL_DIR",
                      help="Summarize one full TRAIN_DIAG evaluation or shard directory")
    mode.add_argument("--select-stage1", nargs=2, type=Path, metavar=("AFFINE_REPORT", "AST_REPORT"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split")
    parser.add_argument("--block", type=int)
    parser.add_argument("--screen-16", action="store_true")
    parser.add_argument("--memory-override", choices=(HEGEL, GRAPH))
    parser.add_argument("--memory-header-override")
    parser.add_argument("--mask-current-witnesses", action="store_true")
    parser.add_argument("--mask-historical-scope", action="store_true")
    parser.add_argument("--control-mode", choices=CONTROLS)
    parser.add_argument("--model")
    parser.add_argument("--checkpoint", "--adapter", dest="checkpoint", type=Path)
    parser.add_argument("--step", type=int, help="Check the update count inferred from the adapter")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_ROLLOUT_MAX_NEW_TOKENS)
    parser.add_argument("--world-rank", type=int, default=int(os.environ.get("RANK", 0)))
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", 1)))
    parser.add_argument("--cells", nargs="+", type=Path, default=[],
                        help="Evaluation JSON files or shard directories for the requested gate")
    parser.add_argument("--header-controlled-contrast", type=Path,
                        help="JSON mapping hegel_o2o and graph_cache to normalized DEV cells or their paths")
    parser.add_argument("--header-controlled", action="store_true",
                        help="Evaluate one native DEV cell for the separate normalized M X header pair")
    parser.add_argument("--teacher-audits", type=Path, help="TRAIN bank directory or JSON map of dataset headers")
    parser.add_argument("--b0-report", type=Path, help="Passing production B0 canary report")
    parser.add_argument("--prior-gpu-hours", type=float, default=0.0, help="Aggregate GPU-hours already spent")
    parser.add_argument("--stage3-report", type=Path, help="Official TRAIN_DIAG Stage 3 authorization for DEV")
    parser.add_argument("--allow-synthetic", action="store_true", help="Non-authorizing gate tests only")
    parser.add_argument("--audit", type=Path, help="JSON object of additional mismatch counters")
    parser.add_argument("--control", action="append", nargs=2, metavar=("NAME", "CELL_JSON"), default=[])
    parser.add_argument("--attribution", action="append", nargs=2, metavar=("NAME", "CELL_PATH"), default=[])
    args = parser.parse_args(argv)
    diagnostic = args.certify_diag or args.select_stage1 or args.mastery_report
    split = _split(args.split or (DIAG if diagnostic else "dev"), args.block)
    options = _attribution_options(args.memory_header_override, args.mask_current_witnesses,
                                   args.mask_historical_scope)
    if (args.screen_16 or any(options.values())) and (split != DIAG or args.arm is None):
        raise SplitCustodyError("Screens and attribution interventions require TRAIN_DIAG evaluation")
    if args.attribution and args.certify_diag != "stage3":
        raise SplitCustodyError("Attribution cells require TRAIN_DIAG Stage 3")
    if args.header_controlled and (not args.arm or split != "dev"):
        raise SplitCustodyError("The normalized header pair requires DEV evaluation")
    if args.allow_synthetic and not (args.certify or args.certify_diag):
        parser.error("--allow-synthetic is only for certification tests")
    if args.mastery_report:
        if split != DIAG:
            raise SplitCustodyError("Mastery reports require TRAIN_DIAG")
        path = args.mastery_report
        if path.is_dir() and (path / "eval_arm.json").is_file():
            path = path / "eval_arm.json"
        cell = (merge_eval_shards(path, expected_split=DIAG) if path.is_dir()
                else load_eval_cell(path, expected_split=DIAG))
        report = summarize_mastery_diagnostics(cell, out_dir=args.out_dir)
        print("TRAIN_DIAG mastery", "PASS" if report["passed"] else "FAIL")
        return 0 if report["passed"] else 1
    if args.select_stage1:
        if split != DIAG:
            raise SplitCustodyError("Stage 1 selection requires TRAIN_DIAG")
        result = select_stage1_repair_mode(*map(_read_json, args.select_stage1), out_dir=args.out_dir)
        print(result["selected_mode"] or result["reason"])
        return 0 if result["passed"] else 1
    if args.certify_diag:
        if split != DIAG or args.control or args.header_controlled_contrast:
            raise SplitCustodyError("Stage certification requires only TRAIN_DIAG cells")
        return _certify_cli(args)
    if args.certify:
        if split != "dev" or args.block is not None:
            raise SplitCustodyError("Certification requires both DEV blocks")
        return _certify_cli(args)
    if args.merge:
        merge_eval_shards(args.merge, out_dir=args.out_dir, expected_split=split if args.split else None)
        return 0
    if args.checkpoint is None:
        parser.error("--arm requires --checkpoint")
    if split == "dev" and not args.stage3_report:
        raise SplitCustodyError("DEV evaluation requires --stage3-report")
    stage3 = _read_json(args.stage3_report) if split == "dev" else None
    b0 = _read_json(args.b0_report) if args.b0_report else None
    bundle, stamp = _load_bundle(args)
    evaluate_arm_on_worlds(arm=args.arm, split=split, block=args.block, bundle=bundle,
                           stage3_report=stage3, b0_report=b0, prior_gpu_hours=args.prior_gpu_hours,
                           checkpoint_metadata=stamp, control_mode=args.control_mode,
                           header_controlled=args.header_controlled,
                           batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                           memory_override=args.memory_override, screen_16=args.screen_16, **options,
                           world_rank=args.world_rank, world_size=args.world_size, step=args.step,
                           out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
