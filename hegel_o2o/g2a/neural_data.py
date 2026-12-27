"""TRAIN-only teachers, replayable prefixes, offline datasets and shared B0 qualification."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from heapq import heapify, heapreplace
from itertools import chain, groupby, islice
from pathlib import Path
from random import Random
from sys import float_info

from hegel_o2o.manifest import SplitCustodyError

from .generator import generate_worlds
from .neural_protocol import (
    G2aNeuralSession, MAX_GEN_TOKENS, MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS, MAX_PROMPT_TOKENS,
    NEURAL_ARMS, PROTOCOL, RENDERER_VERSION, REPLAY_MAX_TOLERANCE, REPLAY_P95_TOLERANCE,
    _G2aSyntaxMask, _rejection_code, _replay_ok, render_prompt, token_count, tokenizer_provenance,
    validate_g2a_turn_tokens, visible_memory,
)
from .types import (
    ABSTAIN, H, INSPECT, LIFT, PATCH, PROBE, REBIND, VERIFY, Action, PersistentWorldSpec, Split,
)


TRAIN_BLOCKS = 8
TRAIN_DIAG_BLOCK = 8
FROZEN_TRAIN_DIAG_SCREEN_INDICES = (0, 7, 14, 18, 12, 24, 26, 27, 25, 40, 41, 56, 57, 58, 59, 60)
REPAIR_MODES = ("affine", "ast")
_PATCH, _LIFT = PATCH + VERIFY, LIFT + VERIFY


LOCKED_G0_DIGESTS = {
    "snapshot_sha256": "dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9",
    "tokenizer_sha256": "a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794",
    "chat_template_sha256": "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541",
}
GPU_HOUR_CAP = 48.0
FULL_16U_CONTINGENCY_FACTOR = 1.10
B0_CANARIES_BUDGET = 2
SFT_ROWS_BUDGET = 4 * 8192 + 2 * 4096  # Include both half-runs of the losing representation.
STAGE1_DIAG_EPISODES_BUDGET = 2 * 2 * 128
STAGE2_3_DIAG_EPISODES_BUDGET = 2 * 4 * 512
ATTRIBUTION_DIAG_EPISODES_BUDGET = 6 * 512
TOTAL_DIAG_EPISODES_BUDGET = (STAGE1_DIAG_EPISODES_BUDGET + STAGE2_3_DIAG_EPISODES_BUDGET
                              + ATTRIBUTION_DIAG_EPISODES_BUDGET)
DEV_EVAL_EPISODES_BUDGET = 11 * 1024
B0_REQUIRED_CHECKS = frozenset({
    "real_model", "teacher_inclusion", "full_datasets", "prompt_budget", "sibling_isolation",
    "budget_version_replay", "logprob_replay", "overflow_recovery", "checkpoint_parity",
    "nvml", "four_gpu_profile", "canary_workload", "rloo_throughput", "eval_throughput",
})


def _positive_finite(value):
    # JSON integers can exceed the range accepted by floating-point arithmetic.
    return type(value) in (int, float) and 0 < value <= float_info.max


def project_run2_gpu_hours(b0_elapsed_seconds, sft_rows_per_sec, rloo_eps_per_sec, eval_eps_per_sec,
                           *, prior_gpu_hours=0.0, sft_epochs: int = 1,
                           gpu_hour_cap: float = GPU_HOUR_CAP) -> dict:
    """Price both Run 2 schedules at aggregate four-GPU rates, including time already spent."""
    if not all(map(_positive_finite, (b0_elapsed_seconds, sft_rows_per_sec,
                                      rloo_eps_per_sec, eval_eps_per_sec))):
        raise ValueError("B0 elapsed time and throughput rates must be finite and positive")
    if type(prior_gpu_hours) not in (int, float) or not 0 <= prior_gpu_hours <= float_info.max:
        raise ValueError("Prior GPU-hours must be finite and nonnegative")
    if type(sft_epochs) is not int or sft_epochs not in (1, 2) or not _positive_finite(gpu_hour_cap):
        raise ValueError("Expected one or two SFT epochs and a finite positive GPU-hour cap")
    rows = SFT_ROWS_BUDGET * sft_epochs
    common_seconds = (B0_CANARIES_BUDGET * b0_elapsed_seconds + rows / sft_rows_per_sec
                      + (TOTAL_DIAG_EPISODES_BUDGET + DEV_EVAL_EPISODES_BUDGET) / eval_eps_per_sec)

    def hours(updates):
        # Four arms, each sampling four siblings of one full world and three single episodes.
        rloo_seconds = 4 * updates * 44 / rloo_eps_per_sec
        projected = prior_gpu_hours + 4 * (common_seconds + rloo_seconds) / 3600
        if not _positive_finite(projected):
            raise ValueError("Non-finite Run 2 projection")
        return projected

    # Preserve the original projection schema for existing one-epoch B0 reports.
    version = {} if (sft_epochs, gpu_hour_cap) == (1, GPU_HOUR_CAP) else dict(
        sft_epochs=sft_epochs, sft_target_updates=256 * sft_epochs)
    return dict(**version, gpu_hour_cap=gpu_hour_cap, b0_canaries_budget=B0_CANARIES_BUDGET,
                sft_rows_budget=rows, diag_episodes_budget=TOTAL_DIAG_EPISODES_BUDGET,
                attribution_episodes_budget=ATTRIBUTION_DIAG_EPISODES_BUDGET,
                eval_episodes_budget=DEV_EVAL_EPISODES_BUDGET, prior_gpu_hours=prior_gpu_hours,
                projected_gpu_hours_full_16u=hours(16), projected_gpu_hours_scaled_8u=hours(8))


def _b0_budget_ok(report):
    epochs = report.get("sft_epochs", 1)
    cap = report.get("gpu_hour_cap") if "sft_epochs" in report else GPU_HOUR_CAP
    if (type(epochs) is not int or epochs not in (1, 2)
            or type(report.get("sft_target_updates", 256)) is not int
            or report.get("sft_target_updates", 256) != 256 * epochs):
        return False
    try:
        expected = project_run2_gpu_hours(
            report.get("b0_projection_elapsed_seconds", report.get("elapsed_seconds")),
            report.get("sft_rows_per_sec"), report.get("sampled_episodes_per_sec"),
            report.get("eval_episodes_per_sec"), prior_gpu_hours=report.get("prior_gpu_hours"),
            sft_epochs=epochs, gpu_hour_cap=cap)
    except (ValueError, OverflowError):
        return False
    for key, value in expected.items():
        recorded = report.get(key)
        if key.startswith("projected_gpu_hours_"):
            if (not _positive_finite(recorded)
                    or not math.isclose(recorded, value, rel_tol=0, abs_tol=1e-6)):
                return False
        elif recorded != value or (type(value) is int and type(recorded) is not int):
            return False
    # Rounding tolerance must never move either side of the comparison under the cap.
    full = report["qualification_profile"] == "full_16u"
    if full and (report["sampled_episodes_per_sec"] < .261 or report["eval_episodes_per_sec"] < .569):
        return False
    key = "projected_gpu_hours_" + report["qualification_profile"]
    factor = FULL_16U_CONTINGENCY_FACTOR if full else 1
    return max(expected[key], report[key]) * factor <= cap


def _b0_banks_ok(report):
    banks = report.get("datasets")
    hashes = ("dataset_sha256", "preference_sha256")
    if (not isinstance(banks, Mapping) or set(banks) != set(NEURAL_ARMS)
            or any(not isinstance(report.get(k), Mapping) or report[k].keys() != banks.keys()
                   for k in hashes)):
        return False
    counts = dict(sft_rows=8192, pref_pairs=128, teacher_actions=8448, syntax_accepted=8448,
                  teacher_rejected=0, teacher_exclusions=0, teacher_truncations=0, truncations=0,
                  prompt_overflows=0, prefix_conflicts=0)
    for arm, bank in banks.items():
        if (not isinstance(bank, Mapping) or bank.get("repair_mode") != report["repair_mode"]
                or bank.get("protocol") != PROTOCOL
                or bank.get("renderer_version") != RENDERER_VERSION
                or type(bank.get("max_prompt_tokens")) is not int
                or not 0 < bank["max_prompt_tokens"] <= MAX_PROMPT_TOKENS
                or any(type(bank.get(k)) is not int or bank[k] != n for k, n in counts.items())
                or bank.get("illegal_actions", 0) != 0 or "error" in bank):
            return False
        for key in hashes:
            digest = bank.get(key)
            if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
                    or report[key][arm] != digest):
                return False
    return True


def validate_b0_report(report, *, allow_synthetic=False) -> bool:
    """Validate a completed B0 report. Synthetic fixtures must meet the same evidence checks."""
    if (not isinstance(report, Mapping) or "error" in report or report.get("B0_CANARY_PASS") is not True
            or (report.get("synthetic", False) and not allow_synthetic)
            or report.get("protocol") != PROTOCOL or report.get("renderer_version") != RENDERER_VERSION
            or report.get("repair_mode") not in REPAIR_MODES
            or report.get("qualification_profile") not in ("full_16u", "scaled_8u")
            or report.get("model_digests") != LOCKED_G0_DIGESTS or report.get("digests") != LOCKED_G0_DIGESTS):
        return False
    checks = report.get("checks")
    exempt = ("rloo_throughput", "eval_throughput") if report["qualification_profile"] == "scaled_8u" else ()
    if (not isinstance(checks, Mapping) or not B0_REQUIRED_CHECKS.issubset(checks)
            or any(type(v) is not bool or (not v and k not in exempt) for k, v in checks.items())):
        return False
    peak, peaks = report.get("nvml_peak_gib"), report.get("nvml_peak_gib_by_rank")
    uuids = report.get("gpu_uuids")
    if (type(report.get("world_size")) is not int or report["world_size"] != 4
            or report.get("precision") not in ("torch.float16", "fp16")
            or not _positive_finite(peak) or peak > 9.50
            or not isinstance(peaks, (list, tuple)) or len(peaks) != 4
            or any(not _positive_finite(p) or p > peak for p in peaks)
            or not isinstance(uuids, (list, tuple)) or len(uuids) != 4
            or len({u.strip() for u in uuids if isinstance(u, str) and u.strip()}) != 4):
        return False
    counters = ("sibling_leaks", "budget_version_mismatches", "rollout_prompt_overflows")
    if (type(report.get("max_new_tokens")) is not int or not 1 <= report["max_new_tokens"] <= MAX_GEN_TOKENS
            or any(type(report.get(k)) is not int or report[k] != 0 for k in counters)
            or any(report.get(k, 0) != 0 for k in ("prompt_overflows", "teacher_rejected", "teacher_truncations"))
            or not _replay_ok(report) or report.get("replay_tolerance") != REPLAY_MAX_TOLERANCE
            or report.get("replay_p95_tolerance") != REPLAY_P95_TOLERANCE):
        return False
    return _b0_budget_ok(report) and _b0_banks_ok(report)


def b0_qualification_profile(report) -> str:
    """Return only the profile certified by a complete, independently validated report."""
    return report["qualification_profile"] if validate_b0_report(report) else "failed"


def _check_mode(repair_mode):
    if repair_mode not in REPAIR_MODES:
        raise ValueError(f"Invalid repair_mode {repair_mode!r}")
    return repair_mode


def _require_train(world):
    # Block 8 shares the TRAIN enum but is held out for diagnostics.
    if world.split is not Split.TRAIN or world.world_id not in _train_coverage(TRAIN_BLOCKS)[0]:
        raise SplitCustodyError("Offline supervision is restricted to canonical TRAIN blocks 0..7")


def _train_population(blocks):
    worlds = generate_worlds(Split.TRAIN, 64 * blocks)
    if any(w.split is not Split.TRAIN for w in worlds):
        raise SplitCustodyError("Expected TRAIN worlds")
    return worlds


def train_worlds(train_blocks=TRAIN_BLOCKS):
    if type(train_blocks) is not int or not 1 <= train_blocks <= TRAIN_BLOCKS:
        raise ValueError("Expected between one and eight TRAIN blocks")
    return _train_population(train_blocks)


def _world_ids_sha256(ids):
    """Canonical TRAIN coverage is sorted world IDs separated by a single LF."""
    return sha256("\n".join(sorted(ids)).encode()).hexdigest()


@lru_cache(maxsize=TRAIN_BLOCKS)
def _train_coverage(blocks):
    worlds = _train_population(blocks)
    return frozenset(w.world_id for w in worlds), len({w.cluster_id for w in worlds})


def train_diag_worlds():
    return _train_population(TRAIN_DIAG_BLOCK + 1)[-64:]


def train_diag_screen_worlds():
    worlds = train_diag_worlds()
    return tuple(worlds[i] for i in FROZEN_TRAIN_DIAG_SCREEN_INDICES)


def _wire(*args):
    return json.dumps(args, separators=(",", ":"))


def _id(key):
    return int(key[1:])


@dataclass(frozen=True)
class _Decision:
    text: str
    category: str
    preference: str = ""
    rejected: str = ""
    prefix: str = ""
    extra_preferences: tuple[tuple[str, str], ...] = ()


_SUBMIT = _Decision(_wire("S"), "terminal")


class ArmTeacher:
    """Stateless policy. A new decision receives only native memory and public inputs."""

    def __init__(self, arm, repair_mode: str = "affine"):
        if arm not in NEURAL_ARMS:
            raise ValueError(f"Unknown neural arm {arm}")
        self.arm = arm
        self.repair_mode = _check_mode(repair_mode)

    def _decision_and_view(self, session, *, memory_override=None):
        if session.arm != self.arm:
            raise ValueError("Teacher and memory arm differ")
        view = visible_memory(session, memory_override=memory_override)
        decision = _Policy(session.ep, view, session.reply.spendable, view.receipts,
                           self.arm, self.repair_mode).decide()
        return decision, view

    def decide(self, session):
        return self._decision_and_view(session)[0]

    def __call__(self, session):
        return self.decide(session).text


class _Policy:
    """Recompute the next decision from visible evidence, including partially traced paths."""

    def __init__(self, ep, memory, spendable, receipts, arm, repair_mode):
        self.ep, self.m, self.free = ep, memory, spendable
        self.receipts, self.arm = receipts, arm
        self.repair_mode = repair_mode
        self.indexed = arm in ("graph_cache", "hegel_o2o")
        self.x = ep.query
        self.nodes = {n.node_id: n for n in ep.nodes}
        self.sensors = sorted(p.node_id for p in ep.probes if not p.aggregate and p.query == self.x)
        self.demand = sorted(ep.obligations, key=lambda o: -o.weight)
        self.twin = len(self.sensors) == 2 and len(self.demand) == 2

    def _observe(self, key, q, category="evidence", prefix=""):
        return _Decision(_wire("O", _id(key), str(q)), category, prefix=prefix)

    def _lift(self, k, y, b, x, *, origin=None):
        """Interpolate from the public points (0, b), (x, y) or (ell, z), (2*ell, y)."""
        if self.repair_mode == "ast":
            slope = ["/", ["-", str(y), str(b)], str(x)]
            if origin is None:
                expr = ["+", ["*", slope, "x"], str(b)]
            else:
                expr = ["+", str(b), ["*", slope, ["-", "x", str(origin)]]]
            return _wire("L", _id(k), expr)
        a = (y - b) / x
        return _wire("L", _id(k), str(a), str(b - a * (origin or 0)))

    def _clamped(self):
        k = self.demand[0].node_id
        if k not in self.m.reads:
            return _Decision(_wire("V", _id(k)), "evidence")
        if self.m.reads[k].mode == "schema_lift":
            return _SUBMIT
        ell = self.ep.clamp
        r = self.m.observations.get((k, ell))
        if r is None:
            return self._observe(k, ell)
        release = next((p for p in self.ep.probes if p.node_id == k and p.query != ell), None)
        if release is None or ((k, release.query) not in self.m.observations
                               and self.free < release.cost + _LIFT):
            return _Decision(_wire("A"), "terminal", "d3", _wire("S"), "stopping")
        y = self.m.observations.get((k, release.query))
        if y is None:
            return replace(self._observe(k, release.query), preference="d3_solvable", rejected=_wire("A"))
        if self.free < _LIFT:
            return _Decision(_wire("A"), "terminal")
        return _Decision(self._lift(k, y, r, release.query - ell, origin=ell), "first_repair",
                         prefix="first_repair")

    def _trace(self, roots):
        """Count distinct paid paths. Missing frontier nodes require explicit I."""
        missing, sources = {}, Counter()

        def walk(k, depth):
            if k in self.sensors:
                sources[k] += 1
                return
            dep = self.m.lookup(k)
            if dep is None:
                missing.setdefault(k, depth)
            else:
                for clause in dep.support_clauses:
                    for parent in clause:
                        walk(parent, depth + 1)

        for k in roots:
            walk(k, 0)
        return sorted(missing, key=missing.get), sources

    def _inspect(self, missing, reserve=F()):
        count = min(6, len(missing), (self.free - reserve) // INSPECT)
        if count <= 0:
            return None
        command = _wire("I", *map(_id, missing[:count]))
        if self.twin:
            key = self.sensors[0]
            n = self.nodes[key]
            blind = _wire("P", _id(key), str(n.scale * self.x + n.offset))
            return _Decision(command, "commissioning", "twins", blind, "twins")
        return _Decision(command, "commissioning")

    def _monitors(self):
        return {o.node_id: dep.support_clauses for o in self.demand
                if (dep := self.m.lookup(o.node_id)) and len(dep.support_clauses) > 1}

    def _commission(self):
        targets = [o.node_id for o in self.demand]
        if self.twin:
            targets = targets[:1]  # only the high-weight client depends on a probed root
        if self.arm == "r1_tool":
            # Persist a paid, expiring nominal marker only after a complete public proof.
            # In the five-client batch trace the short branch, which also serves later loads.
            if self.ep.single_setting:
                targets = targets[:1]
            elif len(targets) == 5:
                if any(self.m.lookup(k) is None for k in targets):
                    return self._inspect(targets)
                targets = [k for k in targets if len(self.m.lookup(k).support_clauses[0]) == 2]
                targets = [p for k in targets for p in self.m.lookup(k).support_clauses[0]
                           if p not in self.sensors]
            elif not self.twin:
                return _SUBMIT
            missing, paths = self._trace(targets)
            if missing:
                return self._inspect(missing, _PATCH) or _SUBMIT
            if not paths:
                return _SUBMIT
            k = paths.most_common(1)[0][0]
            if (k, self.x) not in self.m.evaluations:
                return _Decision(_wire("E", _id(k)), "commissioning")
            return _Decision(_wire("P", _id(k), str(self.m.evaluations[k, self.x])), "commissioning")
        missing, _ = self._trace(targets)
        if missing:
            return self._inspect(missing) or _SUBMIT
        monitors = self._monitors()
        if monitors and not self.m.reads:
            return _Decision(_wire("V", *map(_id, monitors)), "or_preservation")
        return _SUBMIT

    def _public_sources(self):
        """Find an affordable proof using recalled records plus this episode's I replies."""
        targets = [o.node_id for o in self.demand]
        if len(targets) == 1 and self.m.lookup(targets[0]):
            # The short client's direct load and its calibrated control branch
            # have equal path counts. Only the latter passes through relays.
            targets = [p for p in self.m.lookup(targets[0]).support_clauses[0]
                       if p not in self.sensors]
        elif self.twin:
            targets = targets[:1]
        elif not self.indexed:
            # A single full client suffices for a reconvergent control signal. For
            # redundant monitors trace both alternatives, never the unrelated AND load.
            if self.ep.single_setting or len(targets) == 1:
                if self.ep.single_setting and self.arm == "flat_rl":
                    prior = [r.key for r in self.m.recalled if r.kind == "obs"
                             and r.key in self.sensors]
                    if prior:
                        return prior
                targets = targets[:1]
            else:
                missing = [k for k in targets if not self.m.lookup(k)]
                if missing:
                    return self._inspect(missing, 2 * PROBE + _PATCH)
                monitors = self._monitors()
                targets = list(monitors) or targets[:1]
                if not monitors and self.arm == "flat_rl":
                    # On the expanded batch, an earlier measurement of a
                    # traced control remains usable if exact-ID recall kept it.
                    prior = [r.key for r in self.m.recalled if r.kind == "obs"
                             and r.key in self.sensors]
                    if prior:
                        return prior
        missing, sources = self._trace(targets)
        if missing:
            reserve = PROBE + _PATCH
            if self._monitors():
                reserve = 2 * PROBE + 2 * REBIND
            inspect = self._inspect(missing, reserve)
            if inspect:
                return inspect
        if not sources:
            return []
        top = max(sources.values())
        return [k for k, n in sources.items() if n == top]

    def _preserve(self, key):
        monitors = self._monitors()
        if not monitors:
            return None
        reads = [k for k in monitors if k not in self.m.reads]
        if reads:
            return _Decision(_wire("V", *map(_id, reads)), "or_preservation",
                             prefix="or_preservation")

        def sound(node):
            if self.indexed:
                return node in self.m.grounded
            if node in self.sensors:
                return node != key
            dep = self.m.lookup(node)
            return dep and any(all(sound(p) for p in c) for c in dep.support_clauses)

        for k, clauses in monitors.items():
            active = self.m.rebindings.get(k, self.m.reads[k].active_clause_idx)
            safe = [i for i, clause in enumerate(clauses) if all(sound(p) for p in clause)]
            if active not in safe and safe and self.free >= REBIND:
                # Whole-batch abstention discards independently grounded clients.
                return _Decision(_wire("R", _id(k), safe[0]), "or_preservation",
                                 "or_rebind", _wire("A"), "or_preservation",
                                 extra_preferences=(("or_redundant_rebind", _wire("R", _id(k), active)),))
        return None

    def _repair(self, k, y, installed, *, receipt=None):
        b = self.nodes[k].offset
        q, value = receipt or (self.x, y)
        lift = self._lift(k, value, b, q)
        patch = _wire("P", _id(k), str(y))
        if installed:
            witness = next((p for p in self.ep.probes if p.node_id == k and p.query != self.x), None)
            if witness:
                point = k, witness.query
                observe_cost = 0 if point in self.m.observations else witness.cost
                if point not in self.m.evaluations and self.free >= PROBE + observe_cost + _PATCH:
                    return _Decision(_wire("E", _id(k), str(witness.query)), "second_shock",
                                     prefix="second_shock")
                if (point in self.m.evaluations and point not in self.m.observations
                        and self.free >= witness.cost + _PATCH):
                    return self._observe(k, witness.query, "second_shock", "second_shock")
                if point in self.m.evaluations and point in self.m.observations:
                    if self.m.evaluations[point] == self.m.observations[point] and self.free >= _PATCH:
                        return _Decision(patch, "second_shock", "localized", lift, "second_shock")
                    if self.free >= _LIFT:
                        global_lift = lift
                        if self.repair_mode == "ast" and witness.query == self.x + 1:
                            z = self.m.observations[point]
                            global_lift = _wire("L", _id(k), ["+", ["*", ["-", str(z), str(y)], "x"], str(b)])
                        return _Decision(global_lift, "second_shock", "global_reversal", patch, "second_shock")
        # On fixed demand the first shifted patch receipt prices every later
        # patch without another probe. A lift also ends monitoring immediately.
        remaining = H - self.ep.t
        lift_wins = not self.ep.single_setting or remaining * _PATCH > _LIFT
        if lift_wins and self.free >= _LIFT:
            return _Decision(lift, "first_repair", "continuation" if self.ep.single_setting else "",
                             patch if self.ep.single_setting else "", "first_repair")
        if self.free >= _PATCH:
            if self.ep.single_setting and self.free >= _LIFT:
                return _Decision(patch, "first_repair", "continuation", lift, "first_repair")
            return _Decision(patch, "first_repair", prefix="first_repair")
        return _SUBMIT

    def _receipt_repair(self):
        """Reuse a proven shift only in the fixed-setting, single-change regime."""
        for k in self.sensors:
            node = self.nodes[k]
            if node.offset is None or (k, self.x) in self.m.observations:
                continue
            read = self.m.reads.get(k)
            if read is not None and read.last_accepted_mode == "local_patch":
                summary = read.last_accepted_summary
            else:
                receipt = next((s for s in reversed(self.receipts) if s.startswith(f"accepted{k}@")), "")
                summary = receipt.partition("mode=local_patchsummary=")[2]
            match = re.fullmatch(r"(-?\d+(?:/\d+)?)->(-?\d+(?:/\d+)?)", summary)
            if not match:
                continue
            q, value = map(F, match.groups())
            if not q:
                continue
            slope = (value - node.offset) / q
            if slope == node.scale:  # R1's commissioning marker predates the shift.
                continue
            y = slope * self.x + node.offset
            return self._repair(k, y, False, receipt=(q, value))
        return None

    def decide(self):
        if self.m.writes:
            return _SUBMIT
        if self.ep.clamp is not None:
            return self._clamped()
        if self.ep.t == 0:
            return self._commission()
        if self.indexed:
            lifted = [k for k in self.sensors if k in self.m.programs]
            if lifted and self.m.demand_changed is False:
                return _Decision(_wire("S"), "evidence", prefix="stopping")
            known = lifted
        else:
            # Free reads are still explicit primitive calls. The public receipt alone
            # cannot tell whether a previous patch has an underlying active lift.
            if self.receipts and not self.m.reads:
                return _Decision(_wire("V", *map(_id, self.sensors)), "evidence")
            versions = {k: v for k, v in self.m.reads.items() if k in self.sensors}
            lifted = [k for k, v in versions.items() if v.mode == "schema_lift"]
            if lifted and (self.twin or self.ep.single_setting):
                return _Decision(_wire("S"), "evidence", prefix="stopping")
            known = lifted or [k for k, v in versions.items() if v.version]

        if self.ep.single_setting and not lifted:
            repair = self._receipt_repair()
            if repair is not None:
                return repair
        keys = known or self._public_sources()
        if isinstance(keys, _Decision):
            return keys
        for k in keys:
            installed = k in lifted
            measured = self.m.observations.get((k, self.x))
            if measured is None and self.free < PROBE:
                break
            prediction = self.m.evaluations.get((k, self.x))
            if prediction is None:
                return _Decision(_wire("E", _id(k)), "evidence")
            if measured is None:
                return self._observe(k, self.x, prefix="twins" if self.twin else "")
            if measured != prediction:
                decision = self._preserve(k)
                if decision is not None:
                    return decision
                decision = self._repair(k, measured, installed)
                monitors = self._monitors()
                if (monitors and not self.m.rebindings and self.free >= REBIND
                        and all(m in self.m.reads for m in monitors)):
                    m = next(iter(monitors))
                    wrong = 1 - self.m.reads[m].active_clause_idx
                    decision = replace(
                        decision,
                        extra_preferences=(*decision.extra_preferences,
                                           ("or_keep_0", _wire("R", _id(m), wrong))),
                    )
                return decision
        return _Decision(_wire("S"), "terminal", prefix="stopping")


@dataclass(frozen=True)
class NeuralExample:
    arm: str
    prompt_text: str
    action_text: str
    category: str
    world_id: str
    t: int
    is_alt_view: bool = False
    alt_prompt_text: str = ""
    preference_category: str = ""
    rejected_text: str = ""
    syntax_valid: bool = True
    exec_valid: bool = True
    truncated: bool = False
    bank: str = ""
    corruption: str = ""
    corrupted_text: str = ""
    prefix_length: int = 0
    extra_preferences: tuple[tuple[str, str], ...] = ()


def verify_prefix_consistency(examples, *, tokenizer=None):
    """Certify the serialized information sets, independently of sampler labels."""
    mask = _G2aSyntaxMask(tokenizer)
    seen, checked = {}, set()
    maximum = count = 0
    for ex in examples:
        count += 1
        previous = seen.setdefault(ex.prompt_text, ex)
        if previous.action_text != ex.action_text:
            raise ValueError(
                f"Conflicting actions for exact prefix {ex.prompt_text!r}: "
                f"{previous.world_id} t={previous.t} {previous.action_text!r} vs "
                f"{ex.world_id} t={ex.t} {ex.action_text!r}")
        if ex.truncated or not ex.exec_valid or not ex.syntax_valid:
            raise ValueError(f"Invalid or truncated demonstration {ex.world_id} t={ex.t}")
        if ex.action_text not in checked:
            if not mask.accepts(ex.action_text):
                raise ValueError(f"Grammar rejected {ex.action_text!r} at {ex.world_id} t={ex.t}")
            checked.add(ex.action_text)
        n = token_count(ex.prompt_text, tokenizer)
        validate_g2a_turn_tokens(range(n), range(token_count(ex.action_text, tokenizer)))
        maximum = max(maximum, n)
    return dict(examples=count, unique_prompts=len(seen), prefix_conflicts=0,
                syntax_accepted=count, max_prompt_tokens=maximum, prompt_overflows=0,
                illegal_actions=0, truncations=0)


def _steps(session, teacher):
    """Yield pre-action states. Reject failed trajectories before they can enter either bank."""
    for _ in range(H):
        session.open_episode()
        while session.ep is not None:
            decision, view = teacher._decision_and_view(session)
            yield decision, view
            result = session.apply_command(decision.text)
            if not result.syntax_valid or not result.exec_valid or result.truncated:
                raise ValueError(f"Invalid teacher demonstration {decision.text!r} {result}")
        if session.primitive_calls > MAX_PRIMITIVE_CALLS or session.model_decisions > MAX_MODEL_DECISIONS:
            raise ValueError("Teacher exceeded episode limits")
    if len(session.world_scores) != H:
        raise ValueError("Incomplete teacher trajectory")


def _alternate_prompt(session, teacher, decision, native):
    if session.alternate is None:
        return ""
    other, alternate = teacher._decision_and_view(session, memory_override=session.alternate_arm)
    # E/V are shared. Require the same visible premises and indexed facts used
    # by the policy, even if two different proofs happen to give the same label.
    if (other == decision and native.dependencies == alternate.dependencies
            and native.grounded == alternate.grounded and native.programs == alternate.programs
            and native.demand_changed == alternate.demand_changed):
        return alternate.prompt_text
    return ""


def _rejected_return(session, teacher, command):
    """Host-only exact Task B suffix from the same paid prefix as the demonstration."""
    branch = session.clone()
    t = branch.ep.t
    result = branch.apply_command(command)
    if not result.exec_valid or result.truncated:
        return None
    while len(branch.world_scores) < H:
        branch.run_episode(teacher)
        if branch.illegal_actions or branch.truncations:
            return None
    return sum(score.task_b for score in branch.world_scores[t:])


def collect_teacher_examples(arm, *, train_blocks=TRAIN_BLOCKS, tokenizer=None,
                             repair_mode: str = "affine"):
    return _collect(ArmTeacher(arm, repair_mode), train_worlds(train_blocks), tokenizer)


def _collect(teacher, worlds, tokenizer, corruptions=None):
    arm, rows = teacher.arm, []
    total_a = total_b = F()
    episodes = calls = turns = 0
    for world in worlds:
        _require_train(world)
        session = G2aNeuralSession(world, arm, tokenizer)
        counterfactuals = {}
        for d, view in _steps(session, teacher):
            if corruptions is not None:
                for kind, text in _corruptions(session, view, d, lift_index=len(corruptions["lift_write"])):
                    corruptions[kind].append((len(rows), text))
            alt = _alternate_prompt(session, teacher, d, view)
            options = (((d.preference, d.rejected),) if d.preference else ()) + d.extra_preferences
            if options:
                counterfactuals[len(rows)] = [
                    (kind, text, _rejected_return(session, teacher, text)) for kind, text in options]
            rows.append(NeuralExample(arm, view.prompt_text, d.text, d.category, world.world_id,
                                      session.ep.t, alt_prompt_text=alt))
            turns = max(turns, session.model_decisions + 1)
        # The unmodified session is the exact chosen rollout. Scores influence
        # only preference eligibility, never a teacher action or SFT target.
        for i, options in counterfactuals.items():
            chosen = sum(score.task_b for score in session.world_scores[rows[i].t:])
            eligible = [(kind, text) for kind, text, score in options
                        if score is not None and chosen > score]
            if eligible:
                rows[i] = replace(rows[i], preference_category=eligible[0][0],
                                  rejected_text=eligible[0][1], extra_preferences=tuple(eligible[1:]))
        episode_calls = 0
        for action, _ in session.journal:
            episode_calls = 1 if action.verb == "start" else episode_calls + 1
            calls = max(calls, episode_calls)
        for score in session.world_scores:
            episodes += 1
            total_a += score.task_a
            total_b += score.task_b
    audit = verify_prefix_consistency(rows, tokenizer=tokenizer)
    audit.update(repair_mode=teacher.repair_mode, worlds=len(worlds),
                 clusters=len({w.cluster_id for w in worlds}),
                 world_ids_sha256=_world_ids_sha256(w.world_id for w in worlds),
                 episodes=episodes, task_a=float(total_a / len(worlds)),
                 task_b=float(total_b / len(worlds)), max_decisions=turns,
                 max_primitive_calls=calls)
    return tuple(rows), audit


@dataclass(frozen=True)
class RlooPrefix:
    """Host-only replay recipe. No world metadata is rendered to the policy."""

    arm: str
    category: str
    world: PersistentWorldSpec = field(repr=False)
    t: int
    prompt_text: str
    history: tuple[Action, ...]
    commands: tuple[str, ...]
    tokenizer: object = field(default=None, repr=False, compare=False)
    stratum: tuple[str, ...] = ()

    def restore(self, tokenizer=None):
        _require_train(self.world)
        if tokenizer is None:
            tokenizer = self.tokenizer
        session = G2aNeuralSession(self.world, self.arm, tokenizer)
        session.open_episode()
        for text in self.commands:
            result = session.apply_command(text)
            if not result.exec_valid or result.truncated:
                raise ValueError(f"Prefix replay failed on {text!r}")
            if session.ep is None:
                session.open_episode()
        if (session.ep.t != self.t or tuple(a for a, _ in session.journal) != self.history
                or render_prompt(session) != self.prompt_text):
            raise ValueError("Primitive history or serialized prefix diverged")
        return session


RLOO_PREFIX_FAMILIES = ("commissioning", "twins", "first_repair", "or_preservation",
                        "second_shock", "d3_or_stopping")


# Host-only (world type, decision) rotations. The first four rounds are the
# scaled schedule. Keep the second four nested under the same parent ordering.
_PREFIX_ROTATIONS = {
    "second_shock": (
        ("global", "E"), ("localized", "E"), ("global", "L"), ("localized", "P"),
        ("global", "O"), ("localized", "O"), ("global", "L"), ("localized", "P"),
    ),
    "d3_or_stopping": (
        ("solvable", "O"), ("unidentifiable", "A"), ("solvable", "L"), ("unidentifiable", "A"),
    ),
    "or_preservation": (
        ("rebind_0", "R"), ("rebind_1", "R"), ("keep_0", "keep"),
        ("rebind_0", "E"), ("rebind_1", "E"), ("keep_0", "keep"),
    ),
}


def _prefix_key(seed, family, world_id):
    return sha256(_wire(seed, family, world_id).encode()).digest()


def _prefix_targets(worlds, seed):
    """Assign one paid decision per critical parent, independently of arm."""
    from .benchmark import D3, OR, _or_assignment, _second_shock

    parents = defaultdict(list)
    for w in worlds:
        _require_train(w)
        if w.anti_transfer:
            parents["second_shock", _second_shock(w)].append(w.world_id)
        elif w.motif == D3:
            parents["d3_or_stopping", "solvable" if w.solvable else "unidentifiable"].append(w.world_id)
        elif w.motif == OR:
            parents["or_preservation", _or_assignment(w)].append(w.world_id)
    targets = {}
    for (family, kind), ids in parents.items():
        stages = [s for s in _PREFIX_ROTATIONS[family] if s[0] == kind]
        ids.sort(key=lambda wid: _prefix_key(seed, family, wid))
        for wid, stage in zip(ids, _cycle(stages, len(ids))):
            targets[wid] = family, stage
    return targets


def _at_prefix_target(world, ep, decision, commands, family, stratum):
    stage = stratum[1]
    if family == "second_shock":
        # The teacher tags only the witness E/O and the replacement L/P.
        return (ep.t == world.reversal_at and decision.prefix == family
                and json.loads(decision.text)[0] == stage)
    if family == "d3_or_stopping":
        cmd = json.loads(decision.text)
        return ep.t == 0 and cmd[0] == stage and (stage != "O" or F(cmd[2]) != ep.clamp)
    if ep.t != world.shift_at:
        return False
    verb, previous = json.loads(decision.text)[0], json.loads(commands[-1])[0]
    if stage == "keep":
        return previous == "V" and verb in ("P", "L", "S")
    return verb == stage and (stage == "R" or previous == "R")


def build_rloo_prefix_bank(arm, *, train_blocks=TRAIN_BLOCKS, seed=0, tokenizer=None,
                           repair_mode: str = "affine"):
    """Sample one state per represented critical category per TRAIN world."""
    teacher, bank = ArmTeacher(arm, repair_mode), []
    worlds = train_worlds(train_blocks)
    targets = _prefix_targets(worlds, seed)
    for world in worlds:
        target, stratum = targets.get(world.world_id, ("", ()))
        session = G2aNeuralSession(world, arm, tokenizer)
        commands, selected, counts, rngs = [], {}, Counter(), {}
        for d, view in _steps(session, teacher):
            families = []
            if session.ep.t == 0:
                families.append("commissioning")
            if d.prefix in ("twins", "first_repair"):
                families.append(d.prefix)
            if target and _at_prefix_target(world, session.ep, d, commands, target, stratum):
                families.append(target)
            for family in families:
                if family not in rngs:
                    rngs[family] = Random(_prefix_key(seed, family, world.world_id))
                counts[family] += 1
                if rngs[family].randrange(counts[family]) == 0:
                    selected[family] = RlooPrefix(
                        arm, family, world, session.ep.t, view.prompt_text,
                        tuple(a for a, _ in session.journal), tuple(commands), tokenizer,
                        stratum if family == target else ())
            commands.append(d.text)
        if target and target not in selected:
            raise ValueError(f"Missing {target} {stratum} prefix for {world.world_id}")
        bank.extend(selected.values())
    return tuple(bank)


def stratified_rloo_world_schedule(worlds, updates, seed=0):
    """Choose whole TRAIN worlds before any arm runs. Pair by parent, never by adjacency."""
    from .benchmark import CONTROL, D3, LIFT as AMORTIZED, OR, TWINS, _or_assignment, _second_shock

    if type(updates) is not int or updates not in (8, 16):
        raise ValueError("Expected 8 or 16 RLOO updates")
    rng, pools, parents = Random(seed), defaultdict(list), defaultdict(list)
    for w in worlds:
        _require_train(w)
        if w.motif in (TWINS, D3):
            parents[w.cluster_id].append(w)
        elif w.motif == OR:
            pools[_or_assignment(w)].append(w)
        elif w.motif == AMORTIZED and w.anti_transfer:
            pools[_second_shock(w)].append(w)
        else:
            pools[w.motif].append(w)
    for pair in parents.values():
        if len(pair) == 2 and pair[0].world_id != pair[1].world_id:
            key = TWINS if pair[0].motif == TWINS else pair[0].solvable
            pools[key].append(pair)

    full = updates == 16
    result = rng.sample(pools["reconvergent_shift"], 2 if full else 1)
    assignments = rng.sample(("rebind_1", "rebind_0", "keep_0"), 3 if full else 2)
    for key in (*assignments, "localized", "global", CONTROL):
        result.extend(rng.sample(pools[key], 1))
    result.extend(rng.sample(pools[AMORTIZED], 2 if full else 0))
    for key in (TWINS, True, False) if full else (TWINS, rng.choice((True, False))):
        pair, = rng.sample(pools[key], 1)
        result.extend(pair if full else rng.sample(pair, 1))
    rng.shuffle(result)
    return tuple(result)


def _shared_first_repair(prefix):
    # R1 can spend its repair allowance tracing these two motifs. All other
    # first-repair parents are shared. Stop at the first eligible decision,
    # before its lift representation can affect any later decisions.
    if prefix.arm == "r1_tool" or prefix.world.motif not in ("or_preservation", "reconvergent_shift"):
        return True
    session = G2aNeuralSession(prefix.world, "r1_tool", prefix.tokenizer)
    return any(d.prefix == "first_repair" for d, _ in _steps(session, ArmTeacher("r1_tool")))


def stratified_rloo_prefix_schedule(prefixes, total_groups, seed=0):
    """Interleave canonical family rounds, ranking common parents independently of arm."""
    if type(total_groups) is not int or total_groups < 0:
        raise ValueError("Expected a nonnegative RLOO group count")
    pools = defaultdict(dict)
    for prefix in prefixes:
        _require_train(prefix.world)
        pools[prefix.category].setdefault(prefix.world.world_id, prefix)
    families = RLOO_PREFIX_FAMILIES
    if total_groups and set(pools) != set(families):
        raise ValueError("Expected all six RLOO prefix families")
    rounds, extra = divmod(total_groups, len(families))
    result = [None] * total_groups
    for i, family in enumerate(families):
        count = rounds + (i < extra)
        pool = sorted(pools[family].values(), key=lambda p: _prefix_key(seed, family, p.world.world_id))
        if family == "first_repair":
            pool = list(islice(filter(_shared_first_repair, pool), count))
        strata = defaultdict(list)
        for prefix in pool:
            strata[prefix.stratum].append(prefix)
        rotation = _cycle(_PREFIX_ROTATIONS.get(family, ((),)), count)
        picks = {key: iter(_cycle(strata[key], n)) for key, n in Counter(rotation).items()}
        result[i::len(families)] = [next(picks[key]) for key in rotation]
    return tuple(result)


SFT_QUOTAS = dict(A=3072, B=4096, C=1024)
LATER_QUOTAS = dict(I=320, V=320, O=640, E=640, L=896, P=192, R=256, S=720, A=112)
RECOVERY_QUOTAS = dict(lift_write=192, write=64, redundant_rebind=192, rebind=128,
                       budget=128, probe=128, node=96, redundant=96)
PREF_QUOTAS = dict(localized=16, global_reversal=16, or_rebind=16, or_redundant_rebind=16,
                   or_keep_0=16, twins=16, continuation=16, d3=8, d3_solvable=8)


@dataclass(frozen=True)
class PreferencePair:
    arm: str
    prompt_text: str
    chosen: str
    rejected: str
    category: str
    world_id: str
    t: int


def _json_line(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _rows_sha256(rows):
    digest = sha256()
    for row in rows:
        digest.update(_json_line(vars(row)).encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class G2aTrainingDatasets:
    arm: str
    sft_rows: tuple[NeuralExample, ...]
    preference_pairs: tuple[PreferencePair, ...]
    audit: dict
    provenance: dict

    @property
    def repair_mode(self):
        return self.provenance["repair_mode"]

    @property
    def dataset_sha256(self):
        return _rows_sha256(self.sft_rows)

    @property
    def preference_sha256(self):
        return _rows_sha256(self.preference_pairs)


def verify_dataset_provenance(dataset, *, arm, expected_train_blocks=TRAIN_BLOCKS,
                              expected_sft_rows=8192, expected_pref_pairs=128,
                              repair_mode=None, expected_repair_mode=None,
                              expected_tokenizer_sha256=None, expected_chat_template_sha256=None,
                              require_hf_tokenizer=False):
    """Bind a sampled bank to its generator population, renderer and ordered rows."""
    p = dataset.provenance
    if not isinstance(p, dict) or not isinstance(dataset.audit, dict):
        raise ValueError("Missing TRAIN dataset provenance or audit")
    if arm not in NEURAL_ARMS or dataset.arm != arm:
        raise ValueError("Dataset arm mismatch")
    if type(expected_train_blocks) is not int or not 1 <= expected_train_blocks <= TRAIN_BLOCKS:
        raise ValueError("Invalid TRAIN dataset train_blocks")
    ids, clusters = _train_coverage(expected_train_blocks)
    if repair_mode is not None and expected_repair_mode not in (None, repair_mode):
        raise ValueError("Conflicting repair_mode requirements")
    if expected_repair_mode is None:
        expected_repair_mode = "affine" if repair_mode is None else repair_mode
    expected = dict(arm=arm, protocol=PROTOCOL, repair_mode=_check_mode(expected_repair_mode),
                    renderer_version=RENDERER_VERSION, train_blocks=expected_train_blocks,
                    world_count=len(ids), cluster_count=clusters, world_ids_sha256=_world_ids_sha256(ids),
                    sft_rows=expected_sft_rows, pref_pairs=expected_pref_pairs)
    if expected_tokenizer_sha256 is not None:
        expected["tokenizer_sha256"] = expected_tokenizer_sha256
    if expected_chat_template_sha256 is not None:
        expected["chat_template_sha256"] = expected_chat_template_sha256
    for k, value in expected.items():
        if type(p.get(k)) is not type(value) or p[k] != value:
            raise ValueError(f"TRAIN dataset provenance mismatch for {k}")
    if dataset.audit.get("repair_mode") != p["repair_mode"]:
        raise ValueError("TRAIN teacher audit disagrees with repair_mode")
    if (dataset.audit.get("worlds") != len(ids) or dataset.audit.get("clusters") != clusters
            or dataset.audit.get("world_ids_sha256") != p["world_ids_sha256"]):
        raise ValueError("TRAIN generator coverage disagrees with teacher audit")
    if p.get("tokenizer_kind") not in ("hf", "fallback") or (
            require_hf_tokenizer and p["tokenizer_kind"] != "hf"):
        raise ValueError("Invalid tokenizer_kind or HF tokenizer required")
    for k in ("tokenizer_sha256", "chat_template_sha256"):
        digest = p.get(k)
        if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ValueError(f"Invalid {k} in TRAIN dataset provenance")
    fraction = p.get("alt_view_fraction")
    if (type(p.get("seed")) is not int or type(fraction) not in (float, int)
            or not 0 <= fraction <= 1):
        raise ValueError("Invalid seed or alt_view_fraction in TRAIN dataset provenance")
    sft, pairs = dataset.sft_rows, dataset.preference_pairs
    if len(sft) != expected_sft_rows or len(pairs) != expected_pref_pairs:
        raise ValueError("Dataset row count mismatch")
    if (dataset.dataset_sha256 != p.get("dataset_sha256")
            or dataset.preference_sha256 != p.get("preference_sha256")):
        raise ValueError("Dataset SHA-256 mismatch")
    if any(row.arm != arm or row.world_id not in ids for row in (*sft, *pairs)):
        raise ValueError("Dataset row arm or TRAIN world mismatch")
    ast = expected_repair_mode == "ast"
    for text in chain((r.action_text for r in sft), (x for r in pairs for x in (r.chosen, r.rejected))):
        command = json.loads(text)
        if command[0] == "L" and (len(command) != (3 if ast else 4) or isinstance(command[2], list) != ast):
            raise ValueError("Lift representation disagrees with repair_mode")
    sizes = _scaled(SFT_QUOTAS, len(sft))
    expected_recovery = _scaled(RECOVERY_QUOTAS, sizes["C"])
    if (Counter(r.bank for r in sft) != Counter(sizes)
            or Counter(r.corruption for r in sft if r.bank == "C") != Counter(expected_recovery)):
        raise ValueError("Incorrect SFT bank or recovery quotas")
    if (Counter(p.category for p in pairs) != Counter(_scaled(PREF_QUOTAS, len(pairs)))
            or len({(p.prompt_text, p.chosen, p.rejected) for p in pairs}) != len(pairs)):
        raise ValueError("Incorrect Design-B quotas or duplicate preference pairs")
    if any((r.bank == "A" and r.t != 0) or (r.bank == "B" and r.t == 0)
           or (r.bank == "C" and (not r.corrupted_text or r.corrupted_text == r.action_text)) for r in sft):
        raise ValueError("Invalid commissioning, later episode or recovery example")
    expected_alt = round(len(sft) * fraction) if arm in ("hegel_o2o", "graph_cache") else 0
    if sum(row.is_alt_view for row in sft) != expected_alt:
        raise ValueError("Dataset alternate views disagree with alt_view_fraction")
    # Production quotas cover the entire population. A scaled sample can be smaller.
    if len(sft) >= sum(SFT_QUOTAS.values()) and {r.world_id for r in sft} != ids:
        raise ValueError("Incomplete TRAIN world coverage in full SFT bank")
    return p


def _scaled(quotas, size):
    """Largest remainders with stable dictionary-order tie breaking."""
    total = sum(quotas.values())
    counts = {k: size * n // total for k, n in quotas.items()}
    order = sorted(quotas, key=lambda k: size * quotas[k] % total, reverse=True)
    for k in order[:size - sum(counts.values())]:
        counts[k] += 1
    return counts


def _verb(row):
    return json.loads(row.action_text)[0]


def _cycle(pool, n):
    if not n:
        return []
    if not pool:
        raise ValueError("Empty TRAIN stratum")
    cycles, tail = divmod(n, len(pool))
    return pool * cycles + pool[:tail]


def _commissioning_bank(examples, size, rng):
    rows = [r for r in examples if r.t == 0]
    if size < len(rows):
        # Preserve each kind of decision even when a CPU fixture cannot fit all worlds.
        by_verb = defaultdict(list)
        for row in rows:
            by_verb[_verb(row)].append(row)
        counts = _scaled({k: len(pool) for k, pool in by_verb.items()}, size)
        rows = [r for k, pool in by_verb.items() for r in rng.sample(pool, counts[k])]
    elif size > len(rows):
        stops = defaultdict(list)
        releases, lifts = [], []
        for _, group in groupby(rows, key=lambda r: r.world_id):
            episode = list(group)
            stop = episode[-1]
            last = _verb(episode[-2]) if len(episode) > 1 else ""
            if last == "L" and " clamp=" in stop.prompt_text:
                # At commissioning only solvable D3 buys the second, off-clamp
                # observation. Keep both parents even when their prefixes match.
                release, lift = episode[-3:-1]
                op, _, query = json.loads(release.action_text)
                if op != "O" or f" clamp={query} " in release.prompt_text:
                    raise ValueError("Expected D3 release before commissioning lift")
                releases.append(release)
                lifts.append(lift)
            free = int(re.search(r" free=([0-9]+)", stop.prompt_text)[1])
            if not free:
                stops["exhausted"].append(stop)
            elif free <= 100 * PROBE:
                stops["near"].append(stop)
            if _verb(stop) == "A":
                stops["abstain"].append(stop)
            elif last in ("P", "V", "L"):
                stops[last].append(stop)
            else:
                stops["frontier"].append(stop)
        if releases:
            repeats = min(round(96 * size / SFT_QUOTAS["A"]), (size - len(rows)) // 2)
            rows.extend(_cycle(releases, repeats))
            rows.extend(_cycle(lifts, repeats))
        weights = {k: 2 if k in ("exhausted", "near") else 1 for k in stops}
        for kind, n in _scaled(weights, size - len(rows)).items():
            rng.shuffle(stops[kind])
            rows.extend(_cycle(stops[kind], n))
    return [replace(r, bank="A") for r in rows]


_CRITICAL_SPANS = dict(or_rebind="EOV(RE+){2}[PL]?S", or_keep="EOV[PL]?S", second_shock="EOEO[PL]S")


def _span_coverage(worlds, examples, later):
    """Count the entire paid suffix at the actual event, before alternate-view substitution."""
    from .benchmark import OR, _or_assignment

    events = {}
    for w in worlds:
        if w.motif == OR:
            events[w.world_id, w.shift_at] = "or_keep" if _or_assignment(w) == "keep_0" else "or_rebind"
        elif w.anti_transfer:
            events[w.world_id, w.reversal_at] = "second_shock"
    totals, complete = Counter(events.values()), Counter()
    selected = {(r.world_id, r.t, r.prompt_text, r.action_text) for r in later}
    for key, group in groupby(examples, key=lambda r: (r.world_id, r.t)):
        if key in events:
            kind, episode = events[key], list(group)
            match = re.search(_CRITICAL_SPANS[kind] + "$", "".join(map(_verb, episode)))
            if match and all((*key, r.prompt_text, r.action_text) in selected
                             for r in episode[match.start():]):
                complete[kind] += 1
    return {**{f"complete_{k}_spans": complete[k] for k in _CRITICAL_SPANS},
            **{f"total_{k}_worlds": totals[k] for k in _CRITICAL_SPANS}}


def _receipt_patch(world, row):
    """A late scalar write derived without measuring this node at the current query."""
    ep = world.episodes[row.t]
    if not (row.t and ep.single_setting and _verb(row) == "P"):
        return False
    key = json.loads(row.action_text)[1]
    evidence = row.prompt_text.partition("\nE ")[2].partition("\n")[0]
    return f"O{key:02d}@{ep.query}=" not in evidence


def _least_exposed(pool, count, exposure, rng):
    """Balance distinct paid prompts, counting copies already selected in whole spans."""
    rng.shuffle(pool)
    distinct = {r.prompt_text: r for r in pool}
    queue = [(exposure[prompt], i, row) for i, (prompt, row) in enumerate(distinct.items())]
    heapify(queue)
    for _ in range(count):
        n, i, row = queue[0]
        yield row
        heapreplace(queue, (n + 1, i, row))


def _later_quotas(arm, pools, size):
    """Split L by repair family and R by assignment and position within the shift."""
    need = _scaled(LATER_QUOTAS, size)
    # Keep the production targets fixed in oversized banks. Additional L and R
    # slots go to other first repairs and second rebinds respectively.
    lifts = _scaled({"global": 160, "reconvergent": 160, "L": 576},
                    min(need["L"], LATER_QUOTAS["L"]))
    lifts["L"] += max(0, need["L"] - LATER_QUOTAS["L"])
    need.update(lifts)
    rebinds = need.pop("R")
    for assignment, n in _scaled(dict(rebind_0=1, rebind_1=1), rebinds).items():
        need[assignment, 1] = min(64, (n + 1) // 2)
        need[assignment, 2] = n - need[assignment, 1]
    if arm in ("hegel_o2o", "graph_cache"):
        # Indexed recall can eliminate later I/V. Transfer the shortfall evenly
        # to paired E/O comparisons so complete E->O transition spans stay intact.
        for verb in "IV":
            transfer = max(0, need[verb] - len(pools[verb]))
            need[verb] -= transfer
            half = transfer // 2
            need["E"] += half
            need["O"] += transfer - half
    return need


def _run23_balance(by_id, selected, first):
    """Audit actual native decisions before alternate-view substitution."""
    counts = Counter(first[r] for r in selected if r in first)
    receipt_counts = Counter(r for r in selected if _receipt_patch(by_id[r.world_id], r))
    lifts = [r for r in selected if _verb(r) == "L"]
    return dict(
        first_post_v_or={k: counts[k] for k in ("keep_0", "rebind_0", "rebind_1")},
        bank_b_global_lifts=sum(r.category == "second_shock" for r in lifts),
        bank_b_reconvergent_lifts=sum(by_id[r.world_id].motif == "reconvergent_shift" for r in lifts),
        bank_b_receipt_patches_distinct=len(receipt_counts),
        bank_b_receipt_patches_total=sum(receipt_counts.values()),
    )


def _later_bank(worlds, examples, size, rng):
    """Reserve paid transitions before cycling distinct prompts within each stratum."""
    from .benchmark import OR, _or_assignment

    by_id = {w.world_id: w for w in worlds}
    pools, spans = defaultdict(list), defaultdict(list)
    first, keep, receipts = {}, defaultdict(list), []
    # Preserve the initial V when paid, inspections between O and a repair,
    # and PS or VPS when the teacher reuses a receipt.
    reconvergent = "V?(?:EOI*)?[PL]S"
    critical = (_CRITICAL_SPANS["second_shock"], _CRITICAL_SPANS["or_rebind"],
                _CRITICAL_SPANS["or_keep"], reconvergent, "VOA")
    fallback = ("EO[PL]S", "EOS", "O[PL]S", "[PL]S", "OS")
    for (wid, t), group in groupby(examples, key=lambda r: (r.world_id, r.t)):
        if not t:
            continue
        w, episode = by_id[wid], list(group)
        verbs = "".join(map(_verb, episode))
        keys = list(verbs)
        if w.motif == OR and t == w.shift_at:
            assignment = _or_assignment(w)
            pos = verbs.rindex("V") + 1
            first[episode[pos]] = assignment
            if assignment == "keep_0":
                keep[verbs[pos]].append(episode[pos])
            else:
                # The two paid rebinds are different decisions in the same episode.
                keys[pos] = (assignment, 1)
                keys[verbs.rindex("R")] = (assignment, 2)
        for i, (verb, row) in enumerate(zip(verbs, episode)):
            if verb == "L":
                if row.category == "second_shock":
                    keys[i] = "global"
                elif w.motif == "reconvergent_shift":
                    keys[i] = "reconvergent"
            elif verb == "P" and _receipt_patch(w, row):
                receipts.append(row)
            # First keep decisions have their own exposure limit, including bare S.
            if first.get(row) != "keep_0":
                pools[keys[i]].append(row)
        for pattern in (*critical, *fallback):
            if pattern == reconvergent and w.motif != "reconvergent_shift":
                continue
            match = re.search(pattern + "$", verbs)
            if match:
                start = match.start()
                spans[pattern].append((Counter(keys[start:]), episode[start:]))

    need = _later_quotas(examples[0].arm, pools, size)
    keep_target = min(64, round(64 * size / SFT_QUOTAS["B"]))
    first_keep = {r for rows in keep.values() for r in rows}
    selected, used = [], set()

    def take_spans(patterns):
        for pattern in patterns:
            pool = spans[pattern]
            rng.shuffle(pool)
            for costs, span in pool:
                if not used.isdisjoint(span) or any(need[k] < n for k, n in costs.items()):
                    continue
                if not first_keep.isdisjoint(span) and len(used & first_keep) >= keep_target:
                    continue
                selected.extend(span)
                used.update(span)
                for k, n in costs.items():
                    need[k] -= n

    take_spans(critical)
    exposure = Counter(r.prompt_text for r in selected)
    # Guarantee a second exposure to each natural receipt before generic P fill.
    receipt_target = round(32 * size / SFT_QUOTAS["B"])
    extra = min(need["P"], max(0, receipt_target - len(used.intersection(receipts))))
    selected.extend(_least_exposed(receipts, extra, exposure, rng))
    need["P"] -= extra

    # Match native keep proportions as closely as the remaining verb quotas
    # allow. Only another native keep verb may absorb a shortfall.
    remaining = keep_target - len(used & first_keep)
    weights = {v: len(rows) for v, rows in keep.items() if need[v]}
    while remaining and weights:
        for v, n in _scaled(weights, remaining).items():
            take = min(n, need[v])
            copies = list(_least_exposed(keep[v], take, exposure, rng))
            selected.extend(copies)
            exposure.update(r.prompt_text for r in copies)
            remaining -= take
            need[v] -= take
            if not need[v]:
                del weights[v]

    # Even an overlapping shorter fallback must never add a first keep.
    used.update(first_keep)
    take_spans(fallback)
    exposure = Counter(r.prompt_text for r in selected)
    for k, n in need.items():
        if n:
            selected.extend(_least_exposed(pools[k], n, exposure, rng))

    balance = _run23_balance(by_id, selected, first)
    return [replace(r, bank="B") for r in selected], balance


def _bad_lift(ep, cmd, index):
    """Perturb one public field of the unclamped teacher's affine law."""
    if len(cmd) == 4:
        cmd[3] = str(F(cmd[3]) + 1)
    else:
        expr = cmd[2]
        slope, b = expr[1][1], F(expr[2])
        offsets = [(_id(n.node_id), n.offset) for n in ep.nodes if n.scale is not None]
        pos = next(i for i, (key, _) in enumerate(offsets) if key == cmd[1])
        neighbors = sorted(enumerate(offsets), key=lambda item: abs(item[0] - pos))
        adjacent = next((offset for _, (_, offset) in neighbors if offset != b), None)
        mode = index % 4
        if mode == 0 and adjacent is not None:
            expr[2] = str(adjacent)
        elif mode == 1 and b:
            expr[2] = str(-b)
        elif mode == 2 and slope[0] == "-":
            slope[1] = str(F(slope[1]) + 1)
        elif mode == 2 and slope[0] == "/" and F(slope[1][1]) != b:
            slope[2] = str(F(slope[2]) + 1)
        else:
            expr[2] = str(b + 1)
    return _wire(*cmd)


def _corruptions(session, view, decision, *, lift_index=0):
    """Public, deterministic single-call mistakes, indexed before any branch is cloned."""
    ep, reply = session.ep, session.reply
    probe = ep.probes[0]
    yield "probe", _wire("O", _id(probe.node_id), str(max(p.query for p in ep.probes) + 1))
    ids = {_id(n.node_id) for n in ep.nodes}
    missing = next((i for i in range(99, -1, -1) if i not in ids), None)
    if missing is not None:
        yield "node", _wire("I", missing)
    if reply.remaining < _LIFT + ABSTAIN:
        yield "budget", _wire("L", _id(probe.node_id), "0")
    if ep.t and ep.clamp is None and reply.spendable >= REBIND:
        yield "rebind", _wire("R", _id(ep.obligations[0].node_id), 99)
    cmd = json.loads(decision.text)
    if cmd[0] == "L" and ep.clamp is None and reply.spendable >= _LIFT:
        yield "lift_write", _bad_lift(ep, cmd, lift_index)
    # A read of an OR monitor follows the observed shift, including keep_0.
    # Leave room for the no-op, fresh comparison, repair and submit macro.
    if (ep.t and ep.clamp is None and reply.spendable >= REBIND + PROBE + _PATCH
            and session.primitive_calls + 4 + len(ep.obligations) + 1 <= MAX_PRIMITIVE_CALLS
            and session.model_decisions + 5 <= MAX_MODEL_DECISIONS):
        for k, read in view.reads.items():
            dep = view.lookup(k)
            if dep is None or len(dep.support_clauses) < 2:
                continue
            active = view.rebindings.get(k, read.active_clause_idx)
            text = _wire("R", _id(k), active)
            if text != decision.text:
                yield "redundant_rebind", text
    if ep.clamp is None and reply.spendable >= _PATCH:
        if (cmd[0] == "P" and ep.single_setting and ep.t > 0
                and (f"n{cmd[1]:02d}", ep.query) not in view.observations):
            yield "write", _wire("P", cmd[1], str(F(cmd[2]) + 1))
        for (key, q), y in view.observations.items():
            if q == ep.query:
                yield "write", _wire("P", _id(key), str(y + 1))
                break
    # Repeat an inspection already in E, leaving room for the complete submit macro.
    if (decision.text == _SUBMIT.text and session.memory.inspected and reply.spendable >= INSPECT
            and session.primitive_calls + 1 + len(ep.obligations) + 1 <= MAX_PRIMITIVE_CALLS
            and session.model_decisions + 2 <= MAX_MODEL_DECISIONS):
        yield "redundant", _wire("I", _id(next(iter(session.memory.inspected))))


def _recovery_bank(teacher, worlds, examples, candidates, size, rng, tokenizer):
    """Replay a native prefix, then fork one rejected call or paid redundant operation."""
    if not size:
        return []
    by_id = {w.world_id: w for w in worlds}
    selected = defaultdict(list)
    for kind, count in _scaled(RECOVERY_QUOTAS, size).items():
        pool = candidates[kind]
        rng.shuffle(pool)
        if kind == "write":
            # Reserve up to a quarter for receipt-derived errors before random fill.
            late = []
            for i, text in pool:
                if len(late) == count // 4:
                    break
                row = examples[i]
                if _receipt_patch(by_id[row.world_id], row):
                    late.append((i, text))
            reserved = set(late)
            pool = late + [item for item in pool if item not in reserved]
        for i, text in _cycle(pool, count):
            selected[i].append((kind, text))

    mask = _G2aSyntaxMask(tokenizer)
    rows = []
    for wid, group in groupby(enumerate(examples), key=lambda item: item[1].world_id):
        trajectory = list(group)
        last = max((j for j, (i, _) in enumerate(trajectory) if i in selected), default=-1)
        if last < 0:
            continue
        session = G2aNeuralSession(by_id[wid], teacher.arm, tokenizer)
        for j, (i, clean) in enumerate(trajectory[:last + 1]):
            if session.ep is None:
                session.open_episode()
            if session.ep.t != clean.t or render_prompt(session) != clean.prompt_text:
                raise ValueError("Clean recovery prefix diverged on replay")
            for kind, text in selected.get(i, ()):
                branch = session.clone()
                result = branch.apply_command(text)
                if result.truncated or branch.ep is None:
                    raise ValueError(f"Expected open episode after {kind} corruption")
                redundant = kind in ("redundant", "redundant_rebind")
                if redundant:
                    cost = REBIND if kind == "redundant_rebind" else INSPECT
                    if (not mask.accepts(text) or not result.exec_valid or branch.had_rejection
                            or session.reply.remaining - branch.reply.remaining != cost
                            or branch.memory.inspected != session.memory.inspected):
                        raise ValueError(f"Expected a paid {kind} operation")
                else:
                    code = "write" if kind == "lift_write" else kind
                    if result.exec_valid or not branch.had_rejection or _rejection_code(result.error) != code:
                        raise ValueError(f"Unexpected {kind} rejection: {result.error}")
                    if kind == "lift_write" and (not mask.accepts(text)
                            or session.reply.remaining - branch.reply.remaining != _LIFT):
                        raise ValueError("Expected a syntax-valid charged lift failure")
                decision, view = teacher._decision_and_view(branch)
                alt = _alternate_prompt(branch, teacher, decision, view)
                if view.prompt_text == clean.prompt_text or decision.text == text:
                    raise ValueError("Recovery must change the prompt and exclude the corrupted call")
                outcome = branch.apply_command(decision.text)
                if not outcome.syntax_valid or not outcome.exec_valid or outcome.truncated:
                    raise ValueError(f"Invalid recovery {decision.text}: {outcome}")
                while len(branch.world_scores) < H:
                    branch.run_episode(teacher)
                if branch.illegal_actions != (0 if redundant else 1) or branch.truncations:
                    raise ValueError(f"Invalid continuation after {kind} at {wid} t={clean.t}")
                rows.append(NeuralExample(teacher.arm, view.prompt_text, decision.text, "recovery",
                                          wid, clean.t, alt_prompt_text=alt, bank="C",
                                          corruption=kind, corrupted_text=text, prefix_length=j))
            step = session.apply_command(clean.action_text)
            if not step.exec_valid or step.truncated:
                raise ValueError("Invalid clean recovery prefix")
    return rows


def _sample_preferences(examples, size, rng):
    counts = _scaled(PREF_QUOTAS, size)
    pools = defaultdict(list)
    for row in examples:
        for k, text in ((row.preference_category, row.rejected_text), *row.extra_preferences):
            if counts.get(k):
                pools[k].append(replace(row, preference_category=k, rejected_text=text,
                                        extra_preferences=()))

    selected, used = [], set()
    coverage = Counter()
    for k in sorted(counts, key=lambda k: len({r.world_id for r in pools[k]})):
        if not counts[k]:
            continue
        if not pools[k]:
            raise ValueError(f"No TRAIN candidates for {k!r}")
        rng.shuffle(pools[k])
        # Twins may share prefixes. The same chosen action can also have two
        # independently verified alternatives at a single OR decision.
        pool = {(r.prompt_text, r.action_text, r.rejected_text): r for r in pools[k]}
        rank = coverage.copy()
        ranked = []
        for key, row in pool.items():
            if key in used:
                continue
            ranked.append((rank[row.world_id], row))
            rank[row.world_id] += 1
        ordered = [r for _, r in sorted(ranked, key=lambda item: item[0])]
        if len(ordered) < counts[k]:
            raise ValueError(f"Insufficient distinct TRAIN preferences for {k!r}")
        picked = ordered[:counts[k]]
        used.update((r.prompt_text, r.action_text, r.rejected_text) for r in picked)
        coverage.update(r.world_id for r in picked)
        selected.extend(picked)
    rng.shuffle(selected)
    return selected


def build_g2a_training_datasets(arm, *, train_blocks=TRAIN_BLOCKS, sft_rows=8192,
                                pref_pairs=None, alt_view_fraction=0.10, seed=0,
                                tokenizer=None, repair_mode: str = "affine") -> G2aTrainingDatasets:
    """Sample only after certifying the full native TRAIN demonstrations."""
    worlds = train_worlds(train_blocks)
    if pref_pairs is None:
        # One distinct solvable release prefix per block limits small CPU fixtures.
        pref_pairs = sum(PREF_QUOTAS.values()) * train_blocks // TRAIN_BLOCKS
    if any(type(n) is not int or n < 0 for n in (sft_rows, pref_pairs)):
        raise ValueError("Dataset sizes must be nonnegative integers")
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    if not 0 <= alt_view_fraction <= 1:
        raise ValueError("Invalid alternate view fraction")
    rng = Random(seed)
    sizes = _scaled(SFT_QUOTAS, sft_rows)
    teacher = ArmTeacher(arm, repair_mode)
    corruptions = defaultdict(list)
    examples, audit = _collect(teacher, worlds, tokenizer, corruptions if sizes["C"] else None)
    rows = _commissioning_bank(examples, sizes["A"], rng)
    later, balance = _later_bank(worlds, examples, sizes["B"], rng)
    audit["run23_balance"] = balance
    coverage = audit["span_coverage"] = _span_coverage(worlds, examples, later)
    if train_blocks == TRAIN_BLOCKS and sft_rows >= sum(SFT_QUOTAS.values()):
        if (balance["first_post_v_or"] != dict(keep_0=64, rebind_0=64, rebind_1=64)
                or balance["bank_b_global_lifts"] != 160
                or balance["bank_b_reconvergent_lifts"] != 160
                or balance["bank_b_receipt_patches_distinct"] != 16
                or balance["bank_b_receipt_patches_total"] < 32):
            raise ValueError(f"Incorrect Run 2.3 TRAIN balance: {balance}")
        for kind, total in (("or_rebind", 64), ("or_keep", 32), ("second_shock", 64)):
            if not coverage[f"complete_{kind}_spans"] == coverage[f"total_{kind}_worlds"] == total:
                raise ValueError(f"Incomplete TRAIN {kind} coverage: {coverage}")
    rows.extend(later)
    rows.extend(_recovery_bank(teacher, worlds, examples, corruptions, sizes["C"], rng, tokenizer))
    rng.shuffle(rows)
    alternate = set()
    if arm in ("hegel_o2o", "graph_cache"):
        eligible = [i for i, row in enumerate(rows) if row.alt_prompt_text]
        target = round(sft_rows * alt_view_fraction)
        if len(eligible) < target:
            raise ValueError("Insufficient equivalent alternate views for requested alt_view_fraction")
        alternate = set(rng.sample(eligible, target))
    else:
        alt_view_fraction = 0.0
    sft = tuple(replace(row, is_alt_view=i in alternate,
                        prompt_text=row.alt_prompt_text if i in alternate else row.prompt_text,
                        alt_prompt_text="", preference_category="", rejected_text="", extra_preferences=())
                for i, row in enumerate(rows))
    sample = verify_prefix_consistency(sft, tokenizer=tokenizer)
    audit.update(sft=sample, bank_counts=dict(Counter(r.bank for r in sft)),
                 bank_verbs={b: dict(Counter(_verb(r) for r in sft if r.bank == b)) for b in sizes},
                 recovery_counts=dict(Counter(r.corruption for r in sft if r.bank == "C")))

    mask = _G2aSyntaxMask(tokenizer)
    pairs = []
    for row in _sample_preferences(examples, pref_pairs, rng):
        chosen, rejected = row.action_text, row.rejected_text
        if chosen == rejected or not mask.accepts(chosen) or not mask.accepts(rejected):
            raise ValueError(f"Invalid preference for {row.world_id} t={row.t}: {chosen}, {rejected}")
        pairs.append(PreferencePair(arm, row.prompt_text, chosen, rejected,
                                    row.preference_category, row.world_id, row.t))
    audit["unique_preference_pairs"] = len({(p.prompt_text, p.chosen, p.rejected) for p in pairs})
    if audit["unique_preference_pairs"] != pref_pairs:
        raise ValueError("Duplicate Design-B preference pairs")
    provenance = dict(arm=arm, protocol=PROTOCOL, repair_mode=repair_mode,
                      renderer_version=RENDERER_VERSION, train_blocks=train_blocks,
                      world_count=audit["worlds"], cluster_count=audit["clusters"],
                      world_ids_sha256=audit["world_ids_sha256"], sft_rows=sft_rows,
                      pref_pairs=pref_pairs, alt_view_fraction=alt_view_fraction, seed=seed,
                      dataset_sha256=_rows_sha256(sft), preference_sha256=_rows_sha256(pairs),
                      **tokenizer_provenance(tokenizer))
    return G2aTrainingDatasets(arm, sft, tuple(pairs), audit, provenance)


def save_g2a_dataset(dataset: G2aTrainingDatasets, path: str | Path, *, repair_mode=None) -> None:
    """Write one manifest line, followed by the ordered SFT and Design-B rows."""
    mode = _check_mode(dataset.repair_mode if repair_mode is None else repair_mode)
    if mode != dataset.repair_mode or dataset.audit.get("repair_mode") != mode:
        raise ValueError("Dataset repair_mode mismatch")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    provenance = dict(dataset.provenance, dataset_sha256=dataset.dataset_sha256,
                      preference_sha256=dataset.preference_sha256)
    header = dict(protocol=PROTOCOL, repair_mode=mode, split=Split.TRAIN.value, arm=dataset.arm,
                  sft_rows=len(dataset.sft_rows), pref_pairs=len(dataset.preference_pairs),
                  dataset_sha256=provenance["dataset_sha256"],
                  preference_sha256=provenance["preference_sha256"],
                  provenance_sha256=sha256(_json_line(provenance).encode()).hexdigest(),
                  provenance=provenance, audit=dataset.audit)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(_json_line(header))
        for rows in (dataset.sft_rows, dataset.preference_pairs):
            stream.writelines(_json_line(vars(row)) for row in rows)


def load_g2a_dataset(path: str | Path, *, repair_mode=None) -> G2aTrainingDatasets:
    """Validate the provenance stamp, generator coverage and both ordered row digests."""
    with Path(path).open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if (not isinstance(header, dict) or header.get("protocol") != PROTOCOL
                or header.get("split") != Split.TRAIN.value or header.get("arm") not in NEURAL_ARMS
                or not isinstance(header.get("audit"), dict)
                or any(type(header.get(k)) is not int or header[k] < 0 for k in ("sft_rows", "pref_pairs"))):
            raise ValueError(f"Expected a {PROTOCOL} TRAIN dataset")
        mode = _check_mode(header.get("repair_mode"))
        if repair_mode is not None and mode != repair_mode:
            raise ValueError("Dataset repair_mode mismatch")
        p = header.get("provenance")
        if (not isinstance(p, dict)
                or header.get("provenance_sha256") != sha256(_json_line(p).encode()).hexdigest()):
            raise ValueError("Missing dataset provenance or provenance SHA-256 mismatch")
        if any(p.get(k) != header.get(k) for k in ("dataset_sha256", "preference_sha256")):
            raise ValueError("Dataset SHA-256 mismatch")
        def read_example():
            row = json.loads(stream.readline())
            row["extra_preferences"] = tuple(map(tuple, row.get("extra_preferences", ())))
            return NeuralExample(**row)

        sft = tuple(read_example() for _ in range(header["sft_rows"]))
        pairs = tuple(PreferencePair(**json.loads(stream.readline())) for _ in range(header["pref_pairs"]))
        if stream.readline():
            raise ValueError("Unexpected dataset rows")
    dataset = G2aTrainingDatasets(header["arm"], sft, pairs, header["audit"], p)
    verify_dataset_provenance(dataset, arm=dataset.arm, repair_mode=mode,
                              expected_train_blocks=p.get("train_blocks"),
                              expected_sft_rows=header["sft_rows"], expected_pref_pairs=header["pref_pairs"])
    return dataset


def main(argv=None):
    """Build a standalone TRAIN bank without importing the GPU training runner."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=NEURAL_ARMS, required=True)
    parser.add_argument("--repair-mode", choices=REPAIR_MODES, default="affine")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Local HF tokenizer directory (default: CPU byte count)")
    parser.add_argument("--train-blocks", type=int, default=TRAIN_BLOCKS)
    parser.add_argument("--sft-rows", type=int, default=sum(SFT_QUOTAS.values()))
    parser.add_argument("--pref-pairs", type=int, help="Default: 16 unique pairs per TRAIN block")
    parser.add_argument("--alt-view-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=0)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if options["tokenizer"] is not None:
        from transformers import AutoTokenizer

        options["tokenizer"] = AutoTokenizer.from_pretrained(options["tokenizer"], local_files_only=True)
    dataset = build_g2a_training_datasets(**options)
    save_g2a_dataset(dataset, path)


if __name__ == "__main__":
    main()
