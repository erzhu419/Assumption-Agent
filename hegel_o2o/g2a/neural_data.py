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
                           *, prior_gpu_hours=0.0) -> dict:
    """Price both Run 2 schedules at aggregate four-GPU rates, including time already spent."""
    if not all(map(_positive_finite, (b0_elapsed_seconds, sft_rows_per_sec,
                                      rloo_eps_per_sec, eval_eps_per_sec))):
        raise ValueError("B0 elapsed time and throughput rates must be finite and positive")
    if type(prior_gpu_hours) not in (int, float) or not 0 <= prior_gpu_hours <= float_info.max:
        raise ValueError("Prior GPU-hours must be finite and nonnegative")
    common_seconds = (B0_CANARIES_BUDGET * b0_elapsed_seconds + SFT_ROWS_BUDGET / sft_rows_per_sec
                      + (TOTAL_DIAG_EPISODES_BUDGET + DEV_EVAL_EPISODES_BUDGET) / eval_eps_per_sec)

    def hours(updates):
        # Four arms, each sampling four siblings of one full world and three single episodes.
        rloo_seconds = 4 * updates * 44 / rloo_eps_per_sec
        projected = prior_gpu_hours + 4 * (common_seconds + rloo_seconds) / 3600
        if not _positive_finite(projected):
            raise ValueError("Non-finite Run 2 projection")
        return projected

    return dict(gpu_hour_cap=GPU_HOUR_CAP, b0_canaries_budget=B0_CANARIES_BUDGET,
                sft_rows_budget=SFT_ROWS_BUDGET, diag_episodes_budget=TOTAL_DIAG_EPISODES_BUDGET,
                attribution_episodes_budget=ATTRIBUTION_DIAG_EPISODES_BUDGET,
                eval_episodes_budget=DEV_EVAL_EPISODES_BUDGET, prior_gpu_hours=prior_gpu_hours,
                projected_gpu_hours_full_16u=hours(16), projected_gpu_hours_scaled_8u=hours(8))


def _b0_budget_ok(report):
    try:
        expected = project_run2_gpu_hours(
            report.get("b0_projection_elapsed_seconds", report.get("elapsed_seconds")),
            report.get("sft_rows_per_sec"), report.get("sampled_episodes_per_sec"),
            report.get("eval_episodes_per_sec"), prior_gpu_hours=report.get("prior_gpu_hours"))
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
    return max(expected[key], report[key]) * factor <= GPU_HOUR_CAP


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
            return self._observe(k, release.query)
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
                                 "or_rebind", _wire("A"), "or_preservation")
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
                        return _Decision(lift, "second_shock", "global_reversal", patch, "second_shock")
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
                return self._preserve(k) or self._repair(k, measured, installed)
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
                syntax_accepted=count, max_prompt_tokens=maximum, illegal_actions=0, truncations=0)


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
                for kind, text in _corruptions(session, view, d):
                    corruptions[kind].append((len(rows), text))
            alt = _alternate_prompt(session, teacher, d, view)
            if d.preference:
                counterfactuals[len(rows)] = _rejected_return(session, teacher, d.rejected)
            rows.append(NeuralExample(arm, view.prompt_text, d.text, d.category, world.world_id,
                                      session.ep.t, alt_prompt_text=alt,
                                      preference_category=d.preference, rejected_text=d.rejected))
            turns = max(turns, session.model_decisions + 1)
        # The unmodified session is the exact chosen rollout. Scores influence
        # only preference eligibility, never a teacher action or SFT target.
        for i, rejected in counterfactuals.items():
            chosen = sum(score.task_b for score in session.world_scores[rows[i].t:])
            if rejected is None or chosen <= rejected:
                rows[i] = replace(rows[i], preference_category="", rejected_text="")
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


def _prefix_key(seed, family, world_id):
    return sha256(_wire(seed, family, world_id).encode()).digest()


def build_rloo_prefix_bank(arm, *, train_blocks=TRAIN_BLOCKS, seed=0, tokenizer=None,
                           repair_mode: str = "affine"):
    """Sample one state per represented critical category per TRAIN world."""
    teacher, bank = ArmTeacher(arm, repair_mode), []
    for world in train_worlds(train_blocks):
        _require_train(world)
        session = G2aNeuralSession(world, arm, tokenizer)
        commands, selected, counts, rngs = [], {}, Counter(), {}
        for d, view in _steps(session, teacher):
            families = []
            if session.ep.t == 0:
                families.append("commissioning")
            if d.prefix and d.prefix != "stopping":
                families.append(d.prefix)
            if session.ep.clamp is not None or d.text in (_SUBMIT.text, _wire("A")):
                families.append("d3_or_stopping")
            for family in families:
                if family not in rngs:
                    rngs[family] = Random(_prefix_key(seed, family, world.world_id))
                counts[family] += 1
                if rngs[family].randrange(counts[family]) == 0:
                    selected[family] = RlooPrefix(
                        arm, family, world, session.ep.t, view.prompt_text,
                        tuple(a for a, _ in session.journal), tuple(commands), tokenizer)
            commands.append(d.text)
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
        result[i::len(families)] = _cycle(pool, count)
    return tuple(result)


SFT_QUOTAS = dict(A=3072, B=4096, C=1024)
LATER_QUOTAS = dict(I=384, V=384, O=768, E=768, L=512, P=128, R=128, S=912, A=112)
RECOVERY_QUOTAS = dict(budget=256, probe=256, node=128, rebind=128, write=128, redundant=128)
PREF_QUOTAS = dict(localized=32, global_reversal=32, or_rebind=24,
                   twins=16, continuation=16, d3=8)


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
        for _, group in groupby(rows, key=lambda r: r.world_id):
            episode = list(group)
            stop = episode[-1]
            last = _verb(episode[-2]) if len(episode) > 1 else ""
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
        weights = {k: 2 if k in ("exhausted", "near") else 1 for k in stops}
        for kind, n in _scaled(weights, size - len(rows)).items():
            rng.shuffle(stops[kind])
            rows.extend(_cycle(stops[kind], n))
    return [replace(r, bank="A") for r in rows]


def _later_bank(examples, size, rng):
    """Select whole transition spans within paid episodes before filling verb quotas."""
    if not size:
        return []
    pools, spans = defaultdict(list), defaultdict(list)
    # Longest critical suffixes first. Shorter overlapping suffixes are fallback
    # candidates only, e.g. an O-L-S must not consume the tail of a paid comparison.
    patterns = ("EOEO[PL]S", "VOA", "EOVRR[PL]?S", "VRR[PL]?S", "EO[PL]S", "EOS", "O[PL]S", "[PL]S", "OS")
    for (_, t), group in groupby(examples, key=lambda r: (r.world_id, r.t)):
        if not t:
            continue
        episode = list(group)
        verbs = "".join(map(_verb, episode))
        for verb, row in zip(verbs, episode):
            pools[verb].append(row)
        for pattern in patterns:
            match = re.search(pattern + "$", verbs)
            if match:
                spans[pattern].append((match[0], episode[match.start():]))

    need = _scaled(LATER_QUOTAS, size)
    if examples[0].arm in ("hegel_o2o", "graph_cache"):
        # Indexed recall can eliminate later I/V. Transfer the shortfall evenly
        # to paired E/O comparisons so complete E->O transition spans stay intact.
        for verb in "IV":
            transfer = max(0, need[verb] - len(pools[verb]))
            need[verb] -= transfer
            half = transfer // 2
            need["E"] += half
            need["O"] += transfer - half

    selected, used = [], set()
    for pattern in patterns:
        pool = spans[pattern]
        rng.shuffle(pool)
        for verbs, span in pool:
            if used.isdisjoint(span) and all(need[v] >= n for v, n in Counter(verbs).items()):
                selected.extend(span)
                used.update(span)
                for v in verbs:
                    need[v] -= 1

    for v, n in need.items():
        pool = pools[v]
        rng.shuffle(pool)
        # Preserve both worlds of paired D3 trajectories above, but prefer
        # distinct prompts to duplicates for every residual slot.
        seen = {r.prompt_text for r in selected}
        fresh, duplicate = [], []
        for row in pool:
            if row not in used:
                (duplicate if row.prompt_text in seen else fresh).append(row)
                seen.add(row.prompt_text)
        selected.extend((fresh + duplicate)[:n])
        selected.extend(_cycle(pool, max(0, n - len(fresh) - len(duplicate))))
    return [replace(r, bank="B") for r in selected]


def _corruptions(session, view, decision):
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
    if ep.clamp is None and reply.spendable >= _PATCH:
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
    """Replay a native prefix, then fork one rejected call or paid re-inspection."""
    if not size:
        return []
    selected = defaultdict(list)
    for kind, count in _scaled(RECOVERY_QUOTAS, size).items():
        pool = candidates[kind]
        rng.shuffle(pool)
        for i, text in _cycle(pool, count):
            selected[i].append((kind, text))

    mask = _G2aSyntaxMask(tokenizer)
    rows = []
    by_id = {w.world_id: w for w in worlds}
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
                redundant = kind == "redundant"
                if redundant:
                    if (not mask.accepts(text) or not result.exec_valid or branch.had_rejection
                            or session.reply.remaining - branch.reply.remaining != INSPECT
                            or branch.memory.inspected != session.memory.inspected):
                        raise ValueError("Expected a paid re-inspection of a known dependency")
                elif result.exec_valid or not branch.had_rejection or _rejection_code(result.error) != kind:
                    raise ValueError(f"Unexpected {kind} rejection: {result.error}")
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
        k = row.preference_category
        if counts.get(k):
            pools[k].append(row)

    selected = []
    coverage = Counter()
    for k in sorted(counts, key=lambda k: len({r.world_id for r in pools[k]})):
        if not counts[k]:
            continue
        if not pools[k]:
            raise ValueError(f"No TRAIN candidates for {k!r}")
        rng.shuffle(pools[k])
        # Twins may share prefixes. Visit each distinct prompt before repeating
        # any, with ties favoring worlds underrepresented in earlier strata.
        pool = {r.prompt_text: r for r in pools[k]}
        rank = coverage.copy()
        ranked = []
        for row in pool.values():
            ranked.append((rank[row.world_id], row))
            rank[row.world_id] += 1
        ordered = [r for _, r in sorted(ranked, key=lambda item: item[0])]
        picked = _cycle(ordered, counts[k])
        coverage.update(r.world_id for r in picked)
        selected.extend(picked)
    rng.shuffle(selected)
    return selected


def build_g2a_training_datasets(arm, *, train_blocks=TRAIN_BLOCKS, sft_rows=8192,
                                pref_pairs=128, alt_view_fraction=0.10, seed=0,
                                tokenizer=None, repair_mode: str = "affine") -> G2aTrainingDatasets:
    """Sample only after certifying the full native TRAIN demonstrations."""
    if any(type(n) is not int or n < 0 for n in (sft_rows, pref_pairs)):
        raise ValueError("Dataset sizes must be nonnegative integers")
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    if not 0 <= alt_view_fraction <= 1:
        raise ValueError("Invalid alternate view fraction")
    rng = Random(seed)
    sizes = _scaled(SFT_QUOTAS, sft_rows)
    teacher = ArmTeacher(arm, repair_mode)
    worlds, corruptions = train_worlds(train_blocks), defaultdict(list)
    examples, audit = _collect(teacher, worlds, tokenizer, corruptions if sizes["C"] else None)
    rows = _commissioning_bank(examples, sizes["A"], rng)
    rows.extend(_later_bank(examples, sizes["B"], rng))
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
                        alt_prompt_text="", preference_category="", rejected_text="")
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
    if (train_blocks == TRAIN_BLOCKS and pref_pairs <= sum(PREF_QUOTAS.values())
            and audit["unique_preference_pairs"] != pref_pairs):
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
        sft = tuple(NeuralExample(**json.loads(stream.readline())) for _ in range(header["sft_rows"]))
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
    parser.add_argument("--pref-pairs", type=int, default=sum(PREF_QUOTAS.values()))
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
