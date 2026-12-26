"""TRAIN-only public teachers, replayable prefixes and balanced offline datasets."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random

from hegel_o2o.manifest import SplitCustodyError

from .generator import generate_worlds
from .neural_protocol import (
    G2aNeuralSession, MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS,
    NEURAL_ARMS, RENDERER_VERSION, _G2aSyntaxMask, render_prompt, token_count,
    tokenizer_provenance, validate_g2a_turn_tokens, visible_memory,
)
from .types import (
    H, INSPECT, LIFT, PATCH, PROBE, REBIND, VERIFY, Action, PersistentWorldSpec, Split,
)


TRAIN_BLOCKS = 8
TRAIN_DIAG_BLOCK = 8
_PATCH, _LIFT = PATCH + VERIFY, LIFT + VERIFY


def _require_train(world):
    if world.split is not Split.TRAIN:
        raise SplitCustodyError("Offline supervision is restricted to TRAIN")


def train_worlds(train_blocks=TRAIN_BLOCKS):
    if type(train_blocks) is not int or not 1 <= train_blocks <= TRAIN_BLOCKS:
        raise ValueError("Expected between one and eight TRAIN blocks")
    worlds = generate_worlds(Split.TRAIN, 64 * train_blocks)
    for world in worlds:
        _require_train(world)
    return worlds


def _world_ids_sha256(ids):
    """Canonical TRAIN coverage is sorted world IDs separated by a single LF."""
    return sha256("\n".join(sorted(ids)).encode()).hexdigest()


@lru_cache(maxsize=TRAIN_BLOCKS)
def _train_coverage(blocks):
    worlds = train_worlds(blocks)
    return frozenset(w.world_id for w in worlds), len({w.cluster_id for w in worlds})


def train_diag_worlds():
    worlds = generate_worlds(Split.TRAIN, 64 * (TRAIN_DIAG_BLOCK + 1))[-64:]
    for world in worlds:
        _require_train(world)
    return worlds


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

    def __init__(self, arm):
        if arm not in NEURAL_ARMS:
            raise ValueError(f"Unknown neural arm {arm}")
        self.arm = arm

    def _decision_and_view(self, session, *, memory_override=None):
        if session.arm != self.arm:
            raise ValueError("Teacher and memory arm differ")
        view = visible_memory(session, memory_override=memory_override)
        decision = _Policy(session.ep, view, session.reply.spendable, view.receipts, self.arm).decide()
        return decision, view

    def decide(self, session):
        return self._decision_and_view(session)[0]

    def __call__(self, session):
        return self.decide(session).text


class _Policy:
    """Recompute the next decision from visible evidence, including partially traced paths."""

    def __init__(self, ep, memory, spendable, receipts, arm):
        self.ep, self.m, self.free = ep, memory, spendable
        self.receipts, self.arm = receipts, arm
        self.indexed = arm in ("graph_cache", "hegel_o2o")
        self.x = ep.query
        self.nodes = {n.node_id: n for n in ep.nodes}
        self.probes = {(p.node_id, p.query): i for i, p in enumerate(ep.probes) if not p.aggregate}
        self.sensors = sorted(k for k, q in self.probes if q == self.x)
        self.demand = sorted(ep.obligations, key=lambda o: -o.weight)
        self.twin = len(self.sensors) == 2 and len(self.demand) == 2

    def _observe(self, key, q, category="evidence", prefix=""):
        return _Decision(_wire("O", self.probes[key, q]), category, prefix=prefix)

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
        a = (y - r) / (release.query - ell)
        return _Decision(_wire("L", _id(k), str(a), str(r - a * ell)), "first_repair",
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
            return _Decision(_wire("P", _id(k), str(self.nodes[k].scale * self.x
                                                    + self.nodes[k].offset)), "commissioning")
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

    def _repair(self, k, y, installed, prediction, *, slope=None):
        b = self.nodes[k].offset
        if slope is None:
            slope = (y - b) / self.x
        lift = _wire("L", _id(k), str(slope), str(b))
        patch = _wire("P", _id(k), str(y))
        if installed:
            witness = next((p for p in self.ep.probes if p.node_id == k and p.query != self.x), None)
            if witness:
                z = self.m.observations.get((k, witness.query))
                if z is None and self.free >= witness.cost + _PATCH:
                    return self._observe(k, witness.query, "second_shock", "second_shock")
                if z is not None:
                    expected = (prediction - b) * witness.query / self.x + b
                    if z == expected:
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
            return self._repair(k, y, False, node.scale * self.x + node.offset, slope=slope)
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
            prediction = self.m.evaluations.get((k, self.x))
            if installed and prediction is None:
                return _Decision(_wire("E", _id(k)), "evidence")
            if prediction is None:
                prediction = self.nodes[k].scale * self.x + self.nodes[k].offset
            measured = self.m.observations.get((k, self.x))
            if measured is None:
                if self.free < PROBE:
                    break
                return self._observe(k, self.x, prefix="twins" if self.twin else "")
            if measured != prediction:
                return self._preserve(k) or self._repair(k, measured, installed, prediction)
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


def collect_teacher_examples(arm, *, train_blocks=TRAIN_BLOCKS, tokenizer=None):
    worlds = train_worlds(train_blocks)
    teacher, rows = ArmTeacher(arm), []
    total_a = total_b = F()
    episodes = calls = turns = 0
    for world in worlds:
        session = G2aNeuralSession(world, arm, tokenizer)
        counterfactuals = {}
        for d, view in _steps(session, teacher):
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
    audit.update(worlds=len(worlds), clusters=len({w.cluster_id for w in worlds}),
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


def build_rloo_prefix_bank(arm, *, train_blocks=TRAIN_BLOCKS, seed=0, tokenizer=None):
    """Sample one state per represented critical category per TRAIN world."""
    teacher, rng, bank = ArmTeacher(arm), Random(seed), []
    for world in train_worlds(train_blocks):
        session = G2aNeuralSession(world, arm, tokenizer)
        commands, selected, counts = [], {}, Counter()
        for d, view in _steps(session, teacher):
            if d.prefix:
                counts[d.prefix] += 1
                if rng.randrange(counts[d.prefix]) == 0:
                    selected[d.prefix] = RlooPrefix(
                        arm, d.prefix, world, session.ep.t, view.prompt_text,
                        tuple(a for a, _ in session.journal), tuple(commands), tokenizer)
            commands.append(d.text)
        bank.extend(selected.values())
    rng.shuffle(bank)
    return tuple(bank)


SFT_QUOTAS = dict(commissioning=448, evidence=320, first_repair=320,
                  second_shock=384, or_preservation=288, terminal=288)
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
    def dataset_sha256(self):
        return _rows_sha256(self.sft_rows)

    @property
    def preference_sha256(self):
        return _rows_sha256(self.preference_pairs)


def verify_dataset_provenance(dataset, *, arm, expected_train_blocks=TRAIN_BLOCKS,
                              expected_sft_rows=2048, expected_pref_pairs=128,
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
    expected = dict(arm=arm, renderer_version=RENDERER_VERSION, train_blocks=expected_train_blocks,
                    world_count=len(ids), cluster_count=clusters, world_ids_sha256=_world_ids_sha256(ids),
                    sft_rows=expected_sft_rows, pref_pairs=expected_pref_pairs)
    if expected_tokenizer_sha256 is not None:
        expected["tokenizer_sha256"] = expected_tokenizer_sha256
    if expected_chat_template_sha256 is not None:
        expected["chat_template_sha256"] = expected_chat_template_sha256
    for k, value in expected.items():
        if type(p.get(k)) is not type(value) or p[k] != value:
            raise ValueError(f"TRAIN dataset provenance mismatch for {k}")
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
    expected_alt = round(len(sft) * fraction) if arm in ("hegel_o2o", "graph_cache") else 0
    if sum(row.is_alt_view for row in sft) != expected_alt:
        raise ValueError("Dataset alternate views disagree with alt_view_fraction")
    # Production quotas cover the entire population. A scaled sample can be smaller.
    if len(sft) >= sum(SFT_QUOTAS.values()) and {r.world_id for r in sft} != ids:
        raise ValueError("Incomplete TRAIN world coverage in full SFT bank")
    return p


def _balanced_sample(examples, quotas, size, rng, *, preference=False):
    """Use largest remainders for scaled runs, then cover scarce strata first."""
    total = sum(quotas.values())
    counts = {k: size * n // total for k, n in quotas.items()}
    order = sorted(quotas, key=lambda k: size * quotas[k] % total, reverse=True)
    for k in order[:size - sum(counts.values())]:
        counts[k] += 1

    pools = defaultdict(list)
    for row in examples:
        k = row.preference_category if preference else row.category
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
        cycles, tail = divmod(counts[k], len(ordered))
        picked = ordered * cycles + ordered[:tail]
        coverage.update(r.world_id for r in picked)
        selected.extend(picked)
    rng.shuffle(selected)
    return selected


def build_g2a_training_datasets(arm, *, train_blocks=TRAIN_BLOCKS, sft_rows=2048,
                                pref_pairs=128, alt_view_fraction=0.10, seed=0,
                                tokenizer=None) -> G2aTrainingDatasets:
    """Sample only after certifying the full native TRAIN demonstrations."""
    if any(type(n) is not int or n < 0 for n in (sft_rows, pref_pairs)):
        raise ValueError("Dataset sizes must be nonnegative integers")
    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    if not 0 <= alt_view_fraction <= 1:
        raise ValueError("Invalid alternate view fraction")
    examples, audit = collect_teacher_examples(arm, train_blocks=train_blocks, tokenizer=tokenizer)
    rng = Random(seed)
    rows = _balanced_sample(examples, SFT_QUOTAS, sft_rows, rng)
    alternate = set()
    if arm in ("hegel_o2o", "graph_cache"):
        eligible = [i for i, row in enumerate(rows) if row.alt_prompt_text]
        target = round(sft_rows * alt_view_fraction)
        if len(eligible) < target:
            # High exposure settings can exhaust the compatible rows of the
            # first sample. Preserve quotas by resampling from verified views.
            rows = _balanced_sample((r for r in examples if r.alt_prompt_text), SFT_QUOTAS, sft_rows, rng)
            eligible = range(len(rows))
        alternate = set(rng.sample(eligible, target))
    sft = tuple(replace(row, is_alt_view=i in alternate,
                        prompt_text=row.alt_prompt_text if i in alternate else row.prompt_text,
                        alt_prompt_text="", preference_category="", rejected_text="")
                for i, row in enumerate(rows))
    verify_prefix_consistency(sft, tokenizer=tokenizer)

    mask = _G2aSyntaxMask(tokenizer)
    pairs = []
    for row in _balanced_sample(examples, PREF_QUOTAS, pref_pairs, rng, preference=True):
        chosen, rejected = row.action_text, row.rejected_text
        if chosen == rejected or not mask.accepts(chosen) or not mask.accepts(rejected):
            raise ValueError(f"Invalid preference for {row.world_id} t={row.t}: {chosen}, {rejected}")
        pairs.append(PreferencePair(arm, row.prompt_text, chosen, rejected,
                                    row.preference_category, row.world_id, row.t))
    provenance = dict(arm=arm, renderer_version=RENDERER_VERSION, train_blocks=train_blocks,
                      world_count=audit["worlds"], cluster_count=audit["clusters"],
                      world_ids_sha256=audit["world_ids_sha256"], sft_rows=sft_rows,
                      pref_pairs=pref_pairs, alt_view_fraction=alt_view_fraction, seed=seed,
                      dataset_sha256=_rows_sha256(sft), preference_sha256=_rows_sha256(pairs),
                      **tokenizer_provenance(tokenizer))
    return G2aTrainingDatasets(arm, sft, tuple(pairs), audit, provenance)


def save_g2a_dataset(dataset: G2aTrainingDatasets, path: str | Path) -> None:
    """Write one manifest line, followed by the ordered SFT and Design-B rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    provenance = dict(dataset.provenance, dataset_sha256=dataset.dataset_sha256,
                      preference_sha256=dataset.preference_sha256)
    header = dict(protocol="g2a_v1", split=Split.TRAIN.value, arm=dataset.arm,
                  sft_rows=len(dataset.sft_rows), pref_pairs=len(dataset.preference_pairs),
                  dataset_sha256=provenance["dataset_sha256"],
                  preference_sha256=provenance["preference_sha256"],
                  provenance_sha256=sha256(_json_line(provenance).encode()).hexdigest(),
                  provenance=provenance, audit=dataset.audit)
    with path.open("w", encoding="utf-8") as stream:
        stream.write(_json_line(header))
        for rows in (dataset.sft_rows, dataset.preference_pairs):
            stream.writelines(_json_line(vars(row)) for row in rows)


def load_g2a_dataset(path: str | Path) -> G2aTrainingDatasets:
    """Validate the provenance stamp, generator coverage and both ordered row digests."""
    with Path(path).open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if (not isinstance(header, dict) or header.get("protocol") != "g2a_v1"
                or header.get("split") != Split.TRAIN.value or header.get("arm") not in NEURAL_ARMS
                or not isinstance(header.get("audit"), dict)
                or any(type(header.get(k)) is not int or header[k] < 0 for k in ("sft_rows", "pref_pairs"))):
            raise ValueError("Expected a g2a_v1 TRAIN dataset")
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
    verify_dataset_provenance(dataset, arm=dataset.arm, expected_train_blocks=p.get("train_blocks"),
                              expected_sft_rows=header["sft_rows"], expected_pref_pairs=header["pref_pairs"])
    return dataset
