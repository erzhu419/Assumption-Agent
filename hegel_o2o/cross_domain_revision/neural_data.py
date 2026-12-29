"""Realizable TRAIN supervision, token coverage and independent DEV pin interventions."""

from __future__ import annotations

import json
from array import array
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from itertools import islice, product
from pathlib import Path
from random import Random

from .. import _g1_training as training
from ..g2a_v3.neural_protocol import tokenizer_provenance
from . import certify, interventions, memory
from .families import generate_train_worlds, generate_xpsr96_worlds
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, NEURAL_ARMS, PROD_WORLD_SIZE, PROTOCOL, XpsrNeuralSession,
    encode_xpsr_action, encode_xpsr_prompt, validate_xpsr_turn_tokens,
)
from .neutral_env import NeutralRevisionEnv, common_prefix, run_episode
from .teachers import CurrentSafeTeacher, GenericPublicTeacher, HegelPublicTeacher
from .types import DOMAINS, H, MAX_ATTEMPTS_PER_EPISODE, SHOCKS


def arm_teacher(arm):
    if arm not in NEURAL_ARMS:
        raise ValueError("Unknown XPSR arm")
    return {"hegel": HegelPublicTeacher, "generic": GenericPublicTeacher,
            "current": CurrentSafeTeacher}[arm]()


def dataset_path(directory, arm):
    if arm not in NEURAL_ARMS:
        raise ValueError("Unknown XPSR arm")
    return Path(directory) / f"xpsr96_{arm}_sft.json"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return sha256(_json(value).encode()).hexdigest()


def _train_worlds(n_parents, seed):
    train = generate_train_worlds(n_parents, seed)
    dev = generate_xpsr96_worlds()
    if (any(w.split != "xpsr_train" or w.domain not in DOMAINS for w in train)
            or any(certify._custody(dev, train)["train_overlap"].values())):
        raise ValueError("TRAIN/DEV custody violation")
    return train


class _BytePairs:
    """Lossless offline proxy for long JSON programs. Never qualifies a model."""

    eos_token_id = 65536 + 256

    @staticmethod
    def encode(text, *, add_special_tokens=False):
        data = text.encode("utf-8")
        ids = [a * 256 + b for a, b in zip(data[::2], data[1::2])]
        if len(data) % 2:
            ids.append(65536 + data[-1])
        return ids


def _teacher_rows(env, teacher):
    w = env.world
    while env.t < H:
        prompt = env.prompt(teacher.arm)
        wire = teacher.act(prompt)
        row = dict(prompt_text=prompt, action_text=json.dumps(wire, separators=(",", ":")),
                   domain=w.domain, shock=w.shock, parent_id=w.parent_id, world_id=w.world_id,
                   t=env.t, scope=env.scope, verb=wire[0])
        if not env.step(wire).accepted:
            raise ValueError("Teacher action rejected by neutral host")
        yield row


def _stage(row):
    if row["scope"] == "-":
        return "legacy"
    return "discovery" if row["t"] < 5 else "recall"


def _stratified(rows, count, rng):
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[r["domain"], r["shock"], _stage(r)][r["t"], r["verb"]].append(r)
    n_legacy = min(count, sum(r["scope"] == "-" for r in rows), max(384, count // 10))
    quotas = Counter()
    # 3 and 4 are coprime. Each twelve draws visit every domain/shock pair
    # once. Reverse the two active stages on the next pass through the pairs.
    period = len(DOMAINS) * len(SHOCKS)
    for i in range(count):
        j = i - n_legacy
        stage = "legacy" if j < 0 else ("discovery", "recall")[(j + j // period) % 2]
        quotas[DOMAINS[i % len(DOMAINS)], SHOCKS[i % len(SHOCKS)], stage] += 1

    selected = []
    for cell, quota in quotas.items():
        # A clean L occurs only during discovery. CurrentSafe never emits R.
        # Apportion within each cell over the realizable (t, verb) pairs.
        groups = list(cells[cell].values())
        rng.shuffle(groups)
        base, extra = divmod(quota, len(groups))
        for i, group in enumerate(groups):
            n = base + (i < extra)
            if n > len(group):
                raise ValueError("Too few TRAIN parents for the requested balanced bank")
            selected.extend(rng.sample(group, n))
    rng.shuffle(selected)
    return selected


def _counts(rows):
    return {key + "_counts": dict(Counter(r[key] for r in rows))
            for key in ("domain", "shock", "verb")}


def _conflicts(rows):
    labels = {}
    return sum(labels.setdefault(r["prompt_text"], r["action_text"]) != r["action_text"]
               for r in rows)


class _TokenAudit:
    """Memoize repeated public inputs locally for the duration of a bank or preflight."""

    def __init__(self, tokenizer):
        # Keep a full TRAIN block of sibling prompts in compact storage. The
        # three teacher runs and both stress schedules share many exact inputs.
        @lru_cache(8192)
        def prompt(text):
            return array("I", encode_xpsr_prompt(tokenizer, text)[1])

        self.prompt = prompt
        self.action = lru_cache(1024)(lambda text: encode_xpsr_action(tokenizer, text))
        self.max_prompt = self.max_action = self.max_total = 0

    def add(self, row, *, record=True):
        prefix = self.prompt(row["prompt_text"])
        actor = self.action(row["action_text"])
        validate_xpsr_turn_tokens(prefix, actor)
        if record:
            self.max_prompt = max(self.max_prompt, len(prefix))
            self.max_action = max(self.max_action, len(actor))
            self.max_total = max(self.max_total, len(prefix) + len(actor))

    def report(self):
        return dict(max_prompt_tokens=self.max_prompt, max_action_tokens=self.max_action,
                    max_total_tokens=self.max_total)


def build_xpsr_sft_dataset(arm, *, n_parents_per_domain=32, sft_rows=4096, seed=1001,
                           tokenizer=None):
    if type(seed) is not int or type(sft_rows) is not int or sft_rows < 1:
        raise ValueError("Invalid XPSR TRAIN schedule")
    teacher = arm_teacher(arm)
    worlds = _train_worlds(n_parents_per_domain, seed)
    ids = sorted(w.world_id for w in worlds)
    if tokenizer is None:
        tokenizer = _BytePairs()
    provenance = tokenizer_provenance(tokenizer)
    if isinstance(tokenizer, _BytePairs):
        provenance["codec"] = "utf8_pairs_v1"
    turns = [r for w in worlds for r in _teacher_rows(NeutralRevisionEnv(w), teacher)]
    conflicts = _conflicts(turns)
    if conflicts:
        raise ValueError("Conflicting public teacher actions")
    if sft_rows > len(turns):
        raise ValueError("Requested more TRAIN turns than available")
    rng = Random(f"xpsr96-sft-{seed}-{arm}-{sft_rows}")
    rows = _stratified(turns, sft_rows, rng)
    audit = _TokenAudit(tokenizer)
    # Audit every generated turn. Report lengths for the selected bank.
    selected = {r["prompt_text"] for r in rows}
    for row in turns:
        audit.add(row, record=row["prompt_text"] in selected)
    data = dict(protocol=PROTOCOL, split="xpsr_train", arm=arm, tokenizer=provenance,
                n_parents_per_domain=n_parents_per_domain, seed=seed, sft_rows=sft_rows,
                world_ids=ids, world_ids_sha256=_digest(ids), rows=rows, conflicts=conflicts,
                **audit.report(), **_counts(rows))
    return dict(data, dataset_sha256=_digest(data))


def validate_xpsr_dataset(dataset):
    """Bind the bytes, row labels and split to a reproducible TRAIN population."""
    if (not isinstance(dataset, dict) or dataset.get("protocol") != PROTOCOL
            or dataset.get("arm") not in NEURAL_ARMS or dataset.get("split") != "xpsr_train"
            or dataset.get("conflicts") != 0 or type(dataset.get("seed")) is not int
            or dataset.get("dataset_sha256") != _digest(
                {k: v for k, v in dataset.items() if k != "dataset_sha256"})):
        raise ValueError("Invalid XPSR TRAIN bank or dataset SHA-256")
    worlds = _train_worlds(dataset["n_parents_per_domain"], dataset["seed"])
    indexed = {w.world_id: w for w in worlds}
    rows = dataset["rows"]
    if (dataset["world_ids"] != sorted(indexed)
            or dataset["world_ids_sha256"] != _digest(sorted(indexed))
            or not rows or dataset["sft_rows"] != len(rows) or _conflicts(rows)
            or any(dataset[k] != v for k, v in _counts(rows).items())):
        raise ValueError("Invalid XPSR TRAIN coverage")
    for r in rows:
        w = indexed.get(r["world_id"])
        t = r["t"]
        if (w is None or type(t) is not int or t not in range(H)
                or (r["domain"], r["parent_id"], r["shock"], r["scope"])
                != (w.domain, w.parent_id, w.shock, w.spec.episodes[t].scope)):
            raise ValueError("Row outside the specified TRAIN population")


def save_xpsr_dataset(dataset, path):
    validate_xpsr_dataset(dataset)
    with training.atomic_file(path) as tmp:
        tmp.write_text(_json(dataset) + "\n", encoding="utf-8")


def load_xpsr_dataset(path):
    dataset = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_xpsr_dataset(dataset)
    return dataset


class _Preflight(_TokenAudit):
    """Coverage callbacks for the certified repeated and 6O+6A stress schedules."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer)

        @lru_cache(32768)
        def count(text):
            ids = tokenizer.encode(text, add_special_tokens=False)
            return len(getattr(ids, "ids", ids))

        self.count = count
        self.stress_worlds = Counter()
        self.overhead = len(self.prompt("M S")) - count("M S")
        self.reachable = self.stress_max = 0

    def check_bounds(self, world):
        bound = memory.reachable_token_bounds(world, self.count)
        longest = max(bound["prompt"].values()) + self.overhead
        validate_xpsr_turn_tokens(range(longest), range(MAX_NEW_TOKENS))
        self.reachable = max(self.reachable, longest)

    def stress_turn(self, env, case):
        for arm in NEURAL_ARMS:
            prefix = self.prompt(env.prompt(arm))
            validate_xpsr_turn_tokens(prefix, range(MAX_NEW_TOKENS))
            self.max_prompt = max(self.max_prompt, len(prefix))
            if case == "bounded_max":
                self.stress_max = max(self.stress_max, len(prefix))


def _shard_rank(shard):
    rank, size = (0, 1) if shard is None else shard
    if type(rank) is not int or type(size) is not int or not 0 <= rank < size:
        raise ValueError("Invalid XPSR shard")
    return rank, size


def _ordered_shards(shards):
    parts = sorted(shards, key=lambda part: part["shard"])
    if not parts or any(part["shard"] != (i, len(parts)) for i, part in enumerate(parts)):
        raise ValueError("Incomplete or duplicate XPSR shards")
    return parts


def preflight_xpsr_tokenizer(tokenizer, *, seed=1001, shard: tuple[int, int] | None = None):
    rank, size = _shard_rank(shard)
    train, dev = _train_worlds(32, seed), generate_xpsr96_worlds()
    train, dev = train[rank::size], dev[rank::size]
    audit = _Preflight(tokenizer)
    for w in (*train, *dev):
        for arm in NEURAL_ARMS:
            env = NeutralRevisionEnv(w)
            for row in _teacher_rows(env, arm_teacher(arm)):
                audit.add(row)
            if arm == "hegel" and not certify._stress_trajectories(w, env.outcomes, audit):
                raise ValueError("Failed to replay a certified XPSR stress schedule")
    # The second probe is unique to the repeated-admission stress schedule.
    for text in ('["O","T",2]', '["I","T"]', '["A"]'):
        audit.max_action = max(audit.max_action, len(audit.action(text)))
    reserved = max(audit.reachable, audit.max_prompt) + MAX_NEW_TOKENS
    complete = audit.stress_worlds == {"xpsr_train": len(train), "xpsr96_dev": len(dev)}
    report = dict(passed=complete and reserved <= MAX_MODEL_WINDOW and audit.stress_max > 0,
                  train_worlds=len(train), dev_worlds=len(dev), prompt_overflows=0,
                  bounded_max_worlds=sum(audit.stress_worlds.values()), bounded_max_tokens=audit.stress_max,
                  max_reachable_tokens=audit.reachable, max_reserved_tokens=reserved,
                  template_overhead_tokens=audit.overhead, **audit.report())
    if shard is not None:
        report["shard"] = shard
    return report


def merge_preflight_shards(shards):
    """Combine disjoint world counts and worst-case token lengths in the serial report format."""
    parts = _ordered_shards(shards)
    if len({p["template_overhead_tokens"] for p in parts}) != 1:
        raise ValueError("Tokenizer template overhead differs across ranks")
    report = dict(parts[0])
    del report["shard"]
    report["passed"] = all(p["passed"] is True for p in parts)
    for key in ("train_worlds", "dev_worlds", "prompt_overflows", "bounded_max_worlds"):
        report[key] = sum(p[key] for p in parts)
    for key in ("bounded_max_tokens", "max_reachable_tokens", "max_reserved_tokens",
                "max_prompt_tokens", "max_action_tokens", "max_total_tokens"):
        report[key] = max(p[key] for p in parts)
    return report


def generic_stress_prompts(tokenizer, width: int) -> list[str]:
    """Select the longest DEV histories at the S/A constraint with both logs full."""
    worlds = generate_xpsr96_worlds()
    if type(width) is not int or not 1 <= width <= len(worlds):
        raise ValueError("Invalid DEV stress batch width")
    teacher = CurrentSafeTeacher()
    prompts = []
    for world in worlds:
        env = common_prefix(world, 5)
        # Buy fresh evidence at both recalls. Reserve two observations and
        # two admissions for the current episode so both readings are visible.
        while env.t < H - 1:
            if not run_episode(env, teacher).delivery:
                raise ValueError("Failed to construct the DEV recall prefix")
        if not env.step(["O", env.scope, 1]).accepted:
            raise ValueError("Missing identifying probe")
        write = teacher.act(env.prompt(teacher.arm))
        actions = [write, ["O", env.scope, 2], write]
        actions.extend(["R", env.scope, i % 2] for i in range(MAX_ATTEMPTS_PER_EPISODE - 4))
        if (not all(env.step(cmd).accepted for cmd in actions)
                or len(env.events) != MAX_ATTEMPTS_PER_EPISODE
                or Counter(r["kind"] for r in env.fact_log) != {"OBS": 6, "ADM": 6}):
            raise ValueError("Incomplete Generic 6O+6A stress history")
        prompts.append(env.prompt("generic"))
    prompts.sort(key=lambda p: len(encode_xpsr_prompt(tokenizer, p)[1]), reverse=True)
    return prompts[:width]


def select_pin_orbit_anchors(worlds=None):
    dev = generate_xpsr96_worlds()
    if worlds is not None and Counter(worlds) != Counter(dev):
        raise ValueError("The pin orbit requires the exact XPSR-96 DEV population")
    return tuple(w for w in dev if w.shock == SHOCKS[(4*w.spec.b + 2*w.spec.x + w.spec.y) % 4])


@dataclass(frozen=True)
class PinOrbitTask:
    anchor_world_id: str
    domain: str
    parent_id: str
    shock: str
    t: int
    flips: tuple[int, ...]
    expected_first_verb: str
    active_flipped: bool
    alternate_flipped: bool
    peer_flipped: tuple[int, int]
    prepared_env: NeutralRevisionEnv


def _flip_history(env, flips):
    """Use the certified physical pin intervention, expressed in focal-role order."""
    spec, k = env.world.spec, env.scope
    j = env.bound[k]
    indices = [spec.slot_index(k, j), spec.slot_index(k, 1 - j)]
    indices += [i for i in range(4) if i not in indices]
    versions = {}
    for i, flip in zip(indices, flips, strict=True):
        live = env.live[i]
        alphabet = spec.alphabet[:2] if i < 2 else spec.alphabet[2:]
        versions[spec.display_ids[i]] = interventions._opposite(live, alphabet) if flip else live
    branch = deepcopy(env)
    # Keep flat records in the same displayed order as the clean prefix.
    for event in branch.fact_log:
        event["versions"] = {name: versions[name] for name in spec.display_ids}
    branch.certificates = [
        replace(r, pins=tuple(versions[spec.display_ids[spec.slot_index(r.scope, slot)]]
                              for slot in (0, 1)))
        for r in branch.certificates
    ]
    return branch


def _shard_block(items, shard):
    rank, size = _shard_rank(shard)
    return items[len(items) * rank // size:len(items) * (rank + 1) // size]


def build_pin_orbit_tasks(worlds=None, *, shard=None):
    """One independently prepared prefix per task. The first two bits target T at 5, Q at 6."""
    tasks = []
    for w in _shard_block(select_pin_orbit_anchors(worlds), shard):
        for t in (5, 6):
            env = common_prefix(w, t)
            for flips in product((0, 1), repeat=4):
                active, alternate, *peer = flips
                expected = "W" if not active else "O" if alternate else "R"
                tasks.append(PinOrbitTask(w.world_id, w.domain, w.parent_id, w.shock, t, flips,
                                          expected, bool(active), bool(alternate), tuple(peer),
                                          _flip_history(env, flips)))
    return tuple(tasks)


@lru_cache(maxsize=1)
def _teacher_actions(shard=None):
    """Keep each trajectory intact, in the order supplied to the nine rollouts."""
    worlds = generate_xpsr96_worlds()
    tasks = build_pin_orbit_tasks(worlds, shard=shard)
    worlds = _shard_block(worlds, shard)
    rollouts = defaultdict(list)

    def play(session, teacher, end):
        actions = []
        while session.env.t < end:
            if session.needs_terminal_constraint():
                raise ValueError("Teacher exceeded the decision budget")
            wire = _json(teacher.act(session.prompt()))
            actions.append(wire)
            session.step(wire)
        return tuple(actions)

    for arm in NEURAL_ARMS:
        teacher = arm_teacher(arm)
        for world in worlds:
            ordinary = XpsrNeuralSession(world, arm)
            prefix = play(ordinary, teacher, 5)
            if arm == "hegel":
                fork = XpsrNeuralSession(world, arm, env=deepcopy(ordinary.env),
                                         control_mode="permute_hegel_payloads")
                rollouts[arm, "permuted"].append(play(fork, teacher, H))
            rollouts[arm, "ordinary"].append(prefix + play(ordinary, teacher, H))
            restored = XpsrNeuralSession(world, arm, env=common_prefix(world, 6))
            rollouts[arm, "restored_t6"].append(play(restored, teacher, 7))
        if arm in ("hegel", "generic"):
            for task in tasks:
                env = deepcopy(task.prepared_env)
                session = XpsrNeuralSession(env.world, arm, env=env)
                rollouts[arm, "pin_orbit"].append(play(session, teacher, task.t + 1))
    return tuple((battery, tuple(paths)) for (_, battery), paths in rollouts.items())


def _rank_workload(paths, width):
    """Refill completed trajectories between decisions, as in neural_eval._rollout."""
    pending, live = iter(paths), []
    forwards = batches = 0
    while True:
        live.extend(islice(pending, width - len(live)))
        if not live:
            return forwards, batches
        # Prefill produces token one. Subsequent forwards stop at the last EOS.
        forwards += max(path[0] for path in live)
        batches += 1
        live = [path[1:] for path in live if len(path) > 1]


def _teacher_budget(rollouts, eval_batch_size, world_size):
    if any(type(n) is not int or n < 1 for n in (eval_batch_size, world_size)):
        raise ValueError("Invalid teacher budget batch or world size")
    episodes = dict(ordinary=H, restored_t6=1, pin_orbit=1, permuted=H - 5)
    counts = {name: dict(episodes=0, turns=0, actor_tokens=0, slowest_rank_prefill_batches=0,
                         slowest_rank_decode_steps=0, slowest_rank_forward_steps=0)
              for name in episodes}
    for battery, paths in rollouts:
        stats = counts[battery]
        stats["episodes"] += episodes[battery] * len(paths)
        stats["turns"] += sum(map(len, paths))
        stats["actor_tokens"] += sum(map(sum, paths))
        # A gather ends each rollout. Its slowest rank may differ across arms.
        forwards, batches = max(_rank_workload(paths[rank::world_size], eval_batch_size)
                                for rank in range(min(world_size, len(paths))))
        stats["slowest_rank_prefill_batches"] += batches
        stats["slowest_rank_decode_steps"] += forwards - batches
        stats["slowest_rank_forward_steps"] += forwards
    totals = {key: sum(cell[key] for cell in counts.values()) for key in counts["ordinary"]}
    return dict(totals, by_battery=counts)


def teacher_length_shard(tokenizer, *, shard: tuple[int, int]):
    """Replay contiguous blocks of worlds and pin anchors, sharing each ordinary/fork prefix."""
    action = _TokenAudit(tokenizer).action
    rollouts = [(battery, [tuple(len(action(wire)) for wire in path) for path in paths])
                for battery, paths in _teacher_actions(shard)]
    return dict(shard=shard, rollouts=rollouts)


def merge_teacher_budget_shards(shards, eval_batch_size=16, world_size=PROD_WORLD_SIZE) -> dict:
    """Restore each rollout's original ordering before pricing rank-strided evaluation."""
    parts = _ordered_shards(shards)

    def lengths():
        for rollout in zip(*(p["rollouts"] for p in parts), strict=True):
            batteries, blocks = zip(*rollout, strict=True)
            if len(set(batteries)) != 1:
                raise ValueError("Teacher rollout order differs across ranks")
            yield batteries[0], [path for block in blocks for path in block]

    return _teacher_budget(lengths(), eval_batch_size, world_size)


def route_a_teacher_budget(tokenizer, eval_batch_size=16, world_size=PROD_WORLD_SIZE) -> dict:
    """Price the public teacher actions including EOS, with no prompt-cache discount."""
    lengths = teacher_length_shard(tokenizer, shard=(0, 1))
    return _teacher_budget(lengths["rollouts"], eval_batch_size, world_size)


@lru_cache(maxsize=1)
def _pinned_teacher_lengths():
    """Compact Qwen3-4B length manifest in DEV parent, shock and pin-mask order."""
    # EOS-inclusive L/W lengths for T, Q and permuted Q. Only D1's two-digit
    # coefficient costs an extra token. S takes four tokens and O/R take eight.
    programs = ((51, 51, 51), (51, 51, 52), (51, 52, 51), (51, 51, 51),
                (51, 51, 51), (51, 52, 51), (51, 51, 51), (51, 51, 52))
    programs += ((43, 43, 43),) * 8 + ((73, 73, 73),) * 8
    ordinary, restored, orbit, permuted, current, current_restored = [], [], [], [], [], []
    for target, peer, deranged in programs:
        prefix = (4, 8, target, 4, 8, peer, 4, 4, 4)
        for shock in SHOCKS:
            t5 = (8, target, 4) if shock in ("failover", "expired") else (target, 4)
            t6 = (8, peer, 4) if shock == "unrelated" else (peer, 4)
            ordinary.append(prefix + t5 + t6 + (target, 4))
            restored.append(t6)
            # A refresh buys the true peer program. A rejected failover write
            # causes one further rebind on the final permuted episode.
            q = t6 if shock == "unrelated" else (deranged, 4)
            t7 = (8, target, 4) if shock == "failover" else (target, 4)
            permuted.append(t5 + q + t7)
            current.append(prefix + (8, target, 4, 8, peer, 4, 8, target, 4))
            current_restored.append((8, peer, 4))
        for write in (target, peer):
            orbit.extend([(write, 4)] * 8 + [(8, write, 4)] * 8)
    historical = (("ordinary", tuple(ordinary)), ("restored_t6", tuple(restored)),
                  ("pin_orbit", tuple(orbit)))
    return historical * 2 + (("permuted", tuple(permuted)), ("ordinary", tuple(current)),
                             ("restored_t6", tuple(current_restored)))


def pinned_teacher_budget(eval_batch_size=16) -> dict:
    """Validate any production width without loading a tokenizer or replaying hosts."""
    return _teacher_budget(_pinned_teacher_lengths(), eval_batch_size, PROD_WORLD_SIZE)
