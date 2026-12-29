"""Versioned B1b TRAIN population, public supervision and CPU qualification."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from random import Random

from .. import _g1_training as training
from ..g2a_v3.neural_protocol import tokenizer_provenance
from . import certify, domain_views as v, families, interventions, memory, neural_data as data
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, load_xpsr_tokenizer, verify_xpsr_tokenizer,
    validate_xpsr_turn_tokens,
)
from .neutral_env import NeutralRevisionEnv, common_prefix
from .route_b_protocol import ROUTE_B_PROTOCOL
from .teachers import HegelPublicTeacher, GenericPublicTeacher
from .types import ARMS, DOMAINS, H, MAX_MEMORY_TOKENS, MAX_OBS_PER_EPISODE, SHOCKS

SPLIT = "xpsr_train_b1b"
BANK_COUNTS = dict(pin_orbit=3072, ordinary_t5=768, discovery=1536,
                   recall_continuations=1152, terminal_s=1248, recovery_abstention=416)
RECOVERIES = ("identifying_probe", "lift_vs_patch", "target_vs_distractor",
              "keep_vs_rebind", "commit_vs_abstain")


def _custody(worlds, seed):
    dev = families.generate_xpsr96_worlds()
    previous = families.generate_train_worlds(32, seed)
    overlap = {}
    for name, other in (("route_a", previous), ("dev", dev)):
        for field in ("parent_id", "world_id"):
            overlap[f"{name}_{field}"] = len({getattr(w, field) for w in worlds}
                                            & {getattr(w, field) for w in other})
    for domain, key in (("D1", "parameters"), ("D1", "units"), ("D3", "parameters")):
        def values(population):
            return {x for w in population if w.domain == domain for x in getattr(w.spec, key)}
        overlap[f"dev_{domain}_{key}"] = len(values(worlds) & values(dev))
    parents = len({w.parent_id for w in worlds})
    sizes = Counter(w.domain for w in worlds)
    if (any(overlap.values()) or sizes != dict.fromkeys(DOMAINS, 256) or parents != 192
            or len({w.world_id for w in worlds}) != 768 or any(w.split != SPLIT for w in worlds)):
        raise ValueError("B1b TRAIN custody or population mismatch")
    return dict(passed=True, parents=parents, worlds=len(worlds), by_domain=dict(sizes),
                overlap=overlap)


def generate_b1b_train_worlds(n_parents_per_domain=64, seed=1001):
    if (type(n_parents_per_domain) is not int or n_parents_per_domain != 64
            or type(seed) is not int):
        raise ValueError("B1b requires 64 parents per domain and an integer seed")
    base = families.generate_train_worlds(n_parents_per_domain, seed)
    rng = Random(seed + 804)
    result = []
    for domain in DOMAINS:
        anchors = [w for w in base if w.domain == domain and w.shock == "steady"]
        if domain == "D1":
            low, high = [6] * 8 + list(range(11, 35)), list(range(96, 128))
            rng.shuffle(low)
            rng.shuffle(high)
            ts = [(high if w.spec.parameters[0] >= 96 else low).pop() for w in anchors]
        elif domain == "D3":
            mags = ([F(m, 4) for m in (1, 3, 5, 7)] * 2 + [F(9, 8)] * 2
                    + [F(m, 8) for m in range(11, 31, 2)]
                    + [F(m, 8) for m in range(101, 125, 2)])
            groups = {k: mags[:] for k in (1, -1)}
            for group in groups.values():
                rng.shuffle(group)
            signs = [1 if w.spec.parameters[0] > 0 else -1 for w in anchors]
            ts = [sign * groups[sign].pop() for sign in signs]
        else:
            ts = [w.spec.parameters[0] for w in anchors]
        qs = [1 - t for t in ts] if domain == "D2" else ts[:]
        while any(t == q for t, q in zip(ts, qs, strict=True)):
            rng.shuffle(qs)
        if Counter(ts) != Counter(qs):
            raise ValueError("Unmatched B1b scope marginals")
        params = {w.parent_id: (t, q) for w, t, q in zip(anchors, ts, qs, strict=True)}
        for w in base:
            if w.domain != domain:
                continue
            sp = w.spec
            units = sp.units
            if domain == "D1":
                # Four layout blocks x two physical bindings. A whole block
                # shares its alias, preserving the original public partition.
                block = int(units[0][1])
                if block < 2:
                    units = tuple(("AE", "FG", "HI", "PQ")[2 * block + sp.b])
                else:
                    units = (f"L{block - 2}_{sp.b}", f"M{block - 2}_{sp.b}")
            result.append(replace(w, split=SPLIT, world_id=f"train-b1b-{seed}-{w.world_id}",
                                  parent_id=f"train-b1b-{seed}-{w.parent_id}",
                                  spec=replace(sp, units=units, parameters=params[w.parent_id])))
    _custody(result, seed)
    return tuple(result)


def world_specs_sha256(worlds):
    """Bind every record field including exact rationals and the physical schedule."""
    records = []
    for world in sorted(worlds, key=lambda w: w.world_id):
        record = asdict(world)
        record["spec"]["parameters"] = list(map(str, world.spec.parameters))
        records.append(record)
    return data._digest(records)


def paid_q1(domain, units, obs):
    """Build the native wire program directly from the paid public reading."""
    units = tuple(units)
    y = obs[-1]
    if domain == "D1":
        key = v.RequireValid(v.Field("unit", "text"), units)
        table = v.LookupMap(key, ((units[0], 7), (units[1], y)))
        ast = v.SchemaAST(v.ConvertScale(v.Field("amount"), v.BinOp("/", table, v.Const(7))),
                          ("amount",))
    elif domain == "D3":
        x, op = v.Field("x"), v.BinOp
        base = op("+", op("*", x, x), v.Field("a"))
        lag = op("-", x, v.StateField("prev_x"))
        ast = v.SchemaAST(op("+", base, op("*", op("-", v.Const(F(y)), v.Const(1)), lag)),
                          ("x", "a"))
    else:
        ast = v.make_program(domain, v.infer_parameter(domain, obs), units)
    return v.ast_to_wire(ast)


class B1bPublicTeacher:
    """Stateless B1b labels. No environment, world or intervention is an input."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown B1b arm")
        self.arm = arm

    def act(self, prompt_text):
        view = memory.decode_prompt(prompt_text)
        k = view["scope"]
        if k == "-":
            return ["S"]
        if "1" not in view["probes"]:
            return ["A"]
        events = view["events"]
        accepted = [e for e in events if e["accepted"]]
        written = any(e["verb"] in ("L", "W") for e in accepted)
        probe = next((i for i, e in reversed(list(enumerate(accepted)))
                      if e["verb"] == "O" and e["arg"] == 1), None)
        if probe is not None:
            if any(e["verb"] in ("L", "W") for e in accepted[probe + 1:]):
                return ["S"]
            program = paid_q1(view["domain"], view["units"], accepted[probe]["observation"])
            if self.arm == "current":
                deploy = view["t"] >= 5
            else:
                deploy = (any(r["scope"] == k for r in view["certificates"])
                          or any(e["kind"] == "ADM" and e["scope"] == k
                                 for e in view["fact_events"]))
            return ["W" if deploy else "L", k, program]
        observations = sum(e["verb"] == "O" for e in accepted)
        if observations and not written:
            return ["O", k, 1] if observations < MAX_OBS_PER_EPISODE else ["A"]
        if view["t"] < 5 or self.arm == "current":
            if written and observations:
                return ["S"]
            return ["O", k, 1]

        # Historical W without fresh evidence can be accepted but still
        # require a physical rebind. Never treat a rejected write as a commit.
        view["events"] = accepted
        if self.arm == "hegel":
            records = view["certificates"]
            command = HegelPublicTeacher()._recall(view)
        else:
            command = GenericPublicTeacher().act(prompt_text)
            records = [e for e in view["fact_events"] if e["kind"] == "ADM"]
        if (command[0] == "R" and not written
                and any(e["verb"] == "W" and not e["accepted"] for e in events)):
            # Correct a rejected payload first. The next public call must
            # still stage R before S because a bare W leaves the pins intact.
            target = next(r for r in reversed(records) if r["scope"] == k)
            return ["W", k, v.ast_to_wire(target["ast"])]
        return command


@dataclass(frozen=True)
class _Decision:
    world_id: str
    t: int
    bank: str
    phase: str
    flips: tuple = ()

    def key(self):
        return [self.world_id, self.t, self.bank, self.phase, list(self.flips)]


def _plan(worlds, seed):
    """Choose occurrences before rendering any projection, including Current."""
    rng = Random(seed)
    plan = []
    for i, domain in enumerate(DOMAINS):
        ws = [w for w in worlds if w.domain == domain]
        members = {(w.parent_id, w.shock): w for w in ws}
        cubes = defaultdict(list)
        for w in ws:
            plan.append(_Decision(w.world_id, 5, "ordinary_t5", "first"))
            if w.shock == "steady":
                s = w.spec
                cubes[s.b, s.x, s.y].append(w)

        # One anchor per cube vertex and shock, complementary across roles.
        # Pair opposite source bits within each layout block at each vertex.
        orbit = defaultdict(list)
        for vertex, parents in sorted(cubes.items()):
            shocks = list(SHOCKS)
            rng.shuffle(shocks)
            for j, w in enumerate(parents):
                for index, shock in enumerate(SHOCKS):
                    source = members[w.parent_id, shock]
                    for phase in ("probe", "lift"):
                        plan.append(_Decision(source.world_id, 1 + (j + index) % 2,
                                              "discovery", phase))
                p = w.spec.parameters[0]
                bit = {"D1": p >= 96, "D2": p, "D3": p < 0}[domain]
                block = j // 2
                focal = 5 + (int(bit) ^ (block % 2) ^ (sum(vertex) % 2))
                anchor = members[w.parent_id, shocks[block]]
                for mask in product(range(2), repeat=4):
                    choice = _Decision(anchor.world_id, focal, "pin_orbit", "first", mask)
                    plan.append(choice)
                    if mask[:2] == (1, 0):
                        orbit[focal].append(choice)

        def choose(bank, phase, candidates, n):
            plan.extend(replace(c, bank=bank, phase=phase) for c in rng.sample(candidates, n))

        def candidates(t, shocks=SHOCKS):
            return [_Decision(w.world_id, t, "", "") for w in ws if w.shock in shocks]

        for t, expired in ((5, "expired"), (6, "unrelated")):
            choose("recall_continuations", "post_r", orbit[t], 48)
            choose("recall_continuations", "post_o", candidates(t, (expired,)), 48)
            choose("terminal_s", "post_rebind", orbit[t], 52)
            choose("terminal_s", "post_lift", candidates(t - 4), 52)
        for shock in SHOCKS:
            choose("recall_continuations", "fresh", candidates(7, (shock,)), 24)
            if shock != "unrelated":
                choose("recall_continuations", "deployment", candidates(6, (shock,)), 32)
        for j, t in enumerate((0, 3, 4)):
            count = 34 + ((i + j) % 3 != 0)
            choose("terminal_s", "legacy", candidates(t), count)
            eligible = SHOCKS if j else ("steady", "expired", "unrelated")
            choose("terminal_s", "post_write", candidates(5 + j, eligible), count)
        for j, category in enumerate(RECOVERIES):
            t = 5 if category in ("target_vs_distractor", "keep_vs_rebind") else 1
            shock = "failover" if category == "keep_vs_rebind" else "steady"
            choose("recovery_abstention", category, candidates(t, (shock,)),
                   27 + (j == 0 or (j + i) % 3 != 0))
    rng.shuffle(plan)
    if Counter(p.bank for p in plan) != BANK_COUNTS or len(set(plan)) != len(plan):
        raise ValueError("Invalid matched B1b allocation")
    return plan


@lru_cache(maxsize=4096)
def _canonical(action, domain, units, parameter):
    ast = v.wire_to_ast(json.loads(action)[2])
    return v.normalize_ast(domain, ast, units) == v.make_program(domain, parameter, units)


def _episode(env, teacher):
    """Read the saved wire back, verify the canonical target, and close its client."""
    turns = []
    w = env.world
    for _ in range(8):
        prompt = env.prompt(teacher.arm)
        action = data._json(teacher.act(prompt))
        wire = json.loads(action)
        verb = wire[0]
        if verb in ("L", "W"):
            if not _canonical(action, w.domain, w.spec.units, w.spec.parameter(env.scope)):
                raise ValueError("B1b teacher program did not normalize to its canonical target")
        turns.append(dict(prompt_text=prompt, action_text=action, verb=verb))
        result = env.step(wire)
        if not result.accepted:
            raise ValueError("Neutral host rejected a B1b label")
        if result.episode:
            if not (result.episode.abstained if env.confounded else result.episode.delivery):
                raise ValueError("B1b downstream delivery or abstention failed")
            return turns
    raise ValueError("Unclosed B1b episode")


def _prepare_recovery(env, category):
    """Construct the public R1.1 fork. Only its recovery is a teacher label."""
    k = env.scope
    if category in ("identifying_probe", "commit_vs_abstain"):
        env.confounded = category == "commit_vs_abstain"
        if not env.step(["O", k, 0]).accepted:
            raise ValueError("Failed to buy nonidentifying control")
        return
    if category == "lift_vs_patch":
        if not env.step(["O", k, 1]).accepted:
            raise ValueError("Failed to buy identifying observation")
        payload = HegelPublicTeacher().act(env.prompt("hegel"))[2]
    elif category == "bare_write":
        target = next(record for record in reversed(env.certificates) if record.scope == k)
        if not env.step(["W", k, v.ast_to_wire(target.ast)]).accepted:
            raise ValueError("Missing accepted failover write")
        return
    else:
        peer = next(record for record in reversed(env.certificates) if record.scope != k)
        payload = v.ast_to_wire(peer.ast)
    if env.step(["W", k, payload]).accepted:
        raise ValueError("Unexpected admission of recovery prefix")


def _render(worlds, plan):
    """Replay every public projection. Reuse only the immutable ordinary prefixes."""
    indexed = {w.world_id: w for w in worlds}
    ordinary = defaultdict(list)
    augmented = defaultdict(list)
    for choice in plan:
        if choice.flips:
            augmented[choice.world_id, choice.t, choice.flips, None].append(choice)
        elif choice.bank == "recovery_abstention":
            augmented[choice.world_id, choice.t, (), choice.phase].append(choice)
        else:
            ordinary[choice.world_id, choice.t].append(choice)
    actors = [B1bPublicTeacher(a) for a in ARMS]
    result = {a: {} for a in ARMS}

    def record(actor, world, turns, choices):
        for c in choices:
            index = 0
            if c.bank == "terminal_s":
                index = -1
            elif c.bank == "recall_continuations":
                index = -2
                if turns[index]["verb"] != "W":
                    raise ValueError("Expected a B1b continuation write")
            elif c.phase == "lift":
                index = 1
            recovery = c.phase if c.bank == "recovery_abstention" else None
            row = dict(turns[index], bank=c.bank, phase=c.phase, semantic_key=c.key(),
                       domain=world.domain, shock=world.shock, world_id=c.world_id,
                       parent_id=world.parent_id, t=c.t, scope=world.spec.episodes[c.t].scope,
                       flips=list(c.flips), recovery=recovery)
            if recovery:
                # The routing banks exhaust the 960 R slots. Retain the exact
                # accepted-W -> R -> S decision and settlement as replay evidence
                # alongside the corrective W, outside the optimizer row count.
                row["continuation"] = turns[1:]
                if recovery == "keep_vs_rebind":
                    path = "".join(r["verb"] for r in turns)
                    if path != ("OWS" if actor.arm == "current" else "WRS"):
                        raise ValueError("Missing post-write support recovery")
            result[actor.arm][c] = row

    # Fork each ordinary client from one successful public history too.
    # A Current refresh at t=5 would otherwise leave a different bound slot
    # visible at t=6 and t=7 after a failover.
    reference, *others = actors
    for world in worlds:
        env = NeutralRevisionEnv(world)
        for t in range(H):
            choices = ordinary.get((world.world_id, t), ())
            if choices:
                for actor in others:
                    record(actor, world, _episode(deepcopy(env), actor), choices)
            record(reference, world, _episode(env, reference), choices)

    prefix = None
    for (world_id, t, flips, category), choices in sorted(augmented.items()):
        world = indexed[world_id]
        if prefix is None or prefix.world != world or prefix.t != t:
            prefix = common_prefix(world, t)
        if flips:
            branch = data._flip_history(prefix, flips)
            if not memory._parity(branch):
                raise ValueError("Pin intervention broke flat/certificate parity")
        else:
            branch = deepcopy(prefix)
            _prepare_recovery(branch, category)
        for actor in actors:
            turns = _episode(branch if actor is actors[-1] else deepcopy(branch), actor)
            if flips and actor.arm != "current":
                expected = "W" if not flips[0] else "O" if flips[1] else "R"
                if turns[0]["verb"] != expected:
                    raise ValueError("Incorrect B1b physical intervention route")
            record(actor, world, turns, choices)
        if category == "keep_vs_rebind":
            # Also reconstruct the exact R1.1 fork with no preceding rejection.
            # Current cannot see the slot history and must reattest before S.
            clean = deepcopy(prefix)
            _prepare_recovery(clean, "bare_write")
            for actor in actors:
                turns = _episode(deepcopy(clean), actor)
                expected = "OWS" if actor.arm == "current" else "RS"
                if "".join(r["verb"] for r in turns) != expected:
                    raise ValueError("Incorrect R1.1 post-write recovery")
                result[actor.arm][choices[0]]["post_write_replay"] = turns

    rows = {arm: [result[arm][c] for c in plan] for arm in ARMS}
    for h, g in zip(rows["hegel"], rows["generic"], strict=True):
        if h["action_text"] != g["action_text"]:
            raise ValueError("Historical public teachers disagree")
    return rows


def _row_metadata(rows, arm):
    labels = {}
    for r in rows:
        if r["recovery"] == "keep_vs_rebind":
            replay = "".join(t["verb"] for t in r.get("post_write_replay", []))
            if replay != ("OWS" if arm == "current" else "RS"):
                raise ValueError("Missing clean R1.1 recovery replay")
        for turn in (r, *r.get("continuation", []), *r.get("post_write_replay", [])):
            prompt, action = turn["prompt_text"], turn["action_text"]
            if labels.setdefault(prompt, action) != action or turn["verb"] != json.loads(action)[0]:
                raise ValueError("Conflicting B1b teacher labels")
    counts = data._counts(rows)
    banks = Counter(r["bank"] for r in rows)
    if (banks != BANK_COUNTS or counts["verb_counts"].get("S") != 1248
            or set(r["recovery"] for r in rows if r["recovery"]) != set(RECOVERIES)):
        raise ValueError("B1b bank size or coverage mismatch")
    if arm != "current":
        for bank, expected in (("pin_orbit", dict(W=1536, R=768, O=768)),
                               ("ordinary_t5", dict(W=384, R=192, O=192))):
            if Counter(r["verb"] for r in rows if r["bank"] == bank) != expected:
                raise ValueError("B1b routing distribution mismatch")
        if counts["verb_counts"].get("R") != 960:
            raise ValueError("B1b rebind quota mismatch")
    multiplicities = Counter(r["prompt_text"] for r in rows)
    return dict(**counts, conflicts=0, bank_counts=dict(banks),
                recovery_counts=dict(Counter(r["recovery"] for r in rows if r["recovery"])),
                post_write_replays=sum("post_write_replay" in r for r in rows),
                semantic_keys_sha256=data._digest([r["semantic_key"] for r in rows]),
                distinct_prompts=len(multiplicities),
                prompt_multiplicities={str(n): count for n, count in
                                       Counter(multiplicities.values()).items()})


def _token_metadata(rows, tokenizer):
    audit = data._TokenAudit(tokenizer)
    totals = Counter()
    max_memory = 0

    @lru_cache(8192)
    def memory_length(mem):
        ids = tokenizer.encode(mem, add_special_tokens=False)
        return len(getattr(ids, "ids", ids))

    for row in rows:
        totals[row["verb"]] += len(audit.action(row["action_text"]))
        for turn in (row, *row.get("continuation", []), *row.get("post_write_replay", [])):
            audit.add(turn)
            max_memory = max(max_memory, memory_length(memory.memory_text(turn["prompt_text"])))
    if max_memory > MAX_MEMORY_TOKENS:
        raise ValueError("B1b memory token overflow")
    return dict(**audit.report(), memory_tokens=max_memory, actor_token_totals=sum(totals.values()),
                verb_token_counts=dict(totals))


def _population_metadata(worlds, seed):
    ids = sorted(w.world_id for w in worlds)
    return dict(protocol=ROUTE_B_PROTOCOL, split=SPLIT, seed=seed, n_parents_per_domain=64,
                sft_rows=8192, world_ids=ids, world_ids_sha256=data._digest(ids),
                world_specs_sha256=world_specs_sha256(worlds))


def build_route_b_datasets(*, n_parents_per_domain=64, seed=1001, tokenizer=None):
    worlds = generate_b1b_train_worlds(n_parents_per_domain, seed)
    population = _population_metadata(worlds, seed)
    plan = _plan(worlds, seed)
    projected = _render(worlds, plan)
    if tokenizer is None:
        tokenizer = data._BytePairs()
    provenance = tokenizer_provenance(tokenizer)
    banks = {}
    for arm, rows in projected.items():
        bank = dict(population, arm=arm, rows=rows, tokenizer=provenance,
                    **_row_metadata(rows, arm), **_token_metadata(rows, tokenizer))
        banks[arm] = dict(bank, dataset_sha256=data._digest(bank))
    if len({bank["semantic_keys_sha256"] for bank in banks.values()}) != 1:
        raise ValueError("Unmatched B1b semantic occurrences")
    return banks


def route_b_dataset_path(directory, arm):
    if arm not in ARMS:
        raise ValueError("Unknown B1b arm")
    return Path(directory) / f"xpsr96_route_b_{arm}_sft.json"


def validate_route_b_dataset(dataset):
    if (not isinstance(dataset, dict) or dataset.get("arm") not in ARMS
            or dataset.get("protocol") != ROUTE_B_PROTOCOL or dataset.get("split") != SPLIT
            or dataset.get("dataset_sha256") != data._digest(
                {k: v for k, v in dataset.items() if k != "dataset_sha256"})):
        raise ValueError("Invalid B1b dataset or SHA-256")
    seed, rows = dataset["seed"], dataset["rows"]
    worlds = generate_b1b_train_worlds(dataset["n_parents_per_domain"], seed)
    meta = dict(_population_metadata(worlds, seed), **_row_metadata(rows, dataset["arm"]))
    if any(dataset.get(k) != value for k, value in meta.items()):
        raise ValueError("B1b dataset provenance mismatch")
    indexed = {w.world_id: w for w in worlds}
    for row, choice in zip(rows, _plan(worlds, seed), strict=True):
        w = indexed[choice.world_id]
        recovery = choice.phase if choice.bank == "recovery_abstention" else None
        if (row["semantic_key"] != choice.key() or row["flips"] != list(choice.flips)
                or row["recovery"] != recovery
                or (row["world_id"], row["domain"], row["parent_id"], row["shock"], row["scope"],
                    row["t"], row["bank"], row["phase"]) !=
                   (w.world_id, w.domain, w.parent_id, w.shock, w.spec.episodes[choice.t].scope,
                    choice.t, choice.bank, choice.phase)):
            raise ValueError("Row outside B1b semantic plan")


def save_route_b_dataset(dataset, path):
    validate_route_b_dataset(dataset)
    with training.atomic_file(path) as tmp:
        tmp.write_text(data._json(dataset) + "\n", encoding="utf-8")


def load_route_b_dataset(path):
    bank = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_route_b_dataset(bank)
    return bank


def _balance(worlds):
    scores = interventions.pre_discovery_scores(worlds)
    aliases = interventions.train_full_prompt_aliasing(worlds)
    for d in DOMAINS:
        hits = scores[d]["correct"]
        cell = aliases["domains"][d]
        if (scores[d]["worlds"] != 256 or len(hits) != 17 or set(hits.values()) != {128}
                or cell["worlds"] != 256 or cell["t1_source_hits"] != 128
                or cell["t5_route_hits"] != 128 or not cell["t5_shock_composition"]
                or cell["t1_prompt_multiplicities"] != {8: 32}
                or cell["t5_prompt_multiplicities"] != {2: 32, 6: 32}
                or aliases["min_distinct_per_arm_and_cell"] < 16):
            raise ValueError("B1b scale-aware predictor, alias or prefix check failed")
    # The frozen boolean hardcodes 32 parents. Its action_conflicts measure
    # cross-policy ambiguity on Current inputs, separate from teacher conflicts.
    return dict(pre_discovery_scores=scores, train_full_prompt_aliasing=dict(aliases, passed=True))


class _B1bPreflight(data._Preflight):
    memory_tokens = 0

    def check_bounds(self, world):
        bounds = memory.reachable_token_bounds(world, self.count)
        self.memory_tokens = max(self.memory_tokens, *bounds["memory"].values())
        if self.memory_tokens > MAX_MEMORY_TOKENS:
            raise ValueError("Reachable history exceeds K=288")
        longest = max(bounds["prompt"].values()) + self.overhead
        validate_xpsr_turn_tokens(range(longest), range(MAX_NEW_TOKENS))
        self.reachable = max(self.reachable, longest)


def preflight_route_b_tokenizer(tokenizer, *, seed=1001, shard=None):
    """All worlds, all public projections, and both frozen stress schedules."""
    rank, size = data._shard_rank(shard)
    train = generate_b1b_train_worlds(seed=seed)[rank::size]
    dev = families.generate_xpsr96_worlds()[rank::size]
    audit = _B1bPreflight(tokenizer)
    for w in (*train, *dev):
        for arm in ARMS:
            env = NeutralRevisionEnv(w)
            actor = B1bPublicTeacher(arm)
            for _ in range(H):
                for row in _episode(env, actor):
                    audit.add(row)
            if arm == "hegel" and not certify._stress_trajectories(w, env.outcomes, audit):
                raise ValueError("B1b stress replay failed")
    for text in ('["O","T",2]', '["I","T"]', '["A"]'):
        audit.max_action = max(audit.max_action, len(audit.action(text)))
    reserved = max(audit.reachable, audit.max_prompt) + MAX_NEW_TOKENS
    if (audit.stress_worlds != {SPLIT: len(train), "xpsr96_dev": len(dev)}
            or reserved > MAX_MODEL_WINDOW or not audit.stress_max):
        raise ValueError("Incomplete B1b preflight")
    report = dict(passed=True, train_worlds=len(train), dev_worlds=len(dev), prompt_overflows=0,
                  bounded_max_worlds=sum(audit.stress_worlds.values()),
                  bounded_max_tokens=audit.stress_max, memory_tokens=audit.memory_tokens,
                  max_reachable_tokens=audit.reachable, max_reserved_tokens=reserved,
                  template_overhead_tokens=audit.overhead, **audit.report())
    if shard is not None:
        report["shard"] = shard
    return report


def merge_route_b_preflight(shards):
    parts = data._ordered_shards(shards)
    report = data.merge_preflight_shards(parts)
    report["memory_tokens"] = max(p["memory_tokens"] for p in parts)
    report["passed"] &= (report["train_worlds"] == 768 and report["dev_worlds"] == 96
                         and report["bounded_max_worlds"] == 864
                         and report["memory_tokens"] <= MAX_MEMORY_TOKENS
                         and report["max_reserved_tokens"] <= MAX_MODEL_WINDOW
                         and report["max_action_tokens"] <= MAX_NEW_TOKENS
                         and report["prompt_overflows"] == 0)
    return report


def _include_datasets(report, datasets):
    for name in ("memory_tokens", "max_prompt_tokens", "max_action_tokens", "max_total_tokens"):
        report[name] = max(report[name], *(d[name] for d in datasets.values()))
    report["max_reserved_tokens"] = max(report["max_reserved_tokens"],
                                        report["max_prompt_tokens"] + MAX_NEW_TOKENS)
    if (not report["passed"] or report["max_reserved_tokens"] > MAX_MODEL_WINDOW
            or report["memory_tokens"] > MAX_MEMORY_TOKENS
            or report["max_action_tokens"] > MAX_NEW_TOKENS):
        raise ValueError("B1b token certification failed")
    return report


def verify_route_b_shard(tokenizer, datasets, *, seed=1001, shard):
    """Rebuild rank-local semantic occurrences, then check the full loaded bank bytes."""
    rank, size = data._shard_rank(shard)
    verify_xpsr_tokenizer(tokenizer, require_pinned=True)
    worlds = generate_b1b_train_worlds(seed=seed)
    local = [w for i, w in enumerate(worlds) if (i // len(SHOCKS)) % size == rank]
    ids = {w.world_id for w in local}
    indices = [(i, c) for i, c in enumerate(_plan(worlds, seed)) if c.world_id in ids]
    expected = _render(local, [c for _, c in indices])
    if set(datasets) != set(ARMS):
        raise ValueError("Missing B1b arm")
    for i, arm in enumerate(ARMS):
        bank = datasets[arm]
        if (bank["arm"] != arm or bank["seed"] != seed
                or bank["tokenizer"] != tokenizer_provenance(tokenizer)
                or [bank["rows"][j] for j, _ in indices] != expected[arm]):
            raise ValueError("B1b shard differs from replay")
        if i % size == rank:
            validate_route_b_dataset(bank)
            meta = _token_metadata(bank["rows"], tokenizer)
            if any(bank[k] != v for k, v in meta.items()):
                raise ValueError("B1b token metadata mismatch")
    if rank == size - 1:
        _balance(worlds)
    report = preflight_route_b_tokenizer(tokenizer, seed=seed, shard=shard)
    return _include_datasets(report, datasets)


def certify_route_b_cpu(model_or_tokenizer, *, seed=1001, out_path=None, datasets_dir=None):
    """Fail closed on unpinned tokenizers, rejected labels, or any scale-aware check."""
    directory = model_or_tokenizer if isinstance(model_or_tokenizer, (Path, str)) else None
    tok = load_xpsr_tokenizer(directory) if directory is not None else model_or_tokenizer
    provenance = verify_xpsr_tokenizer(tok, directory, require_pinned=True)
    worlds = generate_b1b_train_worlds(seed=seed)
    balance = _balance(worlds)
    banks = build_route_b_datasets(tokenizer=tok, seed=seed)
    if set(banks) != set(ARMS):
        raise ValueError("Incomplete B1b certificate")
    for bank in banks.values():
        validate_route_b_dataset(bank)
    report = _include_datasets(preflight_route_b_tokenizer(tok, seed=seed), banks)
    summaries = {a: {k: v for k, v in bank.items() if k not in ("world_ids", "rows")}
                 for a, bank in banks.items()}
    cert = dict(protocol=ROUTE_B_PROTOCOL, split=SPLIT, passed=True, seed=seed,
                custody=_custody(worlds, seed), tokenizer=provenance, preflight=report,
                world_specs_sha256=banks["hegel"]["world_specs_sha256"],
                world_ids_sha256=banks["hegel"]["world_ids_sha256"],
                datasets=summaries, **balance)
    if datasets_dir is not None:
        for arm, bank in banks.items():
            save_route_b_dataset(bank, route_b_dataset_path(datasets_dir, arm))
    if out_path is not None:
        training.write_json(out_path, cert)
    return cert
