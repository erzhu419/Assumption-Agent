"""C3-P1 public decision banks, TRAIN-only controls and CPU qualification."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import re
from statistics import fmean

from .. import _g1_training as training
from . import domain_views as views, families, memory, neural_data as data, route_b_data as b1b
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, encode_xpsr_action, load_xpsr_tokenizer,
    verify_xpsr_tokenizer,
)
from .neutral_env import NeutralRevisionEnv, common_prefix, run_episode
from .route_c_protocol import ROUTE_C_C3P1_PROTOCOL
from .teachers import HegelPublicTeacher
from .types import DOMAINS, H, MAX_MEMORY_TOKENS, SHOCKS

VAL_SPLIT = "xpsr_train_c3p1_val"
TRAIN_SEED = 1001
VAL_SEED = 2002
BANK_COUNTS = dict(routing=3072, recovery=512, retention=512)
DATASET_SIZES = dict(train=4096, train_ref_cubes=384, standard_val_cubes=1536,
                     reordered_val_cubes=1536, val_exec_subset=288)
RECOVERIES = (
    "rejected_wrong_payload_valid_support",
    "rejected_expired_write_no_support",
    "accepted_bare_w_alt_valid",
    "accepted_w_active_valid",
)
_RETENTION = ("probe", "lift", "post_probe", "post_r", "legacy", "confounded")
_MASKS = tuple(product((0, 1), repeat=4))
_VERBS = dict(W=54, R=49, O=46, L=43, S=50, A=32)


def verify_decision_token_layout(tokenizer):
    """Check the actual EOS-inclusive wire encodings, including singleton terminals."""
    payload = views.ast_to_wire(views.make_program("D1", 6, ("A", "E")))
    commands = (["W", "T", payload], ["R", "T", 1], ["O", "T", 1],
                ["L", "T", payload], ["S"], ["A"])
    encoded = {w[0]: encode_xpsr_action(tokenizer, data._json(w)) for w in commands}
    if any(ids[:1] != (1183,) or ids[1:2] != (_VERBS[v],) for v, ids in encoded.items()):
        raise ValueError("Unexpected C3-P1 decision prefix or verb token")
    return dict(decision_token_index=1, shared_prefix=[1183],
                verb_token_ids={v: ids[1] for v, ids in encoded.items()})


def generate_c3p1_val_worlds(n_parents_per_domain=16, seed=VAL_SEED):
    """Construct independent TRAIN layouts. This function is also used at inference."""
    if (type(n_parents_per_domain) is not int or n_parents_per_domain != 16
            or type(seed) is not int):
        raise ValueError("C3-P1 requires one 16-parent factorial per domain")
    base = families.generate_train_worlds(n_parents_per_domain, seed)
    # Preserve the crossed high/low or sign factor. Use the same marginal
    # distribution for both scopes, with distinct programs within every parent.
    low = [35, 36, 39, 40, 42, 43, 45, 46]
    high = [128, 129, 130, 133, 135, 136, 138, 140]
    mags = [Fraction(n, 4) for n in range(9, 24, 2)]
    rng = Random(seed)
    for values in (low, high, mags):
        rng.shuffle(values)
    signed = {sign: [sign * x for x in mags] for sign in (1, -1)}
    params = {}
    for domain in DOMAINS:
        anchors = [w for w in base if w.domain == domain and w.shock == "steady"]
        first = [w.spec.parameters[0] for w in anchors]
        if domain == "D1":
            first = [(high if p >= 96 else low).pop() for p in first]
        if domain == "D3":
            first = [signed[1 if p > 0 else -1].pop() for p in first]
        if domain == "D2":
            second = [1 - p for p in first]
        else:
            second = first[:]
            while any(a == b for a, b in zip(first, second, strict=True)):
                rng.shuffle(second)
        params.update({w.parent_id: (p, q) for w, p, q in zip(anchors, first, second, strict=True)})
    result = []
    for w in base:
        parent = f"train-c3p1-val-{seed}-" + w.parent_id.removeprefix(f"train-{seed}-")
        s = w.spec
        units = s.units
        if w.domain == "D1":
            units = (f"U{s.b}", f"V{s.b}")
        elif w.domain == "D2":
            # Both rank sources recur. Change the bag prefixes while preserving
            # the shared vocabulary within a binding and the lexical ordering.
            units = (f"X0_{s.b}", f"Y0_{s.b}")
        result.append(replace(w, parent_id=parent, world_id=f"{parent}-{w.shock}", split=VAL_SPLIT,
                              spec=replace(s, units=units, parameters=params[w.parent_id])))
    return tuple(result)


def _val_custody(worlds, train):
    """Only CPU qualification materializes the old populations for intersection counts."""
    overlap = {}
    keys = dict(parent_id=lambda w: w.parent_id, world_id=lambda w: w.world_id,
                alphabet=lambda w: w.spec.alphabet, display_ids=lambda w: w.spec.display_ids,
                graph_ids=lambda w: w.spec.graph.ids, parameter_key=lambda w: w.spec.parameter_key)
    for name, other in (("route_a", families.generate_train_worlds(32, TRAIN_SEED)),
                        ("b1b", train), ("dev", families.generate_xpsr96_worlds())):
        for key, get in keys.items():
            overlap[f"{name}_{key}"] = len(set(map(get, worlds)) & set(map(get, other)))
        for d, field in (("D1", "parameters"), ("D1", "units"), ("D2", "units"),
                         ("D3", "parameters")):
            def values(pop):
                return {v for w in pop if w.domain == d for v in getattr(w.spec, field)}
            overlap[f"{name}_{d}_{field}"] = len(values(worlds) & values(other))
    sizes = Counter(w.domain for w in worlds)
    if (any(overlap.values()) or sizes != dict.fromkeys(DOMAINS, 64)
            or len({w.parent_id for w in worlds}) != 48 or len({w.world_id for w in worlds}) != 192
            or any(w.split != VAL_SPLIT or not w.development_only for w in worlds)):
        raise ValueError("Invalid C3-P1 validation population or overlapping custody")
    return dict(passed=True, split=VAL_SPLIT, parents=48, worlds=192, by_domain=dict(sizes),
                overlap=overlap)


def _row(world, t, turn, *, bank, phase, flips=(), recovery=None, **extra):
    return dict(turn, domain=world.domain, shock=world.shock, world_id=world.world_id,
                parent_id=world.parent_id, split=world.split, t=t, scope=world.spec.episodes[t].scope,
                b=world.spec.b, bank=bank, phase=phase, recovery=recovery, flips=list(flips),
                group_id=f"{world.world_id}-t{t}" if bank == "routing" else None,
                is_decision_row=True, decision_token_index=1, d_i=1, **extra)


def _routing_cube(world, t):
    prefix = common_prefix(world, t)
    for flips in _MASKS:
        branch = data._flip_history(prefix, flips)
        if not memory._parity(branch):
            raise ValueError("Counterfactual history lost public parity")
        first = b1b._episode(branch, b1b.B1bPublicTeacher("hegel"))[0]
        expected = "W" if not flips[0] else "O" if flips[1] else "R"
        if first["verb"] != expected:
            raise ValueError("Historical route disagrees with the intervention")
        yield _row(world, t, first, bank="routing", phase="first", flips=flips,
                   bound=prefix.bound[prefix.scope])


def _historical_write(env, *, peer=False):
    view = memory.decode_prompt(env.prompt("hegel"))
    cert = next(c for c in reversed(view["certificates"]) if (c["scope"] != env.scope) == peer)
    return env.step(["W", env.scope, views.ast_to_wire(cert["ast"])])


def recovery_env(world, t, flips, recovery):
    """Replay the *previous* write, including the actual failed client on unresolved T."""
    if t == 7:
        env = common_prefix(world, 5)
        prior = _historical_write(env)
        if (flips or world.shock not in ("expired", "failover")
                or prior.accepted != (world.shock == "failover")
                or env.step(["S"]).episode.delivery
                or not run_episode(env, HegelPublicTeacher()).delivery):
            raise ValueError("Missing unresolved t=5 failure before t=7")
    else:
        env = data._flip_history(common_prefix(world, t), flips)
    category = RECOVERIES.index(recovery)
    view = memory.decode_prompt(env.prompt("hegel"))
    # Require the public support condition independently of the admission result.
    expected = ("W", "O", "R", "W")[category]
    if HegelPublicTeacher()._recall(view)[0] != expected:
        raise ValueError("Recovery support mismatch")
    if _historical_write(env, peer=category == 0).accepted != (category >= 2):
        raise ValueError("Unexpected admission of the previous write")
    return env


def _recovery_rows(worlds, rng):
    for i, recovery in enumerate(RECOVERIES):
        path = ("WS", "OWS", "RS", "S")[i]
        for j, domain in enumerate(DOMAINS):
            population = [w for w in worlds if w.domain == domain]
            rng.shuffle(population)
            unresolved = [w for w in population if w.shock == ("expired" if i == 1 else "failover")]
            for n in range(42 + int((i + j) % 3 != 0)):
                t = 5 + n % (3 if i in (1, 2) else 2)
                if t == 7:
                    world, flips = unresolved.pop(), ()
                else:
                    world = population.pop()
                    active = int(i in (1, 2))
                    alt = int(i == 1) if active else rng.randrange(2)
                    flips = (active, alt, rng.randrange(2), rng.randrange(2))
                env = recovery_env(world, t, flips, recovery)
                turns = b1b._episode(env, b1b.B1bPublicTeacher("hegel"))
                if "".join(r["verb"] for r in turns) != path:
                    raise ValueError("Wrong recovery continuation")
                yield _row(world, t, turns[0], bank="recovery", phase=recovery, recovery=recovery,
                           flips=flips, failed_t5=t == 7, continuation=turns[1:])


def _retention_rows(worlds, rng):
    for j, domain in enumerate(DOMAINS):
        population = [w for w in worlds if w.domain == domain]
        rng.shuffle(population)
        for i in range(170 + int(j != 2)):
            phase = _RETENTION[(i + j) % len(_RETENTION)]
            world, bit = population.pop(), i // len(_RETENTION) % 2
            flips = ()
            if phase in ("post_probe", "post_r"):
                t = 5 + bit
                flips = (1, int(phase == "post_probe"), rng.randrange(2), rng.randrange(2))
                env = data._flip_history(common_prefix(world, t), flips)
            elif phase == "legacy":
                t = (0, 3, 4)[i // len(_RETENTION) % 3]
                env = common_prefix(world, t)
            else:
                t = 1 + bit
                env = common_prefix(world, t)
                if phase == "confounded":
                    env.confounded = True
                    if not env.step(["O", env.scope, 0]).accepted:
                        raise ValueError("Missing nonidentifying observation")
            turns = b1b._episode(env, b1b.B1bPublicTeacher("hegel"))
            index = int(phase in ("lift", "post_probe", "post_r"))
            expected = ("O", "L", "W", "W", "S", "A")[_RETENTION.index(phase)]
            if turns[index]["verb"] != expected:
                raise ValueError("Wrong retention transition")
            yield _row(world, t, turns[index], bank="retention", phase=phase, flips=flips)


def _training_rows(worlds):
    # Reuse B1b's exact crossed assignment of one source shock and role per parent.
    index = {w.world_id: w for w in worlds}
    anchors = sorted((c.world_id, c.t) for c in b1b._plan(worlds, TRAIN_SEED)
                     if c.bank == "pin_orbit" and c.flips == _MASKS[0])
    rows = [r for wid, t in anchors for r in _routing_cube(index[wid], t)]
    if (len({r["parent_id"] for r in rows}) != 192
            or Counter((r["domain"], r["t"], r["b"]) for r in rows)
            != dict.fromkeys(product(DOMAINS, (5, 6), (0, 1)), 256)
            or Counter(r["verb"] for r in rows) != dict(W=1536, R=768, O=768)):
        raise ValueError("Unbalanced C3-P1 anchors")
    rng = Random(TRAIN_SEED)
    rows.extend(_recovery_rows(worlds, rng))
    rows.extend(_retention_rows(worlds, rng))
    if (data._conflicts(rows) or Counter(r["bank"] for r in rows) != BANK_COUNTS
            or Counter(r["recovery"] for r in rows if r["recovery"])
            != dict.fromkeys(RECOVERIES, 128)):
        raise ValueError("C3-P1 bank size or label conflict")
    return rows


def make_c3p1_epoch_batches(rows, epoch, seed=TRAIN_SEED):
    """Exactly 64 paired-cube blocks and 64 mixed blocks, without replacement."""
    if type(epoch) is not int or epoch not in (0, 1) or type(seed) is not int:
        raise ValueError("Invalid C3-P1 epoch or seed")
    cubes, recoveries, retention = defaultdict(list), defaultdict(list), []
    for row in rows:
        if row["bank"] == "routing":
            cubes[row["group_id"]].append(row)
        elif row["bank"] == "recovery":
            recoveries[row["recovery"]].append(row)
        elif row["bank"] == "retention":
            retention.append(row)
        else:
            raise ValueError("Unknown C3-P1 bank")
    if (len(cubes) != 192 or len(retention) != 512
            or any(sorted(tuple(r["flips"]) for r in group) != list(_MASKS)
                   for group in cubes.values())
            or {k: len(v) for k, v in recoveries.items()} != dict.fromkeys(RECOVERIES, 128)
            or any(r["is_decision_row"] is not True or r["decision_token_index"] != 1
                   for r in rows)):
        raise ValueError("Incomplete C3-P1 epoch")
    rng = Random(f"c3p1-{seed}-{epoch}")
    groups = list(cubes.values())
    for block in (groups, retention, *recoveries.values()):
        rng.shuffle(block)
    batches = []
    for _ in range(64):
        batches.append(groups.pop() + groups.pop())
        recover = [recoveries[k].pop() for k in RECOVERIES for _ in range(2)]
        batches.append(groups.pop() + recover + [retention.pop() for _ in range(8)])
    rng.shuffle(batches)
    return batches


def c3p1_orbit_env(world, t, flips):
    """Reconstruct a full-command orbit fork without loading any other population."""
    if (world.split not in (VAL_SPLIT, "xpsr_train") or not world.development_only
            or not world.world_id.startswith(f"train-c3p1-val-{VAL_SEED}-")
            or world.domain not in DOMAINS or t not in (5, 6) or tuple(flips) not in _MASKS):
        raise ValueError("Expected a fresh C3-P1 validation orbit")
    return data._flip_history(common_prefix(world, t), flips)


def position_only(prompt, arm="hegel"):
    """Tier-W's ID-blind Hegel baseline, using raw positions before keyed decoding."""
    if arm != "hegel":
        raise ValueError("C3-P1 is Hegel only")
    header, body = prompt.split("\n")
    view = json.loads(body)
    role = view["t"] - 5
    pins = re.findall(r"=([A-Z])", header.split()[2 + role])
    if view["bound"][view["scope"]] == 1:
        pins.reverse()
    live = view["live"][2 * role:2 * role + 2]
    return "W" if pins[0] == live[0] else "R" if pins[1] == live[1] else "O"


def slot_name_id_blind(prompt):
    """Identify live roles by slot name but guess certificate order without IDs."""
    header, body = prompt.split("\n")
    view = json.loads(body)
    scope = view["scope"]
    bound = view["bound"][scope]
    live = dict(zip(view["slots"], view["live"], strict=True))
    cert = next(record for record in header.split() if record.startswith(f"C[{scope}@"))
    pins = re.findall(r"=([A-Z])", cert)
    # On standard layouts the first displayed focal slot is the active one,
    # and its numeric suffix gives the active pin's position in the certificate.
    index = next(int(slot[1]) for slot in view["slots"] if slot[0] == scope)
    if pins[index] == live[f"{scope}{bound}"]:
        return "W"
    return "R" if pins[1 - index] == live[f"{scope}{1 - bound}"] else "O"


def pin_sensitivities(cubes):
    """Score both endpoints of each matched pin intervention for fixed peer masks."""
    active, alternate = [], []
    for cube in cubes.values():
        for u, v in product((0, 1), repeat=2):
            rebind = cube[1, 0, u, v] == "R"
            refresh = cube[1, 1, u, v] == "O"
            active.append(cube[0, 0, u, v] == "W" and rebind)
            active.append(cube[0, 1, u, v] == "W" and refresh)
            alternate.append(rebind and refresh)
    return fmean(active), fmean(alternate)


def _reordered(row, bound):
    # Hold nuisance permutations fixed across the 16 masks. Counterfactual
    # differences in each cube must still isolate only the target pin flips.
    rng = Random(f"{VAL_SEED}-{row['group_id']}")
    header, body = row["prompt_text"].split("\n")
    records = header.split()[2:]
    rng.shuffle(records)
    for i, text in enumerate(records):
        head, _, tail = text.partition("(")
        pair, _, rest = tail.partition(")")
        pins = pair.split("|")
        rng.shuffle(pins)
        records[i] = head + "(" + "|".join(pins) + ")" + rest

    view = json.loads(body)
    k = view["scope"]
    # Relabel the two physical slots, retaining each dependency's ID, value,
    # grounding and historical support. R's target must follow the relabeling.
    if bound != view["bound"][k]:
        view["slots"] = [k + str(1 - int(s[1])) if s[0] == k else s for s in view["slots"]]
        view["bound"][k] = bound
    order = rng.sample(range(4), 4)
    while order == list(range(4)):
        rng.shuffle(order)
    for field in ("ids", "slots", "live", "grounded"):
        view[field] = [view[field][i] for i in order]
    prompt = "M S " + " ".join(records) + "\n" + json.dumps(view, separators=(",", ":"))
    expected = ["R", k, 1 - bound] if row["verb"] == "R" else json.loads(row["action_text"])
    return dict(row, prompt_text=prompt, action_text=data._json(expected), bound=bound)


def _validation_rows(worlds):
    rng = Random(VAL_SEED)
    members = {(w.parent_id, w.shock): w for w in worlds}
    standard, reordered, ordinary, orbit = [], [], [], []
    for domain, b in product(DOMAINS, (0, 1)):
        parents = [w.parent_id for w in worlds if w.domain == domain and w.shock == "steady"
                   and w.spec.b == b]
        rng.shuffle(parents)
        # Two parents per domain, with all four ordinary shock trajectories.
        for shock in SHOCKS:
            world = members[parents[0], shock]
            env = NeutralRevisionEnv(world)
            for t in range(H):
                turns = b1b._episode(env, b1b.B1bPublicTeacher("hegel"))
                ordinary.append(_row(world, t, turns[0], bank="execution", phase="ordinary",
                                     mode="ordinary", continuation=turns[1:]))
        for t in (5, 6):
            bindings = [0, 1] * 4
            shocks = list(SHOCKS) * 2
            rng.shuffle(bindings)
            rng.shuffle(shocks)
            for i, parent in enumerate(parents):
                world = members[parent, shocks[i]]
                cube = list(_routing_cube(world, t))
                standard.extend(cube)
                reordered.extend(_reordered(r, bindings[i]) for r in cube)
                if i == 0 and t == 5 + (b ^ (DOMAINS.index(domain) % 2)):
                    for row in cube:
                        env = c3p1_orbit_env(world, t, row["flips"])
                        turns = b1b._episode(env, b1b.B1bPublicTeacher("hegel"))
                        if any(row[k] != v for k, v in turns[0].items()):
                            raise ValueError("Execution orbit and standard cube disagree")
                        orbit.append(dict(row, mode="pin_orbit", continuation=turns[1:]))
    for rows, key in ((standard, "b"), (reordered, "bound")):
        if (Counter((r["domain"], r["t"], r[key]) for r in rows)
                != dict.fromkeys(product(DOMAINS, (5, 6), (0, 1)), 128)
                or Counter(r["verb"] for r in rows) != dict(W=768, R=384, O=384)):
            raise ValueError("Unbalanced validation cube distribution")
    if len(ordinary) != 192 or len(orbit) != 96:
        raise ValueError("Incorrect execution episode counts")
    return standard, reordered, ordinary + orbit


def _train_reference(rows):
    selected = set()
    for domain, t, b in product(DOMAINS, (5, 6), (0, 1)):
        groups = sorted({r["group_id"] for r in rows if r["bank"] == "routing"
                         and (r["domain"], r["t"], r["b"]) == (domain, t, b)})
        selected.update(groups[:2])
    return [r for r in rows if r["group_id"] in selected]


def diagnostic_cubes(banks):
    """Keep matched cubes balanced by domain, role, binding and overall shock mix."""
    standard = banks["standard_val_cubes"]["rows"]
    reordered = banks["reordered_val_cubes"]["rows"]
    orbit = banks["val_exec_subset"]["rows"]
    candidates = []
    for domain in DOMAINS:
        required = {r["parent_id"] for r in orbit
                    if r["domain"] == domain and r["mode"] == "pin_orbit"}
        # A single mask suffices to identify all layout factors for the cube.
        anchors = defaultdict(dict)
        for r in reordered:
            if r["domain"] == domain and not any(r["flips"]):
                anchors[r["parent_id"]][r["t"]] = r
        choices = []
        for parents in combinations(sorted(anchors), 6):
            if not required.issubset(parents):
                continue
            if all(sum(anchors[p][t][key] for p in parents) == 3
                   for t, key in ((5, "b"), (5, "bound"), (6, "bound"))):
                shocks = Counter(anchors[p][t]["shock"] for p in parents for t in (5, 6))
                choices.append((parents, shocks))
        candidates.append(choices)
    for selection in product(*candidates):
        if sum((counts for _, counts in selection), Counter()) == dict.fromkeys(SHOCKS, 9):
            selected = {p for parents, _ in selection for p in parents}
            break
    else:
        raise ValueError("Missing balanced diagnostic parents")
    return dict(train_ref=banks["train_ref_cubes"]["rows"],
                standard_val=[r for r in standard if r["parent_id"] in selected],
                reordered_val=[r for r in reordered if r["parent_id"] in selected])


def _manifest(name, rows, worlds, tokenizer, layout):
    """Certify observed turns, including all corrective and ordinary continuations."""
    if len(rows) != DATASET_SIZES[name] or data._conflicts(rows):
        raise ValueError("C3-P1 size mismatch or conflicting teacher actions")
    audit = data._TokenAudit(tokenizer)
    max_memory = actor_tokens = 0
    for row in rows:
        actor_tokens += len(audit.action(row["action_text"]))
        for turn in (row, *row.get("continuation", ())):
            audit.add(turn)
            ids = audit.action(turn["action_text"])
            if (ids[:1] != (1183,) or ids[1] != _VERBS[turn["verb"]]
                    or json.loads(turn["action_text"])[0] != turn["verb"]):
                raise ValueError("Decision token and action disagree")
            mem = memory.memory_text(turn["prompt_text"])
            max_memory = max(max_memory, len(tokenizer.encode(mem, add_special_tokens=False)))
    if max_memory > MAX_MEMORY_TOKENS:
        raise ValueError("C3-P1 memory overflow")

    spec = dict(protocol=ROUTE_C_C3P1_PROTOCOL, name=name, arm="hegel", split=worlds[0].split,
                world_specs_sha256=b1b.world_specs_sha256(worlds), row_count=len(rows),
                conflicts=0, prompt_overflows=0, action_overflows=0, memory_tokens=max_memory,
                actor_token_totals=actor_tokens, **audit.report(), **data._counts(rows), **layout)
    if name == "train":
        spec.update(bank_counts=dict(Counter(r["bank"] for r in rows)),
                    recovery_counts=dict(Counter(r["recovery"] for r in rows if r["recovery"])),
                    unresolved_t7=dict(Counter(r["recovery"] for r in rows if r["t"] == 7)),
                    host_accepted_rows=len(rows), host_rejections=0)
    if name in ("standard_val_cubes", "reordered_val_cubes"):
        teacher = HegelPublicTeacher()  # Uses the frozen keyed memory decoder.
        if any(teacher.act(r["prompt_text"]) != json.loads(r["action_text"]) for r in rows):
            raise ValueError("Validation control changed the semantic command")
        cubes = defaultdict(dict)
        hits = position_hits = 0
        for row in rows:
            prompt = row["prompt_text"]
            position_hits += position_only(prompt) == row["verb"]
            prediction = slot_name_id_blind(prompt)
            hits += prediction == row["verb"]
            cubes[row["group_id"]][tuple(row["flips"])] = prediction
        active, alternate = pin_sensitivities(cubes)
        spec.update(position_only_accuracy=position_hits / len(rows), teacher_matches=len(rows),
                    slot_name_id_blind=dict(accuracy=hits / len(rows), active_sensitivity=active,
                                            alternate_sensitivity=alternate))
    if name == "val_exec_subset":
        spec["episode_counts"] = dict(Counter(r["mode"] for r in rows))
    bank = dict(spec, rows=rows)
    return dict(bank, dataset_sha256=data._digest(bank))


def _build(tokenizer):
    layout = verify_decision_token_layout(tokenizer)
    train = b1b.generate_b1b_train_worlds(64, TRAIN_SEED)
    val = generate_c3p1_val_worlds()
    custody = _val_custody(val, train)
    rows = _training_rows(train)
    for epoch in (0, 1):
        make_c3p1_epoch_batches(rows, epoch, TRAIN_SEED)
    standard, reordered, execution = _validation_rows(val)
    train_prompts = {r["prompt_text"] for r in rows}
    if any(r["prompt_text"] in train_prompts for bank in (standard, reordered, execution)
           for r in bank):
        raise ValueError("TRAIN and validation share prompt identities")
    banks = {name: _manifest(name, examples, worlds, tokenizer, layout)
             for name, examples, worlds in (
                 ("train", rows, train), ("train_ref_cubes", _train_reference(rows), train),
                 ("standard_val_cubes", standard, val), ("reordered_val_cubes", reordered, val),
                 ("val_exec_subset", execution, val))}
    if (banks["standard_val_cubes"]["position_only_accuracy"] != 1.
            or banks["reordered_val_cubes"]["position_only_accuracy"] > .55):
        raise ValueError("C3-P1 positional control did not separate the two layouts")
    return banks, custody


def build_c3p1_datasets(tokenizer):
    """CPU only. Production loads the exact banks authenticated by the certificate."""
    return _build(tokenizer)[0]


def c3p1_dataset_path(directory, name):
    if name not in DATASET_SIZES:
        raise ValueError("Unknown C3-P1 dataset")
    return Path(directory) / f"xpsr96_route_c_c3p1_{name}.json"


def _summary(bank):
    return {k: v for k, v in bank.items() if k != "rows"}


def load_c3p1_datasets(datasets_dir, certificate):
    """Verify every bank against a trusted certificate, with no DEV generator calls."""
    if (certificate.get("protocol") != ROUTE_C_C3P1_PROTOCOL
            or certificate.get("passed") is not True
            or set(certificate["datasets"]) != set(DATASET_SIZES)):
        raise ValueError("Invalid C3-P1 CPU certificate")
    banks = {}
    for name, count in DATASET_SIZES.items():
        path = c3p1_dataset_path(datasets_dir, name)
        bank = json.loads(path.read_text(encoding="utf-8"))
        split, prefix = ((b1b.SPLIT, f"train-b1b-{TRAIN_SEED}-") if name.startswith("train")
                         else (VAL_SPLIT, f"train-c3p1-val-{VAL_SEED}-"))
        if (bank.get("name") != name or bank.get("protocol") != ROUTE_C_C3P1_PROTOCOL
                or bank.get("arm") != "hegel" or bank.get("split") != split
                or _summary(bank) != certificate["datasets"][name]
                or len(bank["rows"]) != count
                or any(r["split"] != split or not r["world_id"].startswith(prefix)
                       or r["domain"] not in DOMAINS for r in bank["rows"])
                or bank["dataset_sha256"] != data._digest(
                    {k: v for k, v in bank.items() if k != "dataset_sha256"})):
            raise ValueError("C3-P1 dataset digest or custody mismatch")
        banks[name] = bank
    return banks


def certify_route_c_c3p1_cpu(model, *, out_path=None, datasets_dir=None):
    """Qualify the pinned local tokenizer and publish deterministic manifests."""
    if isinstance(model, (str, Path)):
        directory = Path(model).expanduser()
        tokenizer = load_xpsr_tokenizer(directory)
    else:
        tokenizer = model
        directory = getattr(model, "name_or_path", None)
    if not directory:
        raise ValueError("Six local tokenizer assets are required")
    provenance = verify_xpsr_tokenizer(tokenizer, directory, require_pinned=True)
    banks, custody = _build(tokenizer)
    maxima = {field: max(b[field] for b in banks.values()) for field in
              ("max_prompt_tokens", "max_action_tokens", "max_total_tokens", "memory_tokens")}
    # A neural rollout may visit histories outside the clean public replays.
    # Include the frozen conservative bound for the full validation population.
    audit = data._Preflight(tokenizer)
    val = generate_c3p1_val_worlds()
    bounds = [memory.reachable_token_bounds(w, audit.count) for w in val]
    reachable = max(b["prompt"]["hegel"] for b in bounds) + audit.overhead
    max_memory = max(b["memory"]["hegel"] for b in bounds)
    reserved = max(maxima["max_prompt_tokens"], reachable) + MAX_NEW_TOKENS
    if (reserved > MAX_MODEL_WINDOW or maxima["max_action_tokens"] > MAX_NEW_TOKENS
            or max_memory > MAX_MEMORY_TOKENS):
        raise ValueError("C3-P1 token overflow")
    preflight = dict(passed=True, prompt_overflows=0, action_overflows=0,
                     bounded_val_worlds=len(val), max_reachable_tokens=reachable,
                     max_reachable_memory_tokens=max_memory,
                     max_reserved_tokens=reserved, **maxima)
    cert = dict(protocol=ROUTE_C_C3P1_PROTOCOL, passed=True, arm="hegel", tokenizer=provenance,
                train_seed=TRAIN_SEED, val_seed=VAL_SEED, custody=custody, preflight=preflight,
                datasets={name: _summary(bank) for name, bank in banks.items()},
                **verify_decision_token_layout(tokenizer))
    if datasets_dir is not None:
        for name, bank in banks.items():
            with training.atomic_file(c3p1_dataset_path(datasets_dir, name)) as tmp:
                tmp.write_text(data._json(bank) + "\n", encoding="utf-8")
    if out_path is not None:
        training.write_json(out_path, cert)
    return cert
