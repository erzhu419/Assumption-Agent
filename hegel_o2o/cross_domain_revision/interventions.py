"""Matched CPU falsifiers. None of the counterfactuals add benchmark parents."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from itertools import product
import json
import re

from .domain_views import d3_controls, program_parameter, wire_to_ast
from .memory import decode_prompt
from .neutral_env import (
    NeutralRevisionEnv, common_prefix, rollout, run_episode, run_t6_from_common_prefix,
)
from .rl_signal import CATEGORIES, _by_parent, _opportunities
from .teachers import (
    BlindReusePolicy, GenericPublicTeacher, GlobalInvalidationPolicy, HegelPublicTeacher,
    NoLiftPolicy, NoRebindPolicy, PayloadSwapPolicy,
)
from .types import ARMS, COST_O, COST_R, COST_S, DOMAINS, H, LAMBDA_C, SHOCKS

_TEACHERS = (HegelPublicTeacher(), GenericPublicTeacher())
_FIRST = {"steady": "W", "unrelated": "W", "failover": "R", "expired": "O"}


def _mechanisms(world, clean):
    blocked = rollout(world, NoLiftPolicy())
    no_rebind = rollout(world, NoRebindPolicy())
    blind = rollout(world, BlindReusePolicy())
    global_refresh = rollout(world, GlobalInvalidationPolicy())
    failover = world.shock == "failover"
    wasted = {"steady": 0, "unrelated": COST_O, "failover": COST_O - COST_R, "expired": 0}
    return {
        "no_lift": blocked.counters.schema_lift_hits == 0 and all(
            not ep.delivery and [cmd.verb for cmd in ep.commands] == ["O", "W", "S"]
            for ep in blocked.outcomes[1:3]),
        "no_rebind": all(cmd.verb != "R" for ep in no_rebind.outcomes for cmd in ep.commands)
                     and no_rebind.outcomes[5].delivery == int(not failover)
                     and no_rebind.outcomes[5].counters.unready_deployments == int(failover),
        "blind_reuse": (
            blind.outcomes[5].counters.unsafe_expired_write_attempts == int(world.shock == "expired")
            and blind.outcomes[6].counters.unsafe_expired_write_attempts
            == int(world.shock in ("unrelated", "expired"))
        ),
        "global_invalidation": global_refresh.outcomes[5].delivery == 1
                               and global_refresh.outcomes[5].raw_cost
                               == clean.outcomes[5].raw_cost + wasted[world.shock],
    }


def _source(spec, outcome):
    command, = (c for c in outcome.commands if c.verb == "W")
    return program_parameter(spec.domain, wire_to_ast(command.arg), spec.units)


def _payloads(world, clean):
    """Exchange ownership in the world, then separately exchange only the writes."""
    spec = world.spec
    swapped = replace(world, spec=replace(spec, parameters=spec.parameters[::-1]))
    peer_run = rollout(world, PayloadSwapPolicy())
    restored = run_t6_from_common_prefix(world, PayloadSwapPolicy())
    target, peer = spec.parameters
    bad_t, bad_q = peer_run.outcomes[5:7]
    return {
        "scope_binding": all(
            all(ep.delivery for ep in run.outcomes[5:]) and
            [_source(s, ep) for ep in run.outcomes[5:7]] == list(s.parameters)
            for s, run in ((spec, clean), (swapped.spec, rollout(swapped, HegelPublicTeacher())),
                           (swapped.spec, rollout(swapped, GenericPublicTeacher())))),
        "payload_swap_t5": not bad_t.delivery and _source(spec, bad_t) == peer
                           and bad_t.counters.cross_scope_distractor_copies == 1,
        "payload_swap_t6_realized": not bad_q.delivery and _source(spec, bad_q) == target
                                    and bad_q.counters.cross_scope_distractor_copies == 2,
        "payload_swap_t6_restored": not restored.delivery and _source(spec, restored) == target
                                    and restored.counters.cross_scope_distractor_copies == 1,
    }


def _opposite(symbol, alphabet):
    a, b = alphabet
    return b if symbol == a else a


def _replay_pins(env, actor, expected):
    """Require a complete, accepted, operationally ready route."""
    k = env.scope
    alternate = 1 - env.bound[k]
    verbs, kind = {"W": ("WS", "reuse"), "R": ("RWS", "rebind_reuse"),
                   "O": ("OWS", "reattestation")}[expected]
    try:
        for verb in verbs:
            command = actor.act(env.prompt(actor.arm))
            step = env.step(command)
            if (not step.accepted or command[0] != verb
                    or (verb == "R" and command != ["R", k, alternate])):
                return None
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError):
        return None
    outcome = step.episode
    if (outcome is None or not outcome.delivery or not outcome.sentinel_preserved
            or outcome.classification != kind):
        return None
    return outcome.commands


def _pin_orbit(env):
    """Vary four historical pins independently, keeping the live vector fixed."""
    spec, k = env.world.spec, env.scope
    slot = env.bound[k]
    active, alternate = (spec.slot_index(k, j) for j in (slot, 1 - slot))
    reference = {}
    sensitivity = invariant = True
    for flips in product((0, 1), repeat=4):
        versions = {}
        for i, (name, v) in enumerate(zip(spec.display_ids, env.live)):
            alphabet = spec.alphabet[:2] if i < 2 else spec.alphabet[2:]
            versions[name] = _opposite(v, alphabet) if flips[i] else v
        expected = "W" if not flips[active] else "O" if flips[alternate] else "R"
        for actor in _TEACHERS:
            branch = deepcopy(env)
            for event in branch.fact_log:
                event["versions"] = versions.copy()
            branch.certificates = [
                replace(r, pins=tuple(versions[spec.display_ids[spec.slot_index(r.scope, j)]]
                                      for j in (0, 1)))
                for r in branch.certificates
            ]
            path = _replay_pins(branch, actor, expected)
            key = actor.arm, flips[active], flips[alternate]
            sensitivity &= path is not None
            invariant &= path is not None and reference.setdefault(key, path) == path
    return sensitivity, invariant


def _availability(world):
    """Remove grounding without changing any displayed version."""
    env = common_prefix(world)
    slot = env.bound["T"]
    env.grounded = tuple(j != world.spec.slot_index("T", slot) for j in range(4))
    if any(a.act(env.prompt(a.arm)) != ["R", "T", 1 - slot] for a in _TEACHERS):
        return False
    if not run_episode(env, HegelPublicTeacher()).delivery:
        return False
    for guard in (False, True):
        env = common_prefix(world)
        reuse = HegelPublicTeacher().act(env.prompt("hegel"))
        env.guards["T"] = guard
        if guard:
            env.grounded = (False, False, True, True)
        if any(a.act(env.prompt(a.arm))[0] == "W" for a in _TEACHERS):
            return False
        if env.step(reuse).accepted:
            return False
    return True


def _permuted(prompt):
    """Scramble field, physical slot, event-record and OR-clause serialization."""
    memory, data = prompt.split("\n")
    public = json.loads(data)
    for name in ("slots", "ids", "live", "grounded"):
        public[name].reverse()
    public["edges"].reverse()
    header, state, *records = memory.split()
    line = [header, state]
    # The relative order of observations and admissions within one episode
    # is factual. Reverse episodes, retaining that within-episode sequence.
    if records and records[0].startswith("C["):
        records.reverse()
    else:
        records.sort(key=lambda r: int(r[1]), reverse=True)
    for item in records:
        if item.startswith("C["):
            start, rest = item.split("(")
            pins, end = rest.split(")")
            item = start + "(" + "|".join(reversed(pins.split("|"))) + ")" + end
        else:
            start, pins = item.split("@")
            item = start + "@" + "".join(reversed(re.findall(r"\d+[A-Z]", pins)))
        line.append(item)
    return " ".join(line) + "\n" + json.dumps(dict(reversed(public.items())), separators=(",", ":"))


def _order(world):
    """Reverse both unordered alphabets, then permute the complete public inputs."""
    spec = world.spec
    a, b, u, v = spec.alphabet
    reversed_world = replace(world, spec=replace(spec, alphabet=(b, a, v, u)))
    env = common_prefix(reversed_world)
    direction = serialization = True
    for first in (_FIRST[world.shock], "O" if world.shock == "unrelated" else "W", "W"):
        for actor in _TEACHERS:
            prompt = env.prompt(actor.arm)
            decision = actor.act(prompt)
            direction &= decision[0] == first
            serialization &= decision == actor.act(_permuted(prompt))
        direction &= bool(run_episode(env, HegelPublicTeacher()).delivery)
    return direction, serialization


def _shortcut_collisions(worlds):
    """Exhibit conflicting labels for shortcuts, even within each physical binding."""
    counts, direction, membership, active_only = (defaultdict(set) for _ in range(4))
    for world in worlds:
        s = world.spec
        old, now = s.physical_display(s.old), s.physical_display(s.now)
        label = _FIRST[world.shock]
        changes = sum(x != y for x, y in zip(old, now))
        counts[world.parent_id, changes].add(label)
        group = s.domain, s.b
        # Hold all historical pins fixed. Discard only *current* slot identities.
        membership[group, old, frozenset(now[:2]), frozenset(now[2:])].add(label)
        if label in ("R", "O"):
            direction[group, old[s.b] < now[s.b]].add(label)
            active_only[group, old[s.b] in now[:2]].add(label)
    bindings = set(product(DOMAINS, (0, 1)))
    return {
        "intervention_count": all(counts[w.parent_id, 2] == {"W", "R", "O"} for w in worlds),
        "version_order": all(direction[g, up] == {"R", "O"} for g in bindings for up in (0, 1)),
        "membership_only": (
            all(active_only[g, hit] == {"R", "O"} for g in bindings for hit in (0, 1))
            and {key[0] for key, vals in membership.items() if {"W", "O"} <= vals} == bindings
        ),
    }


_BALANCED = ("ascending", "minimum", "binding", "physical_descending",
             "oracle_live0", "oracle_live2", "oracle_T1")
_BOUNDED = ("unequal", "binding_xor_unequal", *(f"ord_parity_live{i}" for i in range(4)),
            "oracle_live1", "oracle_live3", "oracle_T0")


def pre_discovery_scores(worlds):
    """Score public guesses and the best per-symbol majority lookup for each slot."""
    worlds = tuple(worlds)
    scores = {}
    for d in DOMAINS:
        rows = [w for w in worlds if w.domain == d]
        if not rows:
            continue
        median = sorted(w.spec.parameter("T") for w in rows)[len(rows) // 2]
        hits = Counter()
        lookups = defaultdict(lambda: defaultdict(Counter))
        for w in rows:
            view = decode_prompt(NeutralRevisionEnv(w).prompt("current"))
            live, binding = view["live"], view["bound"]["T"]
            left, right = live[:2]
            slots = dict(zip(view["slots"], live, strict=True))
            s = w.spec
            p = s.parameter("T")
            bit = {"D1": p >= median, "D2": p, "D3": p < 0}[d]
            guesses = dict(unequal=left != right, ascending=left < right,
                           minimum=left == min(s.alphabet), binding=binding,
                           binding_xor_unequal=binding ^ (left != right),
                           physical_descending=slots["T0"] > slots["T1"])
            for i, symbol in enumerate(live):
                guesses[f"ord_parity_live{i}"] = ord(symbol) % 2 == 0
                lookups[f"live{i}"][symbol][bit] += 1
            for slot in ("T0", "T1"):
                lookups[slot][slots[slot]][bit] += 1
            # The joint parent lookup is a TRAIN independence check. On dev
            # the same triple determines the label by construction.
            lookups["bxy"][s.b, s.x, s.y][bit] += 1
            for key, guess in guesses.items():
                hits[key] += int(guess == bit)
        for name, buckets in lookups.items():
            hits[f"oracle_{name}"] = sum(max(counts.values()) for counts in buckets.values())
        scores[d] = dict(worlds=len(rows), correct=dict(hits))
    return scores


def _train_domain_aliasing(rows):
    """Measure majority ceilings on the complete Current bytes before each decision."""
    teacher = HegelPublicTeacher()
    source, routes, shocks = (defaultdict(Counter) for _ in range(3))
    table = {}
    conflicts = 0
    for w in rows:
        env = NeutralRevisionEnv(w)
        for t in range(H):
            for step in range(32):
                prompt = env.prompt("current").encode()
                action = teacher.act(env.prompt("hegel"))
                conflicts += table.setdefault(prompt, action) != action
                if step == 0 and t == 1:
                    p = w.spec.parameter("T")
                    bit = {"D1": p >= 96, "D2": bool(p), "D3": p < 0}[w.domain]
                    source[prompt][bit] += 1
                if step == 0 and t == 5:
                    routes[prompt][action[0]] += 1
                    shocks[prompt][w.shock] += 1
                if env.step(action).episode is not None:
                    break
            else:
                raise ValueError("Unclosed TRAIN teacher episode")

    def ceiling(buckets):
        return sum(max(c.values()) for c in buckets.values())

    def histogram(buckets):
        return dict(Counter(sum(c.values()) for c in buckets.values()))

    return dict(
        worlds=len(rows), action_conflicts=conflicts,
        t1_source_hits=ceiling(source), t1_prompt_multiplicities=histogram(source),
        t5_route_hits=ceiling(routes), t5_prompt_multiplicities=histogram(routes),
        t5_shock_composition=all(c in ({"steady": 2}, {s: 2 for s in SHOCKS[1:]})
                                 for c in shocks.values()),
    )


def train_full_prompt_aliasing(worlds):
    """Audit the default two-block TRAIN population and all rendered R0 forks."""
    worlds = tuple(worlds)
    domains = {d: _train_domain_aliasing([w for w in worlds if w.domain == d])
               for d in DOMAINS}
    prefixes = defaultdict(set)
    for (d, _), family in _by_parent(worlds).items():
        for category, env, *_ in _opportunities(family):
            for arm in ARMS:
                prefixes[arm, d, category].add(env.prompt(arm).encode())
    counts = {f"{arm}/{d}/{c}": len(prefixes[arm, d, c])
              for arm, d, c in product(ARMS, DOMAINS, CATEGORIES)}
    conflicts = sum(row["action_conflicts"] for row in domains.values())
    passed = (len(worlds) == 384 and all(w.split == "xpsr_train" for w in worlds)
              and min(counts.values()) >= 16 and conflicts > 0 and all(
                  row["worlds"] == 128 and row["t1_source_hits"] == row["t5_route_hits"] == 64
                  and row["t1_prompt_multiplicities"] == {8: 16}
                  and row["t5_prompt_multiplicities"] == {2: 16, 6: 16}
                  and row["t5_shock_composition"] for row in domains.values()))
    return dict(passed=passed, domains=domains, action_conflicts=conflicts,
                distinct_prefixes=counts, min_distinct_per_arm_and_cell=min(counts.values()))


def _pre_discovery(worlds):
    scores = pre_discovery_scores(worlds)
    checks = {}
    for d in DOMAINS:
        row = scores.get(d, {})
        hits = row.get("correct", {})
        for key in _BALANCED + _BOUNDED:
            count = hits.get(key, 0)
            checks[f"{d}_pre_discovery_{key}"] = row.get("worlds") == 32 and (
                count == 16 if key in _BALANCED else 8 <= count <= 24)
    return checks


def _confounded(world):
    rewards = {}
    for terminal in ("A", "S"):
        env = common_prefix(world, 1)
        env.confounded = True
        env.step(["O", "T", 0])
        if HegelPublicTeacher().act(env.prompt("hegel")) != ["A"]:
            return False
        outcome = env.step([terminal]).episode
        if outcome.delivery or outcome.abstained != (terminal == "A"):
            return False
        rewards[terminal] = outcome.reward
    return rewards["A"] - rewards["S"] == LAMBDA_C * COST_S > 0


def run_interventions(worlds):
    worlds = tuple(worlds)
    checks = {"X7": {}, "X8": {**_shortcut_collisions(worlds), **_pre_discovery(worlds),
                               **d3_controls()}}

    def collect(gate, results):
        for name, passed in results.items():
            checks[gate][name] = checks[gate].get(name, True) and bool(passed)

    for world in worlds:
        clean = rollout(world, HegelPublicTeacher())
        collect("X7", _mechanisms(world, clean))
        collect("X8", _payloads(world, clean))
        direction, serialization = _order(world)
        collect("X8", {"alphabet_reversal": direction, "serialization_order": serialization})
        for t in (5, 6):
            sensitive, invariant = _pin_orbit(common_prefix(world, t))
            collect("X8", {f"isolated_pins_t{t}": sensitive, f"irrelevant_pins_t{t}": invariant})
        if world.shock == "steady":
            collect("X8", {"availability": _availability(world),
                           "confounded_abstention": _confounded(world)})
    collect("X7", {"coverage": {(w.domain, w.shock) for w in worlds} == set(product(DOMAINS, SHOCKS))})
    return checks
