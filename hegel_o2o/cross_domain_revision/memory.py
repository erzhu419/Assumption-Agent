"""Public projections for the same neutral machine.

The first line is the budgeted store. The rest is the common current task.
An admitted program has a unique public encoding (scale, source or slope).
An observation is recorded separately by query and exact reading or permutation.
Both expand deterministically using the public domain and unit dictionary.
"""

from __future__ import annotations

import json
import re
from fractions import Fraction as F

from ..schema_lift import BinOp, Const, IfElse, SchemaAST
from .domain_views import (
    ast_to_wire, make_program, observe, program_parameter,
    public_probe, public_query, wire_to_ast,
)
from .types import (
    COSTS, H, LAMBDA_C, MAX_ADM_PER_EPISODE, MAX_ADM_PER_WORLD,
    MAX_ATTEMPTS_PER_EPISODE, MAX_OBS_PER_EPISODE, MAX_OBS_PER_WORLD,
)

_TARIFF = {verb: str(raw) for verb, raw in COSTS.items()}
_SCHEMA = {
    "D1": (["amount"], ["amount", "unit"]),
    "D2": (["bag"], ["bag", "rank_0", "rank_1"]),
    "D3": (["x", "a"], ["x", "a", "prev_state.prev_x"]),
}
_CODE = {"D1": "scale", "D2": "rank_", "D3": "beta"}
_EVENT_KEYS = ("verb", "arg", "accepted", "observation")
_FLAT_EVENT = re.compile(r"^([OA])([0-7])([TQ])([012LW]):([^@]+)@((?:\d+[A-Z]){4})$")


def memory_text(prompt: str) -> str:
    return prompt.partition("\n")[0]


def _fact(record) -> dict:
    return dict(t=record.t, scope=record.scope, pins=list(record.pins),
                ast=record.ast, q=record.q, observation=record.observation)


def _ids(view, scope):
    by_slot = dict(zip(view["slots"], view["ids"], strict=True))
    return by_slot[scope + "0"], by_slot[scope + "1"]


def _program(view, ast):
    d = view["domain"]
    return _CODE[d] + str(program_parameter(d, ast, tuple(view["units"])))


def _decode_program(view, program):
    d = view["domain"]
    if not program.startswith(_CODE[d]):
        raise ValueError("Mismatched program domain")
    value = program[len(_CODE[d]):]
    return make_program(d, F(value) if d == "D3" else int(value), tuple(view["units"]))


def _reading(domain, observation):
    if domain == "D2":
        return "".join(str(observation[0].index(row)) for row in observation[-1])
    return observation[-1]


def _observation(view, q, reading):
    d = view["domain"]
    data = public_probe(d, tuple(view["units"]), q)
    if d == "D2":
        if sorted(reading) != list(map(str, range(len(data[0])))):
            raise ValueError("Invalid rank permutation")
        reading = [data[0][int(i)] for i in reading]
    elif d == "D1":
        reading = int(reading)
    elif not re.fullmatch(r"-?\d+(?:/[1-9]\d*)?", reading):
        raise ValueError("Invalid lag reading")
    return [*data, reading]


def _certificate(view, record):
    d, k = view["domain"], record["scope"]
    clause = "|".join(f"{name}={pin}" for name, pin in
                      zip(_ids(view, k), record["pins"], strict=True))
    program = _program(view, record["ast"])
    reading = _reading(d, record["observation"])
    return f"C[{k}@{d}:G_{k}&({clause}):{program}:t{record['t']}:O{record['q']}={reading}]"


def _decode_certificate(view, text):
    head, clause, program, stamp, probe = text[2:-1].split(":")
    scope, source = head.split("@")
    if source != view["domain"] or not clause.startswith(f"G_{scope}&("):
        raise ValueError("Mismatched certificate")
    numbered = clause.partition("(")[2][:-1].split("|")
    by_id = dict(pair.split("=") for pair in numbered)
    query, reading = probe.split("=")
    q = int(query[1:])
    return dict(t=int(stamp[1:]), scope=scope, pins=[by_id[i] for i in _ids(view, scope)],
                ast=_decode_program(view, program), q=q, observation=_observation(view, q, reading))


def _event(view, event):
    versions = "".join(f"{i}{pin}" for i, pin in event["versions"].items())
    if event["kind"] == "OBS":
        prefix, action, payload = "O", event["q"], _reading(view["domain"], event["observation"])
    elif event["kind"] == "ADM":
        prefix, action, payload = "A", event["verb"], _program(view, event["ast"])
    else:
        raise ValueError("Unknown event")
    return f"{prefix}{event['t']}{event['scope']}{action}:{payload}@{versions}"


def _decode_event(view, text):
    match = _FLAT_EVENT.fullmatch(text)
    if not match:
        raise ValueError("Invalid flat event")
    prefix, stamp, scope, action, payload, snapshot = match.groups()
    versions = dict(re.findall(r"(\d+)([A-Z])", snapshot))
    if len(versions) != 4 or set(versions) != set(view["ids"]):
        raise ValueError("Invalid dependency snapshot")
    event = dict(t=int(stamp), scope=scope, versions=versions)
    if prefix == "O" and action in "012":
        q = int(action)
        event.update(kind="OBS", q=q, observation=_observation(view, q, payload))
    elif prefix == "A" and action in "LW":
        event.update(kind="ADM", verb=action, ast=_decode_program(view, payload))
    else:
        raise ValueError("Invalid event action")
    return event


def encode_prompt(view: dict, arm: str) -> str:
    """Render an actor-visible view, also usable for isolated factual interventions."""
    if arm not in _PROJECTIONS:
        raise ValueError("Unknown projection")
    public = dict(view)
    certificates = public.pop("certificates", ())
    facts = public.pop("fact_events", ())
    line = ["M", "S"]
    if arm == "hegel":
        line.extend(_certificate(view, r) for r in certificates)
    elif arm == "generic":
        line.extend(_event(view, f) for f in facts)
    public["events"] = [[event[key] for key in _EVENT_KEYS] for event in view["events"]]
    return " ".join(line) + "\n" + json.dumps(public, separators=(",", ":"))


def decode_prompt(prompt: str) -> dict:
    line, data = prompt.split("\n", 1)
    view = json.loads(data)
    header, state, *records = line.split()
    if (header, state) != ("M", "S"):
        raise ValueError("Invalid memory envelope")
    view["events"] = [dict(zip(_EVENT_KEYS, event, strict=True)) for event in view["events"]]
    view["certificates"], view["fact_events"] = [], []
    for item in records:
        if item.startswith("C["):
            view["certificates"].append(_decode_certificate(view, item))
        else:
            view["fact_events"].append(_decode_event(view, item))
    return view


def _public(env):
    domain, spec = env.world.domain, env.world.spec
    episode = spec.episodes[env.t]
    queries = (0,) if env.confounded else (0, 1, 2)
    if episode.scope == "-":
        queries = ()
    return dict(
        t=env.t, domain=domain, scope=episode.scope,
        schema=_SCHEMA[domain], units=spec.units, ids=spec.display_ids,
        slots=spec.slots, guards=env.guards,
        support=["G_T&(T0|T1)", "G_Q&(Q0|Q1)"],
        edges=spec.graph.edges, live=env.live,
        grounded=env.grounded, bound=env.bound,
        query=public_query(domain, spec.units, env.t),
        probes={str(q): public_probe(domain, spec.units, q) for q in queries},
        actions="I k|O k q|L k ast|W k ast|R k j|S|A",
        tariff={**_TARIFF, "O": str(env.cost_o)}, weight=str(LAMBDA_C), events=env.public_events,
    )


class CurrentMemory:
    arm = "current"

    @staticmethod
    def render(env) -> str:
        return encode_prompt(_public(env), "current")


class HegelMemory:
    arm = "hegel"

    @staticmethod
    def render(env) -> str:
        view = _public(env)
        view["certificates"] = [_fact(r) for r in env.certificates]
        return encode_prompt(view, "hegel")


class GenericMemory:
    arm = "generic"

    @staticmethod
    def render(env) -> str:
        view = _public(env)
        view["fact_events"] = env.fact_log
        return encode_prompt(view, "generic")


_PROJECTIONS = {cls.arm: cls for cls in (CurrentMemory, HegelMemory, GenericMemory)}


def render(env, arm: str) -> str:
    return _PROJECTIONS[arm].render(env)


def reachable_token_bounds(world, count):
    """Upper bounds over all protocol histories in a fixed, unmodified world.

    The pinned Qwen pre-tokenizer and proxy split at record boundaries. Count
    each record with its leading space. Independently maximize each episode
    slot, then take the largest slots allowed by each world quota. This also
    covers histories ending mid-episode and permits mutually exclusive choices.
    """
    from .neutral_env import NeutralRevisionEnv

    env = NeutralRevisionEnv(world)
    spec = world.spec
    obs_slots, adm_slots, cert_slots = [], [], []
    pins = {"T": set(), "Q": set()}
    body_bytes = 0
    # All public non-observation events have a single-letter verb, a digit
    # or null argument, a boolean and a null result. Include a comma per event.
    other_bytes = len('["W",null,false,null],')
    obs_bytes = other_bytes
    while env.t < H:
        view = _public(env)
        # Binding changes replace one digit. Confounding only removes probes.
        body = encode_prompt(view, "current").removeprefix("M S")
        body_bytes = max(body_bytes, len(body.encode("ascii")))
        k = env.scope
        if k != "-":
            data = dict(t=env.t, scope=k)
            versions = dict(zip(spec.display_ids, env.live, strict=True))
            ast = make_program(world.domain, spec.parameter(k), spec.units)
            admission = dict(data, versions=versions, kind="ADM", ast=ast)
            writes = {verb: count(" " + _event(view, dict(admission, verb=verb)))
                      for verb in ("L", "W")}
            # The first admission of a scope can only be L. A later episode
            # may still start with L if all earlier opportunities were skipped.
            first = writes["L"] if not pins[k] else max(writes.values())
            adm_slots.append(first)
            adm_slots.extend([max(writes.values())] * (MAX_ADM_PER_EPISODE - 1))
            pins[k].add(tuple(env.live[spec.slot_index(k, j)] for j in (0, 1)))
            obs_max = cert_max = 0
            for q in (0, 1, 2):
                reading = observe(world.domain, spec.parameter(k), spec.units, q)
                wire = json.dumps(["O", q, True, reading], separators=(",", ":"))
                obs_bytes = max(obs_bytes, len(wire.encode("ascii")) + 1)
                evidence = dict(data, q=q, observation=reading)
                event = dict(evidence, versions=versions, kind="OBS")
                obs_max = max(obs_max, count(" " + _event(view, event)))
                if q:
                    # Reuse can retain a historical pair of pins and reading.
                    for pair in pins[k]:
                        record = dict(evidence, ast=ast, pins=pair)
                        cert_max = max(cert_max, count(" " + _certificate(view, record)))
            obs_slots.extend([obs_max] * MAX_OBS_PER_EPISODE)
            cert_slots.extend([cert_max] * MAX_ADM_PER_EPISODE)
        env.step(["A"])

    header = count("M S")
    memory = dict(
        current=header,
        generic=(header + sum(sorted(obs_slots, reverse=True)[:MAX_OBS_PER_WORLD])
                 + sum(sorted(adm_slots, reverse=True)[:MAX_ADM_PER_WORLD])),
        hegel=header + sum(sorted(cert_slots, reverse=True)[:MAX_ADM_PER_WORLD]),
    )
    # At most one extra rejection is public. Both counters use at most one
    # token per ASCII byte in the common suffix, including its initial newline.
    body_bytes += (MAX_OBS_PER_EPISODE * obs_bytes
                   + (MAX_ATTEMPTS_PER_EPISODE + 1 - MAX_OBS_PER_EPISODE) * other_bytes)
    return dict(memory=memory, prompt={arm: n + body_bytes for arm, n in memory.items()})


def _recover_for_audit(flat):
    """Reconstruct lineage only in the audit, never in the actor's decoder."""
    paid, evidence = {}, {}
    for event in flat["fact_events"]:
        t, k = event["t"], event["scope"]
        if event["kind"] == "OBS":
            if event["q"]:
                paid[t, k] = event
            continue
        if (t, k) in paid:
            reading = paid[t, k]
            pins = [event["versions"][i] for i in _ids(flat, k)]
            evidence[k] = pins, reading["q"], reading["observation"]
        pins, q, obs = evidence[k]
        yield dict(t=t, scope=k, pins=pins, ast=event["ast"], q=q, observation=obs)


def _parity(env):
    structured, flat, current = (env.prompt(arm) for arm in ("hegel", "generic", "current"))
    if not (structured.split("\n")[1] == flat.split("\n")[1] == current.split("\n")[1]):
        return False
    raw = memory_text(flat)
    events = decode_prompt(flat)
    lineage = decode_prompt(structured)
    return (memory_text(current) == "M S" and "C[" not in raw and "G_" not in raw
            and not events["certificates"] and not lineage["fact_events"]
            and events["fact_events"] == env.fact_log
            and encode_prompt(events, "generic") == flat
            and len(env.fact_log) == len(raw.split()) - 2
            and list(_recover_for_audit(events)) == lineage["certificates"]
            == [_fact(r) for r in env.certificates])


def verify_lossless_parity(world) -> bool:
    """Audit every clean turn plus two distinct admissions at the same timestamp."""
    from .neutral_env import NeutralRevisionEnv
    from .teachers import HegelPublicTeacher

    env, actor = NeutralRevisionEnv(world), HegelPublicTeacher()
    while env.t < H:
        if not _parity(env):
            return False
        action = actor.act(env.prompt("hegel"))
        before = len(env.fact_log), len(env.certificates)
        result = env.step(action)
        if not result.accepted:
            return False
        added = len(env.fact_log) - before[0], len(env.certificates) - before[1]
        if added != (int(action[0] in ("O", "L", "W")), int(action[0] in ("L", "W"))):
            return False
    stress = NeutralRevisionEnv(world)
    stress.step(["S"])
    stress.step(["O", "T", 1])
    lift = actor.act(stress.prompt("hegel"))
    if not all(stress.step(cmd).accepted for cmd in (lift, ["O", "T", 2], ["W", "T", lift[2]])):
        return False
    return ([r.q for r in stress.certificates] == [1, 2]
            and [e["kind"] for e in stress.fact_log] == ["OBS", "ADM", "OBS", "ADM"]
            and _parity(stress))


def _equivalent(wire, domain):
    ast = wire_to_ast(wire)
    root = (IfElse(Const(True), ast.root, ast.root) if domain == "D2"
            else BinOp("+", Const(0), ast.root))
    return ast_to_wire(SchemaAST(root, ast.old_fields))


def verify_current_anti_steganography(world) -> bool:
    """Vary rejected traffic, equivalent spellings and the entire admission history."""
    from .neutral_env import NeutralRevisionEnv
    from .teachers import HegelPublicTeacher

    clean, forward, reverse, extra, empty = (NeutralRevisionEnv(world) for _ in range(5))
    actor = HegelPublicTeacher()
    while clean.t < 5:
        command = actor.act(clean.prompt("hegel"))
        clean.step(command)
        extra.step(command)
        if command[0] == "L":
            _, k, program = command
            if not (extra.step(["O", k, 2]).accepted and extra.step(["W", k, program]).accepted):
                return False
        if command[0] == "S":
            empty.step(["A"])
        for env, order in ((forward, "WL"), (reverse, "LW")):
            if command[0] == "O":
                scope = command[1]
                for verb in order:
                    env.step(["I", scope])
                    env.step([verb, scope, ast_to_wire(SchemaAST(Const(0)))])
                    if env.events[-1]["accepted"]:
                        return False
            if command[0] == "L":
                env.step(["L", command[1], _equivalent(command[2], world.domain)])
                if not env.events[-1]["accepted"]:
                    return False
            else:
                env.step(command)
    return (clean.prompt("current") == extra.prompt("current") == empty.prompt("current") and
            clean.certificates == forward.certificates == reverse.certificates and
            all(clean.prompt(arm) == forward.prompt(arm) == reverse.prompt(arm)
                for arm in _PROJECTIONS))
