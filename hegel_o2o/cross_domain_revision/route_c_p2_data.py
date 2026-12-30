"""Public CHECK syntax and deterministic, host-replayed C3-P2 TRAIN banks."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import re

from .. import _g1_training as training
from . import families, memory, neural_data as data, route_b_data as b1b, route_c_data as p1
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, encode_xpsr_action, load_xpsr_tokenizer,
    parse_neural_action, verify_xpsr_tokenizer, _unique_object,
)
from .neutral_env import common_prefix, run_episode
from .route_c_data import (
    BANK_COUNTS, RECOVERIES, TRAIN_SEED, VAL_SEED, VAL_SPLIT, c3p1_orbit_env,
    generate_c3p1_val_worlds, pin_sensitivities,
)
from .route_c_p2_protocol import ROUTE_C_C3P2_PROTOCOL, current_implementation_files_sha256
from .teachers import HegelPublicTeacher
from .types import DOMAINS, MAX_MEMORY_TOKENS

CHECK_FIELDS = ("scope_bound", "active_id", "old_a", "live_a", "alt_id", "old_b", "live_b")
VERB_TOKEN_IDS = dict(W=54, R=49, O=46, L=43, S=50, A=32)
DATASET_SIZES = dict(train_epoch0=4096, train_epoch1=4096, train_ref_cubes=384,
                     standard_val_cubes=1536, reordered_val_cubes=1536,
                     val_recovery_probes=256, val_exec_subset=288)
RETENTION_COUNTS = dict(discovery_o=64, paid_discovery_l=64, paid_recall_w=64, rebind_w=64,
                        legacy_s=64, confounded_a=64, settle_l_s=32, settle_ow_s=32,
                        settle_rw_s=32, settle_wr_s=32)
_CHECK = re.compile(r'CHECK ([TQ][01]) ([0-9]{2}) ([A-Z?]) ([A-Z]) ([0-9]{2}) ([A-Z?]) ([A-Z])')
_P1_CERT_SHA256 = "67e50779262fa1b6bb53d54506519c2cfe6a0cd9c03c15800b724a7f2e74bbc7"


def requires_check_prefix(prompt_text: str) -> bool:
    view = memory.decode_prompt(prompt_text)
    return (view["t"] >= 5 and view["scope"] in ("T", "Q")
            and not any(e["accepted"] and (e["verb"] in ("R", "L")
                        or (e["verb"] == "O" and e["arg"] in (1, 2)))
                        for e in view["events"]))


def extract_check_operands(prompt_text: str, arm: str) -> tuple[str, str, str, str, str, str, str]:
    """Read only the projection. Missing evidence, including a missed lift, yields '?'."""
    view = memory.decode_prompt(prompt_text)
    scope = view["scope"]
    if scope not in ("T", "Q"):
        raise ValueError("CHECK needs a focal scope")
    bound = view["bound"][scope]
    by_slot = dict(zip(view["slots"], zip(view["ids"], view["live"], strict=True), strict=True))
    active_id, live_a = by_slot[f"{scope}{bound}"]
    alt_id, live_b = by_slot[f"{scope}{1 - bound}"]
    old_a = old_b = "?"
    if arm == "hegel":
        # Break episode ties using public content in active/alternate order,
        # independent of record order and physical slot relabeling.
        latest = max((c for c in view["certificates"]
                      if c["scope"] == scope and c["q"] in (1, 2)),
                     key=lambda c: (c["t"], c["q"], c["pins"][bound], c["pins"][1 - bound]),
                     default=None)
        if latest is not None:
            old_a, old_b = latest["pins"][bound], latest["pins"][1 - bound]
    elif arm == "generic":
        def event_order(item):
            idx, event = item
            return event["t"], 0 if event["kind"] == "OBS" else 1, idx

        paid = set()
        for _, event in sorted(enumerate(view["fact_events"]), key=event_order):
            if event["scope"] != scope:
                continue
            if event["kind"] == "OBS" and event["q"] in (1, 2):
                paid.add(event["t"])
            elif event["kind"] == "ADM" and event["t"] in paid:
                versions = event["versions"]
                old_a, old_b = versions[active_id], versions[alt_id]
    elif arm != "current":
        raise ValueError("Unknown public projection")
    return f"{scope}{bound}", active_id, old_a, live_a, alt_id, old_b, live_b


def format_check_action(prompt_text: str, action: list, arm: str = "hegel") -> str:
    wire = json.dumps(action, separators=(",", ":"))
    if not requires_check_prefix(prompt_text):
        return wire
    line = "CHECK " + " ".join(extract_check_operands(prompt_text, arm))
    if not _CHECK.fullmatch(line):
        raise ValueError("Public operands outside CHECK grammar")
    return line + "\n" + wire


def parse_c3p2_action(raw_text: str, *, require_check: bool) -> dict:
    """Parse syntax only. Preserve prefix observations even on a truncated command."""
    raw = raw_text if isinstance(raw_text, str) else ""
    line, lf, command = raw.partition("\n")
    present = line.startswith("CHECK")
    match = _CHECK.fullmatch(line) if lf else None
    if require_check:
        valid_prefix = bool(match and command.startswith('["'))
        wire = parse_neural_action(command) if valid_prefix else None
        if wire is not None and command != json.dumps(wire, separators=(",", ":")):
            wire = None
    else:
        valid_prefix = not present
        wire = parse_neural_action(raw) if valid_prefix else None
    return dict(wire=wire, syntax_valid=wire is not None, check_required=require_check,
                check_present=present, check_syntax_valid=valid_prefix,
                check_line=line if present else None,
                operands=match.groups() if match and valid_prefix else None)


def score_check_operands(predicted_operands, expected_operands):
    """Offline scoring only. A malformed tuple earns no field credit."""
    if len(expected_operands) != len(CHECK_FIELDS):
        raise ValueError("Expected seven reference operands")
    valid = isinstance(predicted_operands, (list, tuple)) and len(predicted_operands) == 7
    hits = {name: valid and predicted_operands[i] == expected_operands[i]
            for i, name in enumerate(CHECK_FIELDS)}
    return dict(exact_operand_tuple=all(hits.values()), field_correct=hits)


def annotate_c3p2_token_spans(tokenizer, action_text, require_check):
    """Partition one complete EOS-inclusive actor sequence by exact character offsets.

    A BPE piece such as ' B' belongs to the letter. A standalone space belongs
    to the wrapper. A piece crossing two fields or the JSON boundary is invalid.
    """
    parsed = parse_c3p2_action(action_text, require_check=require_check)
    if not parsed["syntax_valid"] or parsed["wire"][0] not in VERB_TOKEN_IDS:
        raise ValueError("Invalid C3-P2 supervision command")
    encoded = tokenizer(action_text, add_special_tokens=False, return_offsets_mapping=True)
    if len(encoded["input_ids"]) + 1 > MAX_NEW_TOKENS:
        raise ValueError("C3-P2 action overflow requires prospective 160-token recertification")
    ids = encode_xpsr_action(tokenizer, action_text)
    offsets = encoded["offset_mapping"]
    if tuple(encoded["input_ids"]) != ids[:-1] or len(offsets) != len(ids) - 1:
        raise ValueError("Offsets disagree with complete actor encoding")
    cursor = 0
    for start, end in offsets:
        if start != cursor or end <= start:
            raise ValueError("Discontinuous actor offsets")
        cursor = end
    if cursor != len(action_text):
        raise ValueError("Incomplete actor offsets")
    boundary = len(parsed["check_line"]) + 1 if require_check else 0
    prefix = [i for i, (_, end) in enumerate(offsets) if end <= boundary]
    decision = len(prefix) + 1
    verb = parsed["wire"][0]
    if (decision >= len(offsets) or tuple(offsets[decision - 1]) != (boundary, boundary + 2)
            or tuple(offsets[decision]) != (boundary + 2, boundary + 3)
            or ids[decision - 1:decision + 1] != (1183, VERB_TOKEN_IDS[verb])
            or action_text[boundary:boundary + 3] != '["' + verb):
        raise ValueError("Unexpected JSON prefix or decision token")
    fields, used = {}, set()
    if require_check:
        match = _CHECK.fullmatch(parsed["check_line"])
        for index, name in enumerate(CHECK_FIELDS, 1):
            start, end = match.span(index)
            span = [i for i in prefix if offsets[i][0] < end and offsets[i][1] > start]
            if (not span or used.intersection(span) or offsets[span[-1]][1] != end
                    or offsets[span[0]][0] not in (start, start - 1)):
                raise ValueError("Unaligned CHECK semantic field")
            fields[name] = span
            used.update(span)
    wrapper = [i for i in prefix if i not in used]
    if require_check and not wrapper:
        raise ValueError("CHECK wrapper missing")
    wire = [i for i in range(len(prefix), len(ids)) if i != decision]
    return dict(actor_ids=list(ids), check_required=require_check, check_prefix_indices=prefix,
                check_field_indices=fields, wrapper_indices=wrapper,
                decision_token_index=decision, d_i=decision, wire_indices=wire)


def _frozen_certificate():
    path = (Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
            / "xpsr96_route_c_c3p1_cpu_certificate.json")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != _P1_CERT_SHA256:
        raise ValueError("Frozen C3-P1 population certificate has changed")
    return json.loads(raw, object_pairs_hook=_unique_object)


def generate_c3p2_train_worlds():
    """Reproduce the frozen B1b sampler and authenticate *all* world fields.

    The original sampler unconditionally constructs DEV in its final custody
    check. Keep the same TRAIN draws here and use its certified world digest
    instead, without modifying any shared module globals.
    """
    base = families.generate_train_worlds(64, TRAIN_SEED)
    rng = Random(TRAIN_SEED + 804)
    result = []
    for domain in DOMAINS:
        anchors = [w for w in base if w.domain == domain and w.shock == "steady"]
        if domain == "D1":
            low, high = [6] * 8 + list(range(11, 35)), list(range(96, 128))
            rng.shuffle(low)
            rng.shuffle(high)
            first = [(high if w.spec.parameters[0] >= 96 else low).pop() for w in anchors]
        elif domain == "D3":
            magnitudes = ([Fraction(m, 4) for m in (1, 3, 5, 7)] * 2 + [Fraction(9, 8)] * 2
                          + [Fraction(m, 8) for m in range(11, 31, 2)]
                          + [Fraction(m, 8) for m in range(101, 125, 2)])
            groups = {sign: magnitudes[:] for sign in (1, -1)}
            for values in groups.values():
                rng.shuffle(values)
            signs = [1 if w.spec.parameters[0] > 0 else -1 for w in anchors]
            first = [sign * groups[sign].pop() for sign in signs]
        else:
            first = [w.spec.parameters[0] for w in anchors]
        second = [1 - x for x in first] if domain == "D2" else first[:]
        while any(x == y for x, y in zip(first, second, strict=True)):
            rng.shuffle(second)
        params = {w.parent_id: (x, y) for w, x, y in zip(anchors, first, second, strict=True)}
        for w in base:
            if w.domain != domain:
                continue
            spec, units = w.spec, w.spec.units
            if domain == "D1":
                block = int(units[0][1])
                units = (tuple(("AE", "FG", "HI", "PQ")[2 * block + spec.b]) if block < 2
                         else (f"L{block - 2}_{spec.b}", f"M{block - 2}_{spec.b}"))
            prefix = f"train-b1b-{TRAIN_SEED}-"
            result.append(replace(w, split=b1b.SPLIT, world_id=prefix + w.world_id,
                                  parent_id=prefix + w.parent_id,
                                  spec=replace(spec, units=units, parameters=params[w.parent_id])))
    expected = _frozen_certificate()["datasets"]["train"]["world_specs_sha256"]
    if b1b.world_specs_sha256(result) != expected:
        raise ValueError("TRAIN does not match the frozen B1b population")
    return tuple(result)


def _custody(train, val):
    """Reuse frozen zero intersections only for the identical populations."""
    frozen = _frozen_certificate()
    custody = frozen["custody"]
    if (not frozen["passed"] or not custody["passed"] or len(custody["overlap"]) != 30
            or any(custody["overlap"].values())
            or any(b1b.world_specs_sha256(worlds) != frozen["datasets"][name]["world_specs_sha256"]
                   for name, worlds in (("train", train), ("standard_val_cubes", val)))):
        raise ValueError("C3-P2 TRAIN or validation custody mismatch")
    return dict(custody, frozen_certificate_sha256=_P1_CERT_SHA256, dev_openings=0)


def _target(turn):
    """Upgrade a verified host wire to a CHECK target before tokenization."""
    prompt, wire = turn["prompt_text"], json.loads(turn["action_text"])
    action = format_check_action(prompt, wire)
    required = requires_check_prefix(prompt)
    parsed = parse_c3p2_action(action, require_check=required)
    if parsed["wire"] != wire or wire[0] != turn["verb"]:
        raise ValueError("CHECK roundtrip changed a host command")
    result = dict(turn, action_text=action, check_required=required,
                  operands=list(parsed["operands"]) if required else None)
    # Erase the frozen fixed decision index until the full action is encoded.
    for key in ("decision_token_index", "d_i"):
        result.pop(key, None)
    if "continuation" in turn:
        result["continuation"] = [_target(r) for r in turn["continuation"]]
    return result


def reserialize_prompt_for_epoch2(prompt_text: str, group_id: str, seed=TRAIN_SEED) -> str:
    """Use one independent TRAIN permutation per cube and layout component."""
    header, body = prompt_text.split("\n")
    view = json.loads(body)
    records = header.split()[2:]
    namespace = f"c3p2-train-epoch2-{seed}-{group_id}"
    for i, record in enumerate(records):
        head, tail = record.split("(", 1)
        pair, rest = tail.split(")", 1)
        pins = pair.split("|")
        Random(f"{namespace}-pins-{i}").shuffle(pins)
        records[i] = head + "(" + "|".join(pins) + ")" + rest
    Random(f"{namespace}-records").shuffle(records)
    scope = view["scope"]
    if Random(f"{namespace}-physical").randrange(2):
        view["slots"] = [scope + str(1 - int(s[1])) if s[0] == scope else s
                         for s in view["slots"]]
        view["bound"][scope] ^= 1
    rng = Random(f"{namespace}-vectors")
    order = list(range(4))
    while order == list(range(4)):
        rng.shuffle(order)
    for field in ("ids", "slots", "live", "grounded"):
        view[field] = [view[field][i] for i in order]
    return "M S " + " ".join(records) + "\n" + json.dumps(view, separators=(",", ":"))


def _physical_binding(env, bound):
    """Replay a slot relabeling on the actual host, including the remapped R wire."""
    scope = env.scope
    if env.bound[scope] != bound:
        # Each scope has two adjacent entries in the physical and display
        # vectors. Swap IDs and versions together so support stays ID-keyed.
        start = 0 if scope == "T" else 2

        def swap(values):
            return values[:start] + values[start:start + 2][::-1] + values[start + 2:]

        spec = env.world.spec
        graph = replace(spec.graph, ids=swap(spec.graph.ids))
        env.world = replace(env.world, spec=replace(spec, graph=graph,
                                                   old=swap(spec.old), now=swap(spec.now)))
        env.grounded = swap(env.grounded)
        env.bound[scope] = bound
        env.certificates = [replace(c, pins=c.pins[::-1]) if c.scope == scope else c
                            for c in env.certificates]
    return env


def routing_env(world, t, flips, bound):
    return _physical_binding(data._flip_history(common_prefix(world, t), flips), bound)


def _routing_rows(worlds, epoch):
    indexed = {w.world_id: w for w in worlds}
    anchors = sorted((c.world_id, c.t) for c in b1b._plan(worlds, TRAIN_SEED)
                     if c.bank == "pin_orbit" and not any(c.flips))
    teacher = HegelPublicTeacher()
    for wid, t in anchors:
        world = indexed[wid]
        prefix = common_prefix(world, t)
        for flips in p1._MASKS:
            env = data._flip_history(prefix, flips)
            prompt = env.prompt("hegel")
            if epoch:
                prompt = reserialize_prompt_for_epoch2(prompt, f"{wid}-t{t}")
            bound = memory.decode_prompt(prompt)["bound"][env.scope]
            _physical_binding(env, bound)
            expected = teacher.act(prompt)
            if (expected[0] != ("W" if not flips[0] else "O" if flips[1] else "R")
                    or expected != teacher.act(env.prompt("hegel"))
                    or extract_check_operands(prompt, "hegel")
                    != extract_check_operands(env.prompt("generic"), "generic")):
                raise ValueError("Layout changed the routing decision or a keyed operand")
            turn = b1b._episode(env, b1b.B1bPublicTeacher("hegel"))[0]
            if json.loads(turn["action_text"]) != expected:
                raise ValueError("Routing command differs from the replayed public teacher")
            yield _target(p1._row(world, t, dict(turn, prompt_text=prompt), bank="routing",
                                  phase="first", flips=flips, bound=bound, epoch=epoch))


def recovery_env(world, t, flips, recovery):
    """Prepare the genuine W receipt immediately preceding a recovery label."""
    if t == 7:
        # Fail the earlier client identically in all four classes. Never stage
        # a rebind or buy new T evidence. The actual shock controls T at t=7.
        env = common_prefix(world, 5)
        if (flips or p1._historical_write(env, peer=True).accepted
                or env.step(["S"]).episode.delivery
                or not run_episode(env, HegelPublicTeacher()).delivery or env.t != 7):
            raise ValueError("Missing unresolved failed recall before t=7")
    elif t in (5, 6):
        env = data._flip_history(common_prefix(world, t), flips)
    else:
        raise ValueError("Expected a recall client")
    category = RECOVERIES.index(recovery)
    if HegelPublicTeacher().act(env.prompt("hegel"))[0] != ("W", "O", "R", "W")[category]:
        raise ValueError("Wrong public support for recovery")
    if p1._historical_write(env, peer=category == 0).accepted != (category >= 2):
        raise ValueError("Unexpected admission of previous W")
    return env


def _recovery_rows(worlds, *, validation=False):
    seed = VAL_SEED if validation else TRAIN_SEED
    rng = Random(f"c3p2-recovery-{seed}")
    for index, category in enumerate(RECOVERIES):
        for j, domain in enumerate(DOMAINS):
            for t, count in zip((5, 6, 7), (24, 24, 16) if validation else (48, 48, 32),
                                strict=True):
                n = count // 3 + int((index + j) % 3 < count % 3)
                shocks = (("steady", "unrelated"), ("expired",), ("failover",),
                          ("steady", "unrelated"))[index]
                candidates = [w for w in worlds if w.domain == domain
                              and (t != 7 or w.shock in shocks)]
                for world in rng.sample(candidates, n):
                    active = int(index in (1, 2))
                    alt = int(index == 1) if active else rng.randrange(2)
                    flips = () if t == 7 else (active, alt, rng.randrange(2), rng.randrange(2))
                    env = recovery_env(world, t, flips, category)
                    turns = b1b._episode(env, b1b.B1bPublicTeacher("hegel"))
                    if "".join(r["verb"] for r in turns) != ("WS", "OWS", "RS", "S")[index]:
                        raise ValueError("Wrong C3-P2 recovery continuation")
                    row = _target(p1._row(world, t, turns[0], bank="recovery", phase=category,
                                          recovery=category, flips=flips, failed_t5=t == 7,
                                          continuation=turns[1:]))
                    if not row["check_required"]:
                        raise ValueError("Recovery lost unresolved support")
                    yield row


def retention_env(world, t, flips, phase):
    """Replay the public transition prefix, stopping before the optimizer target."""
    if phase not in RETENTION_COUNTS:
        raise ValueError("Unknown C3-P2 retention phase")
    env = common_prefix(world, t)
    if flips:
        env = data._flip_history(env, flips)
    if phase == "confounded_a":
        env.confounded = True
        if not env.step(["O", env.scope, 0]).accepted:
            raise ValueError("Missing nonidentifying observation")
        return env
    if phase == "settle_wr_s" and not p1._historical_write(env).accepted:
        raise ValueError("Missing accepted alternate-only W")
    prefixes = dict(paid_discovery_l="O", paid_recall_w="O", rebind_w="R",
                    settle_l_s="OL", settle_ow_s="OW", settle_rw_s="RW", settle_wr_s="R")
    teacher = b1b.B1bPublicTeacher("hegel")
    for verb in prefixes.get(phase, ""):
        wire = teacher.act(env.prompt("hegel"))
        if wire[0] != verb or not env.step(wire).accepted:
            raise ValueError("Wrong C3-P2 settlement history")
    return env


def _retention_rows(worlds):
    rng = Random(f"c3p2-retention-{TRAIN_SEED}")
    for j, domain in enumerate(DOMAINS):
        population = [w for w in worlds if w.domain == domain]
        rng.shuffle(population)
        for index, (phase, count) in enumerate(RETENTION_COUNTS.items()):
            for n in range(count // 3 + int((index + j) % 3 < count % 3)):
                world, flips = population.pop(), ()
                if phase == "legacy_s":
                    t = (0, 3, 4)[n % 3]
                elif phase in ("discovery_o", "paid_discovery_l", "confounded_a", "settle_l_s"):
                    t = 1 + n % 2
                else:
                    t = 5 + n % 2
                    expired = int(phase in ("paid_recall_w", "settle_ow_s"))
                    flips = (1, expired, rng.randrange(2), rng.randrange(2))
                env = retention_env(world, t, flips, phase)
                turn = b1b._episode(env, b1b.B1bPublicTeacher("hegel"))[0]
                row = _target(p1._row(world, t, turn, bank="retention", phase=phase, flips=flips))
                if row["check_required"] or row["verb"] != phase[-1].upper():
                    raise ValueError("Incorrect retention transition")
                yield row


def _receipt_audit(rows, *, validation):
    recoveries = [r for r in rows if r["bank"] == "recovery"]
    counts = (24, 24, 16) if validation else (48, 48, 32)
    for category in RECOVERIES:
        for t, expected in enumerate(counts, start=5):
            domains = Counter(r["domain"] for r in recoveries
                              if r["recovery"] == category and r["t"] == t)
            if (set(domains) != set(DOMAINS) or sum(domains.values()) != expected
                    or max(domains.values()) - min(domains.values()) > 1):
                raise ValueError("Unbalanced recovery bank")
    receipts = {"accepted": Counter(), "rejected": Counter()}
    for row in recoveries:
        if row["t"] != 7:
            continue
        event, = memory.decode_prompt(row["prompt_text"])["events"]
        if (not row["failed_t5"] or event["verb"] != "W" or event["arg"] is not None
                or event["observation"] is not None):
            raise ValueError("Unexpected t=7 public receipt")
        receipts["accepted" if event["accepted"] else "rejected"][row["verb"]] += 1
    n = counts[-1]
    if receipts != dict(accepted=dict(R=n, S=n), rejected=dict(O=n, W=n)):
        raise ValueError("Receipt-only shortcut at t=7")
    return dict(recovery_counts=dict(Counter(r["recovery"] for r in recoveries)),
                t7_receipts=receipts, t7_receipt_only_accuracy=.5)


def _training_rows(worlds, epoch=0):
    rows = [*_routing_rows(worlds, epoch), *_recovery_rows(worlds), *_retention_rows(worlds)]
    routing = [r for r in rows if r["bank"] == "routing"]
    if (len({r["parent_id"] for r in routing}) != 192
            or Counter((r["domain"], r["t"], r["b"]) for r in routing)
            != dict.fromkeys(product(DOMAINS, (5, 6), (0, 1)), 256)
            or Counter(r["verb"] for r in routing) != dict(W=1536, R=768, O=768)
            or data._conflicts(rows)):
        raise ValueError("Wrong C3-P2 anchor population or label conflict")
    make_c3p2_epoch_batches(rows, epoch)
    return rows


def make_c3p2_epoch_batches(epoch_rows, epoch, seed=TRAIN_SEED):
    """Shuffle intact cubes, then draw 64 pure and 64 mixed batches without replacement."""
    if type(epoch) is not int or epoch not in (0, 1) or type(seed) is not int:
        raise ValueError("Invalid C3-P2 epoch or seed")
    cubes, recovery, retention = defaultdict(list), defaultdict(list), []
    for row in epoch_rows:
        if row["check_required"] != (row["bank"] != "retention") or not row["is_decision_row"]:
            raise ValueError("Invalid C3-P2 decision")
        if row["bank"] == "routing":
            if row["epoch"] != epoch:
                raise ValueError("Wrong routing layout for epoch")
            cubes[row["group_id"]].append(row)
        elif row["bank"] == "recovery":
            recovery[row["recovery"]].append(row)
        elif row["bank"] == "retention":
            retention.append(row)
        else:
            raise ValueError("Unknown C3-P2 bank")
    if (len(cubes) != 192 or Counter(row["phase"] for row in retention) != RETENTION_COUNTS
            or any(sorted(tuple(r["flips"]) for r in cube) != list(p1._MASKS)
                   for cube in cubes.values())
            or {k: len(v) for k, v in recovery.items()} != dict.fromkeys(RECOVERIES, 128)):
        raise ValueError("Incomplete C3-P2 epoch")
    groups = list(cubes.values())
    rng = Random(f"c3p2-{seed}-{epoch}")
    for block in (groups, retention, *recovery.values()):
        rng.shuffle(block)
    batches = []
    for _ in range(64):
        batches.append(groups.pop() + groups.pop())
        correction = [recovery[k].pop() for k in RECOVERIES for _ in range(2)]
        batches.append(groups.pop() + correction + [retention.pop() for _ in range(8)])
    rng.shuffle(batches)
    return batches


def _manifest(name, rows, worlds, tokenizer):
    if len(rows) != DATASET_SIZES[name] or data._conflicts(rows):
        raise ValueError("C3-P2 size mismatch or conflicting labels")
    audit = data._TokenAudit(tokenizer)
    max_memory = max_decision = actor_tokens = 0
    teacher = HegelPublicTeacher()
    for row in rows:
        if row["bank"] == "routing" and (
                not row["check_required"] or teacher.act(row["prompt_text"])
                != json.loads(row["action_text"].split("\n")[1])):
            raise ValueError("Public routing teacher mismatch")
        for turn in (row, *row.get("continuation", ())):
            turn.update(annotate_c3p2_token_spans(tokenizer, turn["action_text"],
                                                  turn["check_required"]))
            audit.add(turn)
            mem = memory.memory_text(turn["prompt_text"])
            max_memory = max(max_memory, len(tokenizer.encode(mem, add_special_tokens=False)))
            if turn["check_required"]:
                max_decision = max(max_decision, turn["decision_token_index"] + 1)
        actor_tokens += len(row["actor_ids"])
    if max_memory > MAX_MEMORY_TOKENS:
        raise ValueError("C3-P2 memory overflow")
    spec = dict(protocol=ROUTE_C_C3P2_PROTOCOL, name=name, arm="hegel", split=worlds[0].split,
                world_specs_sha256=b1b.world_specs_sha256(worlds), row_count=len(rows),
                conflicts=0, prompt_overflows=0, action_overflows=0, memory_tokens=max_memory,
                check_rows=sum(r["check_required"] for r in rows), actor_token_totals=actor_tokens,
                max_check_plus_verb_tokens=max_decision, verb_token_ids=VERB_TOKEN_IDS,
                **audit.report(), **data._counts(rows))
    if name.startswith("train_epoch"):
        spec.update(bank_counts=dict(Counter(r["bank"] for r in rows)),
                    retention_counts=dict(Counter(r["phase"] for r in rows
                                                  if r["bank"] == "retention")),
                    host_accepted_rows=len(rows), host_rejections=0,
                    **_receipt_audit(rows, validation=False))
        if spec["bank_counts"] != BANK_COUNTS or spec["check_rows"] != 3584:
            raise ValueError("C3-P2 TRAIN coverage mismatch")
    elif name == "val_recovery_probes":
        spec.update(_receipt_audit(rows, validation=True))
    elif name == "val_exec_subset":
        spec["episode_counts"] = dict(Counter(r["mode"] for r in rows))
    else:
        spec["teacher_matches"] = len(rows)
    bank = dict(spec, rows=rows)
    return dict(bank, dataset_sha256=data._digest(bank))


def _build(tokenizer):
    train = generate_c3p2_train_worlds()
    val = generate_c3p1_val_worlds(16, VAL_SEED)
    custody = _custody(train, val)
    epoch0, epoch1 = (_training_rows(train, epoch) for epoch in (0, 1))
    standard, reordered, execution = p1._validation_rows(val)
    populations = dict(train_epoch0=epoch0, train_epoch1=epoch1,
                       train_ref_cubes=p1._train_reference(epoch0),
                       standard_val_cubes=list(map(_target, standard)),
                       reordered_val_cubes=list(map(_target, reordered)),
                       val_recovery_probes=list(_recovery_rows(val, validation=True)),
                       val_exec_subset=list(map(_target, execution)))
    prompts = {True: set(), False: set()}
    labels = {}
    for name, rows in populations.items():
        for row in rows:
            for turn in (row, *row.get("continuation", ())):
                prompt, action = turn["prompt_text"], turn["action_text"]
                prompts[name.startswith("train")].add(prompt)
                if labels.setdefault(prompt, action) != action:
                    raise ValueError("Conflicting teacher action across C3-P2 banks")
    if prompts[True] & prompts[False]:
        raise ValueError("TRAIN and TRAIN-val share prompt identities")
    banks = {k: _manifest(k, rows, train if k.startswith("train") else val, tokenizer)
             for k, rows in populations.items()}
    return banks, custody


def build_c3p2_datasets(tokenizer):
    """Build all seven TRAIN-only banks for CPU qualification."""
    return _build(tokenizer)[0]


def c3p2_dataset_path(directory, name):
    if name not in DATASET_SIZES:
        raise ValueError("Unknown C3-P2 dataset")
    return Path(directory) / f"xpsr96_route_c_c3p2_{name}.json"


def _summary(bank):
    return {k: v for k, v in bank.items() if k != "rows"}


def load_c3p2_datasets(datasets_dir, certificate):
    """Check every materialized bank before any GPU reservation."""
    if (certificate.get("protocol") != ROUTE_C_C3P2_PROTOCOL
            or certificate.get("passed") is not True or certificate.get("arm") != "hegel"
            or certificate.get("implementation_files_sha256") != current_implementation_files_sha256()
            or set(certificate.get("datasets", {})) != set(DATASET_SIZES)
            or certificate.get("verb_token_ids") != VERB_TOKEN_IDS
            or not certificate["preflight"]["passed"] or not certificate["custody"]["passed"]
            or any(certificate["custody"]["overlap"].values())
            or certificate["custody"]["frozen_certificate_sha256"] != _P1_CERT_SHA256):
        raise ValueError("Invalid C3-P2 CPU certificate")
    frozen = _frozen_certificate()["datasets"]
    banks = {}
    for name, count in DATASET_SIZES.items():
        path = c3p2_dataset_path(datasets_dir, name)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or symlinked C3-P2 dataset")
        bank = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
        split, prefix, source = ((b1b.SPLIT, f"train-b1b-{TRAIN_SEED}-", "train")
                                 if name.startswith("train") else
                                 (VAL_SPLIT, f"train-c3p1-val-{VAL_SEED}-", "standard_val_cubes"))
        if (bank.get("name") != name or bank.get("protocol") != ROUTE_C_C3P2_PROTOCOL
                or bank.get("arm") != "hegel" or bank.get("split") != split
                or _summary(bank) != certificate["datasets"][name]
                or bank["world_specs_sha256"] != frozen[source]["world_specs_sha256"]
                or len(bank["rows"]) != count or bank["row_count"] != count
                or any(r["split"] != split or not r["world_id"].startswith(prefix)
                       or r["domain"] not in DOMAINS for r in bank["rows"])
                or bank["dataset_sha256"] != data._digest(
                    {k: v for k, v in bank.items() if k != "dataset_sha256"})):
            raise ValueError("C3-P2 dataset digest or custody mismatch")
        banks[name] = bank
    maximum = max(b["max_check_plus_verb_tokens"] for b in banks.values())
    if (certificate["max_check_plus_verb_tokens"] != maximum
            or certificate["fast_max_new_tokens"] != maximum + 4):
        raise ValueError("C3-P2 fast decoding cap mismatch")
    return banks


def certify_route_c_c3p2_cpu(model, *, out_path=None, datasets_dir=None):
    """Qualify the pinned offline tokenizer, every target span and all bank manifests."""
    if isinstance(model, (str, Path)):
        directory = Path(model).expanduser()
        tokenizer = load_xpsr_tokenizer(directory)
    else:
        tokenizer = model
        directory = getattr(model, "name_or_path", None)
    if not directory:
        raise ValueError("Six local tokenizer assets are required")
    provenance = verify_xpsr_tokenizer(tokenizer, directory, require_pinned=True)
    implementation = current_implementation_files_sha256()
    banks, custody = _build(tokenizer)
    maxima = {field: max(b[field] for b in banks.values()) for field in (
        "max_prompt_tokens", "max_action_tokens", "max_total_tokens", "memory_tokens",
        "max_check_plus_verb_tokens")}
    fast_cap = maxima["max_check_plus_verb_tokens"] + 4
    # Clean trajectories alone cannot bound histories with neural rejections.
    audit = data._Preflight(tokenizer)
    val = generate_c3p1_val_worlds(16, VAL_SEED)
    bounds = [memory.reachable_token_bounds(w, audit.count) for w in val]
    reachable = max(b["prompt"]["hegel"] for b in bounds) + audit.overhead
    max_memory = max(b["memory"]["hegel"] for b in bounds)
    reserved = max(maxima["max_prompt_tokens"], reachable) + MAX_NEW_TOKENS
    if (reserved > MAX_MODEL_WINDOW or maxima["max_action_tokens"] > MAX_NEW_TOKENS
            or fast_cap > MAX_NEW_TOKENS or max_memory > MAX_MEMORY_TOKENS):
        raise ValueError("C3-P2 token overflow requires recertification")
    preflight = dict(passed=True, conflicts=0, prompt_overflows=0, action_overflows=0,
                     bounded_val_worlds=len(val), max_reachable_tokens=reachable,
                     max_reachable_memory_tokens=max_memory, max_reserved_tokens=reserved,
                     fast_max_new_tokens=fast_cap, **maxima)
    if implementation != current_implementation_files_sha256():
        raise ValueError("C3-P2 implementation changed during qualification")
    cert = dict(protocol=ROUTE_C_C3P2_PROTOCOL, passed=True, arm="hegel", tokenizer=provenance,
                train_seed=TRAIN_SEED, val_seed=VAL_SEED, custody=custody, preflight=preflight,
                implementation_files_sha256=implementation,
                datasets={name: _summary(bank) for name, bank in banks.items()},
                verb_token_ids=VERB_TOKEN_IDS, shared_prefix=[1183], fast_max_new_tokens=fast_cap,
                max_check_plus_verb_tokens=maxima["max_check_plus_verb_tokens"],
                max_action_tokens=maxima["max_action_tokens"],
                t7_receipts=banks["train_epoch0"]["t7_receipts"],
                t7_receipt_only_accuracy=banks["train_epoch0"]["t7_receipt_only_accuracy"])
    if datasets_dir is not None:
        for name, bank in banks.items():
            with training.atomic_file(c3p2_dataset_path(datasets_dir, name)) as tmp:
                tmp.write_text(data._json(bank) + "\n", encoding="utf-8")
    if out_path is not None:
        training.write_json(out_path, cert)
    return cert
