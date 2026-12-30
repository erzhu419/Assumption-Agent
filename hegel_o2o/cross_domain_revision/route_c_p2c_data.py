"""Strict complementary C3-P2c TRAIN layouts and host-delivery certification."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .. import _g1_training as training
from . import neural_data, route_c_data as p1, route_c_p2_data as p2
from .neural_protocol import MAX_MODEL_WINDOW, MAX_NEW_TOKENS, _unique_object, load_xpsr_tokenizer
from .neutral_env import common_prefix, run_episode
from .route_c_data import RECOVERIES, TRAIN_SEED, VAL_SEED, VAL_SPLIT
from .route_c_p2_data import DATASET_SIZES, RETENTION_COUNTS, extract_check_operands
from .route_c_p2b_protocol import _check_twins, verify_p2b_physical_binding_equivariance
from .route_c_p2c_protocol import (
    EXPECTED_P2C_PLAN_SHA256, FROZEN_P2_CPU_CERTIFICATE_SHA256, FROZEN_P2_EVAL_DATASET_SHA256S,
    ROUTE_C_C3P2C_CPU_CERTIFICATE_NAME, ROUTE_C_C3P2C_PROTOCOL, SOURCE_ADAPTER_SHA256,
    SOURCE_PARENT_LEDGER_SHA256, current_p2c_implementation_files_sha256,
)
from .teachers import HegelPublicTeacher
from .types import DOMAINS, MAX_MEMORY_TOKENS

_PUBLISHED_P2_CERTIFICATE = (Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
                             / "xpsr96_route_c_c3p2_cpu_certificate.json")
_PEER = {"T": "Q", "Q": "T"}
_EPOCHS = ("train_epoch0", "train_epoch1")
_TRANSITIONS = {"W->W": 768, "W->R": 768, "R->W": 768, "O->O": 768}
_RECEIPTS = {(True, "R"): 32, (True, "S"): 32, (False, "W"): 32, (False, "O"): 32}

# Frozen feasible assignment for the 512 original B rows, in source-file order.
# Each digit is 2*Y + F in epoch 1. Integer feasibility used TRAIN metadata
# (t, domain, class, b, peer bit), never model scores or validation outcomes.
B_CODE = (
    "2011133202003230303103210202123023201112030231133103212003010133"
    "1023001232223212030013103323211022101211123122013003323002113132"
    "0202011121333230110123302012231312001330212132032113031320122230"
    "3131111330032211031031020123020322130300110232200320230122203130"
    "0022230203121211302002213220002011033221313310030131002322333321"
    "0031211300003301302200131333013221012311211133231212012022332011"
    "1313301300332131011300202330122231213200032010211122230323123121"
    "1303000321333022100020212000033022012202312303312120112331311121"
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _view(row):
    return json.loads(row["prompt_text"].split("\n", 1)[1])


def _plan_sha256(plan):
    return neural_data._digest({name: epochs for name, (_, epochs) in plan.items()})


def build_c3p2c_plan(p2_epoch0_rows):
    """Assign (source index, Y, F, peer, template, mixed) in frozen witness order.

    Each A index selects a whole 16-mask cube. Each B index selects one recovery
    identity. Both epochs see every original identity exactly once.
    """
    a = [r for r in p2_epoch0_rows if r["bank"] == "routing" and not any(r["flips"])]
    b = [r for r in p2_epoch0_rows if r["bank"] == "recovery"]
    _require(len(a) == 192 and len(b) == len(B_CODE) == 512, "Wrong C3-P2 source population")
    bins = defaultdict(list)
    for i, row in enumerate(a):
        peer = _view(row)["bound"][_PEER[row["scope"]]]
        bins[row["domain"], row["t"], row["b"], peer].append(i)
    routing, recovery = [[], []], [[], []]
    for (domain, t, base, peer), ids in sorted(bins.items()):
        _require(len(ids) in (4, 12, 16), "Unexpected routing layout stratum")
        Random(f"P2c-A-{domain}-{t}-{base}-{peer}").shuffle(ids)
        for h, i in enumerate(ids):
            y, f = divmod(h % 4, 2)
            mixed = (h // 4 + int(domain[-1]) + h % 4 + base) % 3 == 0
            template = f == (base if t == 5 else 0)
            for e in (0, 1):
                routing[e].append((i, y ^ e, f, peer, template, mixed))

    # Drop one eligible t=7 template to reach 128 literal B originals per epoch.
    skip = next(i for i, row in enumerate(b) if row["t"] == 7
                and (int(B_CODE[i]) // 2 ^ 1) == int(B_CODE[i]) % 2 == row["b"])
    for i, (row, digit) in enumerate(zip(b, B_CODE, strict=True)):
        bound = _view(row)["bound"]
        y, f = divmod(int(digit), 2)
        # The original t=6 peers split 97/95. Relabel one noncanonical peer.
        peer = bound[_PEER[row["scope"]]] ^ int(i == 19)
        template = f == bound[row["scope"]] and i != skip
        for e in (0, 1):
            recovery[e].append((i, y ^ e, f, peer, template, True))
    plan = {"A": (a, routing), "B": (b, recovery)}
    _require(_plan_sha256(plan) == EXPECTED_P2C_PLAN_SHA256, "C3-P2c plan digest mismatch")
    return plan


def audit_c3p2c_plan(plan):
    """Audit each stratum and the opposite one-row rounding errors in recovery."""
    summary = _balance_tables(plan)
    for rows, epochs in plan.values():
        for entries in epochs:
            canonical = sum(template and y == _view(rows[i])["bound"][rows[i]["scope"]]
                            for i, y, f, peer, template, mixed in entries)
            _require(4 * canonical == len(rows), "Incorrect original binding quota")
    return summary


def _balance_tables(plan):
    """Use only invariant source attributes so the loader can repeat the audit."""
    _require(_plan_sha256(plan) == EXPECTED_P2C_PLAN_SHA256, "C3-P2c plan digest mismatch")
    summary = {}
    for name, (rows, epochs) in plan.items():
        paired = defaultdict(list)
        for e, entries in enumerate(epochs):
            for i, y, f, p, template, mixed in entries:
                paired[i].append((y, f, p, template, mixed))
            _require(sorted(x[0] for x in entries) == list(range(len(rows))), "epoch identity coverage")
            # A canonical template keeps the original first slot F, even when
            # the complementary presentation reverses the physical binding.
            canonical = sum(template and y == f for i, y, f, p, template, m in entries)
            _require(4 * canonical == len(rows), "canonical quota")
            if name == "B":
                for t, verb in product((5, 6, 7), "WROS"):
                    tab = Counter((y, f) for i, y, f, *_ in entries if rows[i]["t"] == t and rows[i]["verb"] == verb)
                    _require(len(tab) == 4 and set(tab.values()) == {8 if t == 7 else 12}, "class balance")
            else:
                by = Counter((rows[i]["domain"], rows[i]["t"], rows[i]["b"], y, f) for i, y, f, *_ in entries)
                _require(len(by) == 48 and set(by.values()) == {4}, "A stratum")
                _require(sum(x[-1] for x in entries) == 64, "mixed count")
            for scope in "TQ":
                z = [entry for entry in entries if rows[entry[0]]["scope"] == scope]
                eq = sum(y == rows[i]["b"] for i, y, *_ in z)
                target = len(z) // 2
                if name == "B":
                    target += (1 - 2 * e) * (1 if scope == "Q" else -1)
                _require(eq == target, "base shortcut")
                tab = Counter((y, f) for i, y, f, *_ in z)
                _require(len(tab) == 4 and len(set(tab.values())) == 1, "display shortcut")
                _require(2 * sum(y == peer for i, y, f, peer, *_ in z) == len(z), "peer shortcut")
                if name == "A":
                    pairs = Counter((rows[i]["b"], p, f, m, y) for i, y, f, p, tmp, m in z)
                    _require(all(pairs[b, p, f, m, 1 - y] == n for (b, p, f, m, y), n in pairs.items()), "weighted A")
                summary[f"{name}{e + 1}_{scope}"] = dict(
                    n=len(z), base_matches=eq, peer_matches=len(z) // 2, each_YF_cell=len(z) // 4)
        _require(len(paired) == len(rows) and all(
            len(v) == 2 and v[0][0] != v[1][0] and v[0][1:] == v[1][1:] for v in paired.values()),
            "Missing complementary identity")
    return summary


def relabel_clean_env(env, scope, target):
    """Relabel physical slots before inducing any write. Keep the fact log keyed by ID."""
    if env.bound[scope] != target:
        _require(not env.events and env._staged is None and scope not in env._services, "late relabel")
        _require(target in (0, 1), "Invalid binding bit")
        spec = env.world.spec
        i, j = (spec.slot_index(scope, bit) for bit in (0, 1))

        def swap(values):
            result = list(values)
            result[i], result[j] = result[j], result[i]
            return tuple(result)

        graph = replace(spec.graph, ids=swap(spec.graph.ids))
        env.world = replace(env.world, spec=replace(spec, graph=graph, old=swap(spec.old), now=swap(spec.now)))
        env.grounded = swap(env.grounded)
        env.bound[scope] = target
        env.certificates = [replace(c, pins=c.pins[::-1]) if c.scope == scope else c
                            for c in env.certificates]
    return env


def apply_p2c_display(prompt_text, f, template, key):
    """Permute public vectors and records with the same seed throughout a cube."""
    if template:
        return prompt_text
    header, payload = prompt_text.split("\n")
    view = json.loads(payload)
    scope = view["scope"]
    rng = Random("P2c-view-" + key)
    order = list(range(4))
    _require(type(f) is int and f in (0, 1) and scope in _PEER
             and scope + str(f) in view["slots"], "Invalid focal slot")
    while (order == [0, 1, 2, 3]
           or next(view["slots"][i] for i in order if view["slots"][i][0] == scope) != scope + str(f)):
        rng.shuffle(order)
    for field in ("slots", "ids", "live", "grounded"):
        view[field] = [view[field][i] for i in order]
    records = header.split()[2:]
    rng.shuffle(records)
    for i, item in enumerate(records):
        head, tail = item.split("(", 1)
        pins, rest = tail.split(")", 1)
        parts = pins.split("|")
        rng.shuffle(parts)
        records[i] = head + "(" + "|".join(parts) + ")" + rest
    return "M S " + " ".join(records) + "\n" + json.dumps(view, separators=(",", ":"))


def audit_semantic_binding_intervention(p2_epoch0_rows):
    """Flip just the public binding on the original routing prompts, outside SFT."""
    teacher = p2.b1b.B1bPublicTeacher("hegel")
    counts = Counter()
    for row in p2_epoch0_rows:
        if row["bank"] != "routing":
            continue
        prompt = row["prompt_text"]
        head, raw = prompt.split("\n")
        view = json.loads(raw)
        k = view["scope"]
        view["bound"][k] ^= 1
        other = head + "\n" + json.dumps(view, separators=(",", ":"))
        fields = extract_check_operands(other, "hegel")
        ref = row["operands"]
        _require(fields == (k + str(view["bound"][k]), *ref[4:], *ref[1:4]),
                 "Semantic binding intervention did not exchange operand triples")
        before, after = teacher.act(prompt), teacher.act(other)
        _require(before[0] == row["verb"], "Incorrect original routing verb")
        counts[before[0] + "->" + after[0]] += 1
        if after[0] == "R":
            _require(after == ["R", k, 1 - view["bound"][k]], "Intervention R target")
    _require(counts == _TRANSITIONS, "Semantic transition table mismatch")
    return dict(counts)


def _clean_prefix(world, t):
    _require(t in (5, 6, 7), "Expected a recall client")
    env = common_prefix(world, 5 if t == 7 else t)
    if t == 7:
        _require(not p1._historical_write(env, peer=True).accepted, "Expected failed t=5 write")
        _require(not env.step(["S"]).episode.delivery, "Expected failed t=5 delivery")
        _require(run_episode(env, HegelPublicTeacher()).delivery and env.t == 7, "Missing t=6 delivery")
    return env


def _check_layout(row):
    """Read the predictors back from the exact actor prompt and compare the training label."""
    view = _view(row)
    k, y, f, peer = row["scope"], row["p2c_y"], row["p2c_f"], row["p2c_peer"]
    first = next((s for s in view["slots"] if s[0] == k), None)
    _require(view["scope"] == k and view["bound"][k] == row["bound"] == y
             and view["bound"][_PEER[k]] == peer and first == k + str(f)
             and row["operands"][0] == k + str(y), "Incorrect visible binding or first focal slot")


def _replay_row(prefix, source, bank, entry, epoch, teacher, receipts):
    i, y, f, peer, template, mixed = entry
    t, k = source["t"], source["scope"]
    _require(prefix.t == t and prefix.scope == k and prefix.world.world_id == source["world_id"],
             "Prefix does not belong to source row")
    if t == 7:
        _require(bank == "B" and not source["flips"] and source["failed_t5"], "Invalid t=7 prefix")
        env = deepcopy(prefix)
    else:
        env = neural_data._flip_history(prefix, source["flips"])
    relabel_clean_env(env, k, y)
    relabel_clean_env(env, _PEER[k], peer)
    if bank == "B":
        receipt = p1._historical_write(env, peer=source["verb"] == "W")
        _require(receipt.accepted == (source["verb"] in ("R", "S")), "Recovery receipt changed")
        if t == 7:
            receipts[receipt.accepted, source["verb"]] += 1

    key = bank + str(i)
    prompt = apply_p2c_display(env.prompt("hegel"), f, template, key)
    ops = extract_check_operands(prompt, "hegel")
    _require(ops == (k + str(y), *source["operands"][1:])
             == extract_check_operands(env.prompt("generic"), "generic"), "Keyed operands changed")
    wire = json.loads(source["action_text"].split("\n")[-1])
    if wire[0] == "R":
        wire[2] = 1 - y
    _require(wire == teacher.act(prompt) and wire[0] == source["verb"], "Public teacher mismatch")
    action = p2.format_check_action(prompt, wire)
    parsed = p2.parse_c3p2_action(action, require_check=True)
    _require(parsed["wire"] == wire and parsed["operands"] == ops, "CHECK roundtrip failed")
    row = dict(source, prompt_text=prompt, action_text=action, operands=list(ops), bound=y, epoch=epoch,
               p2c_source_index=i, p2c_mixed=bool(mixed), p2c_y=int(y), p2c_f=int(f), p2c_peer=int(peer),
               p2c_template=bool(template), p2c_canonical=prompt == source["prompt_text"])
    _check_layout(row)

    # Acceptance only stages R. Require actual settlement on the installed service.
    before = env.counters.rebind_hits
    continuation = []
    for j in range(8):
        raw = env.prompt("hegel")
        if j:
            public = apply_p2c_display(raw, f, template, key)
            wire = teacher.act(public)
            if bank == "B":
                # The P2 target helper formats and roundtrips each continuation.
                # Its manifest annotates the refreshed spans on all turns below.
                continuation.append(p2._target(dict(prompt_text=public, action_text=neural_data._json(wire),
                                                    verb=wire[0])))
        _require(wire == teacher.act(raw), "Display changed teacher command")
        out = env.step(wire)
        _require(out.accepted, "Teacher command rejected")
        if out.episode is not None:
            break
    result = out.episode
    _require(result and wire == ["S"] and result.delivery == 1 and result.sentinel_preserved,
             "Missing terminal delivery")
    if bank == "B":
        _require([r["verb"] for r in continuation] == [r["verb"] for r in source["continuation"]],
                 "Recovery continuation changed")
        row["continuation"] = continuation
    rebind = row["verb"] == "R"
    _require(env.counters.rebind_hits - before == int(rebind), "Incorrect rebind credit")
    if rebind:
        _require(result.classification == "rebind_reuse" and env.bound[k] == 1 - y, "R did not deliver")
    return row, (result.classification, result.raw_cost, result.reward, result.counters)


def _build_epochs(rows, plan, worlds):
    indexed = {world.world_id: world for world in worlds}
    teacher = p2.b1b.B1bPublicTeacher("hegel")
    cubes = defaultdict(list)
    for row in rows:
        if row["bank"] == "routing":
            cubes[row["group_id"]].append(row)
    prefixes, outcomes, counts = {}, {}, Counter()
    training_rows = [[], []]
    for bank, (sources, epochs) in plan.items():
        for e, entries in enumerate(epochs):
            receipts = Counter()
            for entry in entries:
                i = entry[0]
                src = sources[i]
                key = src["world_id"], src["t"]
                if key not in prefixes:
                    prefixes[key] = _clean_prefix(indexed[key[0]], key[1])
                family = cubes[src["group_id"]] if bank == "A" else [src]
                _require(len(family) == (16 if bank == "A" else 1), "Incomplete cube")
                for source in family:
                    row, signature = _replay_row(prefixes[key], source, bank, entry, e, teacher, receipts)
                    tag = bank, i, tuple(source["flips"])
                    if e == 0:
                        _require(tag not in outcomes, "Duplicate semantic identity")
                        outcomes[tag] = signature
                    else:
                        _require(outcomes.pop(tag, None) == signature, "Complementary outcome mismatch")
                    training_rows[e].append(row)
                    counts[f"{bank}_rows"] += 1
                    counts[f"{bank}_canonical_epoch{e + 1}"] += int(row["p2c_canonical"])
                    counts[f"{bank}_rebind_delivered"] += int(row["verb"] == "R")
                    counts["deliveries"] += 1
            if bank == "B":
                _require(receipts == _RECEIPTS, "t=7 receipt shortcut")
    _require(not outcomes, "Unpaired TRAIN presentations")
    for epoch in training_rows:
        epoch.extend(dict(r, p2c_canonical=True) for r in rows if r["bank"] == "retention")
    rebindings = counts["A_rebind_delivered"] + counts["B_rebind_delivered"]
    audit = dict(counts, passed=True, delivered_rebindings=rebindings,
                 t7_receipt_only_accuracy=.5, host_operand_interventions=0)
    _require(audit == _expected_replay(), "Incomplete C3-P2c host-delivery audit")
    return training_rows, audit


def _expected_replay():
    return dict(passed=True, A_rows=6144, B_rows=1024, deliveries=7168,
                A_rebind_delivered=1536, B_rebind_delivered=256, delivered_rebindings=1792,
                A_canonical_epoch1=768, A_canonical_epoch2=768,
                B_canonical_epoch1=128, B_canonical_epoch2=128,
                t7_receipt_only_accuracy=.5, host_operand_interventions=0)


def _entry(row):
    return (row["p2c_source_index"], row["p2c_y"], row["p2c_f"], row["p2c_peer"],
            row["p2c_template"], row["p2c_mixed"])


def _validate_cube(cube):
    _require(sorted(tuple(r["flips"]) for r in cube) == list(p1._MASKS)
             and len({(r["world_id"], r["t"], r["scope"], r["b"], _entry(r)) for r in cube}) == 1,
             "Split, incomplete or inconsistently transformed routing cube")


def make_c3p2c_epoch_batches(epoch_rows, epoch, seed=TRAIN_SEED):
    """Draw 64 pairs of pure cubes and 64 single mixed cubes without replacement."""
    _require(type(epoch) is int and epoch in (0, 1) and type(seed) is int, "Invalid epoch or seed")
    cubes, recovery, retention = defaultdict(list), defaultdict(list), []
    for row in epoch_rows:
        bank = row["bank"]
        _require(row["is_decision_row"] and row["check_required"] == (bank != "retention"),
                 "Invalid C3-P2c decision")
        if bank == "retention":
            _require(row["p2c_canonical"] is True, "Retention layout changed")
            retention.append(row)
            continue
        _require(row["epoch"] == epoch and type(row["p2c_mixed"]) is bool, "Wrong training layout")
        if bank == "routing":
            cubes[row["group_id"]].append(row)
        elif bank == "recovery" and row["p2c_mixed"]:
            recovery[row["recovery"]].append(row)
        else:
            raise ValueError("Unknown bank or misplaced recovery row")
    pure, mixed = [], []
    for cube in cubes.values():
        _validate_cube(cube)
        (mixed if cube[0]["p2c_mixed"] else pure).append(cube)
    _require(len(pure) == 128 and len(mixed) == 64
             and Counter(r["phase"] for r in retention) == RETENTION_COUNTS
             and {k: len(v) for k, v in recovery.items()} == dict.fromkeys(RECOVERIES, 128)
             and {cube[0]["p2c_source_index"] for cube in cubes.values()} == set(range(192))
             and {r["p2c_source_index"] for group in recovery.values() for r in group} == set(range(512)),
             "Incomplete C3-P2c epoch")
    rng = Random(f"c3p2c-{seed}-{epoch}")
    for block in (pure, mixed, retention, *(recovery[k] for k in RECOVERIES)):
        rng.shuffle(block)
    batches = []
    for _ in range(64):
        batches.append(pure.pop() + pure.pop())
        correction = [recovery[k].pop() for k in RECOVERIES for _ in range(2)]
        batches.append(mixed.pop() + correction + [retention.pop() for _ in range(8)])
    rng.shuffle(batches)
    return batches


def _batch_weight(batch, epoch):
    """Derive the CHECK denominator from the actual update, independently of layout flags."""
    checks = sum(r["check_required"] for r in batch)
    _require(len(batch) == 32 and checks in (24, 32), "Invalid CHECK denominator")
    mixed = checks == 24
    cubes, recovery = defaultdict(list), Counter()
    for row in batch:
        bank = row["bank"]
        _require(row["check_required"] == (bank != "retention"), "Wrong CHECK mask")
        if bank == "retention":
            continue
        _require(row["epoch"] == epoch and row["p2c_mixed"] is mixed, "Mixed and pure rows crossed")
        if bank == "routing":
            cubes[row["group_id"]].append(row)
        elif bank == "recovery":
            recovery[row["recovery"]] += 1
        else:
            raise ValueError("Unknown C3-P2c CHECK population")
    _require(len(cubes) == (1 if mixed else 2)
             and recovery == (dict.fromkeys(RECOVERIES, 2) if mixed else {}), "Incorrect batch composition")
    for cube in cubes.values():
        _validate_cube(cube)
    return Fraction(1, checks)


def audit_c3p2c_loss_weighted_balance(epoch0_batches, epoch1_batches):
    """Compute exact shortcut rates under the optimizer's per-update CHECK normalization."""
    rates = {}

    def record(label, totals, fields):
        _require(totals["weight"] > 0, "Empty balance stratum")
        rates[label] = {}
        for field in fields:
            ratio = totals[field] / totals["weight"]
            _require(ratio == Fraction(1, 2), f"Unbalanced {label} {field}")
            rates[label][field] = dict(exact=str(ratio), rate=float(ratio))

    pooled = defaultdict(Counter)
    for e, batches in enumerate((epoch0_batches, epoch1_batches)):
        groups = defaultdict(Counter)
        weights, identities = Counter(), set()
        for batch in batches:
            weight = _batch_weight(batch, e)
            weights[weight] += 1
            for row in batch:
                if not row["check_required"]:
                    continue
                _check_layout(row)
                identity = row["bank"], row["p2c_source_index"], tuple(row["flips"])
                _require(identity not in identities, "Duplicate CHECK identity")
                identities.add(identity)
                scope, y = row["scope"], row["p2c_y"]
                group = ("B" if row["bank"] == "recovery" else
                         "A_mixed" if row["p2c_mixed"] else "A_pure")
                totals = groups[group, scope]
                totals["weight"] += weight
                for field, hit in (("Y=1", y == 1), ("F=Y", row["p2c_f"] == y),
                                   ("B=Y", row["b"] == y), ("P=Y", row["p2c_peer"] == y)):
                    if hit:
                        totals[field] += weight
        _require(weights == {Fraction(1, 32): 64, Fraction(1, 24): 64}, "Incorrect update census")
        combined = Counter()
        for scope in _PEER:
            total = groups["B", scope].copy()
            for group in ("A_pure", "A_mixed"):
                record(f"epoch{e}_{group}_{scope}", groups[group, scope], ("Y=1", "F=Y", "B=Y", "P=Y"))
                total.update(groups[group, scope])
            # The frozen B counts make exact within-scope base agreement impossible here.
            record(f"epoch{e}_AB_{scope}", total, ("Y=1", "F=Y", "P=Y"))
            pooled[scope].update(total)
            combined.update(total)
        record(f"epoch{e}_AB_TQ", combined, ("B=Y",))
    for scope in _PEER:
        record(f"pooled_AB_{scope}", pooled[scope], ("B=Y",))
    return dict(passed=True, pure_check_weight="1/32", mixed_check_weight="1/24", rates=rates)


def c3p2c_schedule_order_sha256(batches):
    """Use the same portable row coordinates and strings as the P2b order commitment."""
    return neural_data._digest([[[r["bank"], r["world_id"], r["t"], r["flips"], r.get("epoch"),
                                  r["prompt_text"], r["action_text"]] for r in batch] for batch in batches])


def _materialized_plan(banks):
    """Recover the witness coordinates from both training files, including every B identity."""
    result = {}
    for name, kind, quota in (("A", "routing", 768), ("B", "recovery", 128)):
        entries, populations = [], []
        for epoch in _EPOCHS:
            rows = [r for r in banks[epoch]["rows"] if r["bank"] == kind]
            _require(sum(r["p2c_canonical"] for r in rows) == quota
                     and all(r["p2c_canonical"] is (r["p2c_template"] and r["p2c_y"] == r["p2c_f"])
                             for r in rows)
                     and any(r["p2c_template"] and r["p2c_y"] != r["p2c_f"] for r in rows),
                     "Missing literal or reversed canonical presentations")
            if name == "A":
                rows = [r for r in rows if not any(r["flips"])]
            entries.append([_entry(r) for r in rows])
            populations.append(sorted(rows, key=lambda r: r["p2c_source_index"]))
        for a, b in zip(*populations, strict=True):
            _require(all(a[k] == b[k] for k in ("world_id", "t", "scope", "b", "verb", "flips", "recovery"))
                     and a["operands"][1:] == b["operands"][1:], "Changed semantic identity")
        result[name] = populations[0], entries
    return result


def _curriculum_summary(banks):
    epochs = [make_c3p2c_epoch_batches(banks[name]["rows"], e) for e, name in enumerate(_EPOCHS)]
    balance = audit_c3p2c_loss_weighted_balance(*epochs)
    batches = epochs[0] + epochs[1]
    order = c3p2c_schedule_order_sha256(batches)
    tokens = sum(len(r["actor_ids"]) for batch in batches for r in batch)
    _require(tokens == sum(banks[name]["actor_token_totals"] for name in _EPOCHS),
             "Supervised token total changed")
    schedule = dict(order_sha256=order, total_presentations=sum(map(len, batches)),
                    check_presentations=sum(r["check_required"] for b in batches for r in b),
                    total_supervised_actor_tokens=tokens)
    plan = _materialized_plan(banks)
    return dict(plan_sha256=_plan_sha256(plan), plan_balance=_balance_tables(plan),
                schedule_summary=schedule, schedule_order_sha256=order,
                total_supervised_actor_tokens=tokens, loss_weighted_balance=balance)


def _preflight(banks, baseline, frozen):
    """Keep the certified reachable validation bound and refresh the actual bank maxima."""
    prompts = {True: set(), False: set()}
    labels = {}
    for name, bank in banks.items():
        _require(not any(bank[k] for k in ("prompt_overflows", "action_overflows", "conflicts")),
                 "Invalid bank token audit")
        for row in bank["rows"]:
            for turn in (row, *row.get("continuation", ())):
                prompt, action = turn["prompt_text"], turn["action_text"]
                prompts[name.startswith("train")].add(prompt)
                _require(labels.setdefault(prompt, action) == action, "Conflicting C3-P2c action")
    _require(prompts[True].isdisjoint(prompts[False]), "TRAIN and TRAIN-val prompt overlap")
    maxima = {field: max(b[field] for b in banks.values()) for field in (
        "max_prompt_tokens", "max_action_tokens", "max_total_tokens", "memory_tokens",
        "max_check_plus_verb_tokens")}
    fast = maxima["max_check_plus_verb_tokens"] + 4
    reserved = max(maxima["max_prompt_tokens"], baseline["max_reachable_tokens"]) + MAX_NEW_TOKENS
    _require(baseline["passed"] and baseline["bounded_val_worlds"] == 192
             and baseline["max_reachable_memory_tokens"] <= MAX_MEMORY_TOKENS
             and maxima["memory_tokens"] <= MAX_MEMORY_TOKENS and reserved <= MAX_MODEL_WINDOW
             and maxima["max_action_tokens"] <= MAX_NEW_TOKENS and fast <= MAX_NEW_TOKENS
             and (not frozen or fast == 20), "C3-P2c token caps changed or overflowed")
    return dict(baseline, **maxima, fast_max_new_tokens=fast, max_reserved_tokens=reserved,
                conflicts=0, prompt_overflows=0, action_overflows=0, train_val_prompt_overlap=0)


def _published_p2():
    path = _PUBLISHED_P2_CERTIFICATE
    _require(path.is_file() and not path.is_symlink(), "Missing published C3-P2 certificate")
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == FROZEN_P2_CPU_CERTIFICATE_SHA256,
             "Published C3-P2 certificate digest mismatch")
    release = json.loads(raw, object_pairs_hook=_unique_object)
    _require({k: v["dataset_sha256"] for k, v in release["datasets"].items() if k not in _EPOCHS}
             == FROZEN_P2_EVAL_DATASET_SHA256S, "Frozen evaluation digest mismatch")
    return release


def c3p2c_dataset_path(directory, name):
    _require(name in DATASET_SIZES, "Unknown C3-P2c dataset")
    return Path(directory) / f"xpsr96_route_c_c3p2c_{name}.json"


def _training_manifest(name, rows, worlds, tokenizer):
    # The frozen manifest annotates every primary and continuation action. Change
    # the protocol only on the two new banks and commit it in their digests.
    bank = p2._manifest(name, rows, worlds, tokenizer)
    del bank["dataset_sha256"]
    bank["protocol"] = ROUTE_C_C3P2C_PROTOCOL
    bank["dataset_sha256"] = neural_data._digest(bank)
    return bank


def _bank_evidence(banks, baseline, frozen):
    """Recompute certificate fields that can be checked without a tokenizer or a host."""
    if frozen:
        _require({k: b["dataset_sha256"] for k, b in banks.items() if k not in _EPOCHS}
                 == FROZEN_P2_EVAL_DATASET_SHA256S, "Changed C3-P2 reference digest")
    recovery = []
    for name in _EPOCHS:
        bank = banks[name]
        receipts = p2._receipt_audit(bank["rows"], validation=False)
        _require(all(bank[k] == v for k, v in receipts.items()) and bank["t7_receipt_only_accuracy"] == .5,
                 "Invalid recovery receipt audit")
        recovery.append([r for r in bank["rows"] if r["bank"] == "recovery"])
    preflight = _preflight(banks, baseline["preflight"], frozen)
    audit = verify_p2b_physical_binding_equivariance(banks, require_two_token_scope_bound=frozen)
    _require(audit["train_flipped_r_pairs"] == audit["train_r_pairs"] == 768,
             "Incomplete routing R equivariance")
    teacher = p2.b1b.B1bPublicTeacher("hegel")
    flipped = sum(_check_twins(a, b, teacher) for a, b in zip(*recovery, strict=True))
    _require(len(recovery[0]) == 512 and flipped == 128, "Incomplete recovery R equivariance")
    audit.update(recovery_pairs=len(recovery[0]), recovery_flipped_r_pairs=flipped)
    return dict(protocol=ROUTE_C_C3P2C_PROTOCOL, passed=True, arm="hegel",
                source_adapter_sha256=SOURCE_ADAPTER_SHA256,
                source_parent_ledger_sha256=SOURCE_PARENT_LEDGER_SHA256,
                frozen_p2_cpu_certificate_sha256=FROZEN_P2_CPU_CERTIFICATE_SHA256 if frozen else None,
                implementation_files_sha256=current_p2c_implementation_files_sha256(),
                tokenizer=baseline["tokenizer"], train_seed=TRAIN_SEED, val_seed=VAL_SEED,
                custody=baseline["custody"], dev_openings=0, rloo_updates=0,
                datasets={name: p2._summary(bank) for name, bank in banks.items()},
                verb_token_ids=p2.VERB_TOKEN_IDS, shared_prefix=[1183], preflight=preflight,
                fast_max_new_tokens=preflight["fast_max_new_tokens"],
                max_check_plus_verb_tokens=preflight["max_check_plus_verb_tokens"],
                max_action_tokens=preflight["max_action_tokens"],
                t7_receipts=banks["train_epoch0"]["t7_receipts"], t7_receipt_only_accuracy=.5,
                equivariance_audit=audit, **_curriculum_summary(banks))


def _check_path(path):
    _require(not any(p.is_symlink() for p in (path, *path.parents))
             and (not path.exists() or (path.is_file() and path.stat().st_nlink == 1)),
             "Expected an independent regular C3-P2c file")


def certify_route_c_c3p2c_cpu(model, *, out_path=None, datasets_dir=None, require_frozen_p2_digests=True):
    """Qualify the pinned tokenizer, complementary TRAIN banks and unchanged P2 references."""
    _require(type(require_frozen_p2_digests) is bool, "Expected a boolean custody policy")
    paths = {}
    certificates = set()
    if datasets_dir is not None:
        paths = {name: c3p2c_dataset_path(datasets_dir, name) for name in DATASET_SIZES}
        certificates.add(Path(datasets_dir) / ROUTE_C_C3P2C_CPU_CERTIFICATE_NAME)
    if out_path is not None:
        certificates.add(Path(out_path))
    for path in (*paths.values(), *certificates):
        _check_path(path)
    for path in certificates:
        _require(path.resolve() not in {p.resolve() for p in paths.values()}
                 and path.resolve() != _PUBLISHED_P2_CERTIFICATE.resolve()
                 and (not path.exists() or path.name == ROUTE_C_C3P2C_CPU_CERTIFICATE_NAME
                      or not path.name.startswith("xpsr96_")), "Cannot overwrite a frozen record or bank")

    frozen = require_frozen_p2_digests
    release = _published_p2() if frozen else None
    implementation = current_p2c_implementation_files_sha256()
    tokenizer = load_xpsr_tokenizer(Path(model).expanduser()) if isinstance(model, (str, Path)) else model
    # Use an isolated directory even for certificate-only calls. The P2 loader
    # authenticates the source epoch and all five references before any replay.
    with TemporaryDirectory() as directory:
        baseline = p2.certify_route_c_c3p2_cpu(tokenizer, datasets_dir=directory)
        _require(not frozen or baseline == release, "Rebuilt C3-P2 differs from the frozen certificate")
        banks = p2.load_c3p2_datasets(directory, baseline)
    source = banks.pop("train_epoch0")["rows"]
    del banks["train_epoch1"]
    plan = build_c3p2c_plan(source)
    balance = audit_c3p2c_plan(plan)
    transitions = audit_semantic_binding_intervention(source)
    worlds = p2.generate_c3p2_train_worlds()
    epochs, replay = _build_epochs(source, plan, worlds)
    for name, rows in zip(_EPOCHS, epochs, strict=True):
        banks[name] = _training_manifest(name, rows, worlds, tokenizer)
        retained = [r for r in rows if r["bank"] == "retention"]
        _require(retained == [dict(r, p2c_canonical=True) for r in source if r["bank"] == "retention"],
                 "C3-P2 retention rows changed")
    certificate = _bank_evidence(banks, baseline, frozen)
    _require(certificate["plan_balance"] == balance, "TRAIN banks disagree with the witness")
    _require(certificate["implementation_files_sha256"] == implementation
             == current_p2c_implementation_files_sha256(), "Implementation changed during qualification")
    certificate.update(replay_audit=replay, semantic_binding_intervention=transitions)
    for name, path in paths.items():
        with training.atomic_file(path) as tmp:
            tmp.write_text(neural_data._json(banks[name]) + "\n", encoding="utf-8")
    for path in certificates:
        training.write_json(path, certificate)
    return certificate


def _read_bank(directory, name, certificate, populations, frozen):
    path = c3p2c_dataset_path(directory, name)
    _check_path(path)
    _require(path.is_file(), "Missing C3-P2c dataset")
    raw = path.read_bytes()
    bank = json.loads(raw, object_pairs_hook=_unique_object)
    _require(isinstance(bank, dict), "Expected a dataset object")
    digest = bank.pop("dataset_sha256")
    _require(neural_data._digest(bank) == digest, "C3-P2c dataset digest mismatch")
    bank["dataset_sha256"] = digest
    if frozen and name not in _EPOCHS:
        _require(digest == FROZEN_P2_EVAL_DATASET_SHA256S[name]
                 and raw == (neural_data._json(bank) + "\n").encode(), "Changed C3-P2 reference bank")
    if name.startswith("train"):
        split, prefix, source = p2.b1b.SPLIT, f"train-b1b-{TRAIN_SEED}-", "train"
    else:
        split, prefix, source = VAL_SPLIT, f"train-c3p1-val-{VAL_SEED}-", "standard_val_cubes"
    protocol = ROUTE_C_C3P2C_PROTOCOL if name in _EPOCHS else p2.ROUTE_C_C3P2_PROTOCOL
    _require(bank["protocol"] == protocol and bank["arm"] == "hegel" and bank["name"] == name
             and bank["split"] == split and p2._summary(bank) == certificate["datasets"][name]
             and bank["world_specs_sha256"] == populations[source]["world_specs_sha256"]
             and len(bank["rows"]) == bank["row_count"] == DATASET_SIZES[name]
             and all(r["split"] == split and r["world_id"].startswith(prefix) and r["domain"] in DOMAINS
                     for r in bank["rows"]), "C3-P2c dataset manifest or split custody mismatch")
    return bank


def load_c3p2c_datasets(datasets_dir, certificate):
    """Verify all seven files and reproduce the certified optimizer schedule before reservation."""
    try:
        frozen = certificate["frozen_p2_cpu_certificate_sha256"] is not None
        _require(certificate["protocol"] == ROUTE_C_C3P2C_PROTOCOL and certificate["passed"] is True
                 and certificate["implementation_files_sha256"] == current_p2c_implementation_files_sha256()
                 and certificate["plan_sha256"] == EXPECTED_P2C_PLAN_SHA256
                 and certificate["tokenizer"]["pinned"] is True
                 and set(certificate["datasets"]) == set(DATASET_SIZES)
                 and certificate["replay_audit"] == _expected_replay()
                 and certificate["semantic_binding_intervention"] == _TRANSITIONS,
                 "Invalid C3-P2c certificate")
        baseline = _published_p2() if frozen else certificate
        custody = certificate["custody"]
        _require(custody["passed"] is True and custody["dev_openings"] == 0
                 and custody["frozen_certificate_sha256"] == p2._P1_CERT_SHA256
                 and len(custody["overlap"]) == 30 and not any(custody["overlap"].values()),
                 "Invalid C3-P2c population custody")
        populations = p2._frozen_certificate()["datasets"]
        banks = {name: _read_bank(datasets_dir, name, certificate, populations, frozen)
                 for name in DATASET_SIZES}
        expected = _bank_evidence(banks, baseline, frozen)
        expected.update(replay_audit=_expected_replay(), semantic_binding_intervention=_TRANSITIONS)
        _require(neural_data._digest(expected) == neural_data._digest(certificate),
                 "C3-P2c certificate differs from materialized evidence")
        return banks
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed C3-P2c certificate or dataset") from exc
