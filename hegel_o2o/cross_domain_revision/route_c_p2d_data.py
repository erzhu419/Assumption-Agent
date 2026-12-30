"""C3-P2d copy targets, complementary presentation order and TRAIN-only CPU evidence."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory

from .. import _g1_training as training
from . import memory, neural_data, route_c_p2_data as p2, route_c_p2c_data as p2c
from .neural_protocol import (
    MAX_NEW_TOKENS, _unique_object, encode_xpsr_action, load_xpsr_tokenizer, parse_neural_action,
)
from .neutral_env import run_episode
from .route_c_data import RECOVERIES, TRAIN_SEED, VAL_SEED, VAL_SPLIT
from .route_c_p2_data import (
    CHECK_FIELDS, DATASET_SIZES, VERB_TOKEN_IDS, extract_check_operands, requires_check_prefix,
    score_check_operands,
)
from .route_c_p2c_data import _EPOCHS, _check_path, _require, relabel_clean_env
from .route_c_p2d_protocol import (
    DISCORDANT_ALL, EXPECTED_P2C_PLAN_SHA256, EXPECTED_P2D_DIGIT_TOKEN_IDS,
    EXPECTED_P2D_FAST_MAX_NEW_TOKENS, EXPECTED_P2D_ORIGIN_INDICES_SHA256,
    EXPECTED_P2D_SUPERVISED_ACTOR_TOKENS, FROZEN_P2_CPU_CERTIFICATE_SHA256,
    FROZEN_P2_EVAL_DATASET_SHA256S, ROUTE_C_C3P2D_CPU_CERTIFICATE_NAME, ROUTE_C_C3P2D_PROTOCOL,
    current_p2d_implementation_files_sha256, required_discordant_strata,
)
from .types import DOMAINS

P2D_CHECK_FIELDS = ("copy_t", "copy_q", *CHECK_FIELDS)
P2D_SIX_FIELDS = CHECK_FIELDS[1:]
_CHECK_P2D = re.compile(r'CHECK T([01])Q([01]) ([TQ][01]) ([0-9]{2}) ([A-Z?]) ([A-Z]) ([0-9]{2}) ([A-Z?]) ([A-Z])')
_SOURCE_ORDER = "bc1fdad13f78db379f799a054868388df4ade21f60bf8ec77af71c2e08f2b56e"
_COPY_COUNTS = dict(Q00=864, Q01=864, Q10=864, Q11=864, T00=1856, T10=1856)
_PEER_AUDIT = dict(t_focal_rows=1536, invariant_selection_and_operands=1536,
                   invariant_commands=1536, deliveries=1536, passed=True)


def extract_p2d_check_operands(prompt_text, arm):
    view = memory.decode_prompt(prompt_text)
    return str(view["bound"]["T"]), str(view["bound"]["Q"]), *extract_check_operands(prompt_text, arm)


def format_p2d_check_action(prompt_text, action, arm="hegel"):
    wire = json.dumps(action, separators=(",", ":"))
    if not requires_check_prefix(prompt_text):
        return wire
    ct, cq, *seven = extract_p2d_check_operands(prompt_text, arm)
    line = f"CHECK T{ct}Q{cq} " + " ".join(seven)
    _require(_CHECK_P2D.fullmatch(line), "Public operands outside C3-P2d grammar")
    return line + "\n" + wire


def parse_c3p2d_action(raw_text, *, require_check):
    """Strip syntax only. Keep a complete prefix observable even on a truncated JSON tail."""
    raw = raw_text if isinstance(raw_text, str) else ""
    line, lf, command = raw.partition("\n")
    present = line.startswith("CHECK")
    match = _CHECK_P2D.fullmatch(line) if lf else None
    if require_check:
        valid_prefix = bool(match and command.startswith('["'))
        wire = parse_neural_action(command) if valid_prefix else None
        if wire is not None and command != json.dumps(wire, separators=(",", ":")):
            wire = None
    else:
        valid_prefix = not present
        wire = parse_neural_action(raw) if valid_prefix else None
    full = match.groups() if match and valid_prefix else None
    return dict(wire=wire, syntax_valid=wire is not None, check_required=require_check,
                check_present=present, check_syntax_valid=valid_prefix,
                check_line=line if present else None, copy_bits=full[:2] if full else None,
                operands=full[2:] if full else None, full_operands=full)


def score_p2d_check_operands(predicted_copy_bits, expected_copy_bits, predicted_operands, expected_operands):
    """Score the generated copies independently of the original seven-field projection."""
    _require(len(expected_copy_bits) == 2, "Expected two reference copy digits")
    result = score_check_operands(predicted_operands, expected_operands)
    valid = isinstance(predicted_copy_bits, (tuple, list)) and len(predicted_copy_bits) == 2
    t, q = (valid and predicted_copy_bits[i] == expected_copy_bits[i] for i in (0, 1))
    return dict(result, copy_t_correct=t, copy_q_correct=q, copy_exact=t and q,
                exact_full_tuple=t and q and result["exact_operand_tuple"])


def annotate_c3p2d_token_spans(tokenizer, action_text, require_check):
    """Partition the EOS-inclusive actor, keeping both literal copy labels in the wrapper."""
    parsed = parse_c3p2d_action(action_text, require_check=require_check)
    _require(parsed["syntax_valid"] and parsed["wire"][0] in VERB_TOKEN_IDS, "Invalid C3-P2d target")
    encoded = tokenizer(action_text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encode_xpsr_action(tokenizer, action_text)
    offsets = encoded["offset_mapping"]
    _require(len(ids) <= MAX_NEW_TOKENS and tuple(encoded["input_ids"]) == ids[:-1]
             and len(offsets) == len(ids) - 1, "Invalid actor length or offset mapping")
    cursor = 0
    for start, end in offsets:
        _require(start == cursor and end > start, "Discontinuous C3-P2d actor offsets")
        cursor = end
    _require(cursor == len(action_text), "Incomplete C3-P2d actor offsets")
    boundary = len(parsed["check_line"]) + 1 if require_check else 0
    prefix = [i for i, (_, end) in enumerate(offsets) if end <= boundary]
    decision = len(prefix) + 1
    verb = parsed["wire"][0]
    _require(decision < len(offsets) and tuple(offsets[decision - 1]) == (boundary, boundary + 2)
             and tuple(offsets[decision]) == (boundary + 2, boundary + 3)
             and ids[decision - 1:decision + 1] == (1183, VERB_TOKEN_IDS[verb])
             and action_text[boundary:boundary + 3] == '["' + verb,
             "Unexpected JSON prefix or decision token")
    fields, used = {}, set()
    if require_check:
        match = _CHECK_P2D.fullmatch(parsed["check_line"])
        for group, name in enumerate(P2D_CHECK_FIELDS, 1):
            start, end = match.span(group)
            span = [i for i in prefix if offsets[i][0] < end and offsets[i][1] > start]
            _require(span and not used.intersection(span) and offsets[span[-1]][1] == end,
                     "Unaligned CHECK field")
            if group <= 2:
                _require(len(span) == 1 and tuple(offsets[span[0]]) == (start, end),
                         "Copy digit absorbed a wrapper token")
            else:
                first = offsets[span[0]][0]
                _require(first == start or (first == start - 1 and action_text[first] == " "),
                         "CHECK field crossed a wrapper boundary")
            fields[name] = span
            used.update(span)
    wrapper = [i for i in prefix if i not in used]
    _require(not require_check or wrapper, "Missing CHECK wrapper")
    return dict(actor_ids=list(ids), check_required=require_check, check_prefix_indices=prefix,
                check_field_indices=fields, wrapper_indices=wrapper,
                decision_token_index=decision, d_i=decision,
                wire_indices=[i for i in range(len(prefix), len(ids)) if i != decision])


def _origin_digest(indices):
    return sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()


# The reference witness fixes both traversal order and every draw from the single RNG.
def paired_p2d_origin_indices(original_256_p2c_batches):
    """Keep mixed/pure assignment, pair Y twins, and divide masks across halves."""
    original = original_256_p2c_batches
    check = _require
    flat = [r for batch in original for r in batch]
    check(len(original) == 256 and all(len(b) == 32 for b in original), "source shape")
    pairs = defaultdict(dict)
    retention = [[], []]
    for j, r in enumerate(flat):
        if r["bank"] == "retention":
            retention[j // 4096].append(j)
            continue
        key = (r["bank"], r["p2c_source_index"], tuple(r["flips"]))
        y = r["p2c_y"]
        check(y in (0, 1) and y not in pairs[key], "duplicate presentation")
        pairs[key][y] = j
    check(len(pairs) == 3584 and all(len(p) == 2 for p in pairs.values()), "incomplete twins")
    rng = Random(1001)
    anchors = defaultdict(list)
    rec = defaultdict(list)
    half_rec = [defaultdict(list), defaultdict(list)]
    for (bank, source, mask), p in sorted(pairs.items()):
        pair = (p[0], p[1])
        r, s = (flat[j] for j in pair)
        for field in ("scope", "t", "p2c_peer", "p2c_f", "p2c_mixed", "verb", "recovery"):
            check(r[field] == s[field], "twin mismatch " + field)
        if bank == "routing":
            anchors[source].append((mask, pair))
        else:
            check(bank == "recovery", "unexpected bank")
            rec[r["t"], r["verb"], r["p2c_f"]].append(pair)

    def literal(pair):
        return sum(flat[j]["p2c_canonical"] for j in pair)

    # Exact recovery allocation by t, verb and F. Alternate any odd
    # canonical surplus across cells, so each half has 128 literal rows.
    offset = 0
    for (t, v, f), entries in sorted(rec.items()):
        rng.shuffle(entries)
        entries.sort(key=literal, reverse=True)
        check(len(entries) == (16 if t == 7 else 24), "recovery stratum")
        for i, pair in enumerate(entries):
            half_rec[(i + offset) % 2][v].append(pair)
        offset ^= sum(map(literal, entries)) % 2

    # Pair members at indices j and j+4 land on the same DDP rank
    # and in the same four-example local microbatch (rank::4).
    def pack(units):
        # Each rank gets two pairs per scope on pure updates, and two
        # routing, one recovery and one retention pair on mixed updates.
        bins = defaultdict(list)
        for pair in units:
            r = flat[pair[0]]
            bins[(r["bank"], r["scope"] if r["bank"] == "routing" else "")].append(pair)
        lanes = [[] for _ in range(4)]
        for block in bins.values():
            check(len(block) % 4 == 0, "rank stratum")
            rng.shuffle(block)
            for j, pair in enumerate(block):
                lanes[j % 4].append(pair)
        for lane in lanes:
            rng.shuffle(lane)
        units = [p for quartet in zip(*lanes, strict=True) for p in quartet]
        out = []
        for i in range(0, 16, 4):
            block = [p if rng.randrange(2) else p[::-1] for p in units[i:i+4]]
            out.extend(p[0] for p in block)
            out.extend(p[1] for p in block)
        return out

    # Counterbalance which parity is seen first within each exposure group.
    groups = defaultdict(list)
    for source, items in sorted(anchors.items()):
        r = flat[items[0][1][0]]
        groups[r["scope"], r["p2c_mixed"], r["p2c_peer"]].append(source)
    first = {}
    for group in groups.values():
        check(len(group) % 2 == 0, "odd parity stratum")
        rng.shuffle(group)
        first.update((source, i % 2) for i, source in enumerate(group))
    out = []
    for half in range(2):
        pure = {"T": [], "Q": []}
        mixed = []
        for source, items in sorted(anchors.items()):
            r = flat[items[0][1][0]]
            # Four-bit parity gives two disjoint strength-three half-cubes.
            unit = [p for mask, p in items if sum(mask) % 2 == (half ^ first[source])]
            check(len(items) == 16 and len(unit) == 8, "mask coverage")
            for y in [0, 1]:
                check(Counter(flat[p[y]]["verb"] for p in unit) == dict(W=4, R=2, O=2), "mask balance")
            (mixed if r["p2c_mixed"] else pure[r["scope"]]).append(unit)
        for block in [*pure.values(), mixed, *half_rec[half].values(), retention[half]]:
            rng.shuffle(block)
        check(len(pure["T"]) == len(pure["Q"]) == len(mixed) == 64, "scope counts")
        batches = [pack(t + q) for t, q in zip(pure["T"], pure["Q"])]
        for unit in mixed:
            correction = [half_rec[half][v].pop() for v in "WROS"]
            spare = [(retention[half].pop(), retention[half].pop()) for _ in range(4)]
            batches.append(pack(unit + correction + spare))
        rng.shuffle(batches)
        out.extend(batches)
    check(sorted(j for batch in out for j in batch) == list(range(8192)), "multiset changed")
    for h in (0, 1):
        lit = Counter()
        strata = Counter()
        for batch in out[128*h:128*(h+1)]:
            rows = [flat[j] for j in batch if flat[j]["bank"] != "retention"]
            check(len(rows) in (24, 32) and 2*sum(r["p2c_y"] for r in rows) == len(rows), "Y balance")
            if len(rows) == 24:
                check(Counter(r["verb"] for r in rows if r["bank"] == "recovery") ==
                      dict.fromkeys("WROS", 2), "recovery class")
            for rank in range(4):
                shard = batch[rank::4]
                for lo in (0, 4):
                    bits = [flat[j]["p2c_y"] for j in shard[lo:lo+4] if flat[j]["bank"] != "retention"]
                    check(len(bits) in (2,4) and sum(bits)*2 == len(bits), "microbatch imbalance")
            for r in rows:
                lit[r["bank"]] += int(r["p2c_canonical"])
                strata[r["bank"], len(rows), r["scope"], r["p2c_f"], r["b"],
                       r["p2c_peer"], r["p2c_y"]] += 1
        check(lit == dict(routing=768, recovery=128), "canonical quota")
        for key, count in strata.items():
            check(strata[(*key[:-1], 1-key[-1])] == count, "unbalanced conditional stratum")
    check(_origin_digest(out) == EXPECTED_P2D_ORIGIN_INDICES_SHA256, "P2d origin order mismatch")
    return out


def c3p2d_origin_indices_sha256(batches):
    return _origin_digest([[r["origin_index"] for r in batch] for batch in batches])


def c3p2d_schedule_order_sha256(batches):
    """Commit the actual extended actor targets independently of the permutation."""
    return neural_data._digest([[[r["bank"], r["world_id"], r["t"], r["flips"], r["source_epoch"],
                                  r["schedule_half"], r["prompt_text"], r["action_text"]]
                                 for r in batch] for batch in batches])


def make_c3p2d_paired_batches(epoch0_rows, epoch1_rows, seed=TRAIN_SEED):
    """Keep the two certified source epochs intact, including provenance on retention."""
    original = []
    for epoch, rows in enumerate((epoch0_rows, epoch1_rows)):
        _require(all(type(r.get("source_epoch")) is int and r["source_epoch"] == epoch for r in rows),
                 "Invalid C3-P2d source_epoch")
        original.extend(p2c.make_c3p2c_epoch_batches(rows, epoch, seed))
    indices = paired_p2d_origin_indices(original)
    flat = [r for batch in original for r in batch]
    return [[dict(flat[j], origin_index=j, schedule_half=i // 128) for j in batch]
            for i, batch in enumerate(indices)]


def _pairing_audit(batches):
    """Recount on materialized rows, including the two four-row shards on each rank."""
    updates = microbatches = with_check = 0
    halves = []
    for h in (0, 1):
        canonical, strata, sizes = Counter(), Counter(), Counter()
        for batch in batches[128 * h:128 * (h + 1)]:
            rows = [r for r in batch if r["check_required"]]
            n = len(rows)
            _require(n in (24, 32) and sum(r["p2c_y"] for r in rows) * 2 == n, "Unbalanced update")
            recovery = Counter(r["recovery"] for r in rows if r["bank"] == "recovery")
            _require(recovery == (dict.fromkeys(RECOVERIES, 2) if n == 24 else {}),
                     "Unexpected recovery classes in paired update")
            sizes[n] += 1
            updates += 1
            for r in batch:
                _require(r["source_epoch"] == r["origin_index"] // 4096 and r["schedule_half"] == h,
                         "Paired presentation provenance changed")
                if r["check_required"]:
                    _require(r["p2c_mixed"] is (n == 24), "CHECK denominator changed")
                    canonical[r["bank"]] += int(r["p2c_canonical"])
                    strata[r["bank"], n, r["scope"], r["p2c_f"], r["b"], r["p2c_peer"], r["p2c_y"]] += 1
            for rank in range(4):
                shard = batch[rank::4]
                for lo in (0, 4):
                    bits = [r["p2c_y"] for r in shard[lo:lo+4] if r["check_required"]]
                    _require(len(bits) in (2, 4) and 2 * sum(bits) == len(bits), "Unbalanced rank microbatch")
                    microbatches += 1
                    with_check += int(bool(bits))
                for a, b in zip(shard[::2], shard[1::2], strict=True):
                    _require(a["bank"] == b["bank"] and (a["bank"] == "retention" or (
                        a["p2c_source_index"] == b["p2c_source_index"] and a["flips"] == b["flips"]
                        and a["p2c_y"] != b["p2c_y"])), "Complementary pair crossed a rank or microbatch")
        _require(canonical == dict(routing=768, recovery=128) and sizes == {24: 64, 32: 64},
                 "Wrong schedule half quotas")
        _require(all(strata[(*key[:-1], 1 - key[-1])] == n for key, n in strata.items()),
                 "Unbalanced conditional stratum")
        halves.append(dict(canonical=dict(canonical), conditional_balance=True,
                           pure_updates=sizes[32], mixed_updates=sizes[24], strata=len(strata)))
    _require(updates == 256 and microbatches == with_check == 2048, "Incomplete pairing audit")
    return dict(balanced_updates=updates, balanced_rank_microbatches=microbatches,
                rank_microbatches_with_check=with_check, halves=halves)


def audit_peer_relabel_invariance(p2_epoch0_rows, worlds):
    """Replay a disjoint diagnostic intervention. No relabeled examples enter a bank."""
    indexed = {w.world_id: w for w in worlds}
    prefixes, identities = {}, set()
    teacher = p2.b1b.B1bPublicTeacher("hegel")
    counts = Counter()
    for row in p2_epoch0_rows:
        if row["bank"] != "routing" or row["scope"] != "T":
            continue
        wid, t = row["world_id"], row["t"]
        _require(row["split"] == indexed[wid].split == p2.b1b.SPLIT and row["epoch"] == 0,
                 "Expected an original TRAIN row")
        identity = wid, t, tuple(row["flips"])
        _require(identity not in identities, "Duplicate peer relabeling source")
        identities.add(identity)
        if (wid, t) not in prefixes:
            prefixes[wid, t] = p2c._clean_prefix(indexed[wid], t)
        env = neural_data._flip_history(prefixes[wid, t], row["flips"])
        prompt = row["prompt_text"]
        before = extract_p2d_check_operands(prompt, "hegel")
        _require(env.prompt("hegel") == prompt and before[1] == "0"
                 and before[2:] == tuple(row["operands"]), "Incorrect intervention source")
        counts["t_focal_rows"] += 1
        relabel_clean_env(env, "Q", 1)
        changed = env.prompt("hegel")
        _require(extract_p2d_check_operands(changed, "hegel") == (before[0], "1", *before[2:]),
                 "Peer relabeling changed selection or keyed operands")
        counts["invariant_selection_and_operands"] += 1
        wire = p2.parse_c3p2_action(row["action_text"], require_check=True)["wire"]
        _require(wire == teacher.act(prompt) == teacher.act(changed), "Peer relabeling changed the wire")
        counts["invariant_commands"] += 1
        outcome = run_episode(env, teacher)
        _require(outcome.delivery == 1 and outcome.sentinel_preserved, "Peer relabeling lost delivery")
        counts["deliveries"] += 1
    summary = dict(counts, passed=True)
    _require(summary == _PEER_AUDIT, "Incomplete T-focal peer relabeling audit")
    return summary


def _turns(rows):
    for row in rows:
        yield row
        yield from row.get("continuation", ())


def _prompt_hashes(banks):
    return {name: neural_data._digest([r["prompt_text"] for r in _turns(banks[name]["rows"])])
            for name in FROZEN_P2_EVAL_DATASET_SHA256S}


def _upgrade_turn(turn, tokenizer):
    """Preserve every prompt and replayed wire, including recovery and execution continuations."""
    required = turn["check_required"]
    old = p2.parse_c3p2_action(turn["action_text"], require_check=required)
    _require(old["syntax_valid"] and old["wire"][0] == turn["verb"], "Invalid source target")
    action = format_p2d_check_action(turn["prompt_text"], old["wire"])
    parsed = parse_c3p2d_action(action, require_check=required)
    _require(parsed["wire"] == old["wire"] and parsed["operands"] == old["operands"],
             "CHECK extension changed the seven-field target or semantic command")
    result = dict(turn, action_text=action, copy_bits=list(parsed["copy_bits"]) if required else None,
                  full_operands=list(parsed["full_operands"]) if required else None)
    result.update(annotate_c3p2d_token_spans(tokenizer, action, required))
    if "continuation" in turn:
        result["continuation"] = [_upgrade_turn(t, tokenizer) for t in turn["continuation"]]
    return result


def _actor_stats(rows):
    return dict(actor_token_totals=sum(len(r["actor_ids"]) for r in rows),
                max_action_tokens=max(len(t["actor_ids"]) for t in _turns(rows)),
                max_check_plus_verb_tokens=max(t["decision_token_index"] + 1 for t in _turns(rows)
                                               if t["check_required"]))


def _upgrade_bank(source, tokenizer):
    rows = [_upgrade_turn(row, tokenizer) for row in source["rows"]]
    if source["name"] in _EPOCHS:
        for row in rows:
            row["source_epoch"] = _EPOCHS.index(source["name"])
    audit = neural_data._TokenAudit(tokenizer)
    for turn in _turns(rows):
        audit.add(turn)
    stats = _actor_stats(rows)
    stats.update(audit.report(), protocol=ROUTE_C_C3P2D_PROTOCOL)
    # Store the few superseded manifest fields so that the complete original
    # bank, including its token spans, can be authenticated again at launch.
    delta = {k: source[k] for k in (*stats, "dataset_sha256")}
    bank = dict(source, rows=rows, source_manifest_fields=delta, **stats)
    del bank["dataset_sha256"]
    return dict(bank, dataset_sha256=neural_data._digest(bank))


def _project_turn(turn, digits):
    """Undo the copy insertion in token and character coordinates without a tokenizer."""
    required = turn["check_required"]
    parsed = parse_c3p2d_action(turn["action_text"], require_check=required)
    _require(required is requires_check_prefix(turn["prompt_text"])
             and parsed["syntax_valid"] and parsed["wire"][0] == turn["verb"],
             "Changed target syntax, CHECK mask or verb")
    ids, d = turn["actor_ids"], turn["decision_token_index"]
    prefix, fields = turn["check_prefix_indices"], turn["check_field_indices"]
    wrapper, wire = turn["wrapper_indices"], turn["wire_indices"]
    _require(0 < d < len(ids) - 1 and len(ids) <= MAX_NEW_TOKENS and d == turn["d_i"]
             and ids[d - 1:d + 1] == [1183, VERB_TOKEN_IDS[turn["verb"]]]
             and prefix == list(range(d - 1)) and wire == [d - 1, *range(d + 1, len(ids))]
             and set(fields) == (set(P2D_CHECK_FIELDS) if required else set())
             and all(fields.values()) and bool(wrapper) == required
             and sorted(wrapper + [i for span in fields.values() for i in span]) == prefix,
             "Invalid C3-P2d actor partition")
    original = turn.copy()
    original.pop("source_epoch", None)
    bits, full = original.pop("copy_bits"), original.pop("full_operands")
    if required:
        _require(full == list(parsed["full_operands"]) == list(extract_p2d_check_operands(
            turn["prompt_text"], "hegel")) and bits == full[:2] and turn["operands"] == full[2:],
            "C3-P2d labels disagree with public evidence")
        _require(len(fields["scope_bound"]) == 2, "Expected two scope_bound tokens")
        for field, bit in zip(("copy_t", "copy_q"), bits, strict=True):
            index, = fields[field]
            _require(digits.setdefault(bit, ids[index]) == ids[index], "Inconsistent copy digit token")
        # With the pinned tokenizer ' T', b_T, 'Q', b_Q are exactly four
        # consecutive tokens. The following scope starts with its own space.
        start = fields["copy_t"][0] - 1
        end = start + 4
        _require(start >= 1 and start in wrapper and start + 2 in wrapper
                 and fields["copy_q"] == [start + 3] and fields["scope_bound"] == [end, end + 1]
                 and ids[end + 1] == digits[turn["operands"][0][1]], "Invalid copy or binding spans")

        def project(indices):
            return [i if i < start else i - 4 for i in indices if i < start or i >= end]

        original.update(action_text="CHECK " + " ".join(turn["operands"]) + "\n"
                        + turn["action_text"].split("\n", 1)[1],
                        actor_ids=ids[:start] + ids[end:], check_prefix_indices=project(prefix),
                        check_field_indices={k: project(fields[k]) for k in CHECK_FIELDS},
                        wrapper_indices=project(wrapper), wire_indices=project(wire),
                        decision_token_index=d - 4, d_i=d - 4)
    else:
        _require(bits is full is turn["operands"] is None and d == 1, "Unexpected bare JSON operands")
    if "continuation" in turn:
        original["continuation"] = [_project_turn(t, digits) for t in turn["continuation"]]
    return original


def _project_bank(bank, digits):
    stats = _actor_stats(bank["rows"])
    _require(all(bank[k] == v for k, v in stats.items()) and bank["protocol"] == ROUTE_C_C3P2D_PROTOCOL,
             "Invalid C3-P2d token totals or protocol")
    source = bank.copy()
    previous = source.pop("source_manifest_fields")
    _require(set(previous) == {*stats, "max_prompt_tokens", "max_total_tokens", "protocol", "dataset_sha256"}
             and previous["max_prompt_tokens"] == source["max_prompt_tokens"],
             "Changed source manifest fields")
    source.update(previous)
    source["rows"] = [_project_turn(t, digits) for t in bank["rows"]]
    digest = source.pop("dataset_sha256")
    _require(neural_data._digest(source) == digest, "C3-P2d projection differs from original bank")
    return dict(source, dataset_sha256=digest)


def _bank_evidence(banks, baseline, frozen):
    """Derive the same evidence at certification and loading, before any GPU reservation."""
    digits = {}
    source = {name: _project_bank(bank, digits) for name, bank in banks.items()}
    spans = [r["check_field_indices"] for bank in banks.values() for r in _turns(bank["rows"])
             if r["check_required"]]
    span_audit = dict(check_turns=len(spans),
                      one_token_copy_t_turns=sum(len(f["copy_t"]) == 1 for f in spans),
                      one_token_copy_q_turns=sum(len(f["copy_q"]) == 1 for f in spans),
                      two_token_scope_bound_turns=sum(len(f["scope_bound"]) == 2 for f in spans))
    _require(set(span_audit.values()) == {len(spans)}, "Incomplete copy and selection spans")
    original = p2c._bank_evidence(source, baseline, frozen)
    _require(original["schedule_order_sha256"] == _SOURCE_ORDER
             and original["plan_sha256"] == EXPECTED_P2C_PLAN_SHA256
             and original["loss_weighted_balance"]["passed"]
             and len(original["loss_weighted_balance"]["rates"]) == 16,
             "Changed C3-P2c source order, plan or weighted balance")
    preflight = p2c._preflight(banks, baseline["preflight"], False)
    batches = make_c3p2d_paired_batches(*(banks[name]["rows"] for name in _EPOCHS))
    order = c3p2d_schedule_order_sha256(batches)
    origins = c3p2d_origin_indices_sha256(batches)
    tokens = sum(len(r["actor_ids"]) for batch in batches for r in batch)
    table = Counter(r["scope"] + "".join(r["copy_bits"]) for batch in batches for r in batch
                    if r["check_required"])
    _require(table == _COPY_COUNTS and origins == EXPECTED_P2D_ORIGIN_INDICES_SHA256
             and tokens == original["total_supervised_actor_tokens"] + 4 * sum(table.values()),
             "Incorrect C3-P2d copy census, order or token increment")
    if frozen:
        _require(digits == EXPECTED_P2D_DIGIT_TOKEN_IDS and tokens == EXPECTED_P2D_SUPERVISED_ACTOR_TOKENS
                 and preflight["max_check_plus_verb_tokens"] == 20 and preflight["max_action_tokens"] == 93
                 and preflight["fast_max_new_tokens"] == EXPECTED_P2D_FAST_MAX_NEW_TOKENS,
                 "Pinned C3-P2d actor encoding changed")
    discordant = {}
    for name in ("train_ref", "standard_val", "reordered_val"):
        rows = banks[name + "_cubes"]["rows"]
        discordant[name] = dict(Counter(f"{r['scope']}_T{t}Q{q}" for r in rows
                                        for t, q in (r["copy_bits"],) if t != q))
    missing_discordant_strata = {k: sorted(required_discordant_strata(k).difference(v))
                                 for k, v in discordant.items()}
    _require(not any(missing_discordant_strata.values()), "Missing supported discordant stratum")
    unsupported_eval_discordant_strata = {k: sorted(DISCORDANT_ALL.difference(v)) for k, v in discordant.items()}
    schedule = dict(order_sha256=order, total_presentations=sum(map(len, batches)),
                    check_presentations=sum(table.values()), total_supervised_actor_tokens=tokens)
    return dict(original, protocol=ROUTE_C_C3P2D_PROTOCOL,
                implementation_files_sha256=current_p2d_implementation_files_sha256(),
                datasets={name: p2._summary(bank) for name, bank in banks.items()},
                source_p2_eval_dataset_sha256s={k: source[k]["dataset_sha256"]
                                               for k in FROZEN_P2_EVAL_DATASET_SHA256S},
                source_p2_eval_prompt_sha256s=_prompt_hashes(source),
                source_p2c_schedule_order_sha256=original["schedule_order_sha256"],
                preflight=preflight, fast_max_new_tokens=preflight["fast_max_new_tokens"],
                max_check_plus_verb_tokens=preflight["max_check_plus_verb_tokens"],
                max_action_tokens=preflight["max_action_tokens"], digit_token_ids=digits, span_audit=span_audit,
                counts_scope_Tbit_Qbit=dict(table), unsupported_copy_cells=["T01", "T11"],
                always_q0_copy_rate=sum(n for key, n in table.items() if key[-1] == "0") / sum(table.values()),
                discordant_selection_counts=discordant,
                missing_discordant_strata=missing_discordant_strata,
                unsupported_eval_discordant_strata=unsupported_eval_discordant_strata,
                schedule_summary=schedule, schedule_order_sha256=order, origin_indices_sha256=origins,
                pairing_audit=_pairing_audit(batches), total_supervised_actor_tokens=tokens)


def c3p2d_dataset_path(directory, name):
    _require(name in DATASET_SIZES, "Unknown C3-P2d dataset")
    return Path(directory) / f"xpsr96_route_c_c3p2d_{name}.json"


def certify_route_c_c3p2d_cpu(model, *, out_path=None, datasets_dir=None, require_frozen_p2_digests=True):
    """Replay both source epochs and certify seven separately versioned extended banks."""
    frozen = require_frozen_p2_digests
    _require(type(frozen) is bool, "Expected a boolean custody policy")
    paths, certificates = {}, set()
    if datasets_dir is not None:
        paths = {name: c3p2d_dataset_path(datasets_dir, name) for name in DATASET_SIZES}
        certificates.add(Path(datasets_dir) / ROUTE_C_C3P2D_CPU_CERTIFICATE_NAME)
    if out_path is not None:
        certificates.add(Path(out_path))
    for path in (*paths.values(), *certificates):
        _check_path(path)
    for path in certificates:
        _require(path.resolve() not in {p.resolve() for p in paths.values()}
                 and (not path.name.startswith("xpsr96_") or path.name == ROUTE_C_C3P2D_CPU_CERTIFICATE_NAME),
                 "Cannot overwrite another protocol's certificate or bank")

    implementation = current_p2d_implementation_files_sha256()
    release = p2c._published_p2() if frozen else None
    tokenizer = load_xpsr_tokenizer(Path(model).expanduser()) if isinstance(model, (str, Path)) else model
    with TemporaryDirectory() as directory:
        baseline = p2.certify_route_c_c3p2_cpu(tokenizer, datasets_dir=directory)
        _require(not frozen or baseline == release, "Rebuilt C3-P2 differs from the frozen certificate")
        source = p2.load_c3p2_datasets(directory, baseline)
    eval_digests = {k: source[k]["dataset_sha256"] for k in FROZEN_P2_EVAL_DATASET_SHA256S}
    _require(not frozen or eval_digests == FROZEN_P2_EVAL_DATASET_SHA256S, "Changed C3-P2 reference banks")
    prompts = _prompt_hashes(source)
    rows = source.pop("train_epoch0")["rows"]
    del source["train_epoch1"]
    plan = p2c.build_c3p2c_plan(rows)
    balance = p2c.audit_c3p2c_plan(plan)
    transitions = p2c.audit_semantic_binding_intervention(rows)
    worlds = p2.generate_c3p2_train_worlds()
    peer = audit_peer_relabel_invariance(rows, worlds)
    epochs, replay = p2c._build_epochs(rows, plan, worlds)
    _require(replay == p2c._expected_replay() and transitions == p2c._TRANSITIONS and peer == _PEER_AUDIT,
             "Incomplete replay or binding intervention")
    for name, epoch in zip(_EPOCHS, epochs, strict=True):
        source[name] = p2c._training_manifest(name, epoch, worlds, tokenizer)
    banks = {name: _upgrade_bank(bank, tokenizer) for name, bank in source.items()}
    del source, epochs
    certificate = _bank_evidence(banks, baseline, frozen)
    _require(certificate["plan_balance"] == balance and certificate["source_p2_eval_prompt_sha256s"] == prompts
             and certificate["source_p2_eval_dataset_sha256s"] == eval_digests,
             "Changed source plan or evaluation prompts")
    _require(certificate["implementation_files_sha256"] == implementation
             == current_p2d_implementation_files_sha256(), "Implementation changed during qualification")
    certificate.update(replay_audit=replay, semantic_binding_intervention=transitions,
                       peer_relabel_invariance=peer)
    for name, path in paths.items():
        with training.atomic_file(path) as tmp:
            tmp.write_text(neural_data._json(banks[name]) + "\n", encoding="utf-8")
    for path in certificates:
        training.write_json(path, certificate)
    return certificate


def _read_bank(directory, name, certificate, populations):
    path = c3p2d_dataset_path(directory, name)
    _check_path(path)
    _require(path.is_file(), "Missing C3-P2d bank")
    bank = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    _require(isinstance(bank, dict), "Expected a dataset object")
    digest = bank.pop("dataset_sha256")
    _require(neural_data._digest(bank) == digest, "C3-P2d dataset digest mismatch")
    bank["dataset_sha256"] = digest
    if name.startswith("train"):
        split, prefix, source = p2.b1b.SPLIT, f"train-b1b-{TRAIN_SEED}-", "train"
    else:
        split, prefix, source = VAL_SPLIT, f"train-c3p1-val-{VAL_SEED}-", "standard_val_cubes"
    _require(bank["protocol"] == ROUTE_C_C3P2D_PROTOCOL and bank["arm"] == "hegel" and bank["name"] == name
             and bank["split"] == split and p2._summary(bank) == certificate["datasets"][name]
             and bank["world_specs_sha256"] == populations[source]["world_specs_sha256"]
             and len(bank["rows"]) == bank["row_count"] == DATASET_SIZES[name]
             and all(r["split"] == split and r["world_id"].startswith(prefix) and r["domain"] in DOMAINS
                     for r in bank["rows"]), "C3-P2d dataset manifest or split custody mismatch")
    return bank


def load_c3p2d_datasets(datasets_dir, certificate):
    """Authenticate source targets, public prompts, provenance and the complete paired order."""
    try:
        frozen = certificate["frozen_p2_cpu_certificate_sha256"] is not None
        _require(certificate["protocol"] == ROUTE_C_C3P2D_PROTOCOL and certificate["passed"] is True
                 and certificate["implementation_files_sha256"] == current_p2d_implementation_files_sha256()
                 and certificate["plan_sha256"] == EXPECTED_P2C_PLAN_SHA256
                 and certificate["origin_indices_sha256"] == EXPECTED_P2D_ORIGIN_INDICES_SHA256
                 and certificate["tokenizer"]["pinned"] is True
                 and set(certificate["datasets"]) == set(DATASET_SIZES)
                 and certificate["replay_audit"] == p2c._expected_replay()
                 and certificate["semantic_binding_intervention"] == p2c._TRANSITIONS
                 and certificate["peer_relabel_invariance"] == _PEER_AUDIT,
                 "Invalid C3-P2d certificate")
        if frozen:
            _require(certificate["frozen_p2_cpu_certificate_sha256"] == FROZEN_P2_CPU_CERTIFICATE_SHA256
                     and certificate["source_p2_eval_dataset_sha256s"] == FROZEN_P2_EVAL_DATASET_SHA256S,
                     "Wrong C3-P2 source digests")
        baseline = p2c._published_p2() if frozen else certificate
        custody = certificate["custody"]
        _require(custody["passed"] is True and custody["dev_openings"] == 0
                 and custody["frozen_certificate_sha256"] == p2._P1_CERT_SHA256
                 and len(custody["overlap"]) == 30 and not any(custody["overlap"].values()),
                 "Invalid C3-P2d population custody")
        populations = p2._frozen_certificate()["datasets"]
        banks = {name: _read_bank(datasets_dir, name, certificate, populations) for name in DATASET_SIZES}
        expected = _bank_evidence(banks, baseline, frozen)
        expected.update(replay_audit=p2c._expected_replay(), semantic_binding_intervention=p2c._TRANSITIONS,
                        peer_relabel_invariance=_PEER_AUDIT)
        _require(neural_data._digest(expected) == neural_data._digest(certificate),
                 "C3-P2d certificate differs from materialized evidence")
        return banks
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed C3-P2d certificate or dataset") from exc
