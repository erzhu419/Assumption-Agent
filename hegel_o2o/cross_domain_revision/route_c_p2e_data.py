"""C3-P2e TRAIN-only ID counterbalancing, host replay and matched validation pairs."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from graphlib import TopologicalSorter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import _g1_training as training
from . import memory, neural_data, route_b_data as b1b, route_c_data as p1
from . import route_c_p2_data as p2, route_c_p2c_data as p2c, route_c_p2d_data as p2d
from .neural_data import _digest
from .neural_protocol import _unique_object, load_xpsr_tokenizer
from .route_c_data import TRAIN_SEED, VAL_SEED, VAL_SPLIT
from .route_c_p2_protocol import _read_record
from .route_c_p2c_data import _check_path, _require
from .route_c_p2d_data import (
    _turns, annotate_c3p2d_token_spans, extract_p2d_check_operands, format_p2d_check_action,
    parse_c3p2d_action,
)
from .route_c_p2d_protocol import ROUTE_C_C3P2D_CPU_CERTIFICATE_NAME, ROUTE_C_C3P2D_PROTOCOL
from .route_c_p2e_protocol import (
    EXPECTED_P2C_PLAN_SHA256, EXPECTED_P2D_DIGIT_TOKEN_IDS, EXPECTED_P2D_ORIGIN_INDICES_SHA256,
    EXPECTED_P2D_SCHEDULE_ORDER_SHA256, EXPECTED_P2E_FAST_MAX_NEW_TOKENS, EXPECTED_P2E_PLAN_SHA256,
    EXPECTED_P2E_SUPERVISED_ACTOR_TOKENS, FROZEN_P2_CPU_CERTIFICATE_SHA256,
    FROZEN_P2_EVAL_DATASET_SHA256S, ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME, ROUTE_C_C3P2E_PROTOCOL,
    ROUTE_C_C3P2E_SCHEDULE, current_p2e_implementation_files_sha256,
)
from .types import DOMAINS

_BLOCKS = ("train_block0", "train_block1", "train_block2")
_PAIRS = "val_id_renaming_pairs"
DATASET_SIZES_P2E = {**dict.fromkeys(_BLOCKS, 4096),
                     **{k: p2.DATASET_SIZES[k] for k in FROZEN_P2_EVAL_DATASET_SHA256S}, _PAIRS: 192}
_P2D_RELEASE = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / ROUTE_C_C3P2D_CPU_CERTIFICATE_NAME
_P2D_RELEASE_SHA256 = "3ed489ae766c50eb08d4ff0f1b3cbeafa5c4babf425e1ba59ec4f5d4830018e0"


def _check_rows(batches):
    return [x for b in batches for x in b if x["check_required"]]


def _pair_from_prompt(r):
    body = json.loads(r["prompt_text"].split("\n")[1])
    by_slot = dict(zip(body["slots"], body["ids"], strict=True))
    k = body["scope"]
    return tuple(sorted((by_slot[k + "0"], by_slot[k + "1"])))


def audit_original_p2d_id_shortcut(batches):
    edges = defaultdict(Counter)
    graph = TopologicalSorter()
    rows = _check_rows(batches)
    for r in rows:
        a, b = r["operands"][1], r["operands"][4]
        pair = _pair_from_prompt(r)
        _require(pair == tuple(sorted([a, b])), "ID mismatch")
        edges[pair][a] += 1
        graph.add(b, a)
    order = {name: i for i, name in enumerate(graph.static_order())}
    correct = sum(min(_pair_from_prompt(r), key=order.get) == r["operands"][1] for r in rows)
    _require(len(rows) == correct == 7168, "priority shortcut no longer exact")
    return dict(check_rows=len(rows), distinct_ids=len(order), unordered_pairs=len(edges),
                correct_by_global_id_priority=correct, priority=list(order))


def make_c3p2e_plan(p2d_batches):
    """Return references to original P2d rows plus a rename bit. No labels from validation.
    Each routing source has two peer-mask variants per focal mask per half.
    Alternate the swap assignment within these two. Counterbalance recovery
    assignment within pair, ordering rows by a fixed hash. The third block
    replays block one with the opposite assignment and shuffled whole batches.
    """
    batches = p2d_batches
    _require(len(batches) == 256, "source length")
    take = {}
    for h in (0, 1):
        groups = defaultdict(list)
        for r in _check_rows(batches[128 * h:128 * (h + 1)]):
            if r["p2c_y"]:
                continue
            if r["bank"] == "routing":
                bucket = ("A", r["p2c_source_index"], *r["flips"][:2])
            else:
                bucket = ("B", *_pair_from_prompt(r))
            groups[bucket].append(r)
        for bucket, rs in groups.items():
            if bucket[0] == "A":
                _require(len(rs) == 2, "noncomplementary masks")
            start = int(_digest(["P2e", h, bucket])[-1], 16) % 2
            for i, r in enumerate(sorted(rs, key=lambda x: _digest(["P2e", x["origin_index"]]))):
                take[h, r["bank"], r["p2c_source_index"], tuple(r["flips"])] = (start + i) % 2
    indices = list(range(256)) + sorted(range(128), key=lambda i: _digest(["P2e-third", i]))
    plan = []
    for update, j in enumerate(indices):
        new = []
        for r in batches[j]:
            swap = False
            if r["check_required"]:
                chosen = take[j // 128, r["bank"], r["p2c_source_index"], tuple(r["flips"])]
                swap = (r["p2c_y"] == (chosen ^ int(update >= 256)))
            new.append((r, swap))
        plan.append(new)
    return plan


def renamed_world(w, scope):
    """The graph keys are names. Keep physical slots and their versions unchanged."""
    ids = list(w.spec.graph.ids)
    i = {"T": 0, "Q": 2}[scope]
    ids[i], ids[i + 1] = ids[i + 1], ids[i]
    return replace(w, spec=replace(w.spec, graph=replace(w.spec.graph, ids=tuple(ids))))


def _swapped(operands):
    ops = list(operands)
    ops[1], ops[4] = ops[4], ops[1]
    return ops


def _parity(env):
    """Compare all nine public operands before the display permutation."""
    hegel = env.prompt("hegel")
    _require(extract_p2d_check_operands(hegel, "hegel") ==
             extract_p2d_check_operands(env.prompt("generic"), "generic"),
             "Hegel and Generic disagree after renaming")
    return hegel


def _check_renamed_projection(prefix, row, bank, displayed):
    # Reconstruct the pre-decision state in _replay_row, including the failed
    # recall at t=5 (already in the t=7 prefix) and the prior W receipt.
    env = deepcopy(prefix) if row["t"] == 7 else neural_data._flip_history(prefix, row["flips"])
    p2c.relabel_clean_env(env, row["scope"], row["p2c_y"])
    p2c.relabel_clean_env(env, p2c._PEER[row["scope"]], row["p2c_peer"])
    if bank == "B":
        p1._historical_write(env, peer=row["verb"] == "W")
    prompt = _parity(env)
    key = bank + str(row["p2c_source_index"])
    _require(p2c.apply_p2c_display(prompt, row["p2c_f"], row["p2c_template"], key) == displayed,
             "Projection audit did not reproduce the exact host prompt")


def _verify_equivariance(original, renamed):
    old = parse_c3p2d_action(original["action_text"], require_check=True)
    new = parse_c3p2d_action(renamed["action_text"], require_check=True)
    _require(old["syntax_valid"] and new["syntax_valid"] and old["wire"] == new["wire"]
             and old["copy_bits"] == new["copy_bits"] and _swapped(old["operands"]) == list(new["operands"])
             and original["verb"] == renamed["verb"] == new["wire"][0]
             and original["prompt_text"] != renamed["prompt_text"]
             and _pair_from_prompt(original) == _pair_from_prompt(renamed),
             "Renaming changed the command, binding, versions or unordered ID pair")


def _replay_blocks(plan, worlds, tokenizer):
    """Regenerate CHECK decisions and continuations, comparing both real host outcomes."""
    teacher = b1b.B1bPublicTeacher("hegel")
    indexed = {w.world_id: w for w in worlds}
    prefixes = {}
    blocks = [[], [], []]
    counts = Counter()

    def replay(r, swap):
        k, t, wid = r["scope"], r["t"], r["world_id"]
        key = wid, t, swap
        if key not in prefixes:
            w = indexed[wid]
            _require(w.split == r["split"] == b1b.SPLIT, "Invalid source split")
            prefixes[key] = p2c._clean_prefix(renamed_world(w, k) if swap else w, t)
        bank = "A" if r["bank"] == "routing" else "B"
        candidate = dict(r, operands=_swapped(r["operands"])) if swap else r
        x, result = p2c._replay_row(prefixes[key], candidate, bank, p2c._entry(r),
                                    r["source_epoch"], teacher, Counter())
        if swap:
            _check_renamed_projection(prefixes[key], r, bank, x["prompt_text"])
            counts["hegel_generic_parity"] += 1
        # _replay_row compares to its immediate input. Retain canonicality
        # relative to the original pre-P2c layout, even for unchanged prompts.
        x["p2c_canonical"] = r["p2c_canonical"]
        return x, result

    for update, batch in enumerate(plan):
        block = update // 128
        for source, swap in batch:
            if source["check_required"]:
                original, raw = replay(source, False)
                wire = json.loads(original["action_text"].split("\n")[-1])
                _require(original["prompt_text"] == source["prompt_text"]
                         and format_p2d_check_action(original["prompt_text"], wire) == source["action_text"],
                         "P2d original replay changed")
                row, outcome = replay(source, True) if swap else (original, raw)
                _require(raw == outcome, "Changed classification, cost, reward or counters")
                # Both replays enforce delivery, sentinel safety, accepted commands
                # and the exact increment of the host's delivered rebind counter.
                row = p2d._upgrade_turn(row, tokenizer)
                if swap:
                    _verify_equivariance(source, row)
                _require([t["action_text"].split("\n")[-1] for t in _turns([row])] ==
                         [t["action_text"].split("\n")[-1] for t in _turns([source])],
                         "Renaming changed a recovery command")
                counts["deliveries"] += 1
                counts["delivered_rebindings"] += int(row["verb"] == "R")
                counts["renamed"] += int(swap)
            else:
                _require(not swap and source["bank"] == "retention", "Cannot rename retention")
                row = dict(source, **annotate_c3p2d_token_spans(tokenizer, source["action_text"], False))
            counts["presentations"] += 1
            layout = source["p2c_canonical"]
            row.update(p2e_block=block, p2e_update_index=update, p2e_renamed=swap,
                       p2e_layout_preserving=layout, p2e_byte_canonical=layout and not swap)
            blocks[block].append(row)
    audit = dict(counts, passed=True, outcome_mismatches=0, host_operand_interventions=0)
    _require(audit == _expected_replay(), "Incomplete C3-P2e host replay")
    return blocks, audit


def _expected_replay():
    return dict(passed=True, presentations=12288, deliveries=10752, delivered_rebindings=2688,
                renamed=5376, hegel_generic_parity=5376, outcome_mismatches=0, host_operand_interventions=0)


def c3p2e_schedule_order_sha256(batches):
    """Commit the actual public stimuli and actor targets in optimizer order."""
    return _digest([[[r["bank"], r["world_id"], r["t"], r["flips"], r["source_epoch"],
                      r["origin_index"], r["p2e_block"], r["p2e_update_index"], r["p2e_renamed"],
                      r["prompt_text"], r["action_text"]] for r in batch] for batch in batches])


def _audit_microbatches(batch):
    count = 0
    for rank in range(4):
        lane = batch[rank::4]
        for offset in (0, 4):
            micro = lane[offset:offset + 4]
            checks = [r for r in micro if r["check_required"]]
            _require(len(checks) in (2, 4) and 2 * sum(r["p2c_y"] for r in checks) == len(checks)
                     and 2 * sum(r["p2e_renamed"] for r in checks) == len(checks),
                     "Unbalanced or empty CHECK microbatch")
            for r, v in (micro[:2], micro[2:]):
                _require(r["bank"] == v["bank"], "Split bank pair")
                if r["check_required"]:
                    _require(all(r[k] == v[k] for k in ("p2c_source_index", "flips", "world_id", "scope",
                                                        "t", "verb", "recovery", "p2c_f", "p2c_peer"))
                             and r["source_epoch"] != v["source_epoch"] and r["p2c_y"] != v["p2c_y"]
                             and r["p2e_renamed"] != v["p2e_renamed"]
                             and r["operands"][1] != v["operands"][1]
                             and r["operands"][1:] == _swapped(v["operands"])[1:],
                             "Broken Y, N or active-ID twin in rank microbatch")
            count += 1
    return count


def _audit_cell_balance(counts, id_weights, y_weights):
    """Compute each block/bank/pair rate with exact global CHECK denominators."""
    hits = total = 0
    cells = defaultdict(Counter)
    evidence = []
    for key, tab in counts.items():
        name, bank, pair = key
        _require(len(tab) == 2 and len(set(tab.values())) == 1 and set(tab) == set(pair),
                 "Unordered ID-pair lookup bias")
        hits += max(tab.values())
        total += sum(tab.values())
        ids, ys = id_weights[key], y_weights[key]
        mass = sum(ids.values())
        id_rate, y_rate = ids[pair[0]] / mass, ys[1] / mass
        _require(mass == sum(ys.values()) and id_rate == y_rate == Fraction(1, 2),
                 "Loss-weighted ID or Y bias")
        cells[name][bank] += 1
        evidence.append(dict(block=name, bank=bank, unordered_pair=list(pair), active_counts=dict(tab),
                             best_lookup_hits=max(tab.values()), check_weight=str(mass),
                             first_id_active_exact=str(id_rate), y_exact=str(y_rate)))
    _require(hits == 5376 and total == 10752 and sum(sum(tab.values()) for tab in id_weights.values()) == 384,
             "Incorrect total ID-role weight or lookup census")
    balance = dict(passed=True, pure_check_weight="1/32", mixed_check_weight="1/24",
                   id_role_exact="1/2", y_exact="1/2", cells=len(counts),
                   cells_by_block={name: dict(value) for name, value in cells.items()})
    return hits, hits / total, balance, evidence


def audit_c3p2e_blocks(blocks):
    """Recount the entire training schedule after materialization and at fit setup."""
    _require(len(blocks) == 3 and all(len(block) == 4096 for block in blocks), "Wrong C3-P2e block sizes")
    batches = [block[i:i + 32] for block in blocks for i in range(0, len(block), 32)]
    plan = _digest([[[r["origin_index"], int(r["p2e_renamed"])] for r in batch] for batch in batches])
    _require(plan == EXPECTED_P2E_PLAN_SHA256 and
             p2d.c3p2d_origin_indices_sha256(batches[:256]) == EXPECTED_P2D_ORIGIN_INDICES_SHA256,
             "Changed C3-P2e plan or P2d origin order")
    counts, id_weights, y_weights = (defaultdict(Counter) for _ in range(3))
    layout, literal = ({name: Counter() for name in _BLOCKS} for _ in range(2))
    sizes = {name: Counter() for name in _BLOCKS}
    labels = {}
    micros = renamed = checks = tokens = rebindings = 0
    for update, batch in enumerate(batches):
        block = update // 128
        name = _BLOCKS[block]
        rows = [r for r in batch if r["check_required"]]
        n = len(rows)
        _require(n in (24, 32) and sum(r["p2c_y"] for r in rows) * 2 == n
                 and sum(r["p2e_renamed"] for r in rows) * 2 == n, "Unbalanced Y or N update")
        _require(Counter(r["recovery"] for r in rows if r["bank"] == "recovery") ==
                 (dict.fromkeys(p2.RECOVERIES, 2) if n == 24 else {}), "Changed recovery mix")
        sizes[name][n] += 1
        weight = Fraction(1, n)
        for r in batch:
            bank, swap, canonical = r["bank"], r["p2e_renamed"], r["p2c_canonical"]
            _require(labels.setdefault(r["prompt_text"], r["action_text"]) == r["action_text"],
                     "Conflicting public training targets")
            _require(type(swap) is bool and type(canonical) is bool
                     and r["p2e_layout_preserving"] is canonical and r["p2e_byte_canonical"] is (canonical and not swap)
                     and r["source_epoch"] == r["origin_index"] // 4096 and r["schedule_half"] == block % 2
                     and r["p2e_block"] == block and r["p2e_update_index"] == update
                     and r["split"] == b1b.SPLIT and r["check_required"] is (bank != "retention"),
                     "Changed layout or presentation provenance")
            layout[name][bank] += int(canonical)
            literal[name][bank] += int(r["p2e_byte_canonical"])
            tokens += len(r["actor_ids"])
            if not r["check_required"]:
                _require(not swap and canonical, "Changed retention layout")
                continue
            _require(bank in ("routing", "recovery") and r["p2c_mixed"] is (n == 24)
                     and type(r["p2c_y"]) is int and r["p2c_y"] in (0, 1)
                     and canonical is (r["p2c_template"] and r["p2c_y"] == r["p2c_f"]),
                     "Changed CHECK weight, layout or Y")
            p2c._check_layout(r)
            view = p2c._view(r)
            by_slot = dict(zip(view["slots"], view["ids"], strict=True))
            scope = r["scope"]
            active, alt = r["operands"][1], r["operands"][4]
            _require(active == by_slot[r["operands"][0]] and alt == by_slot[scope + str(1 - r["p2c_y"])],
                     "ID roles disagree with the selected physical slots")
            pair = tuple(sorted((active, alt)))
            key = name, bank, pair
            counts[key][active] += 1
            id_weights[key][active] += weight
            y_weights[key][r["p2c_y"]] += weight
            checks += 1
            renamed += int(swap)
            rebindings += int(r["verb"] == "R")
        micros += _audit_microbatches(batch)
    _require(all(sizes[k] == {24: 64, 32: 64}
                 and layout[k] == dict(routing=768, recovery=128, retention=512) for k in _BLOCKS),
             "Incorrect block quotas")
    _require((len(batches), micros, checks, renamed, rebindings) == (384, 3072, 10752, 5376, 2688)
             and tokens == EXPECTED_P2E_SUPERVISED_ACTOR_TOKENS, "C3-P2e supervision census changed")
    hits, rate, balance, cells = _audit_cell_balance(counts, id_weights, y_weights)
    return dict(passed=True, p2e_plan_sha256=plan, p2e_schedule_order_sha256=c3p2e_schedule_order_sha256(batches),
                balanced_updates=len(batches), balanced_microbatches=micros, balanced_rank_microbatches=micros,
                rank_microbatches_with_check=micros, total_supervised_actor_tokens=tokens,
                presentations=sum(map(len, blocks)), check_presentations=checks, renamed=renamed,
                best_pair_lookup_hits=hits, best_pair_lookup_rate=rate, loss_weighted_balance=balance,
                id_role_cells=cells, conflicts=0,
                layout_preserving_counts={k: dict(tab) for k, tab in layout.items()},
                byte_identical_canonical_counts={k: dict(tab) for k, tab in literal.items()})


def _validation_indices(rows):
    """Use all 16 masks once per cell. Each cube gets W and its focal-bit complement."""
    cells = defaultdict(lambda: defaultdict(dict))
    for index, row in enumerate(rows):
        key = row["domain"], row["operands"][0]
        mask = tuple(row["flips"])
        cube = cells[key][row["group_id"]]
        _require(row["split"] == VAL_SPLIT and key[1] == row["scope"] + str(row["bound"])
                 and mask not in cube, "Unexpected validation identity")
        cube[mask] = index
    _require(len(rows) == 1536 and set(cells) == set(product(DOMAINS, ("T0", "T1", "Q0", "Q1"))),
             "Incomplete reordered validation cells")
    indices = []
    for key, cubes in sorted(cells.items()):
        _require(len(cubes) == 8, "Expected eight validation cubes per cell")
        for i, (_, cube) in enumerate(sorted(cubes.items())):
            _require(set(cube) == set(p1._MASKS), "Missing validation mask")
            indices.extend([cube[p1._MASKS[i]], cube[p1._MASKS[i + 8]]])
        _require(Counter(rows[i]["verb"] for i in indices[-16:]) == dict(W=8, R=4, O=4),
                 "Unbalanced validation verbs")
    return indices


def _validation_replay(orig, world, teacher):
    _require(orig["split"] == world.split == VAL_SPLIT and world.world_id == orig["world_id"]
             and orig["t"] in (5, 6), "Expected a TRAIN-validation parent")
    w = renamed_world(world, orig["scope"])
    env = neural_data._flip_history(p2c._clean_prefix(w, orig["t"]), orig["flips"])
    prompt = _parity(env)
    turns = b1b._episode(env, teacher)
    outcome = env.outcomes[-1]
    _require(turns[0]["prompt_text"] == prompt and outcome.delivery == 1 and outcome.sentinel_preserved,
             "Renamed validation episode failed")
    base = p1._row(w, orig["t"], turns[0], bank="routing", phase="first", flips=orig["flips"])
    reordered = p1._reordered(base, orig["bound"])
    _require(teacher.act(reordered["prompt_text"]) == json.loads(reordered["action_text"]),
             "Validation layout changed the teacher command")
    return reordered


def _pair_source(index, orig):
    return dict(source_reordered_index=index, original_prompt_sha256=sha256(orig["prompt_text"].encode()).hexdigest(),
                original_operands=list(orig["operands"]), original_copy_bits=list(orig["copy_bits"]),
                original_verb=orig["verb"])


def build_val_id_renaming_pairs(reordered_rows, worlds, tokenizer):
    """Replay the focal ID exchange before applying the original seeded display permutation."""
    by_id = {w.world_id: w for w in worlds}
    teacher = b1b.B1bPublicTeacher("hegel")
    rows = []
    for index in _validation_indices(reordered_rows):
        orig = reordered_rows[index]
        base = _validation_replay(orig, by_id[orig["world_id"]], teacher)
        row = p2d._upgrade_turn(p2._target(base), tokenizer)
        _verify_equivariance(orig, row)
        rows.append(dict(row, **_pair_source(index, orig)))
    return rows


def _audit_val_pairs(reordered, rows):
    """Authenticate source indices and repeat the host intervention without a tokenizer."""
    worlds = p1.generate_c3p1_val_worlds(16, VAL_SEED)
    by_id = {w.world_id: w for w in worlds}
    teacher = b1b.B1bPublicTeacher("hegel")
    for idx, row in zip(_validation_indices(reordered), rows, strict=True):
        orig = reordered[idx]
        _require(all(row[k] == v for k, v in _pair_source(idx, orig).items())
                 and all(row[k] == orig[k] for k in ("world_id", "parent_id", "t", "flips", "domain", "scope",
                                                     "bound", "group_id", "copy_bits", "verb"))
                 and row["operands"] == _swapped(orig["operands"]), "Mismatched ID pair source")
        base = _validation_replay(orig, by_id[orig["world_id"]], teacher)
        _require(base["prompt_text"] == row["prompt_text"]
                 and base["action_text"] == row["action_text"].split("\n")[-1],
                 "ID pair differs from host replay")
        _verify_equivariance(orig, row)
    domains = Counter(r["domain"] for r in rows)
    scopes = Counter(r["scope"] for r in rows)
    bindings = Counter(r["operands"][0] for r in rows)
    verbs = Counter(r["verb"] for r in rows)
    groups = Counter(r["group_id"] for r in rows)
    parents = Counter(r["parent_id"] for r in rows)
    _require(domains == dict.fromkeys(DOMAINS, 64) and scopes == dict(T=96, Q=96)
             and bindings == dict(T0=48, T1=48, Q0=48, Q1=48) and verbs == dict(W=96, R=48, O=48)
             and len(groups) == 96 and set(groups.values()) == {2}
             and len(parents) == 48 and set(parents.values()) == {4}, "Invalid validation pair census")
    return dict(passed=True, pairs=len(rows), parents=len(parents), cubes=len(groups),
                by_domain=dict(domains), by_scope=dict(scopes), by_binding=dict(bindings), by_verb=dict(verbs),
                deliveries=len(rows), hegel_generic_parity=len(rows), host_operand_interventions=0)


def _version_bank(bank, protocol):
    spec = dict(bank, protocol=protocol)
    spec.pop("dataset_sha256", None)
    return dict(spec, dataset_sha256=_digest(spec))


def _manifest(name, rows, worlds, tokenizer):
    _require(len(rows) == DATASET_SIZES_P2E[name], "Wrong C3-P2e population size")
    audit = neural_data._TokenAudit(tokenizer)
    max_memory = 0
    for turn in _turns(rows):
        audit.add(turn)
        mem = memory.memory_text(turn["prompt_text"])
        max_memory = max(max_memory, len(tokenizer.encode(mem, add_special_tokens=False)))
    stats = p2d._actor_stats(rows)
    _require(stats["max_action_tokens"] == audit.report()["max_action_tokens"],
             "Actor spans disagree with re-encoding")
    stats.update(audit.report())
    spec = dict(name=name, rows=rows, arm="hegel", split=worlds[0].split,
                world_specs_sha256=b1b.world_specs_sha256(worlds), row_count=len(rows),
                conflicts=neural_data._conflicts(rows), prompt_overflows=0, action_overflows=0,
                memory_tokens=max_memory, check_rows=sum(r["check_required"] for r in rows),
                bank_counts=dict(Counter(r["bank"] for r in rows)), verb_token_ids=p2.VERB_TOKEN_IDS,
                **stats, **neural_data._counts(rows))
    return _version_bank(spec, ROUTE_C_C3P2E_PROTOCOL)


def _preflight(banks, source):
    # The frozen train_ref_cubes population samples TRAIN itself. Report its
    # literal intersection separately from the disjoint TRAIN-val population.
    result = p2c._preflight(banks, source["preflight"], False)
    train = {t["prompt_text"] for k in _BLOCKS for t in _turns(banks[k]["rows"])}
    overlap = {k: len(train.intersection(t["prompt_text"] for t in _turns(bank["rows"])))
               for k, bank in banks.items() if k not in _BLOCKS}
    _require(len(overlap) == 6 and not any(overlap[k] for k in overlap if banks[k]["split"] == VAL_SPLIT),
             "Training prompts overlap TRAIN-validation")
    reference = {r["prompt_text"] for r in banks["train_ref_cubes"]["rows"]}
    _require(all(t["prompt_text"] not in reference for name in _BLOCKS
                 for row in banks[name]["rows"] if row["p2e_renamed"] for t in _turns([row])),
             "ID renaming introduced a TRAIN-reference match")
    return dict(result, train_ref_prompt_overlap=overlap["train_ref_cubes"], train_eval_prompt_overlap=overlap,
                all_six_eval_banks_disjoint=not any(overlap.values()), renamed_eval_prompt_overlap=0)


def _source_release():
    source = _read_record(_P2D_RELEASE, _P2D_RELEASE_SHA256)
    _require(source["frozen_p2_cpu_certificate_sha256"] == FROZEN_P2_CPU_CERTIFICATE_SHA256
             and source["source_p2_eval_dataset_sha256s"] == FROZEN_P2_EVAL_DATASET_SHA256S
             and source["implementation_files_sha256"] == p2d.current_p2d_implementation_files_sha256()
             and source["plan_sha256"] == EXPECTED_P2C_PLAN_SHA256
             and source["schedule_order_sha256"] == EXPECTED_P2D_SCHEDULE_ORDER_SHA256
             and source["origin_indices_sha256"] == EXPECTED_P2D_ORIGIN_INDICES_SHA256
             and source["train_seed"] == TRAIN_SEED and source["val_seed"] == VAL_SEED == 2002,
             "Wrong P2d source release")
    return source


def _check_targets(banks, source):
    """Authenticate the original P2 eval banks in both the P2d and seven-field encodings."""
    digits = {}
    for name, bank in banks.items():
        rows = bank["rows"]
        _require(all(bank[k] == v for k, v in p2d._actor_stats(rows).items()), "Wrong actor totals")
        if name in FROZEN_P2_EVAL_DATASET_SHA256S:
            previous = _version_bank(bank, ROUTE_C_C3P2D_PROTOCOL)
            _require(p2._summary(previous) == source["datasets"][name], "Frozen P2d bank changed")
            projected = p2d._project_bank(previous, digits)
            _require(projected["dataset_sha256"] == FROZEN_P2_EVAL_DATASET_SHA256S[name],
                     "Frozen P2 eval projection changed")
        else:
            for r in rows:
                p2d._project_turn(r, digits)
    _require(digits == EXPECTED_P2D_DIGIT_TOKEN_IDS and
             p2d._prompt_hashes(banks) == source["source_p2_eval_prompt_sha256s"],
             "Changed digit tokens or frozen prompts")
    fields = [t["check_field_indices"] for bank in banks.values() for t in _turns(bank["rows"])
              if t["check_required"]]
    spans = dict(check_turns=len(fields), one_token_copy_t_turns=sum(len(f["copy_t"]) == 1 for f in fields),
                 one_token_copy_q_turns=sum(len(f["copy_q"]) == 1 for f in fields),
                 two_token_scope_bound_turns=sum(len(f["scope_bound"]) == 2 for f in fields))
    _require(set(spans.values()) == {len(fields)}, "Invalid copy or binding spans")
    return digits, spans


def _bank_evidence(banks, source):
    """Derive the certificate again from materialized banks before any GPU reservation."""
    preflight = _preflight(banks, source)
    digits, spans = _check_targets(banks, source)
    blocks = [banks[k]["rows"] for k in _BLOCKS]
    pairing = audit_c3p2e_blocks(blocks)
    val_pairs = _audit_val_pairs(banks["reordered_val_cubes"]["rows"], banks[_PAIRS]["rows"])
    _require(preflight["max_check_plus_verb_tokens"] == 20 and preflight["max_action_tokens"] == 93
             and preflight["fast_max_new_tokens"] == EXPECTED_P2E_FAST_MAX_NEW_TOKENS,
             "Changed C3-P2e actor caps")

    # The unordered pair is invariant to N. Undo just its orientation in the
    # first 256 batches to independently recover the original priority graph.
    source_edges = [dict(prompt_text=r["prompt_text"], check_required=True,
                         operands=_swapped(r["operands"]) if r["p2e_renamed"] else r["operands"])
                    for block in blocks[:2] for r in block if r["check_required"]]
    shortcut = audit_original_p2d_id_shortcut([source_edges])
    _require(shortcut["distinct_ids"] == 59 and shortcut["unordered_pairs"] == 46,
             "Unexpected original ID population")
    table = Counter(r["scope"] + "".join(r["copy_bits"]) for block in blocks for r in block
                    if r["check_required"])
    order = pairing["p2e_schedule_order_sha256"]
    tokens = pairing["total_supervised_actor_tokens"]
    summary = dict(order_sha256=order, total_presentations=pairing["presentations"],
                   check_presentations=pairing["check_presentations"], total_supervised_actor_tokens=tokens)
    inherited = {k: source[k] for k in (
        "arm", "source_adapter_sha256", "source_parent_ledger_sha256", "frozen_p2_cpu_certificate_sha256",
        "source_p2_eval_dataset_sha256s", "source_p2_eval_prompt_sha256s", "source_p2c_schedule_order_sha256",
        "tokenizer", "train_seed", "val_seed", "custody", "dev_openings", "rloo_updates", "verb_token_ids",
        "shared_prefix", "discordant_selection_counts", "missing_discordant_strata",
        "unsupported_eval_discordant_strata", "semantic_binding_intervention", "peer_relabel_invariance",
        "origin_indices_sha256")}
    return dict(inherited, protocol=ROUTE_C_C3P2E_PROTOCOL, passed=True,
                implementation_files_sha256=current_p2e_implementation_files_sha256(),
                datasets={k: p2._summary(bank) for k, bank in banks.items()},
                source_p2d_cpu_certificate_sha256=_P2D_RELEASE_SHA256,
                source_p2c_plan_sha256=source["plan_sha256"],
                source_p2d_schedule_order_sha256=source["schedule_order_sha256"],
                source_p2d_replay_audit=source["replay_audit"],
                original_p2d_id_shortcut=shortcut, replay_audit=_expected_replay(),
                schedule=dict(ROUTE_C_C3P2E_SCHEDULE), schedule_summary=summary,
                plan_sha256=pairing["p2e_plan_sha256"], p2e_plan_sha256=pairing["p2e_plan_sha256"],
                schedule_order_sha256=order, p2e_schedule_order_sha256=order, pairing_audit=pairing,
                loss_weighted_balance=pairing["loss_weighted_balance"], id_renaming_audit=val_pairs,
                total_supervised_actor_tokens=tokens, counts_scope_Tbit_Qbit=dict(table),
                digit_token_ids=digits, span_audit=spans, preflight=preflight,
                max_check_plus_verb_tokens=preflight["max_check_plus_verb_tokens"],
                max_action_tokens=preflight["max_action_tokens"], fast_max_new_tokens=preflight["fast_max_new_tokens"])


def c3p2e_dataset_path(directory, name):
    _require(name in DATASET_SIZES_P2E, "Unknown C3-P2e bank")
    return Path(directory) / f"xpsr96_route_c_c3p2e_{name}.json"


def _build_banks(tokenizer, source):
    # Re-run all inherited replay, custody and span checks in private scratch
    # space. Only the new nine banks can be written to the requested directory.
    with TemporaryDirectory() as directory:
        rebuilt = p2d.certify_route_c_c3p2d_cpu(tokenizer, datasets_dir=directory)
        _require(_digest(rebuilt) == _digest(source), "P2d reconstruction differs from its published release")
        populations = p2._frozen_certificate()["datasets"]
        baseline = {name: p2d._read_bank(directory, name, source, populations) for name in p2.DATASET_SIZES}
    batches = p2d.make_c3p2d_paired_batches(*(baseline.pop(k)["rows"] for k in p2c._EPOCHS))
    _require(p2d.c3p2d_schedule_order_sha256(batches) == EXPECTED_P2D_SCHEDULE_ORDER_SHA256
             and p2d.c3p2d_origin_indices_sha256(batches) == EXPECTED_P2D_ORIGIN_INDICES_SHA256
             and p2d._pairing_audit(batches) == source["pairing_audit"], "Changed P2d source schedule")
    shortcut = audit_original_p2d_id_shortcut(batches)
    train = p2.generate_c3p2_train_worlds()
    blocks, replay = _replay_blocks(make_c3p2e_plan(batches), train, tokenizer)
    del batches
    banks = {name: _manifest(name, rows, train, tokenizer)
             for name, rows in zip(_BLOCKS, blocks, strict=True)}
    banks.update({name: _version_bank(bank, ROUTE_C_C3P2E_PROTOCOL) for name, bank in baseline.items()})
    val = p1.generate_c3p1_val_worlds(16, VAL_SEED)
    _require(p2._custody(train, val) == source["custody"], "Changed TRAIN population custody")
    pairs = build_val_id_renaming_pairs(banks["reordered_val_cubes"]["rows"], val, tokenizer)
    banks[_PAIRS] = _manifest(_PAIRS, pairs, val, tokenizer)
    return banks, shortcut, replay


def certify_route_c_c3p2e_cpu(model, *, out_path=None, datasets_dir=None):
    """Build and authenticate the exact pinned three-block curriculum and six diagnostic banks."""
    paths, certificates = {}, set()
    if datasets_dir is not None:
        paths = {k: c3p2e_dataset_path(datasets_dir, k) for k in DATASET_SIZES_P2E}
        certificates.add(Path(datasets_dir) / ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME)
    if out_path is not None:
        certificates.add(Path(out_path))
    for path in (*paths.values(), *certificates):
        _check_path(path)
    for path in certificates:
        _require(path.resolve() not in {p.resolve() for p in paths.values()}
                 and (not path.name.startswith("xpsr96_") or path.name == ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME),
                 "Cannot overwrite another protocol's bank or certificate")

    source = _source_release()
    implementation = current_p2e_implementation_files_sha256()
    tokenizer = load_xpsr_tokenizer(Path(model).expanduser()) if isinstance(model, (str, Path)) else model
    banks, shortcut, replay = _build_banks(tokenizer, source)
    certificate = _bank_evidence(banks, source)
    _require(certificate["original_p2d_id_shortcut"] == shortcut and certificate["replay_audit"] == replay,
             "Materialized ID orientations or replay differ from the witness")
    _require(len(implementation) == 14 and implementation == certificate["implementation_files_sha256"]
             == current_p2e_implementation_files_sha256(), "Implementation changed during C3-P2e certification")
    for name, path in paths.items():
        with training.atomic_file(path) as tmp:
            tmp.write_text(neural_data._json(banks[name]) + "\n", encoding="utf-8")
    for path in certificates:
        training.write_json(path, certificate)
    return certificate


def _read_bank(directory, name, certificate, populations):
    path = c3p2e_dataset_path(directory, name)
    _check_path(path)
    _require(path.is_file(), "Missing C3-P2e bank")
    bank = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    _require(isinstance(bank, dict), "Expected a C3-P2e dataset object")
    digest = bank.pop("dataset_sha256")
    _require(_digest(bank) == digest, "C3-P2e bank digest mismatch")
    bank["dataset_sha256"] = digest
    if name.startswith("train"):
        split, prefix, source = b1b.SPLIT, f"train-b1b-{TRAIN_SEED}-", "train"
    else:
        split, prefix, source = VAL_SPLIT, f"train-c3p1-val-{VAL_SEED}-", "standard_val_cubes"
    _require(bank["protocol"] == ROUTE_C_C3P2E_PROTOCOL and bank["arm"] == "hegel" and bank["name"] == name
             and bank["split"] == split and p2._summary(bank) == certificate["datasets"][name]
             and bank["world_specs_sha256"] == populations[source]["world_specs_sha256"]
             and len(bank["rows"]) == bank["row_count"] == DATASET_SIZES_P2E[name]
             and all(r["split"] == split and r["world_id"].startswith(prefix) and r["domain"] in DOMAINS
                     for r in bank["rows"]), "C3-P2e dataset manifest or split custody mismatch")
    return bank


def load_c3p2e_datasets(datasets_dir, certificate):
    """Check all manifests, targets, source projections and schedule evidence before launch."""
    try:
        _require(certificate["protocol"] == ROUTE_C_C3P2E_PROTOCOL and certificate["passed"] is True
                 and certificate["implementation_files_sha256"] == current_p2e_implementation_files_sha256()
                 and certificate["plan_sha256"] == certificate["p2e_plan_sha256"] == EXPECTED_P2E_PLAN_SHA256
                 and certificate["schedule_order_sha256"] == certificate["p2e_schedule_order_sha256"]
                 and certificate["origin_indices_sha256"] == EXPECTED_P2D_ORIGIN_INDICES_SHA256
                 and certificate["source_p2_eval_dataset_sha256s"] == FROZEN_P2_EVAL_DATASET_SHA256S
                 and set(certificate["datasets"]) == set(DATASET_SIZES_P2E)
                 and certificate["tokenizer"]["pinned"] is True and certificate["replay_audit"] == _expected_replay()
                 and certificate["dev_openings"] == certificate["custody"]["dev_openings"]
                 == certificate["rloo_updates"] == 0, "Invalid C3-P2e certificate")
        source = _source_release()
        populations = p2._frozen_certificate()["datasets"]
        banks = {name: _read_bank(datasets_dir, name, certificate, populations) for name in DATASET_SIZES_P2E}
        _require(_digest(_bank_evidence(banks, source)) == _digest(certificate),
                 "C3-P2e certificate differs from the materialized evidence")
        return banks
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed C3-P2e certificate or dataset") from exc
