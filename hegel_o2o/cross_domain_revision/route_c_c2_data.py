"""Matched C2 TRAIN and TRAIN-validation banks, host witnesses and CPU certification."""

from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache, partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import re

from .. import _g1_training as training
from . import memory, neural_data, route_b_data as b1b, route_c_data as p1
from . import route_c_p2_data as p2, route_c_p2c_data as p2c, route_c_p2d_data as p2d
from . import route_c_p2e_data as p2e
from .neural_data import _digest, _json
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, _unique_object, load_xpsr_tokenizer, parse_neural_action,
    validate_xpsr_turn_tokens, verify_xpsr_tokenizer,
)
from .neutral_env import NeutralRevisionEnv, common_prefix
from .route_c_c2_protocol import (
    C2_CELLS, C2_CELL_CONFIG, ROUTE_C_C2_CPU_CERTIFICATE_NAME, ROUTE_C_C2_PROTOCOL,
    ROUTE_C_C2_SCHEDULE, SOURCE_PARENT_LEDGER_SHA256, current_c2_implementation_files_sha256,
    estimate_c2_cpu_budget_repricing,
)
from .route_c_data import RECOVERIES, TRAIN_SEED, VAL_SEED, VAL_SPLIT
from .route_c_p2_data import VERB_TOKEN_IDS, requires_check_prefix
from .route_c_p2c_data import _check_path, _require, relabel_clean_env
from .route_c_p2d_data import (
    _turns, annotate_c3p2d_token_spans, extract_p2d_check_operands, format_p2d_check_action,
    parse_c3p2d_action,
)
from .route_c_p2e_protocol import (
    EXPECTED_P2E_PLAN_SHA256, ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME, current_p2e_implementation_files_sha256,
)
from .types import ARMS, DOMAINS, MAX_MEMORY_TOKENS, SHOCKS

C2_RETENTION_COUNTS = dict(
    paid_recall_w=96, paid_discovery_l=96, discovery_o=48, rebind_w=48, legacy_s=48,
    confounded_a=48, settle_l_s=32, settle_ow_s=32, settle_rw_s=32, settle_wr_s=32,
)
C2_D2_STRESS_UNIT_PAIRS = (("K7_0", "M7_0"), ("X9_0", "Z9_0"), ("P5_1", "Q5_1"), ("A8_1", "B8_1"))
_BLOCKS = ("train_block0", "train_block1", "train_block2")
_DIAGNOSTICS = ("train_ref_cubes", "standard_val_cubes", "reordered_val_cubes",
                "val_recovery_probes", "val_id_renaming_pairs")
_STD, _REORD, _STRESS = "val_exec_subset", "val_reordered_exec_subset", "val_paid_d2_stress"
DATASET_SIZES_C2 = dict(p2e.DATASET_SIZES_P2E, val_reordered_exec_subset=288, val_paid_d2_stress=128)
_P2E_RELEASE = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o" / ROUTE_C_C3P2E_CPU_CERTIFICATE_NAME
_P2E_RELEASE_SHA256 = "0bc6eaf1aaea1aeb9105ad1d50d4431148de5cfde33d612bdcb8b537b1853353"
_W, _L = "paid_recall_w", "paid_discovery_l"
_BITS = (0, 1)
_MASKS = tuple(product(_BITS, repeat=2))
_VECTORS = ("ids", "slots", "live", "grounded")


def permute_header_arm(header, arm, rng):
    """Keep same-scope admissions in order on ties and preserve flat OBS-before-ADM."""
    records = header.split()[2:]
    if arm == "current":
        _require(header == "M S", "Unexpected historical data in current projection")
        return header
    if arm == "hegel":
        keys = []
        for item in records:
            head, _, _, stamp, _ = item[2:-1].split(":")
            keys.append((head.split("@")[0], int(stamp[1:])))
        if len(records) == len(set(keys)):
            # Match the frozen P1/P2c record and pin draws exactly.
            rng.shuffle(records)
        else:
            # The teacher resolves equal timestamps by taking the last admission.
            groups = defaultdict(deque)
            for key, item in zip(keys, records, strict=True):
                groups[key].append(item)
            rng.shuffle(keys)
            records = [groups[key].popleft() for key in keys]
        for i, item in enumerate(records):
            head, tail = item.split("(", 1)
            pins, rest = tail.split(")", 1)
            parts = pins.split("|")
            rng.shuffle(parts)
            records[i] = head + "(" + "|".join(parts) + ")" + rest
    elif arm == "generic":
        queues = {"T": deque(), "Q": deque()}
        scopes = []
        for item in records:
            scopes.append(item[2])
            queues[item[2]].append(item)
        prior = scopes[:]
        rng.shuffle(scopes)
        # Avoid a canonical flat sequence whenever both scopes are present.
        if scopes == prior and all(queues.values()):
            scopes = scopes[1:] + scopes[:1]
        records = []
        for scope in scopes:
            event, snapshot = queues[scope].popleft().split("@")
            pairs = re.findall(r"\d+[A-Z]", snapshot)
            _require(len(pairs) == 4 and "".join(pairs) == snapshot, "Malformed flat snapshot")
            rng.shuffle(pairs)
            if "".join(pairs) == snapshot:
                pairs = pairs[1:] + pairs[:1]
            records.append(event + "@" + "".join(pairs))
    else:
        raise ValueError("Unknown C2 arm")
    return " ".join(["M", "S", *records])


def _verify_display(raw, displayed, arm):
    memory.decode_prompt(displayed)
    teacher = b1b.B1bPublicTeacher(arm)
    _require(teacher.act(displayed) == teacher.act(raw), "Public display changed teacher action")
    required = requires_check_prefix(displayed)
    _require(required == requires_check_prefix(raw), "Display changed CHECK eligibility")
    if required:
        _require(extract_p2d_check_operands(displayed, arm) == extract_p2d_check_operands(raw, arm),
                 "Display changed keyed operands")
    return displayed


def _render(header, view, order):
    _require(sorted(order) == list(range(4)), "Invalid C2 display permutation")
    for key in _VECTORS:
        view[key] = [view[key][i] for i in order]
    return header + "\n" + json.dumps(view, separators=(",", ":"))


def apply_c2_display(prompt_text, f, template, key, arm="hegel"):
    if arm == "hegel":
        displayed = p2c.apply_p2c_display(prompt_text, f, template, key)
    elif template:
        displayed = prompt_text
    else:
        header, payload = prompt_text.split("\n")
        view = json.loads(payload)
        rng = Random("P2c-view-" + key)
        scope = view["scope"]
        _require(scope in p2c._PEER and type(f) is int and f in _BITS, "Invalid focal display")
        order = list(range(4))
        while (order == list(range(4))
               or next(view["slots"][i] for i in order if view["slots"][i][0] == scope) != scope + str(f)):
            rng.shuffle(order)
        displayed = _render(permute_header_arm(header, arm, rng), view, order)
    return _verify_display(prompt_text, displayed, arm)


def _cube_order(group_id, t):
    # Consume exactly the frozen P1 header draws, even for an empty current
    # header. The clean t=5 prefix has two admissions, t=6 has three.
    rng = Random(f"{VAL_SEED}-{group_id}")
    _require(t in (5, 6), "Wrong pin-orbit time")
    records = list(range(t - 3))
    rng.shuffle(records)
    for _ in records:
        rng.shuffle([0, 1])
    order = rng.sample(range(4), 4)
    while order == list(range(4)):
        rng.shuffle(order)
    return order


def apply_c2_reordered(row, bound, arm="hegel"):
    """P1's intervention on a public wire row, followed by nuisance permutation."""
    header, payload = row["prompt_text"].split("\n")
    view = json.loads(payload)
    k = view["scope"]
    _require(bound in _BITS and k in p2c._PEER, "Invalid focal binding")
    if view["bound"][k] != bound:
        view["slots"] = [k + str(1 - int(s[1])) if s[0] == k else s for s in view["slots"]]
        view["bound"][k] = bound
    # Compare against the relabeled raw state. R's physical argument follows
    # the new binding and can legitimately differ from the original wire.
    raw = _render(header, view, list(range(4)))
    if arm == "hegel":
        result = p1._reordered(row, bound)
    else:
        rng = Random(f"{VAL_SEED}-{row['group_id']}")
        order = _cube_order(row["group_id"], view["t"])
        prompt = _render(permute_header_arm(header, arm, rng), view, order)
        command = b1b.B1bPublicTeacher(arm).act(raw)
        result = dict(row, prompt_text=prompt, bound=bound, verb=command[0], action_text=_json(command))
    _verify_display(raw, result["prompt_text"], arm)
    _require(json.loads(result["action_text"]) == b1b.B1bPublicTeacher(arm).act(raw),
             "Wrong relabeled wire")
    return result


def _ordinary_layouts(rows):
    ids = sorted({r["world_id"] for r in rows if r["mode"] == "ordinary"})
    _require(len(ids) == 24, "Missing ordinary worlds")
    assignments = list(_MASKS) * 6
    Random(f"C2-ordinary-{VAL_SEED}").shuffle(assignments)
    layouts = {}
    for wid, (t, q) in zip(ids, assignments, strict=True):
        rng = Random(f"C2-reord-ep-{wid}")
        order = list(range(4))
        while order == list(range(4)):
            rng.shuffle(order)
        layouts[wid] = dict(relab_t=t, relab_q=q, order=order, seed=wid)
    return layouts


def _orbit_layout(row, cube):
    view = p2c._view(cube)
    # Express P1's order relative to the physically relabeled host. Preserve
    # this vector order when the actor stages or commits its own new binding.
    slots = [f"T{row['b']}", f"T{1 - row['b']}", "Q0", "Q1"]
    order = [slots.index(s) for s in view["slots"]]
    return dict(relab_t=view["bound"]["T"], relab_q=view["bound"]["Q"], order=order,
                seed=row["world_id"], orbit_t=row["t"], group_id=row["group_id"],
                swapped_scope=row["scope"] if row["bound"] != cube["bound"] else None)


def c2_episode_env(world, row):
    """Initialize one ordinary trajectory or an independent pin-orbit fork."""
    _require(world.world_id == row["world_id"] and world.split == VAL_SPLIT, "Wrong C2 execution world")
    orbit = row["mode"] == "pin_orbit"
    _require(orbit or (row["mode"] == "ordinary" and row["t"] == 0), "Invalid C2 trajectory start")
    env = common_prefix(world, row["t"]) if orbit else NeutralRevisionEnv(world)
    layout = row.get("layout_spec")
    if layout is not None:
        relabel_clean_env(env, "T", layout["relab_t"])
        relabel_clean_env(env, "Q", layout["relab_q"])
    return neural_data._flip_history(env, row["flips"]) if orbit else env


def eligible_rebind(env, arm):
    """Read both clauses of initial host support before any model action."""
    if arm == "current" or env.t < 5 or env.scope == "-":
        return False
    record = env._latest(env.scope)
    if record is None:
        return False
    active = env.bound[env.scope]
    ready = env._support(record)
    return not ready[active] and ready[1 - active]


def _orbit_header(header, arm, swapped):
    # P1 relabeled the body after serializing the header. Undo only the
    # change in serialization order caused by a physical swap on the host.
    if not swapped or arm == "current":
        return header
    records = header.split()[2:]
    for i, record in enumerate(records):
        if arm == "hegel" and record.startswith("C[" + swapped + "@"):
            head, tail = record.split("(", 1)
            pins, rest = tail.split(")", 1)
            records[i] = head + "(" + "|".join(reversed(pins.split("|"))) + ")" + rest
        elif arm == "generic":
            event, versions = record.split("@")
            pins = re.findall(r"\d+[A-Z]", versions)
            j = 0 if swapped == "T" else 2
            pins[j], pins[j + 1] = pins[j + 1], pins[j]
            records[i] = event + "@" + "".join(pins)
    return " ".join(["M", "S", *records])


def render_reordered_episode_prompt(env, arm, layout_spec):
    raw = env.prompt(arm)
    header, payload = raw.split("\n")
    if layout_spec.get("orbit_t") == env.t and not env.events:
        rng = Random(f"{VAL_SEED}-{layout_spec['group_id']}")
        header = _orbit_header(header, arm, layout_spec["swapped_scope"])
    else:
        rng = Random(f"C2-reord-ep-{layout_spec['seed']}-t{env.t}-n{len(env.events)}")
    displayed = _render(permute_header_arm(header, arm, rng), json.loads(payload), layout_spec["order"])
    return _verify_display(raw, displayed, arm)


def _public_target(prompt, arm):
    command = b1b.B1bPublicTeacher(arm).act(prompt)
    operands = extract_p2d_check_operands(prompt, arm) if requires_check_prefix(prompt) else None
    checked = format_p2d_check_action(prompt, command, arm) if operands is not None else None
    return command, operands, checked


class _CertificationAudit(neural_data._Preflight):
    """Share deterministic projections and token counts only within one certification."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.resolve = lru_cache(None)(_public_target)
        self.spans = lru_cache(None)(partial(annotate_c3p2d_token_spans, tokenizer))
        prompt, count = self.prompt, self.count

        @lru_cache(None)
        def lengths(text):
            # Retain lengths even when the full prefix has left the bounded token cache.
            return len(prompt(text)), count(memory.memory_text(text))

        self.lengths = lengths


def _target(turn, arm, audit, *, bare=False):
    """Encode an independently replayed wire. H-minus keeps reference fields for scoring only."""
    prompt = turn["prompt_text"]
    command, operands, checked = audit.resolve(prompt, arm)
    _require(command[0] == turn["verb"] and command == json.loads(turn["action_text"].split("\n")[-1]),
             "Target is not a deterministic public teacher command")
    fields = list(operands) if operands is not None else None
    required = fields is not None and not bare
    action = checked if required else _json(command)
    parsed = parse_c3p2d_action(action, require_check=required)
    _require(parsed["syntax_valid"] and parsed["wire"] == command
             and (not required or list(parsed["full_operands"]) == fields), "Invalid target round-trip")
    if arm == "current" and fields:
        _require(fields[4] == fields[7] == "?", "Current projection leaked historical evidence")
    result = dict(turn, action_text=action, operands=fields[2:] if fields else None,
                  copy_bits=fields[:2] if fields else None, full_operands=fields)
    result.update(deepcopy(audit.spans(action, required)))
    if "continuation" in turn:
        result["continuation"] = [_target(t, arm, audit, bare=bare) for t in turn["continuation"]]
    return result


def _outer_rank(cmd):
    return int(cmd[2][1]["SortByKey"][1]["F"][0].split("_")[-1])


def train_groups(worlds):
    """Tier-W's twelve steady-world strata. Factors determine sampling only."""
    groups = defaultdict(list)
    for w in worlds:
        if w.shock != "steady":
            continue
        theta = w.spec.parameters[0]
        factor = {"D1": int(theta >= 96), "D2": int(theta), "D3": int(theta > 0)}[w.domain]
        groups[w.domain, w.spec.b, factor].append(w)
    _require(len(groups) == 12 and all(len(g) == 16 for g in groups.values()), "TRAIN strata")
    return {k: sorted(v, key=lambda w: int(w.parent_id.rsplit("-", 1)[1])) for k, v in groups.items()}


def candidates(groups, block):
    """Rotate each paid parent across distinct phase/time roles."""
    for (domain, b, factor), group in sorted(groups.items()):
        for role, (phase, t) in enumerate(((_W, 5), (_W, 6), (_L, 1), (_L, 2))):
            for layout in range(4):
                w = group[4 * layout + (role + block + layout + b + factor) % 4]
                peer = (layout + block + b + 2 * factor + t) % 4
                flips = (1, 1, peer // 2, peer % 2) if phase == _W else ()
                yield w, phase, t, flips


def _other_candidates(worlds, block):
    # Stride 16 gives each phase disjoint parent ranges across three blocks.
    # Crossing a 64-parent boundary rotates shock as well.
    members = {(w.parent_id, w.shock): w for w in worlds}
    for j, domain in enumerate(DOMAINS):
        parents = sorted(w.parent_id for w in worlds if w.domain == domain and w.shock == "steady")
        rng = Random(f"c2-ret-other-{TRAIN_SEED}-{domain}")
        rng.shuffle(parents)
        cursor = 16 * block
        for i, (phase, total) in enumerate(C2_RETENTION_COUNTS.items()):
            if phase in (_W, _L):
                continue
            n = total // 3 + int((i + j + block) % 3 < total % 3)
            for k in range(n):
                shock = SHOCKS[(cursor // 2 + cursor // 64 + block) % 4]
                w = members[parents[cursor % 64], shock]
                cursor += 1
                flips = ()
                if phase == "legacy_s":
                    t = (0, 3, 4)[(k + block) % 3]
                elif phase in ("discovery_o", "confounded_a", "settle_l_s"):
                    t = 1 + k % 2
                else:
                    t = 5 + k % 2
                    flips = (1, int(phase == "settle_ow_s"), *_MASKS[(k // 2 + block) % 4])
                yield w, phase, t, flips


def _retention_plan(worlds, block):
    entries = [*candidates(train_groups(worlds), block), *_other_candidates(worlds, block)]
    Random(f"c2-ret-slots-{TRAIN_SEED}-{block}").shuffle(entries)
    _require(len(entries) == 512, "Wrong C2 retention count")
    return entries


def _retention_row(entry, slot, arm, audit):
    w, phase, t, flips = entry
    env = p2.retention_env(w, t, flips, phase)
    turns = b1b._episode(deepcopy(env), b1b.B1bPublicTeacher(arm))
    verb = turns[0]["verb"]
    if arm == "current" and phase in ("rebind_w", "settle_rw_s", "settle_wr_s"):
        _require([turn["verb"] for turn in turns] == ["O", "W", "S"], "Incorrect current refresh")
    else:
        _require(verb == phase[-1].upper(), "Wrong retention transition")
    if phase in (_W, _L):
        _require(len(turns) == 2 and turns[1]["verb"] == "S", "Paid command did not deliver directly")
    row = p1._row(w, t, turns[0], bank="retention", phase=phase, flips=flips)
    _require(not requires_check_prefix(row["prompt_text"]), "Unexpected retention CHECK")
    # Origin refers to the replaced P2e slot, not to a source retention parent.
    for key in ("origin_index", "source_epoch", "schedule_half", "p2e_update_index", "p2e_block",
                "p2e_renamed", "p2c_canonical", "p2e_layout_preserving", "p2e_byte_canonical"):
        row[key] = slot[key]
    if phase in (_W, _L) and w.domain == "D2":
        row.update(outer_rank=_outer_rank(json.loads(row["action_text"])), peer_mask=list(flips[2:]))
    return _target(row, arm, audit)


def _audit_retention(blocks):
    seen, rotating, totals, proof = set(), set(), Counter(), []
    for index, block in enumerate(blocks):
        rows = [r for r in block if r["bank"] == "retention"]
        phases = Counter(r["phase"] for r in rows)
        paid = [r for r in rows if r["phase"] in (_W, _L)]
        parents = {r["parent_id"] for r in paid}
        _require(phases == C2_RETENTION_COUNTS and len(parents) == len(paid) == 192, "Retention imbalance")
        counts = Counter((r["phase"], r["domain"]) for r in rows)
        totals.update(counts)
        for i, (phase, total) in enumerate(C2_RETENTION_COUNTS.items()):
            for j, domain in enumerate(DOMAINS):
                n = total // 3 + int((i + j + index) % 3 < total % 3)
                _require(counts[phase, domain] == n, "Incorrect retention domain balance")
        factorial = Counter()
        for row in rows:
            key = row["parent_id"], row["phase"]
            if row["phase"] not in (_W, _L):
                _require(key not in rotating, "Repeated nonpaid phase parent")
                rotating.add(key)
                continue
            key = (*key, row["t"])
            _require(key not in seen, "Repeated paid parent/phase/time")
            seen.add(key)
            if row["domain"] == "D2":
                rank = _outer_rank(json.loads(row["action_text"]))
                _require(rank == row["outer_rank"] and row["peer_mask"] == row["flips"][2:], "D2 metadata")
                factorial[row["t"], rank, row["b"], tuple(row["peer_mask"])] += 1
        expected = {(t, rank, b, peer): 1 for t, rank, b, peer in product((5, 6), _BITS, _BITS, _MASKS)}
        expected.update({(t, rank, b, ()): 4 for t, rank, b in product((1, 2), _BITS, _BITS)})
        _require(factorial == expected, "D2 paid factorial changed")
        proof.append(dict(block=index, phase_counts=dict(phases), paid_distinct_parents=len(parents),
                          by_phase_domain={k: {d: counts[k, d] for d in DOMAINS} for k in phases},
                          d2_factorial_passed=True, d2_paid_recall_w=32, d2_paid_discovery_l=32))
    _require(len(seen) == 576 and all(totals[p, d] == n for p, n in C2_RETENTION_COUNTS.items()
                                     for d in DOMAINS), "Unbalanced cross-block retention")
    return dict(passed=True, blocks=proof, paid_parent_phase_t_repeats=0, paid_deliveries=len(seen),
                nonpaid_parent_phase_repeats=0)


def _stress_population(train, val):
    units = {u for pair in C2_D2_STRESS_UNIT_PAIRS for u in pair}
    known = {u for w in (*train, *val) if w.domain == "D2" for u in w.spec.units}
    _require(len(units) == 8 and units.isdisjoint(known)
             and all(re.fullmatch(r"[A-Z]\d_[01]", u) for u in units), "D2 lexical custody failed")
    parents = sorted((w for w in val if w.domain == "D2" and w.shock == "steady"),
                     key=lambda w: w.parent_id)
    _require(len(parents) == 16 and all(w.split == VAL_SPLIT for w in parents), "Wrong D2 validation set")
    return parents


def _recall_lexicals(t, b):
    # Both ranks see the same pair at every time, binding and peer mask.
    j = b ^ (t - 5)
    return j, 2 + j


def _stress_plan(parents):
    for phase, times in ((_W, (5, 6)), (_L, (1, 2))):
        for t, rank, b in product(times, _BITS, _BITS):
            group = [w for w in parents if w.spec.b == b and w.spec.parameter(w.spec.episodes[t].scope) == rank]
            _require(len(group) == 4, "Wrong D2 rank/binding stratum")
            if phase == _W:
                # Both lexical variants cross all four masks on the same parent.
                for peer, lex in product(_MASKS, _recall_lexicals(t, b)):
                    yield group[times.index(t)], phase, t, rank, lex, (1, 1, *peer)
            else:
                start = 2 * times.index(t)
                for w, lex in product(group[start:start + 2], range(4)):
                    yield w, phase, t, rank, lex, ()


def c2_stress_env(world, row):
    units = tuple(row["stress_units"])
    _require(world.split == VAL_SPLIT and world.domain == "D2" and world.world_id == row["world_id"]
             and units == C2_D2_STRESS_UNIT_PAIRS[row["lexical_pair_id"]]
             and row["phase"] in (_W, _L), "Wrong D2 stress intervention")
    stress = replace(world, spec=replace(world.spec, units=units))
    return p2.retention_env(stress, row["t"], row["flips"], row["phase"])


def _stress_rows(parents, arm, audit):
    teacher = b1b.B1bPublicTeacher(arm)
    for w, phase, t, rank, lex, flips in _stress_plan(parents):
        metadata = dict(phase=phase, t=t, world_id=w.world_id, flips=list(flips),
                        stress_group_id=f"{w.parent_id}-{phase}-t{t}", lexical_pair_id=lex,
                        stress_units=list(C2_D2_STRESS_UNIT_PAIRS[lex]), outer_rank=rank, peer_mask=list(flips[2:]))
        env = c2_stress_env(w, metadata)
        prompt = env.prompt(arm)
        cmd = teacher.act(prompt)
        wire = _json(cmd)
        _require(not requires_check_prefix(prompt) and parse_neural_action(wire) == cmd
                 and cmd[0] == phase[-1].upper() and _outer_rank(cmd) == rank
                 and b1b._canonical(wire, "D2", env.world.spec.units, rank), "Wrong D2 stress program")
        _require(env.step(cmd).accepted and teacher.act(env.prompt(arm)) == ["S"]
                 and env.step(["S"]).episode.delivery == 1, "D2 stress delivery failed")
        turn = dict(prompt_text=prompt, action_text=wire, verb=cmd[0])
        row = p1._row(w, t, turn, bank="stress", phase=phase, flips=flips)
        yield _target(dict(row, **metadata), arm, audit)


def _audit_stress(rows):
    programs, lexical, recall, discovery = {}, Counter(), Counter(), defaultdict(set)
    for row in rows:
        phase, t, rank, b = (row[k] for k in ("phase", "t", "outer_rank", "b"))
        peer, lex = tuple(row["peer_mask"]), row["lexical_pair_id"]
        key = phase, t, rank
        wire = row["action_text"]
        _require(programs.setdefault(key, wire) == wire and _outer_rank(json.loads(wire)) == rank
                 and not row["check_required"] and row["split"] == VAL_SPLIT
                 and tuple(row["stress_units"]) == C2_D2_STRESS_UNIT_PAIRS[lex], "D2 target drift")
        lexical[phase, lex] += 1
        if phase == _W:
            recall[t, rank, b, peer, lex] += 1
        else:
            discovery[t, rank, b, lex].add(row["parent_id"])
    _require(all(recall[t, 0, b, peer, lex] == recall[t, 1, b, peer, lex]
                 for t, b, peer, lex in product((5, 6), _BITS, _MASKS, range(4))),
             "D2 recall lexical distribution depends on target rank")
    _require(len(rows) == 128 and len(programs) == 8
             and lexical == dict.fromkeys(product((_W, _L), range(4)), 16)
             and recall == {(t, r, b, peer, lex): 1
                            for t, r, b, peer in product((5, 6), _BITS, _BITS, _MASKS)
                            for lex in _recall_lexicals(t, b)}
             and set(discovery) == set(product((1, 2), _BITS, _BITS, range(4)))
             and all(len(ids) == 2 for ids in discovery.values()), "D2 stress factorial changed")
    return dict(deliveries=len(rows), integrity_errors=0, d2_factorial_passed=True, distinct_targets=len(programs),
                by_phase={_W: 64, _L: 64}, lexical_variants=4, peer_masks=4, unit_overlap=0)


def _project_training(source, train, arm, audit):
    indexed = {w.world_id: w for w in train}
    teacher = b1b.B1bPublicTeacher(arm)

    @lru_cache(None)
    def prefix(wid, t, swap, scope):
        w = indexed[wid]
        return p2c._clean_prefix(p2e.renamed_world(w, scope) if swap else w, t)

    def project(r):
        k, t = r["scope"], r["t"]
        base = prefix(r["world_id"], t, r["p2e_renamed"], k)
        env = deepcopy(base) if t == 7 else neural_data._flip_history(base, r["flips"])
        relabel_clean_env(env, k, r["p2c_y"])
        relabel_clean_env(env, p2c._PEER[k], r["p2c_peer"])
        recovery = r["bank"] == "recovery"
        if recovery:
            receipt = p1._historical_write(env, peer=r["verb"] == "W")
            _require(receipt.accepted == (r["verb"] in ("R", "S")), "Wrong recovery prefix")
        key = ("B" if recovery else "A") + str(r["p2c_source_index"])
        args = r["p2c_f"], r["p2c_template"], key
        if arm == "generic":
            _require(apply_c2_display(env.prompt("hegel"), *args) == r["prompt_text"],
                     "C2 did not reproduce P2e training display")
        turns = b1b._episode(env, teacher)
        if not recovery:
            turns = turns[:1]
        for turn in turns:
            turn["prompt_text"] = apply_c2_display(turn["prompt_text"], *args, arm)
        row = dict(r, **turns[0])
        if recovery:
            row["continuation"] = turns[1:]
        return _target(row, arm, audit)

    blocks = {}
    for i, name in enumerate(_BLOCKS):
        entries = iter(_retention_plan(train, i))
        rows = []
        for source_row in source[name]["rows"]:
            if source_row["bank"] == "retention":
                row = _retention_row(next(entries), source_row, arm, audit)
            else:
                row = source_row if arm == "hegel" else project(source_row)
            rows.append(row)
        _require(next(entries, None) is None, "Unused retention rows")
        blocks[name] = rows
    return blocks


def _diagnostic_rows(source, train, val, arm, audit):
    worlds = {w.world_id: w for w in (*train, *val)}
    teacher = b1b.B1bPublicTeacher(arm)
    banks = {}

    @lru_cache(None)
    def prefix(wid, t, rename, scope):
        w = worlds[wid]
        return common_prefix(p2e.renamed_world(w, scope) if rename else w, t)

    for name in _DIAGNOSTICS:
        if arm == "hegel" and name not in ("reordered_val_cubes", "val_id_renaming_pairs"):
            banks[name] = source[name]["rows"]
            continue
        rows = []
        for r in source[name]["rows"]:
            rename = name == "val_id_renaming_pairs"
            if name == "val_recovery_probes":
                env = p2.recovery_env(worlds[r["world_id"]], r["t"], r["flips"], r["recovery"])
                turns = b1b._episode(env, teacher)
                row = dict(r, **turns[0], continuation=turns[1:])
            else:
                base = prefix(r["world_id"], r["t"], rename, r["scope"])
                env = neural_data._flip_history(base, r["flips"])
                if rename or name == "reordered_val_cubes":
                    # Execute the remapped R command on a host with the same physical binding.
                    prompt = env.prompt(arm)
                    wire = teacher.act(prompt)
                    raw = dict(r, prompt_text=prompt, verb=wire[0], action_text=_json(wire))
                    row = apply_c2_reordered(raw, r["bound"], arm)
                    relabel_clean_env(env, r["scope"], r["bound"])
                    _verify_display(env.prompt(arm), row["prompt_text"], arm)
                    _require(b1b._episode(env, teacher)[0]["action_text"] == row["action_text"],
                             "Host and reordered diagnostic wire differ")
                else:
                    row = dict(r, **b1b._episode(env, teacher)[0])
            if rename:
                index = r["source_reordered_index"]
                orig = banks["reordered_val_cubes"][index]
                row.update(p2e._pair_source(index, orig))
            result = _target(row, arm, audit)
            if arm == "hegel":
                _require(result["prompt_text"] == r["prompt_text"] and result["action_text"] == r["action_text"],
                         "Reordered Hegel probe differs from the frozen P2e release")
            if rename:
                _require(result["operands"] == p2e._swapped(orig["operands"])
                         and result["copy_bits"] == orig["copy_bits"]
                         and result["verb"] == orig["verb"], "Renaming changed the public decision")
            rows.append(result)
        banks[name] = rows
    return banks


def _episode_turns(env, arm, layout):
    teacher = b1b.B1bPublicTeacher(arm)
    if layout is None:
        return b1b._episode(env, teacher)
    turns = []
    for _ in range(8):
        prompt = render_reordered_episode_prompt(env, arm, layout)
        command = teacher.act(prompt)
        turns.append(dict(prompt_text=prompt, verb=command[0], action_text=_json(command)))
        result = env.step(command)
        _require(result.accepted, "Rejected reordered teacher command")
        if result.episode is not None:
            _require(result.episode.delivery == 1 and result.episode.sentinel_preserved,
                     "Reordered teacher delivery failed")
            return turns
    raise ValueError("Unclosed reordered episode")


def _key(r):
    return r["world_id"], r["t"], tuple(r["flips"])


def _execution_rows(standard, worlds, cubes, arm, audit, *, reordered):
    indexed = {w.world_id: w for w in worlds}
    targets = {_key(r): r for r in cubes}
    layouts = _ordinary_layouts(standard)
    env = None
    for original in standard:
        row = dict(original)
        orbit = row["mode"] == "pin_orbit"
        if orbit:
            cube = targets[_key(row)]
        if reordered:
            row["layout_spec"] = _orbit_layout(original, cube) if orbit else layouts[row["world_id"]]
            if orbit:
                row["bound"] = cube["bound"]
        if orbit or row["t"] == 0:
            env = c2_episode_env(indexed[row["world_id"]], row)
        _require(env.t == row["t"] and env.world.world_id == row["world_id"], "Broken ordinary trajectory")
        row["eligible_rebind_opportunity"] = eligible_rebind(env, arm)
        turns = _episode_turns(env, arm, row.get("layout_spec"))
        if orbit:
            _require(turns[0]["prompt_text"] == cube["prompt_text"]
                     and turns[0]["action_text"] == cube["action_text"].split("\n")[-1],
                     "First execution turn differs from matched diagnostic")
        row.update(turns[0], continuation=turns[1:])
        yield _target(row, arm, audit)


def _audit_execution(rows, cubes, arm, *, reordered):
    targets = {_key(r): r for r in cubes}
    layouts = _ordinary_layouts(rows)
    modes = Counter()
    eligible = matches = 0
    for row in rows:
        modes[row["mode"]] += 1
        turns = [row, *row["continuation"]]
        _require(turns[-1]["verb"] == "S" and type(row["eligible_rebind_opportunity"]) is bool
                 and row["eligible_rebind_opportunity"] == (row["verb"] == "R"),
                 "Unsettled or incorrectly classified reference episode")
        eligible += row["eligible_rebind_opportunity"]
        if row["mode"] == "pin_orbit":
            cube = targets[_key(row)]
            _require(row["prompt_text"] == cube["prompt_text"] and row["action_text"] == cube["action_text"],
                     "Missing diagnostic-execution parity")
            matches += 1
            original = dict(row, bound=row["b"] if row["scope"] == "T" else 0)
            expected = _orbit_layout(original, cube)
        else:
            expected = layouts[row["world_id"]]
        _require(row.get("layout_spec") == (expected if reordered else None), "Changed execution layout")
    _require(modes == dict(ordinary=192, pin_orbit=96) and matches == 96
             and eligible == (0 if arm == "current" else 30), "Wrong execution population or opportunities")
    return dict(deliveries=len(rows), integrity_errors=0, orbit_first_turn_matches=matches,
                eligible_rebind_opportunities=eligible, delivered_rebind_reuse=eligible,
                ordinary_episodes=192, pin_orbit_episodes=96)


def _arm_rows(source, train, val, stress, arm, audit):
    rows = _project_training(source, train, arm, audit)
    rows.update(_diagnostic_rows(source, train, val, arm, audit))
    for name, cube in ((_STD, "standard_val_cubes"), (_REORD, "reordered_val_cubes")):
        rows[name] = list(_execution_rows(source[_STD]["rows"], val, rows[cube], arm, audit,
                                          reordered=name == _REORD))
    rows[_STRESS] = list(_stress_rows(stress, arm, audit))
    return rows


def _bare_rows(hegel, audit):
    return {name: [_target(row, "hegel", audit, bare=True) for row in bank["rows"]]
            for name, bank in hegel.items()}


def audit_c2_blocks(blocks, cell):
    """Check semantic routing slots independently of whether a CHECK is emitted."""
    _require(cell in C2_CELLS and list(map(len, blocks)) == [4096] * 3, "Wrong C2 curriculum")
    batches = [block[i:i + 32] for block in blocks for i in range(0, 4096, 32)]
    plan = _digest([[[r["origin_index"], int(r["p2e_renamed"])] for r in batch] for batch in batches])
    _require(plan == EXPECTED_P2E_PLAN_SHA256, "Frozen P2e plan changed")
    counts, ids, ys = (defaultdict(Counter) for _ in range(3))
    micros = total = tokens = 0
    sizes = Counter()
    enabled = C2_CELL_CONFIG[cell]["check_enabled"]
    labels = {}
    for update, batch in enumerate(batches):
        block = update // 128
        # Reuse the P2e twin audit on semantic CHECK positions in every cell.
        semantic = [dict(r, check_required=r["bank"] != "retention") for r in batch]
        active = [r for r in semantic if r["check_required"]]
        n = len(active)
        sizes[block, n] += 1
        _require(n in (24, 32) and sum(r["p2c_y"] for r in active) * 2 == n
                 and sum(r["p2e_renamed"] for r in active) * 2 == n
                 and Counter(r["recovery"] for r in active if r["bank"] == "recovery")
                 == (dict.fromkeys(RECOVERIES, 2) if n == 24 else {}), "C2 update imbalance")
        micros += p2e._audit_microbatches(semantic)
        total += n
        for r in batch:
            _require(r["p2e_update_index"] == update and r["p2e_block"] == block
                     and r["source_epoch"] == r["origin_index"] // 4096 and r["schedule_half"] == block % 2
                     and r["check_required"] is (enabled and r["bank"] != "retention")
                     and r["split"] == b1b.SPLIT, "C2 slot provenance mismatch")
            tokens += len(r["actor_ids"])
            _require(labels.setdefault(r["prompt_text"], r["action_text"]) == r["action_text"],
                     "Conflicting public training actions")
            if r["bank"] == "retention":
                _require(not r["p2e_renamed"], "Renamed retention slot")
                continue
            p2c._check_layout(r)
            pair = p2e._pair_from_prompt(r)
            a, b = r["operands"][1], r["operands"][4]
            _require(pair == tuple(sorted((a, b))) and r["p2c_mixed"] is (n == 24),
                     "Incorrect unordered pair or update weight")
            key = _BLOCKS[block], r["bank"], pair
            counts[key][a] += 1
            ids[key][a] += Fraction(1, n)
            ys[key][r["p2c_y"]] += Fraction(1, n)
    hits, rate, balance, _ = p2e._audit_cell_balance(counts, ids, ys)
    _require(micros == 3072 and total == 10752 and rate == 0.5
             and sizes == dict.fromkeys(product(range(3), (24, 32)), 64), "C2 pairing census changed")
    order = p2e.c3p2e_schedule_order_sha256(batches)
    return dict(passed=True, p2e_plan_sha256=plan, schedule_order_sha256=order, balanced_updates=len(batches),
                balanced_microbatches=micros, balanced_rank_microbatches=micros,
                check_presentations=total if enabled else 0, semantic_check_presentations=total,
                total_supervised_actor_tokens=tokens, presentations=12288, best_pair_lookup_hits=hits,
                best_pair_lookup_rate=rate, loss_weighted_balance=balance, conflicts=0)


def _bounds(audit, val):
    bounds = [memory.reachable_token_bounds(w, audit.count) for w in val]
    evidence = {}
    for arm in ARMS:
        maximum = max(b["memory"][arm] for b in bounds)
        reachable = max(b["prompt"][arm] for b in bounds) + audit.overhead
        reserved = reachable + MAX_NEW_TOKENS
        _require(len(bounds) == 192 and maximum <= MAX_MEMORY_TOKENS and reserved <= MAX_MODEL_WINDOW,
                 "C2 reachable memory or model window overflow")
        evidence[arm] = dict(passed=True, bounded_val_worlds=len(bounds), max_memory=maximum,
                             max_reachable_memory_tokens=maximum, max_reachable_tokens=reachable,
                             max_reserved=reserved, max_reserved_tokens=reserved, memory_overflows=0,
                             prompt_overflows=0, action_overflows=0)
    return evidence


class _Population:
    """Compute the frozen population hashes once per split, across all its banks."""

    def __init__(self, worlds):
        self.by_id = {w.world_id: w for w in worlds}
        self.split = worlds[0].split
        self.world_specs_sha256 = b1b.world_specs_sha256(worlds)
        self.world_ids_sha256 = _digest([w.world_id for w in worlds])


def _manifest(name, rows, cell, population, audit=None):
    """Count actor and prefill tokens separately for first turns and complete trajectories."""
    arm = C2_CELL_CONFIG[cell]["arm"]
    _require(len(rows) == DATASET_SIZES_C2[name], "Wrong C2 bank size")
    turns = list(_turns(rows))
    if audit is not None:
        for turn in turns:
            turn["prompt_tokens"], turn["memory_tokens"] = audit.lengths(turn["prompt_text"])
            actor = audit.action(turn["action_text"])
            validate_xpsr_turn_tokens(range(turn["prompt_tokens"]), actor)
            _require(tuple(turn["actor_ids"]) == tuple(actor), "C2 actor span mismatch")
    maxima = dict(max_prompt_tokens=max(t["prompt_tokens"] for t in turns),
                  max_action_tokens=max(len(t["actor_ids"]) for t in turns),
                  max_total_tokens=max(t["prompt_tokens"] + len(t["actor_ids"]) for t in turns),
                  max_check_plus_verb_tokens=max((t["decision_token_index"] + 1 for t in turns
                                                  if t["check_required"]), default=0),
                  memory_tokens=max(t["memory_tokens"] for t in turns))
    _require(not neural_data._conflicts(turns) and maxima["max_action_tokens"] <= MAX_NEW_TOKENS
             and maxima["memory_tokens"] <= MAX_MEMORY_TOKENS
             and maxima["max_prompt_tokens"] + MAX_NEW_TOKENS <= MAX_MODEL_WINDOW,
             "Conflicting target or C2 token overflow")
    spec = dict(protocol=ROUTE_C_C2_PROTOCOL, cell=cell, arm=arm, name=name, rows=rows, row_count=len(rows),
                split=population.split, world_specs_sha256=population.world_specs_sha256,
                world_ids_sha256=population.world_ids_sha256,
                prompts_sha256=_digest([t["prompt_text"] for t in turns]), conflicts=0,
                prompt_overflows=0, action_overflows=0, memory_overflows=0, verb_token_ids=VERB_TOKEN_IDS,
                check_rows=sum(r["check_required"] for r in rows), bank_counts=dict(Counter(r["bank"] for r in rows)),
                actor_token_totals=sum(len(r["actor_ids"]) for r in rows),
                prompt_token_totals=sum(r["prompt_tokens"] for r in rows),
                trajectory_turns=len(turns), trajectory_actor_tokens=sum(len(t["actor_ids"]) for t in turns),
                trajectory_prompt_tokens=sum(t["prompt_tokens"] for t in turns),
                **maxima, **neural_data._counts(rows))
    return dict(spec, dataset_sha256=_digest(spec))


def _validate_targets(banks, cell, resolve=_public_target):
    config = C2_CELL_CONFIG[cell]
    arm = config["arm"]
    for bank in banks.values():
        for turn in _turns(bank["rows"]):
            prompt = turn["prompt_text"]
            decision = turn["decision_token_index"]
            ids = turn["actor_ids"]
            command, reference, checked = resolve(prompt, arm)
            check = config["check_enabled"] and checked is not None
            operands = list(reference) if reference is not None else None
            wire = checked if check else _json(command)
            _require(turn["check_required"] is check and turn["action_text"] == wire
                     and turn["verb"] == command[0] and turn["full_operands"] == operands
                     and turn["copy_bits"] == (operands[:2] if operands else None)
                     and turn["operands"] == (operands[2:] if operands else None),
                     "Unfaithful public target or CHECK operands")
            _require(0 < decision == turn["d_i"] < len(ids) - 1
                     and ids[decision - 1:decision + 1] == [1183, VERB_TOKEN_IDS[turn["verb"]]]
                     and turn["check_prefix_indices"] == list(range(decision - 1))
                     and turn["wire_indices"] == [i for i in range(decision - 1, len(ids)) if i != decision],
                     "Corrupt actor token boundaries")
            fields = turn["check_field_indices"]
            if check:
                spans = [i for indices in fields.values() for i in indices]
                _require(set(fields) == set(p2d.P2D_CHECK_FIELDS)
                         and [len(fields[k]) for k in ("copy_t", "copy_q", "scope_bound")] == [1, 1, 2]
                         and sorted(spans + turn["wrapper_indices"]) == turn["check_prefix_indices"],
                         "Corrupt CHECK span partition")
            else:
                _require(decision == 1 and not fields and not turn["wrapper_indices"], "Unexpected CHECK")
            if arm == "current":
                _require(memory.memory_text(prompt) == "M S" and
                         (not operands or operands[4] == operands[7] == "?"), "Current history leakage")


def _statistics(banks):
    stats = dict(train_actor_tokens=sum(banks[k]["actor_token_totals"] for k in _BLOCKS),
                 train_prompt_tokens=sum(banks[k]["prompt_token_totals"] for k in _BLOCKS),
                 diag_actor_tokens=sum(r["decision_token_index"] + 1 for k in _DIAGNOSTICS
                                       for r in banks[k]["rows"]),
                 diag_prompt_tokens=sum(banks[k]["prompt_token_totals"] for k in _DIAGNOSTICS))
    stats["train_mean_prompt_tokens"] = stats["train_prompt_tokens"] / 12288
    for field, name in (("standard_exec", _STD), ("reordered_exec", _REORD),
                        ("paid_d2_stress", _STRESS), ("recovery", "val_recovery_probes")):
        stats[field + "_teacher_tokens"] = banks[name]["trajectory_actor_tokens"]
        stats[field + "_prompt_tokens"] = banks[name]["trajectory_prompt_tokens"]
        stats[field + "_turns"] = banks[name]["trajectory_turns"]
    return stats


def _anchor_stats(source, hegel, audit):
    # The frozen and replacement curricula differ only in retention slots.
    replaced = sum(r["prompt_tokens"] for k in _BLOCKS for r in hegel[k]["rows"] if r["bank"] == "retention")
    original = sum(audit.lengths(r["prompt_text"])[0] for k in _BLOCKS for r in source[k]["rows"]
                   if r["bank"] == "retention")
    stats = _statistics(hegel)
    return dict(p2e_train_prompt_tokens=stats["train_prompt_tokens"] - replaced + original,
                p2e_diag_actor_tokens=stats["diag_actor_tokens"], p2e_diag_prompt_tokens=stats["diag_prompt_tokens"],
                p2e_exec_288ep_teacher_tokens=stats["standard_exec_teacher_tokens"],
                p2e_exec_288ep_prompt_tokens=stats["standard_exec_prompt_tokens"],
                p2e_exec_288ep_turns=stats["standard_exec_turns"])


def _cell_evidence(banks, cell, bounds, anchor, *, resolve=_public_target):
    config = C2_CELL_CONFIG[cell]
    arm = config["arm"]
    _validate_targets(banks, cell, resolve)
    blocks = [banks[name]["rows"] for name in _BLOCKS]
    pairing = audit_c2_blocks(blocks, cell)
    retention = _audit_retention(blocks)
    replay = dict(standard_exec=_audit_execution(banks[_STD]["rows"], banks["standard_val_cubes"]["rows"],
                                                arm, reordered=False),
                  reordered_exec=_audit_execution(banks[_REORD]["rows"], banks["reordered_val_cubes"]["rows"],
                                                 arm, reordered=True),
                  paid_d2_stress=_audit_stress(banks[_STRESS]["rows"]))
    fast = 24 if config["check_enabled"] else 6
    preflight = p2c._preflight(banks, bounds[arm], False)
    _require(preflight["max_check_plus_verb_tokens"] <= fast - 4, "Insufficient diagnostic cap")
    preflight.update(fast_max_new_tokens=fast, memory_overflows=0, hidden_history_conflicts=0,
                     max_reserved=preflight["max_reserved_tokens"])
    tokens, order = pairing["total_supervised_actor_tokens"], pairing["schedule_order_sha256"]
    summary = dict(order_sha256=order, total_presentations=12288,
                   check_presentations=pairing["check_presentations"], total_supervised_actor_tokens=tokens)
    reordered = banks["reordered_val_cubes"]["rows"]
    pairs = banks["val_id_renaming_pairs"]["rows"]
    seen = set()
    for row in pairs:
        index = row["source_reordered_index"]
        _require(type(index) is int and 0 <= index < len(reordered) and index not in seen,
                 "Invalid ID-renaming source")
        seen.add(index)
        orig = reordered[index]
        _require(all(row[k] == v for k, v in p2e._pair_source(index, orig).items())
                 and _key(row) == _key(orig) and row["operands"] == p2e._swapped(orig["operands"])
                 and row["copy_bits"] == orig["copy_bits"] and row["verb"] == orig["verb"],
                 "Corrupt ID-renaming intervention")
    semantic_order = _digest([[r["world_id"], r["t"], r["flips"], r["bank"], r["phase"], r["origin_index"],
                               r["p2e_renamed"], r["prompt_text"], r["action_text"].split("\n")[-1]]
                              for block in blocks for r in block])
    return dict(cell=cell, **config, passed=True, dev_openings=0, rloo_updates=0,
                source_parent_ledger_sha256=SOURCE_PARENT_LEDGER_SHA256,
                schedule=dict(ROUTE_C_C2_SCHEDULE), pairing_audit=pairing, retention_audit=retention,
                teacher_replay=replay, preflight=preflight, p2e_plan_sha256=EXPECTED_P2E_PLAN_SHA256,
                schedule_order_sha256=order, semantic_order_sha256=semantic_order, schedule_summary=summary,
                total_supervised_actor_tokens=tokens,
                loss_weighted_balance=pairing["loss_weighted_balance"], fast_max_new_tokens=fast,
                max_action_tokens=preflight["max_action_tokens"],
                max_check_plus_verb_tokens=preflight["max_check_plus_verb_tokens"],
                datasets={k: p2._summary(v) for k, v in banks.items()}, token_stats=dict(_statistics(banks), **anchor))


def _match(hegel, banks, cell):
    """Match by optimizer position and host state before comparing public projections."""
    paid = checks = presentations = 0
    for name, bank in banks.items():
        for h, r in zip(hegel[name]["rows"], bank["rows"], strict=True):
            _require(_key(h) == _key(r) and all(h.get(k) == r.get(k) for k in (
                "parent_id", "bank", "phase", "recovery", "origin_index", "p2e_renamed", "p2e_update_index",
                "layout_spec", "stress_units", "lexical_pair_id", "source_reordered_index")),
                "Unmatched C2 source, intervention or presentation")
            if name in _BLOCKS:
                presentations += 1
                checks += h["check_required"]
                if h["phase"] in (_W, _L):
                    _require(h["action_text"] == r["action_text"], "Paid command disagreement")
                    paid += 1
            if cell == "C":
                if name == _STRESS:
                    _require(h["action_text"] == r["action_text"], "D2 stress command disagreement")
                if name not in (_STD, _REORD):
                    _require(h["prompt_text"].split("\n")[1] == r["prompt_text"].split("\n")[1],
                             "Current layout differs from historical layout")
                continue
            for a, b in zip(_turns([h]), _turns([r]), strict=True):
                _require(a["full_operands"] == b["full_operands"] and a["verb"] == b["verb"]
                         and a["action_text"].split("\n")[-1] == b["action_text"].split("\n")[-1]
                         and a["prompt_text"].split("\n")[1] == b["prompt_text"].split("\n")[1],
                         "Matched historical operand, command or display disagreement")
                if cell == "H_minus":
                    _require(a["prompt_text"] == b["prompt_text"] and not b["check_required"]
                             and b["decision_token_index"] == 1, "No-CHECK ablation changed its stimulus")
                    if h["bank"] == "retention":
                        _require(a == b, "No-CHECK ablation changed a retention row")
    _require((presentations, checks, paid) == (12288, 10752, 576), "Incomplete cross-cell witness")


def _matching_evidence(cells):
    tokens = {k: v["total_supervised_actor_tokens"] for k, v in cells.items()}
    _require(cells["H"]["semantic_order_sha256"] == cells["H_minus"]["semantic_order_sha256"]
             and tokens["H"] == tokens["G"] > tokens["H_minus"], "C2 matching witness changed")
    return dict(passed=True, h_minus_identical_presentations=12288, h_minus_identical_prompts=12288,
                h_minus_identical_wires=12288, hegel_generic_check_parity=10752, paid_command_parity=576,
                stress_unit_overlap=0, stress_train_prompt_overlap=0, retention_slot_matches=1536,
                hidden_history_conflicts=0,
                supervised_actor_tokens=tokens, actor_token_difference_from_h={k: n - tokens["H"]
                                                                              for k, n in tokens.items()})


def c2_dataset_path(directory, cell, name):
    _require(cell in C2_CELLS and name in DATASET_SIZES_C2, "Unknown C2 cell or dataset")
    return Path(directory) / cell / f"xpsr96_route_c_c2_{cell}_{name}.json"


def _source_release():
    _check_path(_P2E_RELEASE)
    raw = _P2E_RELEASE.read_bytes()
    _require(sha256(raw).hexdigest() == _P2E_RELEASE_SHA256, "Unrecognized P2e CPU certificate")
    release = json.loads(raw, object_pairs_hook=_unique_object)
    _require(release["passed"] is True and release["p2e_plan_sha256"] == EXPECTED_P2E_PLAN_SHA256
             and release["implementation_files_sha256"] == current_p2e_implementation_files_sha256()
             and release["source_parent_ledger_sha256"] == SOURCE_PARENT_LEDGER_SHA256
             and release["datasets"]["val_id_renaming_pairs"]["dataset_sha256"]
             == "dbb1203d782351336a719d9b899123a1e82d867a30d92ab8307e5a3347037f03"
             and release["dev_openings"] == release["rloo_updates"] == 0, "Changed P2e release")
    return release, _P2E_RELEASE_SHA256


def _certificate(release, digest, custody, bounds, evidence, selected):
    _require(set(evidence) == set(C2_CELLS) and custody == release["custody"]
             and selected and len(set(selected)) == len(selected) and set(selected) <= set(C2_CELLS)
             and set(bounds) == set(ARMS), "Incomplete C2 comparison")
    for arm, bound in bounds.items():
        _require(bound["bounded_val_worlds"] == 192 and bound["passed"] is True
                 and 0 < bound["max_memory"] == bound["max_reachable_memory_tokens"] <= MAX_MEMORY_TOKENS
                 and 0 < bound["max_reserved"] == bound["max_reachable_tokens"] + MAX_NEW_TOKENS
                 == bound["max_reserved_tokens"] <= MAX_MODEL_WINDOW
                 and bound["memory_overflows"] == bound["action_overflows"] == bound["prompt_overflows"] == 0,
                 f"Invalid reachable bounds for {arm}")
    stats = {k: v["token_stats"] for k, v in evidence.items()}
    prompts = {k: evidence["H"]["datasets"][k]["prompts_sha256"] for k in (*_DIAGNOSTICS, _STD)}
    _require(all(prompts[k] == v for k, v in release["source_p2_eval_prompt_sha256s"].items()),
             "C2 H changed an original evaluation prompt")
    for cell, record in evidence.items():
        pairing, summary = record["pairing_audit"], record["schedule_summary"]
        _require(record["cell"] == cell and all(record[k] == v for k, v in C2_CELL_CONFIG[cell].items())
                 and record["passed"] is True and record["dev_openings"] == record["rloo_updates"] == 0
                 and record["source_parent_ledger_sha256"] == SOURCE_PARENT_LEDGER_SHA256
                 and record["schedule"] == ROUTE_C_C2_SCHEDULE
                 and record["p2e_plan_sha256"] == pairing["p2e_plan_sha256"] == EXPECTED_P2E_PLAN_SHA256
                 and pairing["passed"] is True and pairing["loss_weighted_balance"]["passed"] is True
                 and pairing["schedule_order_sha256"] == record["schedule_order_sha256"] == summary["order_sha256"]
                 and pairing["presentations"] == summary["total_presentations"] == 12288
                 and pairing["check_presentations"] == summary["check_presentations"]
                 == (10752 if record["check_enabled"] else 0)
                 and pairing["total_supervised_actor_tokens"] == record["total_supervised_actor_tokens"]
                 == summary["total_supervised_actor_tokens"]
                 and set(record["datasets"]) == set(DATASET_SIZES_C2), "Inconsistent C2 cell certificate")
    spec = dict(protocol=ROUTE_C_C2_PROTOCOL, passed=True, dev_openings=0, rloo_updates=0, custody=custody,
                source_parent_ledger_sha256=SOURCE_PARENT_LEDGER_SHA256, source_p2e_cpu_certificate_sha256=digest,
                source_p2_eval_prompt_sha256s=release["source_p2_eval_prompt_sha256s"],
                source_p2e_eval_prompt_sha256s=prompts, p2e_plan_sha256=EXPECTED_P2E_PLAN_SHA256,
                plan_sha256=EXPECTED_P2E_PLAN_SHA256, schedule=dict(ROUTE_C_C2_SCHEDULE),
                implementation_files_sha256=current_c2_implementation_files_sha256(),
                train_seed=TRAIN_SEED, val_seed=VAL_SEED, tokenizer=release["tokenizer"],
                shared_prefix=[1183], verb_token_ids=VERB_TOKEN_IDS, reachable_token_bounds=bounds,
                matching_audit=_matching_evidence(evidence), cells=evidence, selected_cells=list(selected),
                budget_repricing=estimate_c2_cpu_budget_repricing(stats))
    return dict(spec, evidence_sha256=_digest(spec))


def certify_route_c_c2_cpu(model, *, out_path=None, datasets_dir=None, cells=C2_CELLS):
    """Certify the complete matched matrix once. 'cells' selects which banks to export."""
    selected = tuple(cells)
    _require(selected and len(set(selected)) == len(selected) and set(selected) <= set(C2_CELLS),
             "Expected distinct C2 export cells")
    paths, certificates = {}, set()
    if datasets_dir is not None:
        paths = {(c, k): c2_dataset_path(datasets_dir, c, k) for c in selected for k in DATASET_SIZES_C2}
        certificates.add(Path(datasets_dir) / ROUTE_C_C2_CPU_CERTIFICATE_NAME)
    if out_path is not None:
        certificates.add(Path(out_path))
    for path in (*paths.values(), *certificates):
        _check_path(path)
    for path in certificates:
        _require(path.resolve() not in {p.resolve() for p in paths.values()}
                 and (not path.name.startswith("xpsr96_") or path.name == ROUTE_C_C2_CPU_CERTIFICATE_NAME),
                 "Cannot overwrite another campaign's bank or certificate")

    implementation = current_c2_implementation_files_sha256()
    release, digest = _source_release()
    tokenizer = load_xpsr_tokenizer(Path(model).expanduser()) if isinstance(model, (str, Path)) else model
    directory = getattr(tokenizer, "name_or_path", None)
    _require(directory and verify_xpsr_tokenizer(tokenizer, directory, require_pinned=True) == release["tokenizer"],
             "C2 requires the pinned tokenizer assets")
    train = p2.generate_c3p2_train_worlds()
    val = p1.generate_c3p1_val_worlds(16, VAL_SEED)
    custody = p2._custody(train, val)
    stress = _stress_population(train, val)
    populations = {True: _Population(train), False: _Population(val)}
    audit = _CertificationAudit(tokenizer)
    bounds = _bounds(audit, val)
    # Reconstruct the old optimizer slots and all six reference banks from
    # authenticated TRAIN populations, without constructing any other split.
    previous = p2e._source_release()
    source, shortcut, replay = p2e._build_banks(tokenizer, previous)
    _require(_digest(p2e._bank_evidence(source, previous)) == _digest(release)
             and shortcut == release["original_p2d_id_shortcut"] and replay == release["replay_audit"],
             "Reconstructed P2e differs from the frozen release")
    evidence, trained, stressed = {}, set(), set()
    for cell in C2_CELLS:
        arm = C2_CELL_CONFIG[cell]["arm"]
        rows = (_bare_rows(hegel, audit) if cell == "H_minus" else
                _arm_rows(source, train, val, stress, arm, audit))
        banks = {name: _manifest(name, records, cell, populations[name.startswith("train")], audit)
                 for name, records in rows.items()}
        trained.update(sha256(r["prompt_text"].encode()).digest() for k in _BLOCKS for r in _turns(rows[k]))
        stressed.update(sha256(r["prompt_text"].encode()).digest() for r in rows[_STRESS])
        _require(trained.isdisjoint(stressed), "D2 stress overlaps a training prompt across cells")
        if cell == "H":
            hegel = banks
            _require(all(hegel[name]["prompts_sha256"] == _digest(
                [turn["prompt_text"] for turn in _turns(source[name]["rows"])])
                for name in (*_DIAGNOSTICS, _STD)), "C2 H changed a frozen P2e evaluation prompt")
            anchor = _anchor_stats(source, hegel, audit)
        else:
            _match(hegel, banks, cell)
        evidence[cell] = _cell_evidence(banks, cell, bounds, anchor, resolve=audit.resolve)
        if datasets_dir is not None and cell in selected:
            for name, bank in banks.items():
                with training.atomic_file(paths[cell, name]) as tmp:
                    tmp.write_text(_json(bank) + "\n", encoding="utf-8")
        del rows, banks
    certificate = _certificate(release, digest, custody, bounds, evidence, selected)
    _require(implementation == certificate["implementation_files_sha256"] == current_c2_implementation_files_sha256(),
             "Implementation changed during C2 certification")
    for path in certificates:
        training.write_json(path, certificate)
    return certificate


def _read_bank(directory, cell, name, population, summary):
    path = c2_dataset_path(directory, cell, name)
    _check_path(path)
    _require(path.is_file(), "Missing C2 bank")
    bank = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    rows = bank["rows"]
    # Rebuild the canonical dataset and prompt digests from the actual rows.
    # The supplied metadata and the reconstruction must both match the release.
    expected = _digest(summary)
    _require(_digest(p2._summary(bank)) == expected
             and _digest(p2._summary(_manifest(name, rows, cell, population))) == expected,
             "C2 dataset digest, population, or manifest mismatch")
    for r in rows:
        w = population.by_id[r["world_id"]]
        _require(r["domain"] == w.domain and r["split"] == w.split == population.split
                 and r["parent_id"] == w.parent_id and type(r["t"]) is int and 0 <= r["t"] < len(w.spec.episodes)
                 and r["shock"] == w.shock and r["b"] == w.spec.b and r["scope"] == w.spec.episodes[r["t"]].scope,
                 "C2 row custody mismatch")
    return bank


def load_c2_cell_datasets(datasets_dir, cell, certificate, *, banks_required=None, verify_semantics=False):
    """Authenticate requested banks. Optional replay checks targets, plus full evidence for a complete cell."""
    try:
        names = tuple(DATASET_SIZES_C2 if banks_required is None else banks_required)
        _require(names and len(set(names)) == len(names) and set(names) <= set(DATASET_SIZES_C2)
                 and type(verify_semantics) is bool, "Invalid C2 bank request")
        _require(cell in C2_CELLS and cell in certificate["selected_cells"]
                 and certificate["protocol"] == ROUTE_C_C2_PROTOCOL and certificate["passed"] is True
                 and certificate["tokenizer"]["pinned"] is True and certificate["tokenizer"]["assets_verified"] is True
                 and certificate["dev_openings"] == certificate["rloo_updates"] == 0
                 and certificate["evidence_sha256"] == _digest(
                     {k: v for k, v in certificate.items() if k != "evidence_sha256"}),
                 "Uncertified C2 cell or invalid certificate evidence")
        release, digest = _source_release()
        train = p2.generate_c3p2_train_worlds()
        val = p1.generate_c3p1_val_worlds(16, VAL_SEED)
        custody = p2._custody(train, val)
        _stress_population(train, val)
        evidence = dict(certificate["cells"])
        expected = evidence[cell]
        bounds = certificate["reachable_token_bounds"]
        _require(_digest(_certificate(release, digest, custody, bounds, evidence, certificate["selected_cells"]))
                 == _digest(certificate), "Invalid C2 CPU certificate or implementation")
        populations = {training: _Population(train if training else val)
                       for training in {name.startswith("train") for name in names}}
        banks = {name: _read_bank(datasets_dir, cell, name, populations[name.startswith("train")],
                                  expected["datasets"][name]) for name in names}
        if verify_semantics:
            if len(banks) == len(DATASET_SIZES_C2):
                anchor = {k: v for k, v in expected["token_stats"].items() if k.startswith("p2e_")}
                _require(_digest(_cell_evidence(banks, cell, bounds, anchor)) == _digest(expected),
                         "C2 materialized evidence or schedule order mismatch")
            else:
                _validate_targets(banks, cell)
        return banks
    except (AttributeError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("Malformed C2 certificate or dataset") from exc
