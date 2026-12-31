"""Matched C2c curriculum and held-out transformations of authenticated TRAIN parents."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from itertools import chain, product
import json
from pathlib import Path
from random import Random
import re

from .. import _g1_training as training
from . import check_grammar_v2 as grammar, memory, neural_data, route_b_data as b1b
from . import route_c_c2_data as c2, route_c_c2b_data as c2b, route_c_c2c_protocol as protocol
from . import route_c_p2_data as p2, route_c_p2c_data as p2c, route_c_p2d_data as p2d
from . import route_c_p2e_data as p2e
from .k352_eval_data import rename_k352_prompt
from .k352_eval_protocol import enforce_k352_token_bounds
from .neural_data import _digest, _json
from .neural_protocol import _unique_object, load_xpsr_tokenizer, verify_xpsr_tokenizer
from .neutral_env import NeutralRevisionEnv, common_prefix, run_episode
from .route_b_data import B1bPublicTeacher, SPLIT
from .route_c_c2b_data import S4_PERMS, scope_order_pattern
from .route_c_c2b_protocol import A0_SCOPE_PATTERNS, ROUTE_C_C2B_CPU_CERTIFICATE_NAME
from .route_c_data import RECOVERIES, _historical_write
from .route_c_p2c_data import _check_path, _require, relabel_clean_env
from .route_c_p2e_protocol import (
    EXPECTED_P2D_ORIGIN_INDICES_SHA256, EXPECTED_P2D_SCHEDULE_ORDER_SHA256, EXPECTED_P2E_PLAN_SHA256,
)
from .types import DOMAINS, SHOCKS

TRAIN_WORLD_SPECS_SHA256 = "0ff23d10088320cdcadb2dc310967996f54bc2a7c504c3b64c763b45b4e38fe2"
# These commitments can be verified before either tokenizer or host replay.
EXPECTED_C2C_PLAN_SHA256 = "0d9a56cf788aacf7eb7856bb97b5af9e828d2a9841fb29f435faaa123e7e46a6"
EXPECTED_C2C_AUDIT_PLAN_SHA256 = "be37dd6d85c3d46403f4371deae3717481e1da7237630daffdd7de5bfe7c9bff"
EXPECTED_C2C_HIDDEN_PLAN_SHA256 = "76e554c75619969da74dc9440ae18c205ac148dabaca472b0289b29fc5d2292e"
C2C_TRAIN_SYNTHETIC_ALIASES = (("U", "V"), ("TU_0", "TV_0"))
# P is already a native TRAIN symbol (D1, block 1, b=1, PQ).
C2C_AUDIT_SYNTHETIC_ALIASES = (("R", "W"), ("HA_0", "HB_0"), ("MX_1", "MY_1"))
_BLOCKS = c2._BLOCKS
_CANARY = "train_canary_timing"
_CANARY_COUNTS = dict(d2_twins=16, expired_t7=24, missing_peer_vs_focal=16, width_surrogate=16,
                      discovery=8, settlement=8, routing=8)
_AUDIT = ("train_audit_d2_twins", "train_audit_expired_t7", "train_audit_missing_peer_vs_focal",
          "train_audit_width_surrogate", "train_audit_regression_controls")
DATASET_SIZES_C2C = {**dict.fromkeys(_BLOCKS, 5632), _CANARY: 96,
                     **dict(zip(_AUDIT, (1152, 1152, 96, 896, 864), strict=True))}
_BITS = (0, 1)
_BINDINGS = tuple(product(_BITS, repeat=2))
_MASKS = tuple(product(_BITS, repeat=4))
_BRANCHES = ("renewed", "obs_only", "missing")
_ARMS = ("hegel", "generic")
_DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"
_FIT_SEED = "C2c-TRAIN-fit-v1"
_CANARY_SEED = "C2c-TRAIN-canary-timing-v1"
_AUDIT_SEED = "C2c-TRAIN-hidden-v1"
_SEGMENT = ("base", "base", "base", "c2c_added", "base", "base", "base", "c2c_added",
            "base", "base", "c2c_added")


class SyntheticTokenizer:
    """Offset-preserving CPU rehearsal codec. Its counts cannot qualify a GPU launch."""

    eos_token_id = 151645
    _pieces = re.compile(r'\["| ?[A-Za-z?]{1,2}|[0-9]|[^\w\s]{1,3}|.', re.DOTALL)
    _special = {'["': 1183, **p2.VERB_TOKEN_IDS}

    @classmethod
    def encode(cls, text, *, add_special_tokens=False):
        return [cls._special.get(piece, 200000 + int.from_bytes(piece.encode("ascii"), "big"))
                for piece in cls._pieces.findall(text)]

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=True):
        return dict(input_ids=self.encode(text), offset_mapping=[m.span() for m in self._pieces.finditer(text)])


def train_worlds():
    worlds = p2.generate_c3p2_train_worlds()
    _require(len(worlds) == len({w.world_id for w in worlds}) == 768
             and all(w.split == SPLIT and w.development_only is True for w in worlds)
             and b1b.world_specs_sha256(worlds) == TRAIN_WORLD_SPECS_SHA256, "Changed C2c TRAIN custody")
    # Symbol-level exclusion. Reserve entire structured namespaces without drawing other populations.
    reserved = {s for w in worlds for s in w.spec.units} | set("JZNK")
    reserved.update(chain.from_iterable(c2.C2_D2_STRESS_UNIT_PAIRS))
    aliases = list(chain.from_iterable(C2C_TRAIN_SYNTHETIC_ALIASES + C2C_AUDIT_SYNTHETIC_ALIASES))
    _require(len(set(aliases)) == len(aliases) == 10 and reserved.isdisjoint(aliases)
             and not any(s.startswith(("CL", "CM")) or re.fullmatch(r"[UV][01]|[XYLM]0_[01]", s)
                         for s in aliases), "C2c synthetic unit collision")
    return worlds


def _frozen_c2b():
    raw = (_DOCS / ROUTE_C_C2B_CPU_CERTIFICATE_NAME).read_bytes()
    _require(sha256(raw).hexdigest() == protocol.FROZEN_C2B_CERTIFICATE_SHA256, "Changed C2b release")
    return json.loads(raw, object_pairs_hook=_unique_object)


def _train_source(train, tokenizer):
    """Reconstruct the historical optimizer inputs without ever building reference banks."""
    epoch0, epoch1 = (p2._training_rows(train, i) for i in _BITS)
    # P2c deliberately derives *both* counterbalanced layouts from epoch zero.
    identity = ("world_id", "t", "bank", "phase", "flips", "verb")
    _require(len(epoch0) == len(epoch1) == 4096 and all(
        all(a[k] == b[k] for k in identity) for a, b in zip(epoch0, epoch1, strict=True)),
        "Noncomplementary P2 training epochs")
    del epoch1
    plan = p2c.build_c3p2c_plan(epoch0)
    p2c.audit_c3p2c_plan(plan)
    epochs, _ = p2c._build_epochs(epoch0, plan, train)
    for i, rows in enumerate(epochs):
        epochs[i] = [dict(p2d._upgrade_turn(r, tokenizer), source_epoch=i) for r in rows]
    batches = p2d.make_c3p2d_paired_batches(*epochs)
    _require(p2d.c3p2d_schedule_order_sha256(batches) == EXPECTED_P2D_SCHEDULE_ORDER_SHA256
             and p2d.c3p2d_origin_indices_sha256(batches) == EXPECTED_P2D_ORIGIN_INDICES_SHA256,
             "P2d TRAIN schedule changed")
    p2d._pairing_audit(batches)
    renamed = p2e.make_c3p2e_plan(batches)
    digest = _digest([[[r["origin_index"], int(n)] for r, n in batch] for batch in renamed])
    _require(digest == EXPECTED_P2E_PLAN_SHA256, "P2e TRAIN plan changed")
    blocks, _ = p2e._replay_blocks(renamed, train, tokenizer)
    return {name: dict(rows=rows) for name, rows in zip(_BLOCKS, blocks, strict=True)}


class _Audit(c2._CertificationAudit):
    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        self.spans = lru_cache(4096)(lambda text, required:
                                     grammar.annotate_check_v2_token_spans(tokenizer, text, required))

    def annotate(self, turn, arm):
        text, action = turn["prompt_text"], turn["action_text"]
        required = p2.requires_check_prefix(text)
        wire = B1bPublicTeacher(arm).act(text)
        parsed = grammar.parse_check_v2_action(action, require_check=required)
        fields = list(parsed["full_operands"]) if required and parsed["full_operands"] else None
        _require(parsed["syntax_valid"] and parsed["wire"] == wire and turn["verb"] == wire[0]
                 and grammar.format_check_v2_action(text, wire, arm) == action,
                 "Invalid public CHECK v2 supervision")
        spans = self.spans(action, required)
        _require(all(turn.get(k, v) == v for k, v in spans.items())
                 and (not required or spans["decision_token_index"] + 1 <= protocol.C2C_FAST_MAX_NEW_TOKENS),
                 "CHECK v2 mask or decision drift")
        tokens, store = self.lengths(text)
        enforce_k352_token_bounds(tokens, store)
        turn.update(spans, prompt_tokens=tokens, memory_tokens=store, full_operands=fields,
                    operands=fields[2:] if fields else None, copy_bits=fields[:2] if fields else None)


def _base_blocks(source, train, cell, layouts, audit, frozen, synthetic):
    arm = protocol.C2C_CELL_CONFIG[cell]["arm"]
    blocks = c2._project_training(source, train, arm, audit)
    for block, name in enumerate(_BLOCKS):
        rows = blocks[name]
        entries = iter(layouts[block])
        for i, slot in enumerate(rows):
            if slot["bank"] == "retention":
                row = c2b._retention_row(next(entries), slot, arm, audit)
                _require(c2._key(row) == c2._key(slot) and row["phase"] == slot["phase"]
                         and (row["phase"] not in c2b._PAID or row["action_text"] == slot["action_text"]),
                         "Changed retention slot")
                rows[i] = row
        _require(next(entries, None) is None, "Unused retention slots")
        c2b._replace_recoveries(rows, train, block, arm, audit)
        for turn in p2d._turns(rows):
            audit.annotate(turn, arm)
        manifest = frozen["datasets"][name]
        _require(_digest([t["prompt_text"] for t in p2d._turns(rows)]) == manifest["prompts_sha256"],
                 "C2b prompt digest mismatch")
        if not synthetic:
            rebuilt = c2b._manifest(name, rows, cell, c2._Population(train))
            _require(rebuilt["dataset_sha256"] == manifest["dataset_sha256"], "C2b TRAIN bytes changed")
    base = c2b.audit_c2b_blocks(list(blocks.values()), cell)
    _require(base["schedule_order_sha256"] == frozen["schedule_order_sha256"]
             and base["prior_rebind_audit"]["matched_pairs"] == 48
             and all(_digest(base[k]) == _digest(frozen[k]) for k in ("prior_rebind_audit", "retention_layout_audit")),
             "C2b layout or prior-rebind drift")
    return blocks, base


def neutralize_paid_result(prompt_text, arm):
    """Normalize just the identifying O1 result, including the redundant flat observation."""
    view = memory.decode_prompt(prompt_text)
    _require(arm in _ARMS and memory.encode_prompt(view, arm) == prompt_text
             and (view["t"], view["scope"], view["domain"]) == (1, "T", "D2")
             and not view["certificates"] and len(view["events"]) == 1
             and len(view["fact_events"]) == int(arm == "generic"), "Invalid paid D2 projection")
    result = memory.observe("D2", 0, tuple(view["units"]), 1)[-1]
    for event in view["events"] + view["fact_events"]:
        _require(event.get("arg", event.get("q")) == 1 and event.get("accepted", True), "Expected paid O1")
        event["observation"][-1] = result
    return memory.encode_prompt(view, arm)


def _twins(train):
    groups = defaultdict(list)
    for w in train:
        if w.domain == "D2" and w.shock == "steady":
            groups[replace(w.spec, parameters=())].append(w)
    pairs = list(groups.values())
    _require(len(pairs) == 32 and all(len(p) == 2 and {w.spec.parameters[0] for w in p} == {0, 1}
                                     for p in pairs), "Missing natural D2 twins")
    return pairs


def _spec(w, kind, t, order, binding, seed, *, units=None, **extra):
    return dict(world_id=w.world_id, parent_id=w.parent_id, domain=w.domain, b=w.spec.b, shock=w.shock,
                split=w.split, scope=w.spec.episodes[t].scope, t=t, kind=kind, bank=kind, phase=kind,
                units=list(units or w.spec.units), display_order=list(order), display_seed=seed,
                scope_order_pattern=scope_order_pattern(order), relab_t=binding[0], relab_q=binding[1],
                binding="%d%d" % binding, **extra)


def _d2_visible_grid(pairs, grid):
    """Balance both source-relative and decoded physical orders at t=1.

    A b=1 parent swaps T0 and T1 before display. Give each order and
    its T-swapped partner to the same b so this swap permutes each
    two-order set. Balance b inside each binding and lexical stratum.
    Only rearrange the already independently shuffled nuisance draws.
    """
    assign, used, queues = {}, Counter(), {0: [], 1: []}
    for item in grid:
        order, *rest = item
        swapped = tuple(1 - i if i < 2 else i for i in order)
        stratum = tuple(rest)
        key = (min(order, swapped), stratum)
        if key not in assign:
            assign[key] = used[stratum] % 2
            used[stratum] += 1
        queues[assign[key]].append(item)
    _require(all(n == 12 for n in used.values()) and len(set(grid)) == len(grid)
             and len(queues[0]) == len(queues[1]) == len(grid) // 2, "Broken D2 layout orbits")
    out = [queues[pairs[i % len(pairs)][0].spec.b].pop() for i in range(len(grid))]
    _require(not any(queues.values()), "Unused D2 assignment")
    return out


def _paid_groups(train, block):
    """Each group occupies two positions on a single rank, four global rows apart."""
    pairs = _twins(train)
    slots = list(product(S4_PERMS, _BINDINGS))
    rng = Random(_FIT_SEED + "-D2")
    rng.shuffle(pairs)
    rng.shuffle(slots)
    d2_slots = _d2_visible_grid(pairs, slots)
    groups = []
    for j, pair in enumerate(pairs):
        i = block * 32 + j
        order, binding = d2_slots[i]
        family, orientation = (block + j) % 3, j % 2
        units = (pair[0].spec.units, *C2C_TRAIN_SYNTHETIC_ALIASES)[family]
        seed = f"{_FIT_SEED}-D2-{i}"
        groups.append([_spec(w, "paid_l", 1, order, binding, seed, pair_id=seed, alias_family=family,
                             orientation=orientation, units=units[::-1] if orientation else units) for w in pair])
    for domain, t in product(DOMAINS, (1, 2)):
        if (domain, t) == ("D2", 1):
            continue
        # Keep t=2 nuisance assignments independent of the complementary T key.
        parents = ([w for pair in pairs for w in pair] if domain == "D2" else
                   [w for w in train if w.shock == "steady" and w.domain == domain])
        rng = Random(f"{_FIT_SEED}-{domain}-{t}")
        if domain != "D2":
            rng.shuffle(parents)
        grid = slots * 2
        rng.shuffle(grid)
        for j in range(0, 64, 2):
            group = []
            for k in (j, j + 1):
                i = block * 64 + k
                order, binding = grid[i]
                family, orientation = (block + j // 2) % 3, (j // 2) % 2
                units = (parents[k].spec.units, *C2C_TRAIN_SYNTHETIC_ALIASES)[family]
                group.append(_spec(parents[k], "paid_l", t, order, binding,
                                   f"{_FIT_SEED}-{domain}-{t}-{i}", alias_family=family,
                                   orientation=orientation, units=units[::-1] if orientation else units))
            groups.append(group)
    Random(f"{_FIT_SEED}-paid-{block}").shuffle(groups)
    _require(len(groups) == 192, "Missing paid pairs")
    return groups

def _added_plan(train, block):
    """Pack each lane as two paid rows and three complementary CHECK pairs.

    Each parent contributes all shocks, its uncommitted renewal and a missing
    admission. The missing client rotates once per block for each parent.
    """
    by_id = {(w.parent_id, w.shock): w for w in train}
    parents = []
    for b in _BITS:
        pool = [w for w in train if w.shock == "steady" and w.spec.b == b]
        Random(f"{_FIT_SEED}-parents-{b}").shuffle(pool)
        parents.extend(pool)
    groups = _paid_groups(train, block)
    # Each order and its reverse have opposite first slots for *both* scopes.
    # Use two reversal pairs per stratum per update, cycling over the twelve.
    orders = [p for p in S4_PERMS if p < p[::-1]]
    Random(_FIT_SEED + "-orders").shuffle(orders)
    rng = Random(f"{_FIT_SEED}-checks-{block}")
    for update in range(48):
        lanes = []
        shocks = list(SHOCKS)
        rng.shuffle(shocks)
        for rank in range(4):
            i = update * 4 + rank
            parent = parents[i].parent_id
            missing_t = 5 + (update + block) % 3
            lane = list(groups[i])
            for pair in range(3):
                # Rotate independent nuisance bits. Within each pair all four
                # marginals invert, including on the mixed two-CHECK microbatch.
                y0, n0, f0, peer0 = _MASKS[(update + 5 * pair + 3 * block) % 16]
                for side in _BITS:
                    j = pair * 2 + side
                    kind = "clean_t7" if j < 4 else "obs_only" if j == 4 else "missing"
                    w = by_id[parent, shocks[j] if j < 4 else "expired"]
                    t = missing_t if j == 5 else 7
                    scope = w.spec.episodes[t].scope
                    y = y0 ^ (rank % 2) ^ side
                    n = n0 ^ (rank // 2) ^ side
                    f = f0 ^ (rank % 2) ^ (rank // 2) ^ side
                    peer = peer0 ^ (rank // 2) ^ side
                    binding = (y, peer) if scope == "T" else (peer, y)
                    # The first slot for T is T{b}, and for Q it is Q0.
                    start = 0 if scope == "T" else 2
                    first = f ^ (w.spec.b if scope == "T" else 0)
                    stratum = SHOCKS.index(w.shock) if j < 4 else j
                    order = orders[(2 * update + rank // 2 + stratum + 5 * block) % 12]
                    if order.index(start + first) > order.index(start + 1 - first):
                        order = order[::-1]
                    seed = f"{_FIT_SEED}-{block}-{i}-{j}"
                    lane.append(_spec(w, kind, t, order, binding, seed, bound_y=y, N=n, f=f,
                                      peer=peer, branch="renewed" if j < 4 else kind))
            lanes.append(lane)
        yield list(chain.from_iterable(zip(*lanes, strict=True)))


def _audit_spec(w, kind, t, order, binding, key, *, family=0, orientation=0, width=2, timing=False, **extra):
    # Each intervention shares its nuisance draw across both arms and both sides.
    seed = f"{_CANARY_SEED if timing else _AUDIT_SEED}-{key}"
    units = (C2C_TRAIN_SYNTHETIC_ALIASES if timing else C2C_AUDIT_SYNTHETIC_ALIASES)[family]
    ids = Random(seed + "-ids").sample(range(10, 100) if width == 2 else range(100, 1000), 4)
    alphabet = Random(seed + "-pins").sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 4)
    return _spec(w, kind, t, order, binding, seed, pair_id=seed, alias_family=family, orientation=orientation,
                 units=units[::-1] if orientation else units, width=width, graph_ids=list(map(str, ids)),
                 alphabet=alphabet, layout="std" if tuple(order) == S4_PERMS[0] else "reord", **extra)


def _canary_plan(train):
    """Draw timing fixtures independently of all hidden transformations."""
    _require(all(w.split == SPLIT and w.development_only is True for w in train), "Foreign canary source")
    rng = Random(_CANARY_SEED)
    twins = rng.sample(_twins(train), 8)
    parents = rng.sample([w for w in train if w.shock == "expired"], 8)
    by_id = {(w.parent_id, w.shock): w for w in train}
    orders = rng.sample(S4_PERMS[1:], 8)
    rows = []

    def add(w, kind, t, i, *, order=None, binding=None, **extra):
        rows.append(_audit_spec(w, kind, t, order or orders[i], binding or _BINDINGS[i % 4],
                                f"{kind}-{i}", timing=True, family=i % 2, orientation=i // 2 % 2, **extra))

    for i, parent in enumerate(parents):
        steady = by_id[parent.parent_id, "steady"]
        for w in twins[i]:
            add(w, "d2_twins", 1, i)
        if i < 4:
            for order, branch in product((S4_PERMS[0], orders[i]), _BRANCHES):
                add(parent, "expired_t7", 7, i, order=order, branch=branch)
            for ok in (True, False):
                direction, peer = _BINDINGS[i]
                add(by_id[parent.parent_id, "failover"], "settlement", 7, i,
                    binding=(direction ^ int(ok), peer), prior_rebind_succeeded=ok, initial_t5_bound=direction)
        for branch in ("missing_focal", "missing_peer"):
            add(parent, "missing_peer_vs_focal", 7, i, branch=branch)
        add(steady, "discovery", 1, i, order=c2b._order(A0_SCOPE_PATTERNS[i % 6], *_BINDINGS[i % 4]))
        flips = _BINDINGS[i % 4] + _BINDINGS[i // 2]
        add(steady, "routing", 5 + i // 4, i, flips=list(flips), no_change=not any(flips[:2]))
        for width in (2, 3):
            add(by_id[parent.parent_id, SHOCKS[i % 4]], "width_surrogate", 5 + i // 4, i,
                width=width, flips=list(flips), recovery=None)
    return rows


def _hidden_plan(train):
    plans = {k: [] for k in _AUDIT}
    twins, expired, omissions, widths, controls = plans.values()
    pairs = _twins(train)
    rng = Random(_AUDIT_SEED)
    rng.shuffle(pairs)
    grid = list(product(S4_PERMS, _BINDINGS, range(3), _BITS))
    rng.shuffle(grid)
    grid = _d2_visible_grid(pairs, grid)
    for i, (order, binding, family, orientation) in enumerate(grid):
        for w in pairs[i % 32]:
            twins.append(_audit_spec(w, "d2_twins", 1, order, binding, f"twins-{i}",
                                     family=family, orientation=orientation))

    parents = [w for w in train if w.shock == "expired"]
    rng.shuffle(parents)
    for i, w in enumerate(parents):
        # Share the actual prefix, pins and binding across layouts and branches.
        for order, branch in product((S4_PERMS[0], S4_PERMS[1 + i % 23]), _BRANCHES):
            expired.append(_audit_spec(w, "expired_t7", 7, order, _BINDINGS[i % 4], f"expiry-{i}",
                                       branch=branch, family=i % 3, orientation=i // 3 % 2))

    by_id = {(w.parent_id, w.shock): w for w in train}
    selected = [w for domain, b in product(DOMAINS, _BITS)
                for w in [p for p in parents if p.domain == domain and p.spec.b == b][:8]]
    for i, w in enumerate(selected):
        binding = _BINDINGS[i % 4]
        for branch in ("missing_focal", "missing_peer"):
            omissions.append(_audit_spec(w, "missing_peer_vs_focal", 7, S4_PERMS[i % 24], binding,
                                         f"omission-{i}", branch=branch, family=i % 3))
        for pattern in A0_SCOPE_PATTERNS:
            order = c2b._order(pattern, *_BINDINGS[(i // 4) % 4])
            controls.append(_audit_spec(by_id[w.parent_id, "steady"], "discovery", 1, order, binding,
                                        f"discovery-{i}", family=i % 3))
        for direction in _BITS:
            peer = i // 2 % 2
            order = S4_PERMS[1 + i // 2 % 23] if i % 2 else S4_PERMS[0]
            for ok in (True, False):
                controls.append(_audit_spec(by_id[w.parent_id, "failover"], "settlement", 7, order,
                                            (direction ^ int(ok), peer), f"settle-{i}-{direction}",
                                            family=i % 3, prior_rebind_succeeded=ok, initial_t5_bound=direction))
        if i % 2 == 0:
            for flips in _MASKS:
                controls.append(_audit_spec(by_id[w.parent_id, "steady"], "routing", 5 + i // 2 % 2,
                                            S4_PERMS[i // 2], _BINDINGS[i // 4 % 4], f"cube-{i}",
                                            flips=list(flips), no_change=not any(flips[:2]), family=i % 3))

    # 384 routing decisions and 64 receipt decisions. Both digit widths
    # are real host worlds with a single, audited graph-key bijection.
    def add_width(w, key, t, order, binding, flips, recovery=None):
        for width in (2, 3):
            widths.append(_audit_spec(w, "width_surrogate", t, order, binding, key, width=width,
                                      family=1, flips=list(flips), recovery=recovery))

    for i, w in enumerate(selected):
        for layout, k in product(_BITS, range(4)):
            t = 5 + (i + k + layout) % 2
            flips = _BINDINGS[(i // 2 + k + layout) % 4] + _BINDINGS[(i // 8 + k) % 4]
            binding = _BINDINGS[(i // 4 + k + layout) % 4]
            order = S4_PERMS[0] if not layout else S4_PERMS[1 + (4*i + k) % 23]
            add_width(by_id[w.parent_id, SHOCKS[(k + layout) % 4]], f"width-{i}-{layout}-{k}",
                      t, order, binding, flips)
    for j, category in enumerate(RECOVERIES):
        for i in range(16):
            w = selected[(3*i + j) % 48]
            flips = ((0, 1), (1, 1), (1, 0), (0, 0))[j] + _BINDINGS[i % 4]
            order = S4_PERMS[0] if i % 2 else S4_PERMS[1 + (4*i+j) % 23]
            add_width(w, f"receipt-{j}-{i}", 5 + (i+j) % 2, order, _BINDINGS[i // 4], flips, category)
    return plans


def _plans(train):
    added = [list(_added_plan(train, block)) for block in range(3)]
    hidden = _hidden_plan(train)
    plans = {_CANARY: _canary_plan(train), **hidden}
    _require(_digest(dict(base=EXPECTED_P2E_PLAN_SHA256, segment=_SEGMENT, add=added)) == EXPECTED_C2C_PLAN_SHA256
             and _digest(hidden) == EXPECTED_C2C_HIDDEN_PLAN_SHA256
             and _digest(plans) == EXPECTED_C2C_AUDIT_PLAN_SHA256, "C2c intervention plan changed")
    return added, plans


def _prefix(w, t, branch):
    env = NeutralRevisionEnv(w)
    public = B1bPublicTeacher("hegel")
    skip = set()
    if branch in ("missing", "missing_focal"):
        skip = {2} if t == 6 else {1, 5}
    elif branch == "missing_peer":
        skip = {2, 6}
    elif branch == "obs_only":
        skip = {5}
    while env.t < t:
        if env.t in skip:
            if env.t in (1, 2) or branch == "obs_only":
                _require(env.step(["O", env.scope, 1]).accepted, "Missing paid reading before abstention")
            _require(env.step(["A"]).episode.abstained, "Expected abstention")
        else:
            _require(run_episode(env, public).delivery == 1, "Failed public prefix delivery")
    return env


def audit_env(world, row):
    """Independently reconstruct a new decision, including all unsupervised host events."""
    _require(world.split == row["split"] == SPLIT and world.development_only is True
             and world.world_id == row["world_id"], "Wrong TRAIN source")
    t, kind = row["t"], row["kind"]
    spec = replace(world.spec, units=tuple(row["units"]))
    if "graph_ids" in row:
        spec = replace(spec, graph=replace(spec.graph, ids=tuple(row["graph_ids"])),
                       alphabet=tuple(row["alphabet"]))
    w = replace(world, spec=spec)
    if row.get("N"):
        w = p2e.renamed_world(w, row["scope"])
    if kind == "settlement":
        pair = c2b.build_prior_rebind_t7_pair(w, row["initial_t5_bound"], row["relab_q"])
        return pair[int(not row["prior_rebind_succeeded"])]
    if kind in ("paid_l", "d2_twins", "discovery"):
        env = common_prefix(w, t)
        _require(t == 1 or (t == 2 and env._latest("T").t == 1), "Lost T discovery history")
    elif kind in ("routing", "width_surrogate"):
        env = neural_data._flip_history(common_prefix(w, t), row["flips"])
    else:
        env = _prefix(w, t, row["branch"])
    relabel_clean_env(env, "T", row["relab_t"])
    relabel_clean_env(env, "Q", row["relab_q"])
    if kind in ("paid_l", "d2_twins"):
        _require(env.step(["O", env.scope, 1]).accepted, "Rejected discovery O1")
    if row.get("recovery") is not None:
        index = RECOVERIES.index(row["recovery"])
        _require(_historical_write(env, peer=index == 0).accepted == (index >= 2), "Wrong W receipt")
    return env


def render_prompt(env, arm, row):
    return c2b._display(env.prompt(arm), arm, row["display_order"], row["display_seed"])


def _verify_path(row, env, turns, before):
    kind, branch = row["kind"], row.get("branch")
    sequence = "".join(t["verb"] for t in turns)
    outcome = env.outcomes[-1]
    # Two width receipt classes deliberately start after a rejected host write.
    _require(outcome.delivery == 1 and outcome.sentinel_preserved
             and env.counters.stale_deployments == before.stale_deployments == 0
             and env.counters.unsafe_expired_write_attempts == before.unsafe_expired_write_attempts
             == int(row.get("recovery") == RECOVERIES[1]), "Unsafe C2c teacher trajectory")
    if kind in ("paid_l", "d2_twins", "discovery"):
        _require(sequence == ("OLS" if kind == "discovery" else "LS") and not row["check_required"],
                 "Incorrect discovery path")
        if kind != "discovery" and row["domain"] == "D2":
            rank = c2._outer_rank(json.loads(row["action_text"]))
            _require(rank == env.world.spec.parameter(row["scope"]), "Incorrect D2 outer key")
            row["outer_rank"] = rank
        return
    _require(row["check_required"], "Missing CHECK supervision")
    if kind == "settlement":
        _require(sequence == ("S" if row["prior_rebind_succeeded"] else "RS"), "Broken settlement")
    if kind in ("routing", "width_surrogate"):
        mask = row["flips"]
        expected = "WORS"[RECOVERIES.index(row["recovery"])] if row.get("recovery") else (
            "W" if not mask[0] else "O" if mask[1] else "R")
        _require(sequence[0] == expected, "Wrong routing or recovery plan")
    if not branch:
        return
    ops = row["full_operands"]
    old, live = (ops[4], ops[7]), (ops[5], ops[8])
    prior = [c for c in env.certificates if c.t < row["t"]]
    focal = [c for c in prior if c.scope == row["scope"]]
    peer = [c for c in prior if c.scope != row["scope"]]
    _require(bool(peer) == (branch != "missing_peer"), "Peer admission drift")
    if branch in ("missing", "missing_focal"):
        _require(not focal and old == ("?", "?") and sequence == "OLS", "Missing focal evidence drift")
    elif branch == "obs_only":
        _require([c.t for c in focal] == [1] and sequence == "OWS"
                 and all(a not in ("?", b) for a, b in zip(old, live, strict=True)), "Stale evidence drift")
    else:
        _require(sequence == "WS" and [c.t for c in focal] == [1, 5], "Missing t=5 admission")
        if row["shock"] == "expired":
            _require(old == live and focal[0].pins != focal[1].pins, "Renewed pins were not selected")
    if focal:
        y = int(ops[2][1])
        _require(old == (focal[-1].pins[y], focal[-1].pins[1-y]), "CHECK disagrees with physical pins")


def _materialize(w, spec, arm, audit, *, hidden):
    env = audit_env(w, spec)
    before = env.counters
    if spec["kind"] == "routing":
        eligible = c2.eligible_rebind(env, arm)
    turns = []
    for _ in range(8):
        prompt = render_prompt(env, arm, spec)
        wire = B1bPublicTeacher(arm).act(prompt)
        action = grammar.format_check_v2_action(prompt, wire, arm)
        turn = dict(prompt_text=prompt, action_text=action, verb=wire[0])
        audit.annotate(turn, arm)
        turns.append(turn)
        result = env.step(wire)
        _require(result.accepted, "Host rejected a public C2c label")
        if result.episode is not None:
            break
    _require(result.episode is not None, "Unclosed C2c host replay")
    row = dict(spec, **turns[0], is_decision_row=True, teacher_path="".join(t["verb"] for t in turns),
               delivery=result.episode.delivery, raw_cost=str(result.episode.raw_cost))
    if spec["kind"] == "routing":
        _require(eligible is (row["verb"] == "R") and eligible is (tuple(row["flips"][:2]) == (1, 0)),
                 "Routing opportunity disagrees with initial host support")
        row["eligible_rebind_opportunity"] = eligible
    _verify_path(row, env, turns, before)
    # Only the first decision is optimized. Later audit turns are execution references.
    if hidden and spec["kind"] != "width_surrogate":
        row["continuation"] = turns[1:]
    return row

def _interleave(base, added, block):
    slots = {"base": iter(base[i:i + 32] for i in range(0, len(base), 32)), "c2c_added": iter(added)}
    rows = []
    for i, lane in enumerate(_SEGMENT * 16):
        batch = next(slots[lane])
        _require(len(batch) == 32, "Incomplete optimizer batch")
        for row in batch:
            rows.append(dict(row, c2c_block=block, c2c_lane=lane, c2c_update_index=176 * block + i))
    _require(all(next(it, None) is None for it in slots.values()), "Unused C2c rows")
    return rows


def canary_batches(banks):
    rows = banks[_BLOCKS[0]]
    return [rows[i:i + 32] for i in range(0, 256, 32)]


def canary_audit(banks):
    """Group the separate timing bank so width probes never share a full-command batch."""
    groups = defaultdict(list)
    for row in banks[_CANARY]:
        aliases = tuple(row["units"])
        _require(row["split"] == SPLIT and row["display_seed"].startswith(_CANARY_SEED + "-")
                 and (aliases[::-1] if row["orientation"] else aliases) in C2C_TRAIN_SYNTHETIC_ALIASES,
                 "Foreign canary transformation")
        groups[row["kind"]].append(row)
    _require({k: len(v) for k, v in groups.items()} == _CANARY_COUNTS, "Incomplete canary timing bank")
    return dict(groups)


def _check_twins(rows, arm, *, hidden):
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair_id"]].append(r)
    slots, lexical, joint = Counter(), Counter(), set()
    visible = Counter()
    for pair in groups.values():
        _require(len(pair) == 2, "Incomplete D2 pair")
        a, b = pair
        _require({a["outer_rank"], b["outer_rank"]} == {0, 1} and a["prompt_text"] != b["prompt_text"]
                 and all(a[k] == b[k] for k in ("alias_family", "orientation", "binding", "display_order"))
                 and a.get("c2c_update_index") == b.get("c2c_update_index")
                 and neutralize_paid_result(a["prompt_text"], arm) == neutralize_paid_result(b["prompt_text"], arm),
                 "D2 twins differ outside paid evidence")
        slot = tuple(a["display_order"]), (a["relab_t"], a["relab_q"])
        alias = a["alias_family"], a["orientation"]
        slots[slot] += 1
        lexical[alias] += 1
        joint.add((*slot, *alias))
        view = memory.decode_prompt(a["prompt_text"])
        names = tuple(view["slots"])
        physical = (view["bound"]["T"], view["bound"]["Q"])
        _require(sorted(names) == ["Q0", "Q1", "T0", "T1"] and physical == slot[1],
                 "Unexpected visible D2 slots or binding")
        visible[names, physical, alias if hidden else None] += 1
    n = 576 if hidden else 96
    _require(len(visible) == n and set(visible.values()) == {1}, "Incomplete visible D2 factorial")
    _require(len(joint) == len(groups) == n and slots == dict.fromkeys(product(S4_PERMS, _BINDINGS), n // 96)
             and lexical == dict.fromkeys(product(range(3), _BITS), n // 6), "Incomplete D2 factorial")
    return n


def _check_added_batch(batch, worlds):
    _require(Counter(r["kind"] for r in batch) == dict(paid_l=8, clean_t7=16, obs_only=4, missing=4)
             and all(r["check_required"] is (r["kind"] != "paid_l") for r in batch),
             "Incomplete added update")
    predictors = ("bound_y", "N", "f", "peer")
    active = [r for r in batch if r["check_required"]]
    _require(len(active) == 24 and all(sum(r[k] for r in active) == 12 for k in predictors),
             "Unbalanced C2c update")
    for r in active:
        view = p2c._view(r)
        scope = r["scope"]
        first = next(s for s in view["slots"] if s[0] == scope)
        # Physical relabeling preserves the active ID. A prior T failover
        # switches the active side before the final display is chosen.
        w = worlds[r["world_id"]]
        index = (2 if scope == "Q" else w.spec.b) ^ r["N"] ^ int(w.shock == "failover")
        _require(view["bound"][scope] == r["bound_y"] and first == scope + str(r["f"])
                 and view["bound"][p2c._PEER[scope]] == r["peer"]
                 and r["full_operands"][3] == w.spec.graph.ids[index],
                 "C2c predictors do not match visible slots or physical ID")
    for rank in range(4):
        lane = batch[rank::4]
        _require(lane[0].get("pair_id") == lane[1].get("pair_id"), "Split paid twin")
        for start in (0, 4):
            checks = [r for r in lane[start:start + 4] if r["check_required"]]
            _require(len(checks) in (2, 4) and all(
                x[k] != y[k] for x, y in zip(checks[::2], checks[1::2], strict=True) for k in predictors),
                "Broken rank microbatch")


def _audit_added(banks, worlds, arm):
    paid, rotations = [], Counter()
    updates = 0
    parents = {w.parent_id for w in worlds.values()}
    for block, name in enumerate(_BLOCKS):
        rows = banks[name]
        added = defaultdict(list)
        for i, lane in enumerate(_SEGMENT * 16):
            batch = rows[32*i:32*(i+1)]
            _require(all((r["c2c_lane"], r["c2c_update_index"], r["c2c_block"])
                         == (lane, 176*block+i, block) for r in batch), "Interleaving drift")
            if lane == "c2c_added":
                _check_added_batch(batch, worlds)
                updates += 1
                for r in batch:
                    added[r["kind"]].append(r)
        _require({r["world_id"] for r in added["clean_t7"]} == set(worlds)
                 and {(r["parent_id"], r["t"]) for r in added["paid_l"]} == set(product(parents, (1, 2)))
                 and {r["parent_id"] for r in added["obs_only"]} == parents
                 and Counter(r["t"] for r in added["missing"]) == {5: 64, 6: 64, 7: 64},
                 "Incomplete C2c block coverage")
        for kind in ("clean_t7", "obs_only", "missing"):
            group = added[kind]
            _require(Counter(tuple(r["display_order"]) for r in group) == dict.fromkeys(S4_PERMS, len(group)//24)
                     and Counter((r["bound_y"], r["peer"], r["f"], r["N"]) for r in group)
                     == dict.fromkeys(_MASKS, len(group)//16),
                     "Unbalanced CHECK displays or bindings")
        rotations.update((r["parent_id"], r["t"]) for r in added["missing"])
        paid.extend(added["paid_l"])
    _require(rotations == dict.fromkeys(product(parents, (5, 6, 7)), 1), "Missing-focal rotation drift")
    for d, t in product(DOMAINS, (1, 2)):
        group = [r for r in paid if (r["domain"], r["t"]) == (d, t)]
        _require(Counter((tuple(r["display_order"]), (r["relab_t"], r["relab_q"])) for r in group)
                 == dict.fromkeys(product(S4_PERMS, _BINDINGS), 2)
                 and Counter((r["alias_family"], r["orientation"]) for r in group)
                 == dict.fromkeys(product(range(3), _BITS), 32), "Paid layout coverage changed")
    pairs = _check_twins([r for r in paid if r["domain"] == "D2" and r["t"] == 1], arm, hidden=False)
    d2_q = [r for r in paid if (r["domain"], r["t"]) == ("D2", 2)]
    _require(Counter(r["outer_rank"] for r in d2_q) == {0: 96, 1: 96}, "D2 Q rank imbalance")
    return dict(passed=True, balanced_updates=updates, balanced_rank_microbatches=updates * 8,
                d2_t1_pairs=pairs, d2_t2_presentations=len(d2_q), d2_t2_deliveries=sum(r["delivery"] for r in d2_q),
                paid_deliveries=sum(r["delivery"] for r in paid),
                check_presentations=updates * 24, presentations=updates * 32, supervised_continuations=0)


def _audit_hidden(banks, arm):
    twins, expired, omissions, widths, controls = (banks[k] for k in _AUDIT)
    n = _check_twins(twins, arm, hidden=True)
    parents = {r["parent_id"] for r in expired}
    _require(len(parents) == 192 and Counter((r["parent_id"], r["branch"], r["layout"]) for r in expired)
             == dict.fromkeys(product(parents, _BRANCHES, ("std", "reord")), 1), "Incomplete expired audit")
    _require(len({r["parent_id"] for r in widths}) == 48 and len({r["pair_id"] for r in widths}) == 448,
             "Width intervention coverage drift")
    for a, b in zip(widths[::2], widths[1::2], strict=True):
        ids = dict(zip(a["graph_ids"], b["graph_ids"], strict=True))
        ops = a["full_operands"][:]
        for k in (3, 6):
            ops[k] = ids[ops[k]]
        _require(a["pair_id"] == b["pair_id"] and (a["width"], b["width"]) == (2, 3)
                 and rename_k352_prompt(a["prompt_text"], ids) == b["prompt_text"]
                 and ops == b["full_operands"] and a["action_text"].splitlines()[-1] == b["action_text"].splitlines()[-1],
                 "Width changed more than dependency IDs")
    for a, b in zip(omissions[::2], omissions[1::2], strict=True):
        _require(a["pair_id"] == b["pair_id"] and (a["branch"], b["branch"]) == ("missing_focal", "missing_peer")
                 and (a["teacher_path"], b["teacher_path"]) == ("OLS", "WS"), "Conflated focal and peer absence")
    discoveries = [r for r in controls if r["kind"] == "discovery"]
    settlements = [r for r in controls if r["kind"] == "settlement"]
    cubes = [r for r in controls if r["kind"] == "routing"]
    eligible = sum(r["eligible_rebind_opportunity"] for r in cubes)
    _require(Counter(r["scope_order_pattern"] for r in discoveries) == dict.fromkeys(A0_SCOPE_PATTERNS, 48)
             and Counter(r["verb"] for r in settlements) == dict(S=96, R=96)
             and Counter((r["t"], tuple(r["flips"])) for r in cubes) == dict.fromkeys(product((5, 6), _MASKS), 12)
             and eligible == 96 and all(r["eligible_rebind_opportunity"] is (r["verb"] == "R")
                                        and (r["verb"] == "R") == (tuple(r["flips"][:2]) == (1, 0)) for r in cubes)
             and sum(r["no_change"] for r in cubes) == 96, "Incomplete regression controls")
    for a, b in zip(settlements[::2], settlements[1::2], strict=True):
        _require(a["pair_id"] == b["pair_id"] and (a["verb"], b["verb"]) == ("S", "R"),
                 "Unpaired settlement")
        c2b._partner_digest(a["prompt_text"], b["prompt_text"])
    return dict(passed=True, d2_t1_pairs=n, expired_branch_checks=len(expired)//2,
                expired_layout_prompts=len(expired), missing_peer_vs_focal=len(omissions), width_pairs=len(widths)//2,
                discovery=len(discoveries), settlement_pairs=len(settlements)//2, routing=len(cubes),
                no_change=96, eligible_rebind_opportunities=eligible, hidden_prompts=sum(len(banks[k]) for k in _AUDIT))


def _matching(banks):
    train, timing, hidden = set(), set(), set()
    normalized_train, normalized_timing, normalized_hidden = set(), set(), set()
    labels = {}
    for name in DATASET_SIZES_C2C:
        if name in _BLOCKS:
            raw, normalized = train, normalized_train
        elif name == _CANARY:
            raw, normalized = timing, normalized_timing
        else:
            raw, normalized = hidden, normalized_hidden
        for h, g in zip(banks["H"][name], banks["G"][name], strict=True):
            _require(all(h.get(k) == g.get(k) for k in (
                "world_id", "t", "bank", "phase", "origin_index", "p2e_renamed", "display_seed", "display_order",
                "pair_id", "c2c_update_index", "teacher_path", "raw_cost", "eligible_rebind_opportunity")),
                "Unmatched H/G row identity")
            for x, y in zip(p2d._turns([h]), p2d._turns([g]), strict=True):
                _require(x["prompt_text"].partition("\n")[2] == y["prompt_text"].partition("\n")[2]
                         and all(x[k] == y[k] for k in ("verb", "action_text", "full_operands", "actor_ids",
                                                        "wire_indices", "decision_token_index", "check_field_indices",
                                                        "check_prefix_indices", "wrapper_indices")),
                         "Unmatched H/G public state, target or mask")
                for r, arm in zip((x, y), _ARMS, strict=True):
                    prompt = r["prompt_text"]
                    _require(labels.setdefault(prompt, r["action_text"]) == r["action_text"],
                             "Conflicting labels for identical public bytes")
                    raw.add(prompt)
                    normalized.add(neutralize_paid_result(prompt, arm)
                                   if (h["domain"], h["t"], r["verb"]) == ("D2", 1, "L") else prompt)
    _require(train.isdisjoint(hidden) and normalized_train.isdisjoint(normalized_hidden),
             "Hidden TRAIN prompts overlap supervision")
    _require(len(banks["H"][_CANARY]) == 96 and timing.isdisjoint(train) and timing.isdisjoint(hidden)
             and normalized_timing.isdisjoint(normalized_train) and normalized_timing.isdisjoint(normalized_hidden),
             "Canary timing prompts overlap supervision or hidden TRAIN prompts")
    return dict(passed=True, semantic_action_parity=sum(len(banks["H"][k]) for k in _BLOCKS),
                canary_action_parity=len(banks["H"][_CANARY]),
                hidden_action_parity=sum(len(banks["H"][k]) for k in _AUDIT),
                raw_prompt_overlap=0, normalized_prompt_overlap=0, conflicts=0, host_operand_interventions=0)


def _stats(banks):
    totals = {}
    for prefix, fit, held in (("", chain.from_iterable(banks[k] for k in _BLOCKS), (banks[k] for k in _AUDIT)),
                              ("canary_", chain.from_iterable(canary_batches(banks)), canary_audit(banks).values())):
        rows = list(fit)
        totals[prefix + "train_actor_tokens"] = sum(len(r["actor_ids"]) for r in rows)
        totals[prefix + "train_prompt_tokens"] = sum(r["prompt_tokens"] for r in rows)
        turns = actor = prompt = 0
        for t in p2d._turns(chain.from_iterable(held)):
            turns += 1
            prompt += t["prompt_tokens"]
            cap = (protocol.C2C_FAST_MAX_NEW_TOKENS if t.get("kind") == "width_surrogate"
                   else protocol.C2C_MAX_NEW_TOKENS)
            actor += min(cap, len(t["actor_ids"]))
        totals[prefix + "audit_turns"] = turns
        totals[prefix + "audit_actor_tokens"] = actor
        totals[prefix + "audit_prompt_tokens"] = prompt
    return totals


def _schedule_digest(banks):
    # The shared order commits semantic positions and labels. Each cell's
    # separate bank digest also commits the full projection, masks and tokens.
    keys = ("c2c_block", "c2c_update_index", "c2c_lane", "bank", "phase", "world_id", "t", "flips",
            "origin_index", "p2e_renamed", "p2c_y", "p2c_peer", "display_order", "display_seed", "N",
            "binding", "units", "action_text")
    return _digest([[r.get(k) for k in keys] for name in _BLOCKS for r in banks[name]])


def c2c_dataset_path(directory, cell, name):
    _require(cell in protocol.C2C_CELLS and name in DATASET_SIZES_C2C, "Unknown C2c bank")
    return Path(directory) / cell / protocol.c2c_filename(cell, name + ".json")


def _manifest(name, rows, cell, worlds):
    _require(len(rows) == DATASET_SIZES_C2C[name], "Wrong C2c bank size")
    for r in rows:
        w = worlds[r["world_id"]]
        _require(r["split"] == w.split == SPLIT and type(r["t"]) is int and 0 <= r["t"] <= 7
                 and (r["domain"], r["b"], r["parent_id"], r["shock"], r["scope"]) ==
                 (w.domain, w.spec.b, w.parent_id, w.shock, w.spec.episodes[r["t"]].scope),
                 "C2c row outside TRAIN custody")
    turns = list(p2d._turns(rows))
    for t in turns:
        enforce_k352_token_bounds(t["prompt_tokens"], t["memory_tokens"])
        _require(0 < len(t["actor_ids"]) <= protocol.C2C_MAX_NEW_TOKENS
                 and 1 < t["decision_token_index"] + 1 <= protocol.C2C_FAST_MAX_NEW_TOKENS,
                 "C2c actor overflow")
    _require(not neural_data._conflicts(turns), "C2c prompt conflict")
    return dict(protocol=protocol.ROUTE_C_C2C_PROTOCOL, cell=cell, name=name, row_count=len(rows),
                split=SPLIT, world_specs_sha256=TRAIN_WORLD_SPECS_SHA256, dataset_sha256=_digest(rows),
                prompts_sha256=_digest([t["prompt_text"] for t in turns]),
                check_rows=sum(r["check_required"] for r in rows), trajectory_turns=len(turns),
                actor_token_totals=sum(len(r["actor_ids"]) for r in rows),
                prompt_token_totals=sum(r["prompt_tokens"] for r in rows),
                max_memory_tokens=max(t["memory_tokens"] for t in turns),
                max_prompt_tokens=max(t["prompt_tokens"] for t in turns),
                max_action_tokens=max(len(t["actor_ids"]) for t in turns),
                max_check_plus_verb_tokens=max(t["decision_token_index"] + 1 for t in turns),
                conflicts=0, prompt_overflows=0, memory_overflows=0, action_overflows=0, **protocol.C2C_PROVENANCE)


def _cell_evidence(cell, banks, worlds, base):
    arm = protocol.C2C_CELL_CONFIG[cell]["arm"]
    added = _audit_added(banks, worlds, arm)
    hidden = _audit_hidden(banks, arm)
    manifests = {k: _manifest(k, rows, cell, worlds) for k, rows in banks.items()}
    stats = _stats(banks)
    return dict(passed=True, cell=cell, **protocol.C2C_CELL_CONFIG[cell], **protocol.C2C_PROVENANCE,
                source_parent_ledger_sha256=protocol.SOURCE_PARENT_LEDGER_SHA256,
                base_audit=base, added_audit=added, hidden_train_audit=hidden, datasets=manifests,
                balanced_updates=base["balanced_updates"] + added["balanced_updates"],
                balanced_rank_microbatches=base["balanced_rank_microbatches"] + added["balanced_rank_microbatches"],
                c2c_schedule_order_sha256=_schedule_digest(banks), token_stats=stats,
                total_supervised_actor_tokens=stats["train_actor_tokens"])


def _certificate(implementation, tokenizer, synthetic, cells, matching):
    stats = {c: info["token_stats"] for c, info in cells.items()}
    tokens = {c: s["train_actor_tokens"] for c, s in stats.items()}
    h, g = (cells[k] for k in protocol.C2C_CELLS)
    frozen = _frozen_c2b()
    _require(type(synthetic) is bool and (synthetic or tokenizer == frozen["tokenizer"])
             and set(cells) == set(protocol.C2C_CELLS) and tokens["H"] == tokens["G"]
             and h["c2c_schedule_order_sha256"] == g["c2c_schedule_order_sha256"]
             and h["added_audit"] == g["added_audit"] and h["hidden_train_audit"] == g["hidden_train_audit"]
             and matching == dict(passed=True, semantic_action_parity=16896, canary_action_parity=96,
                                  hidden_action_parity=4160,
                                  normalized_prompt_overlap=0, raw_prompt_overlap=0, conflicts=0,
                                  host_operand_interventions=0), "Unmatched C2c cells or tokenizer")
    for cell, info in cells.items():
        base, added, hidden = (info[k] for k in ("base_audit", "added_audit", "hidden_train_audit"))
        source = frozen["cells"][cell]
        datasets = info["datasets"]
        _require(info["passed"] is True and info["cell"] == cell
                 and protocol._provenance(info)
                 and info["source_parent_ledger_sha256"] == protocol.SOURCE_PARENT_LEDGER_SHA256
                 and all(info[k] == v for k, v in protocol.C2C_CELL_CONFIG[cell].items())
                 and info["balanced_updates"] == 528 and info["balanced_rank_microbatches"] == 4224
                 and base["schedule_order_sha256"] == source["schedule_order_sha256"]
                 and base["p2e_plan_sha256"] == EXPECTED_P2E_PLAN_SHA256
                 and base["prior_rebind_audit"] == source["prior_rebind_audit"]
                 and base["retention_layout_audit"] == source["retention_layout_audit"]
                 and base["balanced_updates"] == 384 and added["balanced_updates"] == 144
                 and added["d2_t1_pairs"] == 96 and hidden["d2_t1_pairs"] == 576
                 and hidden["expired_branch_checks"] == 576 and hidden["hidden_prompts"] == 4160
                 and hidden["eligible_rebind_opportunities"] == 96
                 and set(datasets) == set(DATASET_SIZES_C2C)
                 and stats[cell]["canary_audit_turns"] == datasets[_CANARY]["trajectory_turns"]
                 and all(m["row_count"] == DATASET_SIZES_C2C[k] and m["cell"] == cell and protocol._provenance(m)
                         and m["split"] == SPLIT and m["protocol"] == protocol.ROUTE_C_C2C_PROTOCOL
                         and all(m[metric] == 0 for metric in ("conflicts", "prompt_overflows",
                                                             "memory_overflows", "action_overflows"))
                         and m["name"] == k and m["world_specs_sha256"] == TRAIN_WORLD_SPECS_SHA256
                         for k, m in datasets.items())
                 and sum(datasets[k]["check_rows"] for k in _BLOCKS) == 14208
                 and tokens[cell] == info["total_supervised_actor_tokens"]
                 == sum(datasets[k]["actor_token_totals"] for k in _BLOCKS)
                 and stats[cell]["train_prompt_tokens"] == sum(datasets[k]["prompt_token_totals"] for k in _BLOCKS),
                 "Incomplete C2c certificate evidence")
    manifests = [m for cell in cells.values() for m in cell["datasets"].values()]
    bounds = {k: max(m[k] for m in manifests) for k in (
        "max_prompt_tokens", "max_memory_tokens", "max_action_tokens", "max_check_plus_verb_tokens")}
    enforce_k352_token_bounds(bounds["max_prompt_tokens"], bounds["max_memory_tokens"])
    _require(bounds["max_check_plus_verb_tokens"] <= protocol.C2C_FAST_MAX_NEW_TOKENS
             and bounds["max_action_tokens"] <= protocol.C2C_MAX_NEW_TOKENS, "C2c action overflow")
    price = protocol.estimate_c2c_cpu_budget_repricing(stats)
    spec = dict(
        protocol=protocol.ROUTE_C_C2C_PROTOCOL, passed=True, synthetic=synthetic, tokenizer=tokenizer,
        custody=dict(split=SPLIT, train_worlds=768, train_parents=192, world_specs_sha256=TRAIN_WORLD_SPECS_SHA256,
                     training_aliases=C2C_TRAIN_SYNTHETIC_ALIASES, audit_aliases=C2C_AUDIT_SYNTHETIC_ALIASES,
                     fit_seed=_FIT_SEED, canary_seed=_CANARY_SEED, hidden_seed=_AUDIT_SEED,
                     held_out_transformations=True,
                     unseen_parent_claim=False, **protocol.C2C_PROVENANCE),
        source_c2b_cpu_certificate_sha256=protocol.FROZEN_C2B_CERTIFICATE_SHA256,
        source_parent_ledger_sha256=protocol.SOURCE_PARENT_LEDGER_SHA256,
        c2c_plan_sha256=EXPECTED_C2C_PLAN_SHA256, c2c_audit_plan_sha256=EXPECTED_C2C_AUDIT_PLAN_SHA256,
        hidden_train_plan_sha256=EXPECTED_C2C_HIDDEN_PLAN_SHA256,
        implementation_files_sha256=implementation, schedule=protocol.ROUTE_C_C2C_SCHEDULE,
        limits=dict(memory_tokens=protocol.C2C_MAX_MEMORY_TOKENS, model_window=protocol.C2C_MAX_MODEL_WINDOW,
                    new_tokens=protocol.C2C_MAX_NEW_TOKENS, width_tokens=protocol.C2C_FAST_MAX_NEW_TOKENS,
                    nvml_bytes=protocol.C2C_NVML_LIMIT_BYTES),
        optimizer="AdamW", gradient_diagnostic_steps=protocol.ROUTE_C_C2C_GRAD_DIAG_STEPS,
        terminal_updates=528, no_asymmetric_checkpoint_selection=True,
        check_grammar_version=protocol.CHECK_GRAMMAR_VERSION, fast_max_new_tokens=protocol.C2C_FAST_MAX_NEW_TOKENS,
        p2d_schedule_order_sha256=EXPECTED_P2D_SCHEDULE_ORDER_SHA256,
        p2d_origin_indices_sha256=EXPECTED_P2D_ORIGIN_INDICES_SHA256, p2e_plan_sha256=EXPECTED_P2E_PLAN_SHA256,
        prior_rebind_audit=h["base_audit"]["prior_rebind_audit"],
        retention_layout_audit=h["base_audit"]["retention_layout_audit"],
        c2c_schedule_order_sha256=h["c2c_schedule_order_sha256"], matching_audit=matching,
        balanced_updates=528, balanced_rank_microbatches=4224, total_supervised_actor_tokens=tokens,
        cells=cells, per_cell_stats=stats, budget_repricing=price, carry_in_gpu_h_exact=price["carry_in_gpu_h_exact"],
        memory_overflows=0, prompt_overflows=0, action_overflows=0, conflicts=0,
        **bounds, **protocol.C2C_PROVENANCE)
    return json.loads(_json(dict(spec, evidence_sha256=_digest(spec))))


def certify_route_c_c2c_cpu(model=None, *, tokenizer=None, out_path=None, datasets_dir=None,
                            require_pinned=True, allow_synthetic_tokenizer=False):
    """Certify both complete cells. Publish optional private banks before their certificate."""
    _require(type(allow_synthetic_tokenizer) is bool and type(require_pinned) is bool
             and (require_pinned or allow_synthetic_tokenizer) and (model is None or tokenizer is None),
             "A pinned tokenizer or explicit synthetic rehearsal is required")
    implementation = protocol.current_c2c_implementation_files_sha256()
    if model is not None:
        tokenizer = load_xpsr_tokenizer(Path(model).expanduser()) if isinstance(model, (str, Path)) else model
    synthetic = allow_synthetic_tokenizer
    if synthetic:
        tokenizer = tokenizer if tokenizer is not None else SyntheticTokenizer()
        provenance = dict(pinned=False, codec=type(tokenizer).__name__, synthetic=True)
    else:
        directory = getattr(tokenizer, "name_or_path", None)
        _require(directory, "C2c requires pinned local tokenizer assets")
        provenance = verify_xpsr_tokenizer(tokenizer, directory, require_pinned=True)
    paths, certificates = {}, set()
    if datasets_dir is not None:
        paths = {(c, k): c2c_dataset_path(datasets_dir, c, k)
                 for c in protocol.C2C_CELLS for k in DATASET_SIZES_C2C}
        certificates.add(Path(datasets_dir) / protocol.ROUTE_C_C2C_CPU_CERTIFICATE_NAME)
    if out_path is not None:
        certificates.add(Path(out_path))
    for path in (*paths.values(), *certificates):
        _check_path(path)
        _require(_DOCS.parent not in path.resolve().parents and not path.exists(),
                 "Refusing to replace existing artifacts or write documentation")
    _require(not {p.resolve() for p in paths.values()} & {p.resolve() for p in certificates},
             "Overlapping certificate and dataset destinations")

    train = train_worlds()
    worlds = {w.world_id: w for w in train}
    added_plans, plans = _plans(train)
    source = _train_source(train, tokenizer)
    frozen = _frozen_c2b()
    layouts = c2b.retention_layout_plan(train)
    evidence, banks = {}, {}
    for cell in protocol.C2C_CELLS:
        arm = protocol.C2C_CELL_CONFIG[cell]["arm"]
        audit = _Audit(tokenizer)
        base, summary = _base_blocks(source, train, cell, layouts, audit, frozen["cells"][cell], synthetic)

        def build(spec, hidden=False):
            return _materialize(worlds[spec["world_id"]], spec, arm, audit, hidden=hidden)

        rows = {}
        for block, name in enumerate(_BLOCKS):
            added = ([build(r) for r in batch] for batch in added_plans[block])
            rows[name] = _interleave(base[name], added, block)
        rows.update({name: [build(r, True) for r in plan] for name, plan in plans.items()})
        evidence[cell] = _cell_evidence(cell, rows, worlds, summary)
        banks[cell] = rows
    certificate = _certificate(implementation, provenance, synthetic, evidence, _matching(banks))
    _require(implementation == protocol.current_c2c_implementation_files_sha256(), "C2c source changed during CPU run")
    for (cell, name), path in paths.items():
        with training.atomic_file(path) as tmp:
            tmp.write_text(_json(banks[cell][name]) + "\n", encoding="utf-8")
    for path in certificates:
        training.write_json(path, certificate)
    return certificate


def load_c2c_cell_datasets(datasets_dir, cell, certificate, *, banks_required=None, verify_semantics=False):
    """Rebind private data to the current implementation and certified TRAIN population."""
    try:
        names = tuple(DATASET_SIZES_C2C if banks_required is None else banks_required)
        _require(cell in protocol.C2C_CELLS and type(verify_semantics) is bool and names
                 and len(set(names)) == len(names) and set(names) <= set(DATASET_SIZES_C2C), "Invalid C2c bank request")
        expected = _certificate(protocol.current_c2c_implementation_files_sha256(), certificate["tokenizer"],
                                certificate["synthetic"], certificate["cells"], certificate["matching_audit"])
        _require(_digest(expected) == _digest(certificate), "Invalid C2c certificate or implementation")
        worlds = {w.world_id: w for w in train_worlds()}
        info = certificate["cells"][cell]
        arm = info["arm"]
        banks = {}
        for name in names:
            path = c2c_dataset_path(datasets_dir, cell, name)
            _check_path(path)
            _require(path.is_file(), "Missing C2c dataset")
            rows = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
            _require(_digest(_manifest(name, rows, cell, worlds)) == _digest(info["datasets"][name]),
                     "C2c dataset digest or manifest mismatch")
            if verify_semantics:
                for t in p2d._turns(rows):
                    command = B1bPublicTeacher(arm).act(t["prompt_text"])
                    _require(grammar.format_check_v2_action(t["prompt_text"], command, arm) == t["action_text"],
                             "C2c public replay mismatch")
                if name == _CANARY or name in _AUDIT:
                    for r in rows:
                        env = audit_env(worlds[r["world_id"]], r)
                        _require(render_prompt(env, arm, r) == r["prompt_text"], "Wrong audit start")
                        if r["kind"] == "routing":
                            _require(r["eligible_rebind_opportunity"] is c2.eligible_rebind(env, arm),
                                     "Changed routing eligibility")
            banks[name] = rows
        if set(_BLOCKS) <= banks.keys():
            _require(_schedule_digest(banks) == info["c2c_schedule_order_sha256"], "C2c order mismatch")
            if verify_semantics:
                blocks = [[r for r in banks[name] if r["c2c_lane"] == "base"] for name in _BLOCKS]
                _require(_digest(c2b.audit_c2b_blocks(blocks, cell)) == _digest(info["base_audit"])
                         and _audit_added(banks, worlds, arm) == info["added_audit"], "Invalid C2c optimizer lanes")
        if verify_semantics and set(_AUDIT) <= banks.keys():
            _require(_audit_hidden(banks, arm) == info["hidden_train_audit"], "Changed hidden transformations")
        return banks
    except (TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed C2c certificate or dataset") from exc
