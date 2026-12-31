"""TRAIN-only matched C2b interventions, frozen evaluation banks and A0 witnesses."""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from random import Random

from .. import _g1_training as training
from . import memory, neural_data, route_b_data as b1b, route_c_data as p1
from . import route_c_c2_data as c2, route_c_p2_data as p2, route_c_p2e_data as p2e
from .check_grammar_v2 import certify_confirm_id_width_cpu
from .neural_data import _digest, _json
from .neural_protocol import (
    MAX_MODEL_WINDOW, MAX_NEW_TOKENS, _unique_object, load_xpsr_tokenizer,
    validate_xpsr_turn_tokens, verify_xpsr_tokenizer,
)
from .neutral_env import common_prefix, run_episode
from .route_c_c2_protocol import current_c2_implementation_files_sha256
from .route_c_c2b_protocol import (
    A0_SCOPE_PATTERNS, C2B_CELLS, C2B_CELL_CONFIG, FROZEN_C2_CERTIFICATE_SHA256,
    ROUTE_C_C2B_CPU_CERTIFICATE_NAME, ROUTE_C_C2B_PROTOCOL, ROUTE_C_C2B_SCHEDULE,
    current_c2b_implementation_files_sha256, estimate_c2b_cpu_budget_repricing, frozen_c2_certificate,
)
from .route_c_data import RECOVERIES, TRAIN_SEED, VAL_SEED, VAL_SPLIT
from .route_c_p2_data import VERB_TOKEN_IDS, requires_check_prefix
from .route_c_p2c_data import _check_path, _require, relabel_clean_env
from .route_c_p2d_data import _turns
from .route_c_p2e_protocol import EXPECTED_P2E_PLAN_SHA256
from .teachers import HegelPublicTeacher
from .types import DOMAINS, MAX_MEMORY_TOKENS

_BLOCKS = c2._BLOCKS
_EVAL = tuple(k for k in c2.DATASET_SIZES_C2 if k not in _BLOCKS)
_A0 = ("val_a0_discovery", "val_a0_settlement")
DATASET_SIZES_C2B = dict(c2.DATASET_SIZES_C2, val_a0_discovery=288, val_a0_settlement=192)
S4_PERMS = tuple(permutations(range(4)))
_CANONICAL = S4_PERMS[0]
_BITS = (0, 1)
_RELABELS = tuple(product(_BITS, repeat=2))
_TIMED = ("discovery_o", "paid_discovery_l", "paid_recall_w", "rebind_w", "confounded_a")
_PAID = (c2._W, c2._L)
_ARMS = ("hegel", "generic")
_SLOT_FIELDS = ("origin_index", "source_epoch", "schedule_half", "p2e_update_index",
                "p2e_block", "p2e_renamed")


def scope_order_pattern(order):
    _require(tuple(order) in S4_PERMS, "Expected a permutation of four slots")
    return "".join("T" if i < 2 else "Q" for i in order)


def _order(pattern, t_rev, q_rev):
    slots = {"T": iter((1, 0) if t_rev else (0, 1)), "Q": iter((3, 2) if q_rev else (2, 3))}
    return tuple(next(slots[k]) for k in pattern)


def _display(raw, arm, order, seed):
    header, payload = raw.split("\n")
    if tuple(order) != _CANONICAL and header != "M S":
        header = c2.permute_header_arm(header, arm, Random(seed))
    shown = c2._render(header, json.loads(payload), order)
    _require(tuple(order) != _CANONICAL or raw == shown, "Canonical header or vector drift")
    return c2._verify_display(raw, shown, arm)


def _layout_key(phase, domain, t):
    return (phase, domain, t if phase in _TIMED else None)


def retention_layout_plan(train):
    """Keep C2's exact shuffled slots. Cycle six patterns before repeating any pattern."""
    plans = [c2._retention_plan(train, block) for block in range(3)]
    groups = defaultdict(list)
    for block, entries in enumerate(plans):
        for index, (world, phase, t, _) in enumerate(entries):
            groups[_layout_key(phase, world.domain, t)].append((block, index))
    for key, slots in groups.items():
        # A cyclic stream gives each consecutive 8-row block all six patterns.
        # Four successive rounds cross each pattern with every within-scope order.
        rng = Random(f"C2b-layout-{TRAIN_SEED}-{key}")
        patterns = list(A0_SCOPE_PATTERNS)
        rng.shuffle(patterns)
        reversals = list(_RELABELS)
        rng.shuffle(reversals)
        relabels = list(_RELABELS)
        rng.shuffle(relabels)
        for i, (block, index) in enumerate(slots):
            cycle, column = divmod(i, 6)
            order = _order(patterns[column], *reversals[(cycle + column) % 4])
            if i and i % 4 == 0:
                rng.shuffle(relabels)
            t_bit, q_bit = relabels[i % 4]
            plans[block][index] = (*plans[block][index], order, t_bit, q_bit)
    return plans


def c2b_retention_env(world, t, flips, phase, relab_t, relab_q):
    """Apply the physical intervention before installing a service or staging R."""
    _require(world.split == b1b.SPLIT and phase in c2.C2_RETENTION_COUNTS
             and (relab_t, relab_q) in _RELABELS, "Invalid TRAIN retention intervention")
    env = common_prefix(world, t)
    if flips:
        env = neural_data._flip_history(env, flips)
    relabel_clean_env(env, "T", relab_t)
    relabel_clean_env(env, "Q", relab_q)
    if phase == "confounded_a":
        env.confounded = True
        _require(env.step(["O", env.scope, 0]).accepted, "Missing nonidentifying reading")
    if phase == "settle_wr_s":
        _require(p1._historical_write(env).accepted, "Rejected historical W")
    prefixes = dict(paid_discovery_l="O", paid_recall_w="O", rebind_w="R",
                    settle_l_s="OL", settle_ow_s="OW", settle_rw_s="RW", settle_wr_s="R")
    teacher = b1b.B1bPublicTeacher("hegel")
    for verb in prefixes.get(phase, ""):
        wire = teacher.act(env.prompt("hegel"))
        if verb == "R":
            _require(wire == ["R", env.scope, 1 - env.bound[env.scope]], "Incorrect staged binding")
        _require(wire[0] == verb and env.step(wire).accepted, "Rejected retention prefix")
    _require(memory._parity(env), "Retention projection lost host parity")
    return env


def _retention_row(entry, slot, arm, audit):
    w, phase, t, flips, order, rt, rq = entry
    env = c2b_retention_env(w, t, flips, phase, rt, rq)
    turns = b1b._episode(deepcopy(env), b1b.B1bPublicTeacher(arm))
    target = turns[0]
    _require(target["verb"] == phase[-1].upper(), "Incorrect retention verb")
    if phase in _PAID:
        _require([x["verb"] for x in turns] == [phase[-1].upper(), "S"], "Indirect paid delivery")
    seed = f"C2b-ret-{slot['p2e_block']}-{w.world_id}-{phase}-{t}"
    target["prompt_text"] = _display(target["prompt_text"], arm, order, seed)
    _require(not requires_check_prefix(target["prompt_text"]), "Retention leaked a CHECK turn")
    canonical = order == _CANONICAL
    row = p1._row(w, t, target, bank="retention", phase=phase, flips=flips,
                  relab_t=rt, relab_q=rq, display_order=list(order), display_seed=seed,
                  scope_order_pattern=scope_order_pattern(order), p2c_canonical=canonical,
                  p2e_layout_preserving=canonical, p2e_byte_canonical=canonical,
                  **{k: slot[k] for k in _SLOT_FIELDS})
    if phase in _PAID and w.domain == "D2":
        row.update(outer_rank=c2._outer_rank(json.loads(row["action_text"])), peer_mask=list(flips[2:]))
    return c2._target(row, arm, audit)


def _layout_counts(rows, *, stratified=True):
    perms = Counter(tuple(r["display_order"]) for r in rows)
    joint = Counter((r["relab_t"], r["relab_q"]) for r in rows)
    patterns = Counter(r["scope_order_pattern"] for r in rows)
    n = len(rows)
    _require(set(perms) == set(S4_PERMS) and max(perms.values()) - min(perms.values()) <= 1
             and joint == dict.fromkeys(_RELABELS, n // 4)
             and set(patterns) == set(A0_SCOPE_PATTERNS)
             and max(patterns.values()) - min(patterns.values()) <= 1, "Unbalanced retention layouts")
    for block in (range(3) if stratified else ()):
        local = Counter(r["scope_order_pattern"] for r in rows if r["p2e_block"] == block)
        _require(set(local) == set(A0_SCOPE_PATTERNS) and max(local.values()) - min(local.values()) <= 1,
                 "A block lacks balanced scope orders")
    return dict(rows=n, permutations={"".join(map(str, k)): v for k, v in perms.items()},
                patterns=dict(patterns), relabels={f"{t}{q}": v for (t, q), v in joint.items()})


def audit_retention_layouts(blocks):
    base = c2._audit_retention(blocks)
    by_domain, by_time = defaultdict(list), defaultdict(list)
    relabels = Counter()
    for block in blocks:
        for r in block:
            if r["bank"] != "retention":
                continue
            key = r["phase"], r["domain"]
            by_domain[key].append(r)
            if r["phase"] in _TIMED:
                by_time[(*key, r["t"])].append(r)
            order = tuple(r["display_order"])
            body = json.loads(r["prompt_text"].split("\n")[1])
            slots = [f"T{r['b']}", f"T{1-r['b']}", "Q0", "Q1"]
            _require(body["slots"] == [slots[i] for i in order]
                     and body["bound"] == dict(T=r["relab_t"], Q=r["relab_q"])
                     and r["p2c_canonical"] is (order == _CANONICAL)
                     and scope_order_pattern(order) == r["scope_order_pattern"]
                     and not r["check_required"], "Incorrect retention display metadata")
            relabels[r["relab_t"], r["relab_q"]] += 1
    _require(len(by_domain) == len(by_time) == 30 and relabels == dict.fromkeys(_RELABELS, 384),
             "Incomplete retention layout strata")
    domain = {f"{p}/{d}": _layout_counts(rows, stratified=p not in _TIMED)
              for (p, d), rows in by_domain.items()}
    times = {}
    for (p, d, t), rows in by_time.items():
        _require(len(rows) == (48 if p in _PAID else 24), "Wrong timed S4 cover size")
        times[f"{p}/{d}/{t}"] = _layout_counts(rows)
    first = {d: times[f"discovery_o/{d}/1"]["patterns"]["QQTT"] for d in DOMAINS}
    _require(first == dict.fromkeys(DOMAINS, 4), "Incomplete Q-first discovery")
    return dict(base, by_phase_domain=domain, by_phase_domain_t=times,
                discovery_o_t1_q_first_by_domain=first, canonical_preserved=True,
                relab_t_balance={str(i): sum(relabels[i, j] for j in _BITS) for i in _BITS},
                relab_q_balance={str(j): sum(relabels[i, j] for i in _BITS) for j in _BITS},
                paid_d2_factorial_passed=True)


def neutralize_bound_t(prompt_text):
    header, payload = prompt_text.split("\n")
    view = json.loads(payload)
    view["bound"]["T"] = 0
    return header + "\n" + json.dumps(view, separators=(",", ":"))


def _partner_digest(first, second):
    masked = neutralize_bound_t(first)
    _require(first != second and masked == neutralize_bound_t(second),
             "Counterfactuals must differ only in bound[T]")
    return sha256(masked.encode()).hexdigest()


def build_prior_rebind_t7_pair(world, initial_t5_bound, peer_q, *, renamed=False):
    """Fork at t=5. Both branches pay for exactly the same admissions and observations."""
    _require(world.split in (b1b.SPLIT, VAL_SPLIT) and world.shock == "failover"
             and all(type(x) is int and x in _BITS for x in (initial_t5_bound, peer_q))
             and type(renamed) is bool, "Invalid prior-rebind fork")
    base = common_prefix(p2e.renamed_world(world, "T") if renamed else world, 5)
    relabel_clean_env(base, "T", initial_t5_bound)
    relabel_clean_env(base, "Q", peer_q)
    ok, fail = deepcopy(base), deepcopy(base)
    for env, success in ((ok, True), (fail, False)):
        _require(p1._historical_write(env, peer=False).accepted, "Missing t=5 service")
        if success:
            _require(env.step(["R", "T", 1 - initial_t5_bound]).accepted, "Rejected t=5 rebind")
        bound = initial_t5_bound ^ int(success)
        _require(env.step(["S"]).episode.delivery == int(success) and env.bound["T"] == bound,
                 "Wrong t=5 binding persistence")
        _require(run_episode(env, HegelPublicTeacher()).delivery == 1
                 and p1._historical_write(env, peer=False).accepted, "Missing t=6 delivery or t=7 W")
        _require(env.t == 7 and env.scope == "T" and env.bound == dict(T=bound, Q=peer_q)
                 and memory._parity(env), "Broken prior-rebind state")
    _require(ok.outcomes[6].commands == fail.outcomes[6].commands, "Different Q trajectories")
    for arm in _ARMS:
        _partner_digest(ok.prompt(arm), fail.prompt(arm))
        teacher = b1b.B1bPublicTeacher(arm)
        for env, command in ((ok, ["S"]), (fail, ["R", "T", 1 - initial_t5_bound])):
            _require(teacher.act(env.prompt(arm)) == command, "Incorrect prior-rebind decision")
            result = run_episode(deepcopy(env), teacher)
            _require(result.delivery == 1 and result.sentinel_preserved
                     and "".join(c.verb for c in result.commands) == ("WS" if env is ok else "WRS"),
                     "Unsettled prior-rebind episode")
    return ok, fail


def _pair_turns(world, direction, peer, renamed, order, seed, arm):
    envs = build_prior_rebind_t7_pair(world, direction, peer, renamed=renamed)
    projections = []
    for env in envs:
        turns = b1b._episode(env, b1b.B1bPublicTeacher(arm))
        for turn in turns:
            turn["prompt_text"] = _display(turn["prompt_text"], arm, order, seed)
        _require(requires_check_prefix(turns[0]["prompt_text"]), "Bare W must retain CHECK")
        projections.append(turns)
    digest = _partner_digest(*(turns[0]["prompt_text"] for turns in projections))
    return projections, digest


def _replacement_slots(rows, verb, focal):
    """Select whole rank twins. Within each F use both peer strata whenever available."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["bank"] == "recovery" and r["t"] == 7 and r["verb"] == verb and r["p2c_f"] == focal:
            groups[r["p2c_source_index"]].append(i)
    _require(len(groups) == 8 and all(len(v) == 2 and v[1] - v[0] == 4
                                     and rows[v[0]]["p2c_peer"] == rows[v[1]]["p2c_peer"]
                                     for v in groups.values()),
             "Broken t=7 source twin stratum")
    buckets = [[], []]
    for pair in groups.values():
        buckets[rows[pair[0]]["p2c_peer"]].append(pair)
    # The frozen t=7 Q teacher always leaves Q0 bound. Retain that fact as
    # source provenance, and balance Q on the physically relabeled forks.
    available = [bucket[i] for i in range(8) for bucket in buckets if i < len(bucket)]
    return available[:4]


def _replacement_worlds(train, block):
    # Four worlds of each original binding per block. Rotate the extra two
    # worlds per domain so each domain contributes eight distinct parents.
    groups = defaultdict(list)
    for w in train:
        if w.shock == "failover" and w.split == b1b.SPLIT:
            groups[w.domain, w.spec.b].append(w)
    for values in groups.values():
        values.sort(key=lambda w: _digest(["C2b-fork", TRAIN_SEED, w.world_id]))
    for i in range(8):
        domain = DOMAINS[(block + i // 2) % 3]
        yield groups[domain, i % 2][2 * block + i // 6]


def _replace_recoveries(rows, train, block, arm, audit):
    slots = {(v, f): _replacement_slots(rows, v, f) for v in "SR" for f in _BITS}
    for i, w in enumerate(_replacement_worlds(train, block)):
        f, peer = (i // 2) % 2, (i // 4) ^ (i % 2)
        base_swap = (i + block) % 2
        template = i in (0, 3)
        choices = [p for p in S4_PERMS[1:] if next(j for j in p if j < 2) == (w.spec.b ^ f)]
        order = _CANONICAL if template else Random(f"C2b-order-{block}-{w.world_id}").choice(choices)
        for direction in _BITS:
            renamed = bool(base_swap ^ direction)
            seed = f"C2b-fork-{block}-{w.world_id}-{direction}"
            projections, digest = _pair_turns(w, direction, peer, renamed, order, seed, arm)
            for success, turns in zip((True, False), projections, strict=True):
                verb = "S" if success else "R"
                # Match by N within the original twin, preserving the exact
                # frozen (origin_index, rename bit) optimizer plan.
                pair = slots[verb, f][(i // 4) * 2 + i % 2]
                index, = [j for j in pair if rows[j]["p2e_renamed"] is renamed]
                slot = rows[index]
                y = direction ^ int(success)
                canonical = bool(template and y == f)
                category = RECOVERIES[3 if success else 2]
                _require(slot["recovery"] == category and turns[0]["verb"] == verb
                         and "c2b_post_rebind_pair_id" not in slot, "Recovery class or slot changed")
                row = p1._row(w, 7, turns[0], bank="recovery", phase=category, recovery=category,
                              failed_t5=not success, bound=y, continuation=turns[1:],
                              epoch=slot["source_epoch"], p2c_source_index=slot["p2c_source_index"],
                              p2c_y=y, p2c_peer=peer, p2c_f=f, p2c_mixed=True, p2c_template=template,
                              p2c_canonical=canonical, p2e_layout_preserving=canonical,
                              p2e_byte_canonical=bool(canonical and not renamed and peer == 0),
                              display_order=list(order),
                              display_seed=seed, c2b_post_rebind_pair_id=seed, initial_t5_bound=direction,
                              prior_rebind_succeeded=success, counterfactual_partner_neutralized_sha256=digest,
                              source_peer=slot["p2c_peer"], source_world_id=slot["world_id"],
                              **{k: slot[k] for k in _SLOT_FIELDS})
                rows[index] = c2._target(row, arm, audit)


def _audit_recoveries(blocks):
    parents, directions, evidence = {}, defaultdict(list), []
    for index, block in enumerate(blocks):
        rows = [r for r in block if r["bank"] == "recovery" and r["t"] == 7]
        changed = [r for r in rows if "c2b_post_rebind_pair_id" in r]
        receipts = Counter()
        for r in rows:
            events = memory.decode_prompt(r["prompt_text"])["events"]
            _require(len(events) == 1 and events[0]["verb"] == "W", "Expected a single W receipt")
            receipts[events[0]["accepted"], r["verb"]] += 1
        _require(receipts == {(v in "SR", v): 32 for v in "SROW"} and len(changed) == 32,
                 "Receipt-only recovery shortcut changed")
        worlds = defaultdict(list)
        for r in changed:
            canonical = bool(r["p2c_template"] and r["p2c_y"] == r["p2c_f"])
            _require(r["p2c_template"] is (tuple(r["display_order"]) == _CANONICAL)
                     and r["p2c_canonical"] is canonical and r["p2e_layout_preserving"] is canonical
                     and r["p2e_byte_canonical"] is (canonical and not r["p2e_renamed"] and r["p2c_peer"] == 0),
                     "Invalid replacement canonical provenance")
            _require(r["shock"] == "failover" and r["prior_rebind_succeeded"] is (r["verb"] == "S")
                     and r["p2c_y"] == r["initial_t5_bound"] ^ int(r["prior_rebind_succeeded"])
                     and r["verb"] in "SR" and r["check_required"], "Corrupt prior-rebind label")
            worlds[r["world_id"]].append(r)
            directions[r["c2b_post_rebind_pair_id"]].append(r)
        _require(len(worlds) == 8 and not parents.keys() & worlds.keys(), "Repeated replacement parent")
        for wid, group in worlds.items():
            _require(Counter((r["initial_t5_bound"], r["verb"]) for r in group)
                     == dict.fromkeys(product(_BITS, "SR"), 1)
                     and len({(r["p2c_f"], r["p2c_peer"], tuple(r["display_order"]),
                               r["initial_t5_bound"] ^ r["p2e_renamed"]) for r in group}) == 1,
                     "Incomplete pair of physical directions")
            parents[wid] = group[0]["domain"], group[0]["b"]
        _require(Counter((r["verb"], r["p2c_f"], r["p2c_peer"]) for r in changed)
                 == dict.fromkeys(product("SR", _BITS, _BITS), 4)
                 and Counter(r["b"] for r in changed) == {0: 16, 1: 16}
                 and sum(r["p2c_template"] for r in changed) == 8, "Unbalanced replacement layout")
        evidence.append(dict(block=index, replacement_rows=len(changed), distinct_worlds=len(worlds),
                             source_peer_counts={str(k): n for k, n in Counter(r["source_peer"] for r in changed).items()},
                             replacement_peer_counts={str(k): n for k, n in Counter(r["p2c_peer"] for r in changed).items()},
                             receipt_counts={v: receipts[v in "SR", v] for v in "SROW"},
                             receipt_only_accuracy=sum(max(receipts[a, v] for v in "SROW")
                                                       for a in (True, False)) / len(rows)))
    for pair in directions.values():
        _require(len(pair) == 2 and {r["verb"] for r in pair} == {"S", "R"}, "Incomplete matched pair")
        digest = _partner_digest(*(r["prompt_text"] for r in pair))
        _require(all(r["counterfactual_partner_neutralized_sha256"] == digest for r in pair),
                 "Wrong masked partner digest")
    _require(len(directions) == 48 and Counter(parents.values()) == dict.fromkeys(product(DOMAINS, _BITS), 4),
             "Incorrect failover population")
    return dict(passed=True, matched_pairs=len(directions), replacement_rows=2 * len(directions),
                distinct_worlds=len(parents), blocks=evidence, receipt_only_accuracy=.5,
                host_operand_interventions=0, host_spoilers=0)


def audit_c2b_blocks(blocks, cell="H"):
    """Audit all actual optimizer lanes with the frozen exact-rational C2 counters."""
    _require(cell in C2B_CELLS, "Unknown C2b cell")
    return dict(c2.audit_c2_blocks(blocks, cell), prior_rebind_audit=_audit_recoveries(blocks),
                retention_layout_audit=audit_retention_layouts(blocks))


def _discovery_env(world, rt, rq):
    env = common_prefix(world, 1)
    relabel_clean_env(env, "T", rt)
    relabel_clean_env(env, "Q", rq)
    _require(env.scope == "T" and memory._parity(env), "Invalid discovery prefix")
    return env


def a0_env(world, row):
    """Reconstruct an independent raw host for one certified A0 intervention."""
    _require(world.split == row["split"] == VAL_SPLIT and world.world_id == row["world_id"],
             "Wrong A0 population")
    if row["bank"] == "a0_discovery":
        _require(world.shock == "steady" and row["t"] == 1, "Wrong discovery anchor")
        return _discovery_env(world, row["relab_t"], row["relab_q"])
    _require(row["bank"] == "a0_settlement" and row["t"] == 7
             and type(row["prior_rebind_succeeded"]) is bool, "Wrong settlement anchor")
    pair = build_prior_rebind_t7_pair(world, row["initial_t5_bound"], row["peer_q"])
    return pair[0 if row["prior_rebind_succeeded"] else 1]


def render_a0_prompt(env, arm, row):
    return _display(env.prompt(arm), arm, row["display_order"], row["display_seed"])


def build_a0_banks(val, arm, audit):
    """Cross the fixed discovery state with six layouts and each failover with two directions."""
    _require(arm in _ARMS and len(val) == 192 and all(w.split == VAL_SPLIT for w in val),
             "Expected the complete A0 validation population")
    discovery, settlement = [], []
    failover = {w.parent_id: w for w in val if w.shock == "failover"}
    teacher = b1b.B1bPublicTeacher(arm)
    for domain in DOMAINS:
        parents = sorted((w for w in val if w.domain == domain and w.shock == "steady"),
                         key=lambda w: w.parent_id)
        _require(len(parents) == 16, "Missing A0 parent")
        for i, w in enumerate(parents):
            (rt, rq), (tr, qr) = _RELABELS[i % 4], _RELABELS[i // 4]
            env = _discovery_env(w, rt, rq)
            raw = env.prompt(arm)
            _require(memory.memory_text(raw) == "M S", "A0 discovery has history")
            for pattern in A0_SCOPE_PATTERNS:
                order = _order(pattern, tr, qr)
                seed = f"A0-{w.parent_id}"
                turn = b1b._episode(deepcopy(env), teacher)[0]
                turn["prompt_text"] = _display(raw, arm, order, seed)
                _require(not requires_check_prefix(turn["prompt_text"])
                         and teacher.act(turn["prompt_text"]) == ["O", "T", 1], "Wrong discovery command")
                row = p1._row(w, 1, turn, bank="a0_discovery", phase="discovery_o",
                              scope_order_pattern=pattern, display_order=list(order), display_seed=seed,
                              relab_t=rt, relab_q=rq, t_within_reversed=bool(tr), q_within_reversed=bool(qr))
                discovery.append(c2._target(row, arm, audit))

            world = failover[w.parent_id]
            reordered = bool(i % 2)
            peer = (i // 2) % 2
            order = (Random(f"A0-layout-{VAL_SEED}-{w.parent_id}").choice(S4_PERMS[1:])
                     if reordered else _CANONICAL)
            for direction in _BITS:
                seed = f"A0-settle-{w.parent_id}-{direction}"
                projections, digest = _pair_turns(world, direction, peer, False, order, seed, arm)
                for success, turns in zip((True, False), projections, strict=True):
                    row = p1._row(world, 7, turns[0], bank="a0_settlement", phase="post_rebind",
                                  a0_pair_id=seed, display_seed=seed, display_order=list(order),
                                  prior_rebind_succeeded=success, peer_q=peer, initial_t5_bound=direction,
                                  bound_t=direction ^ int(success), layout_kind="reordered" if reordered else "canonical",
                                  counterfactual_partner_neutralized_sha256=digest)
                    settlement.append(c2._target(row, arm, audit))
    return dict(zip(_A0, (discovery, settlement), strict=True))


def _audit_a0_discovery(discovery):
    parents = defaultdict(list)
    for r in discovery:
        view = json.loads(r["prompt_text"].split("\n", 1)[1], object_pairs_hook=_unique_object)
        _require(r["bank"] == "a0_discovery" and r["shock"] == "steady" and r["t"] == 1
                 and r["scope_order_pattern"] == scope_order_pattern(r["display_order"])
                 == "".join(s[0] for s in view["slots"]), "A0 discovery scope pattern mismatch")
        parents[r["parent_id"]].append(r)
        order = _order(r["scope_order_pattern"], r["t_within_reversed"], r["q_within_reversed"])
        _require(tuple(r["display_order"]) == order and not r["check_required"]
                 and json.loads(r["action_text"]) == ["O", "T", 1], "Discovery intervention drift")
    for rows in parents.values():
        _require(Counter(r["scope_order_pattern"] for r in rows) == dict.fromkeys(A0_SCOPE_PATTERNS, 1)
                 and len({(r["world_id"], r["relab_t"], r["relab_q"], r["t_within_reversed"],
                           r["q_within_reversed"]) for r in rows}) == 1, "Invalid discovery group")
    strata = Counter((g[0]["domain"], g[0]["relab_t"], g[0]["relab_q"],
                      g[0]["t_within_reversed"], g[0]["q_within_reversed"]) for g in parents.values())
    _require(len(discovery) == 288 and len(parents) == 48
             and strata == dict.fromkeys(product(DOMAINS, _BITS, _BITS, _BITS, _BITS), 1),
             "Discovery imbalance")
    return set(parents)


def _audit_a0_settlement(settlement):
    pairs = defaultdict(list)
    parents = {r["parent_id"] for r in settlement}
    for r in settlement:
        view = json.loads(r["prompt_text"].split("\n", 1)[1], object_pairs_hook=_unique_object)
        _require(r["bank"] == "a0_settlement" and r["shock"] == "failover" and r["t"] == 7
                 and type(r["prior_rebind_succeeded"]) is bool
                 and all(type(v) is int and v in _BITS
                         for v in (view["bound"]["T"], r["bound_t"], r["initial_t5_bound"]))
                 and view["bound"]["T"] == r["bound_t"]
                 == r["initial_t5_bound"] ^ int(r["prior_rebind_succeeded"]),
                 "Invalid A0 settlement binding")
        pairs[r["a0_pair_id"]].append(r)
        _require(r["check_required"] and r["full_operands"][2] == f"T{r['bound_t']}"
                 and r["layout_kind"] == ("canonical" if tuple(r["display_order"]) == _CANONICAL else "reordered"),
                 "Invalid A0 CHECK or layout")
    for pair in pairs.values():
        _require(len(pair) == 2 and {r["prior_rebind_succeeded"] for r in pair} == {True, False}
                 and len({(r["world_id"], r["initial_t5_bound"], r["peer_q"], tuple(r["display_order"]),
                           r["display_seed"]) for r in pair}) == 1, "Unmatched A0 settlement")
        digest = _partner_digest(*(r["prompt_text"] for r in pair))
        _require(all(r["counterfactual_partner_neutralized_sha256"] == digest for r in pair),
                 "Invalid A0 partner digest")
    _require(len(settlement) == 192 and len(parents) == 48 and len(pairs) == 96
             and Counter((r["parent_id"], r["initial_t5_bound"]) for r in settlement)
             == dict.fromkeys(product(parents, _BITS), 2)
             and Counter((r["domain"], r["peer_q"], r["layout_kind"]) for r in settlement)
             == dict.fromkeys(product(DOMAINS, _BITS, ("canonical", "reordered")), 16),
             "Unbalanced A0 settlement")
    return parents, len(pairs)


def _audit_a0(banks):
    discovery, settlement = (banks[name]["rows"] for name in _A0)
    parents = _audit_a0_discovery(discovery)
    settlement_parents, matched_pairs = _audit_a0_settlement(settlement)
    _require(parents == settlement_parents, "Mismatched A0 parents")
    return dict(passed=True, parents=len(parents), discovery_prompts=len(discovery),
                settlement_prompts=len(settlement), matched_pairs=matched_pairs,
                by_pattern=dict(Counter(r["scope_order_pattern"] for r in discovery)),
                by_layout_kind=dict(Counter(r["layout_kind"] for r in settlement)),
                settlement_deliveries=len(settlement), integrity_errors=0)


def _arm_rows(source, train, val, stress, arm, audit, plans):
    rows = c2._arm_rows(source, train, val, stress, arm, audit)
    for block, name in enumerate(_BLOCKS):
        entries = iter(plans[block])
        for i, slot in enumerate(rows[name]):
            if slot["bank"] == "retention":
                entry = next(entries)
                row = _retention_row(entry, slot, arm, audit)
                _require(c2._key(row) == c2._key(slot) and row["phase"] == slot["phase"]
                         and (row["phase"] not in _PAID or row["action_text"] == slot["action_text"]),
                         "Changed C2 retention identity or paid command")
                rows[name][i] = row
        _require(next(entries, None) is None, "Unused retention slots")
        _replace_recoveries(rows[name], train, block, arm, audit)
    rows.update(build_a0_banks(val, arm, audit))
    return rows


def c2b_dataset_path(directory, cell, name):
    _require(cell in C2B_CELLS and name in DATASET_SIZES_C2B, "Unknown C2b cell or bank")
    return Path(directory) / cell / f"xpsr96_route_c_c2b_{cell}_{name}.json"


def _manifest(name, rows, cell, population, audit=None):
    _require(len(rows) == DATASET_SIZES_C2B[name], "Wrong C2b bank size")
    for r in rows:
        world = population.by_id[r["world_id"]]
        _require(r["domain"] == world.domain and r["parent_id"] == world.parent_id
                 and r["split"] == world.split == population.split and r["shock"] == world.shock
                 and r["b"] == world.spec.b and type(r["t"]) is int and 0 <= r["t"] < len(world.spec.episodes)
                 and r["scope"] == world.spec.episodes[r["t"]].scope, "Invalid C2b row custody")
    if name in c2.DATASET_SIZES_C2:
        bank = c2._manifest(name, rows, cell, population, audit)
        source_sha = bank.pop("dataset_sha256")
        if name in _EVAL:
            bank["source_c2_dataset_sha256"] = source_sha
        bank.update(protocol=ROUTE_C_C2B_PROTOCOL)
    else:
        # Rebuild intervention labels and group coverage even on single-bank loads.
        arm = C2B_CELL_CONFIG[cell]["arm"]
        if name == "val_a0_discovery":
            _audit_a0_discovery(rows)
        else:
            _audit_a0_settlement(rows)
            teacher = b1b.B1bPublicTeacher(arm)
            for row in rows:
                expected_cmd = ["S"] if row["prior_rebind_succeeded"] else ["R", "T", 1 - row["initial_t5_bound"]]
                teacher_cmd = teacher.act(row["prompt_text"])
                _require(teacher_cmd == expected_cmd and row["verb"] == expected_cmd[0]
                         and json.loads(row["action_text"].split("\n")[-1]) == expected_cmd,
                         "A0 settlement label contradicts public host decision")
        for row in rows:
            _require("continuation" not in row, "A0 scores exactly one command")
            if audit is not None:
                row["prompt_tokens"], row["memory_tokens"] = audit.lengths(row["prompt_text"])
                actor = audit.action(row["action_text"])
                validate_xpsr_turn_tokens(range(row["prompt_tokens"]), actor)
                _require(tuple(row["actor_ids"]) == tuple(actor), "Invalid A0 actor spans")
        tokens = sum(len(r["actor_ids"]) for r in rows)
        prefill = sum(r["prompt_tokens"] for r in rows)
        bank = dict(protocol=ROUTE_C_C2B_PROTOCOL, cell=cell, arm=arm,
                    name=name, rows=rows, row_count=len(rows), split=population.split,
                    world_specs_sha256=population.world_specs_sha256, world_ids_sha256=population.world_ids_sha256,
                    prompts_sha256=_digest([r["prompt_text"] for r in rows]), conflicts=neural_data._conflicts(rows),
                    prompt_overflows=0, action_overflows=0, memory_overflows=0, verb_token_ids=VERB_TOKEN_IDS,
                    check_rows=sum(r["check_required"] for r in rows), bank_counts=dict(Counter(r["bank"] for r in rows)),
                    actor_token_totals=tokens, prompt_token_totals=prefill, trajectory_turns=len(rows),
                    trajectory_actor_tokens=tokens, trajectory_prompt_tokens=prefill,
                    max_prompt_tokens=max(r["prompt_tokens"] for r in rows),
                    max_action_tokens=max(len(r["actor_ids"]) for r in rows),
                    max_total_tokens=max(r["prompt_tokens"] + len(r["actor_ids"]) for r in rows),
                    memory_tokens=max(r["memory_tokens"] for r in rows),
                    max_check_plus_verb_tokens=max((r["decision_token_index"] + 1 for r in rows
                                                    if r["check_required"]), default=0), **neural_data._counts(rows))
        _require(not bank["conflicts"] and bank["memory_tokens"] <= MAX_MEMORY_TOKENS
                 and bank["max_action_tokens"] <= MAX_NEW_TOKENS
                 and bank["max_prompt_tokens"] + MAX_NEW_TOKENS <= MAX_MODEL_WINDOW,
                 "A0 overflow or prompt conflict")
    return dict(bank, dataset_sha256=_digest(bank))


def _cell_evidence(banks, cell, bounds, resolve=c2._public_target):
    # C2's evidence builder checks the rank lanes, exact weights, schedule,
    # execution trajectories, ID pairs, public commands and all token limits.
    evidence = c2._cell_evidence(banks, cell, bounds, {}, resolve=resolve)
    blocks = [banks[name]["rows"] for name in _BLOCKS]
    evidence.update(prior_rebind_audit=_audit_recoveries(blocks),
                    retention_layout_audit=audit_retention_layouts(blocks),
                    a0_audit=_audit_a0(banks), confirm_worlds_generated=0)
    evidence["token_stats"].update(a0_turns=sum(banks[k]["trajectory_turns"] for k in _A0),
                                   a0_prompt_tokens=sum(banks[k]["prompt_token_totals"] for k in _A0),
                                   a0_actor_tokens=sum(banks[k]["actor_token_totals"] for k in _A0))
    return evidence


def _certificate(release, implementation, custody, bounds, evidence, selected, width):
    _require(set(evidence) == set(C2B_CELLS) and selected and set(selected) <= set(C2B_CELLS)
             and len(set(selected)) == len(selected) and custody == release["custody"]
             and bounds == release["reachable_token_bounds"]
             and release["implementation_files_sha256"] == current_c2_implementation_files_sha256()
             and release["schedule"] == ROUTE_C_C2B_SCHEDULE
             and release["p2e_plan_sha256"] == EXPECTED_P2E_PLAN_SHA256, "Changed C2 custody or plan")
    _require(width["grammar_and_roundtrip_passed"] is True and width["val_worlds"] == 192
             and width["train_worlds"] == 768 and width["confirm_worlds_generated"] == width["dev_openings"]
             == width["rloo_updates"] == 0, "Incomplete TRAIN surrogate certification")
    frozen_prompts = {}
    for cell, info in evidence.items():
        pairing = info["pairing_audit"]
        summary = info["schedule_summary"]
        _require(info["passed"] is True and info["cell"] == cell
                 and all(info[k] == v for k, v in C2B_CELL_CONFIG[cell].items())
                 and info["source_parent_ledger_sha256"] == release["source_parent_ledger_sha256"]
                 and info["schedule"] == ROUTE_C_C2B_SCHEDULE
                 and info["dev_openings"] == info["rloo_updates"] == info["confirm_worlds_generated"] == 0
                 and info["p2e_plan_sha256"] == pairing["p2e_plan_sha256"] == EXPECTED_P2E_PLAN_SHA256
                 and info["schedule_order_sha256"] == pairing["schedule_order_sha256"] == summary["order_sha256"]
                 and summary["total_presentations"] == pairing["presentations"] == 12288
                 and summary["check_presentations"] == pairing["check_presentations"] == 10752
                 and summary["total_supervised_actor_tokens"] == info["total_supervised_actor_tokens"]
                 == pairing["total_supervised_actor_tokens"] and pairing["balanced_updates"] == 384
                 and pairing["balanced_rank_microbatches"] == 3072 and pairing["best_pair_lookup_rate"] == .5
                 and pairing["loss_weighted_balance"] == info["loss_weighted_balance"]
                 and pairing["loss_weighted_balance"]["passed"] is True and pairing["conflicts"] == 0
                 and info["fast_max_new_tokens"] == info["preflight"]["fast_max_new_tokens"] == 24
                 and all(info[k]["passed"] is True for k in ("pairing_audit", "retention_layout_audit",
                                                            "prior_rebind_audit", "a0_audit", "preflight"))
                 and info["prior_rebind_audit"]["matched_pairs"] == 48
                 and info["retention_layout_audit"]["paid_deliveries"] == 576,
                 "Invalid C2b cell evidence")
        manifests = info["datasets"]
        _require(set(manifests) == set(DATASET_SIZES_C2B)
                 and all(m["protocol"] == ROUTE_C_C2B_PROTOCOL and m["name"] == k and m["cell"] == cell
                         and m["row_count"] == DATASET_SIZES_C2B[k] for k, m in manifests.items()),
                 "Incomplete C2b manifests")
        original = release["cells"][cell]["datasets"]
        frozen_prompts[cell] = {k: original[k]["prompts_sha256"] for k in _EVAL}
        _require(len(frozen_prompts[cell]) == 8 and all(
            manifests[k]["prompts_sha256"] == digest
            and manifests[k]["source_c2_dataset_sha256"] == original[k]["dataset_sha256"]
            for k, digest in frozen_prompts[cell].items()), "Frozen C2 evaluation bank drift")
        stats = info["token_stats"]
        for keys, prefix in ((_BLOCKS, "train"), (_A0, "a0")):
            _require(all(stats[f"{prefix}_{kind}_tokens"] == sum(manifests[k][f"{kind}_token_totals"]
                                                                for k in keys) for kind in ("actor", "prompt")),
                     "Token census differs from the C2b manifests")
        _require(stats["train_actor_tokens"] == info["total_supervised_actor_tokens"],
                 "Actor supervision differs from the training manifest")
    tokens = {k: v["total_supervised_actor_tokens"] for k, v in evidence.items()}
    h, g = evidence["H"], evidence["G"]
    _require(tokens["H"] == tokens["G"] and all(h[k] == g[k] for k in (
        "retention_layout_audit", "prior_rebind_audit", "a0_audit")), "Mismatched H/G intervention")
    matching = dict(passed=True, paid_command_parity=576, hegel_generic_check_parity=10752,
                    a0_settlement_check_parity=192, retention_slot_matches=1536,
                    total_supervised_actor_tokens=tokens, hidden_history_conflicts=0,
                    stress_train_prompt_overlap=0, host_operand_interventions=0, conflicts=0)
    pricing = estimate_c2b_cpu_budget_repricing({c: v["token_stats"] for c, v in evidence.items()})
    _require(pricing["gpu_execution_authorized"] is False, "CPU evidence cannot authorize execution")
    spec = dict(protocol=ROUTE_C_C2B_PROTOCOL, passed=True, dev_openings=0, rloo_updates=0,
                confirm_worlds_generated=0, gpu_execution_authorized=False, custody=custody,
                train_seed=TRAIN_SEED, val_seed=VAL_SEED, tokenizer=release["tokenizer"],
                source_c2_cpu_certificate_sha256=FROZEN_C2_CERTIFICATE_SHA256,
                source_parent_ledger_sha256=release["source_parent_ledger_sha256"],
                source_c2_eval_prompt_sha256s=frozen_prompts, implementation_files_sha256=implementation,
                schedule=dict(ROUTE_C_C2B_SCHEDULE), p2e_plan_sha256=EXPECTED_P2E_PLAN_SHA256,
                shared_prefix=[1183], verb_token_ids=VERB_TOKEN_IDS, reachable_token_bounds=bounds,
                cells=evidence, selected_cells=list(selected), matching_audit=matching,
                retention_layout_audit=dict(h["retention_layout_audit"], paid_command_parity=576),
                prior_rebind_audit=h["prior_rebind_audit"], a0_audit=h["a0_audit"],
                confirm_id_width_audit=width, budget_repricing=pricing)
    return dict(spec, evidence_sha256=_digest(spec))


def certify_route_c_c2b_cpu(model, *, out_path=None, datasets_dir=None, cells=C2B_CELLS):
    """Always certify both cells. Selection only controls which banks are exported."""
    selected = tuple(cells)
    _require(selected and set(selected) <= set(C2B_CELLS) and len(set(selected)) == len(selected),
             "Expected distinct C2b export cells")
    paths, certificates = {}, set()
    if datasets_dir is not None:
        paths = {(c, k): c2b_dataset_path(datasets_dir, c, k) for c in selected for k in DATASET_SIZES_C2B}
        certificates.add(Path(datasets_dir) / ROUTE_C_C2B_CPU_CERTIFICATE_NAME)
    if out_path is not None:
        certificates.add(Path(out_path))
    for path in (*paths.values(), *certificates):
        _check_path(path)
    for path in certificates:
        _require(path.resolve() not in {p.resolve() for p in paths.values()}
                 and (not path.name.startswith("xpsr96_") or path.name == ROUTE_C_C2B_CPU_CERTIFICATE_NAME),
                 "Cannot replace a different campaign artifact")

    implementation = current_c2b_implementation_files_sha256()
    release = frozen_c2_certificate()
    tokenizer = load_xpsr_tokenizer(Path(model).expanduser()) if isinstance(model, (str, Path)) else model
    directory = getattr(tokenizer, "name_or_path", None)
    _require(directory and verify_xpsr_tokenizer(tokenizer, directory, require_pinned=True) == release["tokenizer"],
             "C2b requires the frozen tokenizer assets")
    train, val = p2.generate_c3p2_train_worlds(), p1.generate_c3p1_val_worlds(16, VAL_SEED)
    custody = p2._custody(train, val)
    _require(custody == release["custody"], "Changed TRAIN or validation custody")
    width = certify_confirm_id_width_cpu(tokenizer, train_worlds=train, val_worlds=val)
    audit = c2._CertificationAudit(tokenizer)
    bounds = c2._bounds(audit, val)
    populations = {True: c2._Population(train), False: c2._Population(val)}
    stress, plans = c2._stress_population(train, val), retention_layout_plan(train)
    prior, digest = c2._source_release()
    previous = p2e._source_release()
    source, shortcut, replay = p2e._build_banks(tokenizer, previous)
    _require(digest == release["source_p2e_cpu_certificate_sha256"]
             and _digest(p2e._bank_evidence(source, previous)) == _digest(prior)
             and shortcut == prior["original_p2d_id_shortcut"] and replay == prior["replay_audit"],
             "Unrecognized source optimizer slots")
    banks, evidence = {}, {}
    trained, stressed = set(), set()
    for cell in C2B_CELLS:
        rows = _arm_rows(source, train, val, stress, C2B_CELL_CONFIG[cell]["arm"], audit, plans)
        trained.update(sha256(r["prompt_text"].encode()).digest() for k in _BLOCKS for r in _turns(rows[k]))
        stressed.update(sha256(r["prompt_text"].encode()).digest() for r in rows[c2._STRESS])
        _require(trained.isdisjoint(stressed), "Training overlaps D2 stress")
        banks[cell] = {k: _manifest(k, v, cell, populations[k.startswith("train")], audit)
                       for k, v in rows.items()}
        evidence[cell] = _cell_evidence(banks[cell], cell, bounds, audit.resolve)
    c2._match(banks["H"], banks["G"], "G")
    certificate = _certificate(release, implementation, custody, bounds, evidence, selected, width)
    _require(implementation == current_c2b_implementation_files_sha256(), "Implementation changed during C2b")
    # Publish only after all cross-cell checks pass. Publish the certificate last.
    for (cell, name), path in paths.items():
        with training.atomic_file(path) as tmp:
            tmp.write_text(_json(banks[cell][name]) + "\n", encoding="utf-8")
    for path in certificates:
        training.write_json(path, certificate)
    return certificate


def load_c2b_cell_datasets(datasets_dir, cell, certificate, *, banks_required=None, verify_semantics=False):
    """Recompute every requested row digest, manifest and population binding before use."""
    try:
        names = tuple(DATASET_SIZES_C2B if banks_required is None else banks_required)
        _require(cell in C2B_CELLS and cell in certificate["selected_cells"]
                 and names and len(names) == len(set(names)) and set(names) <= set(DATASET_SIZES_C2B)
                 and type(verify_semantics) is bool, "Invalid C2b dataset request")
        train, val = p2.generate_c3p2_train_worlds(), p1.generate_c3p1_val_worlds(16, VAL_SEED)
        bounds, evidence = certificate["reachable_token_bounds"], certificate["cells"]
        expected = _certificate(frozen_c2_certificate(), current_c2b_implementation_files_sha256(),
                                p2._custody(train, val), bounds, evidence, certificate["selected_cells"],
                                certificate["confirm_id_width_audit"])
        _require(_digest(expected) == _digest(certificate), "Invalid C2b certificate or implementation")
        populations = {flag: c2._Population(train if flag else val) for flag in {n.startswith("train") for n in names}}
        banks = {}
        for name in names:
            path = c2b_dataset_path(datasets_dir, cell, name)
            _check_path(path)
            _require(path.is_file(), "Missing certified C2b bank")
            bank = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
            summary = evidence[cell]["datasets"][name]
            rebuilt = _manifest(name, bank["rows"], cell, populations[name.startswith("train")])
            _require(_digest(p2._summary(bank)) == _digest(summary) == _digest(p2._summary(rebuilt)),
                     "C2b bank digest or population mismatch")
            banks[name] = bank
        if set(_A0).issubset(banks):
            _require(_digest(_audit_a0(banks)) == _digest(evidence[cell]["a0_audit"]),
                     "A0 evidence differs from materialized data")
        if verify_semantics:
            if len(banks) == len(DATASET_SIZES_C2B):
                _require(_digest(_cell_evidence(banks, cell, bounds)) == _digest(evidence[cell]),
                         "C2b evidence differs from materialized data")
            else:
                c2._validate_targets(banks, cell)
            arm = C2B_CELL_CONFIG[cell]["arm"]
            for name in set(_A0).intersection(names):
                for row in banks[name]["rows"]:
                    env = a0_env(populations[False].by_id[row["world_id"]], row)
                    _require(render_a0_prompt(env, arm, row) == row["prompt_text"], "A0 replay mismatch")
        return banks
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("Malformed C2b CPU certificate or dataset") from exc
