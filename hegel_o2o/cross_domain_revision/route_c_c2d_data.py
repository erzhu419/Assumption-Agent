"""Matched C2d optimizer rows and held-out transformations of the same 192 TRAIN parents."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from itertools import chain, combinations, product
import json
from pathlib import Path
from random import Random
import re

from .. import _g1_training as training
from . import check_grammar_v2 as grammar, domain_views as views, memory
from . import route_c_c2c_data as old, route_c_c2d_protocol as protocol
from .k352_eval_protocol import enforce_k352_token_bounds
from .neural_data import _digest, _json
from .neural_protocol import _unique_object, load_xpsr_tokenizer, verify_xpsr_tokenizer
from .neutral_env import NeutralRevisionEnv, run_episode
from .route_b_data import B1bPublicTeacher, SPLIT
from .route_c_c2c_data import (
    S4_PERMS, SyntheticTokenizer, TRAIN_WORLD_SPECS_SHA256, _AUDIT, _BINDINGS, _BLOCKS,
    _CANARY, _CANARY_COUNTS, _MASKS, canary_batches, render_prompt,
)
from .route_c_p2c_data import _check_path, _require, relabel_clean_env
from .route_c_p2d_data import _turns
from .types import DOMAINS

C2D_FIT_SYNTHETIC_ALIASES = (("KA_2", "KB_2"), ("NA_2", "NB_2"))
C2D_CANARY_SYNTHETIC_ALIASES = (("DA_4", "DB_4"), ("EA_4", "EB_4"))
C2D_AUDIT_SYNTHETIC_ALIASES = (("PA_3", "PB_3"), ("SA_3", "SB_3"), ("WA_3", "WB_3"))
_FIT_SEED = "C2d-TRAIN-fit-v1"
_CANARY_SEED = "C2d-TRAIN-canary-timing-v1"
_AUDIT_SEED = "C2d-TRAIN-hidden-v1"
_ALIASES = {_FIT_SEED: C2D_FIT_SYNTHETIC_ALIASES, _CANARY_SEED: C2D_CANARY_SYNTHETIC_ALIASES,
            _AUDIT_SEED: C2D_AUDIT_SYNTHETIC_ALIASES}
DATASET_SIZES_C2D = {**old.DATASET_SIZES_C2C, **dict.fromkeys(_BLOCKS, 6400)}
_GROUP = dict(missing_focal_ols=16, obs_only_ows=16, missing_peer_and_renewed_ws=16,
              routing_cubes=32, post_r_full_w=8, settlement_s_rs=8)
_SLOTS = ("T0", "T1", "Q0", "Q1")
_LAYOUTS = ("std", "reord")


def train_worlds():
    train = old.train_worlds()
    reserved = {s for w in train for s in w.spec.units} | set("JZNK")
    reserved.update(chain.from_iterable(old.c2.C2_D2_STRESS_UNIT_PAIRS + old.C2C_TRAIN_SYNTHETIC_ALIASES
                                        + old.C2C_AUDIT_SYNTHETIC_ALIASES))
    pairs = list(chain.from_iterable(_ALIASES.values()))
    symbols = set(chain.from_iterable(pairs))
    _require(len({w.parent_id for w in train}) == 192 and len(symbols) == 14 and reserved.isdisjoint(symbols)
             and not any(re.match(r"CL|CM|[UV][01]$|[XYLM]0_[01]$", s) for s in symbols),
             "C2d parent or unit namespace collision")
    for domain in DOMAINS:
        param = next(w.spec.parameters[0] for w in train if w.domain == domain)
        for pair in pairs:
            for units in (pair, pair[::-1]):
                program = views.make_program(domain, param, units)
                _require(views.downstream(domain, param, units, program, 7), "Unrenderable C2d domain aliases")
    return train


def _exposed_keys(plans):
    # Exclude either physical dependency pair even if the values or slot order change.
    return {frozenset(r["graph_ids"][i:i+2]) for name in _AUDIT for r in plans[name] for i in (0, 2)}


def _draw(w, seed, key, kind, t, order, binding, family, orientation, excluded, *, width=2, **extra):
    pair = f"{seed}-{key}"
    rng = Random(pair + "-ids")
    pool = range(10, 100) if width == 2 else range(100, 1000)
    while True:
        ids = list(map(str, rng.sample(pool, 4)))
        if all(frozenset(ids[i:i+2]) not in excluded for i in (0, 2)):
            break
    units = _ALIASES[seed][family]
    pins = Random(pair + "-pins").sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 4)
    layout = extra.pop("layout", _LAYOUTS[int(tuple(order) != S4_PERMS[0])])
    return old._spec(w, kind, t, order, binding, pair, pair_id=pair, graph_ids=ids, alphabet=pins,
                     width=width, units=units[::-1] if orientation else units, alias_family=family,
                     orientation=orientation, layout=layout, **extra)


def _physical_order(w, visible):
    """Invert the source's b-dependent T permutation for a requested public slot order."""
    return tuple(w.spec.slots.index(_SLOTS[i]) for i in visible)


def _contexts(train, seed):
    """Cross layout, binding, t5 payment, orientation and D2 source without replacement."""
    rng = Random(seed + "-parents")
    result = []
    for domain in DOMAINS:
        parents = [w for w in train if w.domain == domain and w.shock == "expired"]
        rng.shuffle(parents)
        pools = defaultdict(list)
        for w in parents:
            source = w.spec.parameters[0] if domain == "D2" else 0
            pools[w.spec.b, source].append(w)
        # Each eight-parent context has both native bindings in both layouts.
        result.append([pools[(i//2 ^ i//4) % 2, i % 2 if domain == "D2" else 0].pop() for i in range(64)])
    return result


def _fit_env(world, row):
    if row.get("branch") not in ("missing_focal", "obs_only"):
        return old.audit_env(world, row)
    _require(world.world_id == row["world_id"] and world.split == row["split"] == SPLIT
             and world.shock == "expired" and world.development_only, "Foreign prior-admission context")
    spec = replace(world.spec, units=tuple(row["units"]), alphabet=tuple(row["alphabet"]),
                   graph=replace(world.spec.graph, ids=tuple(row["graph_ids"])))
    env = NeutralRevisionEnv(replace(world, spec=spec))
    teacher = B1bPublicTeacher("hegel")
    while env.t < 7:
        if (env.t == 1 and row["branch"] == "missing_focal") or env.t == 5:
            if env.t == 1 or row["t5_paid"]:
                _require(env.step(["O", "T", 1]).accepted, "Rejected historical O")
            _require(env.step(["A"]).episode.abstained, "Expected historical abstention")
        else:
            _require(run_episode(env, teacher).delivery == 1, "Failed public history")
    relabel_clean_env(env, "T", row["relab_t"])
    relabel_clean_env(env, "Q", row["relab_q"])
    return env


def _decisions(env, spec, arm, audit):
    """Take targets from the live host before stepping it, including paid and staged continuations."""
    teacher = B1bPublicTeacher(arm)
    before, turns = env.counters, []
    for index in range(3):
        prompt = render_prompt(env, arm, spec)
        wire = teacher.act(prompt)
        action = grammar.format_check_v2_action(prompt, wire, arm)
        view = memory.decode_prompt(prompt)
        events = view["events"]
        prior = events[-1]["verb"] if events else None
        _require(events == env.public_events and all(e["accepted"] for e in events)
                 and view["bound"] == env.bound and env.scope == spec["scope"] and env.t == spec["t"],
                 "Changed optimizer host state")
        if wire[0] in ("W", "L"):
            views.wire_to_ast(wire[2])
        if wire[0] == "R":
            _require(wire == ["R", env.scope, 1 - env.bound[env.scope]], "Incorrect alternate slot")
        state = dict(t=env.t, scope=env.scope, bound=view["bound"], events=events,
                     live=view["live"], staged_slot=env._staged)
        row = dict(spec, prompt_text=prompt, action_text=action, verb=wire[0], is_decision_row=True,
                   prior_accepted_verb=prior, turn_index=index, post_event_state=state,
                   prompt_sha256=sha256(prompt.encode()).hexdigest(), action_sha256=sha256(action.encode()).hexdigest())
        audit.annotate(row, arm)
        if index == 1 and wire[0] in ("L", "W") and prior in ("R", "O"):
            _require(not row["check_required"] and len(events) == 1 and row["wire_indices"]
                     and (prior != "R" or env._staged == events[0]["arg"] == 1 - env.bound[env.scope]),
                     "Missing continuation supervision")
        turns.append(row)
        result = env.step(wire)
        _require(result.accepted, "Rejected optimizer command")
        if result.episode:
            break
    _require(result.episode is not None, "Unfinished optimizer trajectory")
    old._verify_path(turns[0], env, turns, before)
    path = "".join(r["verb"] for r in turns)
    for i, row in enumerate(turns):
        row.update(teacher_path=path[i:], delivery=result.episode.delivery, raw_cost=str(result.episode.raw_cost),
                   c2d_continuation_verified=True)
    yield turns[0]
    if path in ("OLS", "OWS") and spec["kind"] == "expired_t7":
        yield turns[1]
    elif path == "RWS" and spec["kind"] == "routing":
        yield dict(turns[1], c2d_lane="post_r_full_w")


def rank_microbatches(batch, rank, size):
    """The frozen four lanes remain intact when one rank executes two of them."""
    for lane in range(rank, 4, size):
        rows = batch[lane::4]
        for i in (0, 4):
            yield rows[i:i+4]


def _denominators(rows):
    return (sum(r["check_required"] for r in rows), len(rows), sum(len(r["wire_indices"]) for r in rows))


def _pack(rows, group):
    _require(Counter(r["c2d_lane"] for r in rows) == _GROUP, "Wrong intervention census")
    rng = Random(f"{_FIT_SEED}-pack-{group}")
    rng.shuffle(rows)
    checks, continuations = ([r for r in rows if r["check_required"] is flag] for flag in (True, False))
    _require((len(checks), len(continuations)) == (72, 24), "Wrong continuation quota")
    batches = []
    for offset, after in enumerate(protocol.ROUTE_C_C2D_SCHEDULE["new_update_insert_after_old"]):
        step = 25 * group + after + offset
        # One bare target per lane per half, and one per rank per eight consecutive rows.
        batch = [dict((continuations if i % 16 in (6, 7, 12, 13) else checks).pop(),
                      c2d_update_index=step) for i in range(32)]
        update_denominators = dict(zip(("check", "verb", "wire"), _denominators(batch), strict=True))
        for row in batch:
            row["component_denominators"] = update_denominators
        for rank in range(2):
            for micro in rank_microbatches(batch, rank, 2):
                n, verbs, wires = _denominators(micro)
                _require((n, verbs) == (3, 4) and wires > 0, "Incorrect post-scatter loss denominators")
        batches.append(batch)
    return batches


def _added_group(train, group, arm, audit, *, contexts=None, excluded=None):
    if contexts is None:
        contexts = _contexts(train, _FIT_SEED)
    if excluded is None:
        excluded = _exposed_keys(old._hidden_plan(train))
    series, domain = divmod(group, 3)
    parents = contexts[domain][8*series:8*series+8]
    by_id = {(w.parent_id, w.shock): w for w in train}
    rows = []

    def add(w, key, kind, t, order, binding, lane, family, orientation, **extra):
        spec = _draw(w, _FIT_SEED, f"{group}-{key}", kind, t, order, binding, family, orientation,
                     excluded, c2d_lane=lane, c2d_group=group, **extra)
        rows.extend(_decisions(_fit_env(w, spec), spec, arm, audit))

    for j, w in enumerate(parents):
        layout, pos = divmod(j, 4)
        visible = S4_PERMS[1 + (4*series + pos) % 23] if layout else S4_PERMS[0]
        order = _physical_order(w, visible)
        binding = _BINDINGS[(pos + series // 4) % 4]
        paid = bool(series % 2)
        orient = series // 2 % 2
        # Each branch receives the same draw of identifiers, pin values, units and query.
        for branch, lane in (("missing_focal", "missing_focal_ols"), ("obs_only", "obs_only_ows"),
                             ("missing_peer", "missing_peer_and_renewed_ws"),
                             ("renewed", "missing_peer_and_renewed_ws")):
            add(w, f"context-{j}", "expired_t7", 7, order, binding, lane, (j + series) % 2, orient,
                layout=_LAYOUTS[layout], branch=branch, t5_paid=paid if branch in ("missing_focal", "obs_only") else True)
    binding, layout = _BINDINGS[series // 2], series % 2
    for t in (5, 6):
        # Alternate the first visible slot independently of the active binding.
        equal = bool(binding[t-5] ^ layout ^ (domain % 2))
        w = next(w for w in contexts[domain] if (w.spec.x == w.spec.y) == equal
                 and w.spec.b == (binding[1] ^ (domain % 2)))
        w = by_id[w.parent_id, "steady"]
        order = old.c2b._order("QTQT", 1, 1) if layout else S4_PERMS[0]
        for mask in _MASKS:
            add(w, f"cube-{t}", "routing", t, order, binding, "routing_cubes",
                (group + t) % 2, binding[0] ^ layout, flips=list(mask), no_change=not any(mask[:2]))
    for i, (direction, peer) in enumerate(_BINDINGS):
        w = by_id[parents[i].parent_id, "failover"]
        order = S4_PERMS[1 + (group + i) % 23] if (group + i) % 2 else S4_PERMS[0]
        for ok in (True, False):
            add(w, f"settle-{i}", "settlement", 7, order, (direction ^ int(ok), peer), "settlement_s_rs",
                i % 2, (group + direction) % 2, initial_t5_bound=direction, prior_rebind_succeeded=ok)
    return _pack(rows, group)


def _interleave(old_rows, batches, block):
    rows = []
    for g, updates in enumerate(batches):
        group = block * 8 + g
        new = iter(updates)
        for n in range(1, 23):
            start = ((g * 22) + n - 1) * 32
            index = 200 * block + len(rows) // 32
            rows.extend(dict(r, c2d_update_index=index, c2d_group=group, c2d_lane="c2c")
                        for r in old_rows[start:start+32])
            if n in protocol.ROUTE_C_C2D_SCHEDULE["new_update_insert_after_old"]:
                rows.extend(next(new))
        _require(next(new, None) is None, "Unused added update")
    _require(len(rows) == 6400 and all(r["c2d_update_index"] == 200 * block + i // 32
                                      for i, r in enumerate(rows)), "Changed C2d insertion order")
    return rows


def _redraw(template, world, seed, key, excluded):
    # Retain the registered intervention kind/mask, with independent public values.
    extras = {k: template[k] for k in ("flips", "recovery", "no_change", "branch",
                                       "prior_rebind_succeeded", "initial_t5_bound") if k in template}
    return _draw(world, seed, key, template["kind"], template["t"], template["display_order"],
                 (template["relab_t"], template["relab_q"]), template["alias_family"],
                 template["orientation"], excluded, width=template["width"], **extras)


def _fresh_plans(train, exposed):
    excluded = _exposed_keys(exposed)
    worlds = {w.world_id: w for w in train}
    shuffled = list(train)
    Random(_CANARY_SEED).shuffle(shuffled)
    timing = [_redraw(r, worlds[r["world_id"]], _CANARY_SEED, r["pair_id"].removeprefix(old._CANARY_SEED + "-"),
                      excluded) for r in old._canary_plan(shuffled)]
    plans = {name: [] for name in _AUDIT}
    twins, expiry, omissions, widths, controls = plans.values()
    rng = Random(_AUDIT_SEED)
    pairs = old._twins(train)
    rng.shuffle(pairs)
    grid = list(product(S4_PERMS, _BINDINGS, range(3), range(2)))
    rng.shuffle(grid)
    queues = [[], []]
    used = Counter()
    for i, (order, binding, family, orientation) in enumerate(old._d2_visible_grid(pairs, grid)):
        cell = family, binding
        side = used[cell] % 2
        used[cell] += 1
        queues[side].append([_draw(w, _AUDIT_SEED, f"twins-{i}", "d2_twins", 1, order, binding,
                                   family, orientation, excluded) for w in pairs[i % 32]])
    # Four positions apart keeps both sides together on either supported world size.
    for i in range(0, len(queues[0]), 2):
        adjacent = [queues[rank][j] for j in (i, i+1) for rank in (0, 1)]
        twins.extend(chain.from_iterable(zip(*adjacent, strict=True)))

    parents = [w for w in train if w.shock == "expired"]
    rng.shuffle(parents)
    for i, w in enumerate(parents):
        rows = [_draw(w, _AUDIT_SEED, f"expiry-{i}", "expired_t7", 7, order, _BINDINGS[i % 4],
                      i % 3, i // 3 % 2, excluded, branch=branch)
                for order, branch in product((S4_PERMS[0], S4_PERMS[1 + i % 23]), old._BRANCHES)]
        expiry.extend(rows[::-1] if i % 2 else rows)

    selected = [w for domain in _contexts(train, _AUDIT_SEED) for w in domain[:16]]
    by_id = {(w.parent_id, w.shock): w for w in train}
    for i, w in enumerate(selected):
        layout = i // 8 % 2
        order = _physical_order(w, S4_PERMS[1 + i % 23] if layout else S4_PERMS[0])
        binding = _BINDINGS[(i % 4 + i // 4) % 4]
        branches = ("missing_focal", "missing_peer")
        for branch in (branches[::-1] if i // 2 % 2 else branches):
            omissions.append(_draw(w, _AUDIT_SEED, f"omit-{i}", "missing_peer_vs_focal", 7, order, binding,
                                   i % 3, i // 4 % 2, excluded, branch=branch, layout=_LAYOUTS[layout]))
        steady = by_id[w.parent_id, "steady"]
        patterns = old.A0_SCOPE_PATTERNS
        for pattern in (patterns[::-1] if i % 2 else patterns):
            controls.append(_draw(steady, _AUDIT_SEED, f"discovery-{i}", "discovery", 1,
                                  old.c2b._order(pattern, *_BINDINGS[i // 4 % 4]), binding,
                                  i % 3, i % 2, excluded))
        for direction in (0, 1):
            for ok in ((True, False) if i % 2 else (False, True)):
                controls.append(_draw(by_id[w.parent_id, "failover"], _AUDIT_SEED, f"settle-{i}-{direction}",
                                      "settlement", 7, order, (direction ^ int(ok), i // 2 % 2),
                                      i % 3, i % 2, excluded, initial_t5_bound=direction,
                                      prior_rebind_succeeded=ok))
        if i % 2 == 0:
            for mask in _MASKS:
                controls.append(_draw(steady, _AUDIT_SEED, f"cube-{i}", "routing", 5 + i // 2 % 2,
                                      S4_PERMS[i // 2], _BINDINGS[i // 4 % 4], i % 3, i // 2 % 2,
                                      excluded, flips=list(mask), no_change=not any(mask[:2])))

    # Reuse the width experiment's 384 routing + 64 receipt design, never its public stimuli.
    pool = iter(selected)
    assigned = defaultdict(lambda: next(pool))
    for i, r in enumerate(exposed[_AUDIT[3]]):
        w = by_id[assigned[r["parent_id"]].parent_id, r["shock"]]
        widths.append(_redraw(r, w, _AUDIT_SEED, f"width-{i//2}", excluded))
        if i % 4 == 3:
            widths[-2:] = widths[-2:][::-1]
    return {_CANARY: timing, **plans}


def canary_audit(banks):
    groups = defaultdict(list)
    for row in banks[_CANARY]:
        units = tuple(row["units"])
        _require(row["split"] == SPLIT and row["display_seed"].startswith(_CANARY_SEED + "-")
                 and (units[::-1] if row["orientation"] else units) in C2D_CANARY_SYNTHETIC_ALIASES,
                 "Foreign C2d timing transformation")
        groups[row["kind"]].append(row)
    _require({k: len(v) for k, v in groups.items()} == _CANARY_COUNTS, "Wrong C2d timing census")
    return dict(groups)


def _hidden_audit(banks, arm):
    # The old pair verifier accepts the two sides in one fixed order. Give it
    # a separate view without disturbing actual homogeneous execution order.
    ordered = dict(banks)
    for name in _AUDIT[2:]:
        ordered[name] = sorted(banks[name], key=lambda r: (r["pair_id"], r.get("branch", ""), r["width"],
                                                          not r.get("prior_rebind_succeeded")))
    return old._audit_hidden(ordered, arm)


def _rank_audit(banks):
    """Walk the runner's actual group tags and strided positions, including partial final batches."""
    from .route_c_c2c_runner import _build_homogeneous_audit_groups

    counts = defaultdict(lambda: [0, 0])
    twin_ranks = defaultdict(list)
    layouts, padding = {}, {}
    for phase, subset in (("canary", canary_audit(banks)), ("hidden", {k: banks[k] for k in _AUDIT})):
        seen = set()
        for group, tags in _build_homogeneous_audit_groups(subset).items():
            kind = subset[tags[0][0]][tags[0][1]]["kind"]
            limit = protocol.C2D_WIDTH_BATCH_SIZE if kind == "width_surrogate" else protocol.C2D_AUDIT_BATCH_SIZE
            key = f"{phase}/{group}"
            sizes, pads, lengths, layout = ([Counter(), Counter()] for _ in range(4))
            for start in range(0, len(tags), 2*limit):
                for rank in (0, 1):
                    local = tags[start+rank:start+2*limit:2]
                    rows = [subset[name][i] for name, i in local]
                    sizes[rank][str(len(rows))] += 1
                    for turn in range(max(1 + len(r.get("continuation", ())) for r in rows)):
                        tokens = [(r if turn == 0 else r["continuation"][turn-1])["prompt_tokens"]
                                  for r in rows if len(r.get("continuation", ())) >= turn]
                        pads[rank].update(str(max(tokens) - n) for n in tokens)
                        lengths[rank].update(map(str, tokens))
                    for tag, r in zip(local, rows, strict=True):
                        _require(tag not in seen and r["kind"] == kind, "Repeated or mixed C2d audit scatter")
                        seen.add(tag)
                        layout[rank][r["layout"]] += 1
                        if phase == "canary":
                            continue
                        if kind == "d2_twins":
                            twin_ranks[r["pair_id"]].append((rank, start, r["outer_rank"]))
                            if r["outer_rank"] == 0:
                                counts[f'twins:{r["alias_family"]}:{r["binding"]}'][rank] += 1
                        elif kind == "expired_t7":
                            counts[f'expiry:{r["branch"]}:{r["layout"]}'][rank] += 1
                        elif kind == "missing_peer_vs_focal":
                            view = memory.decode_prompt(r["prompt_text"])
                            actual = _LAYOUTS[int(tuple(view["slots"]) != _SLOTS)]
                            _require(actual == r["layout"], "Wrong decoded omission layout")
                            name = f'omit:{r["branch"]}:{r["domain"]}:{actual}'
                            counts[name][rank] += 1
                            if r["domain"] == "D2":
                                records = view["certificates"] or view["fact_events"]
                                # Missing-focal H exposes only the complementary Q order.
                                rec = next(x for x in records if "observation" in x)
                                source = views.infer_parameter("D2", rec["observation"]) ^ int(rec["scope"] == "Q")
                                counts[f"{name}:{source}"][rank] += 1
                        elif kind == "settlement":
                            counts[r["verb"]][rank] += 1
                        elif kind == "routing":
                            if r["eligible_rebind_opportunity"]:
                                counts["rebind_reuse"][rank] += 1
                            if tuple(r["flips"][:2]) == (1, 1):
                                counts["double_invalid"][rank] += 1
            layouts[key] = layout
            padding[key] = dict(initial_batch_sizes=sizes, teacher_prompt_tokens=lengths, teacher_left_pad_tokens=pads)
        _require(len(seen) == sum(map(len, subset.values())), "Lost regrouped C2d audit rows")
    expected = {f"twins:{i}:{a}{b}": [24, 24] for i, (a, b) in product(range(3), _BINDINGS)}
    expected.update({f"expiry:{b}:{l}": [96, 96] for b, l in product(old._BRANCHES, _LAYOUTS)})
    for b, d, l in product(("missing_focal", "missing_peer"), DOMAINS, _LAYOUTS):
        name = f"omit:{b}:{d}:{l}"
        expected[name] = [4, 4]
        if d == "D2":
            expected[name+":0"] = expected[name+":1"] = [2, 2]
    expected.update({k: [48, 48] for k in ("S", "R", "rebind_reuse", "double_invalid")})
    _require(counts == expected and len(twin_ranks) == 576 and all(
        len(v) == 2 and v[0][:2] == v[1][:2] and {a[2] for a in v} == {0, 1}
        for v in twin_ranks.values()), "Broken two-rank TRAIN screen balance")
    return dict(passed=True, counts=dict(counts), layout_histogram=layouts), padding


def _intervention_audit(banks, arm):
    contexts, cubes, settlement = defaultdict(dict), defaultdict(list), defaultdict(list)
    supervision, paid, layouts, d2 = Counter(), Counter(), Counter(), Counter()
    orders, lexical, bindings = defaultdict(set), defaultdict(set), defaultdict(set)
    routes = Counter()
    records = "certificates" if arm == "hegel" else "fact_events"

    def focal(view):
        return sorted((e for e in view[records] if e["scope"] == "T"), key=lambda e: e["t"])

    rows = [r for name in _BLOCKS for r in banks[name] if r["c2d_lane"] != "c2c"]
    for r in rows:
        view = memory.decode_prompt(r["prompt_text"])
        k, domain = view["scope"], view["domain"]
        if not r["check_required"]:
            _require(r["turn_index"] == 1 and r["wire_indices"] and r["c2d_continuation_verified"]
                     and r["actor_ids"][r["decision_token_index"]] == old.p2.VERB_TOKEN_IDS[r["verb"]],
                     "Unsupervised continuation")
            supervision[f'{r["t"]}:{r["prior_accepted_verb"]}{r["verb"]}'] += 1
        if r["kind"] == "expired_t7":
            contexts[r["parent_id"]][r["branch"], r["turn_index"]] = r, view
        elif r["c2d_lane"] == "routing_cubes":
            cubes[domain, r["binding"], r["layout"], r["t"]].append(tuple(r["flips"]))
            first = next(slot for slot in view["slots"] if slot[0] == k)
            target = 1 - view["bound"][k]
            ids = dict(zip(view["slots"], view["ids"], strict=True))
            _require(r["full_operands"][6] == ids[k+str(target)], "Alternate ID changed")
            if r["verb"] == "R":
                routes[k, target, int(first[1])] += 1
        elif r["kind"] == "settlement":
            settlement[r["pair_id"]].append(r)
    _require(supervision == {"7:OL": 192, "7:OW": 192, "5:RW": 96, "6:RW": 96}
             and len(cubes) == 48 and all(sorted(c) == list(_MASKS) for c in cubes.values())
             and routes == dict.fromkeys(product("TQ", range(2), range(2)), 24),
             "Incomplete continuation or routing support")
    _require(len(settlement) == 96 and all(len(pair) == 2 and {r["teacher_path"] for r in pair} == {"S", "RS"}
             and len({old.c2b.neutralize_bound_t(r["prompt_text"]) for r in pair}) == 1
             for pair in settlement.values()), "Unmatched settlement")
    for group in contexts.values():
        missing, a = group["missing_peer", 0]
        renewed, b = group["renewed", 0]
        _require(len(group) == 6 and missing["action_text"] == renewed["action_text"]
                 and all(a[k] == b[k] for k in ("query", "probes", "slots", "bound", "ids", "live", "units")),
                 "Mismatched peer counterfactual")
        peer = [e for e in a[records] if e["scope"] == "Q"]
        _require(focal(a) == focal(b) and (not peer if arm == "hegel" else
                 peer and all(e["kind"] == "OBS" for e in peer)), "Peer omission changed focal evidence")
        domain, order = a["domain"], tuple(a["slots"])
        layout = _LAYOUTS[int(order != _SLOTS)]
        _require(layout == missing["layout"], "Mislabeled peer layout")
        layouts[domain, layout] += 1
        orders[domain].add(order)
        lexical[domain].add(a["units"][0] < a["units"][1])
        bindings[domain].add((a["bound"]["T"], a["bound"]["Q"]))
        if domain == "D2":
            d2[old.c2._outer_rank(json.loads(missing["action_text"].splitlines()[-1]))] += 1
        histories = []
        for branch, verb in (("missing_focal", "L"), ("obs_only", "W")):
            start, pre = group[branch, 0]
            target, post = group[branch, 1]
            admissions = [e for e in focal(post) if e.get("kind", "ADM") == "ADM"]
            _require(start["verb"] == "O" and target["verb"] == verb and target["prior_accepted_verb"] == "O"
                     and [e["t"] for e in admissions] == ([1] if verb == "W" else []), "Wrong post-O decision")
            history = [e for e in focal(pre) if e["t"] == 5]
            _require(len(history) == int(arm == "generic" and start["t5_paid"]), "Changed t5 payment")
            histories.append((start["t5_paid"], history))
        _require(histories[0] == histories[1], "Unmatched t5 history")
        paid[domain, missing["binding"], histories[0][0]] += 1
    _require(len(contexts) == 192 and paid == dict.fromkeys(product(DOMAINS, ("00", "01", "10", "11"),
                                                                  (True, False)), 8)
             and layouts == dict.fromkeys(product(DOMAINS, _LAYOUTS), 32) and d2 == {0: 32, 1: 32}
             and all(len(orders[d]) == 24 and len(lexical[d]) == 2 and bindings[d] == set(_BINDINGS)
                     for d in DOMAINS), "Missing prior/peer support")
    return dict(passed=True, presentations=len(rows), supervised_continuations=sum(supervision.values()),
                by_prior_and_target=dict(supervision), paid_t5=96, abstain_only_t5=96, context_parents=len(contexts),
                visible_orders_per_domain={d: len(orders[d]) for d in DOMAINS}, routing_cubes=len(cubes),
                settlement_pairs=len(settlement), checked_rank_microbatches=72*8)


def normalize_actor_visible_prompt(text):
    """Change only dictionary labels at their public positions. Keep every version and record in order."""
    header, raw = text.split("\n", 1)
    v = json.loads(raw)
    units, v["units"] = v["units"], ["unit0", "unit1"]
    if v["domain"] == "D1":
        for item in [v["query"], *v["probes"].values(), *(e[3] for e in v["events"] if e[3])]:
            if len(item) >= 2:
                item[1] = v["units"][units.index(item[1])]
    elif v["domain"] == "D2" and v["scope"] in ("T", "Q"):
        for row in v["query"][0]:
            i = next(i for i, u in enumerate(units) if row[1].startswith(u))
            row[1] = v["units"][i] + row[1][len(units[i]):]
    v.pop("world_id", None)
    return header + "\n" + json.dumps(v, separators=(",", ":"))


def normalize_actor_visible_action(prompt_text, action_text):
    """D1 W and L programs refer to the same two dictionary entries as the prompt."""
    v = json.loads(prompt_text.split("\n", 1)[1])
    lines = action_text.splitlines()
    if v["domain"] == "D1" and lines and lines[-1][:3] in ('["W', '["L'):
        wire = json.loads(lines[-1])
        mapping = {unit: f"unit{i}" for i, unit in enumerate(v["units"])}

        def rename(node):
            if isinstance(node, list):
                return [rename(item) for item in node]
            if isinstance(node, dict):
                out = {}
                for k, val in node.items():
                    if k == "RequireValid" and isinstance(val, list) and len(val) == 2:
                        out[k] = [rename(val[0]), [mapping.get(u, u) for u in val[1]]]
                    elif k == "LookupMap" and isinstance(val, list) and len(val) == 2:
                        out[k] = [rename(val[0]), [[mapping.get(u, u), s] for u, s in val[1]]]
                    else:
                        out[k] = rename(val)
                return out
            return node

        wire[2] = rename(wire[2])
        lines[-1] = json.dumps(wire, separators=(",", ":"))
        return "\n".join(lines)
    return action_text


def _replay_prompts(world, row, arm):
    env = old.audit_env(world, row)
    teacher = B1bPublicTeacher(arm)
    for _ in range(8):
        prompt = render_prompt(env, arm, row)
        yield prompt
        if row["kind"] == "width_surrogate":
            return
        result = env.step(teacher.act(prompt))
        _require(result.accepted, "Invalid audit prefix")
        if result.episode is not None:
            _require(result.episode.delivery and result.episode.sentinel_preserved, "Invalid audit delivery")
            return
    raise ValueError("Unfinished audit replay")


def _firewall(banks, worlds, exposed, frozen, arm):
    # Include all reference turns, even those which do not contribute optimizer loss.
    fit = [r for name in _BLOCKS for r in banks[name]]
    partitions = {
        "C2c_fit_528u": [r for r in fit if r["c2d_lane"] == "c2c"],
        "C2d_added_72u": [r for r in fit if r["c2d_lane"] != "c2c"],
        "C2d_canary_timing": banks[_CANARY],
        "C2d_fresh_hidden_audit": chain.from_iterable(banks[k] for k in _AUDIT),
    }
    raw = {key: {t["prompt_text"] for t in _turns(rows)} for key, rows in partitions.items()}
    exposed_prompts = raw["exposed_R5_C2c_hidden_audit"] = set()
    for name in _AUDIT:
        prompts = [text for r in exposed[name] for text in _replay_prompts(worlds[r["world_id"]], r, arm)]
        _require(_digest(prompts) == frozen["datasets"][name]["prompts_sha256"], "Wrong R5 audit reference")
        exposed_prompts.update(prompts)
    normalized = {k: set(map(normalize_actor_visible_prompt, texts)) for k, texts in raw.items()}
    labels = {}
    for r in fit:
        prompt = normalize_actor_visible_prompt(r["prompt_text"])
        action = normalize_actor_visible_action(r["prompt_text"], r["action_text"])
        _require(labels.setdefault(prompt, action) == action, "Conflicting normalized optimizer labels")

    def intersections(parts):
        return {a + "/" + b: len(parts[a] & parts[b]) for a, b in combinations(parts, 2)}

    overlaps = dict(raw=intersections(raw), normalized=intersections(normalized))
    _require(not any(chain.from_iterable(x.values() for x in overlaps.values())), "Cross-partition C2d overlap")
    return dict(passed=True, **overlaps, normalized_label_conflicts=0)


def _subsequence(banks, frozen, synthetic):
    retained = {k: [r for r in banks[k] if r["c2d_lane"] == "c2c"] for k in _BLOCKS}
    digests = {}
    for i, (name, rows) in enumerate(retained.items()):
        manifest = frozen["datasets"][name]
        digests[name] = _digest([t["prompt_text"] for t in _turns(rows)])
        _require(len(rows) == 5632 and digests[name] == manifest["prompts_sha256"]
                 and all(r["c2c_update_index"] == i*176 + j//32 for j, r in enumerate(rows)),
                 "Changed C2c fit subsequence")
        if not synthetic:
            original = [{k: v for k, v in r.items() if not k.startswith("c2d_")} for r in rows]
            _require(_digest(original) == manifest["dataset_sha256"], "Changed C2c optimizer inputs")
    order = old._schedule_digest(retained)
    _require(order == frozen["c2c_schedule_order_sha256"], "Changed R5 semantic order")
    return dict(passed=True, updates=528, presentations=16896, prompts_sha256=digests, schedule_order_sha256=order)


def _fit_rows(banks):
    return chain.from_iterable(banks[k] for k in _BLOCKS)


def _schedule_digest(banks):
    return _digest([[r["c2d_update_index"], r["c2d_lane"], r["c2d_group"], r["world_id"], r["t"],
                     r.get("display_seed"), r.get("flips"), r.get("origin_index"), r["action_text"]]
                    for r in _fit_rows(banks)])


def _parity(banks):
    # This also compares every actor ID, mask and semantic command on reference continuations.
    evidence = old._matching(banks)
    total = Counter()
    for name in _BLOCKS:
        for i in range(0, 6400, 32):
            h, g = (banks[cell][name][i:i+32] for cell in protocol.C2D_CELLS)
            for rank in (0, 1):
                for a, b in zip(rank_microbatches(h, rank, 2), rank_microbatches(g, rank, 2), strict=True):
                    denom = _denominators(a)
                    _require(denom == _denominators(b) and min(denom) > 0, "Unmatched component denominators")
                    total.update(dict(zip(("check", "verb", "wire"), denom, strict=True)))
    _require(evidence["semantic_action_parity"] == total["verb"] == 19200 and total["check"] == 15936
             and _schedule_digest(banks["H"]) == _schedule_digest(banks["G"]), "Unmatched C2d schedule")
    return dict(evidence, component_denominators=dict(total), matched_rank_microbatches=4800)


def _stats(banks):
    stats = {}
    fit = list(_fit_rows(banks))
    stats["c2c_actor_tokens"] = sum(len(r["actor_ids"]) for r in fit if r["c2d_lane"] == "c2c")
    stats["diagnostic_train_tokens"] = sum(r["prompt_tokens"] + len(r["actor_ids"]) for r in fit
                                          if r["c2d_update_index"] + 1 in protocol.ROUTE_C_C2D_GRAD_DIAG_STEPS)
    for prefix, rows, names in (("", fit, _AUDIT), ("canary_", fit[:256], (_CANARY,))):
        stats[prefix+"train_actor_tokens"] = sum(len(r["actor_ids"]) for r in rows)
        stats[prefix+"train_prompt_tokens"] = sum(r["prompt_tokens"] for r in rows)
        turns = list(_turns(chain.from_iterable(banks[k] for k in names)))
        stats[prefix+"audit_turns"] = len(turns)
        stats[prefix+"audit_prompt_tokens"] = sum(t["prompt_tokens"] for t in turns)
        stats[prefix+"audit_actor_tokens"] = sum(min(len(t["actor_ids"]), 26) if t.get("kind") == "width_surrogate"
                                                 else len(t["actor_ids"]) for t in turns)
    return stats


def c2d_dataset_path(directory, cell, name):
    _require(name in DATASET_SIZES_C2D, "Unknown C2d bank")
    return Path(directory) / cell / protocol.c2d_filename(cell, name + ".json")


def _manifest(name, rows, cell, worlds):
    if name not in _BLOCKS:
        return dict(old._manifest(name, rows, cell, worlds), protocol=protocol.ROUTE_C_C2D_PROTOCOL)
    _require(len(rows) == DATASET_SIZES_C2D[name], "Wrong C2d fit bank size")
    for row in rows:
        w = worlds[row["world_id"]]
        _require(row["split"] == w.split == SPLIT and w.development_only and 0 <= row["t"] <= 7
                 and (row["domain"], row["parent_id"], row["b"], row["shock"], row["scope"])
                 == (w.domain, w.parent_id, w.spec.b, w.shock, w.spec.episodes[row["t"]].scope),
                 "Wrong C2d TRAIN identity")
    turns = list(_turns(rows))
    for turn in turns:
        enforce_k352_token_bounds(turn["prompt_tokens"], turn["memory_tokens"])
        _require(0 < len(turn["actor_ids"]) <= 128 and 1 < turn["decision_token_index"]+1 <= 26
                 and turn["wire_indices"], "Wrong C2d optimizer spans")
    _require(not old.neural_data._conflicts(turns), "Conflicting C2d fit targets")
    return dict(protocol=protocol.ROUTE_C_C2D_PROTOCOL, name=name, cell=cell, split=SPLIT, row_count=len(rows),
                world_specs_sha256=TRAIN_WORLD_SPECS_SHA256, dataset_sha256=_digest(rows),
                prompts_sha256=_digest([t["prompt_text"] for t in turns]), trajectory_turns=len(turns),
                check_rows=sum(r["check_required"] for r in rows),
                actor_token_totals=sum(len(r["actor_ids"]) for r in rows),
                prompt_token_totals=sum(r["prompt_tokens"] for r in rows),
                max_memory_tokens=max(t["memory_tokens"] for t in turns),
                max_prompt_tokens=max(t["prompt_tokens"] for t in turns),
                max_action_tokens=max(len(t["actor_ids"]) for t in turns),
                max_check_plus_verb_tokens=max(t["decision_token_index"]+1 for t in turns),
                conflicts=0, memory_overflows=0, prompt_overflows=0, action_overflows=0, **protocol.C2D_PROVENANCE)


def _semantic_reload(name, rows, worlds, arm):
    teacher = B1bPublicTeacher(arm)
    for turn in _turns(rows):
        text = turn["prompt_text"]
        _require(grammar.format_check_v2_action(text, teacher.act(text), arm) == turn["action_text"],
                 "C2d public teacher mismatch")
    for r in rows:
        w = worlds[r["world_id"]]
        if name not in _BLOCKS:
            _require(list(_replay_prompts(w, r, arm)) == [t["prompt_text"] for t in _turns([r])],
                     "C2d replay changed")
        elif r["c2d_lane"] != "c2c":
            env = _fit_env(w, r)
            if r["turn_index"]:
                wire = teacher.act(render_prompt(env, arm, r))
                _require(wire[0] == r["prior_accepted_verb"] and env.step(wire).accepted, "Rejected C2d prefix")
            _require(render_prompt(env, arm, r) == r["prompt_text"] and
                     env.step(teacher.act(r["prompt_text"])).accepted, "Invalid C2d optimizer target")


def load_c2d_cell_datasets(datasets_dir, cell, certificate, *, banks_required=None, verify_semantics=False):
    """Load only the requested stage, authenticating the certificate before touching any bank."""
    try:
        names = tuple(DATASET_SIZES_C2D if banks_required is None else banks_required)
        _require(cell in protocol.C2D_CELLS and names and len(set(names)) == len(names)
                 and set(names) <= DATASET_SIZES_C2D.keys(), "Invalid C2d bank request")
        cert = certificate
        _require(cert["protocol"] == protocol.ROUTE_C_C2D_PROTOCOL and cert["passed"] is True
                 and cert["implementation_files_sha256"] == protocol.current_c2d_implementation_files_sha256()
                 and cert["source_c2c_cpu_certificate_sha256"] == protocol.FROZEN_C2C_CERTIFICATE_SHA256
                 and cert["decoder_helper_files_sha256"] == protocol.current_c2d_decoder_helper_files_sha256()
                 and protocol.matches_c2d_schedule(cert["schedule"]) and protocol._provenance(cert)
                 and cert["inference_config"] == protocol.C2D_INFERENCE_CONFIG
                 and cert["evidence_sha256"] == _digest({k: v for k, v in cert.items() if k != "evidence_sha256"}),
                 "Invalid C2d CPU certificate")
        info = cert["cells"][cell]
        protocol.validate_c2d_source(cell, info["source_adapter_sha256"], info["source_parent_ledger_sha256"])
        _require(info["arm"] == protocol.C2D_CELL_CONFIG[cell]["arm"] and
                 (cert["synthetic"] is True or cert["tokenizer"] == protocol.frozen_c2c_certificate()["tokenizer"]),
                 "Wrong C2d source or tokenizer")
        worlds = {w.world_id: w for w in train_worlds()}
        banks = {}
        for name in names:
            path = c2d_dataset_path(datasets_dir, cell, name)
            _check_path(path)
            _require(path.is_file(), "Missing C2d dataset")
            rows = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
            _require(_manifest(name, rows, cell, worlds) == info["datasets"][name], "Changed C2d dataset")
            if verify_semantics:
                _semantic_reload(name, rows, worlds, info["arm"])
            banks[name] = rows
        if set(_BLOCKS) <= banks.keys():
            _require(_schedule_digest(banks) == cert["c2d_schedule_order_sha256"], "Changed C2d order")
            if verify_semantics:
                _require(_intervention_audit(banks, info["arm"]) == cert["continuation_supervision_audit"][cell]
                         and _subsequence(banks, protocol.frozen_c2c_certificate()["cells"][cell], cert["synthetic"])
                         == cert["c2c_subsequence_audit"][cell], "C2d intervention drift")
        if verify_semantics and set(_AUDIT) <= banks.keys():
            _require(_hidden_audit(banks, info["arm"]) == info["hidden_train_audit"], "Changed C2d screen")
        return banks
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed C2d certificate or bank") from exc


def _build_cells(train, tokenizer, synthetic, frozen):
    worlds = {w.world_id: w for w in train}
    old_additions, exposed = old._plans(train)
    excluded = _exposed_keys(exposed)
    plans = _fresh_plans(train, exposed)
    contexts = _contexts(train, _FIT_SEED)
    source = old._train_source(train, tokenizer)
    layouts = old.c2b.retention_layout_plan(train)
    c2b = old._frozen_c2b()
    banks, cells = {}, {}
    audits = {k: {} for k in ("overlap_firewall_audit", "continuation_supervision_audit", "rank_balance_audit",
                              "padding_histogram_audit", "c2c_subsequence_audit")}
    for cell in protocol.C2D_CELLS:
        config = protocol.C2D_CELL_CONFIG[cell]
        arm, audit = config["arm"], old._Audit(tokenizer)
        protocol.validate_c2d_source(cell, config["source_adapter_sha256"], protocol.SOURCE_PARENT_LEDGER_SHA256)
        base, _ = old._base_blocks(source, train, cell, layouts, audit, c2b["cells"][cell], synthetic)
        rows = banks[cell] = {}
        for block, name in enumerate(_BLOCKS):
            extra = ([old._materialize(worlds[r["world_id"]], r, arm, audit, hidden=False) for r in batch]
                     for batch in old_additions[block])
            retained = old._interleave(base[name], extra, block)
            batches = (_added_group(train, i, arm, audit, contexts=contexts, excluded=excluded)
                       for i in range(8*block, 8*block+8))
            rows[name] = _interleave(retained, batches, block)
        ref = frozen["cells"][cell]
        audits["c2c_subsequence_audit"][cell] = _subsequence(rows, ref, synthetic)
        audits["continuation_supervision_audit"][cell] = _intervention_audit(rows, arm)
        for name, plan in plans.items():
            rows[name] = [old._materialize(worlds[r["world_id"]], r, arm, audit, hidden=True) for r in plan]
        audits["rank_balance_audit"][cell], audits["padding_histogram_audit"][cell] = _rank_audit(rows)
        audits["overlap_firewall_audit"][cell] = _firewall(rows, worlds, exposed, ref, arm)
        cells[cell] = dict(cell=cell, **config, source_parent_ledger_sha256=protocol.SOURCE_PARENT_LEDGER_SHA256,
                           datasets={k: _manifest(k, v, cell, worlds) for k, v in rows.items()},
                           hidden_train_audit=_hidden_audit(rows, arm), token_stats=_stats(rows),
                           **protocol.C2D_PROVENANCE)
    _require(audits["rank_balance_audit"]["H"] == audits["rank_balance_audit"]["G"]
             and audits["continuation_supervision_audit"]["H"] == audits["continuation_supervision_audit"]["G"],
             "Unmatched H/G interventions")
    return banks, cells, audits


def build_and_certify_c2d_datasets(out_dir, *, model=None, synthetic=False, verify_semantics=False):
    """Certify both projections. A real-tokenizer certificate requires semantic reload of both private banks."""
    _require(type(synthetic) is bool and (model is None) == synthetic,
             "Use a pinned Qwen3-4B model directory or explicit synthetic rehearsal")
    directory = Path(out_dir)
    output = directory / protocol.ROUTE_C_C2D_CPU_CERTIFICATE_NAME
    paths = {(cell, name): c2d_dataset_path(directory, cell, name)
             for cell in protocol.C2D_CELLS for name in DATASET_SIZES_C2D}
    for path in (*paths.values(), output):
        _check_path(path)
        _require(not path.exists() and old._DOCS.parent not in path.resolve().parents,
                 "Refusing to overwrite evidence or write documentation")
    implementation = protocol.current_c2d_implementation_files_sha256()
    frozen = protocol.frozen_c2c_certificate()
    if synthetic:
        tokenizer = SyntheticTokenizer()
        provenance = dict(synthetic=True, pinned=False, codec=type(tokenizer).__name__)
    else:
        local = Path(model).expanduser()
        tokenizer = load_xpsr_tokenizer(local)
        provenance = verify_xpsr_tokenizer(tokenizer, local, require_pinned=True)
        _require(provenance == frozen["tokenizer"], "Changed Run-5 tokenizer assets")
    banks, cells, audits = _build_cells(train_worlds(), tokenizer, synthetic, frozen)
    stats = {k: v["token_stats"] for k, v in cells.items()}
    preview = protocol.reprice_c2d_prospective_envelope(h_stats=stats["H"], g_stats=stats["G"])
    maxima = {k: max(m[k] for c in cells.values() for m in c["datasets"].values())
              for k in ("max_prompt_tokens", "max_memory_tokens", "max_action_tokens", "max_check_plus_verb_tokens")}
    evidence = dict(
        protocol=protocol.ROUTE_C_C2D_PROTOCOL, passed=True, synthetic=synthetic, tokenizer=provenance,
        custody=dict(split=SPLIT, train_worlds=768, train_parents=192, world_specs_sha256=TRAIN_WORLD_SPECS_SHA256,
                     fit_seed=_FIT_SEED, canary_seed=_CANARY_SEED, hidden_seed=_AUDIT_SEED, aliases=_ALIASES,
                     held_out_transformations=True, unseen_parent_claim=False, **protocol.C2D_PROVENANCE),
        implementation_files_sha256=implementation, source_c2c_cpu_certificate_sha256=protocol.FROZEN_C2C_CERTIFICATE_SHA256,
        frozen_c2c_launcher_sha256=protocol.FROZEN_C2C_LAUNCHER_SHA256,
        decoder_helper_files_sha256=protocol.current_c2d_decoder_helper_files_sha256(),
        source_parent_ledger_sha256=protocol.SOURCE_PARENT_LEDGER_SHA256, optimizer="AdamW",
        gradient_diagnostic_steps=protocol.ROUTE_C_C2D_GRAD_DIAG_STEPS, schedule=protocol.ROUTE_C_C2D_SCHEDULE,
        check_grammar_version=protocol.CHECK_GRAMMAR_VERSION, inference_config=protocol.C2D_INFERENCE_CONFIG,
        terminal_updates=600, no_asymmetric_checkpoint_selection=True, c2d_schedule_order_sha256=_schedule_digest(banks["H"]),
        hg_parity_audit=_parity(banks), cells=cells, per_cell_stats=stats, prospective_repricing_preview=preview,
        total_supervised_actor_tokens={c: s["train_actor_tokens"] for c, s in stats.items()},
        memory_overflows=0, prompt_overflows=0, action_overflows=0, conflicts=0, **audits, **maxima,
        **protocol.C2D_PROVENANCE)
    certificate = json.loads(_json(dict(evidence, evidence_sha256=_digest(evidence))))
    for (cell, name), path in paths.items():
        with training.atomic_file(path) as tmp:
            tmp.write_text(_json(banks[cell].pop(name)) + "\n", encoding="utf-8")
    if not synthetic or verify_semantics:
        for cell in protocol.C2D_CELLS:
            load_c2d_cell_datasets(directory, cell, certificate, verify_semantics=True)
    _require(implementation == protocol.current_c2d_implementation_files_sha256(), "C2d source changed during build")
    training.write_json(output, certificate)
    return certificate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("certify",))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    cert = build_and_certify_c2d_datasets(args.out_dir, model=args.model, synthetic=args.synthetic)
    print(_json(cert))


if __name__ == "__main__":
    main()
