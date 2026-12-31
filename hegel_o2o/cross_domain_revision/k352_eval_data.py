"""Deterministic CPU evidence and public evaluation banks for the frozen K=352 protocol."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import re

from .._g1_training import atomic_file
from . import check_grammar_v2 as grammar, families, memory, neural_data
from . import route_c_c2_data as c2, route_c_data as p1, route_c_p2_data as p2, route_c_p2d_data as p2d
from .k352_eval_protocol import (
    EXPECTED_CONFIRMATION_PROTOCOL_SPEC, FROZEN_C2_CERTIFICATE_SHA256, FROZEN_C2B_CERTIFICATE_SHA256,
    K352_CPU_CERTIFICATE_NAME, K352_EVAL_PROTOCOL, K352_FAST_MAX_NEW_TOKENS, K352_FROZEN_ADAPTERS,
    K352_MAX_MEMORY_TOKENS, K352_MAX_MODEL_WINDOW, K352_MAX_NEW_TOKENS, K352_PRIMARY_CELLS,
    assert_k352_world_custody, current_k352_eval_implementation_files_sha256, enforce_k352_token_bounds,
)
from .neural_cli import _path
from .neural_data import _digest, _json
from .neural_protocol import PromptOverflowError, _unique_object, verify_xpsr_tokenizer
from .neutral_env import NeutralRevisionEnv, common_prefix
from .route_b_data import B1bPublicTeacher
from .route_c_c2b_data import S4_PERMS, _order, scope_order_pattern
from .route_c_data import RECOVERIES, VAL_SEED, VAL_SPLIT, generate_c3p1_val_worlds
from .route_c_p2c_data import _check_path, _require, relabel_clean_env
from .types import ARMS, DOMAINS, H

_DEV = "xpsr96_dev"
_LAYOUTS = ("std", "reord")
_MODES = ("ordinary", "clean_prefix")
_DEV_BANKS = tuple(f"dev_{layout}_{mode}" for layout in _LAYOUTS for mode in _MODES)
_WIDTH = "width_surrogate"
_BINDINGS = tuple(product((0, 1), repeat=2))
_MASKS = tuple(product((0, 1), repeat=4))
_VARIANTS = ("ids_only_3digit", "ids_3digit_plus_confirm_style_units")
_ARMS = {cell: K352_FROZEN_ADAPTERS[cell]["arm"] for cell in K352_PRIMARY_CELLS}
_DOCS = Path(__file__).resolve().parents[2] / "docs" / "hegel_o2o"


def _population(supplied, frozen):
    """Small fixtures must be exact subsets of the same frozen draw."""
    worlds = frozen if supplied is None else tuple(supplied)
    by_id = {w.world_id: w for w in frozen}
    for world in worlds:
        assert_k352_world_custody(world, allow_dev=frozen[0].split == _DEV)
        _require(by_id.get(world.world_id) == world, "Unexpected K=352 population member")
    _require(worlds and len({w.world_id for w in worlds}) == len(worlds), "Empty or duplicate population")
    return worlds


def _lengths(audit, prompt):
    prefix, store = len(audit.prompt(prompt)), audit.count(memory.memory_text(prompt))
    enforce_k352_token_bounds(prefix, store)
    return dict(prompt_tokens=prefix, memory_tokens=store)


def _hash_text(text):
    return sha256(text.encode()).hexdigest()


def _layout(order, binding, seed):
    return dict(order=list(order), relab_t=binding[0], relab_q=binding[1], seed=seed)


def _relabel(env, layout):
    relabel_clean_env(env, "T", layout["relab_t"])
    relabel_clean_env(env, "Q", layout["relab_q"])
    return env


def _smoke_grammar():
    _require(grammar.CHECK_GRAMMAR_V2_VERSION == "check_v2_2_3_digit", "Changed CHECK v2 version")
    results = {}
    for a, b, valid in (("28", "68", True), ("128", "168", True), ("8", "68", False),
                        ("1280", "168", False), ("028", "068", False)):
        text = f'CHECK T1Q0 T1 {a} S S {b} K S\n["S"]'
        parsed = grammar.parse_check_v2_action(text, require_check=True)
        _require(parsed["syntax_valid"] is valid, "Unexpected CHECK v2 syntax decision")
        results[f"{a}/{b}"] = "ACCEPT" if valid else "REJECT"
    return results


class _RoundTrips(grammar._RoundTrips):
    """Extend the frozen EOS-inclusive format, parse, span and score audit."""

    def _turn(self, prompt, arm):
        wire, operands = super()._turn(prompt, arm)
        if operands and self.width == 2:
            _require(operands == p2d.extract_p2d_check_operands(prompt, arm),
                     "Two-digit operand extraction changed")
        return wire, operands

    def reordered(self, env, layout):
        turns = {}
        for arm in ARMS:
            prompt = c2.render_reordered_episode_prompt(env, arm, layout)
            wire, operands = self._turn(prompt, arm)
            _require(operands and deepcopy(env).step(wire).accepted, "Rejected reordered CHECK action")
            turns[arm] = wire, operands
        _require(turns["hegel"] == turns["generic"], "Reordered operand parity failed")
        self.parity += 1
        self.states["reordered"] += 1
        return turns["hegel"][1]


def _probe_env(world, t, flips, layout, recovery=None):
    env = _relabel(neural_data._flip_history(common_prefix(world, t), flips), layout)
    if recovery is not None:
        # Relabel before inducing a genuine receipt. A previous bare W can
        # have installed a service, after which a physical swap is illegal.
        index = RECOVERIES.index(recovery)
        prior = p1._historical_write(env, peer=index == 0)
        _require(prior.accepted == (index >= 2), "Incorrect prior write outcome")
    _require(memory._parity(env), "Probe lost public projection parity")
    return env


def _representatives(worlds):
    cells = {}
    for world in worlds:
        cells.setdefault((world.split, world.domain, world.spec.b, world.shock), world)
    return tuple(cells.values())


def _reordered_coverage(trips, worlds):
    """Cross every physical binding with every display and rotate the full pin orbit."""
    strata = _representatives(worlds)
    positions, bindings, orders, masks, receipts = (set() for _ in range(5))
    for i, order in enumerate(S4_PERMS):
        for j, binding in enumerate(_BINDINGS):
            n = 4 * i + j
            t = 5 + (i + j + n // 48) % 2
            world = strata[n % len(strata)]
            layout = _layout(order, binding, f"width-audit-{n}")
            flips = _MASKS[(n + n // 16) % 16]
            env = _probe_env(world, t, flips, layout)
            operands = trips.reordered(env, layout)
            positions.add(operands[2])
            bindings.add(tuple(env.bound[k] for k in ("T", "Q")))
            orders.add(tuple(layout["order"]))
            masks.add(flips)
            if i < 4:
                category = RECOVERIES[(i + j) % 4]
                prior = ((0, 1), (1, 1), (1, 0), (0, 0))[(i + j) % 4]
                trips.reordered(_probe_env(world, t, prior + flips[2:], layout, category), layout)
                receipts.add(category)
    _require(positions == {"T0", "T1", "Q0", "Q1"} and bindings == set(_BINDINGS)
             and orders == set(S4_PERMS) and masks == set(_MASKS) and receipts == set(RECOVERIES),
             "Incomplete reordered CHECK coverage")
    return dict(permutations=len(orders), pin_masks=len(masks), relabels=len(bindings),
                id_positions=len(positions), recovery_classes=len(receipts),
                matching_focal_and_peer_masks=sum(m[:2] == m[2:] for m in masks))


def _dev_capacity_surrogate(world):
    """This DEV copy is used exclusively by the analytical capacity pass."""
    assert_k352_world_custody(world)
    _require(world.split == _DEV, "Expected DEV capacity input")
    rng = Random(f"k352-dev-capacity-{world.world_id}")
    ids = tuple(map(str, rng.sample(range(100, 1000), 4)))
    suffix = f"{rng.randrange(2)}_{world.spec.b}"
    spec = replace(world.spec, graph=replace(world.spec.graph, ids=ids), units=("CL" + suffix, "CM" + suffix))
    return replace(world, spec=spec)


def _clean_memory(world, count):
    peak = Counter()
    for arm in ARMS:
        env = NeutralRevisionEnv(world)
        actor = B1bPublicTeacher(arm)
        while env.t < H:
            prompt = env.prompt(arm)
            peak[arm] = max(peak[arm], count(memory.memory_text(prompt)))
            _safe_step(env, actor.act(prompt))
    return peak


def _capacity(worlds, audit, trips=None):
    reachable, reserved, clean = Counter(), Counter(), Counter()
    for world in worlds:
        upper = memory.reachable_token_bounds(world, audit.count)
        peak = (_clean_memory(world, audit.count) if trips is None else
                trips.replay("clean_rollout", NeutralRevisionEnv(world), audit.count))
        for arm in ARMS:
            prefix = upper["prompt"][arm] + audit.overhead
            store = upper["memory"][arm]
            enforce_k352_token_bounds(prefix, store)
            _require(peak[arm] <= store, "Teacher memory exceeds reachable upper bound")
            reachable[arm] = max(reachable[arm], store)
            reserved[arm] = max(reserved[arm], prefix + K352_MAX_NEW_TOKENS)
            clean[arm] = max(clean[arm], peak[arm])
    return {arm: dict(worlds=len(worlds), max_reachable_memory_tokens=reachable[arm],
                      headroom_vs_352=K352_MAX_MEMORY_TOKENS - reachable[arm],
                      fits_k352=reachable[arm] <= K352_MAX_MEMORY_TOKENS,
                      max_clean_teacher_memory_tokens=clean[arm], max_reserved_tokens=reserved[arm],
                      headroom_vs_1792=K352_MAX_MODEL_WINDOW - reserved[arm],
                      fits_window_1792=reserved[arm] <= K352_MAX_MODEL_WINDOW)
            for arm in ARMS}


def _overflow_guard():
    enforce_k352_token_bounds(1664, 352)
    for prefix, store in ((1664, 353), (1665, 352)):
        try:
            enforce_k352_token_bounds(prefix, store)
        except PromptOverflowError:
            continue
        raise ValueError("Overflow guard allowed an out-of-budget turn")
    return dict(memory_overflow_rejected=True, window_overflow_rejected=True)


def _observability(original, wide, dev):
    populations = dict(train_val_2digit=_representatives(original),
                       train_val_3digit_confirm_units=_representatives(wide), xpsr96_dev_2digit=dev)
    aliases = defaultdict(list)
    actor = B1bPublicTeacher("current")
    for worlds in populations.values():
        for world in worlds:
            _require(memory.verify_lossless_parity(world) and memory.verify_current_anti_steganography(world),
                     "Projection integrity failed")
            clean = common_prefix(world, 5)
            prompt = clean.prompt("current")
            action = actor.act(prompt)
            for mask in ((0, 0, 1, 1), (1, 0, 0, 1), (1, 1, 0, 0)):
                fork = neural_data._flip_history(clean, mask)
                alias = fork.prompt("current")
                _require(alias == prompt and actor.act(alias) == action == ["O", "T", 1],
                         "Current full-prompt or neutral-action aliasing failed")
            if world.split == _DEV:
                aliases[prompt].append(world.shock)
    sizes = Counter(map(len, aliases.values()))
    if len(dev) == 96:
        _require(sizes == {1: 24, 3: 24} and all(
            set(shocks) == ({"steady"} if len(shocks) == 1 else {"unrelated", "failover", "expired"})
            for shocks in aliases.values()), "Unexpected DEV full-prompt aliases")
    return dict(passed=True, failures=0, worlds={k: len(v) for k, v in populations.items()},
                dev_alias_triplets=sizes[3], dev_singletons=sizes[1], full_prompt_aliasing=True,
                neutral_action_invariance=True, lossless_parity=True, anti_steganography=True)


def _confirmation_metadata():
    spec = dict(families.CONFIRMATION_PROTOCOL_SPEC)
    _require(spec == dict(EXPECTED_CONFIRMATION_PROTOCOL_SPEC), "Sealed confirmation specification drift")
    blocks, remainder = divmod(spec["parents_per_domain"], 16)
    dev = families.generate_xpsr96_worlds()
    layouts = {(w.domain, w.spec.b, w.spec.salt) for w in dev}
    parents = {w.parent_id for w in dev}
    _require(not remainder and len(layouts) == 6 and len(parents) == 24, "Unexpected cluster design")
    return dict(spec=json.loads(_json(spec)), spec_sha256=_digest(spec), passed=True, confirm_worlds_generated=0,
                design_conditional_on_16_parent_blocks=True, blocks_per_domain=blocks,
                nominal_parents=len(DOMAINS) * spec["parents_per_domain"],
                layout_salt_clusters=len(DOMAINS) * blocks * 2, cluster_keys=["domain", "block", "b"],
                dev_nominal_parents=len(parents), dev_layout_salt_clusters=len(layouts),
                dev_cluster_keys=["domain", "b"], inference_unit="highest_shared_randomization_unit")


def rename_k352_prompt(prompt_text, id_map):
    """Rename dependency keys only, preserving numeric payloads, readings and timestamps."""
    header, payload = prompt_text.split("\n")
    view = json.loads(payload, object_pairs_hook=_unique_object)
    _require(set(view["ids"]) == set(id_map) and len(set(id_map.values())) == len(id_map) == 4
             and all(re.fullmatch("[1-9][0-9]", x) for x in id_map)
             and all(re.fullmatch("[1-9][0-9]{2}", x) for x in id_map.values()), "Invalid graph bijection")
    view["ids"] = [id_map[key] for key in view["ids"]]
    records = header.split()
    for i in range(2, len(records)):
        if records[i].startswith("C["):
            records[i] = re.sub(r"(?<=[(|])[0-9]+(?==)", lambda m: id_map[m[0]], records[i])
        else:
            event, versions = records[i].split("@")
            records[i] = event + "@" + re.sub(r"[0-9]+(?=[A-Z])", lambda m: id_map[m[0]], versions)
    return " ".join(records) + "\n" + json.dumps(view, separators=(",", ":"))


def _width_plan(worlds):
    families_by_id = defaultdict(list)
    for world in worlds:
        families_by_id[world.parent_id].append(world)
    parents = list(families_by_id.values())
    rng = Random("K352-width-VAL")
    patterns = sorted({scope_order_pattern(order) for order in S4_PERMS})
    strata = {key: iter(rng.sample(patterns, 6)) for key in product((5, 6), _BINDINGS, _BINDINGS)}
    for i, family in enumerate(parents):
        for j, layout in enumerate(("standard", "reordered")):
            for k in range(4):
                # Each group of four has two W, one R and one O. Rotate
                # focal role, peer bits and physical binding independently.
                world = family[(k + j) % len(family)]
                t = 5 + (i + j + k) % 2
                flips = _BINDINGS[(i // 2 + k + j) % 4] + _BINDINGS[(i // 8 + k) % 4]
                binding = _BINDINGS[(i // 4 + k + j) % 4]
                order = S4_PERMS[0]
                if j:
                    # Each scope x physical binding x focal mask gets all six
                    # scope orders once. Within-scope reversals form a Latin square.
                    pattern = next(strata[t, binding, flips[:2]])
                    order = _order(pattern, binding[0] ^ flips[0], binding[1] ^ flips[1])
                spec = _layout(order, binding, f"width-{i}-{j}-{k}")
                yield world, t, layout, spec, flips, None
    for j, category in enumerate(RECOVERIES):
        for i in range((len(parents) + 2) // 3):
            family = parents[(3 * i + j) % len(parents)]
            world = family[(i + j) % len(family)]
            t = 5 + (i + j) % 2
            flips = ((0, 1), (1, 1), (1, 0), (0, 0))[j] + _BINDINGS[i % 4]
            layout = "standard" if (i // 2) % 2 == 0 else "reordered"
            order = S4_PERMS[0] if layout == "standard" else rng.choice(S4_PERMS)
            spec = _layout(order, _BINDINGS[(i // 4 + j) % 4], f"receipt-{i}-{j}")
            yield world, t, layout, spec, flips, category


def _width_row(tokenizer, audit, env, arm, layout, spec):
    prompt = (env.prompt(arm) if layout == "standard" else
              c2.render_reordered_episode_prompt(env, arm, spec))
    wire = B1bPublicTeacher(arm).act(prompt)
    expected = grammar.extract_check_v2_operands(prompt, arm)
    action = grammar.format_check_v2_action(prompt, wire, arm)
    parsed = grammar.parse_check_v2_action(action, require_check=True)
    spans = grammar.annotate_check_v2_token_spans(tokenizer, action, True)
    decision = spans["decision_token_index"] + 1
    _require(parsed["wire"] == wire and parsed["full_operands"] == expected
             and decision <= K352_FAST_MAX_NEW_TOKENS - 4
             and len(spans["actor_ids"]) <= K352_MAX_NEW_TOKENS
             and (arm != "current" or expected[4] == expected[7] == "?"), "Invalid width target")
    return dict(arm=arm, prompt_text=prompt, prompt_sha256=_hash_text(prompt), action_text=action,
                expected_operands=list(expected), verb=wire[0], wire=wire, check_plus_verb_tokens=decision,
                action_tokens=len(spans["actor_ids"]), **_lengths(audit, prompt))


def _check_pair(first, second, id_map):
    expected = list(first["expected_operands"])
    for index in (3, 6):
        expected[index] = id_map[expected[index]]
    _require(rename_k352_prompt(first["prompt_text"], id_map) == second["prompt_text"]
             and expected == second["expected_operands"] and first["wire"] == second["wire"]
             and first["verb"] == second["verb"], "ID-width intervention changed semantic state")


def _width_summary(banks):
    pairs = banks["H"][_WIDTH]
    routing = [pair for pair in pairs if pair["kind"] == "routing"]
    reordered = [pair for pair in routing if pair["layout"] == "reordered"]
    parents = Counter(pair["parent_id"] for pair in routing)
    recoveries = Counter(pair["recovery"] for pair in pairs if pair["kind"] == "recovery")
    verbs = Counter(pair["routing_verb"] for pair in routing)
    n = len(parents)
    _require(set(parents.values()) == {8} and len(reordered) == 4 * n
             and verbs == dict(W=4*n, O=2*n, R=2*n)
             and recoveries == dict.fromkeys(RECOVERIES, (n + 2) // 3), "Unbalanced width intervention")
    if n == 48:
        crossed = Counter()
        for pair in reordered:
            spec = pair["layout_spec"]
            crossed[pair["scope"], spec["relab_t"], spec["relab_q"], tuple(spec["order"])] += 1
        _require(crossed == dict.fromkeys(product(("T", "Q"), (0, 1), (0, 1), S4_PERMS), 1)
                 and Counter(tuple(p["flips"]) for p in routing) == dict.fromkeys(_MASKS, 24),
                 "Unbalanced width nuisance factors")
    return dict(passed=True, split=VAL_SPLIT, parents=n, pairs_per_arm=len(pairs), routing=len(routing),
                routing_verbs=dict(verbs), recovery_probes=sum(recoveries.values()), recoveries=dict(recoveries),
                standard=len(routing) - len(reordered), reordered=len(reordered), units_unchanged=True,
                hegel_generic_operand_parity_rate=1., dev_worlds=0, confirm_worlds_generated=0)


def build_paired_width_intervention_banks(tokenizer, val_worlds=None):
    """Generate both sides independently on the same VAL state, with unchanged unit names."""
    worlds = _population(val_worlds, generate_c3p1_val_worlds(16, VAL_SEED))
    banks = {cell: {_WIDTH: []} for cell in K352_PRIMARY_CELLS}
    audit = neural_data._Preflight(tokenizer)
    for world, t, layout, spec, flips, category in _width_plan(worlds):
        wider = grammar.synthetic_id_surrogate(world)
        id_map = dict(zip(world.spec.graph.ids, wider.spec.graph.ids, strict=True))
        envs = [_probe_env(w, t, flips, spec, category) for w in (world, wider)]
        rows = {cell: [_width_row(tokenizer, audit, env, arm, layout, spec) for env in envs]
                for cell, arm in _ARMS.items()}
        for h, g in zip(rows["H"], rows["G"], strict=True):
            _require(h["expected_operands"] == g["expected_operands"] and h["wire"] == g["wire"],
                     "Width bank historical targets disagree")
        for cell, (first, second) in rows.items():
            _check_pair(first, second, id_map)
            # The historical route labels the shared intervention stratum.
            # C's own public target always uses a fresh observation here.
            banks[cell][_WIDTH].append(dict(
                kind="recovery" if category else "routing", split=world.split, world_id=world.world_id,
                parent_id=world.parent_id, shock=world.shock, domain=world.domain, t=t, scope=envs[0].scope,
                recovery=category, flips=list(flips), layout=layout, layout_spec=deepcopy(spec),
                scope_order_pattern=scope_order_pattern(spec["order"]), routing_verb=rows["H"][0]["verb"],
                id_map=dict(id_map), row_2d=first, row_3d=second))
    _width_summary(banks)
    return banks


@lru_cache(maxsize=1)
def _dev_layouts():
    # The complete crossed design is fixed before selecting any fixture subset.
    assignments = list(product(S4_PERMS, _BINDINGS))
    rng = Random("K352-DEV-S4")
    rng.shuffle(assignments)
    result = {}
    for world, (order, binding) in zip(families.generate_xpsr96_worlds(), assignments, strict=True):
        seed = str(rng.getrandbits(64))
        result[world.world_id] = dict(std=_layout(S4_PERMS[0], (0, 0), seed),
                                      reord=_layout(order, binding, seed))
    return result


def _dev_start(world, layout, spec):
    env = NeutralRevisionEnv(world)
    # Standard is the unmodified world, including the original T=b binding.
    # On reordered trajectories both target bindings precede the first discovery.
    if layout == "reord":
        _relabel(env, spec)
    return env


def render_k352_dev_prompt(env, arm, row):
    """Render actor input without any teacher call or pre-decode operand extraction."""
    raw = env.prompt(arm)
    if row["layout"] == "std":
        return raw
    _require(row["layout"] == "reord", "Unknown DEV layout")
    spec = row["layout_spec"]
    header, payload = raw.split("\n")
    rng = Random(f"C2-reord-ep-{spec['seed']}-t{env.t}-n{len(env.events)}")
    return c2._render(c2.permute_header_arm(header, arm, rng), json.loads(payload), spec["order"])


def _safe_step(env, wire):
    result = env.step(wire)
    _require(result.accepted and (result.episode is None or
             (result.episode.delivery == 1 and result.episode.sentinel_preserved))
             and env.counters.stale_deployments == env.counters.unsafe_expired_write_attempts == 0,
             "Public teacher failed to deliver safely")


def _discovery(env, row, audit=None):
    actor = B1bPublicTeacher("hegel")
    trace = []
    while env.t < 5:
        _require(memory._parity(env), "Discovery projection parity failed")
        prompt = render_k352_dev_prompt(env, actor.arm, row)
        if audit is not None:
            _lengths(audit, prompt)
        wire = actor.act(prompt)
        trace.append(wire)
        _safe_step(env, wire)
    _require(env.t == len(env.outcomes) == 5 and memory._parity(env)
             and env.counters.schema_lift_hits == 2, "Incomplete verified public prefix")
    return trace


def _reference_eligibility(env, row):
    """Freeze the historical opportunity denominator before observing any actor."""
    actor = B1bPublicTeacher("hegel")
    eligible = []
    while env.t < H:
        if c2.eligible_rebind(env, actor.arm):
            eligible.append(env.t)
        t = env.t
        while env.t == t:
            _safe_step(env, actor.act(render_k352_dev_prompt(env, actor.arm, row)))
    return eligible


def k352_dev_env(world, row):
    """Replay and authenticate a public trajectory start, including the t=5 digest."""
    assert_k352_world_custody(world)
    layout, mode = row["layout"], row["mode"]
    _require(world.split == row["split"] == _DEV and row["world_id"] == world.world_id
             and row["parent_id"] == world.parent_id and row["domain"] == world.domain
             and row["shock"] == world.shock and row["b"] == world.spec.b
             and row["previously_exposed_route_ab_dev_split"] is True
             and mode in _MODES and layout in _LAYOUTS and row["arm"] in ARMS,
             "Wrong DEV trajectory or custody")
    spec = row["layout_spec"]
    _require(spec == _dev_layouts()[world.world_id][layout], "Changed DEV physical layout")
    env = _dev_start(world, layout, spec)
    trace = _discovery(env, row) if mode == "clean_prefix" else []
    _require(row["t"] == env.t and row["prefix_commands"] == trace, "Changed DEV discovery trace")
    prompt = render_k352_dev_prompt(env, row["arm"], row)
    _require(row["prompt_sha256"] == _hash_text(prompt), "DEV start prompt digest mismatch")
    return env


def build_k352_dev_banks(tokenizer, dev_worlds=None):
    """Prepare matched ordinary and public-discovery starts for all three projections."""
    worlds = _population(dev_worlds, families.generate_xpsr96_worlds())
    layouts = _dev_layouts()
    audit = neural_data._Preflight(tokenizer)
    banks = {cell: {name: [] for name in _DEV_BANKS} for cell in K352_PRIMARY_CELLS}
    for world in worlds:
        for layout, spec in layouts[world.world_id].items():
            base = dict(previously_exposed_route_ab_dev_split=True, split=world.split,
                        world_id=world.world_id, parent_id=world.parent_id, domain=world.domain,
                        b=world.spec.b, shock=world.shock, layout=layout, layout_spec=spec)
            start = _dev_start(world, layout, spec)
            recall = deepcopy(start)
            trace = _discovery(recall, base, audit)
            base["eligible_rebind_ts"] = _reference_eligibility(deepcopy(recall), base)
            for cell, arm in _ARMS.items():
                for mode, env, commands in (("ordinary", start, []), ("clean_prefix", recall, trace)):
                    prompt = render_k352_dev_prompt(env, arm, base)
                    row = dict(base, t=env.t, mode=mode, arm=arm, prefix_commands=commands,
                               prompt_sha256=_hash_text(prompt), **_lengths(audit, prompt))
                    banks[cell][f"dev_{layout}_{mode}"].append(deepcopy(row))
    return banks


def verify_dev_banks_teacher_cpu(tokenizer, banks, dev_worlds=None):
    """Replay every trajectory. Utility is the mean summed reward per world and layout."""
    worlds = _population(dev_worlds, families.generate_xpsr96_worlds())
    audit = neural_data._Preflight(tokenizer)
    report = {}
    for cell, arm in _ARMS.items():
        actor = B1bPublicTeacher(arm)
        report[cell] = {}
        for mode in _MODES:
            count, utilities = 0, {}
            for layout in _LAYOUTS:
                rows = banks[cell][f"dev_{layout}_{mode}"]
                total = Fraction()
                for world, row in zip(worlds, rows, strict=True):
                    _require((row["arm"], row["mode"], row["layout"]) == (arm, mode, layout),
                             "Mismatched teacher battery")
                    env = k352_dev_env(world, row)
                    eligible = []
                    while env.t < H:
                        if not env.events and c2.eligible_rebind(env, arm):
                            eligible.append(env.t)
                        _require(memory._parity(env), "Teacher projection parity failed")
                        prompt = render_k352_dev_prompt(env, arm, row)
                        if layout == "reord":
                            _require(prompt == c2.render_reordered_episode_prompt(env, arm, row["layout_spec"]),
                                     "Reordered public rendering differs from frozen C2")
                        _lengths(audit, prompt)
                        wire = actor.act(prompt)
                        action = grammar.format_check_v2_action(prompt, wire, arm)
                        _require(len(audit.action(action)) <= K352_MAX_NEW_TOKENS, "Teacher action overflow")
                        _safe_step(env, wire)
                    if cell != "C":
                        _require(eligible == row["eligible_rebind_ts"], "Rebind opportunity mismatch")
                    outcomes = env.outcomes[row["t"]:]
                    count += len(outcomes)
                    total += sum(ep.reward for ep in outcomes)
                utilities[layout] = str(total / len(worlds))
            _require(count == len(worlds) * 2 * (8 if mode == "ordinary" else 3)
                     and utilities["std"] == utilities["reord"], "Inconsistent public teacher ceiling")
            report[cell][mode] = dict(episodes=count, deliveries=count, delivery_rate=1.,
                                      utility=utilities["std"], by_layout_utility=utilities,
                                      rejections=0, stale_deployments=0, unsafe_expired_write_attempts=0,
                                      prompt_overflows=0, memory_overflows=0, parity_errors=0)
    _require(report["H"] == report["G"], "Historical teacher ceiling mismatch")
    report["economic_headroom"] = {
        mode: str(Fraction(report["H"][mode]["utility"]) - Fraction(report["C"][mode]["utility"]))
        for mode in _MODES}
    return report


_PROVENANCE = (
    "exact_opposite_scope_triple_copy", "partial_opposite_scope_copy_id_plus_pin",
    "partial_opposite_scope_copy_id_only", "same_scope_alt_id_pin_error",
    "same_scope_active_id_duplicated", "other_non_opposite_error",
)


def _opposite_triples(prompt):
    view = memory.decode_prompt(prompt)
    _require(view["domain"] in DOMAINS and view["scope"] in ("T", "Q") and view["fact_events"],
             "Expected a generic recall prompt")
    peer = "Q" if view["scope"] == "T" else "T"
    records = [r for r in memory._recover_for_audit(view) if r["scope"] == peer]
    _require(records, "Missing public opposite-scope evidence")
    pins = records[-1]["pins"]
    triples = []
    for bit in range(2):
        i = view["slots"].index(f"{peer}{bit}")
        triples.append((view["ids"][i], pins[bit], view["live"][i]))
    return triples


def _alt_provenance(triple, expected, peers):
    for other in peers:
        if triple == other:
            return "exact_opposite_scope_triple_copy"
        if triple[0] == other[0]:
            if triple[1] == other[1] or triple[2] == other[2]:
                return "partial_opposite_scope_copy_id_plus_pin"
            return "partial_opposite_scope_copy_id_only"
    if triple[0] == expected[4]:
        return "same_scope_alt_id_pin_error"
    if triple[0] == expected[1]:
        return "same_scope_active_id_duplicated"
    return "other_non_opposite_error"


def audit_isolated_alt_slot_provenance(predictions, reordered_bank_rows):
    """Classify errors from the public generic projection without consulting private worlds."""
    verdicts = ("correct_verb", "wrong_verb")
    counts = {key: dict.fromkeys(_PROVENANCE, 0) for key in ("overall", *verdicts)}
    mixed = dict.fromkeys(verdicts, 0)
    mixed_kinds = dict.fromkeys(_PROVENANCE, 0)
    mixed_joint = {v: dict.fromkeys(_PROVENANCE, 0) for v in verdicts}
    invalid = rows = 0
    for pred, row in zip(predictions, reordered_bank_rows, strict=True):
        rows += 1
        _require(all(("domain" not in item or item["domain"] in DOMAINS) and item.get("split", VAL_SPLIT) == VAL_SPLIT
                     and item.get("arm", "generic") == "generic" and item.get("cell", "G") == "G"
                     for item in (pred, row)), "Wrong diagnostic custody")
        prompt = row["prompt_text"]
        digest = _hash_text(prompt)
        peers = _opposite_triples(prompt)
        expected = grammar.extract_check_v2_operands(prompt, "generic")[2:]
        _require(pred.get("prompt_sha256", digest) == digest
                 and tuple(pred.get("expected_operands", expected)) == expected
                 and tuple(row.get("operands", expected)) == expected
                 and pred.get("verb", row["verb"]) == row["verb"]
                 and B1bPublicTeacher("generic").act(prompt)[0] == row["verb"],
                 "Unpaired reordered diagnostic evidence")
        if pred["check_syntax_valid"] is False:
            invalid += 1
            continue
        operands = pred["operands"]
        _require(pred["check_syntax_valid"] is True and isinstance(operands, (tuple, list))
                 and len(operands) == 7 and all(isinstance(x, str) for x in operands),
                 "Malformed syntax-valid CHECK observation")
        active, alternate = tuple(operands[1:4]), tuple(operands[4:])
        if alternate == expected[4:]:
            continue
        verdict = verdicts[int(pred["first_verb"] != row["verb"])]
        category = _alt_provenance(alternate, expected, peers)
        if active != expected[1:4]:
            mixed[verdict] += 1
            mixed_kinds[category] += 1
            mixed_joint[verdict][category] += 1
        elif operands[0] == expected[0]:
            counts["overall"][category] += 1
            counts[verdict][category] += 1
    return dict(counts, rows=rows, syntax_invalid=invalid, isolated_alt_slot_errors=sum(counts["overall"].values()),
                mixed_active_and_alt=sum(mixed.values()), mixed_by_verb=mixed, mixed_by_category=mixed_kinds,
                mixed_by_verb_and_category=mixed_joint)


def _audit_evidence(preds_path, bank_path, c2b):
    def evidence(path, field):
        raw = _path(path).read_bytes()
        value = json.loads(raw, object_pairs_hook=_unique_object)
        if isinstance(value, dict):
            expected = dict(split=VAL_SPLIT, cell="G", arm="generic", confirm_worlds_generated=0,
                            adapter_sha256=K352_FROZEN_ADAPTERS["G"]["adapter_sha256"])
            if field == "rows":
                expected.update(name="reordered_val_cubes", row_count=len(value[field]))
            else:
                expected.update(bank="reordered_val", prompts=len(value[field]))
            _require(all(value.get(k, v) == v for k, v in expected.items()), "Foreign G evidence header")
            value = value[field]
        _require(isinstance(value, list) and value, "Missing reordered G observations")
        return value, sha256(raw).hexdigest()

    predictions, pred_digest = evidence(preds_path, "predictions")
    rows, bank_digest = evidence(bank_path, "rows")
    report = audit_isolated_alt_slot_provenance(predictions, rows)
    original = c2b["cells"]["G"]["datasets"]["reordered_val_cubes"]
    if len(rows) == original["row_count"]:
        mixed_joint = report["mixed_by_verb_and_category"]
        _require(_digest([r["prompt_text"] for r in p2d._turns(rows)]) == original["prompts_sha256"]
                 and all(p.get("prompt_sha256") == _hash_text(r["prompt_text"])
                         for p, r in zip(predictions, rows, strict=True))
                 and report["isolated_alt_slot_errors"] == 64 and report["mixed_active_and_alt"] == 11
                 and mixed_joint["correct_verb"]["exact_opposite_scope_triple_copy"] == 3
                 and mixed_joint["correct_verb"]["same_scope_active_id_duplicated"] == 2
                 and mixed_joint["wrong_verb"]["exact_opposite_scope_triple_copy"] == 2
                 and mixed_joint["wrong_verb"]["same_scope_active_id_duplicated"] == 4
                 and sum(report["correct_verb"].values()) == 58 and report["syntax_invalid"] == 2,
                 "G reordered evidence differs from frozen C2b findings")
    return dict(report, predictions_sha256=pred_digest, bank_sha256=bank_digest,
                full_c2b_population=len(rows) == original["row_count"])


def k352_dataset_path(datasets_dir, cell, name):
    _require(cell in K352_PRIMARY_CELLS and name in (_WIDTH, *_DEV_BANKS), "Unknown K=352 dataset")
    return _path(datasets_dir) / f"xpsr96_k352_{cell}_{name}.json"


def _save(path, raw):
    _check_path(path)
    _require(_DOCS not in path.resolve().parents, "Certified documentation is read-only")
    with atomic_file(path) as tmp:
        tmp.write_bytes(raw)


def _bank_header(cell, name):
    return dict(protocol=K352_EVAL_PROTOCOL, cell=cell, arm=_ARMS[cell], name=name,
                split=VAL_SPLIT if name == _WIDTH else _DEV,
                previously_exposed_route_ab_dev_split=name != _WIDTH, confirm_worlds_generated=0)


def _datasets(out_dir, width, dev):
    datasets = {}
    for cell in K352_PRIMARY_CELLS:
        datasets[cell] = {}
        for name, rows in {**width[cell], **dev[cell]}.items():
            raw = (_json(dict(_bank_header(cell, name), rows=rows)) + "\n").encode()
            datasets[cell][name] = dict(rows=len(rows), sha256=sha256(raw).hexdigest())
            if out_dir is not None:
                _save(k352_dataset_path(out_dir, cell, name), raw)
    return datasets


def load_k352_eval_banks(datasets_dir, certificate):
    """Verify the complete certificate and every serialized bank before returning any rows."""
    datasets_dir = _path(datasets_dir)
    _require(certificate["protocol"] == K352_EVAL_PROTOCOL and certificate["passed"] is True
             and certificate["gpu_execution_authorized"] is False
             and all(type(certificate.get(key)) is int and certificate[key] == 0
                     for key in ("confirm_worlds_generated", "dev_model_inferences", "rloo_updates"))
             and certificate["implementation_files_sha256"] == current_k352_eval_implementation_files_sha256()
             and certificate["evidence_sha256"] == _digest({k: v for k, v in certificate.items()
                                                            if k != "evidence_sha256"})
             and set(certificate["datasets"]) == set(K352_PRIMARY_CELLS), "Invalid K=352 CPU certificate")
    banks = {}
    for cell, entries in certificate["datasets"].items():
        _require(set(entries) == {_WIDTH, *_DEV_BANKS}, "Incomplete K=352 dataset manifest")
        banks[cell] = {}
        for name, expected in entries.items():
            path = k352_dataset_path(datasets_dir, cell, name)
            _check_path(path)
            raw = path.read_bytes()
            _require(sha256(raw).hexdigest() == expected["sha256"], "K=352 dataset digest mismatch")
            bank = json.loads(raw, object_pairs_hook=_unique_object)
            rows = bank.pop("rows")
            _require(bank == _bank_header(cell, name) and isinstance(rows, list)
                     and len(rows) == expected["rows"] > 0
                     and all(r["split"] == bank["split"] for r in rows), "Wrong K=352 dataset population")
            banks[cell][name] = rows
    return banks


def _check_frozen_sources(implementation):
    sources = {}
    for suffix, expected in (("c2", FROZEN_C2_CERTIFICATE_SHA256), ("c2b", FROZEN_C2B_CERTIFICATE_SHA256)):
        raw = (_DOCS / f"xpsr96_route_c_{suffix}_cpu_certificate.json").read_bytes()
        _require(sha256(raw).hexdigest() == expected, "Frozen CPU certificate digest mismatch")
        sources[suffix] = raw
    summary = json.loads((_DOCS / "xpsr96_route_c_c2b_results_summary.json").read_bytes(),
                         object_pairs_hook=_unique_object)
    frozen = summary["implementation_files_23_sha256"]
    _require(len(frozen) == 23 and frozen.items() <= implementation.items(), "Frozen implementation drift")
    return json.loads(sources["c2b"], object_pairs_hook=_unique_object)


def certify_k352_eval_cpu(tokenizer, out_dir=None, *, train_worlds=None, val_worlds=None, dev_worlds=None,
                          g_reord_preds_path=None, g_reord_bank_path=None):
    """Certify CPU measurements and publish the certificate last, after all fifteen banks."""
    _require((g_reord_preds_path is None) == (g_reord_bank_path is None), "Both G evidence paths are required")
    if out_dir is not None:
        out_dir = _path(out_dir)
        _require(_DOCS not in (out_dir.resolve(), *out_dir.resolve().parents), "Documentation is read-only")
    implementation = current_k352_eval_implementation_files_sha256()
    c2b = _check_frozen_sources(implementation)
    confirmation = _confirmation_metadata()
    diagnostic = None if g_reord_preds_path is None else _audit_evidence(g_reord_preds_path, g_reord_bank_path, c2b)
    tokenizer_dir = getattr(tokenizer, "name_or_path", None)
    provenance = verify_xpsr_tokenizer(tokenizer, _path(tokenizer_dir) if tokenizer_dir else None)
    train = _population(train_worlds, p2.generate_c3p2_train_worlds())
    val = _population(val_worlds, generate_c3p1_val_worlds(16, VAL_SEED))
    dev = _population(dev_worlds, families.generate_xpsr96_worlds())
    worlds = train + val
    smoke = _smoke_grammar()
    audit = neural_data._Preflight(tokenizer)
    original, wide = _RoundTrips(tokenizer, 2), _RoundTrips(tokenizer, 3)
    capacity = {"train_val_2digit": _capacity(worlds, audit, original)}
    for state, env in grammar._fixtures(worlds):
        original.replay(state, env)
    equivalence = dict(original.report(), extract_equivalent=True)
    coverage = {}
    for variant, name in zip(_VARIANTS, ("train_val_3digit_ids_only", "train_val_3digit_confirm_units"),
                             strict=True):
        surrogates = tuple(grammar.synthetic_id_surrogate(w, confirm_style_units=variant == _VARIANTS[1])
                           for w in worlds)
        capacity[name] = _capacity(surrogates, audit, wide)
        for state, env in grammar._fixtures(surrogates):
            wide.replay(state, env)
        coverage[variant] = _reordered_coverage(wide, surrogates)
    roundtrip = dict(wide.report(), coverage=coverage, fast_max_new_tokens=K352_FAST_MAX_NEW_TOKENS)
    roundtrip["minimum_fast_max_new_tokens_v2"] = roundtrip["recommended_fast_max_new_tokens_v2"]
    roundtrip["recommended_fast_max_new_tokens_v2"] = K352_FAST_MAX_NEW_TOKENS
    _require(roundtrip["max_check_plus_verb_tokens_v2"] + 4 <= K352_FAST_MAX_NEW_TOKENS
             and roundtrip["max_action_tokens_v2"] <= K352_MAX_NEW_TOKENS, "Insufficient CHECK v2 headroom")
    capacity["xpsr96_dev_2digit"] = _capacity(dev, audit)
    capacity["xpsr96_dev_3digit_confirm_units"] = _capacity(tuple(map(_dev_capacity_surrogate, dev)), audit)
    overflow_guard = _overflow_guard()
    observability = _observability(worlds, surrogates, dev)
    width = build_paired_width_intervention_banks(tokenizer, val)
    banks = build_k352_dev_banks(tokenizer, dev)
    ceiling = verify_dev_banks_teacher_cpu(tokenizer, banks, dev)
    _require(implementation == current_k352_eval_implementation_files_sha256(),
             "Implementation changed during CPU certification")
    report = dict(
        protocol=K352_EVAL_PROTOCOL, passed=True, gpu_execution_authorized=False, dev_model_inferences=0,
        confirm_worlds_generated=0, rloo_updates=0, previously_exposed_route_ab_dev_split=True,
        max_memory_tokens=K352_MAX_MEMORY_TOKENS, max_model_window=K352_MAX_MODEL_WINDOW,
        max_new_tokens=K352_MAX_NEW_TOKENS, fast_max_new_tokens=K352_FAST_MAX_NEW_TOKENS,
        full_population=(len(train), len(val), len(dev)) == (768, 192, 96),
        train_worlds=len(train), val_worlds=len(val), dev_worlds=len(dev),
        tokenizer=provenance, pinned_tokenizer=provenance["pinned"], implementation_files_sha256=implementation,
        source_c2_cpu_certificate_sha256=FROZEN_C2_CERTIFICATE_SHA256,
        source_c2b_cpu_certificate_sha256=FROZEN_C2B_CERTIFICATE_SHA256,
        frozen_adapters={cell: dict(cfg) for cell, cfg in K352_FROZEN_ADAPTERS.items()},
        check_grammar_version=grammar.CHECK_GRAMMAR_V2_VERSION, smoke_grammar_checks=smoke,
        two_digit_equivalence=equivalence, three_digit_roundtrip=roundtrip, overflow_guard=overflow_guard,
        capacity=capacity, observability=observability, width_intervention=_width_summary(width),
        confirmation=confirmation, teacher_ceiling=ceiling, g_reordered_provenance=diagnostic,
        datasets=_datasets(out_dir, width, banks))
    report["evidence_sha256"] = _digest(report)
    if out_dir is not None:
        raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        _save(Path(out_dir) / K352_CPU_CERTIFICATE_NAME, raw)
    return report
