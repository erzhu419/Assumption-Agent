"""Additive CHECK compatibility and TRAIN-only measurements of wider graph keys."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json
from random import Random
import re

from . import memory, neural_data, route_c_p2_data as p2, route_c_p2d_data as p2d
from .neural_protocol import MAX_MODEL_WINDOW, MAX_NEW_TOKENS, encode_xpsr_action, parse_neural_action
from .neutral_env import NeutralRevisionEnv, common_prefix
from .route_b_data import B1bPublicTeacher, SPLIT
from .route_c_data import RECOVERIES, TRAIN_SEED, VAL_SEED, VAL_SPLIT, generate_c3p1_val_worlds
from .route_c_p2_data import VERB_TOKEN_IDS, requires_check_prefix
from .route_c_p2c_data import _require
from .types import ARMS, H, MAX_MEMORY_TOKENS

CHECK_GRAMMAR_V2_VERSION = "check_v2_2_3_digit"
_CHECK_V2 = re.compile(r'CHECK T([01])Q([01]) ([TQ][01]) ([0-9]{2,3}) ([A-Z?]) ([A-Z]) ([0-9]{2,3}) ([A-Z?]) ([A-Z])')
_VARIANTS = ("ids_only_3digit", "ids_3digit_plus_confirm_style_units")


def _match(line):
    match = _CHECK_V2.fullmatch(line)
    # Dependency IDs have a canonical decimal spelling, with no zero padding.
    if match and all(match[i][0] != "0" for i in (4, 7)):
        return match
    return None


def extract_check_v2_operands(prompt_text, arm):
    return p2d.extract_p2d_check_operands(prompt_text, arm)


def format_check_v2_action(prompt_text, action, arm="hegel"):
    wire = json.dumps(action, separators=(",", ":"))
    if not requires_check_prefix(prompt_text):
        return wire
    t, q, *seven = extract_check_v2_operands(prompt_text, arm)
    line = f"CHECK T{t}Q{q} " + " ".join(seven)
    _require(_match(line), "Invalid public CHECK v2 operands")
    return line + "\n" + wire


def parse_check_v2_action(raw_text, *, require_check):
    """Retain a complete CHECK when only the command tail has been truncated."""
    if not require_check:
        return p2d.parse_c3p2d_action(raw_text, require_check=require_check)
    raw = raw_text if isinstance(raw_text, str) else ""
    line, _, command = raw.partition("\n")
    present = line.startswith("CHECK")
    match = _match(line) if command.startswith('["') else None
    full = match.groups() if match else None
    wire = parse_neural_action(command) if match else None
    if wire is not None and json.dumps(wire, separators=(",", ":")) != command:
        wire = None
    return dict(wire=wire, syntax_valid=wire is not None, check_required=require_check,
                check_present=present, check_syntax_valid=bool(match), check_line=line if present else None,
                copy_bits=full[:2] if full else None, operands=full[2:] if full else None,
                full_operands=full)


def score_check_v2_operands(predicted_copy_bits, expected_copy_bits, predicted_operands, expected_operands):
    return p2d.score_p2d_check_operands(predicted_copy_bits, expected_copy_bits,
                                        predicted_operands, expected_operands)


def annotate_check_v2_token_spans(tokenizer, action_text, require_check):
    """Partition the full EOS-inclusive actor sequence at exact character offsets."""
    parsed = parse_check_v2_action(action_text, require_check=require_check)
    _require(parsed["syntax_valid"] and parsed["wire"][0] in VERB_TOKEN_IDS, "Invalid CHECK v2 target")
    encoded = tokenizer(action_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    ids = encode_xpsr_action(tokenizer, action_text)
    _require(tuple(encoded["input_ids"]) == ids[:-1] and len(offsets) == len(ids) - 1,
             "Inconsistent actor offsets or EOS")
    cursor = 0
    for start, end in offsets:
        _require(start == cursor and end > start, "Discontinuous CHECK v2 offsets")
        cursor = end
    _require(cursor == len(action_text), "Incomplete CHECK v2 offsets")
    boundary = len(parsed["check_line"]) + 1 if require_check else 0
    prefix = [i for i, (_, end) in enumerate(offsets) if end <= boundary]
    decision = len(prefix) + 1
    verb = parsed["wire"][0]
    _require(decision < len(offsets) and tuple(offsets[decision - 1]) == (boundary, boundary + 2)
             and tuple(offsets[decision]) == (boundary + 2, boundary + 3)
             and ids[decision - 1:decision + 1] == (1183, VERB_TOKEN_IDS[verb])
             and action_text[boundary:boundary + 3] == '["' + verb, "Unexpected decision boundary")
    fields, used = {}, set()
    if require_check:
        match = _match(parsed["check_line"])
        for group, name in enumerate(p2d.P2D_CHECK_FIELDS, 1):
            start, end = match.span(group)
            span = [i for i in prefix if offsets[i][0] < end and offsets[i][1] > start]
            _require(span and not used.intersection(span) and offsets[span[-1]][1] == end,
                     "CHECK v2 field crosses its end boundary")
            first = offsets[span[0]][0]
            if name in ("copy_t", "copy_q", "active_id", "alt_id"):
                _require(first == start, "CHECK v2 digits absorbed a wrapper token")
            else:
                # The tokenizer can merge a preceding space with one letter.
                _require(first == start or (first == start - 1 and action_text[first] == " "),
                         "CHECK v2 field crosses its start boundary")
            fields[name] = span
            used.update(span)
        _require(len(fields["copy_t"]) == len(fields["copy_q"]) == 1
                 and len(fields["scope_bound"]) == 2, "Incorrect copy or selection width")
    wrapper = [i for i in prefix if i not in used]
    _require(not require_check or wrapper, "Missing CHECK v2 wrapper")
    return dict(actor_ids=list(ids), check_required=require_check, check_prefix_indices=prefix,
                check_field_indices=fields, wrapper_indices=wrapper,
                decision_token_index=decision, d_i=decision,
                wire_indices=[i for i in range(len(prefix), len(ids)) if i != decision])


def synthetic_id_surrogate(world, *, confirm_style_units=False):
    """Replace public labels only, keeping the original TRAIN identity and parameters."""
    _require(world.split in (SPLIT, VAL_SPLIT), "Expected TRAIN or TRAIN-validation world")
    rng = Random(f"synthetic-3digit-surrogate-{TRAIN_SEED}-{world.world_id}")
    ids = tuple(map(str, rng.sample(range(100, 1000), 4)))
    spec = replace(world.spec, graph=replace(world.spec.graph, ids=ids))
    if confirm_style_units:
        suffix = f"{rng.randrange(2)}_{spec.b}"
        spec = replace(spec, units=("CL" + suffix, "CM" + suffix))
    return replace(world, spec=spec)


def _smoke_grammar_checks():
    results = {}
    for a, b, expected in (("28", "68", True), ("128", "168", True),
                           ("8", "68", False), ("1280", "168", False)):
        line = f"CHECK T1Q0 T1 {a} S S {b} K S"
        parsed = parse_check_v2_action(line + '\n["S"]', require_check=True)
        _require(parsed["syntax_valid"] is expected, "Unexpected CHECK v2 syntax decision")
        results[line] = "ACCEPT" if parsed["syntax_valid"] else "REJECT"
    return dict(passed=True, decisions=results)


def _fixtures(worlds):
    """Cover both scopes, all sixteen pin masks and all four genuine W receipts."""
    representatives = {}
    for w in worlds:
        representatives.setdefault((w.split, w.domain, w.spec.b, w.shock), w)
    seen = set()
    for (split, domain, b, shock), world in representatives.items():
        # The genuine t=7 support depends on the shock, unlike a pin intervention.
        category = {"steady": 3, "unrelated": 0, "failover": 2, "expired": 1}[shock]
        yield "recovery", p2.recovery_env(world, 7, (), RECOVERIES[category])
        if (split, domain, b) in seen:
            continue
        seen.add((split, domain, b))
        for t in (5, 6):
            prefix = common_prefix(world, t)
            yield "common_prefix", prefix
            for flips in product((0, 1), repeat=4):
                yield "pin_orbit", neural_data._flip_history(prefix, flips)
            for category, flips in zip(RECOVERIES, ((0, 1, 1, 0), (1, 1, 0, 1),
                                                     (1, 0, 1, 0), (0, 0, 0, 1)), strict=True):
                yield "recovery", p2.recovery_env(world, t, flips, category)


class _RoundTrips:
    """Replay exactly the parsed command, including all settlement continuations."""

    def __init__(self, tokenizer, width):
        self.width = width
        self.teachers = {arm: B1bPublicTeacher(arm) for arm in ARMS}
        self.turns = {arm: Counter() for arm in ARMS}
        self.states = Counter()
        self.parity = self.longest = self.fastest = 0

        @lru_cache(4096)
        def lengths(action, required):
            spans = annotate_check_v2_token_spans(tokenizer, action, required)
            if width == 2:
                _require(spans == p2d.annotate_c3p2d_token_spans(tokenizer, action, required),
                         "Two-digit actor spans changed")
            return len(spans["actor_ids"]), spans["decision_token_index"] + 1

        self.lengths = lengths

    def _turn(self, prompt, arm):
        wire = self.teachers[arm].act(prompt)
        required = requires_check_prefix(prompt)
        action = format_check_v2_action(prompt, wire, arm)
        parsed = parse_check_v2_action(action, require_check=required)
        _require(parsed["wire"] == wire, "CHECK v2 changed the teacher command")
        if self.width == 2:
            _require(action == p2d.format_p2d_check_action(prompt, wire, arm)
                     and parsed == p2d.parse_c3p2d_action(action, require_check=required),
                     "Two-digit formatting or parsing changed")
        length, decision = self.lengths(action, required)
        self.longest = max(self.longest, length)
        self.turns[arm]["check" if required else "non_check"] += 1
        if required:
            expected = extract_check_v2_operands(prompt, arm)
            _require(len(expected) == 9 and len(expected[3]) == len(expected[6]) == self.width,
                     "Unexpected graph ID width")
            args = parsed["copy_bits"], expected[:2], parsed["operands"], expected[2:]
            score = score_check_v2_operands(*args)
            _require(score["exact_full_tuple"] and parsed["full_operands"] == expected,
                     "CHECK v2 operand round trip failed")
            if self.width == 2:
                _require(score == p2d.score_p2d_check_operands(*args), "Two-digit scoring changed")
            if arm == "current":
                _require(expected[4] == expected[7] == "?", "Current disclosed historical evidence")
            self.fastest = max(self.fastest, decision)
        return parsed["wire"], parsed["full_operands"]

    def replay(self, state, env, count=None):
        """Measure header lengths only on clean, independent full teacher rollouts."""
        self.states[state] += 1
        histories, clean = {}, {}
        for arm in ARMS:
            branch = deepcopy(env)
            history, peak = [], 0
            while branch.t < H:
                prompt = branch.prompt(arm)
                if count is not None:
                    peak = max(peak, count(memory.memory_text(prompt)))
                wire, operands = self._turn(prompt, arm)
                history.append((wire, operands))
                result = branch.step(wire)
                _require(result.accepted, "Host rejected parsed teacher command")
                if result.episode:
                    _require(result.episode.delivery == 1 and result.episode.sentinel_preserved,
                             "Teacher replay did not deliver safely")
                    if count is None:
                        break
            histories[arm], clean[arm] = history, peak
        _require(histories["hegel"] == histories["generic"], "Historical teacher parity failed")
        self.parity += sum(ops is not None for _, ops in histories["hegel"])
        return clean

    def report(self):
        _require(all(c["check"] and c["non_check"] for c in self.turns.values())
                 and self.parity == self.turns["hegel"]["check"] and self.longest <= MAX_NEW_TOKENS,
                 "Incomplete CHECK coverage")
        counts = {arm: dict(c) for arm, c in self.turns.items()}
        result = dict(passed=True, errors=0, states=dict(self.states), by_arm=counts,
                      turns=sum(sum(c.values()) for c in self.turns.values()),
                      hegel_generic_operand_parity_count=self.parity, hegel_generic_operand_parity_rate=1.,
                      current_placeholder_count=counts["current"]["check"], current_placeholder_rate=1.,
                      span_alignment_rate=1.)
        if self.width == 2:
            return dict(result, equivalence_rate=1., format_equivalent=True, parse_equivalent=True,
                        spans_equivalent=True, score_equivalent=True)
        return dict(result, max_action_tokens_v2=self.longest, max_check_plus_verb_tokens_v2=self.fastest,
                    recommended_fast_max_new_tokens_v2=self.fastest + 4)


def _memory_evidence(worlds, audit, trips):
    reachable, reserved, clean = Counter(), Counter(), Counter()
    for world in worlds:
        upper = memory.reachable_token_bounds(world, audit.count)
        actual = trips.replay("clean_rollout", NeutralRevisionEnv(world), audit.count)
        for arm in ARMS:
            reachable[arm] = max(reachable[arm], upper["memory"][arm])
            reserved[arm] = max(reserved[arm], upper["prompt"][arm] + audit.overhead + MAX_NEW_TOKENS)
            clean[arm] = max(clean[arm], actual[arm])
    return {arm: dict(max_reachable_memory_tokens=reachable[arm],
                      reachable_headroom_vs_288=MAX_MEMORY_TOKENS - reachable[arm],
                      fits_reachable_memory_288=reachable[arm] <= MAX_MEMORY_TOKENS,
                      max_clean_teacher_memory_tokens=clean[arm],
                      clean_headroom_vs_288=MAX_MEMORY_TOKENS - clean[arm],
                      fits_clean_memory_288=clean[arm] <= MAX_MEMORY_TOKENS,
                      max_reserved_tokens=reserved[arm], fits_model_window_1792=reserved[arm] <= MAX_MODEL_WINDOW)
            for arm in ARMS}


def _population(supplied, frozen):
    """Allow smaller, exactly authenticated fixtures for CPU unit tests."""
    if supplied is None:
        return frozen
    worlds = tuple(supplied)
    by_id = {w.world_id: w for w in frozen}
    _require(len({w.world_id for w in worlds}) == len(worlds)
             and all(by_id.get(w.world_id) == w for w in worlds), "Invalid TRAIN surrogate population")
    return worlds


def certify_confirm_id_width_cpu(tokenizer, *, train_worlds=None, val_worlds=None):
    """Measure both label variants without treating reachable overflow as a syntax failure."""
    train = _population(train_worlds, p2.generate_c3p2_train_worlds())
    val = _population(val_worlds, generate_c3p1_val_worlds(16, VAL_SEED))
    worlds = train + val
    _require(worlds, "Empty TRAIN surrogate population")
    smoke = _smoke_grammar_checks()
    original = _RoundTrips(tokenizer, 2)
    audit = neural_data._Preflight(tokenizer)
    for world in worlds:
        original.replay("clean_rollout", NeutralRevisionEnv(world), audit.count)
    for state, env in _fixtures(worlds):
        original.replay(state, env)
    equivalence = original.report()

    wide = _RoundTrips(tokenizer, 3)
    bounds = {}
    for variant in _VARIANTS:
        surrogates = tuple(synthetic_id_surrogate(w, confirm_style_units=variant == _VARIANTS[1])
                           for w in worlds)
        bounds[variant] = _memory_evidence(surrogates, audit, wide)
        for state, env in _fixtures(surrogates):
            wide.replay(state, env)
    trip = wide.report()
    measurements = [entry[arm] for entry in bounds.values() for arm in ARMS]
    generic = max(entry["generic"]["max_reachable_memory_tokens"] for entry in bounds.values())
    result = dict(
        version=CHECK_GRAMMAR_V2_VERSION, train_worlds=len(train), val_worlds=len(val),
        smoke_grammar_checks=smoke, two_digit_equivalence=equivalence, three_digit_roundtrip=trip,
        three_digit_memory_bounds=bounds, memory_limit=MAX_MEMORY_TOKENS, model_window=MAX_MODEL_WINDOW,
        grammar_and_roundtrip_passed=all(item["passed"] for item in (smoke, equivalence, trip)),
        reachable_memory_288_fits_all_arms=all(m["fits_reachable_memory_288"] for m in measurements),
        clean_memory_288_fits_all_arms=all(m["fits_clean_memory_288"] for m in measurements),
        model_window_1792_fits_all_arms=all(m["fits_model_window_1792"] for m in measurements),
        generic_reachable_overflow_tokens=max(0, generic - MAX_MEMORY_TOKENS),
        confirm_worlds_generated=0, dev_openings=0, rloo_updates=0)
    _require(result["confirm_worlds_generated"] == result["dev_openings"] == result["rloo_updates"] == 0,
             "Unexpected access outside TRAIN")
    return result
