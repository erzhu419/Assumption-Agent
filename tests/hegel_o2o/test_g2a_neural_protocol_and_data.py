"""CPU regression tests for the neutral protocol and TRAIN-only supervision."""

from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
import re
import string
from types import SimpleNamespace

import pytest

from hegel_o2o.manifest import SplitCustodyError
from hegel_o2o.g2a.benchmark import OR, _or_assignment
from hegel_o2o.g2a.env import execute
from hegel_o2o.g2a.neural_data import (
    B0_REQUIRED_CHECKS, FROZEN_TRAIN_DIAG_SCREEN_INDICES, LOCKED_G0_DIGESTS,
    REPAIR_MODES, RLOO_PREFIX_FAMILIES, ArmTeacher, NeuralExample, RlooPrefix, _alternate_prompt,
    _bad_lift, _steps, b0_qualification_profile, build_g2a_training_datasets, build_rloo_prefix_bank,
    load_g2a_dataset, project_run2_gpu_hours, save_g2a_dataset, stratified_rloo_prefix_schedule,
    stratified_rloo_world_schedule, train_diag_screen_worlds, train_diag_worlds, train_worlds,
    validate_b0_report, verify_dataset_provenance, verify_prefix_consistency,
)
from hegel_o2o.g2a.neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_CONSECUTIVE_REPEATS, MAX_GEN_TOKENS,
    MAX_MEMORY_TOKENS, MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS,
    MAX_PROMPT_TOKENS, MAX_TOTAL_TOKENS, NEURAL_ARMS, G2aNeuralSession, GraphNeuralMemory,
    HegelNeuralMemory, NeuralCommand, R1NeuralMemory, StrongFlatBank, _G2aSyntaxMask,
    PROTOCOL, RENDERER_VERSION, _MemoryLine, _annotate_visible_or_clauses,
    compile_command, parse_command, render_prompt, tariff_line, token_count,
    tokenizer_provenance, validate_g2a_turn_tokens, visible_memory,
)
from hegel_o2o.g2a.types import (
    ABSTAIN, H, INSPECT, INTERVENTION, LIFT, PATCH, PROBE, REBIND, SUBMIT, VERIFY,
    Action, PublicEpisode, Split, affine,
)


@pytest.fixture(scope="module")
def worlds():
    return train_worlds(train_blocks=1)


@pytest.fixture(scope="module")
def diagnostic():
    return train_diag_worlds()


def _cmd(*args):
    return json.dumps(args, separators=(",", ":"))


def _id(key):
    return int(key[1:])


def _probe(p):
    return "O", _id(p.node_id), str(p.query)


def _apply(session, *args):
    outcome = session.apply_command(_cmd(*args))
    assert outcome.syntax_valid and outcome.exec_valid and not outcome.truncated, args


def test_neural_session_rejects_sealed_split(worlds):
    sealed = replace(worlds[0], split=Split.SEALED_CONFIRM)
    with pytest.raises(SplitCustodyError):
        G2aNeuralSession(sealed, "r1_tool")


@pytest.mark.parametrize("op", ["S", "E", "V"])
def test_flat_persistent_fingerprint_includes_macro_and_read_records(worlds, op):
    s = G2aNeuralSession(worlds[0], "flat_rl")
    ep = s.open_episode()
    before = s.persistent_fingerprint()
    args = () if op == "S" else (_id(ep.obligations[0].node_id),)
    _apply(s, op, *args)
    after = s.persistent_fingerprint()
    assert before[0] == after[0] and before[1] != after[1]
    assert len(s.memory.bank) == (len(ep.obligations) if op == "S" else 1)
    if s.ep is not None:
        _apply(s, "A")
    s.open_episode()
    assert s.persistent_fingerprint() == after and s.memory.recalled
    assert hash(after) == hash(s.clone().persistent_fingerprint())


@pytest.mark.parametrize("op", ["P", "L", "R"])
def test_r1_persistent_fingerprint_only_changes_for_durable_environment_mutations(worlds, op):
    world = next(w for w in worlds if w.motif == "or_preservation")
    s = G2aNeuralSession(world, "r1_tool")
    ep = s.open_episode()
    before = s.persistent_fingerprint()
    monitor = next(_id(n.node_id) for n in world.nodes if len(n.support_clauses) > 1)
    sensor = next(n for n in ep.nodes if n.node_id == ep.probes[0].node_id)
    key = _id(sensor.node_id)
    for args in (("I", monitor), _probe(ep.probes[0]), ("E", key), ("V", monitor)):
        _apply(s, *args)
        assert s.persistent_fingerprint() == before
    if op == "R":
        binding = s.reply.value.active_clause_idx
        _apply(s, "R", monitor, binding)
        assert s.persistent_fingerprint() == before
        _apply(s, "R", monitor, 1 - binding)
    elif op == "L":
        _apply(s, "L", key, str(sensor.scale), str(sensor.offset))
    else:
        _apply(s, "P", key, str(sensor.scale * ep.query + sensor.offset))
    after = s.persistent_fingerprint()
    assert before[0] != after[0] and before[1] == after[1] == ()
    _apply(s, "S")
    s.open_episode()
    assert s.persistent_fingerprint() == after
    if op == "P":
        _apply(s, "V", key)
        assert s.reply.value.mode == "nominal" and s.reply.value.version == 1


@pytest.mark.parametrize("arm", ["graph_cache", "hegel_o2o"])
def test_indexed_persistent_fingerprint_includes_binding_reads_and_cached_values(worlds, arm):
    world = next(w for w in worlds if w.motif == "or_preservation")
    s = G2aNeuralSession(world, arm)
    ep = s.open_episode()
    monitor = next(_id(n.node_id) for n in world.nodes if len(n.support_clauses) > 1)
    for args in (("I", monitor), ("V", monitor), ("E", _id(ep.probes[0].node_id))):
        before = s.persistent_fingerprint()
        _apply(s, *args)
        after = s.persistent_fingerprint()
        assert before[0] == after[0] and before[1] != after[1]
    _apply(s, "V", monitor)
    assert s.persistent_fingerprint() == after
    _apply(s, "A")
    s.open_episode()
    assert s.persistent_fingerprint() == after
    assert hash(after) == hash(s.clone().persistent_fingerprint())


def test_executable_tariffs_and_exact_turn_limits(worlds, monkeypatch):
    prices = [INSPECT, PROBE, PROBE, PATCH + VERIFY, LIFT + VERIFY, REBIND, SUBMIT, ABSTAIN]
    assert tariff_line() == "P " + " ".join(
        f"{tag}{100 * price}" for tag, price in zip("IOXPLRSA", prices, strict=True))
    assert tariff_line() == "P I4 O8 X8 P20 L48 R2 S10 A8"
    assert (MAX_PROMPT_TOKENS, MAX_GEN_TOKENS, MAX_TOTAL_TOKENS) == (1152, 384, 1536)
    assert DEFAULT_ROLLOUT_MAX_NEW_TOKENS == 96
    assert (MAX_PRIMITIVE_CALLS, MAX_MODEL_DECISIONS, MAX_CONSECUTIVE_REPEATS) == (32, 24, 3)
    validate_g2a_turn_tokens(range(1152), range(384))
    for n, k in ((1153, 1), (10, 0), (100, 385), (1153, 384)):
        with pytest.raises(ValueError):
            validate_g2a_turn_tokens(range(n), range(k))
    world = next(w for w in worlds if w.solvable and w.episodes[0].clamp is not None)
    s = G2aNeuralSession(world, "graph_cache")
    s.open_episode()
    assert type(s.ep) is PublicEpisode
    text = render_prompt(s)
    assert f"clamp={s.ep.clamp}" in text and f"*{100 * INTERVENTION}" in text
    assert "B=91 sub=10 free=81 abst=8" in text
    assert tariff_line() in text
    key = s.ep.obligations[0].node_id
    (patch,) = compile_command(parse_command(_cmd("P", _id(key), "1")), s.ep)
    assert patch.scope == s.ep.clamp != s.ep.query
    monkeypatch.setattr("hegel_o2o.g2a.types.PROBE", F(11, 100))
    monkeypatch.setattr("hegel_o2o.g2a.types.VERIFY", F(1, 20))
    assert tariff_line() == "P I4 O11 X11 P21 L49 R2 S10 A8"


def test_macro_compilation_is_explicit_and_exact(worlds):
    s = G2aNeuralSession(worlds[0], "hegel_o2o")
    s.open_episode()
    ep = s.ep

    def compile_array(*args):
        command = parse_command(_cmd(*args), ep)
        assert isinstance(command, NeuralCommand)
        return compile_command(command, ep)

    for code, verb, count in (("I", "inspect_dep", 6), ("V", "read", 8)):
        ids = list(reversed(range(count)))
        assert compile_array(code, *ids) == tuple(Action(verb, f"n{i:02d}") for i in ids)
    assert s.probes == ep.probes
    assert compile_array(*_probe(ep.probes[2])) == (Action("observe", probe_id=ep.probes[2].probe_id),)
    assert compile_array("P", 3, "-1/2") == (
        Action("write", "n03", mode="local_patch", program_spec=F(-1, 2), scope=ep.query),)
    assert compile_array("L", 3, "-1/2", "7") == (
        Action("write", "n03", mode="schema_lift", program_spec=affine(F(-1, 2), F(7))),)
    poly = ["+", ["*", "x", ["*", "x", "x"]], ["/", ["-", "x", "3/2"], 2]]
    expr = ("+", ("*", "x", ("*", "x", "x")), ("/", ("-", "x", F(3, 2)), 2))
    assert compile_array("L", 2, poly) == (
        Action("write", "n02", mode="schema_lift", program_spec=expr),)
    assert compile_array("R", 4, 1) == (Action("rebind", "n04", clause_idx=1),)
    assert compile_array("A") == (Action("abstain"),)
    key = ep.obligations[0].node_id
    assert compile_array("E", _id(key)) == (Action("evaluate", key, ep.query),)
    assert compile_array("E", _id(key), "1/3") == (Action("evaluate", key, F(1, 3)),)
    _apply(s, "E", _id(key))
    assert s.reply.remaining == ep.budget
    _apply(s, "E", _id(key), "1/3")
    assert s.reply.remaining == ep.budget - PROBE
    before = len(s.journal)
    _apply(s, "S")
    *evaluations, (submit, _) = s.journal[before:]
    assert [a for a, _ in evaluations] == [
        Action("evaluate", o.node_id, ep.query) for o in ep.obligations]
    assert submit == Action("submit", deliveries={a.node_id: r.value for a, r in evaluations})
    assert s.ep is None and s.world_scores[-1].cost == SUBMIT + PROBE


def test_literal_submissions_are_complete_and_unique(worlds):
    s = G2aNeuralSession(worlds[0], "flat_rl")
    s.open_episode()
    deliveries = {o.node_id: "-2/3" for o in s.ep.obligations}
    first = next(iter(deliveries))
    for mapping in ({}, {first: "1"}, dict(deliveries, n99="0"),
                    {**deliveries, first[1:]: "2"}, {**deliveries, first: 1.5}):
        with pytest.raises(ValueError):
            compile_command(parse_command(_cmd("S", mapping), s.ep), s.ep)
    duplicate = _cmd("S", deliveries).replace("{", '{"' + first + '":"4",')
    with pytest.raises(ValueError):
        parse_command(duplicate, s.ep)
    for prefix in ("", "n"):
        values = {prefix + k[1:]: v for k, v in deliveries.items()}
        expected = Action("submit", deliveries={k: F(-2, 3) for k in deliveries})
        assert compile_command(parse_command(_cmd("S", values)), s.ep) == (expected,)
    _apply(s, "S", deliveries)
    assert [a.verb for a, _ in s.journal] == ["start", "submit"]


@pytest.mark.parametrize("args", [
    ["I"], ["I", 1, 1], ["I", *range(7)], ["I", 99], ["V", *range(9)],
    ["O", 16], ["O", -1], ["E", True], ["P", 1, 2], ["P", 1, "1/0"],
    ["L", 0, ["/", "x", "x"]], ["L", 0, ["*", ["*", "x", "x"], ["*", "x", "x"]]],
    ["L", 0, ["call", 1, 2]], ["R", 0, False], ["A", 1], ["?"],
])
def test_reject_bad_command_at_public_boundary(worlds, args):
    ep = worlds[0].episodes[0].public()
    with pytest.raises(ValueError):
        compile_command(parse_command(_cmd(*args), ep), ep)


class _ByteTokenizer:
    """Tiny ByteLevel vocabulary. Two distinct byte tokens decode to NBSP together."""

    eos_token_id = 0

    def __init__(self):
        pieces = ["<eos>", "<stop>", '["', '",', '"]', '["S"]', '["I",', "12", "34",
                  "Ġ", "Â", "ł", "ÿ", "]x", "Ċ", *string.ascii_letters, *string.digits,
                  *string.punctuation]
        self.pieces = pieces
        self.vocab_size = len(pieces)
        self.vocab = {piece: i for i, piece in enumerate(pieces)}

    def get_vocab(self):
        return self.vocab

    def convert_ids_to_tokens(self, idx):
        return self.pieces[idx]

    def encode(self, text, add_special_tokens=False):
        data = text.replace(" ", "Ġ").replace("\n", "Ċ")
        result = []
        while data:
            piece = next((p for p in self.pieces[2:9] if data.startswith(p)), data[0])
            result.append(self.vocab[piece])
            data = data[len(piece):]
        return result

    def decode(self, ids, **kwargs):
        data = "".join(self.pieces[i] for i in ids)
        data = data.replace("Ġ", " ").replace("Ċ", "\n").replace("ł", "\xa0")
        return data.encode("latin1").decode("utf8", errors="replace")


def test_probe_address_is_bijective_and_menu_is_in_public_order(worlds):
    mask = _G2aSyntaxMask(_ByteTokenizer())
    for world in (worlds[0], next(w for w in worlds if w.solvable and w.episodes[0].clamp)):
        s = G2aNeuralSession(world, "hegel_o2o")
        ep = s.open_episode()
        menu = "Q " + " ".join(
            f"{p.node_id[1:]}@{p.query}" + ("" if p.cost == PROBE else f"*{int(p.cost * 100)}")
            for p in ep.probes)
        assert menu in render_prompt(s).splitlines()
        shuffled = replace(ep, probes=tuple(reversed(ep.probes)))
        for probe in ep.probes:
            text = _cmd(*_probe(probe))
            assert mask.accepts(text)
            command = parse_command(text, ep)
            assert command == NeuralCommand("O", (_id(probe.node_id),), query=probe.query)
            for public in (ep, shuffled):
                assert compile_command(command, public) == (Action("observe", probe_id=probe.probe_id),)
        unknown = _cmd("O", _id(ep.probes[0].node_id), "-7/2")
        assert mask.accepts(unknown)
        with pytest.raises(ValueError, match="^Unknown probe$"):
            parse_command(unknown, ep)
        with pytest.raises(ValueError, match="^Unknown probe$"):
            compile_command(parse_command(unknown), ep)
        with pytest.raises(ValueError, match="^Unknown probe$"):
            compile_command(NeuralCommand("O", index=0), ep)
        duplicate = replace(ep.probes[0], probe_id="other")
        ambiguous = replace(ep, probes=(*ep.probes, duplicate))
        with pytest.raises(ValueError, match="^Unknown probe$"):
            compile_command(_cmd(*_probe(duplicate)), ambiguous)


@pytest.mark.parametrize("args", [
    (0,), (1, 42), (100, "1"), (-1, "2"), (0, "01"), (0, "-0"), (1, "1/1"),
    (1, "6/4"), (2, "0/3"), (2, "7/02"), (3, "+1"), (4, "1/0"),
])
def test_mask_and_parser_reject_positional_or_noncanonical_probes(args):
    text = _cmd("O", *args)
    assert not _G2aSyntaxMask(_ByteTokenizer()).accepts(text)
    with pytest.raises(ValueError):
        parse_command(text)


def test_generation_and_replay_share_a_mask_even_for_byte_fragments():
    tok = _ByteTokenizer()
    mask = _G2aSyntaxMask(tok, stop_ids=(0, 1))
    valid = ['["I",12, 34]', '["V",1,2,3,4,5,6,7,8]', '["O",11,"-7/2"]', '["E",0]',
             '["E",1,"-7/2"]', '["P",2,"0"]', '["L",2,"-3/4","1"]',
             '["L",27,"2","5"]', '["L",27,["+",["*",["/",["-","253","5"],"124"],"x"],"5"]]',
             '["L",27,["+","8",["*",["/",["-","18","8"],"2"],["-","x","2"]]]]',
             '["L",2,["+",["*","x",2],"1/2"]]', '["R",13,1]', '["S"]',
             '["S",{"n00":"7","03":"1/2"}]', '["A"]']
    assert tok.decode([tok.vocab["Â"], tok.vocab["ł"]]) == "\xa0"
    for text in valid:
        assert mask.accepts(text)
        state = mask.initial_state
        ids = tok.encode(text)
        for i, token in enumerate(ids):
            allowed = mask.step_mask(tok.vocab_size, state, i)
            assert allowed[token] and not any(allowed[:2])
            assert all(not allowed[tok.vocab[p]] for p in ("Â", "ł", "ÿ", "]x", "Ċ"))
            logits = [float(j) for j in range(tok.vocab_size)]
            masked = mask.apply(logits, state, i)
            assert list(masked) == [j if bit else float("-inf") for j, bit in enumerate(allowed)]
            state = mask.advance(state, tok.decode([token]))
            assert state is not None
        assert state == "done"
        allowed = mask.step_mask(tok.vocab_size, state, len(ids))
        assert all(allowed[:2]) and not any(allowed[2:])
    for text in ('', '[]', '["I",]', '["I",12,12]', '["I",1.1]', '["I",01]',
                 '["I",1,2,3,4,5,6,7]', '["O",-1]', '["O",\xa01]', '["A"]x',
                 '["A"]\n', '["L",0,["?",0,1]]', '["R",false]', '["A","é"]',
                 '["P",1,"1/0"]', '["S",{}]', '["S",{"01":"1"}', '["S"][1]'):
        assert mask.advance(mask.initial_state, text) != "done"


@pytest.mark.parametrize("prefix,suffix", [
    ('["P",1,"-', '/123456789012"]'), ('["E",1,"-123456789012/', '"]'),
    ('["S",{"01":"', '"}]'), ('["L",1,"1","', '"]'),
    ('["L",1,["*","x",-', ']]'), ('["O",1,"', '"]'), ('["R",1,', ']'),
])
def test_digit_limit_counts_across_tokens_and_blocks_overlong_merges(prefix, suffix):
    tok = _ByteTokenizer()
    mask = _G2aSyntaxMask(tok)
    state = mask.advance(mask.start, prefix + "9" * 11)
    keep = mask.step_mask(tok.vocab_size, state, 0)
    assert keep[tok.vocab["1"]] and not keep[tok.vocab["12"]]
    assert mask.accepts(prefix + "9" * 12 + suffix)
    assert mask.advance(state, "9" + suffix) == "done"
    assert mask.advance(state, "99") is None
    with pytest.raises(ValueError):
        parse_command(prefix + "9" * 13 + suffix)


def test_nonzero_divisors_keep_a_legal_exit_and_depth_four_accepts_cubics():
    mask = _G2aSyntaxMask(_ByteTokenizer())
    # Every possible final digit would leave the probe fraction reducible.
    assert mask.advance(mask.start, '["O",1,"2310/10000000112') is None
    for prefix, suffix in (('["P",1,"-1/', '"]'), ('["L",1,["/","x","-', '"]]')):
        state = mask.advance(mask.start, prefix + "0" * 11)
        assert mask.advance(state, "0") is None
        assert mask.advance(state, "1" + suffix) == "done"
    assert mask.accepts(_cmd("P", 1, "0" * 12 + "/1"))
    cubic = ["+", ["*", "3/4", ["*", "x", ["*", "x", "x"]]], "-2"]
    text = _cmd("L", 12, cubic)
    assert mask.accepts(text) and parse_command(text).op == "L"
    assert not mask.accepts(_cmd("L", 12, ["+", cubic, "0"]))
    state = mask.advance(mask.start, '["L",12,' + '["+",' * 4)
    assert mask.advance(state, "[") is None
    assert mask.advance(state, '"x"' + ',0]' * 4 + ']') == "done"


@pytest.mark.parametrize("arm,kind,tag", [
    ("hegel_o2o", HegelNeuralMemory, "H"), ("graph_cache", GraphNeuralMemory, "G"),
    ("flat_rl", StrongFlatBank, "F"), ("r1_tool", R1NeuralMemory, "R"),
])
def test_clone_isolates_memory_executor_receipts_and_episode_iterator(worlds, arm, kind, tag):
    world = next(w for w in worlds if w.motif == "or_preservation")
    root = G2aNeuralSession(world, arm)
    root.open_episode()
    monitor = next(n for n in world.nodes if len(n.support_clauses) > 1)
    i = _id(monitor.node_id)
    _apply(root, "I", i)
    _apply(root, "V", i)
    binding = root.reply.value.active_clause_idx
    assert isinstance(root.memory, kind)
    prompt = render_prompt(root)
    assert f"M {tag}" in prompt
    if tag in "HG":
        other = "graph_cache" if tag == "H" else "hegel_o2o"
        assert ("M G" if tag == "H" else "M H") in render_prompt(root, memory_override=other)
    with pytest.raises(ValueError):
        render_prompt(root, memory_override="r1_tool" if tag != "R" else "hegel_o2o")
    a, b = root.clone(), root.clone()
    assert a.memory is not b.memory
    journal = tuple(root.journal)
    sensor = next(n for n in root.ep.nodes if n.node_id == root.probes[0].node_id)
    nominal = sensor.scale * root.ep.query + sensor.offset
    _apply(a, *_probe(a.probes[0]))
    _apply(a, "R", i, 1 - binding)
    _apply(a, "P", _id(sensor.node_id), str(nominal))
    assert a.reply.receipts
    if arm == "r1_tool":
        assert a.memory.env_reads == 1 and a.memory.redundant_writes == 1
        assert b.memory.redundant_writes == 0
    _apply(a, "S")
    a.open_episode()
    assert a.ep.t == 1
    if arm == "r1_tool":
        assert a.memory.render() == "M R"
    _apply(a, "V", i)
    assert a.reply.value.active_clause_idx == 1 - binding
    for untouched in (root, b):
        assert render_prompt(untouched) == prompt and tuple(untouched.journal) == journal
        assert not untouched.world_scores and not untouched.reply.receipts
        assert untouched.ep.t == 0 and untouched.reply.remaining == untouched.ep.budget - INSPECT
        _apply(untouched, "V", _id(sensor.node_id))
        assert untouched.reply.value.last_accepted_version == 0
        _apply(untouched, "V", i)
        assert untouched.reply.value.active_clause_idx == binding
        _apply(untouched, "S")
        untouched.open_episode()
        assert untouched.ep.t == 1


def test_flat_retrieval_exact_keys_then_recency_without_parent_expansion(worlds):
    s = G2aNeuralSession(worlds[0], "flat_rl")
    s.open_episode()
    target = s.ep.obligations[0].node_id
    relevant = {o.node_id for o in s.ep.obligations} | {p.node_id for p in s.probes}
    _apply(s, "I", _id(target))
    parent = next(p for p in s.reply.value.support_clauses[0] if p not in relevant)
    _apply(s, "I", _id(parent))
    distractors = [n.node_id for n in s.ep.nodes if n.node_id not in relevant | {parent}][:17]
    for i in range(0, len(distractors), 6):
        _apply(s, "I", *map(_id, distractors[i:i + 6]))
    _apply(s, "S", {o.node_id: "0" for o in s.ep.obligations})
    s.open_episode()
    recalled = s.memory.recalled
    assert len(recalled) == 16
    assert recalled[0].key == target and s.memory.lookup(target)
    assert recalled[1].key == distractors[-1]
    assert s.memory.lookup(parent) is None
    tok = _ByteTokenizer()
    assert len(tok.encode(s.memory.render(tokenizer=tok))) <= 288
    assert len(tok.encode(render_prompt(s, tokenizer=tok))) <= MAX_PROMPT_TOKENS
    full = render_prompt(s)
    essential = full[:full.index("M F")]

    class TightTokenizer:
        def encode(self, text, add_special_tokens=False):
            overhead = 1152 - len(essential) - 50 if text.startswith(essential) else 0
            return range(len(text) + overhead)

    trimmed = render_prompt(s, tokenizer=TightTokenizer())
    assert len(TightTokenizer().encode(trimmed)) <= 1152
    assert trimmed.startswith(essential + "M F " + recalled[0].text)
    assert len(trimmed) < len(full) and render_prompt(s) == full
    view = visible_memory(s, tokenizer=TightTokenizer())
    assert view.prompt_text == trimmed
    assert len(view.recalled) < len(recalled)
    assert all(r.text in trimmed for r in view.recalled)
    assert all(view.lookup(r.key) is None for r in recalled[len(view.recalled):] if r.kind == "dep")


@pytest.mark.parametrize("arm", ["graph_cache", "hegel_o2o"])
def test_teacher_reacquires_missing_dependencies_and_rejects_incompatible_crossover(worlds, arm):
    s = G2aNeuralSession(worlds[0], arm)
    teacher = ArmTeacher(arm)
    s.run_episode(teacher)
    s.open_episode()
    assert s.memory.ledger and not s.memory.inspected
    native = visible_memory(s)
    decision = teacher.decide(s)
    assert _alternate_prompt(s, teacher, decision, native)

    class HeaderOnly:
        def __init__(self, header):
            self.header = header

        def encode(self, text, add_special_tokens=False):
            return range(len(text) + (288 if text.startswith(self.header + " ") else 0))

    # Remove all alternate M records. The native action still has evidence,
    # but the crossover label is no longer supported.
    s.tokenizer = HeaderOnly(s.alternate.header)
    assert teacher.decide(s) == decision
    assert not _alternate_prompt(s, teacher, decision, visible_memory(s))
    assert not visible_memory(s, memory_override=s.alternate_arm).dependencies
    s.tokenizer = HeaderOnly(s.memory.header)
    hidden = visible_memory(s)
    assert not hidden.dependencies and not hidden.grounded and hidden.demand_changed is None
    inspect = parse_command(teacher(s))
    assert inspect.op == "I"
    assert all(f"n{i:02d}" in s.memory.ledger for i in inspect.ids)
    _apply(s, "I", *inspect.ids)
    acquired = visible_memory(s)
    assert acquired.prompt_text.endswith(s.memory.header)
    assert set(acquired.dependencies) == set(s.memory.inspected)
    assert all(acquired.lookup(k).support_clauses == dep.support_clauses
               for k, dep in s.memory.inspected.items())
    with pytest.raises(TypeError):
        acquired.dependencies["n00"] = None
    assert not hidden.dependencies


def test_witness_is_public_but_lineage_is_specific_to_hegel(worlds):
    w = next(w for w in worlds if w.anti_transfer and w.episodes[w.reversal_at].exceptions)
    event = w.episodes[w.reversal_at]
    key = event.exceptions[0][0]
    for arm in ("hegel_o2o", "graph_cache"):
        s = G2aNeuralSession(w, arm)
        teacher = ArmTeacher(arm)
        for _ in range(event.t):
            s.run_episode(teacher)
        s.open_episode()
        for point in (event.query, event.query + 1):
            _apply(s, "O", _id(key), str(point))
        assert key in s.memory.quarantined
        evidence = render_prompt(s)
        assert f"@{event.query + 1}={s.reply.value}" in evidence
        _apply(s, "P", _id(key), str(s.memory.observations[key, event.query]))
        block = s.memory.render()
        assert key in s.memory.grounded
        assert "G[" in block and "Q[" in block and "L(" in block
        if arm == "hegel_o2o":
            assert f"W[{event.query + 1}=" in block and f"X[{event.query}=" in block
            view = visible_memory(s)
            assert key in view.witnesses and key in view.exceptions
            assert key in view.programs and key in view.versions and key in view.grounded
            assert not visible_memory(s, memory_override=s.alternate_arm).witnesses
        else:
            assert "W[" not in block and "X[" not in block


def test_or_annotations_require_both_visible_ids_and_are_reversible():
    block = ("M H Q[03,05,07,08] G[02,10,12,13,14] 17#1=(14)|(08) a=0 "
             "19#2=(03)|(12) a=1 20#1=(14)|(09) a=? 21#1=(03&08)|(13) a=0")
    tagged = _annotate_visible_or_clauses(block)
    assert tagged == block.replace("(14)|(08)", "(14G)|(08Q)").replace("(03)|(12)", "(03Q)|(12G)")
    assert re.sub(r"(\(\d\d)[QG](\))", r"\1\2", tagged) == block
    assert _annotate_visible_or_clauses(tagged) == tagged
    for text in ("M R I17=(14)|(08)", "M F dep17=(14)|(08)#1", "M H Q[08] G[] (14)|(08)"):
        assert _annotate_visible_or_clauses(text) == text


@pytest.mark.parametrize("arm", ["graph_cache", "hegel_o2o"])
def test_or_annotations_refit_complete_records_and_follow_masked_lists(worlds, arm, monkeypatch):
    s = G2aNeuralSession(worlds[0], arm)
    s.open_episode()
    records = (_MemoryLine("Q[08]", "Q"), _MemoryLine("G[14]", "G"),
               _MemoryLine("17#1=(14)|(08) a=0", "dep"), _MemoryLine("21=14", "dep"))
    monkeypatch.setattr(s.memory, "_records", lambda: iter(records))
    raw = " ".join((s.memory.header, *(r.text for r in records)))
    tagged = raw.replace("(14)|(08)", "(14G)|(08Q)")
    assert render_prompt(s).endswith("\n" + tagged)
    assert render_prompt(s, memory_header_override="M X").endswith("\nM X" + tagged[3:])
    tok = _ByteTokenizer()
    limit = token_count(raw, tok)
    block, fitted = s.memory._fitted(tok, limit)
    assert token_count(block, tok) <= limit < token_count(tagged, tok)
    assert block == tagged.removesuffix(" 21=14") and fitted == records[:-1]
    if arm == "hegel_o2o":
        assert render_prompt(s, mask_historical_scope=True).endswith("\n" + tagged)

        def mask(fitted, current, history):
            assert current and history
            return (r.text for r in fitted if r.kind != "Q")

        monkeypatch.setattr(s.memory, "masked_records", mask)
        prompt = render_prompt(s, mask_current_witnesses=True, mask_historical_scope=True,
                               memory_header_override="M X")
        assert prompt.endswith("\nM X G[14] 17#1=(14)|(08) a=0 21=14")
        assert render_prompt(s).endswith("\n" + tagged)


def test_attribution_controls_mask_only_fitted_records_and_only_in_memory(worlds):
    world = next(w for w in worlds if w.anti_transfer and w.episodes[w.reversal_at].exceptions)
    shock = world.episodes[world.reversal_at]
    key = shock.exceptions[0][0]
    s = G2aNeuralSession(world, "hegel_o2o")
    teacher = ArmTeacher(s.arm)
    for _ in range(shock.t + 1):
        s.run_episode(teacher)
    assert s.memory.current_episode_witnesses
    ep = s.open_episode()
    assert not s.memory.current_episode_witnesses
    _apply(s, "O", _id(key), str(ep.query + 1))
    assert s.memory.current_episode_witnesses
    view = visible_memory(s)
    ((past, old), (current, new)) = view.witnesses[key]
    ((point, patch),) = view.exceptions[key]
    assert (past, current, point) == (shock.query + 1, ep.query + 1, shock.query)

    # Fit only the lift and its W/X records. Either mask would otherwise make
    # room for "changed=" and graph facts. M X is deliberately cheaper than M H.
    full = render_prompt(s)
    base, body = full.rsplit("\n", 1)
    fitted, separator, _ = body.partition(" changed=")
    assert separator and "Q[" in body

    class TightTokenizer:
        def encode(self, text, add_special_tokens=False):
            return range(len(text) + (288 - len(fitted) if text.startswith("M H") else 0))

    tok = TightTokenizer()
    assert render_prompt(s, tokenizer=tok) == base + "\n" + fitted
    for header in ("M X", "M H", "M G"):
        assert render_prompt(s, tokenizer=tok, memory_header_override=header) == (
            base + "\n" + header + fitted[3:])
    for current_mask in (False, True):
        for history_mask in (False, True):
            text = render_prompt(s, tokenizer=tok, mask_current_witnesses=current_mask,
                                 mask_historical_scope=history_mask)
            public, block = text.rsplit("\n", 1)
            assert public == base and "L(" in block
            assert (f"{current}={new}" in block) == (not current_mask)
            assert (f"{past}={old}" in block) == (not history_mask)
            assert (f"X[{point}={patch}]" in block) == (not history_mask)
            assert not any(extra in block for extra in ("changed=", "Q[", "G["))
    with pytest.raises(ValueError):
        render_prompt(s, memory_header_override="M X unexpected")
    graph = render_prompt(s, memory_override="graph_cache")
    assert render_prompt(s, memory_override="graph_cache", memory_header_override="M H") == (
        graph.replace("\nM G", "\nM H"))
    assert render_prompt(s) == full and visible_memory(s) == view


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_rejections_change_public_evidence_and_live_allowances(worlds, arm):
    s = G2aNeuralSession(worlds[0], arm)
    ep = s.open_episode()
    sensor = next(n for n in ep.nodes if n.node_id == ep.probes[0].node_id)
    key = _id(sensor.node_id)
    hidden = next(_id(n.node_id) for n in ep.nodes if n.scale is None)
    wrong = str(sensor.scale * ep.query + sensor.offset + 1)

    def prompt():
        text = render_prompt(s)
        assert text.splitlines()[0].endswith(
            f" calls={32 - s.primitive_calls} turns={24 - s.model_decisions} scalls={len(ep.obligations) + 1}")
        return text

    def reject(text, marker, calls=0, fee=F()):
        before = prompt()
        n, turn, charged = s.primitive_calls, s.model_decisions, s.reply.remaining
        size = len(s.memory.evidence)
        outcome = s.apply_command(text)
        assert not outcome.exec_valid and not outcome.truncated and s.had_rejection
        assert s.ep == ep and s.primitive_calls == n + calls and s.model_decisions == turn + 1
        assert s.reply.remaining == charged - fee
        after = prompt()
        assert before != after
        new = s.memory.evidence[size:]
        assert new and marker in " ".join(new)
        assert "E " + " ".join(s.memory.evidence) in after.splitlines()
        if s.alternate is not None:
            assert s.alternate.evidence == s.memory.evidence

    assert not s.had_rejection
    reject(_cmd("O", key, "-1"), ":probe")
    reject(_cmd("I", 99), ":node")
    reject(_cmd("V", 100), ":node")
    reject(_cmd("O", -1, "\nM X"), ":node")
    reject(_cmd("I", key, key), ":dup")
    reject(_cmd("O", key), ":syntax")
    reject('["S",', ":syntax")
    reject(_cmd("S", {"n99": "1"}), ":syntax")
    reject('["A"' + " " * MAX_GEN_TOKENS + "]", ":limit")
    reject(_cmd("E", hidden), ":eval", 1)
    reject(_cmd("R", key, 99), f"R{key:02d}=99!", 1, REBIND)
    reject(_cmd("R", key, 999999999999), ":rebind", 1, REBIND)
    reject(_cmd("P", key, wrong), f"P{key:02d}={wrong}!", 1, PATCH + VERIFY)
    reject(_cmd("L", key, "999999999999", "1"), ":write", 1, LIFT + VERIFY)
    reject(_cmd("I", 0, 1, 2), ":budget")
    _apply(s, "S")
    assert s.had_rejection and not s.truncated
    s.open_episode()
    assert not s.had_rejection and not s.memory.evidence
    assert s.alternate is None or not s.alternate.evidence
    assert "E " in render_prompt(s).splitlines()


def test_fourth_identical_unknown_probe_forces_abstention(worlds):
    s = G2aNeuralSession(worlds[0], "hegel_o2o")
    ep = s.open_episode()
    bad = _cmd("O", _id(ep.probes[0].node_id), "-1")
    for count in range(1, 5):
        before = render_prompt(s)
        result = s.apply_command(bad)
        assert result.syntax_valid and not result.exec_valid and result.truncated == (count == 4)
        assert s.consecutive_repeats == s.model_decisions == s.illegal_actions == count
        if count < 4:
            assert s.primitive_calls == 1 and render_prompt(s) != before
            assert render_prompt(s).count(":probe") == count
    assert s.ep is None and s.primitive_calls == 2 and s.repeat_stops == 1
    assert s.journal[-1][0] == Action("abstain") and s.world_scores[-1].cost == ABSTAIN


@pytest.mark.parametrize("text, marker", [
    pytest.param(_cmd("I", 5, 5), ":dup", id="duplicate-inspection"),
    pytest.param('["A"' + " " * MAX_GEN_TOKENS + "]", ":limit", id="overlength"),
    pytest.param('["V",', ":syntax", id="malformed"),
])
def test_repeat_limit_counts_rejected_attempts(worlds, text, marker):
    s = G2aNeuralSession(worlds[0], "hegel_o2o")
    s.open_episode()
    for count in range(1, MAX_CONSECUTIVE_REPEATS + 1):
        result = s.apply_command(text)
        assert not result.syntax_valid and not result.exec_valid and not result.truncated
        assert s.consecutive_repeats == count and s.primitive_calls == 1
        assert marker in s.memory.evidence[-1]
    result = s.apply_command(text)
    assert result.error == "Repeated command limit" and result.truncated and not result.exec_valid
    assert s.consecutive_repeats == s.model_decisions == s.illegal_actions == 4
    assert s.ep is None and s.repeat_stops == s.truncations == 1
    assert s.journal[-1][0] == Action("abstain") and s.world_scores[-1].cost == ABSTAIN


def test_repeat_keys_normalize_and_reset_between_attempts(worlds):
    s = G2aNeuralSession(worlds[0], "hegel_o2o")
    s.open_episode()
    _apply(s, "V", 0)
    padded = '["V",0' + " " * MAX_GEN_TOKENS + "]"
    assert s.apply_command(padded).error == "Action exceeds generation limit"
    assert s.consecutive_repeats == 2 and s.last_command == parse_command(_cmd("V", 0))
    for count, text in enumerate(('["V",', '  ["V", '), 1):
        assert not s.apply_command(text).syntax_valid
        assert s.consecutive_repeats == count
    _apply(s, "V", 0)
    assert s.consecutive_repeats == 1


def test_session_invalid_decisions_and_safety_stops(worlds):
    def open_new():
        s = G2aNeuralSession(worlds[0], "graph_cache")
        s.open_episode()
        return s

    s = open_new()
    assert not s.apply_command('["V",').syntax_valid
    assert s.illegal_actions and s.model_decisions == 1
    s = open_new()
    internal = next(n for n in s.ep.nodes if n.scale is None)
    bad = s.apply_command(_cmd("E", _id(internal.node_id)))
    assert bad.syntax_valid and not bad.exec_valid
    s = open_new()
    for _ in range(MAX_CONSECUTIVE_REPEATS):
        _apply(s, "V", 0)
    assert s.apply_command(_cmd("V", 0)).truncated
    for batch in (1, 8):
        s = open_new()
        while s.ep is not None and not s.truncated:
            s.apply_command(_cmd("V", *range(s.model_decisions % 2, batch + s.model_decisions % 2)))
            assert s.model_decisions <= 24 and s.primitive_calls <= 32
        assert s.truncated
    s = open_new()
    _apply(s, "I", *range(6))
    _apply(s, "I", *range(6, 12))
    _apply(s, "I", *range(12, 18))
    assert not s.apply_command(_cmd("I", *range(18, 24))).exec_valid
    assert s.reply.remaining >= 0


def test_failed_calls_and_long_evidence_cannot_bypass_limits(worlds):
    s = G2aNeuralSession(worlds[0], "graph_cache")
    calls = []
    step = s.env.step

    def counted(action):
        calls.append(action)
        return step(action)

    s.env.step = counted
    s.open_episode()
    internal = next(n for n in s.ep.nodes if n.scale is None)
    for i in range(19):
        assert not s.apply_command(_cmd("E", _id(internal.node_id), str(i))).exec_valid
    while s.ep is not None:
        s.apply_command(_cmd("V", *range(8)))
    assert s.truncated and len(calls) == s.primitive_calls <= MAX_PRIMITIVE_CALLS
    assert calls[-1].verb == "abstain"

    s.open_episode()
    # A verbose yet equivalent affine lift creates long version reads with legal literals.
    sensor = next(n for n in s.ep.nodes if n.node_id == s.probes[0].node_id)
    key = _id(sensor.node_id)
    q = "999999999999/999999999991"
    _apply(s, "L", key, ["+", ["*", str(sensor.scale), "x"], ["+", str(sensor.offset), ["-", q, q]]])
    for _ in range(3):
        assert len(render_prompt(s)) <= MAX_PROMPT_TOKENS
        result = s.apply_command(_cmd("V", key, key, key, key))
        if result.truncated:
            break
    assert result.truncated and "prompt" in result.error
    assert s.ep is None and calls[-1].verb == "abstain"


def test_released_clamp_patches_the_current_query(worlds):
    w = next(w for w in worlds if w.solvable and w.episodes[0].clamp is not None)
    s = G2aNeuralSession(w, "graph_cache")
    ep = s.open_episode()
    key = ep.obligations[0].node_id
    _apply(s, *_probe(s.probes[0]))
    base = s.reply.value
    release = next(p for p in s.probes if p.query != ep.clamp)
    _apply(s, *_probe(release))
    slope = (s.reply.value - base) / (release.query - ep.clamp)
    _apply(s, "P", _id(key), str(base + slope * (ep.query - ep.clamp)))
    assert s.journal[-1][0].scope == ep.query


def _demonstrate(world, arm):
    s = G2aNeuralSession(world, arm)
    teacher = ArmTeacher(arm)
    rows, batches = [], []

    def choose(session):
        # The actor receives no executor, scores, alternate memory or past journal.
        memory = session.memory
        if isinstance(memory, StrongFlatBank):
            memory = copy(memory)
            del memory.bank  # Only recalled records may participate.
        action = teacher(SimpleNamespace(arm=arm, ep=session.ep, reply=session.reply,
                                         probes=session.probes, memory=memory,
                                         primitive_calls=session.primitive_calls,
                                         model_decisions=session.model_decisions))
        prompt = render_prompt(session)
        assert len(prompt.encode()) <= 1152
        assert not any(word in prompt for word in (
            "recommended", "global_reversal", "best_clause", "seed", "motif",
            world.world_id, world.cluster_id, world.motif))
        rows.append(NeuralExample(arm, prompt, action, "test", world.world_id, session.ep.t))
        return action

    for _ in range(H):
        start = len(s.journal)
        s.run_episode(choose)
        assert s.ep is None and not s.truncated and not s.illegal_actions
        assert 1 <= s.primitive_calls <= 32 and 1 <= s.model_decisions <= 24
        batch = [a for a, _ in s.journal[start:]]
        assert batch[0].verb == "start" and batch[-1].verb in ("submit", "abstain")
        batches.append(batch)
    assert len(s.world_scores) == H
    return rows, batches, s.world_scores


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_teacher_certification_and_behavior_by_mechanism(worlds, arm):
    rows, events, twins = [], Counter(), Counter()
    mask = _G2aSyntaxMask(_ByteTokenizer())
    for w in worlds:
        examples, actions, scores = _demonstrate(w, arm)
        rows.extend(examples)
        if arm not in ("hegel_o2o", "graph_cache"):
            continue
        if w.solvable:
            assert all(x.held_out == x.delivery == 1 and x.stale_deployment == 0 for x in scores)
        if w.anti_transfer:
            event = w.episodes[w.reversal_at]
            batch = actions[event.t]
            (write,) = [a for a in batch if a.verb == "write"]
            (witness,) = [a for a in batch if a.verb == "observe" and a.probe_id.startswith("witness-")]
            assert batch.index(witness) < batch.index(write)
            assert witness.probe_id == "witness-" + write.node_id
            assert write.mode == ("local_patch" if event.exceptions else "schema_lift")
            events["local" if event.exceptions else "global"] += 1
        elif w.motif == "or_preservation":
            assert all(x.or_preservation == 1 for x in scores)
            drift = w.episodes[w.shift_at].overrides[0][0]
            nodes = {n.node_id: n for n in w.nodes}

            def terminal(key):
                while nodes[key].support_clauses:
                    key = nodes[key].support_clauses[0][0]
                return key

            needed = set()
            for n in w.nodes:
                if len(n.support_clauses) > 1:
                    active = n.initial_clause_idx
                    if terminal(n.support_clauses[active][0]) == drift:
                        needed.add((n.node_id, 1 - active))
            actual = [(a.node_id, a.clause_idx) for b in actions for a in b if a.verb == "rebind"]
            assert sorted(actual) == sorted(needed)
            events["or"] += 1
        elif w.motif == "dependency_swapped_twins":
            twins[w.cluster_id] += 1
        elif w.motif == "true_identifiability":
            observations = [a.probe_id for a in actions[0] if a.verb == "observe"]
            assert observations[0].startswith("clamp-")
            if w.solvable:
                assert observations[-1] == "release"
                assert any(a.mode == "schema_lift" for a in actions[0])
            else:
                assert all(x.evidence_backed_abstain for x in scores)
                assert all(b[-1].verb == "abstain" for b in actions)
            events["clamped"] += 1
        elif w.episodes[0].single_setting and w.shift_at == H - 2:
            assert [a.mode for batch in actions[-2:] for a in batch if a.verb == "write"] == [
                "local_patch", "local_patch"]
            assert not any(a.verb == "observe" for a in actions[-1])
            events["short"] += 1
        elif w.episodes[0].single_setting:
            assert [a.mode for a in actions[w.shift_at] if a.verb == "write"] == ["schema_lift"]
    assert all(mask.accepts(action) for action in {r.action_text for r in rows})
    verify_prefix_consistency(rows)
    if arm in ("hegel_o2o", "graph_cache"):
        assert events == {"local": 4, "global": 4, "or": 12, "clamped": 4, "short": 2}
        assert len(twins) == 8 and set(twins.values()) == {2}


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_diag_affine_and_ast_execute_identically_with_paid_witnesses(diagnostic, arm):
    assert REPAIR_MODES == ("affine", "ast")
    teachers = [ArmTeacher(arm, repair_mode=mode) for mode in REPAIR_MODES]
    mask = _G2aSyntaxMask(_ByteTokenizer())
    counts = Counter()
    rows = defaultdict(list)
    for world in diagnostic:
        sessions = [G2aNeuralSession(world, arm) for _ in teachers]
        direct, ast = sessions
        for t in range(H):
            ep = direct.open_episode()
            assert ast.open_episode() == ep
            commands = []
            while direct.ep is not None:
                texts = [teacher(s) for teacher, s in zip(teachers, sessions)]
                args, tree = map(json.loads, texts)
                op = args[0]
                if op == "L":
                    _, i, slope, intercept = args
                    key = f"n{i:02d}"
                    if ep.clamp is None:
                        if (key, ep.query) in ast.memory.observations:
                            x, y = str(ep.query), str(ast.memory.observations[key, ep.query])
                        else:
                            assert ep.single_setting
                            x, y = ast.memory.reads[key].last_accepted_summary.split("->")
                        b = str(next(n.offset for n in ep.nodes if n.node_id == key))
                        if t == world.reversal_at:
                            z = str(ast.memory.observations[key, ep.query + 1])
                            expr = ["+", ["*", ["-", z, y], "x"], b]
                            decision = teachers[1].decide(ast)
                            assert decision.preference == "global_reversal"
                            assert decision.rejected == _cmd("P", i, y)
                        else:
                            expr = ["+", ["*", ["/", ["-", y, b], x], "x"], b]
                            counts["one"] += 1
                        for mode in range(4):
                            branch = ast.clone()
                            bad = _bad_lift(ep, json.loads(texts[1]), mode)
                            assert bad != texts[1] and mask.accepts(bad)
                            result = branch.apply_command(bad)
                            assert result.syntax_valid and not result.exec_valid and not result.truncated
                            assert result.error == "Rejected write" and branch.had_rejection
                            assert ast.reply.remaining - branch.reply.remaining == LIFT + VERIFY
                            if mode == 2 and t == world.reversal_at:
                                assert json.loads(bad)[2][1][1] == ["-", str(F(z) + 1), y]
                    else:
                        ell = str(ep.clamp)
                        z, y = (str(ast.memory.observations[key, q]) for q in (ep.clamp, 2 * ep.clamp))
                        expr = ["+", z, ["*", ["/", ["-", y, z], ell], ["-", "x", ell]]]
                        counts["two"] += 1
                    assert tree == ["L", i, expr]
                    assert mask.accepts(texts[1])
                    expected = affine(F(slope), F(intercept))
                    program = parse_command(texts[1], ep).program
                    assert all(execute(program, F(x)) == execute(expected, F(x)) for x in range(5))
                else:
                    assert args == tree
                if t == world.reversal_at and op in ("L", "P"):
                    i = args[1]
                    key, u = f"n{i:02d}", ep.query + 1
                    assert commands[-4:] == [["E", i], ["O", i, str(ep.query)],
                                             ["E", i, str(u)], ["O", i, str(u)]]
                    for s in sessions:
                        same = s.memory.evaluations[key, u] == s.memory.observations[key, u]
                        assert same == (op == "P")
                    counts[op] += 1
                if t == 0 and op == "P":
                    assert arm == "r1_tool" and commands[-1] == ["E", args[1]]
                    for s in sessions:
                        assert F(args[2]) == s.memory.evaluations[f"n{args[1]:02d}", ep.query]
                    counts["marker"] += 1
                commands.append(args)
                for mode, s, text in zip(REPAIR_MODES, sessions, texts):
                    rows[mode].append(NeuralExample(arm, render_prompt(s), text, "diag", world.world_id, t))
                    remaining = s.reply.remaining
                    outcome = s.apply_command(text)
                    assert outcome.syntax_valid and outcome.exec_valid and not outcome.truncated
                    if op == "E":
                        fee = PROBE if len(args) == 3 and F(args[2]) != ep.query else F()
                        assert s.reply.remaining == remaining - fee
                    if op == "O" and t == world.reversal_at:
                        assert s.reply.remaining == remaining - PROBE
            assert ast.ep is None and direct.world_scores == ast.world_scores
            for s in sessions:
                assert not (s.illegal_actions or s.truncations or s.had_rejection)
                assert s.primitive_calls <= 32 and s.model_decisions <= 24
    assert counts["one"] > 0 and counts["two"] == 2
    assert counts["P"] == counts["L"] == 4
    assert (counts["marker"] > 0) == (arm == "r1_tool")
    for examples in rows.values():
        verify_prefix_consistency(examples)


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_two_episode_receipt_patches_save_exactly_two_hundredths_task_b(worlds, arm):
    world = next(w for w in worlds if w.episodes[0].single_setting and w.shift_at == H - 2)
    s = G2aNeuralSession(world, arm)
    teacher = ArmTeacher(arm)
    for _ in range(H - 2):
        s.run_episode(teacher)
    ep = s.open_episode()
    while (decision := teacher.decide(s)).category != "first_repair":
        _apply(s, *json.loads(decision.text))
    patch, lift = map(parse_command, (decision.text, decision.rejected))
    assert (patch.op, lift.op) == ("P", "L")
    paid = ep.budget - s.reply.remaining
    lifted = s.clone()
    _apply(lifted, *json.loads(decision.rejected))
    lifted.run_episode(teacher)
    lifted.run_episode(teacher)

    _apply(s, *json.loads(decision.text))
    s.run_episode(teacher)
    following = s.open_episode()
    key = f"n{patch.ids[0]:02d}"
    b = next(n.offset for n in following.nodes if n.node_id == key)
    assert f"summary={ep.query}->{patch.program}" in render_prompt(s)
    expected = (patch.program - b) / ep.query * following.query + b
    s.run_episode(teacher)
    assert s.memory.writes[key].program_spec == expected
    assert not s.memory.observations

    def repair_cost(branch):
        return sum(score.cost - SUBMIT for score in branch.world_scores[-2:]) - paid

    assert repair_cost(s) == 2 * (PATCH + VERIFY) == F("0.40")
    assert repair_cost(lifted) == LIFT + VERIFY == F("0.48")
    assert sum(a.task_b - b.task_b for a, b in zip(s.world_scores, lifted.world_scores)) == F("0.02")


def test_r1_no_ambiguous_targets_on_the_59_train_twin_prefixes():
    pairs = defaultdict(list)
    for w in train_worlds(train_blocks=2):
        if w.motif == "dependency_swapped_twins":
            pairs[w.cluster_id].append(w)
    eligible = 0
    assert len(pairs) == 16
    for a, b in pairs.values():
        assert a.shift_at == b.shift_at
        left, _, scores = _demonstrate(a, "r1_tool")
        right, _, other = _demonstrate(b, "r1_tool")
        assert all(x.delivery == x.held_out == 1 for x in (*scores, *other))
        for t in range(1, a.shift_at + 1):
            x, y = ([r for r in rows if r.t == t] for rows in (left, right))
            assert x and y
            verify_prefix_consistency(x + y)
            eligible += 1
    assert eligible == 59
    conflict = replace(left[0], action_text='["A"]')
    with pytest.raises(ValueError, match="(?i)conflict"):
        verify_prefix_consistency([left[0], conflict])
    for bad in (replace(left[0], action_text='["O",]'), replace(left[0], prompt_text="X" * 1153),
                replace(left[0], truncated=True), replace(left[0], exec_valid=False),
                replace(left[0], syntax_valid=False)):
        with pytest.raises(ValueError):
            verify_prefix_consistency([bad])


def test_training_and_diagnostic_parents_are_disjoint(diagnostic):
    bank = train_worlds()
    assert len(bank) == 512 and len(diagnostic) == 64
    assert all(w.split == Split.TRAIN for w in (*bank, *diagnostic))
    clusters = {w.cluster_id for w in bank}
    assert len(clusters) == 432
    assert clusters.isdisjoint(w.cluster_id for w in diagnostic)
    with pytest.raises(ValueError):
        train_worlds(train_blocks=9)


def test_diagnostic_block_cannot_enter_training_or_rloo(diagnostic, monkeypatch):
    prefix = RlooPrefix("hegel_o2o", "commissioning", diagnostic[0], 0, "", (), ())
    with pytest.raises(SplitCustodyError, match="TRAIN"):
        stratified_rloo_world_schedule(diagnostic, 16)
    with pytest.raises(SplitCustodyError, match="TRAIN"):
        prefix.restore()
    with pytest.raises(SplitCustodyError, match="TRAIN"):
        stratified_rloo_prefix_schedule([prefix], 24)
    monkeypatch.setattr("hegel_o2o.g2a.neural_data.train_worlds", lambda blocks: diagnostic)
    with pytest.raises(SplitCustodyError, match="TRAIN"):
        build_rloo_prefix_bank("hegel_o2o")
    with pytest.raises(SplitCustodyError, match="TRAIN"):
        build_g2a_training_datasets("hegel_o2o")


def test_frozen_train_diag_screen_matches_always_submit(diagnostic):
    indices = (0, 7, 14, 18, 12, 24, 26, 27, 25, 40, 41, 56, 57, 58, 59, 60)
    assert FROZEN_TRAIN_DIAG_SCREEN_INDICES == indices
    screen = train_diag_screen_worlds()
    assert tuple(screen) == tuple(diagnostic[i] for i in indices)
    total = F()
    for world in screen:
        s = G2aNeuralSession(world, "r1_tool")
        for _ in range(H):
            total += s.run_episode(lambda _: _cmd("S")).task_b
        assert not (s.illegal_actions or s.truncations)
    assert total / len(screen) == F("3.0703125")


@pytest.mark.parametrize("updates,counts", [(16, (2, 3, 4, 2, 4, 1)), (8, (1, 2, 2, 1, 1, 1))])
def test_stratified_world_schedule_matches_frozen_motif_counts(worlds, updates, counts):
    motifs = ("reconvergent_shift", "or_preservation", "amortized_lift_vs_patch",
              "dependency_swapped_twins", "true_identifiability", "stationary_negative_control")
    selected = stratified_rloo_world_schedule(worlds, updates, seed=17)
    assert selected == stratified_rloo_world_schedule(worlds, updates, seed=17)
    assert len({w.world_id for w in selected}) == updates
    assert Counter(w.motif for w in selected) == dict(zip(motifs, counts))
    assignments = {_or_assignment(w) for w in selected if w.motif == motifs[1]}
    assert assignments <= {"rebind_1", "rebind_0", "keep_0"} and len(assignments) == counts[1]
    lifts = [w for w in selected if w.motif == motifs[2]]
    assert {bool(w.episodes[w.reversal_at].exceptions) for w in lifts if w.anti_transfer} == {False, True}
    if updates == 16:
        assert any(not w.anti_transfer for w in lifts)
        twins = [w for w in selected if w.motif == motifs[3]]
        d3 = [w for w in selected if w.motif == motifs[4]]
        assert twins[0].cluster_id == twins[1].cluster_id
        assert sorted(Counter(w.cluster_id for w in d3).values()) == [2, 2]
        assert sum(w.solvable for w in d3) == 2
    else:
        # Each fallback has two OR slots. All three assignments remain eligible.
        assert {_or_assignment(w) for seed in range(8)
                for w in stratified_rloo_world_schedule(worlds, 8, seed=seed)
                if w.motif == motifs[1]} == {"rebind_1", "rebind_0", "keep_0"}


@pytest.fixture(scope="module", params=NEURAL_ARMS)
def dataset(request):
    return build_g2a_training_datasets(request.param, train_blocks=1)


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_eight_block_mastery_bank(arm):
    bank = build_g2a_training_datasets(arm, repair_mode="ast", alt_view_fraction=0)
    verify_dataset_provenance(bank, arm=arm, repair_mode="ast")
    assert bank.audit["span_coverage"] == dict(
        complete_or_rebind_spans=64, total_or_rebind_worlds=64,
        complete_or_keep_spans=32, total_or_keep_worlds=32,
        complete_second_shock_spans=64, total_second_shock_worlds=64)
    assert bank.audit["unique_preference_pairs"] == len({
        (p.prompt_text, p.chosen, p.rejected) for p in bank.preference_pairs}) == 128
    assert Counter(p.category for p in bank.preference_pairs) == dict(
        localized=16, global_reversal=16, or_rebind=16, or_redundant_rebind=16,
        or_keep_0=16, twins=16, continuation=16, d3=8, d3_solvable=8)
    commissioning = [r for r in bank.sft_rows if r.bank == "A"]
    assert len({(r.world_id, r.prompt_text) for r in commissioning}) == (2776 if arm == "r1_tool" else 2853)
    assert sum(json.loads(r.action_text)[0] == "L" for r in commissioning) == 112
    assert sum(json.loads(r.action_text)[0] == "O" and " clamp=" in r.prompt_text
               and f" clamp={json.loads(r.action_text)[2]} " not in r.prompt_text
               for r in commissioning) == 112
    later = [r for r in bank.sft_rows if r.bank == "B"]
    verbs = Counter(json.loads(r.action_text)[0] for r in later)
    assert sum(verbs.pop(k, 0) for k in "IVOE") == 1920
    assert verbs == dict(L=896, P=192, R=256, S=720, A=112)
    indexed = arm in ("hegel_o2o", "graph_cache")
    expected_prompts = {"R": 128, "P": 64} if indexed else {"R": 128}
    for verb, expected in expected_prompts.items():
        exposure = Counter(r.prompt_text for r in later if json.loads(r.action_text)[0] == verb)
        assert len(exposure) == expected and max(exposure.values()) - min(exposure.values()) <= 1
    if indexed:
        assert len({r.prompt_text for r in later if json.loads(r.action_text)[0] == "L"}) == 464
    _check_run23_balance(bank, later, indexed)
    for audit in (bank.audit, bank.audit["sft"]):
        assert audit["prefix_conflicts"] == audit["illegal_actions"] == 0
        assert audit["prompt_overflows"] == audit["truncations"] == 0


def _check_run23_balance(bank, later, indexed):
    worlds = {w.world_id: w for w in train_worlds()}
    first, second, keep = Counter(), Counter(), Counter()
    global_lifts, reconvergent, receipts = Counter(), Counter(), Counter()
    for row in later:
        w = worlds[row.world_id]
        cmd = json.loads(row.action_text)
        verb = cmd[0]
        evidence = next(line for line in row.prompt_text.splitlines() if line.startswith("E "))
        if w.motif == OR and row.t == w.shift_at:
            assignment = _or_assignment(w)
            if evidence.split()[-1].startswith("V"):
                assert " R" not in evidence
                first[assignment] += 1
                if assignment == "keep_0":
                    keep[verb] += 1
                else:
                    assert verb == "R"
                block = row.prompt_text.splitlines()[-1]
                assert len(re.findall(r"\(\d\d[QG]\)\|\(\d\d[QG]\)", block)) == (2 if indexed else 0)
                assert token_count(block) <= MAX_MEMORY_TOKENS
            elif verb == "R":
                assert evidence.count(" R") == 1
                second[assignment] += 1
        if verb == "L":
            if w.anti_transfer and row.t == w.reversal_at:
                assert cmd[2][1][1][0] == "-"
                global_lifts[row.prompt_text] += 1
            else:
                assert row.category == "first_repair" and cmd[2][1][1][0] == "/"
                if w.motif == "reconvergent_shift":
                    reconvergent[row.prompt_text] += 1
        if verb == "P" and w.episodes[row.t].single_setting:
            if f" O{cmd[1]:02d}@{w.episodes[row.t].query}=" not in evidence:
                receipts[row.world_id, row.t] += 1
    assert first == dict(keep_0=64, rebind_0=64, rebind_1=64)
    assert second == dict(rebind_0=64, rebind_1=64)
    assert keep == {"hegel_o2o": {"L": 64}, "graph_cache": {"L": 64},
                    "flat_rl": {"P": 51, "L": 13}, "r1_tool": {"P": 44, "S": 20}}[bank.arm]
    assert len(global_lifts) == 32 and set(global_lifts.values()) == {5}
    assert sum(reconvergent.values()) == 160 and max(reconvergent.values()) - min(reconvergent.values()) <= 1
    assert len(receipts) == 16 and min(receipts.values()) >= 2
    assert bank.audit["run23_balance"] == dict(
        first_post_v_or=first, bank_b_global_lifts=160, bank_b_reconvergent_lifts=160,
        bank_b_receipt_patches_distinct=16, bank_b_receipt_patches_total=sum(receipts.values()))
    errors = [r for r in bank.sft_rows if r.corruption == "write" and (r.world_id, r.t) in receipts]
    assert {(r.world_id, r.t) for r in errors} == set(receipts)
    for r in errors:
        op, key, value = json.loads(r.action_text)
        assert op == "P" and r.corrupted_text == _cmd("P", key, str(F(value) + 1))

    # Replay natural reconvergent repairs independently of the sampler's labels.
    selected = {(r.prompt_text, r.action_text) for r in later}
    teacher = ArmTeacher(bank.arm, "ast")
    for w in worlds.values():
        if w.motif != "reconvergent_shift":
            continue
        s = G2aNeuralSession(w, bank.arm)
        episode = []
        for decision, view in _steps(s, teacher):
            if not s.ep.t:
                continue
            episode.append((view.prompt_text, decision.text))
            if decision.text == _cmd("S"):
                verbs = "".join(json.loads(text)[0] for _, text in episode)
                if verbs.endswith(("PS", "LS")):
                    start = next(i for i, op in enumerate(verbs) if op != "I")
                    assert selected.issuperset(episode[start:])
                episode = []


@pytest.mark.parametrize("mode", REPAIR_MODES)
def test_clamped_teacher_abstains_after_spending_lift_allowance(worlds, mode):
    world = next(w for w in worlds if w.motif == "true_identifiability" and w.solvable)
    session = G2aNeuralSession(world, "hegel_o2o")
    teacher = ArmTeacher(session.arm, mode)
    session.open_episode()
    for verb in "VOO":
        cmd = json.loads(teacher(session))
        assert cmd[0] == verb
        _apply(session, *cmd)
    cmd = json.loads(teacher(session))
    assert cmd[0] == "L"
    result = session.apply_command(_cmd("L", cmd[1], "0"))
    assert result.error == "Rejected write" and session.reply.spendable == 0
    assert teacher(session) == '["A"]'
    _apply(session, "A")


def test_balanced_datasets_and_round_trip(tmp_path, dataset):
    arm = dataset.arm
    tag, opposite = {"hegel_o2o": ("H", "G"), "graph_cache": ("G", "H"),
                     "flat_rl": ("F", None), "r1_tool": ("R", None)}[arm]
    rows, pairs = dataset.sft_rows, dataset.preference_pairs
    assert len(rows) == 8192 and len(pairs) == dataset.audit["unique_preference_pairs"] == 16
    assert dataset.audit["span_coverage"] == dict(
        complete_or_rebind_spans=8, total_or_rebind_worlds=8,
        complete_or_keep_spans=4, total_or_keep_worlds=4,
        complete_second_shock_spans=8, total_second_shock_worlds=8)
    assert Counter(r.bank for r in rows) == dict(A=3072, B=4096, C=1024)
    assert all(r.t == 0 for r in rows if r.bank == "A")
    assert all(r.t > 0 for r in rows if r.bank == "B")
    verbs = Counter(json.loads(r.action_text)[0] for r in rows if r.bank == "B")
    assert sum(verbs.pop(k, 0) for k in "IVOE") == 320 + 320 + 640 + 640
    assert verbs == dict(L=896, P=192, R=256, S=720, A=112)
    recoveries = [r for r in rows if r.bank == "C"]
    assert Counter(r.corruption for r in recoveries) == dict(
        lift_write=192, write=64, redundant_rebind=192, rebind=128,
        budget=128, probe=128, node=96, redundant=96)
    assert all(r.corrupted_text and r.corrupted_text != r.action_text for r in recoveries)
    assert Counter(p.category for p in pairs) == dict(
        localized=2, global_reversal=2, or_rebind=2, or_redundant_rebind=2,
        or_keep_0=2, twins=2, continuation=2, d3=1, d3_solvable=1)
    assert sum(r.is_alt_view for r in rows) == (819 if opposite else 0)
    assert dataset.provenance["alt_view_fraction"] == (.1 if opposite else 0.0)
    for row in rows:
        assert f"M {opposite if row.is_alt_view else tag}" in row.prompt_text
    for row in (*rows, *pairs):
        assert len(row.prompt_text.encode()) <= MAX_PROMPT_TOKENS
        assert all(token not in row.prompt_text for token in (
            "recommended", "global_reversal", "best_clause", "seed", "motif"))
    audit = verify_prefix_consistency(rows)
    assert audit["prefix_conflicts"] == audit["illegal_actions"] == audit["truncations"] == 0
    assert audit["max_prompt_tokens"] <= MAX_PROMPT_TOKENS
    mask = _G2aSyntaxMask(_ByteTokenizer())
    for pair in pairs:
        assert pair.chosen != pair.rejected
        assert mask.accepts(pair.chosen) and mask.accepts(pair.rejected)
    path = tmp_path / "data.jsonl"
    save_g2a_dataset(dataset, path)
    header = json.loads(path.read_text().splitlines()[0])
    assert header["protocol"] == PROTOCOL and header["repair_mode"] == "affine"
    assert load_g2a_dataset(path) == dataset
    if arm == "hegel_o2o":
        lines = path.read_text().splitlines()
        for i in (1, -1):
            corrupted = lines.copy()
            corrupted[i] = json.dumps({**json.loads(corrupted[i]), "prompt_text": "altered"})
            path.write_text("\n".join(corrupted) + "\n")
            with pytest.raises(ValueError, match="SHA-256"):
                load_g2a_dataset(path)
        again = build_g2a_training_datasets(arm, train_blocks=1)
        assert len(dataset.dataset_sha256) == len(dataset.preference_sha256) == 64
        assert dataset.dataset_sha256 == again.dataset_sha256
        assert dataset.preference_sha256 == again.preference_sha256


@pytest.mark.parametrize("arm", NEURAL_ARMS)
def test_scaled_ast_recovery_replays_paid_prefix_and_binds_repair_mode(tmp_path, worlds, arm):
    config = dict(arm=arm, expected_train_blocks=1, expected_sft_rows=256, expected_pref_pairs=4)
    dataset = build_g2a_training_datasets(arm, train_blocks=1, sft_rows=256, pref_pairs=4,
                                          repair_mode="ast", seed=17)
    assert Counter(r.bank for r in dataset.sft_rows) == dict(A=96, B=128, C=32)
    balance = dataset.audit["run23_balance"]
    assert balance["first_post_v_or"] == dict(keep_0=2, rebind_0=2, rebind_1=2)
    assert balance["bank_b_global_lifts"] == balance["bank_b_reconvergent_lifts"] == 5
    assert verify_dataset_provenance(dataset, **config, expected_repair_mode="ast")["repair_mode"] == "ast"
    with pytest.raises(ValueError, match="repair_mode"):
        verify_dataset_provenance(dataset, **config, expected_repair_mode="affine")
    with pytest.raises(ValueError, match="repair_mode"):
        ArmTeacher(arm, "invalid")
    path = tmp_path / "ast.jsonl"
    save_g2a_dataset(dataset, path, repair_mode="ast")
    assert load_g2a_dataset(path, repair_mode="ast") == dataset
    with pytest.raises(ValueError, match="repair_mode"):
        load_g2a_dataset(path, repair_mode="affine")
    header, body = path.read_text().split("\n", 1)
    path.write_text(json.dumps({**json.loads(header), "repair_mode": "affine"}) + "\n" + body)
    with pytest.raises(ValueError, match="repair_mode"):
        load_g2a_dataset(path)

    recoveries = [r for r in dataset.sft_rows if r.bank == "C"]
    assert {r.corruption for r in recoveries} >= {"lift_write", "redundant_rebind"}
    _replay_recoveries(worlds, ArmTeacher(arm, "ast"), recoveries)
    verify_prefix_consistency(dataset.sft_rows)


def test_paid_recoveries_replay_and_finish_cleanly(dataset, worlds):
    rows = [r for r in dataset.sft_rows if r.corruption == "redundant"]
    assert len(rows) == 96
    for kind in ("lift_write", "redundant_rebind"):
        rows.extend([r for r in dataset.sft_rows if r.corruption == kind][:12])
    _replay_recoveries(worlds, ArmTeacher(dataset.arm), rows)
    assert dataset.audit["sft"]["examples"] == 8192
    assert dataset.audit["sft"]["prefix_conflicts"] == 0


def _replay_recoveries(worlds, teacher, rows):
    mask = _G2aSyntaxMask(_ByteTokenizer())
    lookup = {w.world_id: w for w in worlds}
    for row in rows:
        root = G2aNeuralSession(lookup[row.world_id], teacher.arm)
        root.open_episode()
        for _ in range(row.prefix_length):
            _apply(root, *json.loads(teacher(root)))
            if root.ep is None:
                root.open_episode()
        assert root.ep.t == row.t and not root.had_rejection
        branch = root.clone()
        result = branch.apply_command(row.corrupted_text)
        assert not result.truncated and branch.ep is not None
        assert render_prompt(root) != render_prompt(branch)
        redundant = row.corruption in ("redundant", "redundant_rebind")
        if row.corruption == "redundant_rebind":
            assert mask.accepts(row.corrupted_text)
            op, key, clause = json.loads(row.corrupted_text)
            k = f"n{key:02d}"
            view = visible_memory(root)
            assert op == "R" and len(view.lookup(k).support_clauses) > 1
            assert clause == view.rebindings.get(k, view.reads[k].active_clause_idx)
            assert root.reply.spendable >= REBIND + PROBE + PATCH + VERIFY
            assert result.exec_valid and not branch.had_rejection
            assert root.reply.remaining - branch.reply.remaining == REBIND
            assert not branch.memory.evaluations
        elif redundant:
            assert mask.accepts(row.corrupted_text)
            op, key = json.loads(row.corrupted_text)
            assert op == "I" and f"n{key:02d}" in root.memory.inspected
            assert result.syntax_valid and result.exec_valid and not branch.had_rejection
            assert branch.reply.remaining == root.reply.remaining - INSPECT
            assert branch.primitive_calls == root.primitive_calls + 1
            assert branch.model_decisions == root.model_decisions + 1
            assert branch.memory.inspected == root.memory.inspected
            assert branch.memory.evidence[-1].startswith(f"I{key:02d}=")
            assert branch.memory.evidence[-1] in root.memory.evidence
        else:
            assert not result.exec_valid and branch.had_rejection
            if row.corruption == "lift_write":
                assert result.error == "Rejected write" and mask.accepts(row.corrupted_text)
                assert json.loads(teacher(root))[0] == json.loads(row.corrupted_text)[0] == "L"
                assert root.reply.remaining - branch.reply.remaining == LIFT + VERIFY
        override = branch.alternate_arm if row.is_alt_view else None
        assert row.prompt_text == render_prompt(branch, memory_override=override)
        assert row.corrupted_text != row.action_text == teacher(branch)
        _apply(branch, *json.loads(row.action_text))
        while len(branch.world_scores) < H:
            branch.run_episode(teacher)
        assert branch.illegal_actions == (0 if redundant else 1) and branch.truncations == 0


def test_all_design_b_pairs_have_strict_exact_continuation_returns(worlds, dataset):
    arm, pairs = dataset.arm, dataset.preference_pairs
    pending = defaultdict(set)
    for pair in pairs:
        pending[pair.world_id, pair.t, pair.prompt_text].add(pair)
    teacher = ArmTeacher(arm)
    selected = {(r.world_id, r.prompt_text, r.action_text) for r in dataset.sft_rows if r.bank != "C"}
    sequences = []

    def suffix(root, text):
        branch = root.clone()
        _apply(branch, *json.loads(text))
        while len(branch.world_scores) < H:
            branch.run_episode(teacher)
        assert not branch.illegal_actions and not branch.truncations
        return sum(x.task_b for x in branch.world_scores[root.ep.t:])

    assert len(pairs) == len({(p.prompt_text, p.chosen, p.rejected) for p in pairs}) == 16
    assert {p.category for p in pairs} >= {"d3_solvable", "or_redundant_rebind", "or_keep_0"}
    for w in worlds:
        s = G2aNeuralSession(w, arm)
        for t in range(H):
            s.open_episode()
            sequence = ""
            while s.ep is not None:
                chosen = teacher(s)
                prompt = render_prompt(s)
                covered = (w.world_id, prompt, chosen) in selected
                if not covered and s.alternate is not None:
                    covered = (w.world_id, render_prompt(s, memory_override=s.alternate_arm), chosen) in selected
                if t == 0:
                    assert covered  # Commissioning must include every teacher decision.
                sequence += json.loads(chosen)[0] if covered else "-"
                for pair in pending.pop((w.world_id, t, prompt), ()):
                    assert pair.chosen == chosen
                    if pair.category == "d3_solvable":
                        assert t == 0 and w.solvable and pair.rejected == '["A"]'
                        assert json.loads(chosen)[0] == "O" and F(json.loads(chosen)[2]) != s.ep.clamp
                    if pair.category == "or_redundant_rebind":
                        op, key, clause = json.loads(pair.rejected)
                        assert op == "R" and json.loads(chosen) == ["R", key, 1 - clause]
                    if pair.category == "or_keep_0":
                        op, key, clause = json.loads(pair.rejected)
                        assert op == "R" and clause == 1 and json.loads(chosen)[0] in ("L", "P", "S")
                    assert suffix(s, chosen) > suffix(s, pair.rejected), pair
                _apply(s, *json.loads(chosen))
            if t:
                sequences.append(sequence)
    assert not pending
    for transition in ("EO", "OS", "OL", "OEOP", "OEOL", "VR", "LS", "PS", "VOA"):
        assert any(transition in sequence for sequence in sequences), transition


def _assert_balanced_prefixes(schedule, repair_mode):
    """Check the restored paid decisions independently of host stratum labels."""
    shocks, d3, monitors = [], [], []
    for p in schedule:
        if p.category not in ("second_shock", "d3_or_stopping", "or_preservation"):
            continue
        session = p.restore()
        cmd = json.loads(ArmTeacher(p.arm, repair_mode)(session))
        if p.category == "second_shock":
            assert p.t == p.world.reversal_at
            local = bool(p.world.episodes[p.t].exceptions)
            shocks.append(("localized" if local else "global", cmd[0]))
            if cmd[0] in ("E", "O"):
                assert F(cmd[2]) == session.ep.query + 1
        elif p.category == "d3_or_stopping":
            assert p.world.motif == "true_identifiability" and session.ep.clamp is not None
            d3.append((p.world.solvable, cmd[0]))
            if cmd[0] == "O":
                assert F(cmd[2]) != session.ep.clamp
        else:
            assert p.t == p.world.shift_at
            assignment = _or_assignment(p.world)
            previous = json.loads(p.commands[-1])[0]
            if cmd[0] == "E":
                assert previous == "R"
            if assignment == "keep_0":
                assert previous == "V" and cmd[0] in ("P", "L", "S")
            else:
                assert cmd[0] in ("R", "E")
            monitors.append((assignment, cmd[0] == "E"))
    rounds = len(schedule) // 6
    assert shocks == [
        ("global", "E"), ("localized", "E"), ("global", "L"), ("localized", "P"),
        ("global", "O"), ("localized", "O"), ("global", "L"), ("localized", "P"),
    ][:rounds]
    assert d3 == [(True, "O"), (False, "A"), (True, "L"), (False, "A")] * (rounds // 4)
    assert [kind for kind, _ in monitors] == (["rebind_0", "rebind_1", "keep_0"] * 3)[:rounds]
    assert all(any(post for _, post in monitors[i:i + 4]) for i in range(0, rounds, 4))


def test_full_train_prefix_schedules_match_every_parent_across_arms():
    plans, populations = {}, {}
    for arm in NEURAL_ARMS:
        bank = build_rloo_prefix_bank(arm, train_blocks=8, seed=0)
        populations[arm] = {(p.category, p.world.world_id) for p in bank}
        assert len(populations[arm]) == len(bank)
        assert len({p.world.world_id for p in bank}) == 512
        # Seed 1 also ranks an unaffordable R1 repair among the first eight.
        for seed, count in ((0, 48), (0, 24), (1, 48)):
            schedule = stratified_rloo_prefix_schedule(bank, count, seed=seed)
            assert tuple(p.category for p in schedule) == RLOO_PREFIX_FAMILIES * (count // 6)
            _assert_balanced_prefixes(schedule, "affine")
            parents = tuple(p.world.world_id for p in schedule)
            assert parents == plans.setdefault((seed, count), parents)
            assert len({(p.category, p.world.world_id) for p in schedule}) == count
            assert all(p.arm == arm for p in schedule)
            if seed == 0 and count == 48:
                for prefix in schedule:
                    assert prefix.restore().arm == arm
    assert plans[0, 24] == plans[0, 48][:24]
    assert plans[0, 48] != plans[1, 48]
    # The R1 bank is the common eligible population. Only first-repair
    # decisions on these two motifs can be missing after paid acquisition.
    motifs = {w.world_id: w.motif for w in train_worlds()}
    common = populations["r1_tool"]
    for population in populations.values():
        assert common <= population
        assert all(family == "first_repair" and motifs[wid] in ("or_preservation", "reconvergent_shift")
                   for family, wid in population - common)


def test_prefix_sampling_is_independent_of_world_iteration_order(worlds, monkeypatch):
    def sample(batch):
        monkeypatch.setattr("hegel_o2o.g2a.neural_data.train_worlds", lambda blocks: batch)
        bank = build_rloo_prefix_bank("flat_rl", seed=7)
        return {(p.category, p.world.world_id): p.commands for p in bank}

    assert sample(worlds[:6]) == sample(worlds[:6][::-1])


def test_critical_prefix_replay_restores_live_sibling_states():
    bank = build_rloo_prefix_bank("graph_cache", train_blocks=1, seed=17, repair_mode="ast")
    samples = {p.category: p for p in bank}
    assert set(samples) == set(RLOO_PREFIX_FAMILIES) == {
        "commissioning", "first_repair", "second_shock", "or_preservation", "d3_or_stopping", "twins"}
    assert all(p.t == 0 for p in bank if p.category == "commissioning")
    assert any(p.t == 0 and p.category == "d3_or_stopping" for p in bank)
    for total in (48, 24):
        schedule = stratified_rloo_prefix_schedule(bank, total, seed=4)
        _assert_balanced_prefixes(schedule, "ast")
        assert schedule == stratified_rloo_prefix_schedule(reversed(bank), total, seed=4)
        assert Counter(p.category for p in schedule) == {k: total // 6 for k in samples}
    uneven = stratified_rloo_prefix_schedule(bank, 8, seed=4)
    assert tuple(p.category for p in uneven) == RLOO_PREFIX_FAMILIES + RLOO_PREFIX_FAMILIES[:2]
    for p in samples.values():
        session = p.restore()
        assert session.ep is not None and render_prompt(session) == p.prompt_text
        assert tuple(a for a, _ in session.journal) == p.history
        sibling = session.clone()
        _apply(sibling, "S")
        assert render_prompt(session) == p.prompt_text
        replay = p.restore()
        assert replay.journal == session.journal and replay.world_scores == session.world_scores
        assert replay.model_decisions == session.model_decisions
        assert replay.primitive_calls == session.primitive_calls
    with pytest.raises(SplitCustodyError, match="TRAIN"):
        replace(bank[0], world=replace(bank[0].world, split="unsupported")).restore()
    with pytest.raises(ValueError):
        replace(bank[0], history=()).restore()


def test_tokenizer_provenance_uses_g0_bytes_and_binds_both_digests(tmp_path):
    tokenizer = _ByteTokenizer()
    tokenizer.backend_tokenizer = SimpleNamespace(to_str=lambda: '{"vocab": "π"}')
    tokenizer.chat_template = {"second": "π", "first": "β"}
    expected = dict(tokenizer_kind="hf",
                    tokenizer_sha256=sha256('{"vocab": "π"}'.encode()).hexdigest(),
                    chat_template_sha256=sha256(json.dumps(
                        tokenizer.chat_template, sort_keys=True).encode()).hexdigest())
    assert tokenizer_provenance(tokenizer) == expected
    bank = build_g2a_training_datasets("graph_cache", train_blocks=1, sft_rows=8, pref_pairs=4,
                                       tokenizer=tokenizer, seed=71)
    path = tmp_path / "bank.jsonl"
    save_g2a_dataset(bank, path)
    bank = load_g2a_dataset(path)
    config = dict(arm="graph_cache", expected_train_blocks=1, expected_sft_rows=8,
                  expected_pref_pairs=4, require_hf_tokenizer=True,
                  expected_tokenizer_sha256=expected["tokenizer_sha256"],
                  expected_chat_template_sha256=expected["chat_template_sha256"])
    assert verify_dataset_provenance(bank, **config)["seed"] == 71
    for key in ("tokenizer_sha256", "chat_template_sha256"):
        with pytest.raises(ValueError, match=key):
            verify_dataset_provenance(bank, **{**config, "expected_" + key: "0" * 64})
    lines = path.read_text().splitlines()
    header = json.loads(lines[0])
    header["provenance"]["seed"] += 1
    path.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="provenance"):
        load_g2a_dataset(path)


def test_dataset_provenance_rejects_expanded_single_block_and_fallback(worlds):
    bank = build_g2a_training_datasets("hegel_o2o", train_blocks=1)
    config = dict(arm=bank.arm, expected_train_blocks=1, expected_pref_pairs=16)
    p = verify_dataset_provenance(bank, **config)
    assert p == dict(arm=bank.arm, protocol=PROTOCOL, repair_mode="affine",
                     renderer_version=RENDERER_VERSION, train_blocks=1,
                     world_count=64, cluster_count=54, sft_rows=8192, pref_pairs=16,
                     seed=0, alt_view_fraction=0.1, dataset_sha256=bank.dataset_sha256,
                     preference_sha256=bank.preference_sha256, **tokenizer_provenance(None),
                     world_ids_sha256=sha256("\n".join(sorted(w.world_id for w in worlds)).encode()).hexdigest())
    assert (PROTOCOL, RENDERER_VERSION) == ("g2a_v2", "g2a_v2_r3")
    assert p["tokenizer_kind"] == "fallback"
    with pytest.raises(ValueError, match="HF"):
        verify_dataset_provenance(bank, **config, require_hf_tokenizer=True)
    with pytest.raises(ValueError, match="train_blocks"):
        verify_dataset_provenance(bank, arm=bank.arm)
    for key, value in (("protocol", "stale"), ("repair_mode", "ast"),
                       ("renderer_version", "stale"), ("world_ids_sha256", "f" * 64),
                       ("cluster_count", 432), ("sft_rows", 8), ("pref_pairs", 4),
                       ("alt_view_fraction", 0.7)):
        with pytest.raises(ValueError, match=key):
            verify_dataset_provenance(replace(bank, provenance={**p, key: value}), **config)
    # Even a copied eight-block manifest cannot make a repeated single block cover all 512 IDs.
    full = train_worlds(8)
    digest = sha256("\n".join(sorted(w.world_id for w in full)).encode()).hexdigest()
    forged = replace(bank, provenance=dict(p, train_blocks=8, world_count=512, cluster_count=432,
                                           world_ids_sha256=digest),
                     audit=dict(bank.audit, worlds=512, clusters=432, world_ids_sha256=digest))
    with pytest.raises(ValueError, match="world coverage"):
        verify_dataset_provenance(forged, arm=bank.arm, expected_pref_pairs=16)


def _b0_report(profile="full_16u", *, mode="affine", sft=5, rloo=.5, evaluation=1, prior=0.0):
    """Production-shaped evidence with simulated hardware measurements."""
    banks = {
        arm: dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, repair_mode=mode,
                  sft_rows=8192, pref_pairs=128, teacher_actions=8448, syntax_accepted=8448,
                  teacher_rejected=0, teacher_exclusions=0, teacher_truncations=0, truncations=0,
                  prefix_conflicts=0, prompt_overflows=0, max_prompt_tokens=850,
                  dataset_sha256=sha256(arm.encode()).hexdigest(),
                  preference_sha256=sha256((arm + "_pref").encode()).hexdigest())
        for arm in NEURAL_ARMS
    }
    checks = dict.fromkeys(B0_REQUIRED_CHECKS, True)
    checks.update(rloo_throughput=rloo >= .261, eval_throughput=evaluation >= .569)
    return dict(protocol=PROTOCOL, renderer_version=RENDERER_VERSION, repair_mode=mode,
                B0_CANARY_PASS=True, qualification_profile=profile, checks=checks,
                digests=LOCKED_G0_DIGESTS.copy(), model_digests=LOCKED_G0_DIGESTS.copy(),
                world_size=4, precision="torch.float16", gpu_uuids=[f"GPU-{i}" for i in range(4)],
                nvml_peak_gib=9.5, nvml_peak_gib_by_rank=[8, 8.5, 9, 9.5], max_new_tokens=96,
                sibling_leaks=0, budget_version_mismatches=0, rollout_prompt_overflows=0,
                replay_tolerance=.50, replay_p95_tolerance=.025,
                p95_abs_sampling_replay_logprob_diff=.025, max_abs_sampling_replay_logprob_diff=.50,
                datasets=banks, dataset_sha256={arm: b["dataset_sha256"] for arm, b in banks.items()},
                preference_sha256={arm: b["preference_sha256"] for arm, b in banks.items()},
                elapsed_seconds=600, sft_rows_per_sec=sft, sampled_episodes_per_sec=rloo,
                eval_episodes_per_sec=evaluation,
                **project_run2_gpu_hours(600, sft, rloo, evaluation, prior_gpu_hours=prior))


def test_run2_projection_prices_both_modes_attribution_and_prior_time():
    projection = project_run2_gpu_hours(600, 5, .15, .60, prior_gpu_hours=1.25)
    common = 2 * 600 + (4 * 8192 + 2 * 4096) / 5 + (512 + 4096 + 3072 + 11264) / .60
    assert projection == dict(
        gpu_hour_cap=48., b0_canaries_budget=2, sft_rows_budget=40960, diag_episodes_budget=7680,
        attribution_episodes_budget=3072, eval_episodes_budget=11264, prior_gpu_hours=1.25,
        projected_gpu_hours_full_16u=pytest.approx(1.25 + 4 * (common + 2816 / .15) / 3600),
        projected_gpu_hours_scaled_8u=pytest.approx(1.25 + 4 * (common + 1408 / .15) / 3600))
    # The audit's 47.30-hour false pass costs over 55 hours even without prior expenditure.
    report = _b0_report("scaled_8u", rloo=.15, evaluation=.60)
    assert report["projected_gpu_hours_scaled_8u"] > 55
    assert not validate_b0_report(report) and b0_qualification_profile(report) == "failed"


@pytest.mark.parametrize("profile,options,limit", [
    ("full_16u", {}, 48 / 1.10),
    ("scaled_8u", dict(mode="ast", sft=40, rloo=.25, evaluation=.56), 48.),
])
def test_b0_profile_enforces_recomputed_cap_even_with_rounding(profile, options, limit):
    key = "projected_gpu_hours_" + profile
    prior = limit - _b0_report(profile, **options)[key]
    assert prior > 0
    report = _b0_report(profile, prior=prior, **options)
    assert report[key] == limit
    assert validate_b0_report(report) and b0_qualification_profile(report) == profile
    report["b0_projection_elapsed_seconds"] = report.pop("elapsed_seconds")
    assert validate_b0_report(report)
    for field in ("projected_gpu_hours_full_16u", "projected_gpu_hours_scaled_8u"):
        assert validate_b0_report({**report, field: report[field] - 5e-7})
        assert not validate_b0_report({**report, field: report[field] - 2e-6})
    over = _b0_report(profile, prior=prior + 5e-7, **options)
    assert not validate_b0_report(over)
    over[key] = limit
    assert not validate_b0_report(over) and b0_qualification_profile(over) == "failed"


def test_b0_checks_cannot_be_omitted_or_replaced_with_truthy_values():
    report = _b0_report()
    assert len(B0_REQUIRED_CHECKS) == 14 and "real_model" in B0_REQUIRED_CHECKS
    for key in B0_REQUIRED_CHECKS:
        checks = report["checks"].copy()
        del checks[key]
        assert not validate_b0_report(dict(report, checks=checks))
        for value in (False, 1):
            checks[key] = value
            invalid = dict(report, checks=checks)
            assert not validate_b0_report(invalid) and b0_qualification_profile(invalid) == "failed"
    scaled = _b0_report("scaled_8u", sft=40, rloo=.25, evaluation=.56)
    scaled["checks"]["real_model"] = False
    assert not validate_b0_report(scaled, allow_synthetic=True)
    for rates in (dict(rloo=.26, sft=100), dict(evaluation=.56, rloo=2, sft=100)):
        slow = _b0_report(**rates)
        assert slow["projected_gpu_hours_full_16u"] * 1.1 < 48
        slow["checks"] = report["checks"]
        assert not validate_b0_report(slow)


def test_b0_rejects_incomplete_or_inconsistent_measurements():
    report = _b0_report()
    for key in report:
        assert not validate_b0_report({k: v for k, v in report.items() if k != key}), key
    for key, value in (
        ("error", None), ("B0_CANARY_PASS", 1), ("renderer_version", "old"), ("digests", {}),
        ("model_digests", {}), ("repair_mode", "invalid"), ("qualification_profile", "failed"),
        ("world_size", 3), ("precision", "fp32"), ("nvml_peak_gib", 9.51),
        ("nvml_peak_gib_by_rank", [8] * 3), ("nvml_peak_gib_by_rank", [8, 0, 8, 8]),
        ("gpu_uuids", ["a", "b", "c", " a"]), ("gpu_uuids", ["a", "b", "c", " "]),
        ("max_new_tokens", True), ("max_new_tokens", 0), ("max_new_tokens", MAX_GEN_TOKENS + 1),
        ("sibling_leaks", 1), ("budget_version_mismatches", 1), ("rollout_prompt_overflows", 1),
        ("replay_tolerance", .51), ("replay_p95_tolerance", .03),
        ("p95_abs_sampling_replay_logprob_diff", .026), ("max_abs_sampling_replay_logprob_diff", .51),
        ("b0_canaries_budget", 1), ("sft_rows_budget", 32768), ("diag_episodes_budget", 4352),
        ("attribution_episodes_budget", 0), ("eval_episodes_budget", 10240), ("gpu_hour_cap", 49),
        ("elapsed_seconds", 1), ("sft_rows_per_sec", 0), ("sampled_episodes_per_sec", float("nan")),
        ("eval_episodes_per_sec", float("inf")), ("prior_gpu_hours", -1),
        ("projected_gpu_hours_full_16u", 10 ** 400),
        ("projected_gpu_hours_scaled_8u", float("nan")), ("projected_gpu_hours_full_16u", 1),
    ):
        invalid = {**report, key: value}
        assert not validate_b0_report(invalid) and b0_qualification_profile(invalid) == "failed", key


def test_b0_requires_four_complete_mode_matched_banks_and_both_hashes():
    report = _b0_report()
    for arm, bank in report["datasets"].items():
        for key in ("protocol", "renderer_version"):
            banks = {**report["datasets"], arm: {k: v for k, v in bank.items() if k != key}}
            assert not validate_b0_report(dict(report, datasets=banks)), key
        for key, value in (("sft_rows", 4096), ("pref_pairs", 127), ("teacher_actions", 8192),
                           ("protocol", "old"), ("renderer_version", "old"),
                           ("syntax_accepted", 8447), ("repair_mode", "ast"), ("prefix_conflicts", 1),
                           ("max_prompt_tokens", 1153), ("teacher_rejected", 1), ("truncations", 1)):
            banks = {**report["datasets"], arm: {**bank, key: value}}
            assert not validate_b0_report(dict(report, datasets=banks))
        for key in ("dataset_sha256", "preference_sha256"):
            hashes = {**report[key], arm: "a" * 64}
            assert not validate_b0_report({**report, key: hashes})
