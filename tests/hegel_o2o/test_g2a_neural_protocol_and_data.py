"""CPU regression tests for the neutral protocol and TRAIN-only supervision."""

from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
import string
from types import SimpleNamespace

import pytest

from hegel_o2o.manifest import SplitCustodyError
from hegel_o2o.g2a.neural_data import (
    ArmTeacher, NeuralExample, _alternate_prompt, build_g2a_training_datasets, build_rloo_prefix_bank,
    load_g2a_dataset, save_g2a_dataset, train_diag_worlds, train_worlds,
    verify_dataset_provenance, verify_prefix_consistency,
)
from hegel_o2o.g2a.neural_protocol import (
    DEFAULT_ROLLOUT_MAX_NEW_TOKENS, MAX_CONSECUTIVE_REPEATS, MAX_GEN_TOKENS,
    MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS,
    MAX_PROMPT_TOKENS, MAX_TOTAL_TOKENS, NEURAL_ARMS, G2aNeuralSession, GraphNeuralMemory,
    HegelNeuralMemory, NeuralCommand, R1NeuralMemory, StrongFlatBank, _G2aSyntaxMask,
    RENDERER_VERSION, compile_command, parse_command, render_prompt, tariff_line,
    tokenizer_provenance, validate_g2a_turn_tokens, visible_memory,
)
from hegel_o2o.g2a.types import (
    ABSTAIN, H, INSPECT, INTERVENTION, LIFT, PATCH, PROBE, REBIND, SUBMIT, VERIFY,
    Action, PublicEpisode, Split, affine,
)


@pytest.fixture(scope="module")
def worlds():
    return train_worlds(train_blocks=1)


def _cmd(*args):
    return json.dumps(args, separators=(",", ":"))


def _id(key):
    return int(key[1:])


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
    for args in (("I", monitor), ("O", 0), ("E", key), ("V", monitor)):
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
    assert compile_array("O", 2) == (Action("observe", probe_id=ep.probes[2].probe_id),)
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


def test_generation_and_replay_share_a_mask_even_for_byte_fragments():
    tok = _ByteTokenizer()
    mask = _G2aSyntaxMask(tok, stop_ids=(0, 1))
    valid = ['["I",12, 34]', '["V",1,2,3,4,5,6,7,8]', '["O",11]', '["E",0]',
             '["E",1,"-7/2"]', '["P",2,"0"]', '["L",2,"-3/4","1"]',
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
    ('["L",1,["*","x",-', ']]'), ('["O",', ']'), ('["R",1,', ']'),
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
    _apply(a, "O", 0)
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
            idx = next(i for i, p in enumerate(s.probes) if p.node_id == key and p.query == point)
            _apply(s, "O", idx)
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
    _apply(s, "O", 0)
    base = s.reply.value
    release = next(i for i, p in enumerate(s.probes) if p.query != ep.clamp)
    _apply(s, "O", release)
    slope = (s.reply.value - base) / (s.probes[release].query - ep.clamp)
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
                                         probes=session.probes, memory=memory))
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


def test_training_and_diagnostic_parents_are_disjoint():
    bank, diagnostic = train_worlds(), train_diag_worlds()
    assert len(bank) == 512 and len(diagnostic) == 64
    assert all(w.split == Split.TRAIN for w in (*bank, *diagnostic))
    clusters = {w.cluster_id for w in bank}
    assert len(clusters) == 432
    assert clusters.isdisjoint(w.cluster_id for w in diagnostic)
    with pytest.raises(ValueError):
        train_worlds(train_blocks=9)


@pytest.fixture(scope="module", params=NEURAL_ARMS)
def dataset(request):
    return build_g2a_training_datasets(request.param, train_blocks=1)


def test_balanced_datasets_and_round_trip(tmp_path, dataset):
    arm = dataset.arm
    tag, opposite = {"hegel_o2o": ("H", "G"), "graph_cache": ("G", "H"),
                     "flat_rl": ("F", None), "r1_tool": ("R", None)}[arm]
    rows, pairs = dataset.sft_rows, dataset.preference_pairs
    assert len(rows) == 2048 and len(pairs) == 128
    assert Counter(r.category for r in rows) == dict(
        commissioning=448, evidence=320, first_repair=320, second_shock=384,
        or_preservation=288, terminal=288)
    assert Counter(p.category for p in pairs) == dict(
        localized=32, global_reversal=32, or_rebind=24, twins=16, continuation=16, d3=8)
    assert sum(r.is_alt_view for r in rows) == (205 if opposite else 0)
    for row in rows:
        assert f"M {opposite if row.is_alt_view else tag}" in row.prompt_text
    for row in (*rows, *pairs):
        assert len(row.prompt_text.encode()) <= MAX_PROMPT_TOKENS
        assert all(token not in row.prompt_text for token in (
            "recommended", "global_reversal", "best_clause", "seed", "motif"))
    verify_prefix_consistency(rows)
    mask = _G2aSyntaxMask(_ByteTokenizer())
    for pair in pairs:
        assert pair.chosen != pair.rejected
        assert mask.accepts(pair.chosen) and mask.accepts(pair.rejected)
    path = tmp_path / "data.jsonl"
    save_g2a_dataset(dataset, path)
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


def test_all_design_b_pairs_have_strict_exact_continuation_returns(worlds, dataset):
    arm, pairs = dataset.arm, dataset.preference_pairs
    pending = defaultdict(set)
    for pair in pairs:
        pending[pair.world_id, pair.t, pair.prompt_text].add(pair)
    teacher = ArmTeacher(arm)

    def suffix(root, text):
        branch = root.clone()
        _apply(branch, *json.loads(text))
        while len(branch.world_scores) < H:
            branch.run_episode(teacher)
        assert not branch.illegal_actions and not branch.truncations
        return sum(x.task_b for x in branch.world_scores[root.ep.t:])

    assert len(pairs) == 128 and sum(p.category == "continuation" for p in pairs) == 16
    for w in worlds:
        s = G2aNeuralSession(w, arm)
        for t in range(H):
            s.open_episode()
            while s.ep is not None:
                chosen = teacher(s)
                for pair in pending.pop((w.world_id, t, render_prompt(s)), ()):
                    assert pair.chosen == chosen
                    assert suffix(s, chosen) > suffix(s, pair.rejected), pair
                _apply(s, *json.loads(chosen))
    assert not pending


def test_critical_prefix_replay_restores_live_sibling_states():
    bank = build_rloo_prefix_bank("graph_cache", train_blocks=1, seed=17)
    samples = {p.category: p for p in bank}
    assert set(samples) == {"first_repair", "second_shock", "or_preservation", "stopping", "twins"}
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
    p = verify_dataset_provenance(bank, arm=bank.arm, expected_train_blocks=1)
    assert p == dict(arm=bank.arm, renderer_version=RENDERER_VERSION, train_blocks=1,
                     world_count=64, cluster_count=54, sft_rows=2048, pref_pairs=128,
                     seed=0, alt_view_fraction=0.1, dataset_sha256=bank.dataset_sha256,
                     preference_sha256=bank.preference_sha256, **tokenizer_provenance(None),
                     world_ids_sha256=sha256("\n".join(sorted(w.world_id for w in worlds)).encode()).hexdigest())
    assert RENDERER_VERSION == "g2a_v1_r2" and p["tokenizer_kind"] == "fallback"
    with pytest.raises(ValueError, match="HF"):
        verify_dataset_provenance(bank, arm=bank.arm, expected_train_blocks=1, require_hf_tokenizer=True)
    with pytest.raises(ValueError, match="train_blocks"):
        verify_dataset_provenance(bank, arm=bank.arm)
    for key, value in (("renderer_version", "stale"), ("world_ids_sha256", "f" * 64),
                       ("cluster_count", 432), ("sft_rows", 8), ("pref_pairs", 4),
                       ("alt_view_fraction", 0.7)):
        with pytest.raises(ValueError, match=key):
            verify_dataset_provenance(replace(bank, provenance={**p, key: value}), arm=bank.arm,
                                      expected_train_blocks=1)
    # Even a copied eight-block manifest cannot make a repeated single block cover all 512 IDs.
    full = train_worlds(8)
    digest = sha256("\n".join(sorted(w.world_id for w in full)).encode()).hexdigest()
    forged = replace(bank, provenance=dict(p, train_blocks=8, world_count=512, cluster_count=432,
                                           world_ids_sha256=digest),
                     audit=dict(bank.audit, worlds=512, clusters=432, world_ids_sha256=digest))
    with pytest.raises(ValueError, match="world coverage"):
        verify_dataset_provenance(forged, arm=bank.arm)
