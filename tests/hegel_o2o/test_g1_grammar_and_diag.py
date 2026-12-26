"""Closed-menu teacher inclusion, token boundaries and frozen DEV diagnostics."""

import json
import re
from array import array
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from itertools import chain, permutations
from statistics import fmean
from string import printable

import pytest
import torch

from hegel_o2o import (
    ActionVerb, EpisodeState, LiftCandidate, ProbeQuery, WireAction,
    _g1_option_a as option, format_wire_action, g1_eval, g1_frozen_diag as diag,
)
from hegel_o2o._g1_contracts import rank_program, unit_program
from hegel_o2o._g1_dynamics import dynamics_program
from hegel_o2o._g1_model import GeneratedTurn, _SyntaxMask
from hegel_o2o._g1_public import PublicReceipt, encode_prompt, serialize_episode_prompt
from hegel_o2o._g1_rivals import FlatMemoryBank, RivalSession, build_offline_flat_memory_bank
from hegel_o2o.g1_data import build_release_manifest, save_release_manifest
from hegel_o2o.g1_env import PublicReferenceSolver, make_episode
from hegel_o2o.manifest import Split, SplitCustodyError
from test_g1_option_a import ByteTokenizer
from test_g1_perf_parity import _request, _scripted_bundle


ARMS = ("hegel_o2o", "flat_memory", "standard_r1")
PROTOCOL = "closed_menu_v2"
DATASET_SHA256 = "3ae2f1ecd3f3476213f4331ccf10366cf211182e18e0f0ed91883176fa1b2697"
PREFERENCE_SHA256 = "c2df9b1e32ab432384be9a8e2b1b1359572c13e613a0c50fa51355493e9bbd93"
MEM = '<mem>{"op":"NOOP"}</mem>'
ABSTAIN = "<abstain>{}</abstain>"
PROBES = (
    '<probe>{"query":{"arguments":{},"name":"p123"}}</probe>',
    '<probe>{"query":{"name":"p123","arguments":{}}}</probe>',
)
COMMIT = '<commit>{"deliveries":[{"obligation_id":"o","target_id":"h","value":3}]}</commit>'


class _PackedTokenizer:
    """Keep the complete training envelopes within the real renderer's token caps."""

    eos_token_id = 65536

    def encode(self, text, *, add_special_tokens=False):
        data = text.encode()
        return array("H", data + b"\0" * (len(data) % 2))

    def decode(self, ids):
        return array("H", ids).tobytes().rstrip(b"\0").decode()


class _Pieces:
    def __init__(self, pieces):
        self.pieces = tuple(dict.fromkeys(pieces))
        self.vocab_size = len(self.pieces)
        self.ids = {s: i for i, s in enumerate(self.pieces)}

    def decode(self, ids, *, skip_special_tokens):
        return "".join(self.pieces[i] for i in ids)


@pytest.fixture(scope="module")
def canonical_teachers():
    manifest = build_release_manifest(seed=0, train_count=1024, dev_count=256,
                                      locked_pilot_count=0, confirm_count=0)
    rows, digest = option.build_option_a_shared_decisions(manifest)
    pairs = option.build_option_a_design_b(manifest)
    assert len(rows) == 9216 and len(pairs) == 256
    assert digest == DATASET_SHA256
    assert option.shared_dataset_sha256(pairs) == PREFERENCE_SHA256
    return manifest, rows, pairs


@pytest.mark.parametrize("arm", ARMS)
def test_all_train_and_design_b_actions_pass_whole_and_split_masks(canonical_teachers, arm):
    manifest, rows, pairs = canonical_teachers
    bank = build_offline_flat_memory_bank(manifest) if arm == "flat_memory" else None
    tokenizer = _PackedTokenizer()
    examples = option.render_option_a_examples(rows, pairs, arm, tokenizer=tokenizer, memory_bank=bank)
    actors = []
    for i, example in enumerate(examples):
        assert example.preference_only == bool(example.rejected_ids) == (i >= len(rows))
        choices = (example.actor_ids, example.rejected_ids) if example.preference_only else (example.actor_ids,)
        for ids in choices:
            assert ids[-1] == tokenizer.eos_token_id
            actors.append(tokenizer.decode(ids[:-1]))
    assert len(actors) == 9216 + 2 * 256

    # Merge across XML and JSON boundaries while isolating comparisons and partial closes.
    chunks = [re.findall(r'</|><|>\{"|","|"}|[<>{}"]|[^<>{}"]+', raw) for raw in actors]
    vocab = _Pieces(chain(actors, chain.from_iterable(chunks)))
    grammar = _SyntaxMask(arm, PROTOCOL, vocab)
    allowed = {}
    accepted = 0
    for raw, pieces in zip(actors, chunks, strict=True):
        assert "".join(pieces) == raw and len(pieces) < 240
        for tokens in ((raw,), pieces):
            state = grammar.start
            for step, piece in enumerate(tokens):
                # All these segmentations finish before the length cap, so a state's
                # vocabulary mask is shared by every occurrence in the entire ledger.
                if state not in allowed:
                    logits = torch.zeros(vocab.vocab_size)
                    assert grammar.apply(logits, state, step) == state
                    allowed[state] = logits.isfinite().tolist()
                assert allowed[state][vocab.ids[piece]], (raw, piece, state)
                state = grammar.advance(state, piece)
                assert state is not None, (raw, piece)
            assert state == "done", raw
            accepted += 1
    assert accepted == 9728 * 2


def _check_all_boundaries(grammar, raw, *, valid):
    whole = grammar.advance(grammar.start, raw)
    assert (whole == "done") == valid, raw
    # Advance the prefix one character at a time, then merge the entire suffix.
    state = grammar.start
    for i, char in enumerate(raw, 1):
        state = grammar.advance(state, char)
        if state is None:
            assert whole is None, (raw, i)
            return
        assert grammar.advance(state, raw[i:]) == whole, (raw, i)


@pytest.mark.parametrize("arm", ARMS)
def test_comparisons_and_both_probe_orders_at_every_boundary(arm):
    tag = "reason" if arm == "standard_r1" else "calc"
    mem = MEM if arm == "flat_memory" else ""
    grammar = _SyntaxMask(arm, PROTOCOL, _Pieces(["<"]))
    values = COMMIT.replace('"value":3', r'"value":[-123,0,true,false,null,"\u00a7\""]')
    for wire in (*PROBES, ABSTAIN, COMMIT, values):
        for body in ("rank<2", "x<=3", "r<-1", "<2", "x<0 y<9"):
            raw = f"<{tag}>{body}</{tag}>" + mem + wire + " \n"
            _check_all_boundaries(grammar, raw, valid=True)
            if wire == ABSTAIN:
                assert option.parse_closed_menu_v2_output(arm, raw)[2]


@pytest.mark.parametrize("arm", ARMS)
def test_only_ascii_comparisons_or_the_exact_close_may_follow_an_angle(arm):
    vocab = _Pieces([*printable, "\x00", "\xa0", "\xc2", "\ufffd", "２", "é", "2\ufffd", "2é"])
    grammar = _SyntaxMask(arm, PROTOCOL, vocab)
    prefix = f"<{grammar.tag}>rank<"
    state = grammar.advance(grammar.start, prefix)
    logits = torch.zeros(vocab.vocab_size)
    grammar.apply(logits, state, step=1)
    expected = set("0123456789=-/")
    assert {piece for piece, i in vocab.ids.items() if logits[i].isfinite()} == expected
    assert {piece for piece in vocab.pieces if grammar.advance(state, piece) is not None} == expected
    end = f"</{grammar.tag}>" + (MEM if arm == "flat_memory" else "") + ABSTAIN
    for bad in ("", " 2", "\t\n =3", " -4", "\xa0probe/>", "\ufffdprobe/>", "２", "/wrong>"):
        _check_all_boundaries(grammar, prefix + bad + end, valid=False)


@pytest.mark.parametrize("arm", ARMS)
def test_reject_nested_empty_unclosed_and_malformed_actions(arm):
    tag = "reason" if arm == "standard_r1" else "calc"
    mem = MEM if arm == "flat_memory" else ""
    grammar = _SyntaxMask(arm, PROTOCOL, _Pieces(["<"]))
    for body in ("", " \n\t", "rank</wrong>", "x</caX>", "x</foo>", "a<b", "a<probe_count", "x<calc",
                 "x< b", "x<\n\tZ", "x< _", "x< !", "x<?", "x< /", "x<probe/>", "x<probe >",
                 'x<probe id="x">', "x<foo/>", "x<tag >", 'x<tag attr="v">'):
        raw = f"<{tag}>{body}</{tag}>" + mem + ABSTAIN
        assert not option.parse_closed_menu_v2_output(arm, raw)[2]
        _check_all_boundaries(grammar, raw, valid=False)
    for nested in ("probe", "commit", "calc", "reason", "mem", "route_tree",
                   "refute", "aufhebung_lift", "abstain"):
        for tail in ("", ">y"):
            raw = f"<{tag}>x<{nested}{tail}</{tag}>" + mem + ABSTAIN
            _check_all_boundaries(grammar, raw, valid=False)
    _check_all_boundaries(grammar, f"<{tag}>rank<2" + mem + ABSTAIN, valid=False)
    for wire in (
        PROBES[0].replace('"arguments":{}', '"arguments":[]'),
        PROBES[1].replace(',"arguments":{}', ""),
        PROBES[0].replace('"p123"}}', '"p123"}'),
        PROBES[0].replace('p123', r'p\z'), PROBES[1].replace('p123', r'p\u00gt'),
        PROBES[1].replace("</probe>", "</commit>"),
        COMMIT.replace("]}", "}"), COMMIT.replace("]}", "]}]"),
        COMMIT.replace("3", "garbage"), COMMIT.replace("3", "01"), COMMIT.replace("3", "- 2"),
        COMMIT.replace(":3", "3"), COMMIT.replace("3", "3,"), COMMIT.replace("]}", ",]}"),
        '<commit>{"delivery":[]}</commit>', "<bogus>{}</bogus>", "<abstain>{}",
        COMMIT + " extra", COMMIT + "</commit>", COMMIT + ABSTAIN,
    ):
        _check_all_boundaries(grammar, f"<{tag}>x</{tag}>" + mem + wire, valid=False)


@pytest.mark.parametrize("arm", ARMS)
def test_cached_mask_matches_advance_for_crossing_pieces(arm):
    tag = "reason" if arm == "standard_r1" else "calc"
    mem = MEM if arm == "flat_memory" else ""
    close = f"</{tag}>"
    pieces = [
        "rank<2" + close, "<2", "<=", "2", "<", "/", ">", "be>", "probe>", "<probe>",
        "p", " A", "?", " !", "_", " /", "<foo/>", "<probe >", 'probe id="x">', " \t 2",
        "</wrong>", "/wrong>", "wrong>", "</", close, close[1:], close[2:], close[4:],
        close + mem + ABSTAIN, '"', '"bad', '"}}</probe>', '","arguments":{}}}</probe>',
        "\n", ABSTAIN, "</commit>", "]", "}", "]}", "1", "F", "g", "u00a7", "u", "\\", r"\z",
        "true", "rue", "false", "null", "1,2", "3,", "-2", " 1", "01", ",", ":", "x\n",
    ]
    vocab = _Pieces(pieces)
    grammar = _SyntaxMask(arm, PROTOCOL, vocab)
    prefixes = [f"<{tag}>" + body for body in ("", "x", "x<", "x</", "x<-", "x" + close[:4])]
    prefixes.extend(mem + wire.partition("p123")[0] + "p123" for wire in PROBES)
    prefixes.extend(mem + '<commit>{"deliveries":[' + s for s in ("", "-", "2", "{", '{"a"', '{"a":', "t"))
    prefixes.extend([mem + COMMIT, mem + PROBES[0].split("p123")[0] + "\\",
                     mem + PROBES[0].split("p123")[0] + r"\u00"])
    for prefix in prefixes:
        state = grammar.advance(grammar.start, prefix)
        assert state is not None
        expected = [grammar.advance(state, s) is not None for s in vocab.pieces]
        for step in (7, 8):
            logits = torch.zeros(vocab.vocab_size)
            grammar.apply(logits, state, step)
            assert logits.isfinite().tolist() == expected, prefix


@pytest.mark.parametrize("eos", [0, [0, 1], (0, 1)])
def test_all_stops_excluded_in_free_fields_and_restored_only_at_done(eos):
    vocab = _Pieces(["eos", "second", "<|im_end|>", "<|endoftext|>", "<|eot_id|>",
                     "explicit", " ", "<|im_start|>", "a", ABSTAIN, "<calc>"])
    vocab.eos_token_id = eos
    vocab.all_special_ids = [2, 3, 4, 7]
    grammar = _SyntaxMask("hegel_o2o", PROTOCOL, vocab, stop_ids=(5, 6, 10))
    stops = {0, 2, 3, 4, 5, 6, 10}
    if eos != 0:
        stops.add(1)
    assert grammar.stop_ids == stops
    for prefix in ("", "<calc>rank", '<probe>{"query":{"name":"', "<calc>x</calc>", ABSTAIN):
        state = grammar.advance(grammar.start, prefix)
        logits = torch.zeros(vocab.vocab_size, dtype=torch.float16)
        grammar.apply(logits, state, step=5)
        for token in stops:
            assert logits[token] == (0 if state == "done" else -torch.inf)
        if prefix.endswith('name":"'):
            assert logits[7] == logits[8] == 0


def test_batched_decoder_skips_premature_stops_in_calc_and_probe_and_accepts_eos_at_done():
    # The empty commit is syntactically done but fails host validation, so
    # the decoder must sample its next token instead of stopping on the wire.
    invalid = '<commit>{"deliveries":[]}</commit>'
    pieces = {0: "<|im_end|>", 1: "<calc>rank", 2: "<2</calc>" + ABSTAIN,
              3: '<probe>{"query":{"name":"', 4: 'p123","arguments":{}}}</probe>',
              5: invalid, 6: "<|eot_id|>", 7: "config_stop", 11: "extra_eos", 31: "generation_eos"}
    stops = [0, 6, 7, 11, 31]
    bundle = _scripted_bundle(pieces, {8: [1], 9: [3], 10: [5], 1: [*stops, 2], 3: [*stops, 4], 5: [0]})
    bundle.tokenizer.eos_token_id = (0, 11)
    bundle.tokenizer.all_special_ids = [6]
    bundle.base_model.generation_config.stop_token_ids = [7]
    turns = bundle.generate_batch([_request(s) for s in ("8", "8 9", "10")], arm="hegel_o2o",
                                  protocol=PROTOCOL, syntax_only=True, greedy=True, max_new_tokens=3)
    assert [(t.text, t.actor_ids, t.stop_reason) for t in turns] == [
        ("<calc>rank<2</calc>" + ABSTAIN, (1, 2), "wire_complete"),
        (PROBES[1], (3, 4), "wire_complete"), (invalid, (5, 0), "eos")]


def test_no_finite_continuation_cannot_silently_select_stop_index_zero():
    bundle = _scripted_bundle({0: "<|im_end|>", 1: "<calc>rank"}, {8: [1]})
    with torch.no_grad():
        bundle.model.lora.default.weight[1].fill_(-torch.inf)
    with pytest.raises(ValueError, match="No finite continuation"):
        bundle.generate(_request("8"), arm="hegel_o2o", protocol=PROTOCOL, syntax_only=True,
                        greedy=True, max_new_tokens=2, return_logprobs=False)


@pytest.mark.parametrize("nested", ["<probe/>", "<probe >", '<probe id="x">', "<foo/>", "<b"])
def test_decoder_rejects_whole_and_split_markup_in_favor_of_comparison(nested):
    pieces = {1: "<calc>rank", 2: nested, 3: "<2</calc>" + ABSTAIN,
              4: "<calc>rank<", 5: nested[1:], 6: "2</calc>" + ABSTAIN}
    bundle = _scripted_bundle(pieces, {8: [1], 9: [4], 1: [2, 3], 4: [5, 6]})
    turns = bundle.generate_batch([_request("8"), _request("9")], arm="hegel_o2o", protocol=PROTOCOL,
                                  syntax_only=True, greedy=True, max_new_tokens=3)
    assert all(t.text == "<calc>rank<2</calc>" + ABSTAIN and t.stop_reason == "wire_complete" for t in turns)


def _bytelevel_bundle(pieces, choices):
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.BPE({s: i for i, s in enumerate(pieces)}, []))
    backend.decoder = tokenizers.decoders.ByteLevel()
    bundle = _scripted_bundle(dict(enumerate(pieces)), choices)
    bundle.tokenizer.backend_tokenizer = backend
    bundle.tokenizer.vocab_size = len(pieces)
    bundle.tokenizer.decode = backend.decode
    return bundle


@pytest.mark.parametrize("arm,tag", [("hegel_o2o", "calc"), ("standard_r1", "reason")])
def test_bytelevel_split_nonbreaking_space_cannot_hide_markup(arm, tag):
    prefix, end = f"<{tag}>rank<", f"</{tag}>" + ABSTAIN
    # ByteLevel encodes the two bytes of U+00A0 (C2 A0) as U+00C2 and U+0142.
    pieces = ["eos", prefix, "\u00c2", "\u0142", "probe/>" + end, "2" + end]
    bundle = _bytelevel_bundle(pieces, {8: [1], 1: [2, 5], 2: [3], 3: [4], 4: [0]})
    backend = bundle.tokenizer.backend_tokenizer
    assert backend.decode([2]) == backend.decode([3]) == "\ufffd"
    invalid = backend.decode([1, 2, 3, 4])
    assert invalid == prefix + "\xa0probe/>" + end
    assert not option.parse_closed_menu_v2_output(arm, invalid)[2]

    turn = bundle.generate(_request("8"), arm=arm, protocol=PROTOCOL, syntax_only=True,
                           greedy=True, max_new_tokens=5)
    assert turn.actor_ids == (1, 5) and turn.text == prefix + "2" + end
    assert turn.stop_reason == "wire_complete"


@pytest.mark.parametrize("arm", (*ARMS, "frozen_hegel_tree", "base_cot"))
@pytest.mark.parametrize("space,byte_pieces", [
    ("\xa0", "\u00c2\u0142"),        # C2 A0
    ("\u2003", "\u00e2\u0122\u0125"),  # E2 80 83
])
def test_bytelevel_split_whitespace_cannot_close_empty_reasoning(arm, space, byte_pieces):
    tag = "reason" if arm in ("standard_r1", "base_cot") else "calc"
    prefix, end = f"<{tag}>", f"</{tag}>" + (MEM if arm == "flat_memory" else "") + ABSTAIN
    pieces = ["eos", prefix, *byte_pieces, end, "x"]
    close = 2 + len(byte_pieces)
    # After the final byte, prefer closing and EOS over supplying visible content.
    choices = {i: [i + 1] for i in range(1, close - 1)}
    choices.update({8: [1], close - 1: [close, 0, close + 1], close: [0], close + 1: [close]})
    bundle = _bytelevel_bundle(pieces, choices)
    backend = bundle.tokenizer.backend_tokenizer
    assert all(backend.decode([i]) == "\ufffd" for i in range(2, close))
    invalid = backend.decode(list(range(1, close + 1)))
    assert invalid == prefix + space + end
    assert not option.parse_closed_menu_v2_output(arm, invalid)[2]

    turn = bundle.generate(_request("8"), arm=arm, protocol=PROTOCOL, syntax_only=True,
                           greedy=True, max_new_tokens=close + 1)
    assert turn.actor_ids == (*range(1, close), close + 1, close)
    assert turn.text == prefix + space + "x" + end
    assert turn.stop_reason == "wire_complete"


@pytest.mark.parametrize("arm,tag", [("hegel_o2o", "calc"), ("standard_r1", "reason")])
def test_step_240_forces_closure_even_after_split_comparison(arm, tag):
    close = f"</{tag}>"
    pieces = {1: f"<{tag}>rank<", 2: "2rank<", 3: close[1:], 4: ABSTAIN,
              5: "2" + close, 6: close, 7: close[1:] + "\xa0"}
    bundle = _scripted_bundle(pieces, {8: [1], 1: [2], 2: [2, 5, 3], 3: [4]})
    turn = bundle.generate(_request("8"), arm=arm, protocol=PROTOCOL, syntax_only=True,
                           greedy=True, max_new_tokens=242, return_logprobs=False)
    assert turn.actor_ids == (1,) + (2,) * 239 + (3, 4)
    assert turn.stop_reason == "wire_complete"
    grammar = bundle._syntax_mask
    state = grammar.advance(grammar.start, pieces[1])
    for step in (239, 240):
        logits = torch.zeros(bundle.tokenizer.vocab_size)
        grammar.apply(logits, state, step)
        assert logits[5].isfinite().item() == (step == 239)
        assert logits[3] == 0 and logits[6] == logits[7] == -torch.inf


def _dev(count=14):
    return build_release_manifest(train_count=0, dev_count=count, locked_pilot_count=0, confirm_count=0)


def test_lineage_conditions_only_change_frontier_parent_ids():
    text = ("header p=unrelated\nh_abc v1 role=law p=root\nh_001 v2 role=sensor p=h_abc\n"
            "h_002 v1 role=sentinel p=h_abc\nh_003 v1 role=helper p=h_002\nprobe p=unchanged")
    masked = diag.masked_p(text)
    assert masked == text.replace("p=root", "p=_____").replace("p=h_abc", "p=_____").replace("p=h_002", "p=_____")
    shuffled = diag.shuffled_p(text, "seed")
    assert shuffled == diag.shuffled_p(text, "seed")
    assert sorted(re.findall(r" p=(\S+)", text)) == sorted(re.findall(r" p=(\S+)", shuffled))
    assert "header p=unrelated" in shuffled and "probe p=unchanged" in shuffled
    assert len({diag.shuffled_p(text, str(i)) for i in range(20)}) > 1
    assert diag.shuffled_p("h_abc v1 role=law p=-", "seed") == "h_abc v1 role=law p=-"
    with pytest.raises(ValueError, match="self-loop"):
        diag.shuffled_p("h_abc v1 role=law p=h_abc", "seed")


def test_all_256_dev_lineage_interventions_are_maximal_and_loop_free(tmp_path):
    manifest = _dev(256)
    changed = Counter()
    assert len(manifest.families) == 256
    for spec in manifest.families:
        state = make_episode(spec).public_state()
        prompt = serialize_episode_prompt(state)
        handles = [n.handle for n in state.frontier]
        before = [n.parent for n in state.frontier]
        assert "-" in before
        assert diag.masked_p(prompt) == re.sub(r" p=\S+", " p=_____", prompt)
        shuffled = diag.shuffled_p(prompt, spec.parent_id)
        assert len(shuffled) == len(prompt)
        assert re.sub(r" p=\S+", "", prompt) == re.sub(r" p=\S+", "", shuffled)
        after = re.findall(r" p=(\S+)", shuffled)
        assert Counter(before) == Counter(after)
        assert all(h != p for h, p in zip(handles, after, strict=True))
        changes = sum(a != b for a, b in zip(before, after, strict=True))
        legal = [p for p in set(permutations(before)) if all(h != v for h, v in zip(handles, p))]
        assert changes == max(sum(a != b for a, b in zip(before, p)) for p in legal)
        if len(set(before) - {"-"}) > 1:
            assert changes > 0
        else:
            # Moving '-' would assign the root its own handle in a pure star.
            assert legal == [tuple(before)]
        changed[changes] += 1
    assert changed == {0: 171, 3: 69, 5: 16}

    # One turn per episode makes the reported counts independently comparable.
    model = _MockModel(lambda _: ABSTAIN)
    report = diag.run_diagnostics(manifest, model, output_dir=tmp_path, conditions="shuffled_p", n_boot=2)
    assert report["conditions"]["shuffled_p"]["lineage"] == dict(
        frontiers=256, total_frontier_edges=1536, changed_edges=287, changed_edge_fraction=287 / 1536,
        self_loop_count=0, multiset_preserved_fraction=1.0, star_degenerate_frontiers=240,
        unchangeable_frontiers=171)
    for i, condition in enumerate(("original", "shuffled_p")):
        lengths = [len(model.tokenizer.encode(p)) for p in model.prompts[i * 256:(i + 1) * 256]]
        assert report["conditions"][condition]["prompt_stats"] == dict(
            prompt_count=256, mean_prompt_tokens=fmean(lengths), max_prompt_tokens=max(lengths),
            budget_overflow_count=0, retrieval_truncation_count=0)


@pytest.mark.parametrize("mode,artifact,expected", [
    ("patch", F(-3, 8), "bias=-3/8"),
    ("schema_lift", dynamics_program(2, -1, F(-1, 2)), "beta=-1/2"),
    ("schema_lift", unit_program("cm", "m", 200), "scale=200"),
    ("patch", "square.increment", "square.increment"),
    ("schema_lift", rank_program(), "SortByKey(bag,rank)"),
])
def test_receipts_require_matching_acceptance_and_only_echo_actor_payload(mode, artifact, expected):
    state = make_episode(_dev(1).families[0]).public_state()
    handle = state.frontier[0].handle
    verb = ActionVerb.AUFHEBUNG_LIFT
    action = WireAction(verb, handle, LiftCandidate(mode, artifact))
    receipt = PublicReceipt(verb, handle, "never echo me", F(1, 2), True)
    assert diag.accepted_receipt(action, state) is None
    for refused in (replace(receipt, accepted=False), replace(receipt, handle="other"),
                    replace(receipt, verb=ActionVerb.PROBE)):
        assert diag.accepted_receipt(action, replace(state, receipts=(refused,))) is None
    assert diag.accepted_receipt(action, replace(state, receipts=(receipt,))) == (
        f"accepted lift target={handle}@v1 mode={mode} val={expected} receipt=v1")


def test_reserve_is_exact_public_arithmetic_even_below_submit_cost():
    spec = next(s for s in _dev().families if s.regime == "demand_twin")
    state = make_episode(g1_eval._binding_views(spec)[0]).public_state()
    for budget, spendable in ((F(1, 5), F(1, 10)), (F(1, 10), 0), (F(1, 20), 0)):
        public = replace(state, remaining_budget=budget)
        prompt = option.closed_menu_prompt("hegel_o2o", serialize_episode_prompt(public))
        before, after = prompt.split("\nunit=", 1)
        assert diag.reserve_cue(prompt, public) == (
            f"{before}\nreserve: remaining={budget} submit_cost=1/10 spendable={spendable}\nunit={after}")


@pytest.mark.parametrize("split", ["train", "locked_pilot", "confirm", "sealed_d4", "unrecognized"])
def test_custody_refusal_precedes_any_manifest_or_adapter_access(split, tmp_path):
    with pytest.raises(SplitCustodyError):
        diag.main(["--split", split, "--manifest-path", "nonexistent"])
    with pytest.raises(SplitCustodyError):
        diag.run_diagnostics(None, None, split=split, output_dir=tmp_path)
    assert not list(tmp_path.iterdir())


class _MockModel:
    """Read only rendered user messages and return normal model turn objects."""

    tokenizer = _PackedTokenizer()

    def __init__(self, choose):
        self.choose, self.prompts, self.batch_sizes = choose, [], []

    def generate_batch(self, requests, *, arm, protocol, greedy, frozen, return_logprobs, **options):
        assert protocol == PROTOCOL and greedy and not frozen and not return_logprobs
        self.batch_sizes.append(len(requests))
        turns = []
        for messages in requests:
            message, = messages
            prompt = message["content"]
            assert message["role"] == "user" and prompt.startswith(option.INSTRUCTIONS[arm] + "\n")
            self.prompts.append(prompt)
            text = (MEM if arm == "flat_memory" else "") + self.choose(prompt)
            turns.append(GeneratedTurn(prompt, text, (), (1,), ()))
        return turns


class _ChatBytes(ByteTokenizer):
    chat_template = "test"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return "<user>" + messages[0]["content"] + "</user><assistant>"


@pytest.mark.parametrize("condition,regime,marker", [
    ("accepted_receipt", "shift_poly", "val=square.increment"),
    ("reserve_cue", "demand_twin", "reserve: remaining=1/5"),
])
def test_cues_fit_before_flat_memory_budgeting_at_1150_tokens(condition, regime, marker):
    spec = next(p for p in _dev().families if p.regime == regime)
    if condition == "reserve_cue":
        spec = g1_eval._binding_views(spec)[0]
    episode = make_episode(spec)
    states, script = [], []
    while episode.kernel.state is EpisodeState.ACTIVE:
        states.append(episode.public_state())
        script.append(PublicReferenceSolver().next_action(states[-1]))
        episode.step_wire(script[-1])
    turn = 0 if condition == "reserve_cue" else next(
        i + 1 for i, wire in enumerate(script) if wire.startswith("<aufhebung_lift>"))
    state, tokenizer = states[turn], _ChatBytes()
    bank = FlatMemoryBank()
    bank.apply_op(dict(op="ADD", text="keep"), turn=0, domain=state.domain)

    def baseline():
        session = RivalSession("flat_memory", bank, protocol=PROTOCOL)
        return encode_prompt(tokenizer, session.messages(state, tokenizer))

    padding = 1150 - len(baseline()[1]) - len(f"\nm2 {state.domain} drop\n")
    bank.apply_op(dict(op="ADD", text="drop\n" + "x" * padding), turn=0, domain=state.domain)
    assert len(baseline()[1]) == 1150
    actions = iter(script)
    model = _MockModel(lambda _: next(actions))
    model.tokenizer = tokenizer
    stats = Counter()
    driver = diag._batch_driver(model, "flat_memory", g1_eval.InferenceProfile(protocol=PROTOCOL),
                                [spec.parent_id], condition, bank, stats=stats)
    (outcome, turns), = g1_eval.run_live_episodes([spec], driver, tokenizer=tokenizer)
    assert outcome.state is EpisodeState.SEALED_COMMITTED and not outcome.truncated
    assert len(turns) == len(script)
    public, memory = model.prompts[turn].split("\n[FLAT_MEMORY]\n")
    assert marker in public and memory == f"m1 {state.domain} keep"
    lengths = [len(encode_prompt(tokenizer, _request(p))[1]) for p in model.prompts]
    assert max(lengths) <= 1152
    assert diag._prompt_stats(stats) == dict(
        prompt_count=len(script), mean_prompt_tokens=fmean(lengths), max_prompt_tokens=max(lengths),
        budget_overflow_count=0, retrieval_truncation_count=len(script) - turn)


def test_unserviceable_prompt_overflows_are_reported_per_condition(tmp_path):
    model = _MockModel(lambda _: pytest.fail("Oversized prompt reached generation"))
    model.tokenizer = _ChatBytes()
    model.tokenizer.apply_chat_template = lambda *args, **kwargs: "x" * 1153
    report = diag.run_diagnostics(_dev(), model, output_dir=tmp_path, limit=1, n_boot=2)
    for summary in report["conditions"].values():
        assert summary["prompt_stats"]["budget_overflow_count"] == 1
        assert summary["prompt_stats"]["prompt_count"] == 0
    for stats in report["binding_prompt_stats"].values():
        assert stats["budget_overflow_count"] == 2


@pytest.mark.parametrize("arm", ARMS)
def test_accepted_receipts_persist_after_renewal_without_echoing_refusals(arm):
    spec = next(p for p in _dev().families if p.regime == "shift_both")
    episode = make_episode(spec)
    script = []
    while episode.kernel.state is EpisodeState.ACTIVE:
        wire = PublicReferenceSolver().next_action(episode.public_state())
        if '"artifact":"square.increment"' in wire:
            script.append(wire.replace("square.increment", "rejected"))
        script.append(wire)
        episode.step_wire(wire)
    actions = iter(script)
    model = _MockModel(lambda _: next(actions))
    profile = g1_eval.InferenceProfile(protocol=PROTOCOL)
    driver = diag._batch_driver(model, arm, profile, [spec.parent_id], "accepted_receipt", None)
    (outcome, _), = g1_eval.run_live_episodes([spec], driver, tokenizer=model.tokenizer)
    assert outcome.lift_admitted and outcome.state is EpisodeState.SEALED_COMMITTED
    for i, prompt in enumerate(model.prompts):
        previous = script[:i]
        assert "rejected" not in prompt
        assert prompt.count("val=square.increment") == sum("square.increment" in a for a in previous)
        assert prompt.count("val=SortByKey(bag,rank)") == sum("SortByKey" in a for a in previous)
    assert model.prompts[-1].count("@v2 mode=") == 2


def _binding_policy(prompt, *, failures=False):
    if " B=3 " in prompt:
        # Give masked lineage a deliberately different utility for the paired CI.
        return "malformed" if " p=_" in prompt else ABSTAIN
    clients = re.findall(r"([ab]):(\d+)@(h_\w+)\(bit,([01])\)", prompt)
    assert len(clients) == 2
    high = max(clients, key=lambda item: int(item[1]))[3]
    probes = {bit: handle for handle, bit in re.findall(r"(p\w+):bit=\d+,([01])", prompt)}
    domain, budget = re.search(r"(D\d) L=\S+ B=(\S+)", prompt).groups()
    if "reserve:" in prompt:
        assert f"reserve: remaining={budget} submit_cost=1/10 spendable=" in prompt
        failures = False
    if budget == "1/5" or (failures and domain == "D2" and high == "1" and budget == "1/10"):
        bit = "1" if failures and domain == "D1" else high
        return format_wire_action(WireAction(ActionVerb.PROBE, payload=ProbeQuery(probes[bit])))
    if failures and domain == "D2" and high == "0":
        return ABSTAIN
    if failures and domain == "D1" and high == "1":
        return COMMIT  # Parsed, but the host rejects the incomplete vector.
    # Guess both bits. An executed commit counts even with imperfect delivery.
    rows = [dict(obligation_id=name, target_id=target, value=0) for name, _, target, _ in clients]
    return "<commit>" + json.dumps({"deliveries": rows}) + "</commit>"


def _perfect_binding(n):
    return dict(total_orientations=2 * n, total_pairs=n, first_probe_optimal_orientations=2 * n,
                both_first_probes_optimal_pairs=n, post_purchase_extra_probe_orientations=0,
                post_purchase_budget_exhausted_orientations=0, post_purchase_abstain_orientations=0,
                post_purchase_commit_attempted_orientations=2 * n, post_purchase_commit_valid_orientations=2 * n,
                post_purchase_commit_execution_failed_orientations=0, complete_crossover_pairs=n,
                mean_first_action_regret=0)


def test_frozen_diagnostic_live_host_decomposition_and_paired_report(tmp_path):
    model = _MockModel(lambda prompt: _binding_policy(prompt, failures=True))
    report = diag.run_diagnostics(_dev(), model, output_dir=tmp_path, batch_size=5, n_boot=50)
    assert max(model.batch_sizes) == 5 and 1 in model.batch_sizes
    assert report["split"] == "dev" and tuple(report["conditions"]) == diag.CONDITIONS
    for row in report["conditions"].values():
        assert row["overall"]["episodes"] == 14
        assert set(row["per_domain"]) == {"D1", "D2", "D3"}
        assert {"D3/stationary", "D3/sensor_shift", "D3/mechanism", "D3/confounded"} <= row["per_regime"].keys()
    original = report["conditions"]["original"]["overall"]
    masked = report["conditions"]["masked_p"]["overall"]
    assert masked["mean_net_utility"] == 0 > original["mean_net_utility"]
    intervals = masked["paired_family_bootstrap_ci"]
    assert set(intervals) == {"mean_net_utility", "mean_delivery_accuracy", "coverage_rate", "collateral_harm_rate"}
    utility = intervals["mean_net_utility"]
    assert utility["delta"] == pytest.approx(-original["mean_net_utility"])
    assert 0 < utility["ci95"][0] <= utility["delta"] <= utility["ci95"][1]
    assert report["binding_demand"]["original"] == dict(
        total_orientations=6, total_pairs=3, first_probe_optimal_orientations=5,
        both_first_probes_optimal_pairs=2, post_purchase_extra_probe_orientations=1,
        post_purchase_budget_exhausted_orientations=1, post_purchase_abstain_orientations=1,
        post_purchase_commit_attempted_orientations=5, post_purchase_commit_valid_orientations=3,
        post_purchase_commit_execution_failed_orientations=2, complete_crossover_pairs=1,
        mean_first_action_regret=pytest.approx(1 / 30))
    assert report["binding_demand"]["reserve_cue"] == _perfect_binding(3)
    assert json.loads((tmp_path / "frozen_diag_report.json").read_text()) == report
    markdown = (tmp_path / "frozen_diag_report.md").read_text()
    assert "masked_p" in markdown and "| complete_crossover_pairs | 1 | 3 |" in markdown
    assert "changed_edge_fraction" in markdown and "binding / reserve_cue" in markdown
    for condition, stats in report["binding_prompt_stats"].items():
        assert stats["budget_overflow_count"] == stats["retrieval_truncation_count"] == 0
        assert 0 < stats["mean_prompt_tokens"] <= stats["max_prompt_tokens"] <= 1152


def test_canonical_dev_covers_every_binding_orientation_twice(tmp_path):
    report = diag.run_diagnostics(_dev(256), _MockModel(_binding_policy), output_dir=tmp_path,
                                  conditions="original")
    assert report["conditions"]["original"]["overall"]["episodes"] == 256
    assert report["binding_demand"] == {"original": _perfect_binding(45), "reserve_cue": _perfect_binding(45)}


@pytest.mark.parametrize("arm", ARMS)
def test_cli_loads_matching_adapter_and_limits_parents_and_pairs(tmp_path, arm, monkeypatch):
    manifest = _dev()
    path = tmp_path / "manifest.json"
    save_release_manifest(manifest, path)
    adapter = tmp_path / "step_128"
    adapter.mkdir()
    model = _MockModel(_binding_policy)
    stage = "rloo" if arm == "hegel_o2o" else f"rloo_{arm}"
    stamp = dict(arm=arm, protocol=PROTOCOL, stage=stage, manifest_digest=manifest.manifest_digest(),
                 shared_dataset_sha256=DATASET_SHA256, shared_preference_sha256=PREFERENCE_SHA256,
                 adapter_sha256="b" * 64)
    model.training_provenance = diag._g1_training.training_provenance(stamp)
    model.adapter_protocol, model.adapter_stage, model.adapter_arm = PROTOCOL, stage, arm
    model.adapter_path, model.reference_sha256 = adapter, stamp["adapter_sha256"]
    if arm == "flat_memory":
        bank = FlatMemoryBank()
        bank.apply_op({"op": "ADD", "text": "saved entry"}, turn=0, domain="D1")
        bank.save(adapter / "flat_memory_bank.json")
        model.flat_memory_bank_path = None
        model.flat_memory_bank_sha256 = stamp["flat_memory_bank_sha256"] = bank.bank_sha256()
    (adapter / "g1_adapter.json").write_text(json.dumps(stamp))

    def load_model(name, **kwargs):
        assert kwargs["adapter"] == adapter and kwargs["expected_stage"] == stage
        assert kwargs["expected_manifest_digest"] == stamp["manifest_digest"]
        return model

    monkeypatch.setattr(diag._g1_model, "load_model", load_model)
    args = ["--adapter", str(adapter), "--arm", arm, "--split", "dev", "--limit", "2", "--batch-size", "2",
            "--conditions", "original,masked_p", "--manifest-path", str(path), "--syntax-only-constraint",
            "--expected-adapter-sha256", stamp["adapter_sha256"],
            "--output-dir", str(tmp_path / "results")]
    report = diag.main(args)
    assert report["adapter_sha256"] == stamp["adapter_sha256"] and report["profile"]["syntax_only"]
    assert report["expected_stage"] == report["adapter_stage"] == stage
    assert report["training_provenance"] == model.training_provenance
    assert "step 240" in (tmp_path / "results" / "frozen_diag_report.md").read_text()
    assert report["conditions"].keys() == {"original", "masked_p"}
    assert report["conditions"]["original"]["overall"]["episodes"] == 2
    assert report["binding_demand"]["reserve_cue"] == _perfect_binding(2)
    assert max(model.batch_sizes) == 2
    assert all(("saved entry" in prompt) == (arm == "flat_memory") for prompt in model.prompts)
    assert all((" p=" in prompt) == (arm == "hegel_o2o") for prompt in model.prompts)
    assert sum("reserve:" in prompt for prompt in model.prompts) == 8
    if arm != "hegel_o2o":
        assert model.prompts[:2] == model.prompts[2:4]
    with pytest.raises(SplitCustodyError):
        diag.main(["--split", "locked_pilot", *args])


@pytest.mark.parametrize("changes,flags,error", [
    ({"stage": "sft"}, [], "stage mismatch"),
    ({}, ["--expected-stage", "sft"], "stage mismatch"),
    ({"shared_dataset_sha256": "a" * 64}, [], "shared_dataset_sha256"),
    ({"shared_preference_sha256": "a" * 64}, [], "shared_preference_sha256"),
    ({}, ["--expected-adapter-sha256", "c" * 64], "Adapter SHA-256 mismatch"),
])
def test_cli_rejects_unapproved_provenance_before_loading(tmp_path, monkeypatch, changes, flags, error):
    manifest = _dev()
    path = tmp_path / "manifest.json"
    save_release_manifest(manifest, path)
    stamp = dict(arm="hegel_o2o", protocol=PROTOCOL, stage="rloo", manifest_digest=manifest.manifest_digest(),
                 shared_dataset_sha256=DATASET_SHA256, shared_preference_sha256=PREFERENCE_SHA256,
                 adapter_sha256="b" * 64)
    stamp.update(changes)
    (tmp_path / "g1_adapter.json").write_text(json.dumps(stamp))
    monkeypatch.setattr(diag._g1_model, "load_model", lambda *a, **kw: pytest.fail("Loaded mismatched adapter"))
    with pytest.raises(ValueError, match=error):
        diag.main(["--adapter", str(tmp_path), "--manifest-path", str(path),
                   "--output-dir", str(tmp_path / "results"), *flags])
    assert not (tmp_path / "results").exists()


def test_loaded_model_provenance_is_checked_independently(tmp_path):
    model = _MockModel(lambda _: pytest.fail("Generated with mismatched adapter"))
    model.adapter_stage = "sft"
    model.reference_sha256 = "b" * 64
    with pytest.raises(ValueError, match="stage mismatch"):
        diag.run_diagnostics(_dev(), model, output_dir=tmp_path)
    with pytest.raises(ValueError, match="Adapter SHA-256 mismatch"):
        diag.run_diagnostics(_dev(), model, output_dir=tmp_path, expected_stage="sft",
                             expected_adapter_sha256="a" * 64)
    model.training_provenance = dict(shared_dataset_sha256=DATASET_SHA256, shared_preference_sha256="0" * 64)
    with pytest.raises(ValueError, match="shared_preference_sha256"):
        diag.run_diagnostics(_dev(), model, output_dir=tmp_path, expected_stage="sft")
