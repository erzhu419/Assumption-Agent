"""CPU parity checks for G1 batching, cached decoding and replay."""

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import _g1_model, _g1_training as training, g1_eval, train_rloo, train_sft
from hegel_o2o._g1_model import GeneratedTurn, ModelBundle
from hegel_o2o._g1_objective import trajectory_backward
from hegel_o2o._g1_rivals import FlatMemoryBank
from hegel_o2o.g1_data import build_release_manifest, save_release_manifest, training_families


class _Pieces:
    eos_token_id = 0
    pad_token_id = 30

    def __init__(self, pieces=None):
        self.pieces = pieces or ["", "<abstain>{}</abstain>", "text", "more", "<abstain>",
                                 "<abstain>{", "}</abstain>", "x"] + [""] * 24
        self.vocab_size = len(self.pieces)
        self.decodes = []

    def encode(self, text, *, add_special_tokens):
        return list(map(int, text.split()))

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        self.decodes.append(tuple(ids))
        return "".join(self.pieces[i] for i in ids)


class _Cache:
    """Track real input tokens so stale cache rows cannot silently pass."""

    def __init__(self, history):
        self.history = history

    def batch_select_indices(self, indices):
        self.history = self.history.index_select(0, indices)


class _CausalLM(torch.nn.Module):
    """Position-sensitive, deterministic transition logits with variable stopping times."""

    def __init__(self):
        super().__init__()
        self.lora = torch.nn.ModuleDict({k: torch.nn.Embedding(32, 32) for k in ("default", "reference")})
        with torch.no_grad():
            weights = self.lora.default.weight
            weights.zero_()
            for src, choices in {8: [1], 9: [2, 3], 10: [5], 11: [7], 2: [0], 3: [31],
                                 5: [6], 7: [7]}.items():
                weights[src, choices] = 18.
        self.calls = []
        self.active = "default"

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=torch.nn.Identity,
                               generation_config=SimpleNamespace(eos_token_id=[0, 31]))

    def set_adapter(self, name):
        self.active = name
        for adapter, layer in self.lora.items():
            layer.requires_grad_(adapter == name)

    def forward(self, input_ids, *, use_cache, return_dict, past_key_values=None,
                attention_mask=None, position_ids=None):
        self.calls.append(tuple(input_ids.shape))
        history = input_ids
        if past_key_values is not None:
            history = torch.cat((past_key_values.history, input_ids), dim=1)
        mask = history.ne(30)
        positions = (mask.long().cumsum(-1) - 1).masked_fill(~mask, 0)[:, -input_ids.shape[1]:]
        if attention_mask is not None:
            assert torch.equal(mask.long(), attention_mask)
            assert torch.equal(positions, position_ids)
        else:
            assert input_ids.shape[0] == 1 and mask.all()
        if self.active == "reference":
            assert not torch.is_grad_enabled() and not self.lora.reference.weight.requires_grad
        states = self.lora[self.active](input_ids) + positions.unsqueeze(-1) * torch.linspace(0, .03, 32)
        return SimpleNamespace(last_hidden_state=states, past_key_values=_Cache(history) if use_cache else None)


def _bundle():
    model = _CausalLM()
    return ModelBundle(model, {"lora.default.weight": model.lora.default.weight},
                       _Pieces(), {}, torch.float32)


def _request(text):
    return [dict(role="user", content=text)]


def _scripted_bundle(pieces, choices):
    """Rank the next pieces from highest to lowest logit for each previous token."""
    bundle = _bundle()
    bundle.tokenizer = _Pieces([pieces.get(i, "") for i in range(32)])
    with torch.no_grad():
        weights = bundle.model.lora.default.weight
        weights.fill_(-100)
        for src, targets in choices.items():
            for rank, token in enumerate(targets):
                weights[src, token] = 80 - 20 * rank
    return bundle


@pytest.mark.parametrize("arm,envelope", [
    ("hegel_o2o", "<calc>1</calc>"),
    ("frozen_hegel_tree", "<calc>1</calc>"),
    ("standard_r1", "<reason>1</reason>"),
    ("base_cot", "<reason>1</reason>"),
    ("flat_memory", '<mem>{"op":"NOOP"}</mem>'),
    ("flat_memory", '<calc>1</calc>\n<mem>{"op":"NOOP"}</mem>'),
])
@pytest.mark.parametrize("syntax_only", [False, True])
def test_newline_stops_at_first_complete_wire_in_single_and_batch(arm, envelope, syntax_only):
    wire = '<probe>{"query":{"name":"p1","arguments":{}}}</probe>'
    bundle = _scripted_bundle({1: envelope, 2: "\n", 3: wire, 4: "late"},
                              {8: [1], 1: [2], 2: [3], 3: [4]})
    options = dict(protocol="closed_menu_v2", arm=arm, syntax_only=syntax_only,
                   greedy=True, max_new_tokens=4, return_logprobs=False)
    requests = [_request("8"), _request("10 8")]
    turns = bundle.generate_batch(requests, **options)
    assert bundle.model.calls == [(2, 2), (2, 1), (2, 1)]
    assert turns == [bundle.generate(req, **options) for req in requests]
    for turn in turns:
        assert turn.text == envelope + "\n" + wire
        assert turn.actor_ids == (1, 2, 3) and turn.stop_reason == "wire_complete"


@pytest.mark.parametrize("arm", ["hegel_o2o", "frozen_hegel_tree", "base_cot", "flat_memory", "standard_r1"])
@pytest.mark.parametrize("greedy", [True, False])
def test_syntax_only_masks_crossing_pieces_and_preserves_free_handles(arm, greedy):
    tag = "reason" if arm in ("base_cot", "standard_r1") else "calc"
    wrong_tag = "<calc>" if tag == "reason" else "<reason>"
    mem = '<mem>{"op":"NOOP"}</mem>\n'
    abstain = "<abstain>{}</abstain>"
    pieces = {
        1: wrong_tag, 2: f"<{tag}>", 3: "37/8", 4: "a<probe>", 5: "</", 6: tag + ">\n",
        7: mem, 10: "<probe", 11: '>{"name":"', 12: '>{"query":{"name":"',
        13: 'unseen\\', 14: '"id-999', 15: '"}}</probe>', 16: '","arg', 17: 'uments":{}}}</probe>',
        18: abstain, 19: mem + abstain, 20: "<assume>", 21: "<mem>",
    }
    # The highest logits favor illegal wrappers, nested tags, wrong keys, and
    # skipping arguments. The freely chosen identifier includes an escaped quote.
    bundle = _scripted_bundle(pieces, {
        8: [1, 2], 9: [20, 18, 19], 2: [4, 3], 3: [4, 5], 5: [4, 6], 6: [2, 10, 7],
        7: [21, 10], 10: [11, 12], 12: [13], 13: [14], 14: [15, 16], 16: [11, 17],
    })
    requests = [_request("9"), _request("23 8"), _request("8")]
    opts = dict(arm=arm, protocol="closed_menu_v2", syntax_only=True, greedy=greedy, max_new_tokens=16)

    def streams():
        return [torch.Generator().manual_seed(i) for i in range(3)]

    results = bundle.generate_batch(requests, generators=streams(), **opts)
    assert results == [bundle.generate(req, generator=rng, **opts)
                       for req, rng in zip(requests, streams(), strict=True)]
    prefix = mem if arm == "flat_memory" else ""
    assert results[0].text == prefix + abstain
    expected = (f"<{tag}>37/8</{tag}>\n" + prefix
                + '<probe>{"query":{"name":"unseen\\"id-999","arguments":{}}}</probe>')
    assert results[1].text == results[2].text == expected
    assert all(turn.stop_reason == "wire_complete" for turn in results)


@pytest.mark.parametrize("verb,prefix,body,tail", [
    ("route_tree", '{"target_id":"', 'not-on-any-menu"', "}</route_tree>"),
    ("refute", '{"target_id":"', 'node7","witness":{"unknown":"}","version":91}}', "</refute>"),
    ("aufhebung_lift", '{"artifact":', '-999,"mode":"patch","target_id":"node9"}', "</aufhebung_lift>"),
    ("aufhebung_lift", '{"target_id":"', 'node1","mode":"patch","artifact":0}', "</aufhebung_lift>"),
    ("commit", '{"deliveries":[', '{"obligation_id":"x","target_id":"n","value":-37}]}', "</commit>"),
])
def test_syntax_only_forces_wire_keys_and_closures_without_selecting_values(verb, prefix, body, tail):
    pieces = {1: f"<{verb}>", 2: '{"wrong":', 3: prefix, 4: body, 5: "</probe>", 6: tail}
    bundle = _scripted_bundle(pieces, {8: [1], 1: [2, 3], 3: [4], 4: [5, 6]})
    opts = dict(arm="frozen_hegel_tree", protocol="closed_menu_v2", syntax_only=True,
                greedy=True, max_new_tokens=6, return_logprobs=False)
    turn = bundle.generate(_request("8"), **opts)
    assert turn.text == f"<{verb}>" + prefix + body + tail
    assert turn.stop_reason == "wire_complete"
    assert bundle.generate_batch([_request("8")] * 2, **opts) == [turn, turn]


@pytest.mark.parametrize("arm,tag", [("hegel_o2o", "calc"), ("standard_r1", "reason")])
def test_syntax_only_closes_long_envelopes_at_240_tokens(arm, tag):
    bundle = _scripted_bundle({1: f"<{tag}>", 2: "x", 3: f"</{tag}>", 4: "<abstain>{}</abstain>"},
                              {8: [1], 1: [2], 2: [2, 3], 3: [4]})
    opts = dict(arm=arm, protocol="closed_menu_v2", greedy=True, max_new_tokens=245, return_logprobs=False)
    turn = bundle.generate(_request("8"), syntax_only=True, **opts)
    assert turn.actor_ids == (1,) + (2,) * 239 + (3, 4) and turn.stop_reason == "wire_complete"
    assert bundle.generate(_request("8"), **opts).stop_reason == "max_new_tokens"


def test_syntax_only_preserves_invalid_bodies_and_excludes_padding_logits():
    # The vocabulary is smaller than the output projection, as on Qwen3-4B.
    pieces = {1: '<mem>{"op":"ADD","text":"literal </mem>', 2: ' text"}</mem><commit>',
              3: '{"deliveries":[', 4: ']}</commit>'}
    bundle = _scripted_bundle(pieces, {8: [1], 1: [29, 2], 2: [3], 3: [29, 4], 4: [0]})
    bundle.tokenizer.vocab_size = 16
    turn = bundle.generate(_request("8"), protocol="closed_menu_v2", arm="flat_memory",
                           syntax_only=True, greedy=True, max_new_tokens=7)
    assert turn.text == "".join(pieces.values())
    assert turn.actor_ids == (1, 2, 3, 4, 0) and turn.stop_reason == "eos"
    assert not _g1_model._wire_complete(turn.text, protocol="closed_menu_v2", arm="flat_memory")


def test_raw_decoding_never_builds_or_applies_a_syntax_mask(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Raw decoding must skip the syntax grammar")

    monkeypatch.setattr(_g1_model, "_SyntaxMask", forbidden)
    bundle = _scripted_bundle({1: "prose", 2: "<abstain>{}</abstain>"}, {8: [1, 2], 1: [0]})
    for protocol in ("legacy", "closed_menu_v2"):
        opts = dict(arm="hegel_o2o", protocol=protocol, greedy=True)
        turn = bundle.generate(_request("8"), **opts)
        assert turn.text == "prose" and turn.stop_reason == "eos"
        assert bundle.generate_batch([_request("8")] * 2, syntax_only=False, **opts) == [turn, turn]


@pytest.mark.parametrize("arm,raw", [
    ("hegel_o2o", "<calc>rank<2</calc><abstain>{}</abstain> trailing"),
    ("hegel_o2o", "<calc>1<calc>2</calc></calc><abstain>{}</abstain>"),
    ("hegel_o2o", '<probe>{"query":{"name":"p001"}}</probe>more'),
    ("hegel_o2o", '<assume>{"claim":"a </commit> here","target_id":"h_1"}</assume>'),
    ("hegel_o2o", "<abstain>{}</abstain"),
    ("flat_memory", '<calc>2</calc><mem>{"op":"NOOP"}</mem><abstain>{}</abstain>next'),
    ("flat_memory", "<mem>{bad}</mem><abstain>{}</abstain>"),
    ("flat_memory", "<mem>{bad}<abstain>{}</abstain>"),
    ("standard_r1", "<reason>a > b</reason><abstain>{}</abstain>more"),
    ("standard_r1", "<reason>incomplete"),
    ("standard_r1", "<reason></reason><abstain>{}</abstain>"),
])
def test_closing_trigger_matches_decode_every_token(monkeypatch, arm, raw):
    bundle = _bundle()
    # Multi-character tokens include merged delimiters and internal greater-than signs.
    chunks = re.findall(r".{1,3}", raw)
    tokenizer = bundle.tokenizer = _Pieces([""] + chunks)
    options = dict(arm=arm, protocol="closed_menu_v2")
    stop, reason = len(chunks), "max_new_tokens"
    for step in range(1, len(chunks) + 1):
        if _g1_model._wire_complete("".join(chunks[:step]), **options):
            stop, reason = step, "wire_complete"
            break

    for attempt in range(2):
        tokenizer.decodes.clear()
        tokens = iter(range(1, len(chunks) + 1))
        monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[next(tokens)]]))
        result = bundle.generate(_request("8"), max_new_tokens=len(chunks), **options)
        assert result.actor_ids == tuple(range(1, stop + 1))
        assert result.text == "".join(chunks[:stop]) and result.stop_reason == reason
        if attempt:  # The vocabulary was indexed once on the first call.
            assert tokenizer.decodes == [tuple(range(1, i + 1)) for i, chunk in enumerate(chunks, 1)
                                         if i <= stop and (">" in chunk or i == len(chunks))]


def test_closing_trigger_handles_bytelevel_whitespace_after_row_eviction():
    tokenizers = pytest.importorskip("tokenizers")
    wire = "<abstain>{}</abstain>"
    # ByteLevel pieces 5 and 6 split the UTF-8 bytes C2 A0 of a nonbreaking space.
    pieces = ["eos", wire, "x", "y", "z", wire + "\u00c2", "\u0142", "\u0120"]
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(dict(zip(pieces, range(8))), []))
    backend.decoder = tokenizers.decoders.ByteLevel()
    bundle = _bundle()
    tokenizer = bundle.tokenizer = _Pieces(pieces)
    tokenizer.backend_tokenizer = backend
    tokenizer.get_vocab = backend.get_vocab

    def decode(ids, **kwargs):
        tokenizer.decodes.append(tuple(ids))
        return backend.decode(ids, **kwargs)

    tokenizer.decode = decode
    for _ in range(2):
        tokenizer.decodes.clear()
        first, second, third = bundle.generate_batch(
            [_request("8"), _request("10"), _request("11")], greedy=True, max_new_tokens=3)
        assert first.actor_ids == (1,) and first.stop_reason == "wire_complete"
        assert second.actor_ids == (5, 6) and second.stop_reason == "wire_complete"
        assert second.text == wire + "\xa0"
        assert third.actor_ids == (7, 7, 7) and third.stop_reason == "max_new_tokens"
    # Whitespace on the third row never follows '>', even as other rows finish.
    assert tokenizer.decodes == [(1,), (5,), (5, 6), (7, 7, 7)]


def test_closing_trigger_falls_back_for_contextual_decoder():
    tokenizers = pytest.importorskip("tokenizers")
    wire = "<abstain>{}</abstain>"
    pieces = ["eos", wire, "x", "y", "z", wire + "\\", "n", "bad"]
    backend = tokenizers.Tokenizer(tokenizers.models.BPE(dict(zip(pieces, range(8))), []))
    backend.decoder = tokenizers.decoders.Sequence([
        tokenizers.decoders.ByteLevel(), tokenizers.decoders.Replace("\\n", "\n")])
    bundle = _bundle()
    bundle.tokenizer = _Pieces(pieces)
    bundle.tokenizer.backend_tokenizer = backend
    bundle.tokenizer.decode = backend.decode
    turn = bundle.generate(_request("10"), greedy=True, max_new_tokens=3)
    assert turn.actor_ids == (5, 6) and turn.stop_reason == "wire_complete"
    assert turn.text == wire + "\n"


def test_closing_trigger_rechecks_whitespace_after_angle():
    bundle = _bundle()
    tokenizer = bundle.tokenizer
    tokenizer.pieces[6] = " \n"
    bundle.generate(_request("10"), greedy=True, max_new_tokens=3)
    assert (5, 6) in tokenizer.decodes


@pytest.mark.parametrize("failure", ["incomplete", "unreadable", "unindexed"])
def test_closing_trigger_falls_back_for_uncertain_vocabulary(failure):
    bundle = _bundle()
    tokenizer = bundle.tokenizer
    if failure == "incomplete":
        tokenizer.get_vocab = lambda: {"eos": 0}
    elif failure == "unreadable":
        def get_vocab():
            raise RuntimeError("Vocabulary inspection unavailable")

        tokenizer.get_vocab = get_vocab
    else:
        tokenizer.vocab_size = 1  # An added token outside the base vocabulary.
    turn = bundle.generate(_request("8"), greedy=True, max_new_tokens=3)
    assert turn.actor_ids == (1,) and turn.stop_reason == "wire_complete"


@pytest.mark.parametrize("active", ["reference", "default"])
def test_frozen_generation_restores_adapters_on_error(monkeypatch, active):
    bundle = _bundle()
    bundle.set_adapter(active)

    @contextmanager
    def disable_adapter():
        try:
            yield
        finally:
            bundle.model.set_adapter("default" if active == "reference" else "reference")

    def fail_decode(*args, **kwargs):
        raise RuntimeError("Injected decode failure")

    def forbidden(*args, **kwargs):
        pytest.fail("Adapter restoration must not enumerate the base parameters")

    bundle.model.disable_adapter = disable_adapter
    monkeypatch.setattr(bundle.model, "named_parameters", forbidden)
    monkeypatch.setattr(bundle, "_decode", fail_decode)
    with pytest.raises(RuntimeError, match="Injected decode failure"):
        bundle.generate(_request("8"), frozen=True)
    bundle.verify_reference()
    assert bundle.model.training and bundle.model.active == active
    assert all(p.requires_grad == (active == "default") for p in bundle.trainable.values())


def test_frozen_generation_restores_real_peft_reference():
    # PEFT 0.17.1 needs Transformers 4.x. Keep that optional stack isolated
    # when the main test environment uses the Transformers 5.x tokenizer API.
    path = os.environ.get("G1_PEFT_PYTHONPATH")
    if path:
        script = "import runpy, sys\nrunpy.run_path(sys.argv[1])['_check_real_peft_reference']()"
        subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve())],
                       env=dict(os.environ, PYTHONPATH=path), cwd=Path(__file__).resolve().parents[2],
                       check=True, timeout=90)
    else:
        pytest.importorskip("peft")
        _check_real_peft_reference()


def _check_real_peft_reference():
    import peft
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=0)
    lora = peft.LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = peft.get_peft_model(Qwen3ForCausalLM(config), lora)
    model.add_adapter("reference", lora)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    bundle = ModelBundle(model, trainable, _Pieces(), {}, torch.float32)
    bundle.set_adapter("reference")
    for batched in (False, True):
        if batched:
            bundle.generate_batch([_request("8"), _request("9")], frozen=True, greedy=True,
                                  max_new_tokens=1)
        else:
            bundle.generate(_request("8"), frozen=True, greedy=True, max_new_tokens=1)
        bundle.verify_reference()
        assert model.training and model.active_adapter == "reference"
        assert all(not p.requires_grad for p in bundle.trainable.values())


@pytest.mark.parametrize("size", [1, 2, 4, 8])
@pytest.mark.parametrize("greedy", [False, True])
def test_generate_batch_matches_sequential_after_eviction(size, greedy):
    bundle = _bundle()
    requests = [_request("12 " * i + str(8 + i % 4)) for i in range(size)]
    options = dict(max_new_tokens=5, greedy=greedy)

    def streams():
        return [torch.Generator().manual_seed(61 + i) for i in range(size)]

    single, batched = streams(), streams()
    expected = [bundle.generate(req, generator=gen, **options)
                for req, gen in zip(requests, single, strict=True)]
    bundle.model.calls.clear()
    turns = bundle.generate_batch(requests, generators=batched, **options)
    assert bundle.model.calls == [(size, size)] + [
        (sum(len(t.actor_ids) > i for t in expected), 1)
        for i in range(1, max(len(t.actor_ids) for t in expected))]
    for i, (a, b) in enumerate(zip(turns, expected, strict=True)):
        assert (a.prompt, a.prefix_ids, a.text, a.actor_ids, a.stop_reason) == (
            b.prompt, b.prefix_ids, b.text, b.actor_ids, b.stop_reason)
        assert a.sampled_logprobs == pytest.approx(b.sampled_logprobs, rel=0, abs=1e-5)
        assert torch.equal(single[i].get_state(), batched[i].get_state())
        assert a.stop_reason == ("wire_complete", "eos", "wire_complete", "max_new_tokens")[i % 4]
        if a.stop_reason == "eos":
            assert a.text in ("text", "more") and a.actor_ids[-1] in (0, 31)
    replayed = bundle.score_batch([(turn.prefix_ids, turn.actor_ids) for turn in turns])
    for turn, scores in zip(turns, replayed, strict=True):
        assert turn.sampled_logprobs == pytest.approx(scores.detach().tolist(), rel=0, abs=1e-5)


def test_greedy_no_scores_skips_all_vocab_reductions(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Greedy evaluation must skip probability normalization")

    for name in ("softmax", "log_softmax"):
        monkeypatch.setattr(torch.Tensor, name, forbidden)
    bundle = _bundle()
    turns = bundle.generate_batch([_request("8"), _request("14 9")], greedy=True, return_logprobs=False)
    assert [t.sampled_logprobs for t in turns] == [(), ()]
    assert bundle.generate(_request("8"), greedy=True, return_logprobs=False) == turns[0]


@pytest.mark.parametrize("size", [1, 2, 4])
def test_score_batch_logprobs_and_gradients(size, monkeypatch):
    bundle = _bundle()
    pairs = [((2, 9), (2, 0)), ((1,), (8, 5, 6)), ((12, 2, 3), (13,)), ((3,), (1, 2) * 33)][:size]
    actor = next(iter(bundle.trainable.values()))
    expected = [bundle.score(*pair) for pair in pairs]
    torch.cat(expected).sum().backward()
    grad = actor.grad.clone()
    bundle.model.zero_grad(set_to_none=True)
    bundle.model.calls.clear()

    def forbidden(*args, **kwargs):
        pytest.fail("Adapter switching must not enumerate the base parameters")

    monkeypatch.setattr(bundle.model, "named_parameters", forbidden)
    refs = bundle.score_batch(pairs, reference=True)
    assert all(not r.requires_grad for r in refs) and actor.requires_grad
    bundle.verify_reference()
    actual = bundle.score_batch(pairs)
    assert len(bundle.model.calls) == 2
    for ref, logps, target in zip(refs, actual, expected, strict=True):
        for value in (ref, logps):
            torch.testing.assert_close(value, target, atol=1e-5, rtol=0)
    torch.cat(actual).sum().backward()
    torch.testing.assert_close(actor.grad, grad, atol=1e-5, rtol=0)


def test_replay_chunks_keep_reverse_suffix_and_empty_turns():
    bundle = _bundle()
    actor = next(iter(bundle.trainable.values()))
    with torch.no_grad():
        actor.add_(torch.linspace(-.3, .3, actor.numel()).view_as(actor))
    turns = [((1,), (2, 3)), ((3,), ()), ((4, 2), (5,)), ((2,), (5, 6, 0))] * 2
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    def replay(size):
        bundle.model.calls.clear()
        bundle.model.zero_grad(set_to_none=True)
        stats = trajectory_backward(bundle, turns, .5, scaler, divisor=4, kl_coef=.3,
                                    replay_micro_batch_size=size)
        return stats, actor.grad.clone()

    expected, grad = replay(1)
    assert len(bundle.model.calls) == 12
    actual, new_grad = replay(4)
    assert len(bundle.model.calls) == 8
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], abs=1e-5, rel=0)
    torch.testing.assert_close(new_grad, grad, atol=1e-5, rtol=0)


@pytest.mark.parametrize("preference_only", [False, True])
def test_design_b_two_batched_forwards_match_original_five(preference_only):
    bundle = _bundle()
    args = train_sft._parse_args(["--design-b-weight", "1.7", "--beta-dpo", "0.4"])
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    pair = train_sft.SFTExample((8, 1), (11, 6, 3), rejected_ids=(3, 4),
                                preference_only=preference_only)
    actor = next(iter(bundle.trainable.values()))
    with torch.no_grad():
        actor.add_(torch.linspace(-.3, .3, actor.numel()).view_as(actor))
        ref_a = bundle.score(pair.prefix_ids, pair.actor_ids, temperature=1., reference=True)
        ref_b = bundle.score(pair.prefix_ids, pair.rejected_ids, temperature=1., reference=True)
        rejected = bundle.score(pair.prefix_ids, pair.rejected_ids, temperature=1.)

    def preference(left, right):
        return .5 * train_sft.design_b_preference_loss(
            left, right, ref_a, ref_b, beta_pref=1.7, beta_dpo=.4)

    chosen = bundle.score(pair.prefix_ids, pair.actor_ids, temperature=1.)
    expected = preference(chosen, rejected)
    if not preference_only:
        expected = expected - chosen.sum() / 7
    expected.backward()
    preference(chosen.detach(), bundle.score(pair.prefix_ids, pair.rejected_ids, temperature=1.)).backward()
    assert len(bundle.model.calls) == 5
    grad = actor.grad.clone()
    bundle.model.calls.clear()
    bundle.model.zero_grad(set_to_none=True)
    actual = train_sft._backward_example(bundle, scaler, pair, args, 1/7, .5)
    assert len(bundle.model.calls) == 2
    torch.testing.assert_close(actual, expected.detach(), rtol=0, atol=1e-5)
    torch.testing.assert_close(actor.grad, grad, rtol=0, atol=1e-5)
    assert all(p.grad is None for p in bundle.reference.values())


def test_sft_sorted_microbatches_keep_token_denominator(monkeypatch):
    bundle = _bundle()
    rows = [train_sft.SFTExample((1,) * size, (2, 3)) for size in (6, 1, 3, 2, 4)]
    rows.append(train_sft.SFTExample((1,), (4,), student=True))
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    param = next(iter(bundle.trainable.values()))
    expected = train_sft._backward_batch(bundle, scaler, rows, train_sft._parse_args([]))
    grad = param.grad.clone()
    bundle.model.zero_grad(set_to_none=True)
    sizes = []
    score = bundle.score_batch

    def record(pairs, **kwargs):
        sizes.append([len(prefix) for prefix, _ in pairs])
        return score(pairs, **kwargs)

    monkeypatch.setattr(bundle, "score_batch", record)
    args = train_sft._parse_args(["--micro-batch-size", "4"])
    actual = train_sft._backward_batch(bundle, scaler, rows, args)
    assert sizes == [[6, 4, 3, 2], [1]]
    assert actual[1] == expected[1] == 10
    assert actual[0] == pytest.approx(expected[0], abs=1e-5)
    torch.testing.assert_close(param.grad, grad, rtol=0, atol=1e-5)


def test_balance_ranks_preserves_every_update_and_spreads_long_and_short_tasks(monkeypatch):
    parents = training_families(build_release_manifest(7, 17, 0, 0))
    monkeypatch.setattr(training, "world_size", lambda: 4)
    for cursor in (0, 8, 16):
        # The last step wraps around the release. Keep exactly its original eight parents.
        balanced, original = [], []
        for rank in range(4):
            monkeypatch.setattr(training, "rank", lambda: rank)
            original.extend(train_rloo._batch(parents, cursor, 2))
            balanced.append(train_rloo._batch(parents, cursor, 2, balance_ranks=True))
        assert Counter(p.parent_id for lane in balanced for p in lane) == Counter(
            p.parent_id for p in original)
        for predicate in (lambda p: p.regime.endswith("_twin"),
                          lambda p: p.domain == "D3" and not p.regime.endswith("_twin")):
            counts = [sum(map(predicate, lane)) for lane in balanced]
            assert max(counts) - min(counts) <= 1


def test_rival_sibling_rng_and_memory_are_independent_of_decode_chunks():
    arm = training.TrainingArm("flat_memory", FlatMemoryBank())
    parents = training_families(build_release_manifest(1, 2, 0, 0))
    calls = []

    def generate_batch(requests, *, generators, return_logprobs, **options):
        assert return_logprobs and not options["greedy"] and not options["frozen"]
        calls.append(len(requests))
        outputs = []
        for request, generator in zip(requests, generators, strict=True):
            prompt = request[0]["content"]
            value = torch.randint(10 ** 6, (), generator=generator).item()
            if "remember_" not in prompt:
                handle = re.search(r"\b(p[0-9a-f]{3})[@:]", prompt)[1]
                raw = ('<calc>0</calc><mem>{"op":"ADD","text":"remember_' + str(value)
                       + '"}</mem><probe>{"query":{"name":"' + handle + '"}}</probe>')
            else:
                raw = '<mem>{"op":"NOOP"}</mem><abstain>{}</abstain>'
            outputs.append(GeneratedTurn(prompt, raw, (1,), (value,), (-1.,)))
        return outputs

    bundle = SimpleNamespace(device=torch.device("cpu"), tokenizer=None, generate_batch=generate_batch)
    with torch.random.fork_rng(devices=[]):
        def sample(size):
            torch.manual_seed(27)
            return train_rloo._sample_groups(
                bundle, parents, decode_batch_size=size, max_turns=2, max_new_tokens=384, arm=arm,
                protocol="closed_menu_v2")

        groups = sample(8)
        assert calls == [8, 8]
        assert sample(4) == groups
    assert not arm.bank.entries
    values = set()
    for group in groups:
        for rollout in group:
            first, second = rollout.turns
            value, = first.actor_ids
            assert second.prompt.count("remember_") == 1 and f"remember_{value}" in second.prompt
            values.add(value)
    assert len(values) == 8


@pytest.mark.parametrize("greedy", [False, True])
def test_batched_dev_traces_include_identical_demand_interventions(tmp_path, greedy):
    manifest = build_release_manifest(0, 0, 12, 0, confirm_count=0)
    profile = g1_eval.InferenceProfile(protocol="closed_menu_v2", greedy=greedy, seed=42)
    batches = []

    def generate(messages, *, generator, return_logprobs, **options):
        assert not return_logprobs and options["greedy"] is greedy
        prompt = messages[0]["content"]
        token = torch.randint(1024, (), generator=generator).item()
        handle = re.search(r"\b(p[0-9a-f]+):bit=", prompt)
        wire = "<abstain>{}</abstain>"
        if handle and "\nprobe " not in prompt:
            wire = '<probe>{"query":{"name":"' + handle[1] + '"}}</probe>'
        return SimpleNamespace(prompt=prompt, text=f"<calc>{token}</calc>" + wire,
                               actor_ids=(token,), stop_reason="wire_complete")

    def generate_batch(requests, *, generators, **options):
        batches.append([g.initial_seed() for g in generators])
        return [generate(m, generator=g, **options)
                for m, g in zip(requests, generators, strict=True)]

    model = SimpleNamespace(tokenizer=None, device="cpu", dtype="test", digests={},
                            generate=generate, generate_batch=generate_batch)
    outputs = []
    for size in (1, 4):
        path = tmp_path / str(size)
        report = g1_eval.evaluate(manifest, "frozen_hegel_tree", output_dir=path, profile=profile,
                                  model=model, eval_batch_size=size)
        assert report["binding_demand_crossover_n"] == 1
        outputs.append([(path / name).read_bytes() for name in ("raw_traces.jsonl", "eval_summary.json")])
    assert outputs[0] == outputs[1]
    traces = [json.loads(line) for line in outputs[0][0].splitlines()]
    assert [t["parent_id"] for t in traces] == [p.parent_id for p in manifest.families]
    demand = next(t for t in traces if "demand_swap" in t)
    assert all(len(t["turns"]) == 2 for t in (demand, demand["demand_swap"],
                                               *demand["binding_demand_pair"].values()))
    seed = hashlib.sha256(f"42/{demand['parent_id']}".encode()).digest()[:8]
    assert [int.from_bytes(seed, "big")] * 3 in batches
    assert max(map(len, batches)) == 4


def test_batched_ddp_smoke_resumes_bitwise_with_rank_rng(tmp_path, monkeypatch):
    release = build_release_manifest(0, 8, 0, 0)
    save_release_manifest(release, tmp_path / "manifest.json")
    worker = Path(__file__).with_name("test_g1_training.py").resolve()
    monkeypatch.setenv("PYTHONPATH", str(worker.parents[2]))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
               worker, "--ckpt-dir", tmp_path, "--protocol", "closed_menu_v2",
               "--max-turns", "3", "--max-new-tokens", "4", "--decode-batch-size", "4",
               "--replay-micro-batch-size", "4", "--balance-ranks"]
    for phase in ("save", "resume"):
        subprocess.run([*command, "--smoke-phase", phase], check=True, timeout=120)
    report = json.loads((tmp_path / "ddp_smoke_report.json").read_text())
    assert report["config"]["decode_batch_size"] == report["config"]["replay_micro_batch_size"] == 4
    assert report["config"]["balance_ranks"] is True
    assert report["checkpoint_parity"] and report["next_step_parity"] and report["passed"]
    assert report["max_abs_sampling_replay_logprob_diff"] < 1e-5
    assert report["first"]["trajectories"] == report["next"]["trajectories"] == 16
