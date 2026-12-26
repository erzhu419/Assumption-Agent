"""CPU checks for grammar-conditioned training, world credit and the B0 gate."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from fractions import Fraction as F
import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hegel_o2o import _g1_training as training
from hegel_o2o._g1_model import ModelBundle
from hegel_o2o.g2a import neural_train as train
from hegel_o2o.g2a.neural_data import (
    ArmTeacher, RlooPrefix, build_g2a_training_datasets, load_g2a_dataset, save_g2a_dataset,
)
from hegel_o2o.g2a.neural_protocol import (
    G2aNeuralSession, MAX_PROMPT_TOKENS, NEURAL_ARMS, _G2aSyntaxMask,
)
from hegel_o2o.g2a.types import H


ARM = "hegel_o2o"


class _Tokenizer:
    """ASCII plus two merged pieces spanning JSON punctuation and quotes."""

    pad_token_id, eos_token_id, eot_token_id = 0, 1, 2
    pieces = (*map(chr, range(128)), '["', '"]')
    vocab_size = len(pieces)
    chat_template = "user then assistant"

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(map(ord, text.replace('["', chr(128)).replace('"]', chr(129))))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.pieces[i] for i in ids)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert add_generation_prompt and len(messages) == 1 and messages[0]["role"] == "user"
        text = "<user>" + messages[0]["content"] + "<assistant>"
        return self.encode(text) if tokenize else text


class _TinyLM(nn.Module):
    """A causal transition model with trainable rank-four adapter updates."""

    def __init__(self):
        super().__init__()
        width = _Tokenizer.vocab_size + 1  # Extra output row like Qwen's padded head.
        logits = torch.zeros(width, width)
        logits[:, -1] = 120
        logits[:, ord("?")] = 100
        logits[:, 1:3] = torch.tensor([90., 89.7])  # Tempt premature EOS.
        logits[ord(">"), 128] = 20
        logits[128, ord("S")] = 20
        logits[128, ord("A")] = 19.8
        for command in ("A", "S"):
            logits[ord(command), 129] = 20
        for src, dst in zip('I",1', '",1]', strict=True):
            logits[ord(src), ord(dst)] = 20
        self.register_buffer("logits", logits)
        self.register_buffer("slope", torch.linspace(-0.001, 0.001, width))
        self.lora = nn.ModuleDict({name: nn.Sequential(nn.Embedding(width, 4),
                                                       nn.Linear(4, width, bias=False))
                                   for name in ("default", "reference")})
        nn.init.zeros_(self.lora.default[1].weight)
        self.active = "default"

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=nn.Identity)

    def set_adapter(self, name):
        self.active = name
        # Exercise ModelBundle's correction of PEFT's automatic unfreezing.
        for key, layer in self.lora.items():
            layer.requires_grad_(key == name)

    def forward(self, input_ids, *, use_cache, return_dict, attention_mask=None,
                position_ids=None, past_key_values=None):
        if self.active == "reference":
            assert not torch.is_grad_enabled()
            assert not any(p.requires_grad for p in self.lora.reference.parameters())
        history = input_ids if past_key_values is None else torch.cat((past_key_values, input_ids), 1)
        mask = history.ne(_Tokenizer.pad_token_id)
        tail = slice(-input_ids.size(1), None)
        positions = (mask.cumsum(-1) - 1).masked_fill(~mask, 0)[:, tail]
        if attention_mask is not None:
            assert torch.equal(attention_mask, mask.long())
            assert torch.equal(position_ids, positions)
        # A tilde in the prompt forces a longer command and cache row eviction.
        inspect = history.eq(ord("~")).cumsum(-1)[:, tail].gt(0) & input_ids.eq(128)
        states = self.logits[input_ids] + positions.unsqueeze(-1) * self.slope
        states[:, :, ord("I")] += 40 * inspect
        states = states + self.lora[self.active](input_ids)
        return SimpleNamespace(last_hidden_state=states, past_key_values=history if use_cache else None)


def _bundle(dtype=torch.float32):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = _TinyLM()
    trainable = {k: p for k, p in model.named_parameters() if ".default." in k}
    return ModelBundle(model, trainable, _Tokenizer(), {"snapshot_sha256": "a" * 64}, dtype)


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_chat_budget_and_minimal_tokenizer():
    tokenizer = _Tokenizer()
    prefix = "a" * (MAX_PROMPT_TOKENS - len("<user><assistant>"))
    text, ids = train.encode_g2a_prompt(tokenizer, prefix)
    assert text == "<user>" + prefix + "<assistant>"
    assert ids == tuple(tokenizer.encode(text)) and len(ids) == MAX_PROMPT_TOKENS
    with pytest.raises(ValueError):
        train.encode_g2a_prompt(tokenizer, prefix + "b")
    minimal = SimpleNamespace(encode=lambda raw: list(map(ord, raw)))
    assert train.encode_g2a_prompt(minimal, "abc") == ("abc", (97, 98, 99))


@pytest.mark.parametrize("greedy", [True, False])
def test_masked_sample_replay_and_manual_softmax_across_cache_evictions(greedy):
    bundle = _bundle()
    mask = _G2aSyntaxMask(bundle.tokenizer)
    prompts = ["short", "~ a longer request", "third"]
    temperature = 0.73
    turns = train.g2a_generate_batch(
        bundle, prompts, mask=mask, temperature=temperature, greedy=greedy,
        generators=[torch.Generator().manual_seed(i) for i in range(len(prompts))])
    assert turns[1].text == '["I",1]' and len(turns[1].actor_ids) > len(turns[0].actor_ids)
    assert all(turns[i].text in ('["S"]', '["A"]') for i in (0, 2))
    pairs = [(t.prefix_ids, t.actor_ids) for t in turns]
    scores = train.g2a_score_batch(bundle, pairs, mask=mask, temperature=temperature, chunk_size=2)
    for prompt, turn, score in zip(prompts, turns, scores, strict=True):
        assert isinstance(turn, train.G2aGeneratedTurn)
        assert (turn.prompt, turn.prefix_ids) == train.encode_g2a_prompt(bundle.tokenizer, prompt)
        assert turn.stop_reason == "eos" and turn.actor_ids[-1] in mask.stop_ids
        assert mask.accepts(turn.text) and bundle.tokenizer.decode(turn.actor_ids[:-1]) == turn.text
        sampled = torch.tensor(turn.sampled_logprobs)
        assert (score.detach() - sampled).abs().max() < 1e-5
        # Check an independent unpadded forward so a shared masking error cannot pass.
        with torch.no_grad():
            full = torch.tensor([[*turn.prefix_ids, *turn.actor_ids]])
            logits = bundle.model(full, use_cache=False, return_dict=True).last_hidden_state
            state = mask.start
            for step, token in enumerate(turn.actor_ids):
                row = logits[0, len(turn.prefix_ids) - 1 + step]
                keep = mask.step_mask(row.numel(), state, step, device=row.device)
                expected = (row.masked_fill(~keep, -torch.inf) / temperature).log_softmax(-1)
                torch.testing.assert_close(sampled[step], expected[token], atol=1e-5, rtol=0)
                if token not in mask.stop_ids:
                    state = mask.advance(state, mask.pieces[token])
            assert state == "done"
    (-torch.cat(scores).sum()).backward()
    assert bundle.model.training and bundle.model.lora.default[1].weight.grad.norm() > 0


def test_generation_limit_and_replay_envelope():
    bundle = _bundle()
    turn, = train.g2a_generate_batch(bundle, ["short"], greedy=True, max_new_tokens=3,
                                    return_logprobs=False)
    assert turn.stop_reason == "max_new_tokens" and turn.sampled_logprobs == ()
    assert turn.text == '["S"]' and turn.actor_ids[-1] not in (1, 2)
    for invalid in [(range(1153), turn.actor_ids), (turn.prefix_ids, ()), (turn.prefix_ids, range(385)),
                    (turn.prefix_ids, (128, 1)), (turn.prefix_ids, (*turn.actor_ids, 1, 2))]:
        with pytest.raises(ValueError):
            train.g2a_score_batch(bundle, [(turn.prefix_ids, turn.actor_ids), invalid])


def test_live_generation_defaults_to_96_and_accepts_explicit_384():
    bundle = _bundle()
    # Keep the grammar at the first quote via legal whitespace.
    bundle.model.logits[ord(">"), ord("[")] = 60
    bundle.model.logits[[ord("["), ord(" ")], ord(" ")] = 60
    for options, limit in (({}, 96), (dict(max_new_tokens=384), 384)):
        turn, = train.g2a_generate_batch(bundle, ["short"], greedy=True, **options)
        assert turn.stop_reason == "max_new_tokens"
        assert len(turn.actor_ids) == len(turn.sampled_logprobs) == limit
    with pytest.raises(ValueError):
        train.g2a_generate_batch(bundle, ["short"], max_new_tokens=385)


def test_overflow_keeps_remaining_siblings_batched_with_original_streams(monkeypatch):
    bundle = _bundle()
    prompts = ["short", "x" * MAX_PROMPT_TOKENS, "last"]
    streams = [torch.Generator().manual_seed(i) for i in range(3)]
    calls = []
    generate = train.g2a_generate_batch

    def sample(model, rows, **options):
        turns = generate(model, rows, **options)
        calls.append([g.initial_seed() for g in options["generators"]])
        return turns

    monkeypatch.setattr(train, "render_prompt", lambda prompt: prompt)
    monkeypatch.setattr(train, "g2a_generate_batch", sample)
    first, overflow, last = train._live_turns(bundle, prompts, generators=streams)
    assert calls == [[0, 2]] and overflow is None
    assert [first, last] == generate(bundle, prompts[::2], generators=[
        torch.Generator().manual_seed(i) for i in (0, 2)])


def test_default_sampling_and_replay_temperature_match_exactly():
    bundle = _bundle()
    turns = train.g2a_generate_batch(bundle, ["test", "~long response"])
    scores = train.g2a_score_batch(bundle, [(t.prefix_ids, t.actor_ids) for t in turns])
    for turn, score in zip(turns, scores, strict=True):
        assert torch.equal(score.detach(), torch.tensor(turn.sampled_logprobs))


def test_frozen_reference_restored_on_success_and_error(monkeypatch):
    bundle = _bundle()
    turn, = train.g2a_generate_batch(bundle, ["short"], greedy=True)
    pair = [(turn.prefix_ids, turn.actor_ids)]
    digest = bundle.verify_reference()
    with torch.no_grad():
        bundle.model.lora.default[1].weight[ord("S")].fill_(1.)
    reference, = train.g2a_score_batch(bundle, pair, reference=True)
    actor, = train.g2a_score_batch(bundle, pair)
    assert not reference.requires_grad and actor.requires_grad and not torch.allclose(reference, actor)
    assert bundle.verify_reference() == digest

    def fail(*args, **kwargs):
        assert bundle.model.active == "reference"
        raise RuntimeError("injected forward error")

    monkeypatch.setattr(bundle.model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected forward error"):
        train.g2a_score_batch(bundle, pair, reference=True)
    assert bundle.model.active == "default"
    assert all(p.requires_grad for p in bundle.trainable.values())
    assert all(not p.requires_grad for p in bundle.reference.values())
    assert training.weights_sha256(bundle.reference) == digest


def _distributed_replay(rank, path):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=f"file://{path}", rank=rank,
                                         world_size=2, timeout=timedelta(seconds=30))
    try:
        bundle = _bundle()
        action = bundle.tokenizer.encode(('["A"]', '["S"]')[rank])
        pairs = [((ord(">"),), (*action, 1))]
        target = bundle.model.lora.default[1].weight
        with bundle.no_sync():
            train.g2a_score_batch(bundle, pairs)[0].sum().backward()
        local = target.grad.clone()
        training.sync_gradients(bundle)
        expected = target.grad.clone()
        assert not torch.allclose(local, expected)
        bundle.model.zero_grad(set_to_none=True)
        train.g2a_score_batch(bundle, pairs)[0].sum().backward()
        torch.testing.assert_close(target.grad, expected)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Requires Gloo")
def test_distributed_score_and_explicit_ragged_reduction_agree(tmp_path):
    torch.multiprocessing.spawn(_distributed_replay, args=(str(tmp_path / "gloo"),), nprocs=2)


def test_world_credit_preserves_external_utility_and_episode_alignment():
    # Siblings can tie on the whole world while receiving different later credit.
    rewards = [(F(i, 4), F(-i, 4), F(1, 3), 0, 0, -1, 0, F(1, 2)) for i in range(4)]
    returns = tuple(train.world_returns(row) for row in rewards)
    assert returns == tuple(tuple(sum(row[t:]) for t in range(H)) for row in rewards)
    advantages = train.leave_one_out_advantages(returns)
    for t in range(H):
        assert sum(row[t] for row in advantages) == 0
        for i in range(4):
            baseline = sum(returns[j][t] for j in range(4) if j != i) / 3
            assert advantages[i][t] == returns[i][t] - baseline
    assert advantages[0][0] == 0 and advantages[0][1] == F(1, 2)


def test_detached_kl_suffix_crosses_persistent_boundary_and_resets_on_other():
    ratios = [[2., -1.], [3.], [4., -2.], [1.], [9.]]
    actor = [torch.full((len(r),), -5., requires_grad=True) for r in ratios]
    reference = [(a.detach() - torch.tensor(r)).requires_grad_()
                 for a, r in zip(actor, ratios, strict=True)]
    suffix = train.detached_kl_suffix(actor, reference, [0, 0, 1, 1, 2],
                                      [True, False, False, False, False])
    # The episode-zero mutation can still matter two episodes later.
    assert [x.tolist() for x in suffix] == [[16., 14.], [15.], [3., -1.], [1.], [9.]]
    assert all(not x.requires_grad for x in suffix)
    (torch.cat(actor) * torch.cat(suffix)).sum().backward()
    assert all(r.grad is None for r in reference)
    for a, cost in zip(actor, suffix, strict=True):
        torch.testing.assert_close(a.grad, cost)


def test_ragged_replay_gradient_uses_episode_credit_and_fixed_length_norm():
    bundle = _bundle()
    with torch.no_grad():
        bundle.model.lora.default[1].weight[ord("S")].fill_(.25)
    turns = train.g2a_generate_batch(bundle, ["~ inspect", "submit", "next episode"], greedy=True)
    trajectory = [train._Decision(0, turns[0], True), train._Decision(0, turns[1], False),
                  train._Decision(1, turns[2], False)]
    pairs = [(turn.prefix_ids, turn.actor_ids) for turn in turns]
    ref = torch.cat(train.g2a_score_batch(bundle, pairs, temperature=.8, reference=True))
    actor = train.g2a_score_batch(bundle, pairs, temperature=.8)
    # Both first-episode turns receive the same advantage. Their KL costs include
    # later decisions even when a replay microbatch ends between those turns.
    flat = torch.cat(actor)
    future = (flat.detach() - ref).flip(0).cumsum(0).flip(0)
    assert future.abs().max() > 0
    credits = torch.cat([torch.full_like(a, v) for a, v in zip(actor, (2., 2., -3.), strict=True)])
    expected = ((.01 * future - credits) * flat).sum() / (384 * 4)
    gradients = torch.autograd.grad(expected, tuple(bundle.trainable.values()))
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    train._replay_backward(bundle, trajectory, (2., -3.), scaler, weight=.25, temperature=.8,
                           kl_coef=.01, length_norm=384, replay_micro_batch_size=2)
    for parameter, gradient in zip(bundle.trainable.values(), gradients, strict=True):
        torch.testing.assert_close(parameter.grad, gradient, atol=1e-8, rtol=1e-5)


def test_replay_quantiles_use_exact_token_ranks():
    values = list(reversed(range(100))) + [0]
    stats = train._replay_quantiles(values)
    assert stats == {f"{key}_abs_sampling_replay_logprob_diff": value
                     for key, value in (("p50", 49), ("p95", 94), ("p99", 98), ("max", 99))}


@pytest.mark.parametrize("dtype,tail,bulk,passes", [
    (torch.float16, .50, 0., True), (torch.bfloat16, .306, 0., True),
    (torch.float16, .51, 0., False), (torch.bfloat16, .306, .03, False),
    (torch.float32, .00002, 0., False),
])
def test_rloo_replay_guard_checks_token_p95_and_max_before_stepping(
        monkeypatch, dtype, tail, bulk, passes):
    bundle = _bundle(dtype)
    optim = training.make_optimizer(bundle, 5e-6, 16)
    before = training.weights_sha256(bundle.trainable)
    assert train._replay_limit(bundle) == (1e-5 if dtype == torch.float32 else .50)
    generate = train.g2a_generate_batch
    seen = []

    def sample(bundle, prompts, **options):
        assert options["max_new_tokens"] == 384
        seen.append([g.initial_seed() for g in options["generators"]])
        turns = generate(bundle, prompts, **options)
        # One outlier among 128 tokens. Shift the bulk independently.
        result = []
        for i, turn in enumerate(turns):
            gaps = [tail if len(seen) == 1 and i == j == 0 else bulk
                    for j in range(len(turn.actor_ids))]
            result.append(replace(turn, sampled_logprobs=tuple(
                x - gap for x, gap in zip(turn.sampled_logprobs, gaps, strict=True))))
        return result

    monkeypatch.setattr(train, "g2a_generate_batch", sample)

    def step():
        return train._rloo_step(bundle, ARM, optim, train.train_worlds(1)[:1], [],
                                step=3, seed=17, sft_anchor_weight=0., max_new_tokens=384)

    if passes:
        stats, groups = step()
        assert stats["tokens"] == groups[0]["tokens"] == 4 * H * 4
        assert optim[2].last_epoch == 1
    else:
        with pytest.raises(FloatingPointError, match="logprob mismatch") as exc:
            step()
        stats = exc.value.stats
        assert not optim[0].state and optim[2].last_epoch == 0
        assert training.weights_sha256(bundle.trainable) == before
        assert all(p.grad is None for p in bundle.trainable.values())
    assert seen == [[25, 26, 27, 28]] * H
    assert stats["max_abs_sampling_replay_logprob_diff"] == pytest.approx(tail)
    for q in (50, 95, 99):
        assert stats[f"p{q}_abs_sampling_replay_logprob_diff"] == pytest.approx(bulk, abs=1e-6)


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("train")
    for arm in NEURAL_ARMS:
        dataset = build_g2a_training_datasets(arm, train_blocks=1, sft_rows=8,
                                              pref_pairs=4, tokenizer=_Tokenizer())
        save_g2a_dataset(dataset, directory / f"{arm}.jsonl")
    return directory


@pytest.fixture(scope="module")
def sft_run(tmp_path_factory, dataset_dir):
    path = dataset_dir / f"{ARM}.jsonl"
    output = tmp_path_factory.mktemp("sft")
    bundle = _bundle()
    calls = {False: Counter(), True: Counter()}
    score = train.g2a_score_batch

    def record(model, pairs, **kwargs):
        assert kwargs.get("temperature", 1.) == 1. and kwargs.get("syntax_only", True)
        for _, actor in pairs:
            text = model.tokenizer.decode(actor[:-1] if actor[-1] in (1, 2) else actor)
            calls[kwargs.get("reference", False)][text] += 1
        return score(model, pairs, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "g2a_score_batch", record)
        report = train.train_g2a_sft(ARM, bundle=bundle, dataset_path=path,
                                     output_dir=output, precision="fp32",
                                     train_blocks=1, global_batch_size=4, allow_unpinned_model=True)
    return bundle, output / "step_0", report, calls


def test_sft_two_adamw_steps_both_dpo_branches_and_adapter_reload(sft_run, dataset_dir):
    bundle, directory, report, calls = sft_run
    dataset = load_g2a_dataset(dataset_dir / f"{ARM}.jsonl")
    preferences = Counter(text for row in dataset.preference_pairs for text in (row.chosen, row.rejected))
    assert calls[True] == preferences
    assert calls[False] == preferences + Counter(row.action_text for row in dataset.sft_rows)
    assert len(report["steps"]) == 2 and sum(s["design_b_pairs"] for s in report["steps"]) == 4
    assert all(0 < step["grad_norm"] < math.inf for step in report["steps"])

    stamp = json.loads((directory / "g2a_adapter.json").read_text())
    digest = training.weights_sha256(bundle.trainable)
    assert digest != bundle.verify_reference()
    for key, value in dict(arm=ARM, protocol="g2a_v1", stage=f"sft_{ARM}",
                           dataset_sha256=dataset.dataset_sha256, digests=bundle.digests,
                           preference_sha256=dataset.preference_sha256, adapter_sha256=digest,
                           sft_updates=2, design_b_pairs=4, model_digests=bundle.digests,
                           sft_adapter_sha256=digest, rloo_updates=0, target_rloo_updates=16,
                           qualification_profile="full_16u").items():
        assert stamp[key] == report[key] == value
    state = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert state["global_step"] == 2 and state["adapter_sha256"] == digest
    assert state["optimizer"]["state"] and state["rng"]
    assert all(row["step"] == 2 for row in state["optimizer"]["state"].values())
    restored = _bundle()
    with pytest.raises(ValueError):
        train.load_g2a_adapter(restored, directory, arm="flat_rl", allow_unpinned_model=True)
    train.load_g2a_adapter(restored, directory, arm=ARM, mode="rloo_init", allow_unpinned_model=True)
    assert training.weights_sha256(restored.trainable) == restored.verify_reference() == digest
    row = dataset.sft_rows[0]
    pair = [(train.encode_g2a_prompt(bundle.tokenizer, row.prompt_text)[1],
             (*bundle.tokenizer.encode(row.action_text), 1))]
    actual, = train.g2a_score_batch(restored, pair)
    expected, = train.g2a_score_batch(bundle, pair)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_on_the_fly_sft_matches_data_and_design_b_changes_the_update(sft_run, tmp_path):
    _, _, preferred, _ = sft_run
    ce = train.train_g2a_sft(ARM, bundle=_bundle(), output_dir=tmp_path, precision="fp32",
                             train_blocks=1, global_batch_size=4, sft_rows=8, pref_pairs=4,
                             design_b_weight=0., allow_unpinned_model=True)
    assert ce["dataset_sha256"] == preferred["dataset_sha256"]
    assert ce["reference_sha256"] == preferred["reference_sha256"]
    # The first policy/reference margin is zero. G1 Design-B uses fixed scale 384.
    difference = preferred["steps"][0]["loss"] - ce["steps"][0]["loss"]
    assert difference == pytest.approx(.25 * math.log(2) / 384, abs=1e-6)
    assert ce["adapter_sha256"] != preferred["adapter_sha256"]


@pytest.mark.parametrize("force_ties", [False, True])
def test_rloo_complete_world_and_prefix_clones_and_anchor(
        sft_run, dataset_dir, tmp_path, monkeypatch, force_ties):
    _, sft, stamp, _ = sft_run
    bundle = _bundle()
    if force_ties:
        bundle.model.logits[128, ord("S")] = 70
    roots, prefixes, continuations = {}, {}, defaultdict(set)
    clone, restore, decide = G2aNeuralSession.clone, RlooPrefix.restore, ArmTeacher.decide

    def trace_clone(root):
        sibling = clone(root)
        roots.setdefault(root, (tuple(root.journal), []))[1].append(sibling)
        return sibling

    def trace_restore(prefix, *args, **kwargs):
        root = restore(prefix, *args, **kwargs)
        prefixes[root] = prefix.t
        return root

    def trace_teacher(teacher, session):
        continuations[session].add(session.ep.t)
        return decide(teacher, session)

    monkeypatch.setattr(G2aNeuralSession, "clone", trace_clone)
    monkeypatch.setattr(RlooPrefix, "restore", trace_restore)
    monkeypatch.setattr(ArmTeacher, "decide", trace_teacher)
    report = train.train_g2a_rloo(
        ARM, bundle=bundle, sft_adapter=sft, dataset_path=dataset_dir / f"{ARM}.jsonl",
        output_dir=tmp_path, updates=1, groups_per_update=2, group_size=4,
        train_blocks=1, precision="fp32", allow_unpinned_model=True)
    groups = report["groups"]
    assert len(groups) == 2 and report["full_world_groups"] == report["prefix_groups"] == 1
    assert {g["group_kind"]: g["sampled_episodes"] for g in groups} == {
        "full_world": 4 * H, "prefix": 4}
    assert all(g["sibling_count"] == 4 and g["sibling_leaks"] == 0 for g in groups)
    assert all(g["all_tied"] for g in groups) == force_ties
    completed = 0
    for root, (journal, siblings) in roots.items():
        finished = [s for s in siblings if len(s.world_scores) == H]
        if finished:
            completed += 1
            assert len(finished) == 4 and tuple(root.journal) == journal
            assert len({id(s.env) for s in [root, *finished]}) == 5
            assert len({id(s.memory) for s in [root, *finished]}) == 5
            assert all(sum(a.verb == "start" for a, _ in s.journal) == H for s in finished)
            kind = "prefix" if root in prefixes else "full_world"
            expected = set(range(prefixes[root] + 1, H)) if root in prefixes else set()
            assert all(continuations[s] == expected for s in finished)
            group = next(g for g in groups if g["group_kind"] == kind)
            utility = sum(score.task_b for s in finished for score in s.world_scores) / 4
            assert group["mean_world_task_b"] == pytest.approx(float(utility))
    assert completed == 2
    step, = report["steps"]
    assert 0 < step["grad_norm"] < math.inf
    assert step["anchor_loss"] > 0
    if force_ties:
        assert step["policy_loss"] == 0.
    assert step["max_abs_sampling_replay_logprob_diff"] < 1e-5
    assert abs(step["sampled_kl"]) < 1e-5  # At step zero both policies are the SFT adapter.
    assert all(math.isfinite(step[k]) for k in ("mean_world_task_a", "mean_world_task_b", "mean_delivery"))
    assert "nvml_peak_gib" in step
    assert stamp["adapter_sha256"] == bundle.verify_reference()
    assert training.weights_sha256(bundle.trainable) != bundle.verify_reference()
    assert (tmp_path / "step_0" / "g2a_adapter.json").is_file()
    state = torch.load(tmp_path / "step_1" / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert state["global_step"] == 1 and state["reference_sha256"] == bundle.verify_reference()
    assert state["adapter_sha256"] == training.weights_sha256(bundle.trainable)


def test_b0_exercises_real_grad_scaler_restart_and_never_certifies_dummy(
        dataset_dir, tmp_path):
    # FP32 trainable weights with a CPU GradScaler exercise the FP16 control flow.
    report = train.run_b0_canary(
        ARM, bundle=_bundle(torch.float16), precision="fp16", output_dir=tmp_path,
        dataset_dir=dataset_dir, train_blocks=1, allow_unpinned_model=True, replay_micro_batch_size=2)
    assert json.loads((tmp_path / "b0_canary_report.json").read_text()) == report
    assert report["B0_CANARY_PASS"] is False
    checks = report["checks"]
    assert checks["real_model"] is False and checks["nvml"] is False
    for key in ("teacher_inclusion", "prompt_budget", "sibling_isolation", "budget_version_replay",
                "logprob_replay", "overflow_recovery", "checkpoint_parity"):
        assert checks[key] is True, key
    for key in ("teacher_rejected", "prompt_overflows", "teacher_truncations",
                "sibling_leaks", "budget_version_mismatches"):
        assert report[key] == 0
    assert report["qualification_profile"] == "failed"
    assert report["replay_micro_batch_size"] == 2 and report["eval_batch_size"] == 8
    assert report["full_world_groups"] == report["prefix_groups"] == 2
    assert report["sampled_episodes"] == 4 * (2 * H + 2)
    assert [g["motif"] for g in report["groups"]] == [
        "reconvergent_shift", "or_preservation", "amortized_lift_vs_patch", "stationary_negative_control"]
    assert [g["prefix_category"] for g in report["groups"]] == [None, None, "second_shock", "stopping"]
    assert report["eval_episodes"] == 32 * H and checks["canary_workload"]
    assert Counter(report["eval_worlds"].values()) == dict(
        reconvergent_shift=8, or_preservation=8, amortized_lift_vs_patch=8,
        stationary_negative_control=4, dependency_swapped_twins=4)
    diag = {w.world_id: w for w in train.train_diag_worlds()}
    selected = [diag[key] for key in report["eval_worlds"]]
    assert not set(report["eval_worlds"]).intersection(w.world_id for w in train.train_worlds())
    for rank in range(4):
        shocks = [w for w in selected[rank::4] if w.anti_transfer]
        assert sorted(bool(w.episodes[w.reversal_at].exceptions) for w in shocks) == [False, True]
    assert report["replay_tolerance"] == .50 and report["replay_p95_tolerance"] == .025
    assert report["max_new_tokens"] == 96
    for q in ("p50", "p95", "p99", "max"):
        assert report[f"{q}_abs_sampling_replay_logprob_diff"] < 1e-5
    assert set(report["datasets"]) == set(NEURAL_ARMS)
    for arm in NEURAL_ARMS:
        data = load_g2a_dataset(dataset_dir / f"{arm}.jsonl")
        for key in ("dataset_sha256", "preference_sha256"):
            assert report[key][arm] == report["datasets"][arm][key] == getattr(data, key)
    assert report["teacher_actions"] == len(NEURAL_ARMS) * (8 + 2 * 4)
    assert report["sft_scale"] == 512 and report["sft_grad_norm"] > 0
    assert report["sft_updates"] == 8 and report["sft_rows"] == 256
    assert report["sft_timed_step"] == 1 and report["sft_timed_rows"] == 32
    assert report["sft_rows_per_sec"] == 32 / report["sft_seconds"]
    assert report["nvml_peak_gib"] is None
    assert 0 < report["projected_4gpu_hours"] < math.inf
    assert report["projected_4gpu_hours"] == pytest.approx(sum(report["projected_4gpu_stage_hours"].values()))
    for metric, gate, limit in (("sampled_episodes_per_sec", "rloo_throughput", .261),
                                ("eval_episodes_per_sec", "eval_throughput", .569)):
        assert 0 < report[metric] < math.inf
        assert checks[gate] == (report[metric] >= limit)


def test_canary_sft_resumes_step_two_then_consumes_six_fresh_batches(dataset_dir, tmp_path, monkeypatch):
    bundle = _bundle(torch.float16)
    data = load_g2a_dataset(dataset_dir / f"{ARM}.jsonl")
    rows = tuple(replace(data.sft_rows[0], prompt_text=str(i)) for i in range(256))
    data = replace(data, sft_rows=rows)
    calls = []
    update = train._sft_step
    optimizer_step = train._optimizer_step
    inject = True

    def trace(bundle, optim, examples, prefs, **options):
        calls.append((options["step"], examples, prefs))
        return update(bundle, optim, examples, prefs, **options)

    def overflow_once(optim, max_grad_norm):
        nonlocal inject
        if inject:
            next(iter(bundle.trainable.values())).grad.fill_(torch.inf)
            inject = False
        return optimizer_step(optim, max_grad_norm)

    monkeypatch.setattr(train, "_sft_step", trace)
    monkeypatch.setattr(train, "_optimizer_step", overflow_once)
    stats = train._canary_sft(bundle, data, tmp_path / "checkpoint.pt", 8)
    assert stats["checkpoint_parity"] and stats["overflow_recovery"]
    assert stats["sft_first_overflow_skips"] == 1 and stats["sft_timed_step"] == 3
    assert [step for step, _, _ in calls] == [1, 2, 2, 3, 4, 5, 6, 7, 8]
    assert calls[1] == calls[2]
    calls.pop(1)
    examples, _ = train._supervision(train._grammar(bundle), rows, ())
    assert [item for _, batch, _ in calls for item in batch] == examples
    assert all(len(batch) == 32 and len(prefs) == 2 for _, batch, prefs in calls)


def test_b0_reports_replay_failure_and_final_nvml_sample(dataset_dir, tmp_path, monkeypatch):
    @contextmanager
    def monitor(device, memory):
        memory["nvml_peak_bytes"] = 2**30
        yield
        memory["nvml_peak_bytes"] = 9 * 2**30

    generate = train.g2a_generate_batch

    def drift(bundle, prompts, **options):
        assert not options.get("greedy")  # The guard stops B0 before eval.
        turns = generate(bundle, prompts, **options)
        return [replace(t, sampled_logprobs=tuple(x - .03 for x in t.sampled_logprobs)) for t in turns]

    monkeypatch.setattr(training, "monitor", monitor)
    monkeypatch.setattr(train, "g2a_generate_batch", drift)
    report = train.run_b0_canary(bundle=_bundle(torch.float16), output_dir=tmp_path, dataset_dir=dataset_dir,
                                 train_blocks=1, allow_unpinned_model=True, micro_batch_size=8)
    assert not report["B0_CANARY_PASS"] and not report["checks"]["logprob_replay"]
    assert "logprob mismatch" in report["error"]
    assert report["nvml_peak_gib"] == 9 and report["nvml_peak_gib_by_rank"] == [9]
    for q in ("p50", "p95", "p99", "max"):
        assert report[f"{q}_abs_sampling_replay_logprob_diff"] == pytest.approx(.03, abs=1e-6)
    assert json.loads((tmp_path / "b0_canary_report.json").read_text()) == report


def test_b0_enforces_900_seconds_and_clears_deadline(tmp_path, monkeypatch):
    now = 100.
    monkeypatch.setattr(train, "time", SimpleNamespace(perf_counter=lambda: now))

    def expire(*args):
        nonlocal now
        now += 899
        train._check_deadline()
        now += 1
        train._check_deadline()

    monkeypatch.setattr(train, "_canary_checks", expire)
    report = train.run_b0_canary(bundle=_bundle(), output_dir=tmp_path, dataset_dir=tmp_path,
                                 allow_unpinned_model=True)
    assert not report["B0_CANARY_PASS"] and report["error"].startswith("TimeoutError")
    assert report["elapsed_seconds"] == 900 and train._DEADLINE.get() is None


def test_b0_blocks_bad_teacher_in_another_arm_before_training(dataset_dir, tmp_path):
    for arm in NEURAL_ARMS:
        bank = load_g2a_dataset(dataset_dir / f"{arm}.jsonl")
        if arm == "graph_cache":
            first, *rest = bank.sft_rows
            bad = replace(first, action_text='["?"]', prompt_text="a" * MAX_PROMPT_TOKENS,
                          truncated=True)
            bank = replace(bank, sft_rows=(bad, *rest))
        save_g2a_dataset(bank, tmp_path / f"{arm}.jsonl")
    bundle = _bundle()
    before = training.weights_sha256(bundle.trainable)
    report = train.run_b0_canary(ARM, bundle=bundle, output_dir=tmp_path, dataset_dir=tmp_path,
                                 train_blocks=1, precision="fp32", allow_unpinned_model=True)
    assert report["B0_CANARY_PASS"] is False
    assert not report["checks"]["teacher_inclusion"] and not report["checks"]["prompt_budget"]
    assert report["teacher_rejected"] == report["teacher_truncations"] == report["prompt_overflows"] == 1
    assert training.weights_sha256(bundle.trainable) == before


def _check_production_sharding(bundle, rank, sources):
    world = sources[1]
    root = G2aNeuralSession(world, ARM, bundle.tokenizer)
    root.open_episode()
    prefix = RlooPrefix(ARM, "commissioning", world, 0, train.render_prompt(root),
                        tuple(a for a, _ in root.journal), ())
    generate = train.g2a_generate_batch
    streams = []

    def sample(bundle, prompts, **options):
        streams.append([g.initial_seed() for g in options["generators"]])
        turns = generate(bundle, prompts, **options)
        if rank == 0 and len(streams) == 1:
            # Four outliers are >5% of rank zero's 44 tokens, but <5% of the global 176.
            turns[1] = replace(turns[1], sampled_logprobs=tuple(
                x - .25 for x in turns[1].sampled_logprobs))
        return turns

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "g2a_generate_batch", sample)
        stats, groups = train._rloo_step(
            bundle, ARM, training.make_optimizer(bundle, 5e-6, 16),
            [sources[0], prefix, *sources[2:]], [], step=2, seed=17, sft_anchor_weight=0.)
    seeds = [17 + 16 + i * 4 + rank for i in range(4)]
    assert streams == [seeds] + [seeds[:1]] * (H - 1)
    assert stats["sampled_episodes"] == 4 * (H + 3) and stats["tokens"] == 176
    assert groups[1]["p95_abs_sampling_replay_logprob_diff"] == pytest.approx(.25)
    assert stats["p95_abs_sampling_replay_logprob_diff"] < 1e-5
    assert stats["p99_abs_sampling_replay_logprob_diff"] == pytest.approx(.25)
    assert stats["max_abs_sampling_replay_logprob_diff"] == pytest.approx(.25)


def _distributed_canary(rank, output, directory):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=f"file://{output / 'gloo'}",
                                         rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
        seed = 17
        bundle = _bundle(torch.float16)
        sources, clones, batches, replays = [], [], [], []
        evaluations, eval_widths = [], []
        step, clone = train._rloo_step, G2aNeuralSession.clone
        generate, replay, greedy = train.g2a_generate_batch, train._replay_backward, train._greedy_batch

        def trace_clone(root):
            sibling = clone(root)
            clones.append((root, sibling, tuple(root.journal), root.persistent_fingerprint()))
            return sibling

        def trace_step(bundle, arm, optim, groups, *args, **kwargs):
            sources.extend(groups)
            # Exclude the intentional mutations made by B0's separate isolation probe.
            with pytest.MonkeyPatch.context() as trace:
                trace.setattr(G2aNeuralSession, "clone", trace_clone)
                return step(bundle, arm, optim, groups, *args, **kwargs)

        def sample(bundle, prompts, **kwargs):
            if kwargs.get("greedy"):
                eval_widths.append(len(prompts))
            else:
                batches.append([g.initial_seed() for g in kwargs["generators"]])
            return generate(bundle, prompts, **kwargs)

        def trace_replay(bundle, trajectory, advantages, scaler, **kwargs):
            replays.append((tuple(trajectory), tuple(advantages)))
            return replay(bundle, trajectory, advantages, scaler, **kwargs)

        def evaluate(bundle, arm, worlds, **kwargs):
            evaluations.append([w.world_id for w in worlds])
            return greedy(bundle, arm, worlds, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(train, "_rloo_step", trace_step)
            patch.setattr(train, "g2a_generate_batch", sample)
            patch.setattr(train, "_replay_backward", trace_replay)
            patch.setattr(train, "_greedy_batch", evaluate)
            report = train.run_b0_canary(bundle=bundle, output_dir=output, dataset_dir=directory,
                                         train_blocks=1, seed=seed, allow_unpinned_model=True)
        assert "error" not in report, report.get("error")
        groups = report["groups"]
        assert all(other == groups for other in training.gather(groups))
        by_rank = training.gather(replays)
        # The tiny LM terminates each episode in one turn. Only full worlds continue.
        streams = [seed + 4 * i + rank for i in range(4)]
        assert batches == [streams] + [streams[:2]] * (H - 1)
        assert len(clones) == len(replays) == 4
        assert sum(len(row) for row, _ in replays) == 2 * H + 2
        for root, sibling, journal, state in clones:
            assert tuple(root.journal) == journal and root.persistent_fingerprint() == state
            assert len(sibling.world_scores) == H
            for key in ("env", "journal", "memory", "alternate"):
                assert getattr(root, key) is not getattr(sibling, key)
        assert report["sibling_leaks"] == report["budget_version_mismatches"] == 0
        assert evaluations == [list(report["eval_worlds"])[rank::4]]
        assert eval_widths == [8] * H and report["eval_episodes"] == 32 * H
        assert report["checks"]["canary_workload"] and report["checks"]["checkpoint_parity"]
        assert not report["checks"]["four_gpu_profile"] and not report["B0_CANARY_PASS"]
        _check_production_sharding(bundle, rank, sources)
    finally:
        torch.distributed.destroy_process_group()

    if rank == 0:
        # The frozen SFT reference still holds the exact pre-RLOO actor.
        bundle.set_adapter("reference")
        for i, source in enumerate(sources):
            expected, siblings = train._rollout_group(bundle, ARM, source, 4, .8, seed + 4 * i)
            assert {k: groups[i][k] for k in expected} == expected
            for j, (trajectory, advantages) in enumerate(siblings):
                assert by_rank[j][i] == (tuple(trajectory), tuple(advantages))


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Requires Gloo")
def test_canary_four_ranks_shard_siblings_match_serial_and_evaluate_eight_worlds(tmp_path, dataset_dir):
    torch.multiprocessing.spawn(_distributed_canary, args=(tmp_path, dataset_dir), nprocs=4)


@pytest.mark.parametrize("updates,profile", [(8, "scaled_8u"), (16, "full_16u")])
def test_checkpoint_schedule_and_restart_with_original_sft_reference(
        sft_run, dataset_dir, tmp_path, updates, profile):
    _, sft_path, sft, _ = sft_run
    report = train.train_g2a_rloo(
        ARM, bundle=_bundle(), sft_adapter=sft_path, dataset_path=dataset_dir / f"{ARM}.jsonl",
        output_dir=tmp_path, rloo_updates=updates, train_blocks=1, precision="fp32",
        allow_unpinned_model=True, replay_micro_batch_size=4)
    steps = (0, updates // 2, updates)
    assert {p.name for p in tmp_path.glob("step_*")} == {f"step_{n}" for n in steps}
    assert sum(s["sampled_episodes"] for s in report["steps"]) == updates * 4 * (H + 3)
    for n in steps:
        stamp = json.loads((tmp_path / f"step_{n}" / "g2a_adapter.json").read_text())
        assert stamp["target_rloo_updates"] == updates and stamp["rloo_updates"] == n
        assert stamp["qualification_profile"] == profile
        for key in ("dataset_sha256", "preference_sha256", "model_digests", "sft_adapter_sha256"):
            assert stamp[key] == sft[key]

    middle = tmp_path / f"step_{updates // 2}"
    options = dict(arm=ARM, allow_unpinned_model=True)
    bundle = _bundle()
    base = bundle.verify_reference()
    actor = train.load_g2a_adapter(bundle, middle, mode="inference", **options)
    assert bundle.verify_reference() == base
    assert training.weights_sha256(bundle.trainable) == actor["adapter_sha256"] != sft["adapter_sha256"]
    with pytest.raises(ValueError, match="precision"):
        train.load_g2a_adapter(_bundle(torch.float16), middle, **options)
    with pytest.raises(ValueError, match="sft_reference_path"):
        train.load_g2a_adapter(bundle, middle, mode="rloo_restart", **options)
    with pytest.raises(ValueError, match="SFT checkpoint"):
        train.load_g2a_adapter(bundle, middle, mode="rloo_init", **options)
    with pytest.raises(ValueError, match="provenance"):
        train.load_g2a_adapter(bundle, middle, mode="rloo_restart", sft_reference_path=middle, **options)

    restarted = _bundle()
    train.load_g2a_adapter(restarted, middle, mode="rloo_restart", sft_reference_path=sft_path, **options)
    assert training.weights_sha256(restarted.trainable) == actor["adapter_sha256"]
    assert restarted.verify_reference() == restarted.sft_adapter_sha256 == sft["adapter_sha256"]
    assert all(not p.requires_grad for p in restarted.reference.values())
    # The actual optimizer/RNG resume path independently enforces the frozen reference digest.
    optim = training.make_optimizer(restarted, 5e-6, updates)
    state = training.load_checkpoint(middle / "checkpoint.pt", restarted, *optim,
                                     manifest_digest=sft["dataset_sha256"], expected_stage=f"rloo_{ARM}")
    assert state["global_step"] == updates // 2
    assert restarted.verify_reference() == sft["adapter_sha256"]


def test_compute_projection_prices_all_six_cells_and_three_controls():
    report = dict(world_size=4, sft_rows_per_sec=2., sampled_episodes_per_sec=.261,
                  eval_episodes_per_sec=.569)
    train._project(report)
    workload = report["production_workload"]
    assert workload["sampled_episodes"] == {"full_16u": 2816, "scaled_8u": 1408}
    assert workload["primary_eval_episodes"] + workload["crossover_eval_episodes"] == 6144
    assert workload["internalization_eval_episodes"] == 1024
    assert workload["control_episodes"] == dict(episode_reset=1024, scope_blind=1024,
                                                blanket_invalidation=1024)
    assert workload["eval_episodes"] == 10240
    for profile, count in workload["sampled_episodes"].items():
        wall = (8192 / 2 + count / .261 + 10240 / .569) / 3600
        assert report[f"projected_wall_hours_{profile}"] == pytest.approx(wall)
        assert report[f"projected_gpu_hours_{profile}"] == pytest.approx(wall * 4)


def test_rollout_group_enforces_split_custody_error():
    from hegel_o2o.g2a.generator import generate_worlds
    from hegel_o2o.manifest import SplitCustodyError

    dev_world = generate_worlds("dev", 1)[0]
    with pytest.raises(SplitCustodyError):
        train._rollout_group(None, "hegel_o2o", dev_world, 4, .8, 0)


@pytest.mark.parametrize("full,scaled,rloo,eval_ok,nvml,expected", [
    (35., 27., True, True, True, "full_16u"),
    (35.01, 35., True, True, True, "scaled_8u"),
    (32., 25., False, True, True, "scaled_8u"),
    (32., 25., True, False, True, "scaled_8u"),
    (40., 35.01, False, True, True, "failed"),
    (32., 25., True, True, False, "failed"),
])
def test_canary_qualification_profiles(full, scaled, rloo, eval_ok, nvml, expected):
    checks = dict(rloo_throughput=rloo, eval_throughput=eval_ok, nvml=nvml, logprob_replay=True)
    report = dict(checks=checks, projected_gpu_hours_full_16u=full, projected_gpu_hours_scaled_8u=scaled)
    assert train._qualification_profile(report) == expected
    checks["logprob_replay"] = False
    assert train._qualification_profile(report) == "failed"


def test_b0_requires_distinct_physical_nvml_cards():
    cards = [dict(uuid=f"GPU-abcdef00-1234-5678-0000-{i:012d}", source="NVML",
                  name="NVIDIA GeForce RTX 2080 Ti", compute_capability="7.5") for i in range(4)]
    assert train._four_gpu_profile(cards)
    assert not train._four_gpu_profile(cards[:3])
    for bad in (dict(uuid=cards[0]["uuid"][4:].upper()), dict(uuid=""), dict(source="CUDA"),
                dict(name="NVIDIA GeForce RTX 3080 Ti"), dict(compute_capability="8.6")):
        assert not train._four_gpu_profile([*cards[:3], dict(cards[3], **bad)])


def test_live_loaders_pin_all_g0_digests_and_reject_cpu_bypass_on_cuda(monkeypatch, tmp_path, sft_run):
    expected = dict(
        snapshot_sha256="dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9",
        tokenizer_sha256="a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794",
        chat_template_sha256="40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541")
    calls = []

    def mismatched(model, *, precision, expected_digests):
        calls.append((precision, expected_digests))
        return _bundle()

    monkeypatch.setattr(train, "load_model", mismatched)
    for stage in (train.train_g2a_sft, train.train_g2a_rloo):
        with pytest.raises(ValueError, match="locked G0"):
            stage(ARM, output_dir=tmp_path)
        with pytest.raises(ValueError, match="injected CPU"):
            stage(ARM, output_dir=tmp_path, allow_unpinned_model=True)
    assert calls == [("fp16", expected)] * 2
    bundle = _bundle()
    with pytest.raises(ValueError, match="locked G0"):
        train.load_g2a_adapter(bundle, sft_run[1], arm=ARM)
    bundle.device = torch.device("cuda")
    with pytest.raises(ValueError, match="CPU test doubles"):
        train.load_g2a_adapter(bundle, sft_run[1], arm=ARM, allow_unpinned_model=True)


def test_build_datasets_cli_pins_tokenizer_and_verifies_all_production_banks(
        monkeypatch, tmp_path, dataset_dir):
    tokenizer = _Tokenizer()
    seen = {}

    def load(model, *, local_files_only):
        assert model == train.DEFAULT_MODEL and local_files_only
        return tokenizer

    def build(arm, *, train_blocks, seed, tokenizer):
        assert train_blocks == 8 and seed == 17 and isinstance(tokenizer, _Tokenizer)
        return load_g2a_dataset(dataset_dir / f"{arm}.jsonl")

    def verify(data, *, arm, **kwargs):
        assert data.arm == arm
        seen[arm] = kwargs
        return data.provenance

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(
        from_pretrained=load)))
    monkeypatch.setattr(train, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(train, "build_g2a_training_datasets", build)
    monkeypatch.setattr(train, "verify_dataset_provenance", verify)
    args = ["--mode", "build-datasets", "--output-dir", str(tmp_path), "--seed", "17"]
    with pytest.raises(ValueError, match="locked G0"):
        train.main(args)
    assert not list(tmp_path.iterdir())
    pinned = train.LOCKED_G0_DIGESTS
    monkeypatch.setattr(train, "tokenizer_provenance", lambda tok: dict(pinned, tokenizer_kind="hf"))
    train.main(args)
    for arm in NEURAL_ARMS:
        assert seen[arm] == dict(expected_train_blocks=8, expected_sft_rows=2048, expected_pref_pairs=128,
                                 expected_tokenizer_sha256=pinned["tokenizer_sha256"],
                                 expected_chat_template_sha256=pinned["chat_template_sha256"],
                                 require_hf_tokenizer=True)
        assert load_g2a_dataset(train._bank_path(tmp_path, arm)).arm == arm


def test_training_binds_b0_to_both_row_hashes_and_update_budget(dataset_dir, tmp_path):
    bank_path = dataset_dir / f"{ARM}.jsonl"
    data = load_g2a_dataset(bank_path)
    bank = dict(dataset_sha256=data.dataset_sha256, preference_sha256=data.preference_sha256)
    report = dict(protocol=train.PROTOCOL, B0_CANARY_PASS=True, model_digests=train.LOCKED_G0_DIGESTS,
                  qualification_profile="scaled_8u", datasets={ARM: bank})
    path = tmp_path / "b0.json"
    path.write_text(json.dumps(report))
    options = dict(output_dir=tmp_path, dataset_path=bank_path, train_blocks=1, b0_report=path,
                   allow_unpinned_model=True, precision="fp32")
    sft = train.train_g2a_sft(ARM, bundle=_bundle(), **options)
    assert sft["target_rloo_updates"] == 8 and sft["qualification_profile"] == "scaled_8u"
    with pytest.raises(ValueError, match="budget disagrees"):
        train.train_g2a_rloo(ARM, bundle=_bundle(), rloo_updates=16, **options)
    with pytest.raises(ValueError, match="step_0 has a different"):
        train.train_g2a_rloo(ARM, bundle=_bundle(), rloo_updates=16, **dict(options, b0_report=None))
    for key in bank:
        path.write_text(json.dumps(dict(report, datasets={ARM: dict(bank, **{key: "0" * 64})})))
        for stage in (train.train_g2a_sft, train.train_g2a_rloo):
            with pytest.raises(ValueError, match="B0 did not certify"):
                stage(ARM, bundle=_bundle(), **options)
    path.write_text(json.dumps(dict(report, B0_CANARY_PASS=False)))
    with pytest.raises(ValueError, match="B0 did not certify"):
        train.train_g2a_sft(ARM, bundle=_bundle(), **options)


def test_tokenizer_and_generator_provenance_rechecked_for_training_and_b0(
        dataset_dir, tmp_path, sft_run):
    bundle = _bundle()
    bundle.tokenizer.chat_template = "different template"
    for stage in (train.train_g2a_sft, train.train_g2a_rloo):
        opts = dict(sft_adapter=sft_run[1]) if stage == train.train_g2a_rloo else {}
        with pytest.raises(ValueError, match="chat_template_sha256"):
            stage(ARM, bundle=bundle, output_dir=tmp_path, dataset_path=dataset_dir / f"{ARM}.jsonl",
                  train_blocks=1, allow_unpinned_model=True, **opts)
    for blocks, error in ((8, "train_blocks"), (1, "chat_template_sha256")):
        dummy = _bundle()
        dummy.tokenizer.chat_template = "different template"
        report = train.run_b0_canary(bundle=dummy, dataset_dir=dataset_dir, output_dir=tmp_path,
                                     train_blocks=blocks, allow_unpinned_model=True)
        assert report["B0_CANARY_PASS"] is False and error in report["error"]


def test_cli_routes_canary_replay_and_rloo_updates_and_rejects_cross_mode_flags(
        monkeypatch, tmp_path, capsys):
    seen = {}

    def run(**options):
        seen.update(options)
        return dict(B0_CANARY_PASS=True)

    monkeypatch.setattr(train, "run_b0_canary", run)
    monkeypatch.setattr(train, "train_g2a_rloo", run)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    common = ["--output-dir", str(tmp_path)]
    train.main(["--mode", "canary", *common, "--dataset-dir", str(tmp_path),
                "--replay-micro-batch-size", "3"])
    assert seen["replay_micro_batch_size"] == 3
    for updates in (8, 16):
        train.main(["--mode", "rloo", *common, "--rloo-updates", str(updates),
                    "--b0-report", str(tmp_path / "report.json")])
        assert seen["rloo_updates"] == updates and seen["b0_report"] == tmp_path / "report.json"
    for args in (["--mode", "sft", "--eval-batch-size", "2"],
                 ["--mode", "rloo", "--rloo-updates", "12"]):
        with pytest.raises(SystemExit) as exc:
            train.main([*common, *args])
        assert exc.value.code == 2 and "error" in capsys.readouterr().err


def _check_rollout_kl(monkeypatch, world, arm, episode, command, changed):
    """Run a real sampled world with just one candidate mutation in the target episode."""
    teacher = ArmTeacher(arm)
    text = json.dumps(command, separators=(",", ":"))

    def scripted_turns(bundle, sessions, **kwargs):
        turns = []
        for session in sessions:
            if session.ep.t < episode:
                action = teacher(session)
            elif session.ep.t == episode and session.model_decisions == 0:
                action = text
            else:
                action = '["A"]'
            turns.append(train.G2aGeneratedTurn("", action, (), (), (), "eos"))
        return turns

    monkeypatch.setattr(train, "_live_turns", scripted_turns)
    metrics, samples = train._rollout_group(_bundle(), arm, world, 2, .8, 0)
    assert metrics["illegal_actions"] == metrics["truncations"] == 0
    for trajectory, _ in samples:
        episodes = [d.t for d in trajectory]
        flags = [d.persistent for d in trajectory]
        i = episodes.index(episode)
        assert trajectory[i].turn.text == text and flags[i] is changed
        # The only nonzero KL term is in a later episode, after the target command.
        actor = [torch.tensor([float(t == H - 1)]) for t in episodes]
        suffix = train.detached_kl_suffix(actor, [torch.zeros(1)] * len(actor), episodes, flags)
        assert suffix[i].item() == float(changed)


@pytest.mark.parametrize("arm,op,changed", [
    ("flat_rl", "S", True), ("flat_rl", "E", True), ("flat_rl", "V", True),
    ("r1_tool", "I", False), ("r1_tool", "O", False),
    ("r1_tool", "P", True), ("r1_tool", "L", True), ("r1_tool", "R", True),
    ("r1_tool", "same_binding", False),
    ("hegel_o2o", "V", True), ("hegel_o2o", "I", True),
    ("graph_cache", "V", True), ("graph_cache", "I", True),
])
def test_real_rollout_kl_uses_bank_graph_and_environment_changes(monkeypatch, arm, op, changed):
    world = next(w for w in train.train_worlds(1) if w.motif == "or_preservation")
    ep = world.episodes[0].public()
    monitor = next(n for n in world.nodes if len(n.support_clauses) > 1)
    sensor = next(n for n in ep.nodes if n.node_id == ep.probes[0].node_id)
    client, key = int(monitor.node_id[1:]), int(sensor.node_id[1:])
    commands = {
        "S": ["S"], "E": ["E", key], "V": ["V", client], "I": ["I", client], "O": ["O", 0],
        "P": ["P", key, str(sensor.scale * ep.query + sensor.offset)],
        "L": ["L", key, str(sensor.scale), str(sensor.offset)],
        "R": ["R", client, 1 - monitor.initial_clause_idx],
        "same_binding": ["R", client, monitor.initial_clause_idx],
    }
    _check_rollout_kl(monkeypatch, world, arm, 0, commands[op], changed)


@pytest.mark.parametrize("arm,witness,changed", [
    ("graph_cache", False, True), ("graph_cache", True, False), ("hegel_o2o", True, True),
])
def test_real_rollout_kl_for_cache_invalidation_and_lift_witness(monkeypatch, arm, witness, changed):
    world = next(w for w in train.train_worlds(1)
                 if w.anti_transfer and w.episodes[w.reversal_at].exceptions)
    episode = world.reversal_at if witness else world.shift_at
    ep = world.episodes[episode]
    key = world.episodes[world.reversal_at].exceptions[0][0]
    index = next(i for i, p in enumerate(ep.probes)
                 if p.node_id == key and (p.query != ep.query) == witness)
    _check_rollout_kl(monkeypatch, world, arm, episode, ["O", index], changed)
