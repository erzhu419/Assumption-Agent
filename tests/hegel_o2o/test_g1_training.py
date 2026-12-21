"""Gate G1a CPU regression tests. No pretrained weights or model libraries needed."""

import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import _g1_model, _g1_training as training, train_rloo as rl, train_sft as sft
from hegel_o2o._g1_bridge import (
    _replay, build_precision_bridge, compare_precision_bridges, load_precision_bridge,
    run_precision_bridge,
)
from hegel_o2o._g1_objective import trajectory_backward, variable_length_rloo_loss
from hegel_o2o._g1_smoke import _fingerprint
from hegel_o2o._g1_training import weights_sha256
from hegel_o2o.canary import chunked_actor_logprobs_and_kl
from hegel_o2o.g1_data import (
    REGIMES, build_release_manifest, dev_families, save_release_manifest, training_families,
)
from hegel_o2o.g1_env import make_episode, make_family_spec, serialize_turn
from hegel_o2o.g1_eval import (
    InferenceProfile, evaluate, evaluate_arms, paired_family_bootstrap_ci, run_live_episode,
)
from hegel_o2o.manifest import Split, SplitCustodyError, parent_for_split
from hegel_o2o.reward_and_replay import (
    CONSTRAINTS, compute_rloo_advantages, update_dual_multipliers,
)


@pytest.mark.parametrize("normalizer", [1., 384.])
def test_81_group_ragged_utility_gradient(normalizer):
    rewards, lengths = (Fraction(), Fraction(3, 5), Fraction(1)), (10, 10, 1)
    x = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    first = torch.stack((x*0, x, x*0)).log_softmax(-1)
    ascent = 0.
    for actions in product(range(3), repeat=4):
        advantages = compute_rloo_advantages([rewards[a] for a in actions])
        tokens = [torch.cat((first[a:a+1], x.new_zeros(lengths[a]-1))) for a in actions]
        ascent -= variable_length_rloo_loss(
            tokens, tokens, advantages, length_normalizer=normalizer) / 81
    gradient, = torch.autograd.grad(ascent, x)
    assert gradient > 0 and abs(gradient.item() - 1 / (45 * normalizer)) < 1e-12


def test_reverse_kl_resets_only_at_trajectory_boundaries_and_detaches_reference():
    a = torch.tensor([-1., -3., -5.], requires_grad=True)
    r = torch.tensor([-2., -1., -12.], requires_grad=True)
    empty = torch.empty(0, requires_grad=True)
    loss = variable_length_rloo_loss(
        [(a[:1], a[1:2]), a[2:], empty], [r[:2], r[2:], []], [2., -1., 100.],
        kl_coef=.5, length_normalizer=1.)
    loss.backward()
    # Ratios (1,-2) and (7) imply independent future costs (-1,-2) and (7).
    torch.testing.assert_close(a.grad, torch.tensor([-2.5, -3., 4.5]) / 3)
    assert r.grad is None and empty.grad.numel() == 0
    with pytest.raises(ValueError):
        variable_length_rloo_loss([a], [r], [0.])
    with pytest.raises(ValueError):
        variable_length_rloo_loss([a, a], [r, r[:1]], [0., 0.])


def test_microbatch_matches_joint_multiturn_and_multigroup_gradients():
    model = _BridgeBundle()
    model.reference = model.reference.flip(0)
    _, scaler, _ = training.make_optimizer(model, 1e-4, 2)
    p = model.trainable["lora"]
    turns = [[([7], [2, 3]), ([9], [4])], [([0], [8])], [], [([3], [19, 201])]]
    full = 0.
    for shift in (0, 1):
        advantages = compute_rloo_advantages([0, 1, 2, 3 + shift])
        actor = [[model.score(*t) for t in row] for row in turns]
        ref = [[model.score(*t, reference=True) for t in row] for row in turns]
        full += variable_length_rloo_loss(actor, ref, advantages) / 2
        for row, adv in zip(turns, advantages):
            trajectory_backward(model, row, adv, scaler, divisor=8)
    assert (torch.autograd.grad(full, p)[0] - p.grad).abs().max() < 1e-6


class _Tokenizer:
    """A vocabulary of complete wire strings lets CPU tests sample real tool turns."""

    eos_token_id = 3
    probe = "p000"

    def encode(self, text, add_special_tokens=False):
        match = re.search(r"\b(p[0-9a-f]{3})[@:]", text)
        if match:
            self.probe = match[1]
        return [0, 1]

    def decode(self, ids, skip_special_tokens=False):
        probe = '<probe>{"query":{"name":"' + self.probe + '"}}</probe>'
        return "".join(("<abstain>{}</abstain>", probe, "invalid</commit>", "")[i] for i in ids)


class _TinyLM(torch.nn.Module):
    """A causal four-token actor with the same adapter and head API as the loader."""

    def __init__(self):
        super().__init__()
        self.lora = torch.nn.ModuleDict({name: torch.nn.Linear(4, 1, bias=False)
                                         for name in ("default", "reference")})
        with torch.no_grad():
            self.lora.default.weight.zero_()
        self.lora.reference.requires_grad_(False)
        self.active = "default"
        self.calls = []

    def get_base_model(self):
        return SimpleNamespace(base_model=self, get_output_embeddings=torch.nn.Identity)

    def set_adapter(self, name):
        self.active = name

    def forward(self, input_ids, use_cache, return_dict, past_key_values=None):
        self.calls.append((input_ids.shape[1], use_cache, past_key_values))
        values = self.lora[self.active].weight.expand(*input_ids.shape, 4)
        return SimpleNamespace(last_hidden_state=values, past_key_values=1 if use_cache else None)


def _tiny_model(*args, adapter=None, **kwargs):
    model = _TinyLM()
    return _g1_model.ModelBundle(
        model, {"lora.default.weight": model.lora.default.weight}, _Tokenizer(), {}, torch.float16,
        adapter, expected_manifest_digest=kwargs.get("expected_manifest_digest"),
        expected_stage=kwargs.get("expected_stage"))


def test_cached_decode_stops_exactly_on_wire_or_eos_and_replays_tokens(monkeypatch):
    model = _tiny_model()
    tokenizer = model.tokenizer
    tokenizer.decode = lambda ids, **kwargs: "".join(("<think></think>", "<abstain>{}",
                                                       "</abstain>")[i] for i in ids)
    choices = iter([0, 1, 2, 3])
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[next(choices)]]))
    turn, eos = [model.generate([dict(role="user", content="abc")]) for _ in range(2)]
    assert turn.actor_ids == (0, 1, 2) and turn.text.endswith("</abstain>")
    assert eos.actor_ids == (3,) and not eos.text
    assert turn.stop_reason == "wire_complete" and eos.stop_reason == "eos"
    assert model.model.calls == [(2, True, None), (1, True, 1), (1, True, 1), (2, True, None)]
    for sample in (turn, eos):
        logps = model.score(sample.prefix_ids, sample.actor_ids)
        assert torch.equal(logps, torch.tensor(sample.sampled_logprobs))
        assert not model.score(sample.prefix_ids, sample.actor_ids, reference=True).requires_grad
    assert model.model.training and model.model.active == "default"
    with pytest.raises(ValueError):
        model.generate([], max_new_tokens=385)


def test_decode_ignores_closing_tags_in_json_claim_and_reports_token_limit(monkeypatch):
    model = _tiny_model()
    chunks = ('<assume>{"claim":"do not </commit>', ' or </assume>', '","target_id":"h_1"}</assume>')
    model.tokenizer.decode = lambda ids, **kwargs: "".join(chunks[i] for i in ids)
    choices = iter([0, 1, 2, 0, 1])
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[next(choices)]]))
    messages = [dict(role="user", content="abc")]
    turn = model.generate(messages)
    assert turn.stop_reason == "wire_complete" and turn.text == "".join(chunks)
    assert turn.actor_ids == (0, 1, 2) and len(turn.sampled_logprobs) == 3
    limited = model.generate(messages, max_new_tokens=2)
    assert limited.stop_reason == "max_new_tokens" and limited.text == "".join(chunks[:2])
    assert limited.actor_ids == (0, 1)


def test_genuine_ties_no_resampling_and_group_accounting(monkeypatch):
    model = _tiny_model()
    monkeypatch.setattr(torch, "multinomial", lambda *args, **kw: torch.tensor([[0]]))
    spec = make_family_spec("D1", "aligned", split=Split.TRAIN)
    siblings = rl.sample_group(model, spec)
    assert len(model.model.calls) == len(siblings) == 4
    outcome = siblings[0].outcome
    assert all(s == siblings[0] for s in siblings)
    assert compute_rloo_advantages([s.outcome.net_utility for s in siblings]) == (0,) * 4
    outcomes = [outcome] * 4
    stats = rl.group_variance_breakdown([outcomes], [[0] * 4])
    assert stats == dict(frac_groups_semantic_diff=0., frac_groups_cost_only_diff=0.,
                         frac_groups_all_tied=1.)
    costly = replace(outcome, total_cost=outcome.total_cost + 1)
    semantic = replace(outcome, utilities={"checkout": 1})
    stats = rl.group_variance_breakdown([[outcome, costly], [outcome, semantic]],
                                        [[1, 2], [2, 3]])
    assert stats == dict(frac_groups_semantic_diff=.5, frac_groups_cost_only_diff=.5,
                         frac_groups_all_tied=0.)
    for split in (Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM):
        with pytest.raises(SplitCustodyError):
            rl.sample_group(model, make_family_spec("D1", "aligned", split=split))
    assert len(model.model.calls) == 4


def test_global_dual_is_frozen_and_skipped_with_overflow(monkeypatch):
    model = _tiny_model()
    opt = training.make_optimizer(model, 1e-3, 2)
    parameter = next(iter(model.trainable.values()))
    parents = training_families(build_release_manifest(17, 2, 0, 0))
    dual = dict.fromkeys(CONSTRAINTS.keys, Fraction(0))
    dual["unsupported_attempts"] = Fraction(499, 100)
    calls = []
    original = rl.compute_lagrangian_surrogate

    def inspect(j, g, frozen):
        assert frozen == dual
        with pytest.raises(TypeError):
            frozen["coverage_deficit"] = 2
        calls.append(g)
        return original(j, g, frozen)

    monkeypatch.setattr(rl, "compute_lagrangian_surrogate", inspect)
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[2]]))
    hook = parameter.register_hook(lambda g: torch.full_like(g, torch.inf))
    before = deepcopy(opt[2].state_dict())
    result, row = rl.rloo_update(model, parents, dual, *opt, dual_step_size=Fraction(1, 4))
    assert result == dual and not row["updated"] and row["frac_groups_all_tied"] == 1.
    assert not opt[0].state and opt[2].state_dict() == before and opt[1].get_scale() == 512
    hook.remove()
    result, row = rl.rloo_update(model, parents, dual, *opt, dual_step_size=Fraction(1, 4))
    assert row["updated"] and len(calls) == 16
    avg = {k: sum(g[k] for g in calls[-8:]) / 8 for k in dual}
    assert result == update_dual_multipliers(dual, avg, Fraction(1, 4))
    assert result["unsupported_attempts"] == 5 and result["coverage_deficit"] == Fraction(1, 4)
    assert dual["coverage_deficit"] == 0
    assert row["max_abs_sampling_replay_logprob_diff"] < 1e-6


def test_remote_overflow_skips_local_finite_step_and_resets_growth(monkeypatch):
    model = _tiny_model()
    optimizer, scaler, scheduler = training.make_optimizer(model, 1e-3, 4)
    p = next(iter(model.trainable.values()))
    scaler.scale(p.sum()).backward()
    assert training.optimizer_step(optimizer, scaler, scheduler)[0]
    assert scaler.state_dict()["_growth_tracker"] == 1
    before = p.detach().clone()

    def remote_overflow(flag, op):
        assert op == torch.distributed.ReduceOp.MAX and not flag.item()
        flag.fill_(1)

    monkeypatch.setattr(training, "world_size", lambda: 2)
    monkeypatch.setattr(training, "gather", lambda status: [status, None])
    monkeypatch.setattr(torch.distributed, "all_reduce", remote_overflow)
    scaler.scale(p.sum()).backward()
    success, norm = training.optimizer_step(optimizer, scaler, scheduler)
    assert not success and norm > 0 and torch.equal(before, p)
    assert scaler.get_scale() == 512 and scaler.state_dict()["_growth_tracker"] == 0
    assert scheduler.last_epoch == optimizer.state[p]["step"] == 1


def test_rloo_overflow_retries_same_parents_before_advancing(tmp_path, monkeypatch):
    release = build_release_manifest(7, 4, 0, 0)
    parents = list(training_families(release))
    args = rl._parse_args(["--allow-uninitialized-rloo", "--ckpt-dir", str(tmp_path),
                           "--groups-per-rank", "2", "--updates", "2", "--eval-steps", ""])
    model = _tiny_model()
    monkeypatch.setattr(model, "export", lambda *a, **kw: None)
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[0]]))
    first = iter([True])
    model.model.lora.default.weight.register_hook(
        lambda grad: torch.full_like(grad, torch.inf) if next(first, False) else grad)
    sample = rl.sample_group
    seen = []

    def record(bundle, spec, **kwargs):
        seen.append(spec)
        return sample(bundle, spec, **kwargs)

    monkeypatch.setattr(rl, "sample_group", record)
    result = rl.fit_rloo(model, release, args)
    assert seen == parents[:2] + parents
    assert result["overflow_count"] == 1
    assert [(m["updated"], m["step"], m["dataset_cursor"]) for m in result["history"]] == [
        (False, 0, 0), (True, 1, 2), (True, 2, 4)]
    assert torch.load(tmp_path / "latest.pt", weights_only=True)["dataset_cursor"] == 4


def _restart_step(model, optim):
    p = next(iter(model.trainable.values()))
    loss = ((p + random.random()) * torch.rand_like(p)).sum()
    optim[1].scale(loss).backward()
    assert training.optimizer_step(*optim)[0]


def _fresh_restart(path):
    model = _tiny_model()
    optim = training.make_optimizer(model, 1e-3, 4)
    state = training.load_checkpoint(path, model, *optim, manifest_digest="release")
    assert state["epoch"] == 3 and state["dataset_cursor"] == 19
    dual = state["dual_multipliers"]
    assert dual == dict.fromkeys(CONSTRAINTS.keys, Fraction(2, 7))
    print(_fingerprint(model, optim, state["global_step"], 19, dual))
    _restart_step(model, optim)
    print(_fingerprint(model, optim, 2, 20, dual))


def test_full_state_new_interpreter_restart_and_digest_checks(tmp_path):
    training.seed_all(912)
    model = _tiny_model()
    optim = training.make_optimizer(model, 1e-3, 4)
    _restart_step(model, optim)
    path = tmp_path / "checkpoint.pt"
    dual = dict.fromkeys(CONSTRAINTS.keys, Fraction(2, 7))
    training.save_checkpoint(path, model, *optim, manifest_digest="release", epoch=3,
                             global_step=1, dataset_cursor=19, dual_multipliers=dual)
    first = _fingerprint(model, optim, 1, 19, dual)
    _restart_step(model, optim)
    second = _fingerprint(model, optim, 2, 20, dual)
    script = "import runpy,sys; runpy.run_path(sys.argv[1])['_fresh_restart'](sys.argv[2])"
    output = subprocess.check_output(
        [sys.executable, "-B", "-W", "error", "-c", script, __file__, path],
        cwd=Path(__file__).resolve().parents[2], text=True)
    assert output.splitlines() == [first, second] and first != second
    with pytest.raises(SplitCustodyError):
        training.load_checkpoint(path, model, *optim, manifest_digest="wrong")
    model.model.lora.reference.weight.data.fill_(1.)
    with pytest.raises(ValueError, match="reference"):
        training.load_checkpoint(path, model, *optim, manifest_digest="release")
    loaded = _tiny_model(adapter=path)
    assert weights_sha256(loaded.trainable) == loaded.verify_reference()
    assert loaded.reference_sha256 == torch.load(path, weights_only=True)["adapter_sha256"]


def test_adapter_directory_requires_metadata_and_validates_weights(tmp_path, monkeypatch):
    bundle = _tiny_model()
    bundle.digests = {"snapshot_sha256": "a" * 64}
    with torch.no_grad():
        bundle.model.lora.default.weight.fill_(1.)
    raw = {"lora.weight": bundle.model.lora.default.weight.detach().clone()}
    monkeypatch.setattr(bundle.model, "save_pretrained", lambda *a, **kw: None, raising=False)
    monkeypatch.setitem(sys.modules, "safetensors.torch",
                        SimpleNamespace(load_file=lambda path, device: raw))
    trainable = _tiny_model().trainable

    def load():
        return _g1_model._load_adapter(tmp_path, trainable, bundle.digests,
                                       expected_stage="sft", expected_manifest_digest="release")

    with pytest.raises(ValueError, match="g1_adapter.json"):
        _g1_model._load_adapter(tmp_path, trainable, bundle.digests)
    bundle.export(tmp_path, stage="sft", manifest_digest="release")
    path = tmp_path / "g1_adapter.json"
    stamp = json.loads(path.read_text())
    assert stamp == dict(stage="sft", manifest_digest="release", digests=bundle.digests,
                         adapter_sha256=weights_sha256(bundle.trainable))
    for key, value, error in (("stage", "rloo", "stage"), ("manifest_digest", "other", "manifest"),
                              ("digests", {}, "backbone"), ("adapter_sha256", None, "SHA-256")):
        path.write_text(json.dumps({**stamp, key: value}))
        with pytest.raises(ValueError, match=error):
            load()
        assert not trainable["lora.default.weight"].count_nonzero()
    path.write_text(json.dumps(stamp))
    assert load() == weights_sha256(trainable) == stamp["adapter_sha256"]


def test_rloo_cli_requires_sft_and_checks_checkpoint_provenance(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        rl._parse_args(["--mode", "train"])
    assert exc.value.code == 2 and "--sft-adapter" in capsys.readouterr().err
    adapter = tmp_path / "sft.pt"
    for mode in ("ddp-smoke", "precision-bridge"):
        assert rl._parse_args(["--mode", mode]).sft_adapter is None
        assert rl._parse_args(["--mode", mode, "--sft-adapter", str(adapter)]).sft_adapter == adapter

    release = build_release_manifest(0, 1, 0, 0)
    save_release_manifest(release, tmp_path / "manifest.json")
    monkeypatch.setattr(rl, "load_model", _tiny_model)
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(rl, "fit_rloo", lambda bundle, manifest, args: {"loaded": True})
    bundle = _tiny_model()
    optim = training.make_optimizer(bundle, .01, 1)
    argv = ["--ckpt-dir", str(tmp_path), "--sft-adapter", str(adapter)]
    for stage, digest, error in (("sft", "wrong", "manifest"),
                                 ("rloo", release.manifest_digest(), "stage"),
                                 ("sft", release.manifest_digest(), None)):
        training.save_checkpoint(adapter, bundle, *optim, stage=stage, manifest_digest=digest,
                                 global_step=1, epoch=1, dataset_cursor=0)
        if error:
            with pytest.raises(ValueError, match=error):
                rl.main(argv)
        else:
            rl.main(argv)
            assert json.loads((tmp_path / "rloo_summary.json").read_text())["loaded"]


class _SFTTokenizer:
    chat_template = "test"
    eos_token_id = 256

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, rows, *, tokenize, add_generation_prompt):
        assert not tokenize
        prefix = f"U:{rows[0]['content']}\nA:"
        return prefix if add_generation_prompt else prefix + rows[1]["content"] + chr(256) + "\n"


def _sft_row(**kwargs):
    meta = dict(split="train", parent_id=parent_for_split("sft", Split.TRAIN))
    return dict(turn_metadata={**meta, **kwargs},
                prompt_messages=[dict(role="user", content="prompt")],
                assistant_wire_action="<abstain></abstain>")


def test_sft_chat_template_eos_mask_and_dense_gradients():
    tokenizer = _SFTTokenizer()
    example, student = [sft.tokenize_sft_row(_sft_row(student=s), tokenizer)
                        for s in (False, True)]
    assert example.prefix_ids == tuple(map(ord, "U:prompt\nA:"))
    assert example.actor_ids == (*map(ord, "<abstain></abstain>"), 256)
    assert sum(example.actor_mask) == len(example.actor_ids)
    assert not any(student.actor_mask)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        ids = torch.tensor([example.prefix_ids + example.actor_ids] * 2)
        mask = torch.tensor([example.actor_mask, student.actor_mask])[:, 1:]
        hidden = torch.randn(2, ids.size(1) - 1, 3, requires_grad=True)
        head = torch.nn.Linear(3, 257)
        logps, _ = chunked_actor_logprobs_and_kl(
            hidden, head, ids[:, 1:], mask, temperature=1.0)
        dense = torch.nn.functional.cross_entropy(head(hidden)[mask], ids[:, 1:][mask])
        actual = -logps.mean()
        torch.testing.assert_close(actual, dense)
        inputs = (hidden, *head.parameters())
        grads = torch.autograd.grad(actual, inputs)
        assert not grads[0][~mask].count_nonzero()
        assert (grads[0][mask].abs().sum(-1) > 0).all()
        for a, b in zip(grads, torch.autograd.grad(dense, inputs)):
            assert (a - b).abs().max().item() < 1e-5


def test_qwen_completed_turn_thinking_envelope_never_enters_actor_tokens():
    wire = "<abstain>{}</abstain>"
    renders = []

    class QwenTokenizer(_Tokenizer):
        chat_template = "qwen3"

        def apply_chat_template(self, rows, *, tokenize, add_generation_prompt):
            assert not tokenize
            renders.append(add_generation_prompt)
            prefix = f"<|im_start|>user\n{rows[0]['content']}<|im_end|>\n<|im_start|>assistant\n"
            if add_generation_prompt:
                return prefix
            return prefix + "<think>\n\n</think>\n\n" + rows[1]["content"] + "<|im_end|>\n"

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            if text == wire:
                return [0]
            if text == wire + "<|im_end|>":
                return [0, self.eos_token_id]
            return list(text.encode())

    model = _tiny_model()
    model.tokenizer = tokenizer = QwenTokenizer()
    spec = make_family_spec("D3", "confounded", split=Split.TRAIN)
    state = make_episode(spec).public_state()
    messages, action, sizes = serialize_turn(state, wire, tokenizer)
    row = dict(_sft_row(parent_id=spec.parent_id), prompt_messages=messages,
               assistant_wire_action=action)
    example = sft.tokenize_sft_row(row, tokenizer)
    live = model.generate(messages, greedy=True)
    turns, _ = _replay(spec, {"prefix": messages[0]["content"]}, [wire], tokenizer)
    assert renders and all(renders)
    assert live.prompt.endswith("<|im_start|>assistant\n") and "<think>" not in live.prompt
    assert example.prefix_ids == live.prefix_ids == tuple(live.prompt.encode())
    assert live.text == wire and live.stop_reason == "wire_complete"
    assert example.actor_ids == live.actor_ids + (tokenizer.eos_token_id,) == (0, 3)
    assert turns == [(example.prefix_ids, example.actor_ids)]
    n = len(live.prefix_ids)
    assert sizes == dict(prefix_tokens=n, actor_tokens=2, total_tokens=n + 2)
    assert example.actor_mask == (False,) * n + (True, True)
    terminated = dict(row, assistant_wire_action=wire + "<|im_end|>")
    assert sft.tokenize_sft_row(terminated, tokenizer) == example
    with pytest.raises(ValueError, match="token budget"):
        serialize_turn(state, "y" * 384, tokenizer)

    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss, tokens = sft._backward_batch(model, scaler, [example], sft._parse_args([]))
    assert tokens == 2 and loss == pytest.approx(torch.log(torch.tensor(4.)).item())
    torch.testing.assert_close(model.model.lora.default.weight.grad,
                               torch.tensor([[-.25, .25, .25, -.25]]))


def test_sft_enforces_split_and_every_token_bound_including_eos():
    tokenizer = _SFTTokenizer()
    for meta in (dict(split="dev"), dict(parent_id=parent_for_split("dev", Split.DEV))):
        with pytest.raises(SplitCustodyError):
            sft.tokenize_sft_row(_sft_row(**meta), tokenizer)
    tokenizer.chat_template = None
    for p, a in ((1153, 1), (1, 384), (1152, 384)):
        row = _sft_row(student=True)
        row["prompt_messages"][0]["content"] = "x" * p
        row["assistant_wire_action"] = "y" * a
        with pytest.raises(ValueError, match="token"):
            sft.tokenize_sft_row(row, tokenizer)
    row["assistant_wire_action"] = "y" * 383
    assert len(sft.tokenize_sft_row(row, tokenizer).actor_mask) == 1536


class _SFTBundle:
    device = torch.device("cpu")
    dtype = torch.float32
    tokenizer = _SFTTokenizer()
    digests = {"snapshot_sha256": "a" * 64}

    def __init__(self, *args, **kwargs):
        self.model = torch.nn.Module()
        self.model.actor = torch.nn.Parameter(torch.linspace(-1, 1, 257))
        self.trainable = dict(self.model.named_parameters())
        self.reference = torch.zeros(257, requires_grad=True)

    def no_sync(self):
        return nullcontext()

    def score(self, prefix_ids, actor_ids, *, temperature, reference=False):
        assert temperature == 1.0
        logits = self.reference if reference else self.model.actor
        return logits.log_softmax(0)[list(actor_ids)]

    def verify_reference(self):
        assert self.reference.grad is None
        return sft.training.weights_sha256({"reference": self.reference})

    def export(self, path, *, stage, manifest_digest):
        assert stage == "sft" and manifest_digest == torch.load(
            path.parent / "latest.pt", weights_only=True)["manifest_digest"]
        path.mkdir()
        torch.save(self.trainable, path / "tiny.pt")


def test_sft_design_b_two_backwards_match_joint_preference_and_token_ce():
    bundle = _SFTBundle()
    args = sft._parse_args(["--design-b-weight", "1.7", "--beta-dpo", "0.4"])
    chosen = sft.tokenize_sft_row(_sft_row(), bundle.tokenizer)
    other = replace(chosen, actor_ids=(11, 33))
    student = sft.tokenize_sft_row(_sft_row(student=True), bundle.tokenizer)
    batch = [replace(chosen, rejected_ids=(3, 11, 77)), other, student]
    _, scaler, _ = sft.training.make_optimizer(bundle, 1e-4, 1)
    assert sft._backward_batch(bundle, scaler, [student], args) == (0., 0)
    assert bundle.model.actor.grad is None
    value, tokens = sft._backward_batch(bundle, scaler, batch, args)
    assert tokens == len(chosen.actor_ids) + 2
    actor = bundle.model.actor.log_softmax(0)
    ref = bundle.reference.log_softmax(0)
    a, b = list(chosen.actor_ids), list(batch[0].rejected_ids)
    margin = (actor[a] - ref[a]).sum() - (actor[b] - ref[b]).sum()
    expected = (-(actor[a].sum() + actor[[11, 33]].sum()) / tokens
                - 1.7 * torch.nn.functional.logsigmoid(0.4 * margin) / 384)
    torch.testing.assert_close(bundle.model.actor.grad,
                               torch.autograd.grad(expected, bundle.model.actor)[0])
    assert value == pytest.approx(expected.item())
    assert bundle.reference.grad is None
    live = sft.design_b_preference_loss(actor[a], actor[b], ref[a], ref[b])
    assert torch.autograd.grad(live, bundle.reference, allow_unused=True) == (None,)


def test_sft_cli_student_design_b_and_mid_epoch_restart(tmp_path, monkeypatch):
    release = build_release_manifest(1, 3, 1, 1)
    path = tmp_path / "manifest.json"
    save_release_manifest(release, path)
    monkeypatch.setattr(sft, "load_model", _SFTBundle)
    monkeypatch.setattr(sft.training, "device", lambda: torch.device("cpu"))
    save = sft.training.save_checkpoint
    first = tmp_path / "first.pt"

    def keep_first(output, *args, **kwargs):
        save(output, *args, **kwargs)
        if kwargs["global_step"] == 1:
            shutil.copyfile(output, first)

    monkeypatch.setattr(sft.training, "save_checkpoint", keep_first)
    argv = ["--manifest-path", str(path), "--manifest-digest", release.manifest_digest(),
            "--grad-accum-steps", "3", "--epochs", "2", "--student-prefix-turns", "1",
            "--save-steps", "1", "--warmup-steps", "1", "--design-b-weight", "0.2"]
    a, b = tmp_path / "a", tmp_path / "b"
    sft.main([*argv, "--ckpt-dir", str(a)])
    sft.main([*argv, "--ckpt-dir", str(b), "--resume-from", str(first)])
    summary = json.loads((a / "sft_summary.json").read_text())
    assert summary == json.loads((b / "sft_summary.json").read_text())
    assert summary["manifest_digest"] == release.manifest_digest()
    assert summary["config"]["masked_student_rows"] == 3
    assert 0 < summary["config"]["design_b_pairs"] <= 256
    assert summary["steps"] == len(summary["loss_curve"]) > 1 and summary["tokens"] > 0
    left, right = [torch.load(d / "final_adapter/tiny.pt", weights_only=True)["actor"]
                   for d in (a, b)]
    assert torch.equal(left, right) and not torch.equal(left, _SFTBundle().model.actor)


class _BridgeTokenizer:
    chat_template = None

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class _BridgeBundle:
    tokenizer = _BridgeTokenizer()
    dtype = torch.float32
    device = torch.device("cpu")
    no_sync = staticmethod(nullcontext)
    digests = {}

    def __init__(self):
        self.reference = torch.linspace(-1, 1, 256)
        self.trainable = {"lora": torch.nn.Parameter(self.reference.clone())}

    def verify_reference(self):
        return weights_sha256({"lora": self.reference})

    def score(self, prefix, actor, *, reference=False, temperature=0.8):
        weights = self.reference if reference else self.trainable["lora"]
        return (weights / temperature).log_softmax(0)[list(actor)]


def test_bridge_fixture_is_balanced_and_frozen(tmp_path):
    manifest = build_release_manifest(21, 48, 1, 0)
    path = tmp_path / "fixture.json"
    data = build_precision_bridge(manifest, path)
    assert data == load_precision_bridge(manifest, path) == build_precision_bridge(manifest)
    rows = data["prefixes"]
    assert len(rows) == len({r["parent_id"] for r in rows}) == 32
    assert {r["split"] for r in rows} == {Split.TRAIN.value}
    assert all(len(row["continuations"]) == 4 for row in rows)
    assert {r["regime"] for r in rows} == {r for regimes in REGIMES.values() for r in regimes}
    for start in range(0, 32, 8):
        assert sorted(Counter(row["domain"] for row in rows[start:start+8]).values()) == [2, 3, 3]
    for split in (Split.DEV, Split.LOCKED_PILOT, Split.CONFIRM):
        with pytest.raises(SplitCustodyError):
            build_precision_bridge(manifest, split=split)
    with pytest.raises(SplitCustodyError):
        load_precision_bridge(build_release_manifest(22, 48, 1, 0), path)
    rows[0]["continuations"][1].append("<abstain>{}</abstain>")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest mismatch"):
        load_precision_bridge(manifest, path)
    rows[0]["parent_id"] = manifest.families[-1].parent_id
    path.write_text(json.dumps(data))
    with pytest.raises(SplitCustodyError):
        load_precision_bridge(manifest, path)


def test_bridge_exact_repeat_and_comparison(tmp_path):
    manifest = build_release_manifest(23, 32, 0, 0)
    path = tmp_path / "bridge.json"
    a, b = (run_precision_bridge(manifest, path, _BridgeBundle(), updates=2) for _ in range(2))
    assert a == b and not any(compare_precision_bridges(a, b).values())
    assert a["overflow_count"] == 0
    first, second = a["updates"]
    for step in (first, second):
        assert step["grad_norm"] > 0 and step["param_delta_l2"] >= step["param_delta_max"] > 0
        assert len(step["trajectories"]) == 32
        assert any(r["actor_logprobs"] != r["post_update_probe_logprobs"]
                   for r in step["trajectories"])
    assert all(r["kl"] == 0 for r in first["trajectories"])
    assert any(r["kl"] != 0 for r in second["trajectories"])
    other = deepcopy(b)
    step = other["updates"][1]
    step["grad_norm"] += 1.
    step["param_delta_max"] += 2.
    last = step["trajectories"][-1]
    last["actor_logprobs"][-1] += .25
    last["kl"] += .5
    deltas = compare_precision_bridges(a, other)
    assert deltas["max_abs_actor_logprob_diff"] == .25
    assert deltas["max_abs_kl_diff"] == .5
    assert deltas["max_abs_grad_norm_diff"] == pytest.approx(1.)
    assert deltas["max_abs_param_delta_max_diff"] == pytest.approx(2.)
    last["tokens_sha256"] = "different"
    with pytest.raises(ValueError, match="tokens_sha256"):
        compare_precision_bridges(a, other)

    # A single overflow changes subsequent dual advantages. The later finite
    # norms and every matched mask remain comparable across the two reports.
    fp16 = _BridgeBundle()
    fp16.dtype = torch.float16
    first_call = iter([True])
    fp16.trainable["lora"].register_hook(
        lambda grad: torch.full_like(grad, torch.inf) if next(first_call, False) else grad)
    skipped = run_precision_bridge(manifest, path, fp16, updates=2)
    assert skipped["updates"][0]["param_delta_l2"] == 0
    assert skipped["updates"][0]["grad_norm"] is None
    assert skipped["updates"][1]["param_delta_l2"] > 0
    deltas = compare_precision_bridges(a, skipped)
    assert deltas["overflow_count_diff"] == deltas["overflow_step_mismatches"] == 1
    assert deltas["unavailable_grad_norm_steps"] == 1
    assert deltas["max_abs_grad_norm_diff"] is not None
    assert deltas["max_abs_advantage_diff"] > 0


def test_eval_public_arms_disaggregated_and_raw_traces():
    manifest = build_release_manifest(11, 2, 18, 1)
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        report = evaluate_arms(manifest, ("reference", "live_scheduler"), output_dir=tmp)
        assert json.loads((Path(tmp) / "eval_summary.json").read_text()) == report
        rows = [json.loads(line) for line in (Path(tmp) / "raw_traces.jsonl").read_text().splitlines()]
    assert report["split"] == "dev" and len(rows) == 36
    paired = []
    for arm, metrics in report["arms"].items():
        traces = [row for row in rows if row["arm"] == arm]
        paired.append(traces)
        assert {row["parent_id"] for row in traces} == {s.parent_id for s in dev_families(manifest)}
        assert all(row["split"] == "dev" for row in traces)
        assert set(metrics["per_domain"]) == {"D1", "D2", "D3"}
        assert set(metrics["per_regime"]) == {s.regime for s in dev_families(manifest)}
        assert metrics["parse_rate"] == metrics["exec_rate"] == 1
        assert metrics["demand_swap_crossover"] == metrics["xor_complement_accuracy"] == 1
        assert metrics["demand_swap_crossover_n"] == sum("demand_swap" in row for row in traces)
        assert metrics["episodes"] == 18
        assert metrics["mean_net_utility"] == pytest.approx(
            sum(Fraction(r["outcome"]["net_utility"]) for r in traces) / len(traces))
        assert metrics["coverage_rate"] == 1 and metrics["mean_cost"] > 0
        assert 0 < metrics["lift_admitted_rate"] <= metrics["lift_attempted_rate"] < 1
        for verb, stats in metrics["mechanism_activations"].items():
            counts = [row["outcome"]["mechanism_activations"][verb] for row in traces]
            assert sum(counts) == stats["total"]
            assert stats["active_episode_fraction"] == sum(n > 0 for n in counts) / 18
        for row in traces:
            for turn in row["turns"]:
                assert turn["raw_output"] == turn["executed_wire_action"]
                assert turn["prompt"].startswith(row["domain"]) and row["parent_id"] not in turn["prompt"]
    assert list(paired_family_bootstrap_ci(*paired)) == report["paired_family_bootstrap_ci"][
        "reference - live_scheduler"]


def test_eval_paired_ci_samples_parents_with_equal_weight():
    a = {"many": [1, 1, 1], "one": [0]}
    b = {"one": [1], "many": [0, 0, 0]}
    assert paired_family_bootstrap_ci(a, b, 200, 5) == (0, -1, 1)
    assert paired_family_bootstrap_ci(a, a) == (0, 0, 0)
    with pytest.raises(ValueError):
        paired_family_bootstrap_ci(a, {"many": 0})


def test_eval_strict_custody_even_for_relabelled_families():
    manifest = build_release_manifest(5, 1, 1, 1, confirm_count=1)
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        for split in (Split.TRAIN, Split.LOCKED_PILOT, Split.CONFIRM, Split.SEALED_D4):
            with pytest.raises(SplitCustodyError):
                evaluate(manifest, output_dir=tmp, split=split)
            if split in (Split.LOCKED_PILOT, Split.CONFIRM):
                result = evaluate(manifest, output_dir=tmp, split=split, allow_locked_pilot=True)
                assert result["split"] == split.value and result["episodes"] == 1
            else:
                with pytest.raises(SplitCustodyError):
                    evaluate(manifest, output_dir=tmp, split=split, allow_locked_pilot=True)
    with pytest.raises(SplitCustodyError):
        run_live_episode(replace(dev_families(manifest)[0], split=Split.TRAIN), None, split=Split.TRAIN)


def test_eval_neural_arms_share_profile_and_keep_raw_failures():
    import torch

    manifest = build_release_manifest(3, 0, 1, 0)
    profile = InferenceProfile(seed=250, greedy=False, temperature=.75, max_new_tokens=100)
    calls = []
    abstain = "<abstain>{}</abstain>"

    def generate(messages, *, temperature, greedy, max_new_tokens, generator, frozen, allow_mem,
                 allow_short_schema):
        prompt = messages[0]["content"]
        assert allow_mem == prompt.startswith("Use flat memory")
        assert allow_short_schema == prompt.startswith(("Use flat memory", "Check your plan"))
        assert (temperature, greedy, max_new_tokens) == (.75, False, 100)
        calls.append((prompt, generator.initial_seed(), frozen))
        raw = abstain if frozen else "invalid"
        if prompt.startswith("Check"):
            raw = "<think>done</think>" + raw
        if prompt.startswith("Reason"):
            raw = "<reason>done</reason>" + raw
        return SimpleNamespace(prompt="chat:" + prompt, text=raw, actor_ids=tuple(raw.encode()),
                               stop_reason="wire_complete" if frozen else "eos")

    model = SimpleNamespace(tokenizer=None, generate=generate, device="cpu", dtype="test", digests={},
                            adapter_arm="hegel_o2o", trainable={"p": torch.ones(1)})
    arms = ("frozen_hegel_tree", "hegel_o2o", "base_cot", "standard_r1", "flat_memory")
    before = torch.get_rng_state()
    with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        model.adapter_path = Path(tmp)
        training.write_json(model.adapter_path / "g1_adapter.json", dict(
            stage="sft", manifest_digest=manifest.manifest_digest(),
            adapter_sha256=weights_sha256(model.trainable)))
        report = evaluate_arms(manifest, arms, model=model, profile=profile, output_dir=tmp)
        traces = [json.loads(line) for line in (Path(tmp) / "raw_traces.jsonl").read_text().splitlines()]
    assert torch.equal(before, torch.get_rng_state())
    assert calls[0][:2] == calls[1][:2] and calls[0][2] and not calls[1][2]
    assert " p=" in calls[0][0] and " p=" not in calls[-1][0]
    assert all(t["turns"][0]["prompt"].startswith("chat:") for t in traces)
    assert traces[1]["turns"][0]["raw_output"] == "invalid"
    assert traces[1]["turns"][0]["stop_reason"] == "eos"
    assert traces[1]["turns"][0]["executed_wire_action"] is None
    assert report["arms"]["hegel_o2o"]["mean_unsupported_attempts"] == 1
    assert report["arms"]["hegel_o2o"]["exec_rate"] == report["arms"]["hegel_o2o"]["parse_rate"] == 0
    assert traces[3]["turns"][0]["raw_output"].startswith("<think>")
    for row in traces:
        if row["arm"] != "hegel_o2o":
            assert row["turns"][0]["executed_wire_action"] == abstain
            assert row["outcome"]["total_cost"] == "1/10"


def test_eval_live_wire_errors_and_turn_limit_are_scored():
    spec = make_family_spec("D1", "aligned", split=Split.DEV)
    outcome, turns = run_live_episode(
        spec, lambda state, messages: '<probe>{"query":{"name":"bad"}}</probe>')
    assert len(turns) == 1 and outcome.parse_ok and not outcome.exec_ok
    assert outcome.total_cost == Fraction(1, 10) and outcome.violations["unsupported_attempts"] == 1
    outcome, _ = run_live_episode(
        spec, lambda state, messages: '<probe>{"query":{"name":"' + state.probes[0].handle + '"}}</probe>',
        max_turns=1)
    assert outcome.truncated and not outcome.immediate_valid and outcome.violations["coverage_deficit"]


def test_locked_loader_precision_snapshot_and_dtype_census(monkeypatch):
    # Exercise the production checks around the existing G0 loader offline.
    fake_device = torch.device("cuda", 0)
    monkeypatch.setattr(_g1_model, "device", lambda: fake_device)
    monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: True)
    assert _g1_model.compute_dtype(fake_device) == torch.float16
    with pytest.raises(ValueError):
        _g1_model.compute_dtype(fake_device, "bf16")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 6))
    assert _g1_model.compute_dtype(fake_device) == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation: False)
    assert _g1_model.compute_dtype(fake_device) == torch.float16
    digests, tokenizer, layer = _stub_qlora(monkeypatch)
    bundle = _g1_model.load_model(expected_digests=digests)
    assert bundle.tokenizer is tokenizer and bundle.verify_reference() == weights_sha256(bundle.trainable)
    layer.compute_dtype = torch.float32
    with pytest.raises(RuntimeError, match="compute precision"):
        bundle.score([1, 0], [1])
    with pytest.raises(ValueError, match="reference"):
        _g1_model.load_model(expected_digests=dict(digests, reference_sha256="a"*64))
    with pytest.raises(ValueError, match="SHA-256"):
        _g1_model.load_model(expected_digests=dict(digests, tokenizer_sha256="1"*64))
    layer.weight = layer.weight.float()
    with pytest.raises(RuntimeError):
        _g1_model.load_model()


def _stub_qlora(monkeypatch):
    """Use the CPU actor to exercise the production adapter loader offline."""
    monkeypatch.setattr(torch.cuda, "manual_seed", lambda seed: None)
    fork = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: fork(devices=[]))
    digests = dict.fromkeys(rl.canary.G0_DIGESTS, "0"*64)
    tokenizer = _Tokenizer()
    layer = SimpleNamespace(weight=torch.tensor([0], dtype=torch.uint8), compute_dtype=torch.float16)

    def prepare(args, report, local, dtype):
        assert (args.model, args.lora_r, args.lora_alpha) == (rl.canary.DEFAULT_MODEL, 16, 32)
        census = {k: dict(parameters=100000000, trainable_parameters=0)
                  for k in ("torch.uint8", "torch.float16", "torch.float32")}
        census["torch.float32"]["trainable_parameters"] = 33030144
        report.update(digests, post_peft=census, qwen3_4b=True)
        m = _TinyLM()
        return m, {"lora.default.weight": m.lora.default.weight}, tokenizer, [layer]

    monkeypatch.setattr(rl.canary, "_prepare_qlora", prepare)
    return digests, tokenizer, layer


def test_no_tokens_do_not_trigger_adam_decay_or_dual_update(monkeypatch):
    bundle = _tiny_model()
    opt = training.make_optimizer(bundle, .01, 2)
    monkeypatch.setattr(bundle.tokenizer, "encode", lambda *a, **kw: list(range(2000)))
    parents = training_families(build_release_manifest(0, 1, 0, 0))
    dual = dict.fromkeys(CONSTRAINTS.keys, Fraction())
    next_dual, result = rl.rloo_update(bundle, parents, dual, *opt)
    assert not result["tokens"] and not result["updated"] and result["trajectories"] == 4
    assert dual == next_dual and not opt[0].state and opt[2].last_epoch == 0


def test_rloo_cli_train_dev_selection_progress_and_mid_run_restart(tmp_path, monkeypatch, capsys):
    release = build_release_manifest(2, 4, 2, 1)
    path = tmp_path / "manifest.json"
    save_release_manifest(release, path)

    def save_export(self, path, **kw):
        assert kw["selected_adapters"] == ["default"] and not kw["save_embedding_layers"]
        path.mkdir(parents=True)
        torch.save(self.lora.default.weight.detach(), path / "tiny.pt")

    monkeypatch.setattr(rl, "load_model", _tiny_model)
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(_TinyLM, "save_pretrained", save_export, raising=False)
    save = training.save_checkpoint
    first = tmp_path / "first.pt"

    def keep_first(output, *args, **kwargs):
        save(output, *args, **kwargs)
        if kwargs["global_step"] == 1:
            shutil.copyfile(output, first)

    monkeypatch.setattr(training, "save_checkpoint", keep_first)
    argv = ["--allow-uninitialized-rloo", "--manifest-path", str(path),
            "--manifest-digest", release.manifest_digest(),
            "--groups-per-rank", "2", "--updates", "2", "--save-steps", "1",
            "--eval-steps", "0,2", "--max-turns", "4"]
    a, b = tmp_path / "a", tmp_path / "b"
    rl.main([*argv, "--ckpt-dir", str(a)])
    progress = [json.loads(line.removeprefix("SCHEDULEURM_PROGRESS "))
                for line in capsys.readouterr().out.splitlines()]
    assert [p["step"] for p in progress] == [1, 2]
    assert [p["dataset_cursor"] for p in progress] == [2, 4]
    rl.main([*argv, "--ckpt-dir", str(b), "--resume-from", str(first)])
    summary = json.loads((a / "rloo_summary.json").read_text())
    assert summary == json.loads((b / "rloo_summary.json").read_text())
    assert summary["history"] == progress
    for folder in ("step_0/adapter", "step_2/adapter", "final_adapter"):
        stamp = json.loads((a / folder / "g1_adapter.json").read_text())
        assert stamp["stage"] == "rloo" and stamp["manifest_digest"] == release.manifest_digest()
    for step in (0, 2):
        evaluation = json.loads((a / f"step_{step}/eval_summary.json").read_text())
        assert evaluation["episodes"] == 2 and evaluation["split"] == "dev"
    left, right = [torch.load(d / "final_adapter/tiny.pt", weights_only=True) for d in (a, b)]
    assert torch.equal(left, right) and left.abs().max() > 0
    with pytest.raises(SplitCustodyError):
        rl._parents(build_release_manifest(0, 0, 1, 1))


def test_bridge_cli_and_single_rank_smoke_failure_reporting(tmp_path, monkeypatch):
    release = build_release_manifest(0, 32, 1, 0)
    save_release_manifest(release, tmp_path / "manifest.json")
    monkeypatch.setattr(rl, "load_model", lambda *a, **kw: _BridgeBundle())
    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    monkeypatch.setenv("SCHEDULEURM_NODE", "node007")
    rl.main(["--mode", "precision-bridge", "--ckpt-dir", str(tmp_path)])
    report = json.loads((tmp_path / "precision_bridge_node007_float32.json").read_text())
    assert len(report["updates"][0]["trajectories"]) == 32
    with pytest.raises(ValueError, match="two ranks"):
        rl.main(["--mode", "ddp-smoke", "--ckpt-dir", str(tmp_path)])
    assert json.loads((tmp_path / "ddp_smoke_report.json").read_text())["passed"] is False


if __name__ == "__main__":
    # Optional real multi-process integration. Launch this file under torchrun
    # with PYTHONPATH=. and --ckpt-dir PATH. No CUDA or HF models are loaded.
    torch.set_num_threads(1)
    training.device = lambda: torch.device("cpu")
    rl.load_model = _tiny_model
    rl.main(["--mode", "ddp-smoke", *sys.argv[1:]])
