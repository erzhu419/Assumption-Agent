"""Checkpoint provenance, global batch matching and replay guards on CPU."""

import json
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from hegel_o2o import _g1_training as training, g1_eval, train_rivals, train_rloo
from hegel_o2o._g1_rivals import FlatMemoryBank, RIVAL_ARMS
from hegel_o2o.g1_data import build_release_manifest, make_family_spec, save_release_manifest
from hegel_o2o.reward_and_replay import CONSTRAINTS
from test_g1_rivals import _rival_model
from test_g1_training import _tiny_model


@pytest.mark.parametrize("world,expected", [(2, 16), (4, 8)])
def test_rival_sft_matches_global_batch_after_distributed_init(monkeypatch, world, expected):
    args = train_rivals._parse_args(["--stage", "sft", "--arm", "standard_r1"])
    monkeypatch.setattr(training, "world_size", lambda: world)
    accumulation = train_rivals._sft_accumulation(args)
    assert accumulation == expected
    assert accumulation * world == args.global_batch_size == 32
    assert math.ceil(3764 / (accumulation * world)) == 118


def test_rival_sft_requires_divisibility_unless_accumulation_is_explicit(monkeypatch):
    monkeypatch.setattr(training, "world_size", lambda: 3)
    argv = ["--stage", "sft", "--arm", "flat_memory"]
    with pytest.raises(ValueError, match="divisible"):
        train_rivals._sft_accumulation(train_rivals._parse_args(argv))
    for options, expected in [(["--global-batch-size", "24"], 8), (["--grad-accum-steps", "2"], 2)]:
        assert train_rivals._sft_accumulation(train_rivals._parse_args(argv + options)) == expected
    for option in ("--global-batch-size", "--grad-accum-steps"):
        with pytest.raises(SystemExit):
            train_rivals._parse_args([*argv, option, "0"])


def test_replay_drift_cli_requires_a_finite_positive_limit():
    argv = ["--stage", "rloo", "--arm", "standard_r1", "--allow-uninitialized-rloo"]
    assert train_rivals._parse_args(argv).max_replay_logprob_diff == .05
    argv.append("--max-replay-logprob-diff")
    assert train_rivals._parse_args([*argv, ".02"]).max_replay_logprob_diff == .02
    for limit in ("0", "inf", "nan"):
        with pytest.raises(SystemExit):
            train_rivals._parse_args([*argv, limit])


def test_relaxed_replay_limit_warns_on_global_gap_and_still_aborts(tmp_path, monkeypatch, capsys):
    args = train_rloo._parse_args(["--allow-uninitialized-rloo", "--ckpt-dir", str(tmp_path),
                                   "--groups-per-rank", "1", "--updates", "4", "--eval-steps", "",
                                   "--max-replay-logprob-diff", ".25"])
    remote_gaps = iter([.049, .05, .249, .25])

    def gather(value):
        if isinstance(value, tuple) and len(value) == 4:
            assert value[3] < .049
            return [value, (*value[:3], next(remote_gaps))]
        return [value]

    monkeypatch.setattr(training, "gather", gather)
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[0]]))
    with pytest.raises(FloatingPointError, match="drift 0.25"):
        train_rloo.fit_rloo(_tiny_model(), build_release_manifest(0, 1, 0, 0), args)
    rows = [json.loads(line.removeprefix("SCHEDULEURM_PROGRESS "))
            for line in capsys.readouterr().out.splitlines()]
    assert [row["max_abs_sampling_replay_logprob_diff"] for row in rows] == [.049, .05, .249]
    assert [row["replay_drift_warning"] for row in rows] == [False, True, True]


@pytest.mark.parametrize("name", [*RIVAL_ARMS, "hegel_o2o"])
@pytest.mark.parametrize("remote", [False, True])
def test_sampling_replay_drift_rejects_before_gradient_sync(monkeypatch, name, remote):
    model = _tiny_model() if name == "hegel_o2o" else _rival_model()
    arm = training.TrainingArm(name, FlatMemoryBank() if name == "flat_memory" else None)
    parameter = next(iter(model.trainable.values()))
    with torch.no_grad():
        parameter[0, 0] = .25
    original = parameter.detach().clone()
    optimizer, scaler, scheduler = training.make_optimizer(model, .001, 1)
    dual = dict.fromkeys(CONSTRAINTS.keys, Fraction())
    before = dict(dual)
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[0]]))
    generate = model.generate

    def sample(*args, **kwargs):
        assert kwargs.get("allow_mem", False) == (name == "flat_memory")
        turn = generate(*args, **kwargs)
        if remote:
            return turn
        return replace(turn, sampled_logprobs=tuple(p + 1.0 for p in turn.sampled_logprobs))

    def gather(value):
        # The other rank is exactly at the limit while local replay is clean.
        if len(value) == 4:
            assert value[3] < .05
            return [value, (*value[:3], .05)]
        return [value, value]

    def unexpected(*args, **kwargs):
        pytest.fail("Unsafe update after sampling/replay drift")

    if remote:
        monkeypatch.setattr(training, "gather", gather)
    monkeypatch.setattr(model, "generate", sample)
    monkeypatch.setattr(training, "sync_gradients", unexpected)
    monkeypatch.setattr(training, "optimizer_step", unexpected)
    monkeypatch.setattr(train_rloo, "update_dual_multipliers", unexpected)
    gap = "0.05" if remote else "1"
    with pytest.raises(FloatingPointError) as exc:
        train_rloo.rloo_update(model, [make_family_spec("D1", "aligned")], dual,
                               optimizer, scaler, scheduler, arm=arm)
    assert str(exc.value) == f"Sampling-vs-replay logprob drift {gap} exceeds 0.05"
    assert torch.equal(original, parameter) and parameter.grad is None
    assert not optimizer.state and scheduler.last_epoch == 0 and dual == before


@pytest.mark.parametrize("stage", ["sft", "rloo"])
def test_flat_memory_checkpoint_requires_its_own_bank_digest(tmp_path, stage):
    release = build_release_manifest(1, 1, 1, 0)
    bank, substitute = FlatMemoryBank(1), FlatMemoryBank(2)
    arm = training.TrainingArm("flat_memory", bank)
    path = tmp_path / "latest.pt"
    model = _rival_model()
    optim = training.make_optimizer(model, .001, 1)
    options = dict(stage=arm.stage(stage), manifest_digest=release.manifest_digest(), global_step=1,
                   epoch=1, dataset_cursor=0, extra={"config": arm.metadata()})
    with pytest.raises(ValueError, match="bank"):
        training.save_checkpoint(path, model, *optim, **options)
    training.save_checkpoint(path, model, *optim, flat_memory_bank=bank, **options)
    state = torch.load(path, weights_only=True)
    key = "flat_memory_bank_sha256"
    assert state[key] == bank.bank_sha256()
    loaded = _rival_model(adapter=path)

    def evaluate(bank=None):
        return g1_eval.evaluate(release, "flat_memory", model=loaded, output_dir=tmp_path,
                                flat_memory_bank=bank)

    assert evaluate()[key] == state[key]
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate(substitute)
    save_release_manifest(release, tmp_path / "manifest.json")
    substitute.save(tmp_path / "external.json")
    with pytest.raises(ValueError, match="SHA-256"):
        g1_eval.main(["--arm", "flat_memory", "--adapter", str(path), "--output-dir", str(tmp_path),
                      "--manifest-path", str(tmp_path / "manifest.json"),
                      "--flat-memory-bank", str(tmp_path / "external.json")])
    substitute.save(tmp_path / "flat_memory_bank.json")
    with pytest.raises(ValueError, match="SHA-256"):
        _rival_model(adapter=path)
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate()
    bank.save(tmp_path / "flat_memory_bank.json")

    stripped = {k: v for k, v in state.items() if k != key}
    for invalid in (stripped, dict(stripped, extra=None), {**state, key: ""},
                    {**state, key: "z" * 64}, {**state, key: substitute.bank_sha256()}):
        torch.save(invalid, path)
        with pytest.raises(ValueError, match="SHA-256"):
            _rival_model(adapter=path)
        with pytest.raises(ValueError, match="SHA-256"):
            training.load_checkpoint(path, model, *optim, manifest_digest=release.manifest_digest())
        for candidate in (bank, substitute):
            with pytest.raises(ValueError, match="SHA-256"):
                evaluate(candidate)


def test_flat_memory_directory_rejects_replaced_bank_before_loading_weights(tmp_path):
    arm = training.TrainingArm("flat_memory", FlatMemoryBank(1))
    stamp = dict(stage=arm.stage("sft"), manifest_digest="release", digests={}, **arm.metadata())
    training.write_json(tmp_path / "g1_adapter.json", stamp)
    FlatMemoryBank(2).save(tmp_path / "flat_memory_bank.json")
    with pytest.raises(ValueError, match="bank SHA-256"):
        _rival_model(adapter=tmp_path)


@pytest.mark.parametrize("stage", ["sft", "rloo"])
@pytest.mark.parametrize("damage", ["missing", "replaced"])
def test_flat_memory_resume_requires_checkpoint_bank(tmp_path, monkeypatch, stage, damage):
    release = build_release_manifest(1, 2, 1, 0)
    manifest = tmp_path / "manifest.json"
    save_release_manifest(release, manifest)
    digest = release.manifest_digest()
    bank = train_rivals.build_offline_flat_memory_bank(release)
    arm = training.TrainingArm("flat_memory", bank)
    model = _rival_model()
    optim = training.make_optimizer(model, .001, 1)
    checkpoint = tmp_path / "latest.pt"
    training.save_checkpoint(checkpoint, model, *optim, manifest_digest=digest, stage=arm.stage(stage),
                             global_step=1, epoch=1, dataset_cursor=0, extra={"config": arm.metadata()},
                             flat_memory_bank=bank)
    argv = ["--arm", arm.name, "--stage", stage, "--manifest-path", str(manifest),
            "--ckpt-dir", str(tmp_path / "resume"), "--resume-from", str(checkpoint)]
    if stage == "rloo":
        # An intact SFT reference and bank cannot replace the restart bank.
        reference = tmp_path / "sft"
        monkeypatch.setattr(model.model, "save_pretrained", lambda *a, **kw: None, raising=False)
        arm.export(model, reference, "sft", digest)
        argv.extend(["--sft-adapter", str(reference)])
    saved = tmp_path / "flat_memory_bank.json"
    if damage == "missing":
        saved.unlink()
        error = "flat_memory_bank.json"
    else:
        FlatMemoryBank(1).save(saved)
        error = "SHA-256"
    monkeypatch.setattr(train_rivals, "build_offline_flat_memory_bank",
                        lambda *a, **kw: pytest.fail("Rebuilt TRAIN bank on resume"))
    monkeypatch.setattr(train_rivals, "load_model", lambda *a, **kw: pytest.fail("Loaded invalid restart"))
    with pytest.raises(ValueError, match=error):
        train_rivals.main(argv)
    with pytest.raises(ValueError, match=error):
        training.load_checkpoint(checkpoint, model, *optim, manifest_digest=digest)


def test_replay_limit_override_requires_resume_and_records_provenance(tmp_path, monkeypatch):
    base_argv = ["--allow-uninitialized-rloo", "--ckpt-dir", str(tmp_path), "--groups-per-rank", "1",
                 "--updates", "2", "--eval-steps", "", "--save-steps", "1",
                 "--max-replay-logprob-diff", ".25"]
    with pytest.raises(SystemExit):
        train_rloo._parse_args([*base_argv, "--allow-replay-limit-override"])

    manifest = build_release_manifest(0, 1, 0, 0)
    model = _tiny_model()
    monkeypatch.setattr(model.model, "save_pretrained", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(torch, "multinomial", lambda *a, **kw: torch.tensor([[0]]))
    args1 = train_rloo._parse_args([*base_argv, "--updates", "1"])
    train_rloo.fit_rloo(model, manifest, args1)
    ckpt = tmp_path / "latest.pt"
    assert ckpt.is_file()

    # Without the opt-in flag, changing --max-replay-logprob-diff still fails.
    args_strict = train_rloo._parse_args([
        "--allow-uninitialized-rloo", "--ckpt-dir", str(tmp_path), "--groups-per-rank", "1",
        "--updates", "1", "--eval-steps", "", "--save-steps", "1",
        "--resume-from", str(ckpt), "--max-replay-logprob-diff", "1.0",
    ])
    with pytest.raises(ValueError, match="RLOO configuration differs"):
        train_rloo.fit_rloo(_tiny_model(), manifest, args_strict)

    # Even with the opt-in flag, changing another hyperparameter (lr) still fails.
    args_bad_lr = train_rloo._parse_args([
        "--allow-uninitialized-rloo", "--ckpt-dir", str(tmp_path), "--groups-per-rank", "1",
        "--updates", "1", "--eval-steps", "", "--save-steps", "1", "--lr", "2e-5",
        "--resume-from", str(ckpt), "--max-replay-logprob-diff", "1.0",
        "--allow-replay-limit-override",
    ])
    with pytest.raises(ValueError, match="RLOO configuration differs"):
        train_rloo.fit_rloo(_tiny_model(), manifest, args_bad_lr)

    # With the opt-in flag and identical hyperparameters, resume succeeds, completes the remaining
    # step, records override provenance, and preserves that provenance across a subsequent resume.
    model2 = _tiny_model()
    monkeypatch.setattr(model2.model, "save_pretrained", lambda *a, **kw: None, raising=False)
    args_two = train_rloo._parse_args([*base_argv, "--updates", "2"])
    # Simulate a 2-step run that saves at step 1 and aborts at step 2 with drift 0.30 > 0.25.
    gaps = iter([0.04, 0.30])
    real_gather = training.gather

    def gather_abort(value):
        if isinstance(value, tuple) and len(value) == 4:
            return [(*value[:3], next(gaps))]
        return real_gather(value)

    monkeypatch.setattr(training, "gather", gather_abort)
    with pytest.raises(FloatingPointError, match="drift 0.3"):
        train_rloo.fit_rloo(model2, manifest, args_two)
    ckpt2 = tmp_path / "latest.pt"
    assert torch.load(ckpt2, weights_only=True)["global_step"] == 1

    # Resume from step 1 with relaxed limit 1.0 + opt-in flag, allowing step 2 (drift 0.30) to finish.
    monkeypatch.setattr(training, "gather",
                        lambda v: [(*v[:3], 0.30)] if isinstance(v, tuple) and len(v) == 4 else real_gather(v))
    model3 = _tiny_model()
    monkeypatch.setattr(model3.model, "save_pretrained", lambda *a, **kw: None, raising=False)
    args3 = train_rloo._parse_args([
        "--allow-uninitialized-rloo", "--ckpt-dir", str(tmp_path / "run3"), "--groups-per-rank", "1",
        "--updates", "2", "--eval-steps", "", "--save-steps", "1",
        "--resume-from", str(ckpt2), "--max-replay-logprob-diff", "1.0",
        "--allow-replay-limit-override",
    ])
    summary = train_rloo.fit_rloo(model3, manifest, args3)
    assert summary["steps"] == 2
    assert summary["config"]["max_replay_logprob_diff"] == 1.0
    assert summary["config"]["replay_limit_overrides"] == [
        {"at_step": 1, "from_limit": 0.25, "to_limit": 1.0}
    ]
    assert summary["history"][1]["max_abs_sampling_replay_logprob_diff"] == 0.30
    assert summary["history"][1]["replay_drift_warning"] is True

    # A subsequent resume from the step-2 checkpoint without changing the limit preserves provenance.
    ckpt3 = tmp_path / "run3/latest.pt"
    model4 = _tiny_model()
    monkeypatch.setattr(model4.model, "save_pretrained", lambda *a, **kw: None, raising=False)
    args4 = train_rloo._parse_args([
        "--allow-uninitialized-rloo", "--ckpt-dir", str(tmp_path / "run4"), "--groups-per-rank", "1",
        "--updates", "2", "--eval-steps", "", "--save-steps", "1",
        "--resume-from", str(ckpt3), "--max-replay-logprob-diff", "1.0",
    ])
    summary4 = train_rloo.fit_rloo(model4, manifest, args4)
    assert summary4["config"]["replay_limit_overrides"] == [
        {"at_step": 1, "from_limit": 0.25, "to_limit": 1.0}
    ]

