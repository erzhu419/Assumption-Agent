"""CPU Gloo integration tests for sharded G1 inference and DEV selection."""

import builtins
import json
import os
import random
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch

from hegel_o2o import (
    _g1_bridge, _g1_model, _g1_smoke, _g1_training as training, canary, g1_eval, train_rivals,
    train_rloo, train_sft,
)
from hegel_o2o._g1_rivals import FlatMemoryBank
from hegel_o2o.g1_data import build_release_manifest, dev_families, save_release_manifest
from hegel_o2o.manifest import Split
from test_g1_rivals import _rival_model
from test_g1_training import _BridgeBundle, _tiny_model


def _torchrun(mode, tmp_path, workers=2):
    worker = Path(__file__).resolve()
    env = dict(os.environ, PYTHONPATH=str(worker.parents[2]), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    return subprocess.check_output(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={workers}",
         worker, mode, tmp_path], env=env, text=True, timeout=120)


ARMS = ("hegel_o2o", "standard_r1", "flat_memory", "live_scheduler", "reference")


def _eval_model(*args, **kwargs):
    """Use real cached CPU sampling with a four-token vocabulary and rival envelopes."""
    bundle = _tiny_model()
    bundle.model.disable_adapter = nullcontext
    generate = bundle.generate

    def sample(messages, **options):
        turn = generate(messages, **options)
        if options["allow_mem"]:
            prefix = '<mem>{"op":"ADD","text":"episode note"}</mem>'
        elif options["allow_short_schema"]:
            prefix = "<reason>check</reason>"
        else:
            prefix = ""
        return replace(turn, text=prefix + turn.text)

    bundle.generate = sample
    return bundle


def _prepare_release(root):
    release = build_release_manifest(11, 0, 17, 1)
    # Custom order rules out sorting parent IDs or regenerating the default cohort.
    release = replace(release, families=release.families[::-1])
    save_release_manifest(release, root / "manifest.json")
    bank = FlatMemoryBank()
    bank.apply_op(dict(op="ADD", text="offline note"), turn=0, domain="D1")
    bank.save(root / "flat_memory_bank.json")
    stamp = dict(manifest_digest=release.manifest_digest(),
                 adapter_sha256=training.weights_sha256(_tiny_model().trainable))
    training.write_json(root / "hegel/g1_adapter.json", dict(stamp, stage="sft"))
    training.write_json(root / "g1_adapter.json", dict(stamp, arm="flat_memory", stage="sft_flat_memory",
                                                      flat_memory_bank_sha256=bank.bank_sha256()))
    return release


def _cli_args(root, output):
    return ["--manifest-path", str(root / "manifest.json"), "--output-dir", str(output),
            "--arm", "flat_memory", "--arm", "reference", "--adapter", str(root),
            "--no-greedy", "--max-new-tokens", "2", "--seed", "19"]


def _all_arms(root, manifest, output, distributed):
    bank = FlatMemoryBank.load(root / "flat_memory_bank.json")
    before = bank.bank_sha256()
    report = g1_eval.evaluate_arms(
        manifest, ARMS, output_dir=output, model=_eval_model(), adapter_path=root / "hegel",
        profile=g1_eval.InferenceProfile(greedy=False, max_new_tokens=2, seed=19),
        trained_arms={"hegel_o2o"}, flat_memory_bank=bank, distributed_eval=distributed)
    assert bank.bank_sha256() == before
    return report


def _setup_worker(root):
    rank = int(os.environ["RANK"])
    output = root / "failed_setup"
    init = torch.distributed.init_process_group

    def short_init(*args, **kwargs):
        kwargs["timeout"] = timedelta(seconds=10)
        return init(*args, **kwargs)

    def check_failure(module, name, failing_rank=1):
        def fail(*args, **kwargs):
            raise ValueError(f"injected {name} failure")

        with pytest.MonkeyPatch.context() as patch:
            if rank == failing_rank:
                patch.setattr(module, name, fail)
            with pytest.raises(ValueError, match=f"injected {name} failure"):
                g1_eval.main(_cli_args(root, output))
        assert not output.exists()

    torch.distributed.init_process_group = short_init
    _g1_model.load_model = _eval_model
    # Exercise both a CLI-owned group and a caller-owned group that must remain usable.
    check_failure(training, "load_release_manifest")
    assert not torch.distributed.is_initialized()
    rendezvous = (root / "setup_rendezvous").as_uri()
    with training.distributed(rendezvous=rendezvous), pytest.MonkeyPatch.context() as env:
        env.delenv("WORLD_SIZE")
        check_failure(training, "ensure_manifest", failing_rank=0)
        check_failure(g1_eval, "load_manifest")
        check_failure(g1_eval, "adapter_metadata")
        check_failure(g1_eval, "_evaluation_bank")
        check_failure(_g1_model, "load_model")

        def different_reference(*args, **kwargs):
            model = _eval_model()
            model.reference_sha256 = str(rank)
            return model

        _g1_model.load_model = different_reference
        with pytest.raises(ValueError, match="model differ across ranks"):
            g1_eval.main(_cli_args(root, output))
        assert not output.exists()
        assert training.gather(rank) == [0, 1]


def test_distributed_cli_setup_propagates_rank_local_failures(tmp_path):
    _prepare_release(tmp_path)
    _torchrun("setup", tmp_path)


def _ragged_worker(root):
    torch.distributed.init_process_group("gloo", timeout=timedelta(seconds=10))
    try:
        bundle = _tiny_model()
        rank = training.rank()
        assert training.world_size() == 4 and bundle.ddp is not None
        optimizer, scaler, _ = training.make_optimizer(bundle, .001, 1)
        weight = next(iter(bundle.trainable.values()))

        def synchronized_backward():
            optimizer.zero_grad(set_to_none=True)
            bundle.score((0, 1), (rank,), temperature=1.).sum().backward()
            torch.testing.assert_close(weight.grad, torch.zeros_like(weight))

        # The first synced backward primes DDP to rebuild buckets on the next forward.
        synchronized_backward()
        optimizer.zero_grad(set_to_none=True)
        example = train_sft.SFTExample((0, 1), (0,))
        loss, tokens = train_sft._backward_batch(bundle, scaler, [example], train_sft._parse_args([]))
        assert tokens == 1 and loss == pytest.approx(torch.log(torch.tensor(4.)).item())
        assert len(bundle.model.calls) == (2 if rank == 0 else 1)
        torch.testing.assert_close(weight.grad / scaler.get_scale(), torch.tensor([[-.75, .25, .25, .25]]))
        synchronized_backward()
    finally:
        torch.distributed.destroy_process_group()


def test_one_example_sft_after_synchronized_ddp_backward(tmp_path):
    _torchrun("ragged", tmp_path, workers=4)


def _sft_failure_worker(_root):
    def fail(*args, **kwargs):
        raise RuntimeError("injected SFT failure")

    torch.distributed.init_process_group("gloo", timeout=timedelta(seconds=10))
    try:
        rank = training.rank()
        bundle = _tiny_model()
        optimizer, scaler, _ = training.make_optimizer(bundle, .001, 1)
        batch = [train_sft.SFTExample((0, 1), (0,))] * 4
        for size, owner, method in ((1, bundle, "score"), (2, bundle, "score_batch"),
                                    (2, torch.Tensor, "backward")):
            args = train_sft._parse_args(["--micro-batch-size", str(size)])
            optimizer.zero_grad(set_to_none=True)
            with pytest.MonkeyPatch.context() as patch:
                if rank == 1:
                    patch.setattr(owner, method, fail)
                patch.setattr(training, "sync_gradients", lambda _: pytest.fail("Premature reduction"))
                message = ("injected SFT failure" if rank else
                           "Rank 1 failed: RuntimeError: injected SFT failure")
                with pytest.raises(RuntimeError if rank else ValueError, match=message):
                    train_sft._backward_batch(bundle, scaler, batch, args)
            assert training.gather(rank) == [0, 1]
    finally:
        torch.distributed.destroy_process_group()


def test_sft_rank_local_failure_reaches_peers_before_gradient_reduction(tmp_path):
    _torchrun("sft_failure", tmp_path)


def _fail_decode():
    raise MemoryError("decoding evaluation shard")


class _BadShard:
    def __reduce__(self):
        # Serialization succeeds. Only gather_object's destination unpickles the row.
        return _fail_decode, ()


def _check_restarts(root, manifest, bundle, args):
    worker = 2 if training.world_size() == 4 else 1
    checkpoint = root / "latest.pt"

    def changed(path, edit, *, rehash=False, all_ranks=False):
        if not all_ranks and training.rank() != worker:
            return path
        state = torch.load(path, weights_only=True)
        edit(state)
        if rehash:
            state["restart_sha256"] = training._restart_sha256(state)
        other = root / f"different_{training.rank()}.pt"
        torch.save(state, other)
        return other

    optim = training.make_optimizer(bundle, .001, 1)
    digest = manifest.manifest_digest()
    for edit in (lambda s: s["scaler"].update(scale=1.),
                 lambda s: s["optimizer"]["state"][0]["exp_avg"].add_(1),
                 lambda s: s["scheduler"].update(last_epoch=99),
                 lambda s: s["rng"][0]["cpu"].zero_(),
                 lambda s: s.update(epoch=1),
                 lambda s: s.update(global_step=2),
                 lambda s: s.update(dataset_cursor=9),
                 lambda s: s["dual_multipliers"].update(dict.fromkeys(s["dual_multipliers"], "7")),
                 lambda s: s["extra"]["history"].clear()):
        with pytest.raises(ValueError, match="restart state SHA-256"):
            training.load_checkpoint(changed(checkpoint, edit), bundle, *optim, manifest_digest=digest)

    # Independently valid digests must still agree, even with identical step and cursor.
    for edit in (lambda s: s["rng"].reverse(), lambda s: s["extra"]["history"][0].update(tokens=99)):
        with pytest.raises(ValueError, match="Workers loaded different checkpoints"):
            path = changed(checkpoint, edit, rehash=True)
            training.load_checkpoint(path, bundle, *optim, manifest_digest=digest)
    for key, value in (("dataset_cursor", 8.), ("global_step", True), ("epoch", -1)):
        with pytest.raises(ValueError, match=f"Invalid checkpoint {key}"):
            path = changed(checkpoint, lambda s: s.update({key: value}), rehash=True)
            training.load_checkpoint(path, bundle, *optim, manifest_digest=digest)
    for edit, error in ((lambda s: s.update(dataset_cursor=9), "dataset_cursor"),
                        (lambda s: s["extra"].update(history=None), "checkpoint history"),
                        (lambda s: s["extra"]["history"][0].pop("dataset_cursor"), "checkpoint history")):
        args.resume_from = changed(checkpoint, edit, rehash=True, all_ranks=True)
        with pytest.raises(ValueError, match=error):
            train_rloo.fit_rloo(bundle, manifest, args)

    args = train_sft._parse_args(["--ckpt-dir", str(root / "sft")])
    examples = [train_sft.SFTExample((0, 1), (0,))]
    bundle.model.save_pretrained = lambda *a, **kw: None
    with pytest.MonkeyPatch.context() as patch:
        if training.rank() == worker:
            patch.setattr(args, "save_steps", 1)
        with pytest.raises(ValueError, match="schedule differs"):
            train_sft._fit_examples(bundle, manifest, args, examples, {})
    train_sft._fit_examples(bundle, manifest, args, examples, {})
    sft = args.ckpt_dir / "latest.pt"
    args.resume_from = changed(sft, lambda s: s["extra"]["stats"].update(tokens=99), rehash=True)
    with pytest.raises(ValueError, match="Workers loaded different checkpoints"):
        train_sft._fit_examples(bundle, manifest, args, examples, {})
    args.resume_from = changed(sft, lambda s: s.update(dataset_cursor=1), rehash=True, all_ranks=True)
    with pytest.raises(ValueError, match="dataset_cursor"):
        train_sft._fit_examples(bundle, manifest, args, examples, {})
    args.resume_from = changed(sft, lambda s: s["extra"]["stats"].pop("loss_curve"),
                               rehash=True, all_ranks=True)
    with pytest.raises(KeyError, match="loss_curve"):
        train_sft._fit_examples(bundle, manifest, args, examples, {})


def _check_launch_mismatches(root):
    def unexpected(*args, **kwargs):
        pytest.fail("Started training setup before configuration agreement")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "seed_all", unexpected)
        patch.setattr(train_rloo, "_run", unexpected)
        for trainer, common, changes in (
            (train_rivals, ["--stage", "sft", "--arm", "standard_r1", "--allow-uninitialized-rloo"],
             [("--arm", "flat_memory"), ("--stage", "rloo"), ("--precision", "fp16")]),
            (train_rloo, ["--mode", "ddp-smoke"],
             [("--smoke-phase", "save"), ("--mode", "precision-bridge"), ("--seed", "42"),
              ("--updates", "2"), ("--eval-steps", "1"), ("--save-steps", "1")]),
        ):
            for change in changes:
                options = change if training.rank() == 1 else ()
                with pytest.raises(ValueError, match="launch configuration"):
                    trainer.main([*common, "--ckpt-dir", str(root), *options])
    assert not root.exists()


def _training_io_worker(root):
    @contextmanager
    def inject_failure(worker, owner, name, kind=OSError):
        message = f"injected {name} failure"
        failure = kind(message)

        def fail(*args, **kwargs):
            raise failure

        with pytest.MonkeyPatch.context() as patch:
            if rank == worker:
                patch.setattr(owner, name, fail)
            with pytest.raises(kind if rank == worker else ValueError) as error:
                yield
            if rank == worker:
                assert error.value is failure
            else:
                assert str(error.value) == f"Rank {worker} failed: {kind.__name__}: {message}"
        # A timeout or early group teardown would leave this caller-owned group unusable.
        assert training.gather(rank) == list(range(training.world_size()))

    torch.distributed.init_process_group("gloo", timeout=timedelta(seconds=10))
    try:
        rank = training.rank()
        _check_launch_mismatches(root / "mismatch")
        path = root / "manifest.json"
        with inject_failure(0, training, "ensure_manifest"):
            training.load_manifest(path)
        with inject_failure(1, training, "load_release_manifest"):
            training.load_manifest(path)
        with inject_failure(1, training, "load_release_manifest", KeyboardInterrupt):
            training.load_manifest(path)

        manifest = training.load_manifest(path)
        training.seed_all(19)
        bundle = _tiny_model()
        optim = training.make_optimizer(bundle, .001, 1)
        with inject_failure(1, torch, "zeros_like"):
            training.sync_gradients(bundle)
        with inject_failure(1, torch, "cat"):
            training.sync_gradients(bundle)
        optim[1].scale(torch.zeros(()))
        with inject_failure(1, optim[1], "unscale_"):
            training.optimizer_step(*optim)
        optim[0].zero_grad(set_to_none=True)
        checkpoint = root / "latest.pt"
        digest = manifest.manifest_digest()
        options = dict(manifest_digest=digest, global_step=0, epoch=0, dataset_cursor=0)
        with inject_failure(1, training, "rng_state"):
            training.save_checkpoint(checkpoint, bundle, *optim, **options)
        with inject_failure(0, training, "atomic_file"):
            training.save_checkpoint(checkpoint, bundle, *optim, **options)
        with inject_failure(0, torch, "save"):
            training.save_checkpoint(checkpoint, bundle, *optim, **options)
        bank = FlatMemoryBank()
        with inject_failure(0, bank, "save"):
            training.save_checkpoint(checkpoint, bundle, *optim, stage="rloo_flat_memory",
                                     flat_memory_bank=bank, **options)
        with pytest.MonkeyPatch.context() as patch:
            if rank == 1:
                patch.setitem(optim[0].param_groups[0], "lr", .05)
            with pytest.raises(ValueError, match="different checkpoint restart states"):
                training.save_checkpoint(checkpoint, bundle, *optim, **options)
        assert not checkpoint.exists()
        training.save_checkpoint(checkpoint, bundle, *optim, **options)
        with inject_failure(1, torch, "load"):
            training.load_checkpoint(checkpoint, bundle, *optim, manifest_digest=digest)
        with inject_failure(1, _g1_model, "_adapter_stamp"):
            _tiny_model(adapter=checkpoint)
        later = root / "later.pt"
        training.save_checkpoint(later, bundle, *optim, **dict(options, global_step=1))
        with pytest.raises(ValueError, match="Workers loaded different checkpoints"):
            training.load_checkpoint(later if rank else checkpoint, bundle, *optim, manifest_digest=digest)

        args = train_rloo._parse_args(["--allow-uninitialized-rloo", "--ckpt-dir", str(root),
                                       "--updates", "1", "--eval-steps", "0", "--max-turns", "1",
                                       "--max-new-tokens", "2"])
        for key, value in (("eval_steps", set()), ("save_steps", 2), ("updates", 2),
                           ("max_replay_logprob_diff", .051), ("resume_from", checkpoint)):
            with pytest.MonkeyPatch.context() as patch:
                if rank == 1:
                    patch.setattr(args, key, value)
                with pytest.raises(ValueError, match="schedule differs"):
                    train_rloo.fit_rloo(bundle, manifest, args)
        with inject_failure(0, bundle, "export"):
            train_rloo.fit_rloo(bundle, manifest, args)
        assert not (root / "step_0/eval_summary.json").exists()
        args.eval_steps.clear()
        with inject_failure(0, bundle, "export"):
            train_rloo.fit_rloo(bundle, manifest, args)
        assert torch.load(checkpoint, weights_only=True)["global_step"] == 1
        _check_restarts(root, manifest, bundle, args)
        with pytest.MonkeyPatch.context() as patch:
            if rank == 1:
                patch.setattr(g1_eval, "_run_parent", lambda *args: (_BadShard(), None))
            with pytest.raises(ValueError if rank else MemoryError, match="decoding evaluation shard"):
                g1_eval.evaluate(manifest, output_dir=root / "eval", distributed_eval=True)
        assert not (root / "eval/raw_traces.jsonl").exists()
        with inject_failure(0, builtins, "print", BrokenPipeError):
            g1_eval.main(["--manifest-path", str(path), "--output-dir", str(root / "stdout")])
        with pytest.MonkeyPatch.context() as patch:
            patch.delenv("WORLD_SIZE")
            merge = ["--merge-shards", str(root / "shards"), "--output-dir", str(root / "merged")]
            output = []
            patch.setattr(builtins, "print", lambda line, **kw: output.append(json.loads(line)))
            g1_eval.main(merge)
            assert output == ([json.loads((root / "merged/eval_summary.json").read_text())] if not rank else [])
            with inject_failure(0, builtins, "print", BrokenPipeError):
                g1_eval.main(merge)
        with inject_failure(0, Path, "replace"):
            g1_eval.evaluate(manifest, output_dir=root / "eval", distributed_eval=True)
        assert not (root / "eval/raw_traces.jsonl").exists()
        with inject_failure(0, g1_eval, "write_json"):
            g1_eval.evaluate(manifest, output_dir=root / "eval", distributed_eval=True)

        # Rank-zero setup must succeed before any worker enters the corresponding broadcast.
        with inject_failure(0, train_sft, "build_design_b_dataset"):
            train_sft._design_b(manifest, bundle.tokenizer)
        rival = train_rivals._parse_args(["--stage", "sft", "--arm", "flat_memory"])
        with inject_failure(0, train_rivals, "build_offline_flat_memory_bank"):
            train_rivals._training_arm(rival, manifest)
        with inject_failure(0, _g1_bridge, "build_precision_bridge"):
            _g1_bridge.run_precision_bridge(manifest, root / "missing.json", bundle)
        with pytest.MonkeyPatch.context() as patch:
            original_to = torch.Tensor.to

            def fail_copy(tensor, *args, **kwargs):
                if args == ("cpu",) and kwargs.get("copy"):
                    raise MemoryError("bridge snapshot")
                return original_to(tensor, *args, **kwargs)

            if rank == 1:
                patch.setattr(torch.Tensor, "to", fail_copy)
            with pytest.raises(MemoryError if rank == 1 else ValueError, match="bridge snapshot"):
                _g1_bridge.run_precision_bridge(manifest, root / "bridge.json", _BridgeBundle())
        with inject_failure(1, _g1_bridge, "_delta"):
            _g1_bridge.run_precision_bridge(manifest, root / "bridge.json", _BridgeBundle())

        step = dict(updated=True, tokens=1, trajectories=8 * training.world_size(), grad_norm=1.,
                    max_abs_sampling_replay_logprob_diff=.01)
        report = dict(world_size=training.world_size(), device_type="cpu", synchronized_overflow=True,
                      checkpoint_sha256="checkpoint", next_sha256="next", first=step, next=step)
        memory = [dict.fromkeys(canary.PEAKS) for _ in range(training.world_size())]
        with inject_failure(0, training, "write_json"):
            _g1_smoke.finish_phase(root, report, memory, resume=False, use_execve=False)
        # Distinct mount paths to the same shared storage must retain their own prefixes.
        mount = root / f"mount_{rank}"
        mount.symlink_to(root, target_is_directory=True)
        uri = _g1_smoke.finish_phase(mount, report, memory, resume=False)
        store = Path(uri.removeprefix("file://"))
        assert store.parent == mount and len(set(training.gather(store.name))) == 1
        baseline = (root / "ddp_smoke_report.json").read_bytes()
        resume = ["--mode", "ddp-smoke", "--smoke-phase", "resume", "--ckpt-dir", str(root)]
        with inject_failure(1, training, "load_release_manifest"):
            train_rloo.main(resume)
        with inject_failure(0, training, "write_json"):
            _g1_smoke.finish_phase(root, report, memory, resume=True, use_execve=False)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(train_rloo, "_run", lambda args, restart: _g1_smoke.finish_phase(
                args.ckpt_dir, report, memory, restart, use_execve=False))
            with inject_failure(1, Path, "read_text"):
                train_rloo.main(resume)
            stale = json.loads(baseline)
            assert stale["phase"] == "save_complete"
            assert (root / "ddp_smoke_report.json").read_bytes() == baseline
            if rank == 1:
                stale["first"]["max_abs_sampling_replay_logprob_diff"] = .05
                patch.setattr(Path, "read_text", lambda path: json.dumps(stale))
            with pytest.raises(SystemExit) as exit_info:
                train_rloo.main(resume)
            assert exit_info.value.code == 1
        assert json.loads((root / "ddp_smoke_report.json").read_text())["passed"] is False
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("workers", [2, 4])
def test_training_io_failures_reach_all_ranks(tmp_path, workers):
    manifest = build_release_manifest(2, 32, 3, 0)
    save_release_manifest(manifest, tmp_path / "manifest.json")
    g1_eval.main(["--manifest-path", str(tmp_path / "manifest.json"), "--output-dir", str(tmp_path / "shards"),
                  "--shard-index", "0", "--num-shards", "1"])
    _g1_bridge.build_precision_bridge(manifest, tmp_path / "bridge.json")
    _torchrun("training_io", tmp_path, workers)


@pytest.mark.parametrize("failure", [KeyboardInterrupt("stopped"), OSError("local failure")])
def test_single_rank_sync_errors_preserves_exception(failure):
    with pytest.raises(type(failure)) as caught:
        with training.sync_errors():
            raise failure
    assert caught.value is failure


def test_failed_group_init_restores_determinism(monkeypatch):
    def fail(*args, **kwargs):
        assert torch.are_deterministic_algorithms_enabled()
        raise RuntimeError("group init failed")

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(training, "device", lambda: torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.distributed, "init_process_group", fail)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False, warn_only=True)
        with pytest.raises(RuntimeError, match="group init failed"):
            with training.distributed():
                pytest.fail("Entered an uninitialized group")
        assert not torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _eval_worker(root):
    seen = []
    run_parent = g1_eval._run_parent

    def observe(spec, arm, *args):
        seen.append((arm, spec.parent_id))
        return run_parent(spec, arm, *args)

    g1_eval._run_parent = observe
    _g1_model.load_model = _eval_model
    # Let main initialize the process group from torchrun's environment.
    g1_eval.main(_cli_args(root, root / "cli"))
    with training.distributed(rendezvous=(root / "rendezvous").as_uri()):
        assert training.world_size() == 2 and torch.distributed.get_backend() == "gloo"
        rank = training.rank()
        manifest = training.load_manifest(root / "manifest.json")
        local = dev_families(manifest)[rank::2]
        assert seen == [(arm, p.parent_id) for arm in ("flat_memory", "reference") for p in local]
        seen.clear()
        report = _all_arms(root, manifest, root / f"worker_{rank}", True)
        assert (report is None) == (rank != 0)
        assert seen == [(arm, p.parent_id) for arm in ARMS for p in local]

        # Every rank must fail before inference, even for a one-sided custody error.
        seen.clear()
        for different in (dict(profile=g1_eval.InferenceProfile(seed=1)),
                          dict(arms=("live_scheduler",)), dict(manifest=replace(manifest, seed=9)),
                          dict(split=Split.LOCKED_PILOT, allow_locked_pilot=True), dict(split=Split.TRAIN)):
            options = dict(manifest=manifest, arms=("reference",))
            if rank:
                options.update(different)
            with pytest.raises(ValueError):
                g1_eval.evaluate_arms(**options, output_dir=root / "invalid", distributed_eval=True)
        # Both inputs would normalize to the same trained Hegel policy.
        model = _eval_model()
        for supplied in ({"hegel_o2o"}, None):
            with pytest.raises(ValueError, match="trained_arms"):
                g1_eval.evaluate_arms(manifest, ("hegel_o2o",), output_dir=root / "invalid",
                                      model=model, adapter_path=root / "hegel", distributed_eval=True,
                                      trained_arms=supplied if rank else frozenset())
        assert not seen and not (root / "invalid").exists()

        # More workers than parents. The default call on rank zero must stay local.
        options = dict(split=Split.LOCKED_PILOT, allow_locked_pilot=True)
        if not rank:
            g1_eval.evaluate(manifest, output_dir=root / "one_serial", **options)
            seen.clear()
        g1_eval.evaluate(manifest, output_dir=None if rank else root / "one_parallel",
                         distributed_eval=True, **options)
        assert len(seen) == (0 if rank else 1)

        def fail(*args):
            raise ValueError("local inference failed")

        if rank:
            g1_eval._run_parent = fail
        with pytest.raises(ValueError, match="local inference failed"):
            g1_eval.evaluate(manifest, output_dir=root / "failed", distributed_eval=True)
        assert not (root / "failed/raw_traces.jsonl").exists()
        assert not (root / "failed/eval_summary.json").exists()


def _assert_identical(a, b):
    for name in ("raw_traces.jsonl", "eval_summary.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_torchrun_evaluation_matches_serial(tmp_path, monkeypatch):
    manifest = _prepare_release(tmp_path)
    serial = tmp_path / "serial"
    report = _all_arms(tmp_path, manifest, serial, False)
    for metrics in report["arms"].values():
        assert metrics["demand_swap_crossover_n"] and metrics["xor_complement_accuracy_n"]
    rows = [json.loads(line) for line in (serial / "raw_traces.jsonl").read_text().splitlines()]
    for raw in (row for row in rows if row["arm"] == "flat_memory"):
        for episode in [raw] + ([raw["demand_swap"]] if "demand_swap" in raw else []):
            assert "episode note" not in episode["turns"][0]["prompt"]
    assert any("episode note" in t["prompt"] for row in rows for t in row["turns"][1:])
    monkeypatch.setattr(_g1_model, "load_model", _eval_model)
    g1_eval.main(_cli_args(tmp_path, tmp_path / "cli_serial"))
    stdout = _torchrun("eval", tmp_path)
    _assert_identical(serial, tmp_path / "worker_0")
    assert not (tmp_path / "worker_1").exists()
    _assert_identical(tmp_path / "one_serial", tmp_path / "one_parallel")
    _assert_identical(tmp_path / "cli_serial", tmp_path / "cli")
    reports = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    assert reports == [json.loads((tmp_path / "cli/eval_summary.json").read_text())]


def test_manual_shards_and_merge_match_serial_and_reject_mismatches(tmp_path, monkeypatch):
    manifest = _prepare_release(tmp_path)
    monkeypatch.setattr(_g1_model, "load_model", _eval_model)
    serial, merged = tmp_path / "serial", tmp_path / "merged"
    g1_eval.main(_cli_args(tmp_path, serial))
    paths = []
    for index in range(3):
        directory = tmp_path / f"host{index}"
        g1_eval.main([*_cli_args(tmp_path, directory), "--num-shards", "3", "--shard-index", str(index)])
        path = directory / f"shard_{index}_of_3.json"
        paths.append(path)
        rows = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
        local = dev_families(manifest)[index::3]
        assert [(r["arm"], r["parent_id"]) for r in rows] == [
            (arm, p.parent_id) for arm in ("flat_memory", "reference") for p in local]
        assert not (directory / "eval_summary.json").exists()
    sources = [paths[2].parent, paths[0], paths[1].with_suffix(".jsonl")]
    report = g1_eval.merge_eval_shards(sources, merged)
    assert report == json.loads((serial / "eval_summary.json").read_text())
    _assert_identical(serial, merged)
    g1_eval.main(["--output-dir", str(tmp_path / "cli"), "--manifest-path", str(tmp_path / "manifest.json"),
                  "--merge-shards", *map(str, reversed(paths))])
    _assert_identical(serial, tmp_path / "cli")

    with pytest.raises(ValueError, match="Missing"):
        g1_eval.merge_eval_shards(paths[1:], merged)
    with pytest.raises(ValueError, match="Duplicate"):
        g1_eval.merge_eval_shards([*paths, paths[0]], merged)
    with pytest.raises(ValueError, match="manifest"):
        g1_eval.merge_eval_shards(paths, merged, manifest=replace(manifest, seed=9))
    header = json.loads(paths[1].read_text())
    for key in ("manifest_digest", "profile", "adapter_sha256", "flat_memory_bank_sha256",
                "split", "arms", "parent_ids"):
        training.write_json(paths[1], {**header, key: "mismatch"})
        with pytest.raises(ValueError, match="mismatch"):
            g1_eval.merge_eval_shards(paths, merged)
    training.write_json(paths[1], dict(header, profile=dict(header["profile"], seed=19.0)))
    with pytest.raises(ValueError, match="mismatch"):
        g1_eval.merge_eval_shards(paths, merged)
    training.write_json(paths[1], header)
    traces = paths[1].with_suffix(".jsonl")
    lines = traces.read_bytes().splitlines(keepends=True)
    traces.write_bytes(lines[0] + b"".join(lines))
    with pytest.raises(ValueError, match="duplicate"):
        g1_eval.merge_eval_shards(paths, merged)
    _assert_identical(serial, merged)


@pytest.mark.parametrize("flag", [
    "--arm reference", "--split dev", "--allow-locked-pilot", "--adapter adapter", "--model model",
    "--flat-memory-bank bank", "--expected-digests digests", "--precision auto", "--temperature 0.8",
    "--greedy", "--no-greedy", "--seed=0", "--max-turns 12", "--max-new-tokens 384",
    "--shard-index 0", "--num-shards 1", "--distributed",
])
def test_merge_rejects_explicit_evaluation_options(tmp_path, capsys, flag):
    with pytest.raises(SystemExit) as exc:
        g1_eval.main(["--merge-shards", "unused", "--output-dir", str(tmp_path), *flag.split()])
    assert exc.value.code == 2
    error = capsys.readouterr().err.split("error: ")[-1]
    assert "--merge-shards" in error and flag.split()[0].split("=")[0] in error


def test_empty_shard_and_single_worker_distributed_flag(tmp_path):
    manifest = build_release_manifest(7, 0, 1, 0)
    save_release_manifest(manifest, tmp_path / "manifest.json")
    g1_eval.evaluate(manifest, output_dir=tmp_path / "serial", distributed_eval=True)
    for index in (1, 0):
        g1_eval.main(["--manifest-path", str(tmp_path / "manifest.json"), "--output-dir", str(tmp_path),
                      "--num-shards", "2", "--shard-index", str(index)])
    assert not (tmp_path / "shard_1_of_2.jsonl").read_bytes()
    g1_eval.merge_eval_shards(tmp_path, tmp_path / "merged")
    _assert_identical(tmp_path / "serial", tmp_path / "merged")


def _rloo_worker(root):
    seen = []
    run_parent = g1_eval._run_parent
    sample_group = train_rloo.sample_group

    def observe(spec, arm, profile, model, *args):
        assert not model.model.training
        seen.append(spec.parent_id)
        # Deliberately consume both global streams, even though decoding uses its own.
        random.random()
        torch.rand(3)
        return run_parent(spec, arm, profile, model, *args)

    def sample(bundle, *args, **kwargs):
        assert bundle.model.training == initial_mode
        return sample_group(bundle, *args, **kwargs)

    def load(*args, **kwargs):
        nonlocal bundle
        bundle = factory(*args, **kwargs)
        bundle.model.train(initial_mode)
        bundle.model.save_pretrained = lambda *a, **kw: None
        return bundle

    bundle = None
    g1_eval._run_parent = observe
    train_rloo.sample_group = sample
    with training.distributed():
        assert training.world_size() == 2 and torch.distributed.get_backend() == "gloo"
        initial_mode = training.rank() == 0
        manifest = training.load_manifest(root / "manifest.json")
        local = [s.parent_id for s in dev_families(manifest)[training.rank()::2]]
        for trainer, factory, options in (
            (train_rloo, _tiny_model, []),
            (train_rivals, _rival_model, ["--stage", "rloo", "--arm", "flat_memory"]),
        ):
            trainer.load_model = load
            hashes = []
            for label, steps in (("dev", "0,1"), ("control", "")):
                seen.clear()
                trainer.main([*options, "--manifest-path", str(root / "manifest.json"),
                              "--ckpt-dir", str(root / trainer.__name__ / label),
                              "--allow-uninitialized-rloo", "--groups-per-rank", "2",
                              "--seed", "7", "--updates", "1", "--max-turns", "2",
                              "--max-new-tokens", "2", "--eval-steps", steps])
                assert seen == (local * 2 if steps else [])
                assert bundle.model.training == initial_mode
                hashes.append(training.weights_sha256(bundle.trainable))
            assert hashes[0] == hashes[1] != bundle.reference_sha256


def test_parallel_dev_preserves_rloo_weights_metrics_and_rng(tmp_path):
    save_release_manifest(build_release_manifest(2, 4, 3, 0), tmp_path / "manifest.json")
    _torchrun("rloo", tmp_path)
    for trainer in (train_rloo, train_rivals):
        dev, control = (tmp_path / trainer.__name__ / label for label in ("dev", "control"))
        assert (dev / "rloo_summary.json").read_bytes() == (control / "rloo_summary.json").read_bytes()
        for step in (0, 1):
            assert json.loads((dev / f"step_{step}/eval_summary.json").read_text())["episodes"] == 3
        a, b = (torch.load(d / "latest.pt", weights_only=True) for d in (dev, control))
        assert len(a["rng"]) == len(b["rng"]) == 2
        for left, right in zip(a["rng"], b["rng"]):
            assert left["python"] == right["python"]
            assert torch.equal(left["cpu"], right["cpu"])


if __name__ == "__main__":
    {"rloo": _rloo_worker, "eval": _eval_worker, "setup": _setup_worker,
     "ragged": _ragged_worker, "sft_failure": _sft_failure_worker,
     "training_io": _training_io_worker}[sys.argv[1]](Path(sys.argv[2]))
