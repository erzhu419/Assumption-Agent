"""CPU integration of the closed-menu training, export, evaluation and replay CLIs."""

import json
import shutil
import sys
from math import log
from types import SimpleNamespace

import pytest
import torch

from hegel_o2o import (
    _g1_model, _g1_training as training, g1_diagnostics, g1_eval, g1_report,
    train_rivals, train_rloo, train_sft,
)
from hegel_o2o._g1_option_a import INSTRUCTIONS, build_option_a_design_b, shared_dataset_sha256
from hegel_o2o.g1_data import build_release_manifest, save_release_manifest
from test_g1_training import _TinyLM, _tiny_model


PROTOCOL = "closed_menu_v2"
ENVELOPES = {
    "hegel_o2o": "<calc>0</calc>",
    "flat_memory": '<calc>0</calc><mem>{"op":"NOOP"}</mem>',
    "standard_r1": "<reason>0</reason>",
}


def _cpu_loader(arm):
    """Use a four-token causal model with distinct repair and commit labels."""
    def load(*args, **kwargs):
        bundle = _tiny_model(*args, **kwargs)
        tokenizer = bundle.tokenizer
        encode, decode = tokenizer.encode, tokenizer.decode

        def encode_text(text, *, add_special_tokens):
            if text.startswith("<"):
                # Three synthetic response IDs followed by encode_turn's EOS.
                return [0, 0, 2 if "<commit>" in text else 1]
            return encode(text, add_special_tokens=add_special_tokens)

        tokenizer.encode = encode_text
        tokenizer.decode = lambda ids, **kw: ENVELOPES[arm] + decode(ids, **kw)
        return bundle

    return load


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_closed_menu_three_arm_training_and_replay(tmp_path, monkeypatch):
    release = build_release_manifest(seed=0, train_count=12, dev_count=18,
                                     locked_pilot_count=0, confirm_count=0)
    manifest = tmp_path / "manifest.json"
    save_release_manifest(release, manifest)
    release_args = ["--manifest-path", str(manifest), "--manifest-digest", release.manifest_digest()]
    common = [*release_args, "--protocol", PROTOCOL]
    limits = ["--max-turns", "2", "--max-new-tokens", "3"]

    def save_adapter(self, directory, **kwargs):
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"lora.weight": self.lora.default.weight.detach()}, directory / "adapter_model.safetensors")

    monkeypatch.setattr(training, "device", lambda: torch.device("cpu"))
    monkeypatch.setattr(_TinyLM, "save_pretrained", save_adapter, raising=False)
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(
        load_file=lambda path, device: torch.load(path, map_location=device, weights_only=True)))
    monkeypatch.setitem(g1_report.BOOTSTRAP, "n_boot", 10)
    supervised, eval_dirs = set(), {}
    for arm, envelope in ENVELOPES.items():
        loader = _cpu_loader(arm)
        for module in (train_sft, train_rloo, train_rivals, _g1_model):
            monkeypatch.setattr(module, "load_model", loader)
        sft, rl, evaluation = (tmp_path / arm / stage for stage in ("sft", "rloo", "eval"))
        eval_dirs[arm] = evaluation
        primary = arm == "hegel_o2o"
        sft_main = train_sft.main if primary else train_rivals.main
        sft_args = [] if primary else ["--arm", arm, "--stage", "sft"]
        sft_main([*common, *sft_args, "--ckpt-dir", str(sft), "--design-b-weight", "0.25",
                  "--beta-dpo", "0.1"])
        stats = _read(sft / "sft_summary.json")
        cfg = stats["config"]
        rows, pairs = cfg["supervised_rows"], cfg["design_b_pairs"]
        shared = cfg["shared_dataset_sha256"]
        preference = cfg["shared_preference_sha256"]
        supervised.add((shared, preference, rows, pairs))
        assert len(shared) == 64 and pairs > 0 and cfg["protocol"] == PROTOCOL
        assert len(preference) == 64
        assert stats["steps"] == (rows + 31) // 32
        assert stats["tokens"] == 4 * rows and stats["preference_tokens"] == 8 * pairs
        # The initial actor is uniform and identical to the frozen reference.
        # The separate batch means give CE log(4) and a zero-margin preference term.
        assert stats["loss_curve"][0] == pytest.approx(log(4) + 0.25 * log(2) / 384, abs=2e-6)

        rl_main = train_rloo.main if primary else train_rivals.main
        rl_args = [] if primary else ["--arm", arm, "--stage", "rloo"]
        opts = [*rl_args, "--sft-adapter", str(sft / "final_adapter"), "--groups-per-rank", "2",
                "--updates", "1", "--eval-steps", "1", "--ckpt-dir", str(rl), *limits]
        with pytest.raises(ValueError, match="protocol"):
            rl_main([*release_args, *opts])
        rl_main([*common, *opts])
        summary = _read(rl / "rloo_summary.json")
        assert summary["reference_sha256"] == _read(sft / "final_adapter/g1_adapter.json")["adapter_sha256"]
        step, = summary["history"]
        assert step["updated"] and step["trajectories"] == 8
        assert step["tokens"] == step["replay_tokens"] > 0
        assert step["max_abs_sampling_replay_logprob_diff"] < 1e-6
        for stage in (sft, rl):
            stamp = _read(stage / "final_adapter/g1_adapter.json")
            checkpoint = torch.load(stage / "latest.pt", map_location="cpu", weights_only=True)
            config = checkpoint["extra"]["config"]
            assert stamp["protocol"] == config["protocol"] == PROTOCOL
            assert stamp["shared_dataset_sha256"] == config["shared_dataset_sha256"] == shared
            assert stamp["adapter_sha256"] == checkpoint["adapter_sha256"]
            expected = dict(protocol=PROTOCOL, shared_dataset_sha256=shared, shared_preference_sha256=preference,
                            sft_epochs=1, sft_global_batch_size=32,
                            sft_supervised_rows=rows, sft_completed_updates=stats["steps"],
                            sft_target_updates=stats["steps"], sft_complete=True, design_b_pairs_applied=pairs,
                            design_b_weight=.25, beta_dpo=.1, rloo_initialized_from_sft=stage == rl)
            loaded = _g1_model.adapter_metadata(stage / "latest.pt", arm=arm, manifest_digest=release.manifest_digest())
            for source in (config, stamp, loaded):
                assert training.training_provenance(source) == expected

        g1_eval.main([*common, *limits, "--arm", arm, "--adapter", str(rl / "final_adapter"),
                      "--output-dir", str(evaluation)])
        summary = _read(evaluation / "eval_summary.json")
        assert summary["profile"]["protocol"] == PROTOCOL and summary["trained_arms"] == [arm]
        assert summary["shared_dataset_sha256"] == shared
        assert training.training_provenance(summary) == expected
        assert training.training_provenance(_read(rl / "step_1/eval_summary.json")) == expected
        assert summary["binding_demand_crossover_n"] > 0
        traces = (evaluation / "raw_traces.jsonl").read_bytes()
        assert traces == (rl / "step_1/raw_traces.jsonl").read_bytes()
        turn = json.loads(traces.splitlines()[0])["turns"][0]
        assert INSTRUCTIONS[arm] in turn["prompt"] and turn["stop_reason"] == "wire_complete"
        assert turn["raw_output"] == envelope + turn["wire_action"]

    assert len(supervised) == 1
    output = ["--manifest-path", str(manifest), "--output-dir", str(tmp_path / "audit")]
    diagnostics = g1_diagnostics.main([
        *output, "--verify-rebuild", *(arg for path in eval_dirs.values() for arg in ("--eval-dir", str(path)))])
    assert diagnostics["verification_passed"] and set(diagnostics["arms"]) == set(ENVELOPES)
    report = g1_report.main([
        *output, *(arg for arm, path in eval_dirs.items() for arg in ("--eval-dir", f"{arm}={path}"))])
    assert report["same_inference_profile"] and report["n_parents"] == 18
    assert len(report["gate_g1b_checks"]) == 7 and len(report["closed_menu_v2_checks"]) == 8
    assert report["closed_menu_v2_checks"]["training_parity_verified"] is True
    saved = _read(tmp_path / "audit/g1_report.json")
    assert saved["shared_preference_sha256"] == preference
    for arm in ENVELOPES:
        assert training.training_provenance(saved["arms"][arm]) == expected
    assert set(report["option_a_dev_screens"]["trained_arms"]) == set(ENVELOPES)


def test_design_b_digest_tracks_order_and_zero_weight_skips_pairs(tmp_path):
    release = build_release_manifest(0, 12, 0, 0, confirm_count=0)
    bundle = _cpu_loader("hegel_o2o")()
    pairs = build_option_a_design_b(release, tokenizer=bundle.tokenizer)
    assert len(pairs) > 1 and shared_dataset_sha256(pairs) != shared_dataset_sha256(pairs[::-1])
    common = ["--protocol", PROTOCOL, "--ckpt-dir", str(tmp_path)]
    assert train_rivals._parse_args([*common, "--stage", "sft", "--arm", "standard_r1"]).design_b_weight == 0
    args = train_sft._parse_args(common)
    assert args.design_b_weight == 0
    bundle.export = lambda *args, **kwargs: None
    summary = train_sft.fit_sft(bundle, release, args)
    config = summary["config"]
    assert config["design_b_pairs"] == len(pairs) and config["design_b_pairs_applied"] == 0
    assert config["shared_preference_sha256"] is None and summary["preference_tokens"] == 0
    args.design_b_weight = .25
    _, counts = train_sft._examples(release, bundle.tokenizer, args)
    assert counts["shared_preference_sha256"] == shared_dataset_sha256(pairs)


def test_equal_update_counts_do_not_certify_different_sft_schedules(tmp_path):
    release = build_release_manifest(0, 12, 0, 0, confirm_count=0)
    learned, summaries = {}, {}
    for arm, epochs, batch in (("hegel_o2o", 1, 65), ("standard_r1", 2, 130)):
        bundle = _cpu_loader(arm)()
        bundle.export = lambda *args, **kwargs: None
        args = train_sft._parse_args(["--protocol", PROTOCOL, "--design-b-weight", ".25",
                                      "--epochs", str(epochs), "--grad-accum-steps", str(batch),
                                      "--ckpt-dir", str(tmp_path / arm)])
        result = train_sft.fit_sft(bundle, release, args, arm=training.TrainingArm(arm))
        stamp = training.training_provenance(result["config"])
        assert result["steps"] == 2
        assert (stamp["sft_epochs"], stamp["sft_global_batch_size"]) == (epochs, batch)
        assert stamp["design_b_pairs_applied"] == epochs * result["config"]["design_b_pairs"] > 0
        learned[arm] = dict(stamp, trained=True, rloo_initialized_from_sft=True)
        summaries[arm] = dict(profile=dict(protocol=PROTOCOL))
    assert g1_report._training_parity(learned, summaries) is False


def test_partial_sft_checkpoint_and_uninitialized_rloo_cannot_claim_completion(tmp_path, monkeypatch):
    release = build_release_manifest(0, 12, 0, 0, confirm_count=0)
    loader = _cpu_loader("hegel_o2o")
    bundle = loader()
    bundle.export = lambda *args, **kwargs: None
    args = train_sft._parse_args(["--protocol", PROTOCOL, "--design-b-weight", ".25",
                                  "--ckpt-dir", str(tmp_path), "--save-steps", "1"])
    partial = tmp_path / "partial.pt"
    save = training.save_checkpoint

    def capture(path, *values, **kwargs):
        save(path, *values, **kwargs)
        if kwargs["global_step"] == 1:
            shutil.copyfile(path, partial)

    monkeypatch.setattr(training, "save_checkpoint", capture)
    complete = train_sft.fit_sft(bundle, release, args)
    arm = training.TrainingArm()
    opts = train_rloo._parse_args(["--protocol", PROTOCOL, "--sft-adapter", str(partial)])
    stamp = train_rloo._protocol_metadata(loader(adapter=partial), release, opts, arm)
    assert stamp["sft_completed_updates"] == 1 < stamp["sft_target_updates"] == complete["steps"]
    assert stamp["rloo_initialized_from_sft"] is True and stamp["sft_complete"] is False
    opts = train_rloo._parse_args(["--protocol", PROTOCOL, "--allow-uninitialized-rloo"])
    stamp = train_rloo._protocol_metadata(loader(), release, opts, arm)
    assert stamp["rloo_initialized_from_sft"] is stamp["sft_complete"] is False
    assert stamp["sft_epochs"] == stamp["sft_global_batch_size"] == 0
    assert stamp["sft_supervised_rows"] == stamp["sft_completed_updates"] == stamp["design_b_pairs_applied"] == 0
    assert stamp["shared_preference_sha256"] is None
    args.resume_from = partial
    assert train_sft.fit_sft(bundle, release, args)["config"] == complete["config"]
