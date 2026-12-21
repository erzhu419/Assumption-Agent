"""CPU regressions for the locked canary profile, gradients and restart checks."""

import ctypes as ct
import hashlib
import json
import os
import sys
import weakref
from contextlib import nullcontext
from copy import deepcopy
from itertools import product
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from hegel_o2o import canary


def test_sequence_budget_defaults_and_explicit_stress_profile():
    args = canary._parse_args(["--mode", "full"])
    assert (args.prefix_len, args.actor_tokens, args.total_seq_len) == (1152, 384, 1536)
    assert args.decode_batch_size == 2
    stress = canary._parse_args(["--mode", "full", "--total-seq-len", "1920"])
    assert (stress.prefix_len, stress.actor_tokens) == (1536, 384)
    assert canary._parse_args(["--mode", "cpu-bench", "--workers", "64"]).tasks_per_domain >= 64
    with pytest.raises(SystemExit):
        canary._parse_args(["--mode", "full", "--actor-tokens", "1536"])
    with pytest.raises(SystemExit):
        canary._parse_args(["--mode", "full", "--decode-batch-size", "3"])


def _card_report(host="node007", index=0):
    errors = {"loss_max_abs_diff": 0.0, "gradient_max_abs_diff": 1e-7, "logprob_max_abs_diff": 0.0}
    bf16 = host != "node007"
    dtype = "torch.bfloat16" if bf16 else "torch.float16"
    return {
        "environment": {"hostname": host},
        "card": {"uuid": f"{host}-{index}", "compute_capability": "8.6" if bf16 else "7.5",
                 "name": "NVIDIA GeForce RTX 3080 Ti" if bf16 else "NVIDIA GeForce RTX 2080 Ti",
                 "native_bf16": bf16},
        "model": canary.DEFAULT_MODEL, "qwen3_4b": True, "embeddings_tied": True,
        "target_dtype": dtype, "grad_scaler": not bf16,
        "four_bit_compute_after_forward": {dtype: 219},
        "post_peft": {
            "torch.uint8": {"parameters": 1_500_000_000, "trainable_parameters": 0},
            dtype: {"parameters": 990_000_000, "trainable_parameters": 0},
            "torch.float32": {"parameters": 66_500_000, "trainable_parameters": 33_030_144},
        },
        "steps": 10, "lora_r": 16, "lora_alpha": 32, "total_seq_len": 1536,
        "actor_tokens": 384, "prefix_length": 1152, "group_size": 4, "chunk_size": 64,
        "decode_batch_size": 4,
        "trainable_parameters": 33_030_144, "vram_limit_bytes": 9_500_000_000,
        "nvml_peak_bytes": 9_499_999_999, "cuda_peak_allocated_bytes": 7_000_000_000,
        "cuda_peak_reserved_bytes": 8_000_000_000,
        "nvml_phase_bytes": {phase: [1024] * (1 if phase == "after_load" else 11)
                             for phase in canary.PHASES},
        "iterations": [{"step": i, "warmup": i == 0, "fp16_overflow": False,
                        "updated": True, "grad_norm_before_clip": 0.1,
                        "loss": 0.2, "sampled_kl": 0.001}
                       for i in range(11)],
        "fp16_overflow_skips": 0, "successful_updates": 10,
        "tokens_per_second": {"r_d": 25, "r_b": 30, "r_f": 50},
        "parity": errors.copy(), "real_model_parity": errors.copy(), "real_model_parity_ok": True,
        "checkpoint_next_step_parity_ok": True, "checkpoint_max_abs_diff": 0.0,
        "checkpoint_next_step_max_abs_diff": 0.0, "snapshot_sha256": "a" * 64,
        "tokenizer_sha256": "b" * 64, "chat_template_sha256": "c" * 64,
        "g0_qualified": True, "passed": True,
    }


@pytest.mark.parametrize("key,value", [
    ("steps", 9), ("lora_r", 8), ("lora_alpha", 16), ("actor_tokens", 383),
    ("total_seq_len", 1535), ("prefix_length", 1536), ("group_size", 3),
    ("trainable_parameters", 33_030_143), ("qwen3_4b", False), ("chunk_size", 32),
    ("model", "wrong"), ("post_peft", {}), ("grad_scaler", False),
    ("decode_batch_size", True), ("decode_batch_size", 2.0), ("decode_batch_size", 3),
    ("four_bit_compute_after_forward", {"torch.float32": 219}),
    ("real_model_parity_ok", False), ("checkpoint_next_step_parity_ok", False),
    ("checkpoint_next_step_max_abs_diff", 1e-4), ("successful_updates", 0),
    ("vram_limit_bytes", 10_000_000_000), ("iterations", []), ("nvml_phase_bytes", {}),
    ("nvml_peak_bytes", 9_500_000_000), ("cuda_peak_allocated_bytes", 9_500_000_000),
    ("cuda_peak_reserved_bytes", 9_500_000_000),
])
def test_per_card_g0_rejects_drift_and_incomplete_evidence(key, value):
    report = _card_report()
    assert canary._g0_qualified(report)
    report[key] = value
    assert not canary._g0_qualified(report)


@pytest.mark.parametrize("reserved,qualified", [(9_499_999_999, True), (9_500_000_000, False)])
def test_full_uses_actual_allocator_peaks(monkeypatch, reserved, qualified):
    args = canary._parse_args(["--mode", "full", "--decode-batch-size", "4"])
    fixture = _card_report()
    del fixture["card"]["native_bf16"]
    monkeypatch.setenv("SCHEDULEURM_NODE", "node007")
    monkeypatch.setattr(canary, "probe", lambda: fixture["environment"])
    monkeypatch.setattr(canary, "_bf16", lambda *args: False)
    monkeypatch.setattr(canary, "_monitor_card", lambda *args: nullcontext())
    monkeypatch.setattr(canary, "tiny_batch_parity", lambda _: fixture["parity"])
    monkeypatch.setattr(torch, "manual_seed", lambda _: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 8_000_000_000)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: reserved)

    def run(args, report, *unused):
        report.update({k: v for k, v in fixture.items()
                       if k not in ("passed", "g0_qualified", "decode_batch_size")})

    monkeypatch.setattr(canary, "_training_run", run)
    report = {}
    canary.full(args, report)
    assert report["logical_node"] == "node007"
    assert report["decode_batch_size"] == 4
    assert report["card"]["native_bf16"] is False
    assert report["cuda_peak_allocated_bytes"] == 8_000_000_000
    assert report["cuda_peak_reserved_bytes"] == reserved
    assert report["passed"] is report["g0_qualified"] is qualified


def _cohort():
    cards = [_card_report(host, index)
             for host, count in (("node007", 4), ("jtl110gpu", 2), ("jtl110gpu2", 2))
             for index in range(count)]
    cpus = [{"hostname": host, "workers": 64, "tasks_per_domain": 64, "g0_qualified": True, "passed": True,
             "domains": {d: {"full_rebuild_parity": 1, "timeout_rate": 0, "calls_per_second": 100,
                             "latency_ms": {"p50": 1, "p95": 2, "p99": 2.5}}
                         for d in ("D1", "D2", "D3")}} for host in ("node004", "node005")]
    return cards, cpus


def test_cluster_requires_all_unique_cards_same_snapshot_and_both_cpu_hosts():
    cards, cpus = _cohort()
    assert canary.cluster_g0_qualified(cards, cpus)
    assert not canary.cluster_g0_qualified(cards[1:], cpus)
    assert not canary.cluster_g0_qualified(cards, cpus[:1])
    duplicate = deepcopy(cards)
    duplicate[1]["card"] = cards[0]["card"]
    assert not canary.cluster_g0_qualified(duplicate, cpus)
    cards[2]["snapshot_sha256"] = "d" * 64
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("size", [1, 2, 4])
def test_cluster_requires_one_explicit_decode_batch_size(size):
    cards, cpus = _cohort()
    for card in cards:
        card["decode_batch_size"] = size
    assert canary.cluster_g0_qualified(cards, cpus)
    cards[0]["decode_batch_size"] = 2 if size == 1 else 1
    assert canary._g0_qualified(cards[0])
    assert not canary.cluster_g0_qualified(cards, cpus)
    del cards[0]["decode_batch_size"]
    assert not canary._g0_qualified(cards[0])
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("index,skips,qualified", [
    (0, [1], True), (0, [0, 1, 2], True), (0, [1, 2, 3], False), (0, list(range(1, 10)), False),
    (4, [0], False), (4, [1], False),
])
def test_cluster_enforces_precision_specific_update_rates(index, skips, qualified):
    cards, cpus = _cohort()
    card = cards[index]
    for step in skips:
        card["iterations"][step].update(fp16_overflow=True, updated=False, grad_norm_before_clip=None)
    card.update(fp16_overflow_skips=len(skips), successful_updates=card["steps"] - sum(i > 0 for i in skips))
    assert canary._measurements_ok(card) is qualified
    assert canary.cluster_g0_qualified(cards, cpus) is qualified


def test_bf16_requires_every_measured_update_even_without_overflow():
    cards, cpus = _cohort()
    card = cards[4]
    card["iterations"][1].update(updated=False, grad_norm_before_clip=0.0)
    card["successful_updates"] -= 1
    assert not canary._measurements_ok(card)
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("field", canary.G0_DIGESTS)
def test_cluster_checks_pinned_digests_even_if_all_cards_agree(field):
    cards, cpus = _cohort()
    expected = MappingProxyType({key: cards[0][key] for key in canary.G0_DIGESTS})
    assert canary.cluster_g0_qualified(cards, cpus, expected_digests=expected)
    for card in cards:
        card[field] = "0" * 64
    assert canary.cluster_g0_qualified(cards, cpus)
    assert not canary.cluster_g0_qualified(cards, cpus, expected_digests=expected)


def test_cluster_rejects_malformed_digest_pins():
    cards, cpus = _cohort()
    expected = {key: cards[0][key] for key in canary.G0_DIGESTS}
    partial = expected.copy()
    del partial["tokenizer_sha256"]
    for malformed in (list(expected.items()), {}, partial, dict(expected, extra="d" * 64),
                      dict(expected, snapshot_sha256="z" * 64), dict(expected, snapshot_sha256="a" * 63),
                      dict(expected, snapshot_sha256=123)):
        assert not canary.cluster_g0_qualified(cards, cpus, expected_digests=malformed)


def test_real_hostnames_qualify_without_changing_the_os_identity():
    cards, cpus = _cohort()
    aliases = {"huiwei-Super-Server": "jtl110gpu", "erzhu419-Super-Server": "jtl110gpu2"}
    assert canary.HOST_ALIASES == aliases
    with pytest.raises(TypeError):
        canary.HOST_ALIASES["other"] = "jtl110gpu"
    for hostname, node in aliases.items():
        for report in cards:
            if report["environment"]["hostname"] == node:
                report["environment"]["hostname"] = hostname + ".cluster"
                assert canary._g0_qualified(report)
                report["logical_node"] = node
    assert canary.cluster_g0_qualified(cards, cpus)
    assert cards[4]["environment"]["hostname"] == "huiwei-Super-Server.cluster"
    cards[4]["logical_node"] = "jtl110gpu2"
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("hostname,changes", [
    ("unknown", {}),
    ("huiwei-Super-Server", {"compute_capability": "8.9"}),
    ("huiwei-Super-Server", {"name": "NVIDIA GeForce RTX 3090"}),
    ("huiwei-Super-Server", {"name": "RTX 4060", "compute_capability": "8.9"}),
])
def test_logical_node_cannot_override_host_or_card_identity(hostname, changes):
    cards, cpus = _cohort()
    report = cards[4]
    report["environment"].update(hostname=hostname, logical_node="jtl110gpu")
    report["card"].update(changes)
    assert not canary._g0_qualified(report)
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("cli,scheduler", [("jtl110gpu2", "jtl110gpu"), ("jtl110gpu", "jtl110gpu2")])
def test_full_rejects_inconsistent_node_assertions_before_loading(monkeypatch, cli, scheduler):
    monkeypatch.setattr(canary, "probe", lambda: {"hostname": "huiwei-Super-Server"})
    monkeypatch.setenv("SCHEDULEURM_NODE", scheduler)
    report = {}
    with pytest.raises(ValueError, match="does not match hostname"):
        canary.full(canary._parse_args(["--mode", "full", "--host-alias", cli]), report)
    assert report["environment"]["hostname"] == "huiwei-Super-Server"
    assert report["logical_node"] == "jtl110gpu"


def test_cpu_host_requirement_can_be_explicitly_limited_to_one_linux_node():
    cards, cpus = _cohort()
    assert canary.cluster_g0_qualified(cards, cpus[:1], required_cpu_hosts={"node004"})
    assert not canary.cluster_g0_qualified(cards, cpus[1:], required_cpu_hosts={"node004"})
    assert not canary.cluster_g0_qualified(cards, [], required_cpu_hosts=set())
    cpus[0]["hostname"] = "jtl110cpu"
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("changes", [
    {"steps": 9}, {"lora_r": 8}, {"total_seq_len": 1535, "prefix_length": 1151},
    {"prefix_length": 1, "actor_tokens": 1535}, {"prefix_length": 1153, "actor_tokens": 383},
    {"nvml_peak_bytes": 9_500_000_000}, {"cuda_peak_allocated_bytes": 9_500_000_000},
    {"cuda_peak_reserved_bytes": 9_500_000_000}, {"nvml_phase_bytes": {}},
    {"snapshot_sha256": None, "tokenizer_sha256": None, "chat_template_sha256": None},
    {"post_peft": {"torch.float32": {"parameters": 4_000_000_000, "trainable_parameters": 33_030_144}}},
])
def test_same_invalid_profile_on_all_cards_cannot_qualify(changes):
    cards, cpus = _cohort()
    for report in cards:
        report.update(changes)
        assert not canary._g0_qualified(report)
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("field", ["snapshot_sha256", "tokenizer_sha256", "chat_template_sha256"])
@pytest.mark.parametrize("value", [None, "a" * 63, "b" * 65, "z" * 64, 0])
def test_each_digest_requires_a_sha256_hex_string_even_if_all_cards_agree(field, value):
    cards, cpus = _cohort()
    for report in cards:
        report[field] = value
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("index,changes", [
    (0, {"name": "RTX 4060", "compute_capability": "8.9"}),
    (4, {"compute_capability": "7.5"}), (6, {"compute_capability": "8.9"}),
    (5, {"native_bf16": False}), (7, {"native_bf16": None}),
])
def test_selected_card_must_support_the_host_precision_profile(index, changes):
    cards, cpus = _cohort()
    cards[index]["card"].update(changes)
    assert not canary._g0_qualified(cards[index])
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("tokenizer,weights", [
    ("tokenizer.json", "model.safetensors"), ("tokenizer_config.json", "pytorch_model.bin"),
])
def test_snapshot_preserves_digest_and_excludes_only_hub_download_metadata(tmp_path, tokenizer, weights):
    digest = hashlib.sha256()
    files = {"config.json": b"{}", tokenizer: b"{}", weights: b"weights"}
    for name, data in sorted(files.items()):
        (tmp_path / name).write_bytes(data)
        digest.update(name.encode() + b"\0" + len(data).to_bytes(8, "big") + data)
    hub = tmp_path / ".cache" / "huggingface"
    (hub / "download" / "shards").mkdir(parents=True)
    (hub / "download" / "shards" / "model.metadata").write_text("temporary")
    (hub / ".gitignore").write_text("*")
    assert canary._snapshot(tmp_path) == (tmp_path, digest.hexdigest())

    previous = digest.hexdigest()
    for name in (".cache/weights", ".cache/huggingface/custom", "sub/.cache/huggingface/download/model"):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"include me")
        current = canary._snapshot(tmp_path)[1]
        assert current != previous
        previous = current


@pytest.mark.parametrize("missing", ["config.json", "tokenizer.json", "model.safetensors"])
def test_snapshot_requires_config_tokenizer_and_weights(tmp_path, missing):
    for name in {"config.json", "tokenizer.json", "model.safetensors"} - {missing}:
        (tmp_path / name).write_bytes(b"{}")
    with pytest.raises(FileNotFoundError):
        canary._snapshot(tmp_path)


def test_snapshot_requires_index_and_every_distinct_hashed_shard(tmp_path):
    first, second = "part-1.safetensors", ".cache/part-2.safetensors"
    (tmp_path / ".cache").mkdir()
    for name in ("config.json", "tokenizer.json", first, second):
        (tmp_path / name).write_bytes(b"{}")
    with pytest.raises(FileNotFoundError):
        canary._snapshot(tmp_path)

    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="weight_map"):
        canary._snapshot(tmp_path)
    index.write_text(json.dumps({"weight_map": {"a": first, "b": first, "c": second}}))
    digest = canary._snapshot(tmp_path)[1]
    (tmp_path / second).write_bytes(b"changed")
    assert canary._snapshot(tmp_path)[1] != digest
    (tmp_path / second).unlink()
    with pytest.raises(FileNotFoundError):
        canary._snapshot(tmp_path)

    excluded = ".cache/huggingface/download/part-2.safetensors"
    (tmp_path / excluded).parent.mkdir(parents=True)
    (tmp_path / excluded).write_bytes(b"exists but excluded from hash")
    index.write_text(json.dumps({"weight_map": {"a": first, "b": excluded}}))
    with pytest.raises(FileNotFoundError):
        canary._snapshot(tmp_path)


@pytest.mark.parametrize("legacy", [False, True])
def test_model_loader_prefers_dtype_and_supports_older_transformers(monkeypatch, legacy):
    calls = []

    def load(path, local_files_only, **kwargs):
        assert path == "snapshot" and local_files_only
        calls.append(kwargs)
        if legacy and "dtype" in kwargs:
            raise TypeError("unexpected keyword argument 'dtype'")
        return "model"

    module = SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=load))
    monkeypatch.setitem(sys.modules, "transformers", module)
    assert canary._load_base("snapshot", torch.float16, local_files_only=True) == "model"
    expected = [{"dtype": torch.float16}]
    if legacy:
        expected.append({"torch_dtype": torch.float16})
    assert calls == expected


def test_dtype_census_measures_trainable_weights_independently_of_frozen_reference():
    model = torch.nn.Module()
    model.base = torch.nn.Parameter(torch.zeros(11, dtype=torch.uint8), requires_grad=False)
    model.embedding = torch.nn.Parameter(torch.zeros(4, dtype=torch.float16), requires_grad=False)
    model.lora_A = torch.nn.Parameter(torch.zeros(8, dtype=torch.float32))
    model.reference = torch.nn.Parameter(torch.zeros(8, dtype=torch.float32), requires_grad=False)
    assert canary._census(model) == {
        "torch.uint8": {"parameters": 11, "trainable_parameters": 0, "bytes": 11},
        "torch.float16": {"parameters": 4, "trainable_parameters": 0, "bytes": 8},
        "torch.float32": {"parameters": 16, "trainable_parameters": 8, "bytes": 64},
    }


@pytest.mark.parametrize("dtype,key,value", [
    ("torch.uint8", "parameters", 0), ("torch.float16", "parameters", 0),
    ("torch.uint8", "trainable_parameters", 1), ("torch.float16", "trainable_parameters", 1),
    ("torch.float32", "parameters", 33_030_143), ("torch.float32", "trainable_parameters", 33_030_143),
])
def test_dtype_census_requires_frozen_base_and_fp32_lora(dtype, key, value):
    cards, cpus = _cohort()
    cards[0]["post_peft"][dtype][key] = value
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.mark.parametrize("key,value", [
    ("tasks_per_domain", None), ("tasks_per_domain", 1), ("tasks_per_domain", 8),
    ("tasks_per_domain", 63), ("workers", 63), ("workers", 64.5),
    ("latency_ms", None), ("latency_ms", {}), ("latency_ms", {"p50": 1, "p95": 2}),
    ("p50", False), ("p50", 0), ("p50", -1), ("p95", "2"), ("p95", float("nan")),
    ("p99", float("inf")), ("p99", 1), ("full_rebuild_parity", 0.99),
    ("timeout_rate", 0.01), ("calls_per_second", 0),
])
def test_aggregate_rechecks_cpu_samples_even_with_success_flags(key, value):
    cards, cpus = _cohort()
    cpu = cpus[0]
    domain = cpu["domains"]["D2"]
    row = cpu if key in cpu else domain if key in domain else domain["latency_ms"]
    if value is None:
        del row[key]
    else:
        row[key] = value
    assert not canary.cluster_g0_qualified(cards, cpus)


@pytest.fixture
def sequential_cpu_pool(monkeypatch):
    barrier = SimpleNamespace(wait=lambda timeout: None)
    context = SimpleNamespace(Barrier=lambda count: barrier)
    monkeypatch.setattr(canary.multiprocessing, "get_context", lambda method: context)
    pool = SimpleNamespace(submit=lambda func: SimpleNamespace(result=func), map=map)
    monkeypatch.setattr(canary, "ProcessPoolExecutor", lambda *args, **kwargs: nullcontext(pool))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(key, "1")


@pytest.mark.parametrize("workers,tasks", [(4, 1), (63, 1), (64, 1), (64, 8)])
def test_real_verifiers_with_too_few_tasks_cannot_qualify(sequential_cpu_pool, workers, tasks):
    report = canary.cpu_bench(workers, tasks)
    assert report["passed"] is True and report["g0_qualified"] is False
    for row in report["domains"].values():
        assert set(row["latency_ms"]) == {"p50", "p95", "p99"}


@pytest.mark.parametrize("workers,qualified", [(4, False), (63, False), (64, True)])
def test_cpu_smoke_vs_qualification(monkeypatch, sequential_cpu_pool, workers, qualified):
    monkeypatch.setattr(canary, "_verify", lambda *args: (0.001, False, True))
    report = canary.cpu_bench(workers, 64)
    assert report["passed"] is True and report["g0_qualified"] is qualified


@pytest.mark.parametrize("sample", [
    (float("nan"), False, True), (0, False, True), (0.001, True, True), (0.001, False, False),
])
def test_cpu_bench_requires_valid_timings_and_perfect_results(monkeypatch, sequential_cpu_pool, sample):
    monkeypatch.setattr(canary, "_verify", lambda *args: sample)
    report = canary.cpu_bench(64, 64)
    assert report["passed"] is report["g0_qualified"] is False


def test_exact_two_step_trajectory_kl_gradient():
    # Only a first action of 1 changes the second distribution relative to the reference.
    params = torch.tensor([0.0, 0.0, 9.0], dtype=torch.float64)
    params[2] = params[2].log()
    params.requires_grad_()
    reference = torch.full((2,), 0.5, dtype=torch.float64, requires_grad=True).log()
    sampled, exact = [], []
    for first, second in product((0, 1), repeat=2):
        logits = params[[0, 1 + first]]
        signs = torch.tensor([2 * first - 1, 2 * second - 1])
        actor = torch.nn.functional.logsigmoid(logits * signs)
        probability = actor.sum().exp()
        sampled.append(probability.detach() * canary.trajectory_loss(actor, reference, 0.0))
        exact.append(probability * canary.KL_COEFFICIENT * (actor - reference.detach()).mean())
    gradient, ref_grad = torch.autograd.grad(sum(sampled), (params, reference),
                                             allow_unused=True, retain_graph=True)
    assert ref_grad is None
    truth, = torch.autograd.grad(sum(exact), (params,))
    torch.testing.assert_close(gradient, truth, atol=1e-14, rtol=1e-12)
    assert float(gradient[0]) == pytest.approx(0.00046008025896)


@pytest.mark.parametrize("batch_size,group_size,widths", [
    (1, 4, [1, 1, 1, 1]), (2, 4, [2, 2]), (4, 4, [4]), (2, 5, [2, 2, 1]),
])
def test_generate_batches_siblings_and_releases_each_cache(batch_size, group_size, widths):
    args = canary._parse_args(["--mode", "full", "--decode-batch-size", str(batch_size),
                               "--group-size", str(group_size), "--total-seq-len", "5", "--actor-tokens", "3"])
    prefix = torch.tensor([[10, 11]])
    calls, caches, inspections = [], [], []

    class Cache:
        pass

    def forward(input_ids, past_key_values, use_cache, return_dict):
        assert use_cache and return_dict
        size, length = input_ids.shape
        calls.append((size, length))
        if past_key_values is None:
            assert not caches or caches[-1]() is None
            torch.testing.assert_close(input_ids, prefix.repeat(size, 1))
            cache = Cache()
            caches.append(weakref.ref(cache))
            ids = torch.arange(size)[:, None].expand(size, length)
        else:
            assert past_key_values is caches[-1]()
            cache = past_key_values
            ids = input_ids + 1
        logits = torch.full((size, length, 12), -torch.inf).scatter_(-1, ids.unsqueeze(-1), 0)
        return SimpleNamespace(last_hidden_state=logits, past_key_values=cache)

    base = SimpleNamespace(base_model=forward, get_output_embeddings=torch.nn.Identity)
    sequences = canary._generate(base, prefix, args, lambda: inspections.append(len(calls)))
    assert inspections == [1]
    assert calls == [(size, length) for size in widths for length in (2, 1, 1)]
    assert all(cache() is None for cache in caches)
    assert len(sequences) == group_size
    assert all(seq.shape == (1, args.total_seq_len) for seq in sequences)
    assert torch.cat(sequences).tolist() == [
        [10, 11, i, i + 1, i + 2] for size in widths for i in range(size)
    ]


@pytest.mark.parametrize("missing", [None, ()])
def test_generate_requires_a_populated_cache(missing):
    base = SimpleNamespace(base_model=lambda **kwargs: SimpleNamespace(past_key_values=missing))
    with pytest.raises(RuntimeError, match="KV cache missing"):
        canary._generate(base, torch.tensor([[1]]), canary._parse_args(["--mode", "full"]))


def test_duplicate_trajectories_do_not_cancel_the_stress_gradient():
    args = SimpleNamespace(actor_tokens=3, group_size=4, decode_batch_size=2)
    calls = []

    def forward(input_ids, **kwargs):
        calls.append(input_ids.shape)
        # The second token's sampling probability rounds to zero until the first is excluded.
        logits = torch.tensor([0.0, -1000.0]).expand(*input_ids.shape, 2)
        return SimpleNamespace(last_hidden_state=logits, past_key_values=object())

    base = SimpleNamespace(base_model=forward, get_output_embeddings=torch.nn.Identity)
    sequences = canary._generate(base, torch.tensor([[1]]), args)
    assert len(calls) == 6
    assert torch.cat(sequences).tolist() == [[1, 0, 0, 0]] * 3 + [[1, 0, 0, 1]]
    advantages = canary._stress_advantages(sequences, 1, 2)
    logits = torch.nn.Parameter(torch.zeros(2))
    for seq, advantage in zip(sequences, advantages):
        actor = logits.log_softmax(-1)[seq[0, 1:]]
        canary.trajectory_loss(actor, actor.detach(), advantage, args.group_size).backward()
    assert logits.grad.norm() > 0


def test_stress_advantages_use_actor_tokens_before_a_shared_eos_tail():
    sequences = [torch.tensor([[7, 8, token, 2, 2, 2]]) for token in (9, 3, 7, 1)]
    advantages = canary._stress_advantages(sequences, 2, 16)
    rewards = torch.tensor([(4 * token + 12) / 160 for token in (9, 3, 7, 1)])
    torch.testing.assert_close(advantages, (rewards - rewards.mean()) * 4 / 3)
    assert advantages.abs().min() > 0
    assert abs(advantages.sum()) < 1e-7


def test_identical_actor_spans_get_deterministic_centered_rank_advantages():
    sequences = [torch.tensor([[i, 2, 2, 2]]) for i in range(4)]
    advantages = canary._stress_advantages(sequences, 1, 151_936)
    torch.testing.assert_close(advantages, torch.linspace(-0.25, 0.25, 4) * 4 / 3)
    assert abs(advantages.sum()) < 1e-7
    assert torch.equal(advantages, canary._stress_advantages(sequences, 1, 151_936))


def test_tied_rewards_do_not_cancel_within_each_pair_of_duplicates():
    # Both actor spans have weighted sum 13. Opposite ranks would cancel for both pairs.
    first, second = torch.tensor([[9, 1, 4, 2]]), torch.tensor([[9, 3, 1, 2]])
    advantages = canary._stress_advantages([first, second, second, first], 1, 16)
    assert abs(advantages.sum()) < 1e-7
    assert abs(advantages[0] + advantages[3]) > 0.1


class _TinyAdapter(torch.nn.Module):
    """Deterministic CPU stand-in with a frozen tied head and two LoRA matrices."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=17)
        self.embedding = torch.nn.Embedding(17, 8).requires_grad_(False)
        self.head = torch.nn.Linear(8, 17, bias=False)
        self.head.weight = self.embedding.weight
        self.lora_A = torch.nn.Linear(8, 2, bias=False)
        self.lora_B = torch.nn.Linear(2, 8, bias=False)

    def get_output_embeddings(self):
        return self.head

    def get_base_model(self):
        return self

    def set_adapter(self, name):
        self.adapter = name

    def base_model(self, input_ids, **kwargs):
        x = self.embedding(input_ids)
        return SimpleNamespace(last_hidden_state=x + self.lora_B(self.lora_A(x)))


def test_model_slice_checks_loss_and_each_adapter_gradient(monkeypatch):
    base = _TinyAdapter()
    trainable = {key: p for key, p in base.named_parameters() if p.requires_grad}
    sequence = torch.arange(10)[None, :]
    args = SimpleNamespace(prefix_len=5, actor_tokens=5, group_size=4, chunk_size=64)
    errors = canary.real_model_parity(base, trainable, sequence, torch.zeros(5), args)
    assert max(errors.values()) < 1e-4
    original = canary._score

    def break_gradient(*args, **kwargs):
        lp = original(*args, **kwargs)
        return lp if kwargs["dense"] else lp + (lp - lp.detach())

    monkeypatch.setattr(canary, "_score", break_gradient)
    with pytest.raises(ArithmeticError, match="Real model parity"):
        canary.real_model_parity(base, trainable, sequence, torch.zeros(5), args)


@pytest.mark.parametrize("suffix,stride", [("_v3", 24), ("_v2", 24), ("", 16)])
def test_nvml_process_memory_selects_pid_and_retries_growing_lists(suffix, stride):
    name = "nvmlDeviceGetComputeRunningProcesses"
    calls = []

    def query(handle, count_ptr, rows):
        count = ct.cast(count_ptr, ct.POINTER(ct.c_uint))
        assert count[0] == len(rows) and ct.sizeof(rows[0]) == stride
        calls.append(len(rows))
        if len(calls) == 1:
            count[0] += 1
            return 7
        count[0] = 2
        rows[0].pid, rows[0].usedGpuMemory = 101, 999
        rows[1].pid, rows[1].usedGpuMemory = 102, 123
        return 0

    nvml = canary._NVML.__new__(canary._NVML)
    nvml.library = SimpleNamespace(**{name + "_v3": lambda *args: 3, name + suffix: query})
    assert nvml.process_memory(0, 102) == 123
    assert len(calls) == 2 and calls[1] > calls[0]
    assert nvml.process_memory(0, 103) is None


def test_unavailable_process_memory_cannot_replace_whole_card_accounting():
    nvml = canary._NVML.__new__(canary._NVML)
    nvml.library = SimpleNamespace()
    assert nvml.process_memory(0, 100) is None
    report = _card_report()
    report["nvml_process_peak_bytes"] = None
    assert canary._g0_qualified(report)
    report.update(nvml_process_peak_bytes=100, nvml_peak_bytes=report["vram_limit_bytes"])
    assert not canary._g0_qualified(report)


def test_nvml_phase_boundaries_are_synchronized_and_contribute_to_peak(monkeypatch):
    card = {"uuid": "GPU-01", "index": 0}
    memory = SimpleNamespace(used=32, process=None)

    def process_memory(handle, pid):
        assert handle == 0 and pid == os.getpid()
        return memory.process

    nvml = SimpleNamespace(inventory=lambda: [card], handle=lambda index: index,
                           memory=lambda handle: memory, process_memory=process_memory)
    monkeypatch.setattr(canary, "_NVML", lambda: nullcontext(nvml))
    syncs = []
    cuda = SimpleNamespace(get_device_properties=lambda device: SimpleNamespace(uuid="01"),
                           synchronize=syncs.append)
    report = {}
    with canary._monitor_card(SimpleNamespace(cuda=cuda), "gpu", report) as sample:
        for phase, used, process in zip(canary.PHASES, [64, 128, 256, 512, 64], [32, 80, 200, 160, None]):
            memory.used, memory.process = used, process
            sample(phase)
    assert syncs == ["gpu"] * 5
    assert report["nvml_peak_bytes"] == 512
    assert report["nvml_process_peak_bytes"] == 200
    assert report["nvml_phase_bytes"] == {
        "after_load": [64], "after_decode": [128], "after_ref": [256],
        "after_backward": [512], "after_step": [64],
    }


def _checkpoint_inputs(scaled=True):
    model = torch.nn.Linear(4, 3)
    trainable = dict(model.named_parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=scaled, init_scale=8)
    sequence = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    def score(x):
        return model(x).log_softmax(-1)

    scaler.scale(score(sequence).sum()).backward()
    canary._optimizer_step(trainable, optimizer, scaler)
    return model, trainable, optimizer, scaler, score, sequence


@pytest.mark.parametrize("scaled", [True, False])
def test_checkpoint_roundtrip_and_deterministic_next_update(tmp_path, monkeypatch, scaled):
    model, trainable, optimizer, scaler, score, sequence = _checkpoint_inputs(scaled)
    scales = []
    load = scaler.load_state_dict

    def record(state):
        scales.append(state.get("scale"))
        load(state)

    monkeypatch.setattr(scaler, "load_state_dict", record)
    assert canary._check_checkpoint(model, trainable, optimizer, scaler, score, sequence,
                                    temp_dir=tmp_path) == (0.0, 0.0)
    assert scales == ([16, 8] if scaled else [None])
    assert all(entry["step"] == 2 for entry in optimizer.state.values())
    assert not list(tmp_path.iterdir())
    # Score parity alone would miss an optimizer that silently dropped its state.
    monkeypatch.setattr(optimizer, "load_state_dict", lambda state: None)
    with pytest.raises(AssertionError):
        canary._check_checkpoint(model, trainable, optimizer, scaler, score, sequence, temp_dir=tmp_path)


def test_checkpoint_restore_requires_exact_moments(tmp_path, monkeypatch):
    inputs = _checkpoint_inputs()
    optimizer = inputs[2]
    load = optimizer.load_state_dict

    def imprecise_restore(state):
        load(state)
        next(iter(optimizer.state.values()))["exp_avg"].add_(5e-7)

    monkeypatch.setattr(optimizer, "load_state_dict", imprecise_restore)
    with pytest.raises(AssertionError):
        canary._check_checkpoint(*inputs, temp_dir=tmp_path)


@pytest.mark.parametrize("field,change,accepted", [
    ("weight", 5e-7, True), ("exp_avg", 5e-7, True), ("exp_avg_sq", 5e-7, True),
    ("weight", 1e-3, False), ("exp_avg", 1e-3, False),
    ("step", 1e-5, False), ("counter", 1, False), ("float_counter", 1.0, False), ("lr", 1e-7, False), ("scale", 1e-5, False),
    ("param_id", False, False), ("maximize", 0, False),
])
def test_checkpoint_only_tolerates_roundoff_in_post_step_weights_and_moments(
        tmp_path, monkeypatch, field, change, accepted):
    inputs = _checkpoint_inputs()
    step = canary._optimizer_step
    calls = 0

    def perturb_restart(trainable, optimizer, scaler):
        nonlocal calls
        result = step(trainable, optimizer, scaler)
        calls += 1
        state = optimizer.state[trainable["weight"]]
        state["counter"] = torch.tensor(100_000)
        state["float_counter"] = torch.tensor(100_000.0)
        if calls == 2:
            if field == "lr":
                optimizer.param_groups[0]["lr"] += change
            elif field == "maximize":
                optimizer.param_groups[0]["maximize"] = change
            elif field == "param_id":
                def replace_key(_, checkpoint):
                    params = checkpoint["state"]
                    params[change] = params.pop(0)

                optimizer.register_state_dict_post_hook(replace_key)
            elif field == "scale":
                scaler.load_state_dict({**scaler.state_dict(), "scale": scaler.get_scale() + change})
            elif field == "weight":
                trainable[field].detach().add_(change)
            else:
                state[field].add_(change)
        return result

    monkeypatch.setattr(canary, "_optimizer_step", perturb_restart)
    with nullcontext() if accepted else pytest.raises(AssertionError):
        canary._check_checkpoint(*inputs, temp_dir=tmp_path)
    assert calls == 2


def test_grad_scaler_transient_overflow_then_finite_update_and_bf16_strictness():
    weight = torch.nn.Parameter(torch.tensor([1.0]))
    trainable = {"weight": weight}
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=8)
    scaler.scale(weight.sum()).backward()
    weight.grad.fill_(float("inf"))
    norm, skipped = canary._optimizer_step(trainable, optimizer, scaler)
    assert norm == float("inf") and skipped
    assert scaler.get_scale() == 4 and weight.item() == 1
    optimizer.zero_grad()
    scaler.scale(weight.sum()).backward()
    assert canary._optimizer_step(trainable, optimizer, scaler) == (1.0, False)
    assert weight.item() < 1
    weight.grad.fill_(float("inf"))
    with pytest.raises(RuntimeError, match="non-finite"):
        canary._optimizer_step(trainable, optimizer, torch.amp.GradScaler("cpu", enabled=False))


@pytest.mark.parametrize("persistent", [False, True])
def test_training_loop_reports_overflow_and_requires_a_measured_update(monkeypatch, tmp_path, persistent):
    args = canary._parse_args(["--mode", "full", "--steps", "2", "--group-size", "2",
                               "--total-seq-len", "7", "--actor-tokens", "4"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        model = _TinyAdapter()
    trainable = {key: p for key, p in model.named_parameters() if p.requires_grad}
    layer = SimpleNamespace(compute_dtype=torch.float16)
    prepared = (model, trainable, torch.arange(3)[None, :], [layer])

    def generate(base, prefix, args, inspect):
        if inspect:
            inspect()
        return [torch.cat([prefix, torch.tensor([[token, 2, 2, 2]])], dim=1) for token in (4, 8)]

    optimizer_step = canary._optimizer_step
    phases = []

    def step(weights, optimizer, scaler):
        # Allow warm-up, inject an actual overflow into the first measured step.
        if phases.count("after_backward") == 2 or persistent:
            next(iter(weights.values())).grad.fill_(float("inf"))
        norm, skipped = optimizer_step(weights, optimizer, scaler)
        if not skipped:
            assert 0 < norm < float("inf")
            for parameter in weights.values():
                for key in ("exp_avg", "exp_avg_sq"):
                    moment = optimizer.state[parameter][key]
                    assert moment.dtype == torch.float32 and moment.abs().max() > 0
        return norm, skipped

    scaler_type = torch.amp.GradScaler
    checkpoint = canary._check_checkpoint
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device, **kw: scaler_type("cpu", **kw))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(canary, "_prepare", lambda *args: prepared)
    monkeypatch.setattr(canary, "_generate", generate)
    monkeypatch.setattr(canary, "_optimizer_step", step)
    monkeypatch.setattr(canary, "_check_checkpoint", lambda *args: checkpoint(*args, temp_dir=tmp_path))
    report = {"nvml_peak_bytes": 100}
    if persistent:
        with pytest.raises(ArithmeticError, match="No finite nonzero"):
            canary._training_run(args, report, "cpu", torch.float16, phases.append)
        assert report["fp16_overflow_skips"] == 3 and not report["successful_updates"]
    else:
        canary._training_run(args, report, "cpu", torch.float16, phases.append)
        assert report["fp16_overflow_skips"] == 1 and report["successful_updates"] == 1
        assert report["real_model_parity_ok"] and report["checkpoint_next_step_parity_ok"]
    assert phases == ["after_load"] + ["after_decode", "after_ref", "after_backward", "after_step"] * 3
    assert report["iterations"][1]["grad_norm_before_clip"] is None
    json.dumps(report, allow_nan=False)


def test_snapshot_always_validates_safetensors_index_even_with_pytorch_bin(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "pytorch_model.bin").write_bytes(b"bin")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": ".cache/huggingface/download/shard.safetensors"}}),
        encoding="utf-8",
    )
    shard = tmp_path / ".cache/huggingface/download/shard.safetensors"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"hidden")
    with pytest.raises(FileNotFoundError, match="Missing model shards"):
        canary._snapshot(tmp_path)
