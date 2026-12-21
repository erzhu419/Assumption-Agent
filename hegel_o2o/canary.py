"""G0 hardware inventory, verifier timing and single-card QLoRA stress test.

Use one process per card (CUDA_VISIBLE_DEVICES or LOCAL_RANK). Only full
mode imports the model stack. It accepts a local snapshot or a cached Hub id.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import math
import multiprocessing
import os
import re
import socket
import tempfile
import threading
import time
import warnings
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from importlib import metadata
from pathlib import Path
from types import MappingProxyType

DEFAULT_MODEL = "unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit"
REPORTS = Path(__file__).parent / "reports"
TEMPERATURE = 0.8
KL_COEFFICIENT = 0.01
G0_VRAM_LIMIT = 9_500_000_000
G0_TRAINABLE_PARAMETERS = 33_030_144
G0_GPU_COUNTS = {"node007": 4, "jtl110gpu": 2, "jtl110gpu2": 2}
HOST_ALIASES = MappingProxyType({
    "huiwei-Super-Server": "jtl110gpu",
    "erzhu419-Super-Server": "jtl110gpu2",
})
G0_CPU_HOSTS = frozenset({"node004", "node005"})
G0_DIGESTS = ("snapshot_sha256", "tokenizer_sha256", "chat_template_sha256")
PEAKS = ("nvml_peak_bytes", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes")
PHASES = ("after_load", "after_decode", "after_ref", "after_backward", "after_step")


class _Memory(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in ("total", "free", "used")]


class _ProcessInfoV1(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("usedGpuMemory", ct.c_ulonglong)]


class _ProcessInfoV2(ct.Structure):
    _fields_ = _ProcessInfoV1._fields_ + [("gpuInstanceId", ct.c_uint), ("computeInstanceId", ct.c_uint)]


class _NVML:
    """Use the driver ABI directly, without requiring a specific Python binding."""

    def __init__(self):
        self.library = ct.CDLL("libnvidia-ml.so.1")

    def call(self, name, *args):
        result = getattr(self.library, name)(*args)
        if result:
            raise OSError(f"{name} failed with NVML status {result}")

    def __enter__(self):
        self.call("nvmlInit_v2")
        return self

    def __exit__(self, *exc):
        self.call("nvmlShutdown")

    def handle(self, index):
        handle = ct.c_void_p()
        self.call("nvmlDeviceGetHandleByIndex_v2", index, ct.byref(handle))
        return handle

    def memory(self, handle):
        memory = _Memory()
        self.call("nvmlDeviceGetMemoryInfo", handle, ct.byref(memory))
        return memory

    def process_memory(self, handle, pid):
        """Return the selected process's GPU bytes when the driver exposes them."""
        # Both versioned calls use nvmlProcessInfo_v2_t. The legacy array has a shorter stride.
        for suffix, row in (("_v3", _ProcessInfoV2), ("_v2", _ProcessInfoV2), ("", _ProcessInfoV1)):
            query = getattr(self.library, "nvmlDeviceGetComputeRunningProcesses" + suffix, None)
            if query is None:
                continue
            count = ct.c_uint(8)
            for _ in range(3):
                processes = (row * count.value)()
                status = query(handle, ct.byref(count), processes)
                if status == 7:  # NVML_ERROR_INSUFFICIENT_SIZE supplies the required count.
                    count.value += 4
                    continue
                if status:
                    break
                for process in processes[:count.value]:
                    if process.pid == pid and process.usedGpuMemory != ct.c_ulonglong(-1).value:
                        return process.usedGpuMemory
                return None
        return None

    def inventory(self):
        count = ct.c_uint()
        self.call("nvmlDeviceGetCount_v2", ct.byref(count))
        devices = []
        for index in range(count.value):
            handle = self.handle(index)
            name, uuid = ct.create_string_buffer(128), ct.create_string_buffer(128)
            self.call("nvmlDeviceGetName", handle, name, len(name))
            self.call("nvmlDeviceGetUUID", handle, uuid, len(uuid))
            major, minor = ct.c_int(), ct.c_int()
            self.call("nvmlDeviceGetCudaComputeCapability", handle, ct.byref(major), ct.byref(minor))
            memory = self.memory(handle)
            devices.append({
                "index": index, "name": name.value.decode(), "uuid": uuid.value.decode(),
                "compute_capability": f"{major.value}.{minor.value}",
                "total_vram_bytes": memory.total, "free_vram_bytes": memory.free,
                "source": "NVML",
            })
        return devices


def _version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _bf16(torch, index):
    with torch.cuda.device(index):
        if torch.cuda.get_device_capability(index)[0] < 8:
            return False
        try:
            return torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # Older builds do not expose the emulation flag.
            return torch.cuda.is_bf16_supported()


def _uuid(value):
    return str(value).lower().removeprefix("gpu-")


def _logical_node(hostname):
    host = hostname.split(".", 1)[0]
    return HOST_ALIASES.get(host, host)


def probe():
    """Report physical NVML inventory and CUDA-visible capabilities separately."""
    versions = {package: _version(package) for package in (
        "torch", "transformers", "peft", "bitsandbytes", "accelerate", "sympy", "z3-solver"
    )}
    cache = Path.home() / ".cache/huggingface/hub"
    inventory = {
        repo.name: sorted(p.name for p in (repo / "snapshots").glob("*") if p.is_dir())
        for repo in sorted(cache.glob("*--*")) if repo.is_dir()
    }
    devices, errors = [], []
    try:
        with _NVML() as nvml:
            devices = nvml.inventory()
    except (OSError, AttributeError) as exc:
        errors.append(str(exc))
    versions["cuda"] = None
    visible = []
    try:
        import torch

        versions["cuda"] = torch.version.cuda
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", UserWarning)
            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        errors.extend(str(notice.message) for notice in notices)
        for i in range(count):
            props = torch.cuda.get_device_properties(i)
            card = {
                "index": i, "name": props.name, "uuid": str(getattr(props, "uuid", "")),
                "compute_capability": f"{props.major}.{props.minor}",
                "native_bf16": _bf16(torch, i),
            }
            visible.append(card)
            for device in devices:
                if _uuid(device["uuid"]) == _uuid(card["uuid"]):
                    device["native_bf16"] = card["native_bf16"]
            if not devices:
                # Distinguish CUDA availability from unavailable NVML accounting.
                free, total = torch.cuda.mem_get_info(i)
                card.update(total_vram_bytes=total, free_vram_bytes=free, source="CUDA")
    except (ImportError, RuntimeError, OSError) as exc:
        errors.append(str(exc))
    hostname = socket.gethostname()
    return {
        "hostname": hostname, "logical_node": _logical_node(hostname), "versions": versions,
        "gpu_count": len(devices or visible), "gpus": devices or visible,
        "cuda_visible": visible, "native_bf16": any(c["native_bf16"] for c in visible),
        "huggingface_cache": inventory, "diagnostics": errors,
    }


def chunked_actor_logprobs_and_kl(
    hidden_states, lm_head, target_ids, actor_mask, ref_hidden_states=None,
    chunk_size=64, temperature=TEMPERATURE,
):
    """Return flat actor log probabilities and sampled log(p/ref), or None for KL.

    Targets and masks are already aligned with predictor positions. Recompute
    each output chunk during backward so saved logits never span all tokens.
    Both paths use the same head. The reference path is always detached.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    if (not isinstance(chunk_size, int) or chunk_size < 1
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Require positive chunk size and finite positive temperature")
    if (actor_mask.dtype != torch.bool or actor_mask.shape != target_ids.shape
            or hidden_states.shape[:-1] != actor_mask.shape
            or (ref_hidden_states is not None and ref_hidden_states.shape != hidden_states.shape)):
        raise ValueError("Expected aligned hidden states, targets and boolean actor mask")

    def score(states, targets):
        logits = lm_head(states).float() / temperature
        return -torch.nn.functional.cross_entropy(logits, targets, reduction="none")

    def selected(hidden):
        states = hidden[actor_mask]
        targets = target_ids[actor_mask]
        if not targets.numel():
            return states.sum(dim=-1).float()
        results = []
        for start in range(0, targets.numel(), chunk_size):
            window = slice(start, start + chunk_size)
            x, y = states[window], targets[window]
            if torch.is_grad_enabled():
                results.append(checkpoint(score, x, y, use_reentrant=False))
            else:
                results.append(score(x, y))
        return torch.cat(results)

    actor = selected(hidden_states)
    if ref_hidden_states is None:
        return actor, None
    with torch.no_grad():
        reference = selected(ref_hidden_states)
    return actor, actor - reference


def trajectory_loss(actor, reference, advantage, group_size=1):
    """Sampled trajectory KL score gradient, averaged over positions and siblings.

    The final axis contains one trajectory in causal order. Each score term
    gets the detached KL cost of its own token and all subsequent tokens.
    """
    if actor.shape != reference.shape or not actor.numel() or group_size < 1:
        raise ValueError("Expected nonempty aligned trajectory scores and a positive group size")
    ratio = actor.detach() - reference.detach()
    future_kl = ratio.flip(-1).cumsum(-1).flip(-1)
    return ((KL_COEFFICIENT * future_kl - advantage) * actor).mean() / group_size


def tiny_batch_parity(device="cpu"):
    """Compare against independent dense FP32 loss, input and head gradients."""
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(127)
        head = torch.nn.Linear(7, 23).to(device)
        hidden = torch.randn(2, 9, 7).to(device).requires_grad_()
        ref = torch.randn(2, 9, 7).to(device)
        targets = torch.randint(23, (2, 9)).to(device)
        actor = (torch.arange(18).reshape(2, 9) % 3 != 0).to(device)
        advantages = torch.randn(2, 1).to(device)

        def dense(h):
            log_probs = (head(h) / TEMPERATURE).log_softmax(-1)
            return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[actor]

        def loss_and_grads(logp, ratio):
            loss = trajectory_loss(logp.view(2, -1), (logp - ratio).view(2, -1), advantages)
            return loss.detach(), torch.autograd.grad(loss, (hidden, *head.parameters()))

        lp = dense(hidden)
        expected, grads = loss_and_grads(lp, lp - dense(ref).detach())
        actual, chunk_grads = loss_and_grads(*chunked_actor_logprobs_and_kl(
            hidden, head, targets, actor, ref, chunk_size=5,
        ))
        result = {
            "loss_max_abs_diff": float((expected - actual).abs()),
            "gradient_max_abs_diff": max(float((x - y).abs().max()) for x, y in zip(grads, chunk_grads)),
        }
    if not all(diff < 1e-5 for diff in result.values()):
        raise ArithmeticError(f"Actor-head parity failure {result}")
    return result


def _verify(domain, task):
    from .domains import D1Contracts, D2FormalSpecs, D3Dynamics
    from .manifest import Split, parent_for_split
    from .types import EvidenceKind

    cls = {"D1": D1Contracts, "D2": D2FormalSpecs, "D3": D3Dynamics}[domain]
    parent = parent_for_split(f"bench-{domain}-{task}", Split.DEV)
    adapter = cls(parent_id=parent, split=Split.DEV)
    start = time.perf_counter()
    result = adapter.verify()
    return time.perf_counter() - start, result.kind == EvidenceKind.TIMEOUT, result.parity


def _warm_worker(barrier):
    try:
        for domain in ("D1", "D2", "D3"):
            _verify(domain, f"warm-{os.getpid()}")
        barrier.wait(timeout=120)
    except Exception:
        barrier.abort()
        raise


def _cpu_measurements_ok(domains):
    for domain in ("D1", "D2", "D3"):
        row = domains[domain]
        p50, p95, p99 = (row["latency_ms"][key] for key in ("p50", "p95", "p99"))
        rate, timeout, parity = row["calls_per_second"], row["timeout_rate"], row["full_rebuild_parity"]
        if (not all(type(n) in (int, float) for n in (p50, p95, p99, rate, timeout, parity))
                or not 0 < p50 <= p95 <= p99 < math.inf or not 0 < rate < math.inf
                or timeout != 0 or parity != 1):
            return False
    return True


def _cpu_scale_ok(workers, tasks_per_domain):
    return all(type(n) is int and n >= 64 for n in (workers, tasks_per_domain))


def cpu_bench(workers, tasks_per_domain):
    """Spawn clean single-thread workers. Time throughput including task dispatch."""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(workers + 1)
    results = {}
    with ProcessPoolExecutor(
        workers, mp_context=ctx, initializer=_warm_worker, initargs=(barrier,),
    ) as pool:
        # Submit enough initial work to launch every process before measurement.
        pending = [pool.submit(os.getpid) for _ in range(workers)]
        barrier.wait(timeout=120)
        for task in pending:
            task.result()
        for domain in ("D1", "D2", "D3"):
            start = time.perf_counter()
            rows = list(pool.map(_verify, [domain] * tasks_per_domain, range(tasks_per_domain)))
            elapsed = time.perf_counter() - start
            times = sorted(seconds * 1_000 for seconds, _, _ in rows)
            results[domain] = {
                "latency_ms": {f"p{p}": times[math.ceil(p * len(times) / 100) - 1] for p in (50, 95, 99)},
                "calls_per_second": len(rows) / elapsed,
                "timeout_rate": sum(timeout for _, timeout, _ in rows) / len(rows),
                "full_rebuild_parity": sum(ok for _, _, ok in rows) / len(rows),
            }
    passed = _cpu_measurements_ok(results)
    return {
        "hostname": socket.gethostname(),
        "workers": workers, "tasks_per_domain": tasks_per_domain, "domains": results,
        "passed": passed, "g0_qualified": passed and _cpu_scale_ok(workers, tasks_per_domain),
    }


def _snapshot(model_id):
    """Hash bytes rather than trusting the cache's revision or symlink names."""
    path = Path(model_id).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(model_id, local_files_only=True))
    digest = hashlib.sha256()
    inventory = set()
    for entry in sorted(path.rglob("*")):
        rel = entry.relative_to(path)
        if (rel.parts[:3] == (".cache", "huggingface", "download")
                or rel.parts == (".cache", "huggingface", ".gitignore")
                or not entry.is_file()):
            continue
        name = rel.as_posix()
        inventory.add(name)
        digest.update(name.encode() + b"\0")
        digest.update(entry.stat().st_size.to_bytes(8, "big"))
        with entry.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    if "config.json" not in inventory:
        raise FileNotFoundError(path / "config.json")
    if inventory.isdisjoint({"tokenizer.json", "tokenizer_config.json"}):
        raise FileNotFoundError(f"Missing tokenizer.json or tokenizer_config.json in {path}")
    index = "model.safetensors.index.json"
    if index in inventory:
        manifest = json.loads((path / index).read_text(encoding="utf-8"))
        weights = manifest.get("weight_map") if isinstance(manifest, dict) else None
        if (not isinstance(weights, dict) or not weights
                or not all(isinstance(name, str) and name for name in weights.values())):
            raise ValueError(f"Invalid weight_map in {path / index}")
        missing = {Path(name).as_posix() for name in weights.values()} - inventory
        if missing:
            raise FileNotFoundError(f"Missing model shards in {path}: {sorted(missing)}")
    elif inventory.isdisjoint({"model.safetensors", "pytorch_model.bin"}):
        raise FileNotFoundError(f"Missing model.safetensors, pytorch_model.bin or {index} in {path}")
    return path, digest.hexdigest()


def _census(model):
    counts = {}
    for parameter in model.parameters():
        row = counts.setdefault(str(parameter.dtype), {"parameters": 0, "trainable_parameters": 0, "bytes": 0})
        row["parameters"] += parameter.numel()
        if parameter.requires_grad:
            row["trainable_parameters"] += parameter.numel()
        row["bytes"] += parameter.numel() * parameter.element_size()
    return counts


def _load_base(path, dtype, **options):
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **options)
    except TypeError as error:
        if "dtype" not in str(error):
            raise
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, **options)


def _prepare_qlora(args, report, device, dtype):
    """Load a single NF4 base, preserving the checkpoint's exact skip list."""
    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig

    path, digest = _snapshot(args.model)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    template = tokenizer.chat_template or ""
    if isinstance(template, dict):
        template = json.dumps(template, sort_keys=True)
    report.update(
        snapshot=path.name, snapshot_sha256=digest,
        tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        chat_template_sha256=hashlib.sha256(template.encode()).hexdigest(),
    )
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    report["qwen3_4b"] = (
        config.model_type == "qwen3" and config.num_hidden_layers == 36
        and config.hidden_size == 2560 and config.vocab_size == 151_936
    )
    options = {}
    if getattr(config, "quantization_config", None):
        config.quantization_config["bnb_4bit_compute_dtype"] = str(dtype).split(".")[-1]
    else:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
    base = _load_base(
        path, dtype, config=config, local_files_only=True,
        device_map={"": device}, attn_implementation="sdpa", **options,
    )
    base.requires_grad_(False)
    report["pre_peft"] = _census(base)

    def tied():
        return base.get_output_embeddings().weight.data_ptr() == base.get_input_embeddings().weight.data_ptr()

    was_tied = tied()
    # Avoid k-bit preparation helpers that promote every unquantized matrix.
    # RMSNorm's FP32 gain can also promote its output back to FP32.
    quantized = []
    for name, layer in base.named_modules():
        if isinstance(layer, bnb.nn.Linear4bit):
            if getattr(layer.weight.quant_state, "quant_type", None) != "nf4":
                raise RuntimeError(f"Expected loaded NF4 weights at {name}")
            layer.compute_dtype = dtype
            quantized.append(layer)
        elif "norm" in type(layer).__name__.lower():
            layer.float()
            layer.register_forward_hook(lambda module, inputs, out: out.to(dtype))
        else:
            for weight in layer.parameters(recurse=False):
                if weight.is_floating_point() and weight.dtype != dtype:
                    weight.data = weight.data.to(dtype)
    if not quantized:
        raise RuntimeError("No bitsandbytes 4-bit layers were loaded")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def adapter_config():
        return LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )

    model = get_peft_model(base, adapter_config())
    model.add_adapter("reference", adapter_config())
    model.set_adapter("default")
    weights = dict(model.named_parameters())
    trainable = {}
    with torch.no_grad():
        for name, parameter in weights.items():
            is_adapter = "lora_" in name
            if is_adapter:
                parameter.data = parameter.data.float()
                if ".reference." in name:
                    parameter.copy_(weights[name.replace(".reference.", ".default.")])
                    parameter.requires_grad_(False)
            expected = torch.float32 if is_adapter or "norm" in name.lower() else dtype
            if parameter.is_floating_point() and parameter.dtype != expected:
                raise RuntimeError(f"Unexpected {parameter.dtype} for {name}, expected {expected}")
            if parameter.requires_grad:
                if not is_adapter or ".default." not in name:
                    raise RuntimeError(f"Unexpected trainable parameter {name}")
                trainable[name] = parameter
    report.update(post_peft=_census(model), embeddings_tied=tied(),
                  trainable_parameters=sum(p.numel() for p in trainable.values()))
    if tied() != was_tied or (base.config.tie_word_embeddings and not tied()) or not trainable:
        raise RuntimeError("Broken embedding tying or missing trainable adapter")
    return model, trainable, tokenizer, quantized


def _prepare(args, report, device, dtype):
    import torch

    model, trainable, tokenizer, quantized = _prepare_qlora(args, report, device, dtype)
    prompt = tokenizer.encode("Check the contract, then select the next legal action.\n")
    prefix = torch.tensor([prompt * math.ceil(args.prefix_len / len(prompt))], device=device)[:, :args.prefix_len]
    return model, trainable, prefix, quantized


@contextmanager
def _monitor_card(torch, device, report):
    """Poll physical device usage, including non-PyTorch allocations."""
    with _NVML() as nvml:
        cards = nvml.inventory()
        uuid = _uuid(getattr(torch.cuda.get_device_properties(device), "uuid", ""))
        matches = [card for card in cards if _uuid(card["uuid"]) == uuid]
        if len(cards) > 1 and len(matches) != 1:
            raise RuntimeError("Cannot map selected CUDA device to a unique NVML card")
        card = (matches or cards)[0]
        handle = nvml.handle(card["index"])
        pid = os.getpid()
        report.update(card=card, nvml_peak_bytes=0, nvml_process_peak_bytes=None,
                      nvml_phase_bytes={phase: [] for phase in PHASES})
        stop = threading.Event()
        lock = threading.Lock()
        failures = []

        def sample(phase=None):
            if phase is not None:
                torch.cuda.synchronize(device)
            with lock:
                used = nvml.memory(handle).used
                report["nvml_peak_bytes"] = max(report["nvml_peak_bytes"], used)
                process_used = nvml.process_memory(handle, pid)
                if process_used is not None:
                    report["nvml_process_peak_bytes"] = max(report["nvml_process_peak_bytes"] or 0, process_used)
                if phase is not None:
                    report["nvml_phase_bytes"][phase].append(used)

        def poll():
            try:
                while not stop.wait(0.005):
                    sample()
            except OSError as error:
                failures.append(error)

        sample()
        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield sample
        finally:
            stop.set()
            thread.join()
        if failures:
            raise failures[0]


def _decode_batch(base, prefix, tokens, after_first_forward):
    """Keep the KV cache local to one batch and score only the last position."""
    import torch

    cache, inputs = None, prefix
    sampled = []
    for position in range(tokens):
        result = base.base_model(input_ids=inputs, past_key_values=cache, use_cache=True, return_dict=True)
        if position == 0 and after_first_forward is not None:
            after_first_forward()
        cache = getattr(result, "past_key_values", None)
        if not cache:
            raise RuntimeError("KV cache missing during decode")
        logits = base.get_output_embeddings()(result.last_hidden_state[:, -1]).float() / TEMPERATURE
        del result
        inputs = torch.multinomial(logits.softmax(-1), 1)
        sampled.append(inputs)
    return torch.cat([prefix, *sampled], dim=1), logits[-1].detach()


def _generate(base, prefix, args, after_first_forward=None):
    """Decode siblings together, keeping reference and training inputs single-row."""
    import torch

    batches = []
    for start in range(0, args.group_size, args.decode_batch_size):
        size = min(args.decode_batch_size, args.group_size - start)
        batch, last_logits = _decode_batch(base, prefix.expand(size, -1), args.actor_tokens,
                                           after_first_forward if start == 0 else None)
        batches.append(batch)
    sequences = torch.cat(batches)
    # Centered advantages cancel on identical trajectories. Only in that case,
    # resample one final action conditioned on excluding the common token.
    if torch.equal(sequences, sequences[:1].expand_as(sequences)):
        alternatives = last_logits.scatter(0, sequences[-1, -1:], -torch.inf)
        if torch.isfinite(alternatives).any():
            sequences[-1, -1:] = torch.multinomial(alternatives.softmax(-1), 1)
    return list(sequences.split(1, dim=0))


def _stress_advantages(sequences, prefix_len, vocab_size):
    """Synthetic RLOO scores for the hardware canary only."""
    import torch

    tokens = torch.cat([seq[:, prefix_len:] for seq in sequences]).double()
    group_size, length = tokens.shape
    # Give earlier tokens more weight so a long common EOS tail cannot dominate.
    weights = torch.arange(length, 0, -1, dtype=tokens.dtype, device=tokens.device)
    rewards = (tokens * weights).sum(dim=1) / (weights.sum() * vocab_size)
    if rewards.std() < 1e-6:
        # Keep duplicates adjacent so opposite ranks cannot cancel for each distinct trajectory.
        _, groups = tokens.unique(dim=0, return_inverse=True)
        order = groups.argsort(stable=True)
        rewards[order] += torch.linspace(-0.25, 0.25, group_size, dtype=tokens.dtype, device=tokens.device)
    return ((rewards - rewards.mean()) * group_size / (group_size - 1)).float()


def _score(base, sequence, args, *, dense=False, chunk_size=None):
    """Bypass the causal LM forward to avoid dense whole-sequence logits."""
    import torch

    hidden = base.base_model(input_ids=sequence, use_cache=False, return_dict=True).last_hidden_state
    targets = sequence[:, 1:]
    if dense:
        # Independent next-token alignment on the few parity positions only.
        states = hidden[:, args.prefix_len - 1:-1]
        logits = base.get_output_embeddings()(states).float() / TEMPERATURE
        tokens = sequence[:, args.prefix_len:].unsqueeze(-1)
        return logits.log_softmax(-1).gather(-1, tokens).flatten()
    mask = torch.zeros_like(targets, dtype=torch.bool)
    mask[:, args.prefix_len - 1:] = True
    logps, _ = chunked_actor_logprobs_and_kl(
        hidden[:, :-1], base.get_output_embeddings(), targets, mask,
        chunk_size=chunk_size or args.chunk_size,
    )
    return logps


def real_model_parity(base, trainable, sequence, reference, args, dtype=None):
    """Compare actual dense and checkpointed losses and all active LoRA gradients."""
    import torch

    count = min(4, args.actor_tokens)
    sample = sequence[:, :args.prefix_len + count]

    def evaluate(dense):
        precision = torch.autocast("cuda", dtype=dtype, cache_enabled=False) if dtype else nullcontext()
        with precision:
            actor = _score(base, sample, args, dense=dense, chunk_size=min(2, args.chunk_size))
        loss = trajectory_loss(actor, reference[:count], 0.5, args.group_size)
        gradients = torch.autograd.grad(loss, tuple(trainable.values()))
        return actor.detach(), loss.detach(), tuple(g.cpu() for g in gradients)

    dense, expected, control = evaluate(True)
    chunked, actual, gradients = evaluate(False)
    if not any(g.any() for g in control):
        raise ArithmeticError("Dense LoRA gradients are all zero")
    errors = {
        "logprob_max_abs_diff": float((dense - chunked).abs().max()),
        "loss_max_abs_diff": float((expected - actual).abs()),
        "gradient_max_abs_diff": float(torch.stack([
            (a - b).abs().max() for a, b in zip(control, gradients)
        ]).max()),
    }
    if not all(error < 1e-4 for error in errors.values()):
        raise ArithmeticError(f"Real model parity failure {errors}")
    return errors


def _optimizer_step(trainable, optimizer, scaler):
    """Allow AMP to skip transient FP16 overflows and reduce its loss scale."""
    import torch

    scaler.unscale_(optimizer)
    scaled = scaler.is_enabled()
    norm = float(torch.nn.utils.clip_grad_norm_(
        trainable.values(), 1.0, error_if_nonfinite=not scaled,
    ))
    previous = scaler.get_scale()
    if norm != 0:
        scaler.step(optimizer)
    scaler.update()
    overflow = scaled and scaler.get_scale() < previous
    return norm, overflow


def _check_checkpoint(model, trainable, optimizer, scaler, score, sequence, *, temp_dir=None):
    """Compare an uninterrupted update to the same update from a perturbed restart."""
    import torch

    def state():
        return {"adapter": trainable, "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict()}

    @torch.no_grad()
    def predict():
        model.eval()
        return score(sequence).detach()

    before = predict()

    def next_step():
        model.train()
        # Both paths start with identical RNG and GradScaler state. Retry
        # transient FP16 overflows using the scaler's own backoff schedule.
        devices = [sequence.device] if sequence.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            for _ in range(16):
                optimizer.zero_grad(set_to_none=True)
                loss = trajectory_loss(score(sequence), before, 0.25)
                scaler.scale(loss).backward()
                norm, skipped = _optimizer_step(trainable, optimizer, scaler)
                if not skipped and math.isfinite(norm) and norm > 0:
                    optimizer.zero_grad(set_to_none=True)
                    return predict()
        raise ArithmeticError("No successful deterministic checkpoint update")

    def compare(actual, expected, keys, after_step):
        if isinstance(expected, torch.Tensor):
            # Restrict post-step rounding tolerance strictly to adapter weights and Adam moments.
            rounded = after_step and expected.is_floating_point() and (
                keys[:1] == ("adapter",)
                or (len(keys) == 4 and keys[:2] == ("optimizer", "state")
                    and keys[3] in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"})
            )
            rtol, atol = (1e-4, 1e-6) if rounded else (0, 0)
            torch.testing.assert_close(actual, expected, check_device=False, rtol=rtol, atol=atol,
                                       msg=lambda detail: f"Checkpoint mismatch at {keys}: {detail}")
            return
        if type(actual) is not type(expected):
            raise AssertionError(f"Checkpoint type mismatch at {keys}")
        if isinstance(expected, Mapping):
            # Plain key equality aliases integer optimizer IDs with booleans.
            if {(type(k), k) for k in actual} != {(type(k), k) for k in expected}:
                raise AssertionError(f"Checkpoint keys differ at {keys}")
            children = expected.keys()
        elif isinstance(expected, (list, tuple)):
            if len(actual) != len(expected):
                raise AssertionError(f"Checkpoint lengths differ at {keys}")
            children = range(len(expected))
        else:
            if actual != expected:
                raise AssertionError(f"Checkpoint mismatch at {keys}: {actual!r} != {expected!r}")
            return
        for key in children:
            compare(actual[key], expected[key], keys + (key,), after_step)

    def check_state(path, *, after_step=False):
        expected = torch.load(path, map_location="cpu", weights_only=True)
        compare(state(), expected, (), after_step)

    with tempfile.TemporaryDirectory(dir=temp_dir) as folder:
        path = Path(folder) / "training.pt"
        control = Path(folder) / "control.pt"
        torch.save(state(), path)
        expected_score = next_step()
        torch.save(state(), control)
        with torch.no_grad():
            for parameter in trainable.values():
                parameter.add_(1)
        optimizer.state.clear()
        for group in optimizer.param_groups:
            group["lr"] = 0.0
        if scaler.is_enabled():
            scaler.load_state_dict({**scaler.state_dict(), "scale": scaler.get_scale() * 2})
        restored = torch.load(path, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, parameter in trainable.items():
                parameter.copy_(restored["adapter"][name])
        optimizer.load_state_dict(restored["optimizer"])
        scaler.load_state_dict(restored["scaler"])
        del restored
        check_state(path)
        error = float((predict() - before).abs().max())
        next_error = float((next_step() - expected_score).abs().max())
        check_state(control, after_step=True)
        if not (error < 1e-4 and next_error < 1e-4):
            raise ArithmeticError(f"Checkpoint parity failure {error}, next step {next_error}")
        return error, next_error


def predicted_hours(r_d, r_b, r_f):
    """Single-arm time from measured decode, backward and reference rates."""
    return (1_572_864 / r_d + 9_437_184 / r_b + 6_291_456 / r_f) / 3600


def _training_run(args, report, device, dtype, sample):
    import torch

    model, trainable, prefix, quantized = _prepare(args, report, device, dtype)
    sample("after_load")
    base = model.get_base_model()
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-5, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024)
    report.update(grad_scaler=scaler.is_enabled(), iterations=[],
                  fp16_overflow_skips=0, successful_updates=0)

    def score(sequence):
        with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
            return _score(base, sequence, args)

    def now():
        torch.cuda.synchronize(device)
        return time.perf_counter()

    def inspect_compute_dtype():
        census = Counter(str(layer.compute_dtype) for layer in quantized)
        report["four_bit_compute_after_forward"] = dict(census)
        if set(census) != {str(dtype)}:
            raise RuntimeError(f"Unexpected compute dtype after forward {census}")

    seconds = Counter()
    for step in range(args.steps + 1):
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        start = now()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype, cache_enabled=False):
            sequences = _generate(base, prefix, args, inspect_compute_dtype if step == 0 else None)
        sample("after_decode")
        decoded = now()
        model.set_adapter("reference")
        model.requires_grad_(False)
        with torch.no_grad():
            references = [score(seq) for seq in sequences]
        sample("after_ref")
        model.set_adapter("default")
        # PEFT releases differ in whether set_adapter restores trainability.
        # Keep the reference and shared trunk frozen across every switch.
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in trainable)
        model.train()
        referenced = now()

        advantages = _stress_advantages(sequences, args.prefix_len, base.config.vocab_size)
        ratios, losses = [], []
        for sequence, reference, advantage in zip(sequences, references, advantages):
            actor = score(sequence)
            loss = trajectory_loss(actor, reference, advantage, args.group_size)
            scaler.scale(loss).backward()
            ratios.append((actor.detach() - reference).mean())
            losses.append(loss.detach())
        sample("after_backward")
        norm, overflow = _optimizer_step(trainable, optimizer, scaler)
        sample("after_step")
        updated = not overflow and math.isfinite(norm) and norm > 0
        report["fp16_overflow_skips"] += int(overflow)
        if step and updated:
            report["successful_updates"] += 1
        finished = now()
        iteration = {
            "step": step, "total": args.steps, "warmup": step == 0,
            "loss": float(sum(losses)), "sampled_kl": float(torch.stack(ratios).mean()),
            "grad_norm_before_clip": norm if math.isfinite(norm) else None,
            "fp16_overflow": overflow, "updated": updated,
            "nvml_peak_bytes": report["nvml_peak_bytes"],
        }
        if not all(math.isfinite(iteration[key]) for key in ("loss", "sampled_kl")):
            raise ArithmeticError("Non-finite sampled KL or loss")
        if step:
            seconds.update(decode=decoded - start, reference=referenced - decoded, train=finished - referenced)
        report["iterations"].append(iteration)
        print("SCHEDULEURM_PROGRESS", json.dumps(iteration), flush=True)

    if not report["successful_updates"]:
        raise ArithmeticError("No finite nonzero adapter update in measured steps")
    total = args.steps * args.group_size
    tokens = total * args.total_seq_len
    rates = {"r_d": total * args.actor_tokens / seconds["decode"],
             "r_b": tokens / seconds["train"], "r_f": tokens / seconds["reference"]}
    report.update(tokens_per_second=rates, predicted_single_arm_hours=predicted_hours(**rates))
    optimizer.zero_grad(set_to_none=True)
    report["real_model_parity"] = real_model_parity(
        base, trainable, sequences[0], references[0], args, dtype,
    )
    report["real_model_parity_ok"] = True
    report["checkpoint_max_abs_diff"], report["checkpoint_next_step_max_abs_diff"] = _check_checkpoint(
        model, trainable, optimizer, scaler, score, sequences[0],
    )
    report["checkpoint_next_step_parity_ok"] = True


def _measurements_ok(report):
    """Check phase coverage and exclude warm-up from the successful update count."""
    runs = report["iterations"]
    phases = report["nvml_phase_bytes"]
    if len(runs) != report["steps"] + 1:
        return False
    if report.get("grad_scaler") is False:
        if report["fp16_overflow_skips"] != 0 or report["successful_updates"] != report["steps"]:
            return False
    elif report.get("grad_scaler") is True:
        if report["successful_updates"] * 5 < 4 * report["steps"]:
            return False
    else:
        return False
    for i, row in enumerate(runs):
        norm = row["grad_norm_before_clip"]
        updated = not row["fp16_overflow"] and norm is not None and 0 < norm < math.inf
        if (row["step"] != i or row["warmup"] is not (i == 0) or row["updated"] is not updated
                or not math.isfinite(row["loss"]) or not math.isfinite(row["sampled_kl"])):
            return False
    return (
        report["successful_updates"] == sum(r["updated"] for r in runs[1:]) > 0
        and report["fp16_overflow_skips"] == sum(r["fp16_overflow"] for r in runs)
        and all(len(phases[key]) == (1 if key == "after_load" else len(runs))
                and all(0 < n <= report["nvml_peak_bytes"] for n in phases[key]) for key in PHASES)
        and all(0 < report["tokens_per_second"][key] < math.inf for key in ("r_d", "r_b", "r_f"))
    )


def _hardware_ok(report):
    environment = report["environment"]
    host = _logical_node(environment["hostname"])
    if (host not in G0_GPU_COUNTS or environment.get("logical_node", host) != host
            or report.get("logical_node", host) != host):
        return False
    card = report["card"]
    model = "2080" if host == "node007" else "3080"
    if (not isinstance(card["uuid"], str) or not _uuid(card["uuid"]).strip()
            or not isinstance(card["name"], str)
            or not re.fullmatch(rf"(?:NVIDIA )?(?:GeForce )?RTX {model} Ti", card["name"].strip(), re.I)):
        return False
    if host == "node007":
        return (card["compute_capability"] == "7.5" and report["target_dtype"] == "torch.float16"
                and report["grad_scaler"] is True)
    return (card["compute_capability"] == "8.6"
            and card["native_bf16"] is True and report["target_dtype"] == "torch.bfloat16"
            and report["grad_scaler"] is False)


def _post_peft_ok(census, dtype):
    # Packed NF4 storage and the half-precision trunk are frozen. Norms and
    # the reference adapter also contribute to the total FP32 parameter count.
    if set(census) != {"torch.uint8", dtype, "torch.float32"}:
        return False
    for name, row in census.items():
        total, trainable = row["parameters"], row["trainable_parameters"]
        expected = G0_TRAINABLE_PARAMETERS if name == "torch.float32" else 0
        if (type(total) is not int or type(trainable) is not int
                or total <= 0 or total < trainable or trainable != expected):
            return False
    return True


def _valid_digests(report):
    return all(isinstance(report[key], str) and re.fullmatch(r"[0-9a-fA-F]{64}", report[key])
               for key in G0_DIGESTS)


def _g0_qualified(report):
    """Require the locked model, complete per-card measurements and both parities."""
    try:
        model = report["model"]
        cache_name = "models--" + DEFAULT_MODEL.replace("/", "--")
        dtype = report["target_dtype"]
        compute = report["four_bit_compute_after_forward"]
        limit = report["vram_limit_bytes"]
        return (
            (model == DEFAULT_MODEL or Path(model).parent.parent.name == cache_name)
            and report["qwen3_4b"] is True and report["embeddings_tied"] is True
            and _hardware_ok(report) and _post_peft_ok(report["post_peft"], dtype)
            and _valid_digests(report)
            and set(compute) == {dtype} and type(compute[dtype]) is int and compute[dtype] > 0
            and type(report["trainable_parameters"]) is int
            and report["trainable_parameters"] == G0_TRAINABLE_PARAMETERS
            and report["lora_r"] == 16 and report["lora_alpha"] == 32
            and all(type(report[key]) is int for key in ("prefix_length", "actor_tokens", "total_seq_len"))
            and report["prefix_length"] >= 1152 and report["actor_tokens"] >= 384
            and report["total_seq_len"] == report["prefix_length"] + report["actor_tokens"]
            and report["group_size"] >= 4 and report["chunk_size"] == 64
            and type(report["decode_batch_size"]) is int and report["decode_batch_size"] in (1, 2, 4)
            and 0 < limit <= G0_VRAM_LIMIT and all(0 < report[key] < limit for key in PEAKS)
            and report["cuda_peak_allocated_bytes"] <= report["cuda_peak_reserved_bytes"]
            and report["steps"] >= 10 and _measurements_ok(report)
            and report["real_model_parity_ok"] is True
            and report["checkpoint_next_step_parity_ok"] is True
            and 0 <= report["checkpoint_max_abs_diff"] < 1e-4
            and 0 <= report["checkpoint_next_step_max_abs_diff"] < 1e-4
            and 0 <= report["real_model_parity"]["logprob_max_abs_diff"] < 1e-4
            and all(0 <= report[name][key] < 1e-4 for name in ("parity", "real_model_parity")
                    for key in ("loss_max_abs_diff", "gradient_max_abs_diff"))
        )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return False


def cluster_g0_qualified(card_reports, cpu_reports, *, required_cpu_hosts=G0_CPU_HOSTS,
                         expected_digests=None):
    """Recheck the locked eight-card cohort and the requested CPU hosts from saved reports."""
    hosts, uuids, profiles = Counter(), set(), set()
    try:
        if expected_digests is not None and (
            not isinstance(expected_digests, Mapping) or set(expected_digests) != set(G0_DIGESTS)
            or not _valid_digests(expected_digests)
        ):
            return False
        for report in card_reports:
            if report["passed"] is not True or report["g0_qualified"] is not True or not _g0_qualified(report):
                return False
            if expected_digests is not None and any(report[k] != expected_digests[k] for k in G0_DIGESTS):
                return False
            hosts[_logical_node(report["environment"]["hostname"])] += 1
            uuids.add(_uuid(report["card"]["uuid"]))
            profiles.add(tuple(report[key] for key in (
                *G0_DIGESTS, "steps",
                "total_seq_len", "actor_tokens", "group_size", "decode_batch_size", "vram_limit_bytes",
            )))
        if hosts != G0_GPU_COUNTS or len(uuids) != 8 or len(profiles) != 1:
            return False
        if not required_cpu_hosts or not required_cpu_hosts <= G0_CPU_HOSTS:
            return False
        cpu_hosts = set()
        for report in cpu_reports:
            if (report["passed"] is not True or report["g0_qualified"] is not True
                    or not _cpu_scale_ok(report["workers"], report["tasks_per_domain"])
                    or not _cpu_measurements_ok(report["domains"])):
                return False
            cpu_hosts.add(report["hostname"].split(".")[0])
        return cpu_hosts == required_cpu_hosts
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def full(args, report):
    import torch

    report.update(
        passed=False, g0_qualified=False, real_model_parity_ok=False, checkpoint_next_step_parity_ok=False,
        environment=probe(), model=args.model, steps=args.steps, prefix_length=args.prefix_len,
        actor_tokens=args.actor_tokens, total_seq_len=args.total_seq_len, sequence_length=args.total_seq_len,
        group_size=args.group_size, decode_batch_size=args.decode_batch_size, chunk_size=args.chunk_size,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, vram_limit_bytes=args.vram_limit_bytes,
    )
    hostname = report["environment"]["hostname"]
    report["logical_node"] = _logical_node(hostname)
    for alias in (args.host_alias, os.environ.get("SCHEDULEURM_NODE")):
        if alias and alias != report["logical_node"]:
            raise ValueError(f"Node {alias!r} does not match hostname {hostname!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("Full mode requires CUDA, NVML and a local NF4 model snapshot")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.manual_seed(123)
    native_bf16 = _bf16(torch, device)
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    report["target_dtype"] = str(dtype)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        with _monitor_card(torch, device, report) as sample:
            report["parity"] = tiny_batch_parity(device)
            _training_run(args, report, device, dtype, sample)
    finally:
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        report["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    report["card"]["native_bf16"] = native_bf16
    report["passed"] = report["g0_qualified"] = _g0_qualified(report)


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["probe", "cpu-bench", "full"], required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=_positive, default=10)
    parser.add_argument("--total-seq-len", type=_positive, default=1536,
                        help="Total prefix plus actor tokens (1536 locked, 1920 for extra stress)")
    parser.add_argument("--actor-tokens", type=_positive, default=384)
    parser.add_argument("--group-size", type=_positive, default=4)
    parser.add_argument("--decode-batch-size", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--host-alias", help="Expected logical GPU node for the current OS hostname")
    parser.add_argument("--chunk-size", type=_positive, default=64)
    parser.add_argument("--lora-r", type=_positive, default=16)
    parser.add_argument("--lora-alpha", type=_positive, default=32)
    parser.add_argument("--vram-limit-bytes", type=_positive, default=G0_VRAM_LIMIT)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--workers", type=_positive, default=4)
    parser.add_argument("--tasks-per-domain", type=_positive, default=64)
    args = parser.parse_args(argv)
    if args.group_size < 2:
        parser.error("RLOO requires at least two sibling sequences")
    args.prefix_len = args.total_seq_len - args.actor_tokens
    if args.prefix_len < 1:
        parser.error("The total sequence must include at least one prefix token")
    return args


def main():
    args = _parse_args()
    rank = os.environ.get("LOCAL_RANK")
    suffix = f"-{int(rank)}" if rank is not None else ""
    output = args.output_json or REPORTS / f"{args.mode}{suffix}.json"
    report = {"mode": args.mode}
    try:
        if args.mode == "probe":
            report.update(probe())
        elif args.mode == "cpu-bench":
            report.update(cpu_bench(args.workers, args.tasks_per_domain))
        else:
            full(args, report)
    except Exception as error:
        report.update(passed=False, g0_qualified=False, error=f"{type(error).__name__}: {error}")
    rendered = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)
    return int(not report.get("passed", True))


if __name__ == "__main__":
    raise SystemExit(main())
