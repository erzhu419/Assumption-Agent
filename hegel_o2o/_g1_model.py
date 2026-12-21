"""Locked G0 NF4 profile, shared actor-only scoring and one-turn decoding."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from . import canary
from ._g1_public import TokenBudgetError, encode_prompt, validate_turn_tokens
from ._g1_training import device, gather, weights_sha256, world_size, write_json
from .types import ActionVerb, parse_wire_actions


_WIRE_ENDS = tuple(f"</{verb.value}>" for verb in ActionVerb)


def _wire_complete(text):
    if not text.rstrip().endswith(_WIRE_ENDS):
        return False
    # Baseline arms may precede the wire with a reasoning block. Preserve
    # the original text for the host and use only the suffix for this check.
    wire = text.lstrip()
    for tag in ("think", "reason"):
        if wire.startswith(f"<{tag}>"):
            wire = wire.partition(f"</{tag}>")[2]
            break
    try:
        return len(parse_wire_actions(wire)) == 1
    except ValueError:
        return False


@dataclass(frozen=True)
class GeneratedTurn:
    prompt: str
    text: str
    prefix_ids: tuple[int, ...]
    actor_ids: tuple[int, ...]
    sampled_logprobs: tuple[float, ...]
    stop_reason: str = "wire_complete"


def compute_dtype(local, precision="auto"):
    import torch

    if local.type != "cuda":
        raise RuntimeError("The locked NF4 backbone needs a CUDA device")
    native = canary._bf16(torch, local.index)
    if precision not in ("auto", "bf16", "fp16") or (precision == "bf16" and not native):
        raise ValueError(f"Unsupported compute precision {precision}")
    return torch.bfloat16 if native and precision != "fp16" else torch.float16


def _load_adapter(path, trainable, digests, *, expected_manifest_digest=None, expected_stage=None):
    """Load only the exact G0 projection matrices into the prebuilt adapters."""
    import torch

    path = Path(path)
    checkpoint = path.is_file()
    if checkpoint:
        stamp = torch.load(path, map_location="cpu", weights_only=True)
    else:
        info = path / "g1_adapter.json"
        if not info.is_file():
            raise ValueError("Missing g1_adapter.json for directory adapter")
        stamp = json.loads(info.read_text(encoding="utf-8"))
    if not isinstance(stamp, dict) or stamp.get("digests") != digests:
        raise ValueError("Adapter backbone mismatch")
    if expected_manifest_digest is not None and stamp.get("manifest_digest") != expected_manifest_digest:
        raise ValueError("Adapter manifest digest mismatch")
    if expected_stage is not None and stamp.get("stage") != expected_stage:
        raise ValueError("Adapter stage mismatch")
    if checkpoint:
        source = stamp["adapter"]
    else:
        from safetensors.torch import load_file

        raw = load_file(path / "adapter_model.safetensors", device="cpu")
        source = {k: raw[k.replace(".default.", ".")] for k in trainable}
        if len(raw) != len(source):
            raise ValueError("Unexpected adapter weights")
    digest = weights_sha256(source)
    if source.keys() != trainable.keys() or stamp.get("adapter_sha256") != digest:
        raise ValueError("Invalid adapter or SHA-256 mismatch")
    with torch.no_grad():
        for name, p in trainable.items():
            value = source[name]
            if value.shape != p.shape or value.dtype != torch.float32:
                raise ValueError(f"Invalid SFT tensor {name}")
            p.copy_(value)
    return digest


def _wrap_ddp(bundle):
    import torch

    # Register only the FP32 adapters with DDP. Broadcasting a second copy of
    # the frozen, packed backbone would defeat the single-card memory budget.
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapters = torch.nn.ParameterList(bundle.trainable.values())

        def forward(self, *args):
            return bundle._score(*args)

    ids = [bundle.device.index] if bundle.device.type == "cuda" else None
    return torch.nn.parallel.DistributedDataParallel(
        Actor(), device_ids=ids, broadcast_buffers=False, bucket_cap_mb=8,
        gradient_as_bucket_view=True,
    )


class ModelBundle:
    """Keep PEFT adapter switching outside DDP and all logits outside the LM forward."""

    def __init__(self, model, trainable, tokenizer, digests, dtype, adapter=None, *,
                 expected_manifest_digest=None, expected_stage=None):
        import torch

        self.model = model
        self.base_model = model.get_base_model()
        self.tokenizer = tokenizer
        self.digests = digests
        self.trainable = trainable
        self.device = next(iter(trainable.values())).device
        self.dtype = dtype
        weights = dict(model.named_parameters())
        self.reference = {k: weights[k.replace(".default.", ".reference.")] for k in trainable}
        if adapter is not None:
            initial = _load_adapter(adapter, trainable, digests,
                                    expected_manifest_digest=expected_manifest_digest,
                                    expected_stage=expected_stage)
        else:
            initial = weights_sha256(trainable)
        profile = initial, digests, str(dtype)
        if any(other != profile for other in gather(profile)):
            raise ValueError("Rank initialization mismatch")
        self.ddp = _wrap_ddp(self) if world_size() > 1 else None
        with torch.no_grad():
            for name, p in self.reference.items():
                p.copy_(trainable[name])
        self.reference_sha256 = initial
        self.verify_reference()
        self.model.train()

    def verify_reference(self):
        if (any(p.requires_grad for p in self.reference.values())
                or weights_sha256(self.reference) != self.reference_sha256):
            raise ValueError("Frozen reference SHA-256 or trainability mismatch")
        return self.reference_sha256

    def no_sync(self):
        return self.ddp.no_sync() if self.ddp is not None else nullcontext()

    def set_adapter(self, name):
        if name not in ("default", "reference"):
            raise ValueError(name)
        self.model.set_adapter(name)
        for k, p in self.model.named_parameters():
            p.requires_grad_(name == "default" and k in self.trainable)

    def _autocast(self):
        import torch

        return (torch.autocast("cuda", dtype=self.dtype, cache_enabled=False)
                if self.device.type == "cuda" else nullcontext())

    def _score(self, prefix_ids, actor_ids, temperature):
        import torch

        validate_turn_tokens(prefix_ids, actor_ids)
        sequence = torch.tensor([(*prefix_ids, *actor_ids)], device=self.device, dtype=torch.long)
        targets = sequence[:, 1:]
        mask = torch.zeros_like(targets, dtype=torch.bool)
        mask[:, len(prefix_ids)-1:] = True
        with self._autocast():
            states = self.base_model.base_model(
                input_ids=sequence, use_cache=False, return_dict=True).last_hidden_state
            logps, _ = canary.chunked_actor_logprobs_and_kl(
                states[:, :-1], self.base_model.get_output_embeddings(), targets, mask,
                chunk_size=64, temperature=temperature,
            )
        return logps

    def score(self, prefix_ids, actor_ids, *, temperature=canary.TEMPERATURE, reference=False):
        import torch

        if reference:
            try:
                self.set_adapter("reference")
                with torch.no_grad():
                    return self._score(prefix_ids, actor_ids, temperature)
            finally:
                self.set_adapter("default")
        if self.ddp is not None and torch.is_grad_enabled():
            return self.ddp(prefix_ids, actor_ids, temperature)
        return self._score(prefix_ids, actor_ids, temperature)

    def generate(self, messages, *, temperature=canary.TEMPERATURE, greedy=False,
                 max_new_tokens=384, generator=None, frozen=False):
        import torch

        if not 1 <= max_new_tokens <= 384 or not 0 < temperature < float("inf"):
            raise ValueError("Invalid sampling profile")
        prompt, prefix = encode_prompt(self.tokenizer, messages)
        was_training = self.model.training
        self.model.eval()
        try:
            with (torch.no_grad(), self._autocast(),
                  self.model.disable_adapter() if frozen else nullcontext()):
                return self._decode(prompt, prefix, temperature, greedy, max_new_tokens, generator)
        finally:
            self.model.train(was_training)

    def _decode(self, prompt, prefix, temperature, greedy, limit, generator):
        """Cache lifetime ends on return. Include the actual stop token in replay."""
        import torch

        base = self.base_model
        eos = getattr(getattr(base, "generation_config", None), "eos_token_id", None)
        stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
        stops.add(getattr(self.tokenizer, "eos_token_id", None))
        inputs = torch.tensor([prefix], device=self.device)
        cache, ids, logps, text = None, [], [], ""
        stop_reason = "max_new_tokens"
        for _ in range(limit):
            result = base.base_model(input_ids=inputs, past_key_values=cache, use_cache=True,
                                     return_dict=True)
            cache = result.past_key_values
            if cache is None:
                raise RuntimeError("Missing KV cache")
            logits = base.get_output_embeddings()(result.last_hidden_state[:, -1]).float() / temperature
            del result
            inputs = (logits.argmax(-1, keepdim=True) if greedy else
                      torch.multinomial(logits.softmax(-1), 1, generator=generator))
            logps.append(logits.log_softmax(-1).gather(-1, inputs).reshape(()))
            ids.append(inputs.item())
            if ids[-1] in stops:
                stop_reason = "eos"
                break
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            if _wire_complete(text):
                stop_reason = "wire_complete"
                break
        del cache
        validate_turn_tokens(prefix, ids)
        return GeneratedTurn(prompt, text, prefix, tuple(ids), tuple(torch.stack(logps).tolist()),
                             stop_reason)

    def export(self, path, *, stage=None, manifest_digest=None):
        self.verify_reference()
        self.model.save_pretrained(path, selected_adapters=["default"], safe_serialization=True,
                                   save_embedding_layers=False)
        write_json(Path(path) / "g1_adapter.json",
                   dict(stage=stage, manifest_digest=manifest_digest, digests=self.digests,
                        adapter_sha256=weights_sha256(self.trainable)))


def load_model(model=canary.DEFAULT_MODEL, *, adapter=None, expected_digests=None, precision="auto",
               expected_manifest_digest=None, expected_stage=None):
    """Reuse the audited G0 loader, including snapshot and tokenizer byte digests."""
    import torch

    local = device()
    dtype = compute_dtype(local, precision)
    args = SimpleNamespace(model=model, lora_r=16, lora_alpha=32)
    report = {}
    # All ranks need the same initialized reference even with rank-specific sampling RNGs.
    with torch.random.fork_rng(devices=[local.index]):
        torch.random.default_generator.manual_seed(0)
        torch.cuda.manual_seed(0)
        peft, trainable, tokenizer, layers = canary._prepare_qlora(args, report, local, dtype)
    digests = {k: report[k] for k in canary.G0_DIGESTS}
    if not canary._valid_digests(report) or (expected_digests is not None and any(
            expected_digests.get(k) != v for k, v in digests.items())):
        raise ValueError("Snapshot, tokenizer or chat template SHA-256 mismatch")
    if (not report["qwen3_4b"] or not canary._post_peft_ok(report["post_peft"], str(dtype))
            or any(layer.weight.dtype != torch.uint8 for layer in layers)):
        raise RuntimeError("Backbone or adapter violates the locked G0 profile")
    bundle = ModelBundle(peft, trainable, tokenizer, digests, dtype, adapter,
                         expected_manifest_digest=expected_manifest_digest,
                         expected_stage=expected_stage)
    if expected_digests and "reference_sha256" in expected_digests:
        if expected_digests["reference_sha256"] != bundle.reference_sha256:
            raise ValueError("Expected a different frozen reference SHA-256")

    # Linear4bit can infer its compute dtype on first use. Check again after
    # prefill, as in the G0 hardware run, before accepting any sampled tokens.
    def check_compute_dtype(module, inputs, output):
        check.remove()
        if any(layer.compute_dtype != dtype for layer in layers):
            raise RuntimeError("4-bit compute precision changed on first forward")

    check = bundle.base_model.base_model.register_forward_hook(check_compute_dtype)
    return bundle
