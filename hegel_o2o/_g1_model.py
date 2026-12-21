"""Locked G0 NF4 profile, shared actor-only scoring and one-turn decoding."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from . import canary
from ._g1_public import TokenBudgetError, encode_prompt, validate_turn_tokens
from ._g1_rivals import split_rival_envelope
from ._g1_training import (
    check_flat_memory_stamp, checkpoint_config, device, gather, load_flat_memory_bank, sync_errors,
    weights_sha256, world_size, write_json,
)
from .types import ActionVerb, _unique, parse_wire_actions


_WIRE_ENDS = tuple(f"</{verb.value}>" for verb in ActionVerb)
_ADAPTER_ARMS = {
    "sft": "hegel_o2o", "rloo": "hegel_o2o",
    "sft_standard_r1": "standard_r1", "rloo_standard_r1": "standard_r1",
    "sft_flat_memory": "flat_memory", "rloo_flat_memory": "flat_memory",
}


def _wire_complete(text, *, allow_mem: bool = False, allow_short_schema: bool = False):
    if not text.rstrip().endswith(_WIRE_ENDS):
        return False
    # Baseline arms may precede the wire with one envelope. Preserve
    # the original text for the host and use only the suffix for this check.
    wire = text.lstrip()
    if allow_mem and wire.startswith("<mem>"):
        _, wire, _ = split_rival_envelope("flat_memory", wire)
    else:
        # Keep the G1a sampling boundary even for malformed reasoning. The
        # rival parser independently rejects nested tags before execution.
        for tag in ("think", "reason"):
            if wire.startswith(f"<{tag}>"):
                wire = wire.partition(f"</{tag}>")[2]
                break
    try:
        return len(parse_wire_actions(wire, allow_short_schema=allow_short_schema)) == 1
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


def _adapter_stamp(path, *, metadata_only=False):
    if path.is_file():
        import torch
        stamp = torch.load(path, map_location="meta" if metadata_only else "cpu", weights_only=True)
    else:
        info = path / "g1_adapter.json"
        if not info.is_file():
            raise ValueError("Missing g1_adapter.json for directory adapter")
        stamp = json.loads(info.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(stamp, dict):
        raise ValueError("Malformed adapter metadata")
    if path.is_file():
        config = checkpoint_config(stamp)
        if "arm" in config:
            if "arm" in stamp and stamp["arm"] != config["arm"]:
                raise ValueError("Inconsistent checkpoint arm")
            stamp["arm"] = config["arm"]
    return stamp


def _adapter_arm(stamp):
    stage = stamp.get("stage")
    if not isinstance(stage, str) or stage not in _ADAPTER_ARMS:
        raise ValueError("Missing or unknown adapter stage for trained arm")
    arm = _ADAPTER_ARMS[stage]
    # c9e0714d2 primary exports have no arm field. Rival exports always do.
    if stamp.get("arm", "hegel_o2o") != arm:
        raise ValueError("Adapter arm and stage mismatch")
    digest = stamp.get("manifest_digest")
    if not isinstance(digest, str) or not digest.strip():
        raise ValueError("Missing adapter manifest digest")
    if arm == "flat_memory":
        check_flat_memory_stamp(stamp)
    return arm


def adapter_metadata(path, *, arm, manifest_digest):
    """Check provenance before loading a directory export or a training checkpoint."""
    path = Path(path)
    stamp = _adapter_stamp(path, metadata_only=True)
    if _adapter_arm(stamp) != arm:
        raise ValueError(f"Adapter arm mismatch for {arm}")
    if stamp["manifest_digest"] != manifest_digest:
        raise ValueError("Adapter manifest digest mismatch")
    return {k: stamp[k] for k in ("stage", "arm", "manifest_digest", "adapter_sha256", "digests",
                                  "flat_memory_bank_sha256") if k in stamp}


def _load_adapter(path, trainable, digests, *, expected_manifest_digest=None, expected_stage=None,
                  flat_memory_bank_path=None, stamp=None):
    """Load only the exact G0 projection matrices into the prebuilt adapters."""
    import torch

    path = Path(path)
    if stamp is None:
        stamp = _adapter_stamp(path)
    if stamp.get("digests") != digests:
        raise ValueError("Adapter backbone mismatch")
    if expected_manifest_digest is not None and stamp.get("manifest_digest") != expected_manifest_digest:
        raise ValueError("Adapter manifest digest mismatch")
    if expected_stage is not None and stamp.get("stage") != expected_stage:
        raise ValueError("Adapter stage mismatch")
    # A raw restart checkpoint can restore tensors without claiming a trained arm.
    if not (path.is_file() and stamp.get("stage") is None and "arm" not in stamp
            and expected_stage is None and expected_manifest_digest is None):
        if _adapter_arm(stamp) == "flat_memory":
            load_flat_memory_bank(path, expected_sha256=stamp["flat_memory_bank_sha256"],
                                  flat_memory_bank_path=flat_memory_bank_path)
    if path.is_file():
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

    with sync_errors():
        actor = Actor()
        ids = [bundle.device.index] if bundle.device.type == "cuda" else None
    return torch.nn.parallel.DistributedDataParallel(
        actor, device_ids=ids, broadcast_buffers=False, bucket_cap_mb=8,
        gradient_as_bucket_view=True,
    )


class ModelBundle:
    """Keep PEFT adapter switching outside DDP and all logits outside the LM forward."""

    def __init__(self, model, trainable, tokenizer, digests, dtype, adapter=None, *,
                 expected_manifest_digest=None, expected_stage=None, flat_memory_bank_path=None):
        import torch

        with sync_errors():
            self.model = model
            self.base_model = model.get_base_model()
            self.tokenizer = tokenizer
            self.digests = digests
            self.trainable = trainable
            self.device = next(iter(trainable.values())).device
            self.dtype = dtype
            weights = dict(model.named_parameters())
            self.reference = {k: weights[k.replace(".default.", ".reference.")] for k in trainable}
            self.adapter_arm = None
            self.adapter_path = adapter
            self.flat_memory_bank_path = flat_memory_bank_path
            self.flat_memory_bank_sha256 = None
            if adapter is not None:
                stamp = _adapter_stamp(Path(adapter))
                initial = _load_adapter(adapter, trainable, digests, stamp=stamp,
                                        flat_memory_bank_path=flat_memory_bank_path,
                                        expected_manifest_digest=expected_manifest_digest,
                                        expected_stage=expected_stage)
                self.adapter_arm = _ADAPTER_ARMS.get(stamp.get("stage"))
                self.flat_memory_bank_sha256 = stamp.get("flat_memory_bank_sha256")
                del stamp
            else:
                initial = weights_sha256(trainable)
            profile = initial, digests, str(dtype)
        if world_size() > 1 and any(other != profile for other in gather(profile)):
            raise ValueError("Rank initialization mismatch")
        self.ddp = _wrap_ddp(self) if world_size() > 1 else None
        with sync_errors():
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
        # Even in no_sync(), DDP forward can collectively rebuild buckets after a
        # synced backward. Ragged batches score locally and reduce gradients explicitly.
        if self.ddp is not None and torch.is_grad_enabled() and self.ddp.require_backward_grad_sync:
            return self.ddp(prefix_ids, actor_ids, temperature)
        return self._score(prefix_ids, actor_ids, temperature)

    def generate(self, messages, *, temperature=canary.TEMPERATURE, greedy=False,
                 max_new_tokens=384, generator=None, frozen=False, allow_mem: bool = False,
                 allow_short_schema: bool = False):
        import torch

        if not 1 <= max_new_tokens <= 384 or not 0 < temperature < float("inf"):
            raise ValueError("Invalid sampling profile")
        prompt, prefix = encode_prompt(self.tokenizer, messages)
        was_training = self.model.training
        self.model.eval()
        try:
            with (torch.no_grad(), self._autocast(),
                  self.model.disable_adapter() if frozen else nullcontext()):
                return self._decode(prompt, prefix, temperature, greedy, max_new_tokens, generator,
                                    allow_mem=allow_mem, allow_short_schema=allow_short_schema)
        finally:
            self.model.train(was_training)

    def _decode(self, prompt, prefix, temperature, greedy, limit, generator, *,
                allow_mem=False, allow_short_schema=False):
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
            if _wire_complete(text, allow_mem=allow_mem, allow_short_schema=allow_short_schema):
                stop_reason = "wire_complete"
                break
        del cache
        validate_turn_tokens(prefix, ids)
        return GeneratedTurn(prompt, text, prefix, tuple(ids), tuple(torch.stack(logps).tolist()),
                             stop_reason)

    def export(self, path, *, stage=None, manifest_digest=None, extra_metadata=None):
        self.verify_reference()
        stamp = dict(stage=stage, manifest_digest=manifest_digest, digests=self.digests,
                     adapter_sha256=weights_sha256(self.trainable))
        if extra_metadata:
            if stamp.keys() & extra_metadata.keys():
                raise ValueError("Cannot override adapter provenance")
            stamp.update(extra_metadata)
        self.model.save_pretrained(path, selected_adapters=["default"], safe_serialization=True,
                                   save_embedding_layers=False)
        write_json(Path(path) / "g1_adapter.json", stamp)


def load_model(model=canary.DEFAULT_MODEL, *, adapter=None, expected_digests=None, precision="auto",
               expected_manifest_digest=None, expected_stage=None, flat_memory_bank_path=None):
    """Reuse the audited G0 loader, including snapshot and tokenizer byte digests."""
    import torch

    with sync_errors():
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
                         flat_memory_bank_path=flat_memory_bank_path,
                         expected_manifest_digest=expected_manifest_digest,
                         expected_stage=expected_stage)
    with sync_errors():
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
