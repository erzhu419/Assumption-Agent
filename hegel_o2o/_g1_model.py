"""Locked G0 NF4 profile, shared actor-only scoring and one-turn decoding."""

from __future__ import annotations

import inspect
import json
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from . import _g1_option_a as option_a, canary
from ._g1_public import TokenBudgetError, encode_prompt, validate_turn_tokens
from ._g1_rivals import split_rival_envelope
from ._g1_training import (
    TRAINING_PROVENANCE, check_flat_memory_stamp, checkpoint_config, device, gather,
    load_flat_memory_bank, sync_errors, training_provenance, weights_sha256, world_size, write_json,
)
from .types import ActionVerb, _unique, parse_wire_actions


_WIRE_ENDS = tuple(f"</{verb.value}>" for verb in ActionVerb)
_ADAPTER_ARMS = {
    "sft": "hegel_o2o", "rloo": "hegel_o2o",
    "sft_standard_r1": "standard_r1", "rloo_standard_r1": "standard_r1",
    "sft_flat_memory": "flat_memory", "rloo_flat_memory": "flat_memory",
}


def _default_closed_menu_arm(allow_mem, allow_short_schema):
    return "flat_memory" if allow_mem else "standard_r1" if allow_short_schema else "hegel_o2o"


def _wire_complete(text, *, allow_mem: bool = False, allow_short_schema: bool = False,
                   protocol: str = "legacy", arm: str | None = None):
    if not text.rstrip().endswith(_WIRE_ENDS):
        return False
    if protocol == "closed_menu_v2":
        if arm is None:
            arm = _default_closed_menu_arm(allow_mem, allow_short_schema)
        # A malformed memory operation may still have a complete scoreable wire.
        return bool(option_a.parse_closed_menu_v2_output(arm, text)[1])
    if protocol != "legacy":
        raise ValueError("Unknown generation protocol")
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


@dataclass(frozen=True)
class _WireTriggers:
    size: int
    close: frozenset[int]
    whitespace: frozenset[int]


def _wire_triggers(tokenizer):
    """Use full decoding if the tokenizer cannot enumerate and decode every piece."""
    try:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            from tokenizers.decoders import ByteLevel

            # Contextual decoders can rewrite a suffix across token boundaries.
            if not isinstance(backend.decoder, ByteLevel):
                return None
        size = getattr(tokenizer, "vocab_size", 0)
        if hasattr(tokenizer, "__len__"):
            size = max(size, len(tokenizer))
        if hasattr(tokenizer, "get_vocab"):
            ids = set(tokenizer.get_vocab().values())
            if hasattr(tokenizer, "get_added_vocab"):
                ids.update(tokenizer.get_added_vocab().values())
            size = max(size, len(ids))
            if ids != set(range(size)):
                return None
        if size <= 0:
            return None
        close, whitespace = set(), set()
        for token in range(size):
            piece = tokenizer.decode([token], skip_special_tokens=False)
            if ">" in piece:
                close.add(token)
            # ByteLevel can split UTF-8 whitespace across tokens. A continuation
            # byte alone may decode as a replacement character or an empty string.
            if not piece or piece.isspace() or "\ufffd" in piece:
                whitespace.add(token)
    except Exception:
        # Optional tokenizer APIs can fail even when decoding full runs works.
        return None
    return _WireTriggers(size, frozenset(close), frozenset(whitespace))


@dataclass(frozen=True)
class _FreeField:
    """Only syntax state survives a token boundary. No field contents are stored."""

    tag: str
    quoted: bool = False
    closers: str = ""  # Pending JSON delimiters, innermost last.
    expect: str = "end"  # JSON continuation, after the string if quoted.
    escape: int = 0  # -1 after a backslash, positive for remaining Unicode digits.
    nonempty: bool = False
    pending: str = ""


_WIRE_STARTS = (
    ('<probe>{"query":{"arguments":{},"name":"', _FreeField("probe_sorted", quoted=True)),
    ('<probe>{"query":{"name":"', _FreeField("probe", quoted=True)),
    ('<route_tree>{"target_id":"', _FreeField("route_tree", quoted=True)),
    ('<refute>{"target_id":"', _FreeField("refute", quoted=True, closers="}")),
    ('<aufhebung_lift>{"target_id":"', _FreeField("aufhebung_lift", quoted=True, closers="}")),
    ('<aufhebung_lift>{"artifact":', _FreeField("aufhebung_lift", closers="}", expect="value")),
    ('<commit>{"deliveries":[', _FreeField("commit", closers="}]", expect="array")),
    ("<abstain>{}</abstain>", "done"),
)
_QUOTED_TAILS = {
    "probe_sorted": '}}</probe>',
    "probe": ',"arguments":{}}}</probe>',
    "route_tree": '}</route_tree>',
}
_MEM_START = (("<mem>{", _FreeField("mem", closers="}", expect="object")),)
_END_SPECIALS = frozenset({
    "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>",
    "<|end_of_turn|>", "<|endofturn|>", "<end_of_turn>", "<|end_of_message|>",
    "<|end|>", "<|stop|>", "<|eot|>", "<|eos|>", "<eos>", "</s>",
})
_JSON_WORDS = {"t": "rue", "f": "alse", "n": "ull"}
_JSON_SPACE = " \t\r\n"
_DIGITS = "0123456789"
_COMPARISON_STARTS = _DIGITS + "=-"
_INVALID_COMPARISON = re.compile(f"<(?![{_COMPARISON_STARTS}])")
_HEX = _DIGITS + "abcdefABCDEF"
_ESCAPES = '"\\/bfnrtu'
_STRING_BREAK = re.compile(r'["\\\x00-\x1f]')


def _token_ids(value):
    return (value,) if isinstance(value, int) else value or ()


def _configured_stops(*sources):
    stops = set()
    for source in sources:
        for config in (source, getattr(source, "generation_config", None), getattr(source, "config", None)):
            for name in ("eos_token_id", "eos_token_ids", "eot_token_id", "stop_token_id",
                         "stop_token_ids", "stop_ids"):
                stops.update(_token_ids(getattr(config, name, None)))
    return frozenset(stops)


class _SyntaxMask:
    """Incremental closed-menu grammar over decoded pieces, independent of the prompt."""

    def __init__(self, arm, protocol, tokenizer, stop_ids=()):
        if protocol != "closed_menu_v2" or arm not in option_a.INSTRUCTIONS:
            raise ValueError("Syntax-only decoding requires a closed_menu_v2 neural arm")
        self.arm, self.tokenizer = arm, tokenizer
        self.tag = "reason" if arm in ("base_cot", "standard_r1") else "calc"
        self.after_calc = _MEM_START if arm == "flat_memory" else _WIRE_STARTS
        self.start = ((f"<{self.tag}>", _FreeField(self.tag)), *self.after_calc)
        self.close = ((f"</{self.tag}>", "after_calc"),)
        self.close_after_angle = ((f"/{self.tag}>", "after_calc"),)
        self.masks = {}
        self.tokens = defaultdict(list)
        self.separators = []
        self.ends = []
        self.angles = []
        self.after_angle = []
        self.string_breaks = []
        self.json_starts = []
        self.escape_starts = []
        size = max(getattr(tokenizer, "vocab_size", 0),
                   len(tokenizer) if hasattr(tokenizer, "__len__") else 0)
        if not size:
            raise ValueError("Syntax-only decoding requires an enumerable vocabulary")
        self.pieces = []
        self.configured_stops = _configured_stops(tokenizer).union(_token_ids(stop_ids))
        stops = set(self.configured_stops)
        special = set(getattr(tokenizer, "all_special_ids", ()) or ())
        for i in range(size):
            piece = tokenizer.decode([i], skip_special_tokens=False)
            self.pieces.append(piece)
            if i in special and piece.strip() in _END_SPECIALS:
                stops.add(i)
            if not piece.strip() or i in stops:
                self.ends.append(i)
            if i in stops:
                # Stop IDs never enter a pre-completion allow list.
                continue
            if piece:
                if piece[0] in _COMPARISON_STARTS + "/":
                    self.after_angle.append(i)
                self.tokens[piece].append(i)
                if piece.isspace() or piece.lstrip().startswith("<"):
                    self.separators.append(i)
                if "<" in piece:
                    self.angles.append(i)
                if _STRING_BREAK.search(piece):
                    self.string_breaks.append(i)
                start = piece.lstrip(_JSON_SPACE)
                if not start or start[0] in _DIGITS + '"{}[],:-tfn':
                    self.json_starts.append(i)
                if piece[0] in _ESCAPES + _HEX:
                    self.escape_starts.append(i)
        self.stop_ids = frozenset(stops)
        self.spellings = sorted(self.tokens)

    def _literal_candidates(self, choices):
        """Look up shorter pieces directly, then the contiguous range of longer merges."""
        candidates = set()
        for literal, _ in choices:
            for n in range(1, len(literal)):
                candidates.update(self.tokens.get(literal[:n], ()))
            i = bisect_left(self.spellings, literal)
            while i < len(self.spellings) and self.spellings[i].startswith(literal):
                candidates.update(self.tokens[self.spellings[i]])
                i += 1
        return candidates

    def advance(self, state, piece):
        """Consume the entire piece, including merges such as '><', '>{"' and '","'."""
        if state is None:
            return None
        # ByteLevel can decode a partial UTF-8 sequence as U+FFFD, then
        # turn it into whitespace when the full run is decoded. Keep the
        # entire token after '<' ASCII, including during forced closure.
        if not piece.isascii() and (state == self.close_after_angle
                                    or isinstance(state, _FreeField) and state.pending):
            return None
        while piece:
            if state == "done":
                return state if piece.isspace() else None
            if state in ("after_calc", "after_mem"):
                piece = piece.lstrip()
                if not piece:
                    return state
                state = self.after_calc if state == "after_calc" else _WIRE_STARTS
            if isinstance(state, tuple):
                # Each alternative consists of a literal and its continuation.
                for literal, following in state:
                    if piece.startswith(literal):
                        state, piece = following, piece[len(literal):]
                        break
                else:
                    return tuple((s[len(piece):], end) for s, end in state if s.startswith(piece)) or None
                continue
            tag = state.tag
            if tag == self.tag:
                body, close, rest = (state.pending + piece).partition("</")
                pending = ""
                if not close and body.endswith("<"):
                    pending, body = "<", body[:-1]
                # Only the exact closing literal may consume a slash. All
                # other '<' characters must start an ASCII comparison.
                if _INVALID_COMPARISON.search(body):
                    return None
                # Visible ASCII survives ByteLevel reassembly. Individually
                # decoded U+FFFD pieces can join into Unicode whitespace.
                nonempty = state.nonempty or any("!" <= ch <= "~" for ch in body)
                if not close:
                    return _FreeField(tag, nonempty=nonempty, pending=pending)
                if not nonempty:
                    return None
                state, piece = self.close, close + rest
                continue
            # Free JSON values still have to be syntactically complete. Keep
            # object/array context and integer syntax, leaving keys and values
            # (including unknown handles and empty deliveries) to the host.
            quoted, escape = state.quoted, state.escape
            closers, expect = state.closers, state.expect
            for i, char in enumerate(piece):
                if quoted:
                    if escape == -1:
                        if char not in _ESCAPES:
                            return None
                        escape = 4 if char == "u" else 0
                    elif escape:
                        if char not in _HEX:
                            return None
                        escape -= 1
                    elif char == "\\":
                        escape = -1
                    elif char == '"':
                        quoted = False
                        if tag in _QUOTED_TAILS:
                            state = ((_QUOTED_TAILS[tag], "done"),)
                            break
                    elif ord(char) < 32:
                        return None
                    continue
                if expect == "digits":
                    if char in _DIGITS:
                        continue
                    expect = "end"
                if expect == "minus":
                    if char not in _DIGITS:
                        return None
                    expect = "value"
                if char in _JSON_SPACE:
                    continue
                if char in "}]":
                    if expect not in ("end", "object", "array") or not closers.endswith(char):
                        return None
                    closers, expect = closers[:-1], "end"
                    if not closers:
                        state = ((f"</{tag}>", "after_mem" if tag == "mem" else "done"),)
                        break
                elif expect == "end" and char == ",":
                    expect = "key" if closers.endswith("}") else "value"
                elif expect in ("key", "object") and char == '"':
                    quoted, expect = True, "colon"
                elif expect == "colon" and char == ":":
                    expect = "value"
                elif expect not in ("array", "value"):
                    return None
                elif char == '"':
                    quoted, expect = True, "end"
                elif char == "{":
                    closers, expect = closers + "}", "object"
                elif char == "[":
                    closers, expect = closers + "]", "array"
                elif char == "-":
                    expect = "minus"
                elif char in _DIGITS:
                    expect = "end" if char == "0" else "digits"
                elif char in _JSON_WORDS:
                    state = ((_JSON_WORDS[char], _FreeField(tag, closers=closers)),)
                    break
                else:
                    return None
            else:
                return _FreeField(tag, quoted, closers, expect, escape)
            piece = piece[i + 1:]
        return state

    def apply(self, logits, state, step):
        """Cache sparse allow lists for literals and deny lists for crossed delimiters."""
        import torch

        # Teacher inclusion applies before the cap. From step 240 the close
        # takes priority even over a valid continuation such as '2' after 'rank<'.
        if step >= 240 and isinstance(state, _FreeField) and state.tag == self.tag and state.nonempty:
            state = self.close_after_angle if state.pending else self.close
        # The Qwen output projection is padded beyond the tokenizer vocabulary.
        if logits.numel() > len(self.pieces):
            logits[len(self.pieces):].fill_(-torch.inf)
        key = state, logits.device, logits.numel()
        if key not in self.masks:
            allow = not isinstance(state, _FreeField)
            if isinstance(state, tuple):
                candidates = self._literal_candidates(state)
            elif state == "done":
                # Semantically invalid actions can reach this state before the
                # host accepts a wire. Still allow EOS, never another action.
                candidates = self.ends
            elif allow:
                candidates = self.separators
            elif state.tag == self.tag:
                candidates = self.angles
                if state.pending:
                    allow, candidates = True, self.after_angle
            elif state.escape:
                allow, candidates = True, self.escape_starts
            elif state.quoted:
                candidates = self.string_breaks
            else:
                allow, candidates = True, self.json_starts
            ids = [i for i in candidates if i < logits.numel()
                   and (state == "done" or (self.advance(state, self.pieces[i]) is not None) == allow)]
            if not allow:
                # Free fields use sparse deny lists even for ordinary-looking EOS pieces.
                ids.extend(i for i in self.stop_ids if 0 <= i < logits.numel())
            if allow and not ids:
                raise ValueError("Tokenizer cannot express a required closed-menu literal")
            self.masks[key] = allow, torch.tensor(ids, dtype=torch.long, device=logits.device)
        allow, indices = self.masks[key]
        if allow:
            kept = logits.index_select(0, indices)
            logits.fill_(-torch.inf).index_copy_(0, indices, kept)
        elif indices.numel():
            logits.index_fill_(0, indices, -torch.inf)
        return state


def _select_cache(cache, indices):
    """Compact DynamicCache in place, or return a compact legacy tensor cache."""
    import torch

    for method in ("batch_select_indices", "reorder_cache"):
        select = getattr(cache, method, None)
        if select is not None:
            result = select(indices)
            return cache if result is None else result
    if isinstance(cache, torch.Tensor):
        return cache.index_select(0, indices)
    if isinstance(cache, (tuple, list)):
        return type(cache)(_select_cache(part, indices) for part in cache)
    if cache is None or isinstance(cache, int):  # A shared length has no batch axis.
        return cache
    raise TypeError(f"Cannot select active rows from {type(cache).__name__}")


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
        for key in ("arm", *TRAINING_PROVENANCE):
            if key in config:
                if key in stamp and stamp[key] != config[key]:
                    raise ValueError(f"Inconsistent checkpoint {key}")
                stamp[key] = config[key]
        if (str(stamp.get("stage")).startswith("sft") and "sft_completed_updates" in config
                and config["sft_completed_updates"] != stamp.get("global_step")):
            raise ValueError("Inconsistent SFT checkpoint progress")
    if stamp.get("protocol", "legacy") != "legacy":
        if stamp["protocol"] not in option_a.PROTOCOLS:
            raise ValueError("Unknown adapter protocol")
        dataset = stamp.get("shared_dataset_sha256")
        if not isinstance(dataset, str) or not re.fullmatch(r"[0-9a-f]{64}", dataset):
            raise ValueError("Missing or invalid shared dataset SHA-256")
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
                                  "flat_memory_bank_sha256", *TRAINING_PROVENANCE)
            if k in stamp}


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
            return bundle._score_batch(*args)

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
            self._trigger_tokenizer = None
            forward = getattr(self.base_model.base_model, "forward", self.base_model.base_model)
            params = inspect.signature(forward).parameters
            self._supports_masks = ("attention_mask" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()))
            self.digests = digests
            self.trainable = trainable
            self.device = next(iter(trainable.values())).device
            self.dtype = dtype
            weights = dict(model.named_parameters())
            self.reference = {k: weights[k.replace(".default.", ".reference.")] for k in trainable}
            for p in self.reference.values():
                p.requires_grad_(False)
            self.adapter_arm = None
            self.adapter_path = adapter
            self.adapter_stage = None
            self.adapter_protocol = None
            self.shared_dataset_sha256 = None
            self.training_provenance = {}
            self.flat_memory_bank_path = flat_memory_bank_path
            self.flat_memory_bank_sha256 = None
            if adapter is not None:
                stamp = _adapter_stamp(Path(adapter))
                initial = _load_adapter(adapter, trainable, digests, stamp=stamp,
                                        flat_memory_bank_path=flat_memory_bank_path,
                                        expected_manifest_digest=expected_manifest_digest,
                                        expected_stage=expected_stage)
                self.adapter_stage = stamp.get("stage")
                self.adapter_arm = _ADAPTER_ARMS.get(self.adapter_stage)
                self.adapter_protocol = stamp.get("protocol", "legacy")
                self.shared_dataset_sha256 = stamp.get("shared_dataset_sha256")
                self.training_provenance = training_provenance(stamp)
                self.flat_memory_bank_sha256 = stamp.get("flat_memory_bank_sha256")
                del stamp
            else:
                initial = weights_sha256(trainable)
            profile = initial, digests, str(dtype), self.adapter_protocol, self.training_provenance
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
        # PEFT 0.17 enables the selected adapter, even for a frozen reference.
        # Only the two known adapter parameter sets ever change trainability.
        for p in self.reference.values():
            p.requires_grad_(False)
        for p in self.trainable.values():
            p.requires_grad_(name == "default")

    def _autocast(self):
        import torch

        return (torch.autocast("cuda", dtype=self.dtype, cache_enabled=False)
                if self.device.type == "cuda" else nullcontext())

    def _padded_inputs(self, rows, *, left):
        """Align real token positions independently of padding and cache length."""
        import torch

        width = max(map(len, rows))
        pad = getattr(self.tokenizer, "pad_token_id", None)
        if pad is None:
            pad = next(iter(_token_ids(getattr(self.tokenizer, "eos_token_id", None))), None)
        if pad is None and any(len(row) < width for row in rows):
            raise ValueError("Padding requires a pad or EOS token")
        sequences, masks, positions = [], [], []
        for row in rows:
            n = len(row)
            before = width - n if left else 0
            after = width - n - before
            sequences.append([pad] * before + list(row) + [pad] * after)
            masks.append([0] * before + [1] * n + [0] * after)
            positions.append([0] * before + list(range(n)) + [0] * after)
        inputs = torch.tensor(sequences, device=self.device, dtype=torch.long)
        if not self._supports_masks:
            # Legacy causal models can ignore right padding and uniform prefixes.
            if left and any(len(row) < width for row in rows):
                raise ValueError("Unequal prefixes require a model with attention masks")
            return inputs, {}
        return inputs, dict(attention_mask=torch.tensor(masks, device=self.device),
                            position_ids=torch.tensor(positions, device=self.device))

    def _score_batch(self, pairs, temperature):
        import torch

        for prefix, actor in pairs:
            validate_turn_tokens(prefix, actor)
        rows = [(*prefix, *actor) for prefix, actor in pairs]
        if len(rows) == 1:
            sequence, options = torch.tensor(rows, device=self.device, dtype=torch.long), {}
        else:
            sequence, options = self._padded_inputs(rows, left=False)
        targets = sequence[:, 1:]
        mask = torch.zeros_like(targets, dtype=torch.bool)
        lengths = []
        for i, (prefix, actor) in enumerate(pairs):
            start = len(prefix) - 1
            mask[i, start:start + len(actor)] = True
            lengths.append(len(actor))
        with self._autocast():
            states = self.base_model.base_model(
                input_ids=sequence, **options, use_cache=False, return_dict=True).last_hidden_state
            logps, _ = canary.chunked_actor_logprobs_and_kl(
                states[:, :-1], self.base_model.get_output_embeddings(), targets, mask,
                chunk_size=64, temperature=temperature,
            )
        return list(logps.split(lengths))

    def score(self, prefix_ids, actor_ids, *, temperature=canary.TEMPERATURE, reference=False):
        return self.score_batch([(prefix_ids, actor_ids)], temperature=temperature,
                                reference=reference)[0]

    def score_batch(self, pairs: Sequence[tuple[Sequence[int], Sequence[int]]], *,
                    temperature=canary.TEMPERATURE, reference=False) -> list[Tensor]:
        """Score real actor positions only, in row order, with one chunked head."""
        import torch

        if not pairs:
            return []
        if reference:
            try:
                with torch.no_grad():
                    self.set_adapter("reference")
                    return self._score_batch(pairs, temperature)
            finally:
                self.set_adapter("default")
        # Even in no_sync(), DDP forward can collectively rebuild buckets after a
        # synced backward. Ragged batches score locally and reduce gradients explicitly.
        if self.ddp is not None and torch.is_grad_enabled() and self.ddp.require_backward_grad_sync:
            return self.ddp(pairs, temperature)
        return self._score_batch(pairs, temperature)

    def generate(self, messages, *, temperature=canary.TEMPERATURE, greedy=False,
                 max_new_tokens=384, generator=None, frozen=False, allow_mem: bool = False,
                 allow_short_schema: bool = False, protocol: str = "legacy", arm: str | None = None,
                 return_logprobs: bool = True, syntax_only: bool = False) -> GeneratedTurn:
        return self.generate_batch(
            [messages], temperature=temperature, greedy=greedy, max_new_tokens=max_new_tokens,
            generators=[generator], frozen=frozen, allow_mem=allow_mem,
            allow_short_schema=allow_short_schema, protocol=protocol, arm=arm,
            return_logprobs=return_logprobs, syntax_only=syntax_only)[0]

    def generate_batch(self, requests, *, temperature=canary.TEMPERATURE, greedy=False,
                       max_new_tokens=384, generators=None, frozen=False, allow_mem: bool = False,
                       allow_short_schema: bool = False, protocol: str = "legacy", arm: str | None = None,
                       return_logprobs: bool = True, syntax_only: bool = False) -> list[GeneratedTurn]:
        """Decode one message sequence per request, with an independent RNG per row."""
        import torch

        if (protocol not in option_a.PROTOCOLS or not 1 <= max_new_tokens <= 384
                or not 0 < temperature < float("inf")):
            raise ValueError("Invalid sampling profile")
        if generators is None:
            generators = [None] * len(requests)
        if len(requests) != len(generators):
            raise ValueError("Expected one generator per request")
        if not requests:
            return []
        prompts = [encode_prompt(self.tokenizer, messages) for messages in requests]
        if self._trigger_tokenizer is not self.tokenizer:
            self._triggers = _wire_triggers(self.tokenizer)
            self._trigger_tokenizer = self.tokenizer
        was_training = self.model.training
        if frozen:
            active = getattr(self.model, "active_adapter", getattr(self.model, "active", "default"))
        if was_training:
            self.model.eval()
        try:
            with (torch.no_grad(), self._autocast(),
                  self.model.disable_adapter() if frozen else nullcontext()):
                return self._decode(prompts, temperature, greedy, max_new_tokens, generators,
                                    return_logprobs=return_logprobs, syntax_only=syntax_only, allow_mem=allow_mem,
                                    allow_short_schema=allow_short_schema, protocol=protocol, arm=arm)
        finally:
            if frozen:
                # Exiting PEFT's disable_adapter() can re-enable reference gradients.
                self.set_adapter(active)
            if was_training:
                self.model.train()

    def _decode(self, prompts, temperature, greedy, limit, generators, *, return_logprobs,
                syntax_only=False, **wire_options):
        """Keep original row indices across evictions. Replay includes the stop token."""
        import torch

        base = self.base_model
        active = list(range(len(prompts)))
        if syntax_only:
            stops = _configured_stops(self.tokenizer, self.model, base)
            arm = wire_options.get("arm")
            if arm is None:
                arm = _default_closed_menu_arm(wire_options.get("allow_mem"), wire_options.get("allow_short_schema"))
            protocol = wire_options.get("protocol")
            grammar = getattr(self, "_syntax_mask", None)
            if (grammar is None or grammar.tokenizer is not self.tokenizer
                    or grammar.arm != arm or grammar.configured_stops != stops or protocol != "closed_menu_v2"):
                grammar = self._syntax_mask = _SyntaxMask(arm, protocol, self.tokenizer, stop_ids=stops)
            stops = grammar.stop_ids
            cursors = [grammar.start] * len(prompts)
        else:
            eos = getattr(getattr(base, "generation_config", None), "eos_token_id", None)
            stops = set(_token_ids(eos))
            stops.update(_token_ids(getattr(self.tokenizer, "eos_token_id", None)))
        if len(active) == 1:
            inputs = torch.tensor([prompts[0][1]], device=self.device)
            options = {}
        else:
            inputs, options = self._padded_inputs([prefix for _, prefix in prompts], left=True)
        cache = None
        ids = [[] for _ in prompts]
        logps = [[] for _ in prompts]
        texts = [""] * len(prompts)
        reasons = ["max_new_tokens"] * len(prompts)
        triggers = self._triggers
        saw_close_angle = [False] * len(prompts)
        for step in range(limit):
            result = base.base_model(input_ids=inputs, **options, past_key_values=cache,
                                     use_cache=True, return_dict=True)
            cache = result.past_key_values
            if cache is None:
                raise RuntimeError("Missing KV cache")
            logits = base.get_output_embeddings()(result.last_hidden_state[:, -1])
            del result
            if syntax_only:
                for i, row in enumerate(active):
                    cursor = cursors[row]
                    if step:
                        cursor = grammar.advance(cursor, grammar.pieces[ids[row][-1]])
                    cursors[row] = grammar.apply(logits[i], cursor, step)
            if greedy and not return_logprobs:
                inputs = logits.argmax(-1, keepdim=True)
            else:
                log_probs = (logits.float() / temperature).log_softmax(-1)
                if greedy:
                    inputs = logits.argmax(-1, keepdim=True)
                else:
                    probs = log_probs.exp()
                    inputs = torch.cat([torch.multinomial(probs[i:i+1], 1, generator=generators[row])
                                        for i, row in enumerate(active)])
                    del probs
                if return_logprobs:
                    selected = log_probs.gather(-1, inputs).flatten()
                    for row, value in zip(active, selected.unbind(), strict=True):
                        logps[row].append(value)
                del log_probs
            del logits

            keep = []
            for i, token in enumerate(inputs.flatten().tolist()):
                row = active[i]
                tokens = ids[row]
                tokens.append(token)
                if token in stops:
                    if syntax_only and cursors[row] != "done":
                        # argmax on all -inf logits can still return index zero.
                        raise ValueError("No finite continuation before the closed-menu action was complete")
                    # EOS belongs to the sampled trajectory but never to the host text.
                    texts[row] = self.tokenizer.decode(tokens[:-1], skip_special_tokens=False) if len(tokens) > 1 else ""
                    reasons[row] = "eos"
                    continue
                if triggers is not None and token >= triggers.size:
                    # An unindexed token (e.g. added after caching) invalidates the shortcut.
                    triggers = None
                check = step + 1 == limit or triggers is None
                if triggers is not None:
                    if token in triggers.close:
                        saw_close_angle[row] = check = True
                    elif saw_close_angle[row] and token in triggers.whitespace:
                        check = True
                if check:
                    texts[row] = self.tokenizer.decode(tokens, skip_special_tokens=False)
                    if _wire_complete(texts[row], **wire_options):
                        reasons[row] = "wire_complete"
                        continue
                keep.append(i)
            if not keep or step + 1 == limit:
                break
            if len(keep) < len(active):
                indices = torch.tensor(keep, device=self.device)
                cache = _select_cache(cache, indices)
                active = [active[i] for i in keep]
                inputs = inputs.index_select(0, indices)
                options = {k: v.index_select(0, indices) for k, v in options.items()}
            if options:
                mask = options["attention_mask"]
                options["attention_mask"] = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
                options["position_ids"] = options["position_ids"][:, -1:] + 1
        del cache
        turns = []
        for row, (prompt, prefix) in enumerate(prompts):
            validate_turn_tokens(prefix, ids[row])
            scores = tuple(torch.stack(logps[row]).tolist()) if return_logprobs else ()
            turns.append(GeneratedTurn(prompt, texts[row], prefix, tuple(ids[row]), scores, reasons[row]))
        return turns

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
