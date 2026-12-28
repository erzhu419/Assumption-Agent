"""Neutral V3 neural views, bounded execution and a shared generation/replay grammar."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

from .env import (
    MAX_MODEL_DECISIONS, MAX_PRIMITIVE_CALLS, MAX_PROMPT_TOKENS, NeutralV3Env, parse_command,
)
from .memory import (
    MAX_EVIDENCE_BYTES, DemandAwareGenericMemory, GraphCurrentMemory, GraphGenericHistMemory,
    HegelScopeMemory, render_v3_prompt, token_count,
)
from .types import Split, World


NEURAL_ARMS = ("hegel_o2o_v3", "graph_current", "graph_generic_hist")
PROTOCOL = "g2a_v3"
RENDERER_VERSION = "g2a_v3_r2_symbolic"
MAX_MEMORY_TOKENS = 192
MAX_GEN_TOKENS = 384
DEFAULT_ROLLOUT_MAX_NEW_TOKENS = 96
MAX_TOTAL_TOKENS = 1536
MAX_CONSECUTIVE_REPEATS = 3
REPLAY_FP32_TOLERANCE = 1e-5
REPLAY_P95_TOLERANCE = 0.025
REPLAY_MAX_TOLERANCE = 0.50
LOCKED_G0_DIGESTS = {
    "snapshot_sha256": "dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9",
    "tokenizer_sha256": "a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794",
    "chat_template_sha256": "40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541",
}


def _replay_ok(stats, *, fp32=False):
    """Check the token distribution and its tail against fixed protocol limits."""
    p95 = stats.get("p95_abs_sampling_replay_logprob_diff")
    peak = stats.get("max_abs_sampling_replay_logprob_diff")
    return (type(p95) in (int, float) and type(peak) in (int, float)
            and 0 <= p95 <= peak <= (REPLAY_FP32_TOLERANCE if fp32 else REPLAY_MAX_TOLERANCE)
            and p95 <= (REPLAY_FP32_TOLERANCE if fp32 else REPLAY_P95_TOLERANCE))


def tokenizer_provenance(tokenizer):
    """Bind a matching tokenizer to the expected G0 snapshot.

    The model loader independently measures all three digests before use.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None and hasattr(tokenizer, "to_str"):
        backend = tokenizer
    if backend is None:
        # Byte counting and minimal CPU codecs cannot certify an HF bank.
        serialized = ("utf8-byte-count" if tokenizer is None else
                      f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}")
    else:
        serialized = backend.to_str()
    template = getattr(tokenizer, "chat_template", None) or ""
    if isinstance(template, dict):
        template = json.dumps(template, sort_keys=True)
    hashes = dict(tokenizer_sha256=sha256(serialized.encode()).hexdigest(),
                  chat_template_sha256=sha256(template.encode()).hexdigest())
    pinned = all(LOCKED_G0_DIGESTS[k] == value for k, value in hashes.items())
    return dict(hashes, snapshot_sha256=LOCKED_G0_DIGESTS["snapshot_sha256"] if pinned else None,
                tokenizer_kind="hf" if backend is not None else "fallback")


def validate_g2a_turn_tokens(prefix_ids, actor_ids):
    n, m = len(prefix_ids), len(actor_ids)
    if not (1 <= n <= MAX_PROMPT_TOKENS and 1 <= m <= MAX_GEN_TOKENS
            and n + m <= MAX_TOTAL_TOKENS):
        raise ValueError(f"{PROTOCOL} token overflow or empty turn (prompt={n}, action={m})")


class _PromptOverflow(ValueError):
    pass


def _encode(tokenizer, text):
    if tokenizer is None:
        return tuple(text.encode("ascii"))
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    return tuple(getattr(encoded, "ids", encoded))


def _decode(tokenizer, ids):
    if tokenizer is None:
        return bytes(ids).decode("ascii")
    try:
        return tokenizer.decode(list(ids), skip_special_tokens=False)
    except TypeError:
        return tokenizer.decode(list(ids))


def encode_g2a_prompt(tokenizer, prompt_text: str) -> tuple[str, tuple[int, ...]]:
    """Count the actual generation prefix including the assistant role delimiter."""
    template = getattr(tokenizer, "apply_chat_template", None)
    if template and getattr(tokenizer, "chat_template", True):
        messages = [{"role": "user", "content": prompt_text}]
        encoded = template(messages, tokenize=True, add_generation_prompt=True)
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        ids = tuple(int(i) for i in getattr(encoded, "input_ids", encoded))
        text = (_decode(tokenizer, ids) if hasattr(tokenizer, "decode") else
                template(messages, tokenize=False, add_generation_prompt=True))
    else:
        text, ids = prompt_text, _encode(tokenizer, prompt_text)
    if not 0 < len(ids) <= MAX_PROMPT_TOKENS:
        raise _PromptOverflow(f"{PROTOCOL} prompt length {len(ids)} outside 1..{MAX_PROMPT_TOKENS}")
    return text, ids


def _rejection_code(reason):
    if "budget" in reason:
        return "budget"
    if "limit" in reason:
        return "limit"
    if "probe" in reason:
        return "probe"
    if "node" in reason or "addressable" in reason:
        return "node"
    if reason == "Rejected write":
        return "write"
    if reason == "Rejected rebind":
        return "rebind"
    return "syntax"


def _rejection_marker(text, reason):
    """Only echo bounded, parsed public operands. Never interpolate raw errors."""
    code = _rejection_code(reason)
    try:
        command = parse_command(text)
    except ValueError:
        return f"!?:{code}"
    args = list(map(str, command.ids[:2]))
    if command.query is not None:
        args.append(str(command.query))
    detail = "(" + ",".join(args) + ")" if args else ""
    return f"!{command.op}{detail}:{code}"


def render_v3_neural_prompt(session) -> str:
    """Preserve the nine public lines and fit only whole historical records."""
    if session.ep is None:
        raise RuntimeError("No open episode")
    memory = session.memory
    lines = render_v3_prompt(session.reply, memory).split("\n")
    remaining = MAX_MODEL_DECISIONS - session.model_decisions
    lines[0] += f" d={remaining} c={MAX_PRIMITIVE_CALLS - session.primitive_calls}"
    base = memory.base()
    records = lines[-1][len(base):].split()
    while True:
        lines[-1] = " ".join([base, *records])
        prompt = "\n".join(lines)
        if len(prompt) <= MAX_PROMPT_TOKENS:
            try:
                encode_g2a_prompt(session.tokenizer, prompt)
            except _PromptOverflow:
                pass
            else:
                return prompt
        if not records:
            raise _PromptOverflow("Mandatory public fields exceed prompt limit")
        records.pop(0)


@dataclass(frozen=True)
class CommandResult:
    syntax_valid: bool
    exec_valid: bool
    truncated: bool = False
    error: str = ""


def _memory(name, tokenizer, control_mode):
    params = dict(limit=MAX_MEMORY_TOKENS, tokenizer=tokenizer)
    if control_mode not in (None, "mask_historical_scope", "permute_historical_scope"):
        raise ValueError("Unknown historical intervention")
    if name == "hegel_o2o_v3":
        return HegelScopeMemory(**params,
                                mask_historical_scope=control_mode == "mask_historical_scope",
                                permute_historical_scope=control_mode == "permute_historical_scope")
    if control_mode is not None:
        raise ValueError("Historical interventions require Hegel memory")
    if name == "graph_current":
        return GraphCurrentMemory(**params)
    if name == "graph_generic_hist":
        return DemandAwareGenericMemory(**params)
    if name in ("stock_latest", "fifo"):
        return GraphGenericHistMemory(latest_per_key=name == "stock_latest", **params)
    raise ValueError(f"Unknown memory override {name!r}")


class G2aV3NeuralSession:
    """One host ledger. Only the neutral prompt is exposed to the actor."""

    def __init__(self, world: World, arm: str, tokenizer=None, *,
                 memory_override=None, control_mode=None):
        self.env = NeutralV3Env(world, allow_dev=world.split is Split.DEV)
        if arm not in NEURAL_ARMS:
            raise ValueError(f"Unknown neural arm {arm!r}")
        self.world, self.arm, self.tokenizer = world, arm, tokenizer
        self.memory_override, self.control_mode = memory_override, control_mode
        name = arm if memory_override is None else memory_override
        self.memory = _memory(name, tokenizer, control_mode)
        self.ep = self.reply = None
        self.results: list[CommandResult] = []
        self.model_decisions = self.consecutive_repeats = 0
        self.illegal_actions = self.repeat_stops = self.prompt_overflows = 0
        self.truncations = self.generation_truncations = 0
        self.forced_abstention_episodes = 0
        self.clean_no_rejection_episodes = self.valid_terminal_episodes = 0
        self.truncated = self.had_rejection = False

    @property
    def primitive_calls(self):
        return getattr(self.env, "primitive_calls", 0)

    @property
    def world_scores(self):
        return tuple(self.env.scores)

    @property
    def journal(self):
        """All host events including paid verifier failures and charged settlement."""
        return self.env.audit

    def replay_mismatches(self):
        replay = NeutralV3Env(self.world, allow_dev=self.world.split is Split.DEV)
        for event in self.journal:
            if event.wire is None:
                replay.begin_episode()
            else:
                try:
                    replay.step(event.wire)
                except ValueError:
                    # Invalid commands are replayed as host rejections too.
                    pass
        errors = sum(a != b for a, b in zip(replay.audit, self.journal, strict=True))
        return (errors + int(replay.scores != self.env.scores)
                + int(replay.reply != self.reply)
                + int(getattr(replay, "primitive_calls", 0) != self.primitive_calls))

    def persistent_fingerprint(self):
        deployment = self.reply.deployment if self.reply else None
        return (deployment, self.memory.render(), getattr(self.memory, "_dv", ()))

    def clone(self):
        return copy.deepcopy(self, {id(self.tokenizer): self.tokenizer})

    def open_episode(self):
        self.reply = self.env.begin_episode()
        self.ep = self.reply.episode
        self.model_decisions = self.consecutive_repeats = 0
        self.last_command = None
        self.truncated = self.had_rejection = False
        try:
            self.memory.update(self.reply)
            self._prompt = render_v3_neural_prompt(self)
        except ValueError as exc:
            self._settle_overflow(exc)
        return self.ep

    def render_prompt(self) -> str:
        if self.ep is None:
            raise RuntimeError("No open episode")
        return self._prompt

    def _settle_overflow(self, error):
        if not isinstance(error, _PromptOverflow) and "exceed" not in str(error):
            raise error
        self.force_abstention("prompt overflow")

    def _close(self, forced):
        if forced:
            self.truncations += 1
            self.forced_abstention_episodes += 1
            self.truncated = True
        else:
            self.valid_terminal_episodes += 1
            self.clean_no_rejection_episodes += int(not self.had_rejection)
        self.ep = self._prompt = None

    def force_abstention(self, reason="prompt overflow"):
        """Use the reserved primitive and tariff, even after the last model turn."""
        self.reply = self.env.step('["A"]')
        if "prompt" in reason:
            self.prompt_overflows += 1
        self._close(forced=True)
        return CommandResult(False, False, True, reason)

    def _reject(self, text, error):
        self.had_rejection = True
        self.illegal_actions += 1
        evidence = self.memory.evidence
        if error in ("Rejected write", "Rejected rebind"):
            # Replace the CPU renderer's terse L!, P! or R! after paid failures.
            evidence = evidence[:-1]
        evidence += (_rejection_marker(text, error),)
        while len(" ".join(evidence)) > MAX_EVIDENCE_BYTES:
            evidence = evidence[1:]
        self.memory.evidence = evidence

    def apply_command(self, text: str, *, truncated=False) -> CommandResult:
        """Execute once or expose bounded rejection feedback for the next turn."""
        if self.ep is None:
            raise RuntimeError("No open episode")
        self.model_decisions += 1
        self.generation_truncations += int(truncated)
        try:
            command = parse_command(text)
        except ValueError:
            command = None
        key = command or ("malformed", text.strip() if isinstance(text, str) else None)
        self.consecutive_repeats = self.consecutive_repeats + 1 if key == self.last_command else 1
        self.last_command = key
        overflow = command is not None and token_count(text, self.tokenizer) > MAX_GEN_TOKENS
        syntax = (command is not None and not truncated and not overflow
                  and _V3SyntaxMask.advance("", text) == "done")
        error = ""
        forced = ""
        if self.consecutive_repeats > MAX_CONSECUTIVE_REPEATS:
            self.repeat_stops += 1
            forced = error = "Repeated command limit"
        else:
            # A truncated generation may end on an apparently complete command.
            # The host debits a decision without applying that partial action.
            try:
                self.reply = self.env.step(text if syntax else "")
            except ValueError as exc:
                error = str(exc) if syntax else "Malformed command"
                if overflow:
                    error = "Action exceeds generation limit"
                if "Primitive call limit" in error:
                    forced = error
            else:
                if self.reply.value is False:
                    error = "Rejected rebind" if command.op == "R" else "Rejected write"
                try:
                    self.memory.update(self.reply)
                except ValueError as exc:
                    self._settle_overflow(exc)
                if self.reply.op in ("A", "S") and self.ep is not None:
                    self._close(forced=False)
        if error:
            self._reject(text, error)
        if self.ep is not None:
            if self.model_decisions >= MAX_MODEL_DECISIONS:
                forced = forced or "Model decision limit"
            if self.primitive_calls >= MAX_PRIMITIVE_CALLS - 1:
                forced = forced or "Primitive call limit"
            if forced:
                self.force_abstention(forced)
            else:
                try:
                    self._prompt = render_v3_neural_prompt(self)
                except ValueError as exc:
                    self._settle_overflow(exc)
        return self._result(syntax, error, forced)

    def _result(self, syntax, error, forced):
        result = CommandResult(syntax, not error, self.truncated,
                               error or forced or ("prompt overflow" if self.truncated else ""))
        self.results.append(result)
        return result

    def run_episode(self, decision_fn):
        if self.ep is None:
            self.open_episode()
        while self.ep is not None:
            self.apply_command(decision_fn(self))
        return self.world_scores[-1]


_MAX_DIGITS = 12
_MAX_EXPRESSION_DEPTH = 4
_UNCHECKED_WIRE_BYTES = 480
_WIRE_CHARS = frozenset(' 0123456789IOEVPLRSAx"+-*/[],')
_SPACE_ALLOWED = frozenset((
    "quote", "after_op", "node", "after_node", "index", "expr", "op_quote",
    "operand", "end_expr", "scalar", "end",
))


@dataclass(frozen=True, slots=True)
class _WireState:
    phase: str
    op: str = ""
    token: str = ""
    ids: tuple[str, ...] = ()
    # Each frame holds the operator and the degree of its completed left child.
    stack: tuple[tuple[str, int | None], ...] = ()
    digits: int = 0


@lru_cache(maxsize=32768)
def _transition(state, c):
    """One grammar transition. No prefix rescans even within a nested expression."""
    if state == "":
        return _WireState("quote") if c == "[" else None
    if state is None or state == "done":
        return None
    phase, op, word, ids, stack = state.phase, state.op, state.token, state.ids, state.stack
    digit = "0" <= c <= "9"
    if digit and state.digits == _MAX_DIGITS:
        return None
    if c == " " and phase in _SPACE_ALLOWED:
        return state

    def go(phase, token="", *, ids=ids, stack=stack, digits=0):
        return _WireState(phase, op, token, ids, stack, digits)

    def finish(degree):
        if not stack:
            return go("end")
        operator, left = stack[-1]
        if left is None:
            return go("operand", stack=stack[:-1] + ((operator, degree),))
        degree = left + degree if operator == "*" else max(left, degree)
        return go("end_expr", str(degree), stack=stack[:-1]) if degree <= 3 else None

    if phase == "quote" and c == '"':
        return go("verb")
    if phase == "verb" and c in "IOEVPLRSA":
        return _WireState("verb_end", c)
    if phase == "verb_end" and c == '"':
        return go("after_op")
    if phase == "after_op":
        if c == "]" and op in "SA":
            return "done"
        if c == "," and op not in "SA":
            return go("node")
    if phase in ("node", "node_digits"):
        if digit:
            key = word + c
            if len(key) <= 2 and word != "0" and not (
                    key in ids and (len(key) == 2 or key == "0")):
                return go("node_digits", key)
        elif word and word not in ids:
            return _transition(go("after_node", ids=ids + (word,)), c)
    if phase == "after_node":
        if c == "]" and op in "IVE":
            return "done"
        if c == ",":
            if op == "I":
                return go("node") if len(ids) < 6 else None
            if op != "V":
                return go({"R": "index", "L": "expr"}.get(op, "scalar"))
    if phase == "index" and digit:
        return go("end") if c == "0" else go("index_digits", digits=1)
    if phase == "index_digits":
        return go(phase, digits=state.digits + 1) if digit else _transition(go("end"), c)

    divisor = stack and stack[-1][0] == "/" and stack[-1][1] is not None
    if phase in ("scalar", "expr") and c == '"':
        return go("leaf")
    if phase == "leaf" and c == "x" and op == "L" and not divisor:
        # Block a fourth power at the variable, before it creates a dead prefix.
        if sum(left or 0 for operator, left in stack if operator == "*") >= 3:
            return None
        return go("x_end")
    if phase == "x_end" and c == '"':
        return finish(1)

    # Count numerator and denominator digits separately. Keep a legal final
    # digit available when a zero numerator or denominator cannot close.
    if phase == "leaf" and c == "-":
        return go("numerator_start")
    if phase in ("leaf", "numerator_start", "numerator") and digit:
        zero = c == "0" and word != "1"
        if divisor and zero and state.digits + 1 == _MAX_DIGITS:
            return None
        return go("numerator", "0" if zero else "1", digits=state.digits + 1)
    if phase == "numerator" and c == "/" and not (divisor and word == "0"):
        return go("denominator_start", word)
    if phase in ("denominator_start", "denominator") and digit:
        zero = c == "0" and phase == "denominator_start"
        if zero and state.digits + 1 == _MAX_DIGITS:
            return None
        return go("denominator_start" if zero else "denominator", word, digits=state.digits + 1)
    if phase in ("numerator", "denominator") and c == '"' and not (divisor and word == "0"):
        return finish(0)

    if phase == "expr" and c == "[" and len(stack) < _MAX_EXPRESSION_DEPTH and not divisor:
        return go("op_quote")
    if phase in ("expr", "scalar") and c == "-":
        return go("integer_start")
    if phase in ("expr", "scalar", "integer_start") and digit:
        if divisor and c == "0":
            return None
        return go("integer", "0" if c == "0" else "1", digits=1)
    if phase == "integer":
        if digit:
            return go(phase, word, digits=state.digits + 1) if word != "0" else None
        return _transition(finish(0), c)
    if phase == "op_quote" and c == '"':
        return go("operator")
    if phase == "operator" and c in "+-*/":
        return go("operator_end", stack=stack + ((c, None),))
    if phase == "operator_end" and c == '"':
        return go("operand")
    if phase == "operand" and c == ",":
        return go("expr")
    if phase == "end_expr" and c == "]":
        return finish(int(word))
    if phase == "end" and c == "]":
        return "done"
    return None


@lru_cache(maxsize=2048)
def _remaining_bytes(state):
    """Find a shortest legal completion near the host's ASCII wire limit."""
    if state == "done":
        return 0
    # Prefer immediate closing delimiters and bare scalar leaves. Duplicate
    # one-digit inspection IDs may require one more digit before closure.
    if state.phase in ("scalar", "expr"):
        return 1 + _remaining_bytes(_transition(state, "1"))
    if state.phase == "node":
        return 1 + _remaining_bytes(_transition(state, next(k for k in "0123456789" if k not in state.ids)))
    for c in ']",1A+023456789':
        next_state = _transition(state, c)
        if next_state is not None:
            return 1 + _remaining_bytes(next_state)
    raise AssertionError(f"Unfinishable command prefix {state}")


@lru_cache(maxsize=32768)
def _wire_char(cursor, c):
    if cursor is None or cursor == "done":
        return None
    size, state = (0, "") if cursor == "" else cursor
    state = _transition(state, c)
    size += 1
    if (state is None or size > 512
            or (size > _UNCHECKED_WIRE_BYTES and size + _remaining_bytes(state) > 512)):
        return None
    return "done" if state == "done" else (size, state)


class _V3SyntaxMask:
    """Shared generation and replay mask. True always means allowed.

    Only ASCII pieces can enter the trie. In particular no partial ByteLevel
    UTF-8 sequence can later decode to a non-ASCII whitespace character.
    Episode-dependent legality (IDs, budget, exact demand set) is host-side.
    """

    initial_state = start = ""

    def __init__(self, tokenizer=None, stop_ids=()):
        self.tokenizer = tokenizer
        self._pieces = None
        self._trie = {}
        self._max_piece_len = 0
        self._allowed = lru_cache(maxsize=4096)(self._walk)
        self._allowed_unbounded = lru_cache(maxsize=4096)(self._walk_unbounded)
        self._tensor = lru_cache(maxsize=512)(self._tensor_mask)
        self._decode = lru_cache(maxsize=256)(self._piece)

        def ids(value):
            return (value,) if isinstance(value, int) else value or ()

        stops = set(ids(stop_ids))
        for attr in ("eos_token_id", "eos_token_ids", "eot_token_id", "stop_token_id",
                     "stop_token_ids", "stop_ids"):
            stops.update(ids(getattr(tokenizer, attr, None)))
        self._special = set(ids(getattr(tokenizer, "all_special_ids", ())))
        for i in self._special - stops:
            if self._piece(i) in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eos|>",
                                  "<|end_of_turn|>", "</s>", "<eos>"):
                stops.add(i)
        self.stop_ids = frozenset(stops)

    def _piece(self, i):
        if not hasattr(self.tokenizer, "decode"):
            return self.tokenizer.convert_ids_to_tokens(i).replace("Ġ", " ")
        try:
            return self.tokenizer.decode([i], skip_special_tokens=False)
        except TypeError:
            return self.tokenizer.decode([i])

    @property
    def pieces(self):
        if self._pieces is None:
            tokenizer = self.tokenizer
            size = max(getattr(tokenizer, "vocab_size", 0),
                       len(tokenizer) if hasattr(tokenizer, "__len__") else 0)
            if not size and hasattr(tokenizer, "get_vocab"):
                size = max(tokenizer.get_vocab().values()) + 1
            if not size:
                raise ValueError("A token mask requires an enumerable vocabulary")
            self._pieces = [self._piece(i) for i in range(size)]
            for i, piece in enumerate(self._pieces):
                if (not piece or i in self.stop_ids or i in self._special
                        or not _WIRE_CHARS.issuperset(piece)):
                    continue
                self._max_piece_len = max(self._max_piece_len, len(piece))
                branch = self._trie
                for c in piece:
                    branch = branch.setdefault(c, {})
                branch.setdefault("", []).append(i)
        return self._pieces

    @staticmethod
    def advance(state, piece):
        """Consume a whole token, including merges across JSON boundaries."""
        if not piece.isascii():
            return None
        for c in piece:
            state = _wire_char(state, c)
            if state is None:
                break
        return state

    def accepts(self, text):
        if type(text) is not str or not text.isascii() or len(text) > 512:
            return False
        tokenizer = self.tokenizer
        if (not hasattr(tokenizer, "encode") or
                not (hasattr(tokenizer, "decode") or hasattr(tokenizer, "convert_ids_to_tokens"))):
            return self.advance(self.start, text) == "done"
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
        state, pieces = self.start, []
        for i in getattr(ids, "ids", ids):
            if i in self.stop_ids or i in self._special:
                return False
            piece = self._decode(i)
            if not piece:
                return False
            pieces.append(piece)
            state = self.advance(state, piece)
            if state is None:
                return False
        return state == "done" and "".join(pieces) == text

    def _walk_trie(self, state, transition):
        if state == "done":
            return tuple(sorted(self.stop_ids))
        if self._pieces is None:
            _ = self.pieces
        allowed, todo = [], [(state, self._trie)]
        while todo:
            current, branch = todo.pop()
            for c, child in branch.items():
                if not c:
                    allowed.extend(child)
                    continue
                following = transition(current, c)
                if following is not None:
                    todo.append((following, child))
        return tuple(sorted(allowed))

    def _walk(self, cursor):
        return self._walk_trie(cursor, _wire_char)

    def _walk_unbounded(self, state):
        # All pieces fit, so an initial byte count of zero can be omitted.
        return self._walk_trie(state, _transition)

    def _allowed_for(self, cursor):
        if cursor == "done":
            return tuple(sorted(self.stop_ids))
        if cursor is None:
            return ()
        if self._pieces is None:
            _ = self.pieces
        size, state = (0, "") if cursor == "" else cursor
        if size + self._max_piece_len <= _UNCHECKED_WIRE_BYTES:
            return self._allowed_unbounded(state)
        return self._allowed(cursor)

    @staticmethod
    def _tensor_mask(size, allowed, device):
        import torch

        mask = torch.zeros(size, dtype=torch.bool, device=device)
        if allowed:
            mask[list(allowed)] = True
        return mask

    def step_mask(self, vocab_size, state, step, *, device=None):
        """Boolean keep mask. Padding outside the tokenizer is always blocked."""
        allowed = tuple(i for i in self._allowed_for(state) if 0 <= i < vocab_size)
        if device is not None:
            return self._tensor(vocab_size, allowed, device)
        mask = [False] * vocab_size
        for i in allowed:
            mask[i] = True
        return tuple(mask)

    def apply(self, logits, state, step):
        """Mask the last dimension of torch logits, or a flat CPU list."""
        if hasattr(logits, "masked_fill_"):
            keep = self.step_mask(logits.shape[-1], state, step, device=logits.device)
            if logits.requires_grad:
                return logits.masked_fill(~keep, float("-inf"))
            return logits.masked_fill_(~keep, float("-inf"))
        for i, keep in enumerate(self.step_mask(len(logits), state, step)):
            if not keep:
                logits[i] = float("-inf")
        return logits
