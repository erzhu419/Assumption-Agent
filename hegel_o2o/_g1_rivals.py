"""Public linear views, episode-local text memory and train-only demonstrations."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from . import _g1_option_a as option_a
from ._g1_public import (
    PublicEpisodeState, TokenBudgetError, _GRAMMAR, _short, encode_prompt, encode_turn,
    serialize_episode_prompt,
)
from ._g1_training import write_json
from .g1_data import ReleaseManifest, _parents, _plain, _train, training_families
from .g1_env import PublicReferenceSolver, make_episode, run_episode
from .manifest import Split, SplitCustodyError
from .types import ActionVerb as V, _unique, format_wire_action, parse_wire_actions


RIVAL_ARMS = ("standard_r1", "flat_memory")
RIVAL_INSTRUCTIONS = {
    "standard_r1": "Check your plan in <reason>...</reason>, then emit one wire action.",
    "flat_memory": 'Use flat memory via <mem>{"op":"ADD"|"UPDATE"|"DELETE"|"NOOP",...}</mem>, '
                   'then emit one wire action.',
}
_OP_FIELDS = {"ADD": {"op", "text"}, "UPDATE": {"op", "id", "text"},
              "DELETE": {"op", "id"}, "NOOP": {"op"}}
MEMORY_OPS = tuple(_OP_FIELDS)


def _check_arm(arm):
    if arm not in RIVAL_ARMS:
        raise ValueError("Unknown rival arm")


def _valid_text(text):
    return type(text) is str and bool(text.strip()) and not re.search(r"[\ud800-\udfff]", text)


def _check_op(data):
    if (type(data) is not dict or data.get("op") not in MEMORY_OPS
            or data.keys() != _OP_FIELDS[data["op"]]
            or not all(map(_valid_text, data.values()))):
        raise ValueError("Invalid memory operation")
    return data["op"]


@dataclass(frozen=True)
class FlatMemoryEntry:
    entry_id: str
    text: str
    domain: str
    tags: tuple[str, ...]
    updated_turn: int


class FlatMemoryBank:
    """Bounded FIFO storage. Entry identifiers are never reused after deletion."""

    def __init__(self, max_entries=64):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("Expected a positive memory capacity")
        self.max_entries = max_entries
        self._entries = []
        self._next_id = 1

    @property
    def entries(self) -> tuple[FlatMemoryEntry, ...]:
        return tuple(self._entries)

    def clone(self):
        bank = FlatMemoryBank(self.max_entries)
        bank._entries = self._entries.copy()  # the entries themselves are immutable
        bank._next_id = self._next_id
        return bank

    def apply_op(self, op_dict, *, turn: int, domain: str) -> str:
        op = _check_op(op_dict)
        if type(turn) is not int or turn < 0 or not _valid_text(domain):
            raise ValueError("Invalid memory turn or domain")
        if op == "ADD":
            entry = FlatMemoryEntry(f"m{self._next_id}", op_dict["text"], domain, (), turn)
            self._next_id += 1
            self._entries.append(entry)
            if len(self._entries) > self.max_entries:
                self._entries.pop(0)
        elif op in ("UPDATE", "DELETE"):
            for i, entry in enumerate(self._entries):
                if entry.entry_id == op_dict["id"]:
                    if op == "DELETE":
                        self._entries.pop(i)
                    else:
                        self._entries[i] = FlatMemoryEntry(
                            entry.entry_id, op_dict["text"], domain, entry.tags, turn)
                    break
            else:
                raise ValueError("Unknown memory entry")
        return op

    def retrieve(self, query_text: str, *, top_k: int = 4) -> tuple[FlatMemoryEntry, ...]:
        """TF-IDF cosine over the current bank, with stable ID ties."""
        if type(top_k) is not int or top_k < 0:
            raise ValueError("Expected a nonnegative retrieval count")

        # The wire grammar and tariff header repeat across tasks. On a bit menu
        # the printed domain equation and node roles do not govern the clients.
        header, grammar, body = query_text.partition(_GRAMMAR)
        if grammar:
            rates, _, formula = header.partition("\n")
            if ":bit=" in body:
                formula = ""
                body = "\n".join(line for line in body.splitlines() if " role=" not in line)
            query_text = f"{rates.partition(' ')[0]} {formula} {body}"

        def words(text):
            return Counter(w for w in re.findall(r"\w+", text.casefold()) if not w.isdecimal())

        docs = {e.entry_id: words(f"{e.domain} {e.text}") for e in self._entries}
        df = Counter(word for doc in docs.values() for word in doc)
        idf = {w: 1 + math.log((1 + len(docs)) / (1 + count)) for w, count in df.items()}

        def unit_vector(counts):
            weights = {w: tf * idf[w] for w, tf in counts.items() if w in idf}
            norm = math.sqrt(sum(v * v for v in weights.values()))
            return {w: v / norm for w, v in weights.items()}

        query = unit_vector(words(query_text))

        def key(entry):
            doc = unit_vector(docs[entry.entry_id])
            similarity = sum(v * query.get(w, 0.) for w, v in doc.items())
            return -similarity, entry.entry_id

        return tuple(sorted(self._entries, key=key)[:top_k])

    def to_dict(self):
        return dict(max_entries=self.max_entries, next_id=self._next_id,
                    entries=[dict(entry_id=e.entry_id, text=e.text, domain=e.domain,
                                  tags=list(e.tags), updated_turn=e.updated_turn)
                             for e in self._entries])

    @classmethod
    def from_dict(cls, payload):
        if (type(payload) is not dict or payload.keys() != {"max_entries", "next_id", "entries"}
                or type(payload["entries"]) is not list):
            raise ValueError("Invalid memory bank")
        bank = cls(payload["max_entries"])
        bank._next_id = payload["next_id"]
        if (len(payload["entries"]) > bank.max_entries
                or type(bank._next_id) is not int or bank._next_id < 1):
            raise ValueError("Invalid memory capacity or cursor")
        last = 0
        for row in payload["entries"]:
            if (type(row) is not dict
                    or row.keys() != {"entry_id", "text", "domain", "tags", "updated_turn"}
                    or not all(_valid_text(row[k]) for k in ("text", "domain", "entry_id"))
                    or not re.fullmatch(r"m[1-9][0-9]*", row["entry_id"])
                    or not last < int(row["entry_id"][1:]) < bank._next_id
                    or type(row["tags"]) is not list or not all(map(_valid_text, row["tags"]))
                    or type(row["updated_turn"]) is not int or row["updated_turn"] < 0):
                raise ValueError("Invalid memory entry")
            last = int(row["entry_id"][1:])
            bank._entries.append(FlatMemoryEntry(**dict(row, tags=tuple(row["tags"]))))
        return bank

    def bank_sha256(self):
        data = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(data.encode()).hexdigest()

    def save(self, path):
        write_json(path, dict(self.to_dict(), bank_sha256=self.bank_sha256()))

    @classmethod
    def load(cls, path, expected_sha256=None):
        payload = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
        if type(payload) is not dict:
            raise ValueError("Invalid memory bank")
        stored = payload.pop("bank_sha256", None)
        bank = cls.from_dict(payload)
        if stored != bank.bank_sha256() or (expected_sha256 is not None and stored != expected_sha256):
            raise ValueError("Memory bank SHA-256 mismatch")
        return bank


def _reference_rollout(spec, visit, *, max_turns=24, allow_sensor_patch=True):
    """Keep the recorder on the public side of the existing wire driver."""
    _train(spec)
    solver = PublicReferenceSolver()

    def policy(state):
        action = solver.choose(state)
        visit(state, action)
        return action

    episode = make_episode(spec, allow_sensor_patch=allow_sensor_patch)
    outcome = run_episode(episode, policy, max_turns=max_turns)
    if not outcome.parse_ok or not outcome.exec_ok or outcome.truncated:
        raise ValueError(f"Incomplete or invalid reference trajectory for {spec.parent_id}")
    return outcome


def _public_notes(state: PublicEpisodeState, action):
    """Abstract the public equations and witnessed decisions into reusable advice."""
    if not state.receipts:
        kinds = {probe.kind for probe in state.probes}
        if "bit" in kinds:
            if state.obligations[0].query[0] == "parity":
                yield "Parity = XOR(bit, bit). One reply leaves parity unknown."
                yield "Budget both bit probes together for parity, plus routes and verification."
            else:
                yield "Separate bit clients? Buy higher-weight bit first."
                yield "Match bit index to client, independent of menu order."
        elif "quote" in kinds:
            yield "Use a nonzero amount. Unit scale = quote / amount."
            yield "Apply scale then discount, tax and credit in order. Return negates net."
            yield "Use the audit modulus on the raw audit input, independent of unit scale."
            yield f"Budget {state.price('verify')} per checkout, return and audit plus route prices."
        elif "poly" in kinds:
            yield "Check poly at nonzero n against the printed square.increment equation."
            yield "Stable sort records by key, preserving input rank on ties."
            yield "Weigh recurrence and stable clients separately when pricing poly and sort checks."
        elif "trial" in kinds:
            yield "Compute trial lag = x - prev_x from applied values in the receipt."
            yield "Prefer a cheap trial far from the first applied lag to separate slope from bias."
            yield "Use the nominal equation for reset even when a trial shows a residual."
    if action.verb is V.AUFHEBUNG_LIFT:
        role = next(key for key, value in state.targets.items() if value == action.target_id)
        yield {
            "primary": "Refute primary with the amount and quote before a unit scale schema_lift.",
            "poly": "Use nonzero n as witness to refute poly then patch the recurrence.",
            "sort": "Refute sort with the records before a stable rank schema_lift.",
            "law": "Fit residual slope over two distinct lag values for the law schema_lift.",
            "sensor": "When sensorPatch is enabled, patch the sensor by the trial residual intercept.",
        }[role]


def build_offline_flat_memory_bank(manifest, *, max_entries=64):
    """Deduplicate by strategy across families, including shared two-bit tasks."""
    bank = FlatMemoryBank(max_entries)
    parents = training_families(manifest)
    if not parents:
        raise SplitCustodyError("Flat memory requires training parents")
    notes = {}

    def record(state, action):
        task = "bit" if state.probes[0].kind == "bit" else state.domain
        group = notes.setdefault(task, {})
        for note in _public_notes(state, action):
            group.setdefault(note, set()).add(state.domain)

    for spec in parents:
        _reference_rollout(spec, record)
    # Interleave groups so small banks cover several tasks before repeating one.
    for i, row in enumerate(zip_longest(*(group.items() for group in notes.values()))):
        for item in row:
            if item is None:
                continue
            text, sources = item
            # Rotate source attribution for advice observed in multiple domains.
            domain = sorted(sources)[i % len(sources)]
            bank.apply_op(dict(op="ADD", text=text), turn=0, domain=domain)
            if len(bank.entries) == max_entries:
                return bank
    return bank


def strip_tree_parent_links(prompt: str) -> str:
    return "\n".join(line.partition(" p=")[0] if " role=" in line else line
                     for line in prompt.split("\n"))


def _rival_view(arm, state, tokenizer, memory_bank, top_k, *, protocol="legacy"):
    _check_arm(arm)
    if protocol not in option_a.PROTOCOLS:
        raise ValueError("Unknown rival protocol")
    prompt = strip_tree_parent_links(serialize_episode_prompt(state, tokenizer))
    entries = (memory_bank.retrieve(prompt, top_k=top_k)
               if arm == "flat_memory" and memory_bank is not None else ())
    base = (option_a.closed_menu_prompt(arm, prompt) if protocol == "closed_menu_v2"
            else RIVAL_INSTRUCTIONS[arm] + "\n" + prompt)
    while True:
        block = ""
        if arm == "flat_memory":
            block = "\n[FLAT_MEMORY]\n" + "\n".join(
                f"{e.entry_id} {e.domain} {e.text}" for e in entries)
        messages = [dict(role="user", content=base + block)]
        try:
            encode_prompt(tokenizer, messages)
            return messages, entries
        except TokenBudgetError:
            if not entries:
                raise
            entries = entries[:-1]


def format_rival_messages(arm: str, state: PublicEpisodeState, *, tokenizer=None,
                          memory_bank: FlatMemoryBank | None = None, top_k: int = 4,
                          protocol: str = "legacy"
                          ) -> list[dict[str, str]]:
    return _rival_view(arm, state, tokenizer, memory_bank, top_k, protocol=protocol)[0]


def split_rival_envelope(arm: str, raw: str) -> tuple[dict | None, str, bool]:
    """Keep the wire suffix scoreable even if the memory instruction is invalid."""
    _check_arm(arm)
    text = raw.lstrip()
    if arm == "standard_r1":
        wire = raw  # A single bare action is still allowed.
        if text.startswith("<reason>"):
            body, close, suffix = text.removeprefix("<reason>").partition("</reason>")
            if not close or not _valid_text(body) or re.search(r"</?(?:reason|think)", body):
                return None, raw, False
            wire = suffix.strip()
        # The host consumes the returned text even when the validity flag is false.
        try:
            _, = parse_wire_actions(wire, allow_short_schema=True)
        except ValueError:
            return None, raw, False
        return None, wire, True
    if not text.startswith("<mem>"):
        return None, raw, False
    body = text.removeprefix("<mem>").lstrip()
    try:
        op, end = json.JSONDecoder(object_pairs_hook=_unique).raw_decode(body)
    except (ValueError, RecursionError):
        # An invalid operation still gets a wire attempt. Skip quoted strings
        # and never treat an unterminated string as a completed envelope.
        for match in re.finditer(r'"(?:\\.|[^"\\])*"|"|</mem>', body):
            if match[0] == '"':
                break
            if match[0] == "</mem>":
                return None, body[match.end():].strip(), False
        return None, raw, False
    tail = body[end:].lstrip()
    if not tail.startswith("</mem>"):
        return None, raw, False
    wire = tail.removeprefix("</mem>").strip()
    if wire.startswith(("<mem", "</mem")):
        return None, raw, False
    try:
        _check_op(op)
    except ValueError:
        return None, wire, False
    return op, wire, True


def parse_rival_output(arm: str, raw: str) -> tuple[dict | None, str, bool]:
    """Expand rival aliases for the strict host without changing sampled tokens."""
    op, wire, valid = split_rival_envelope(arm, raw)
    if wire.lstrip().startswith("<aufhebung_lift>"):
        try:
            parse_wire_actions(wire)
        except ValueError:
            try:
                action, = parse_wire_actions(wire, allow_short_schema=True)
            except ValueError:
                return op, wire, valid  # Keep failed wires scoreable by the host.
            wire = format_wire_action(action, compact=True)
    return op, wire, valid


class RivalSession:
    """One fresh session per training sibling or evaluation episode."""

    def __init__(self, arm, memory_bank=None, *, protocol="legacy"):
        _check_arm(arm)
        if protocol not in option_a.PROTOCOLS:
            raise ValueError("Unknown rival protocol")
        self.arm = arm
        self.protocol = protocol
        self.retrieval_truncations = 0
        self.bank = None
        if arm == "flat_memory":
            self.bank = memory_bank.clone() if memory_bank is not None else FlatMemoryBank()

    def messages(self, state, tokenizer=None):
        messages, entries = _rival_view(self.arm, state, tokenizer, self.bank, 4,
                                        protocol=self.protocol)
        if self.bank is not None:
            self.retrieval_truncations += min(4, len(self.bank.entries)) - len(entries)
        return messages

    def consume(self, state, raw):
        if self.protocol == "closed_menu_v2":
            op, wire, valid = option_a.parse_closed_menu_v2_output(self.arm, raw)
        else:
            op, wire, valid = parse_rival_output(self.arm, raw)
        if op is None or not valid:
            return None, wire, valid
        try:
            name = self.bank.apply_op(op, turn=len(state.receipts), domain=state.domain)
        except ValueError:
            return None, wire, False
        return name, wire, True


def _memory_op(state, visible):
    """Manage pending checks using only receipts and IDs rendered this turn."""
    noop = dict(op="NOOP")
    if not state.receipts or not state.receipts[-1].accepted:
        return noop
    last = state.receipts[-1]
    if last.verb is V.PROBE:
        text = f"{last.handle}={_short(last.value)}"
        for entry in visible:
            if entry.text.startswith(last.handle + "="):
                return noop if entry.text == text else dict(op="DELETE", id=entry.entry_id)
        return dict(op="ADD", text=text)
    if last.verb is V.REFUTE:
        probe = next((r for r in reversed(state.receipts) if r.verb is V.PROBE and r.accepted), None)
        for entry in visible:
            if probe and entry.text.startswith(probe.handle + "="):
                return dict(op="UPDATE", id=entry.entry_id, text=f"{last.handle} refuted")
    if last.verb is V.AUFHEBUNG_LIFT:
        for entry in visible:
            if entry.text == f"{last.handle} refuted":
                return dict(op="DELETE", id=entry.entry_id)
    return noop


def _demonstration(session, state, action, tokenizer):
    messages, visible = _rival_view(session.arm, state, tokenizer, session.bank, 4)
    if session.bank is None:
        envelope = (f"<reason>B={state.remaining_budget}, {len(state.receipts)} receipts. "
                    f"{action.verb.value}.</reason>")
    else:
        op = json.dumps(_memory_op(state, visible), separators=(",", ":"))
        envelope = f"<mem>{op}</mem>"
    wire = format_wire_action(action, compact=True)
    try:
        prefix, actor = encode_turn(tokenizer, messages, envelope + wire)
    except TokenBudgetError:
        # A byte tokenizer can spend 377 tokens on one transition program.
        # Short node names decode to exactly the same validated wire action.
        if action.verb is not V.AUFHEBUNG_LIFT or action.payload.mode != "schema_lift":
            raise
        wire = format_wire_action(action, compact=True, short_schema=True)
        try:
            prefix, actor = encode_turn(tokenizer, messages, envelope + wire)
        except TokenBudgetError:
            envelope = (f"<reason>{action.verb.value}</reason>" if session.bank is None
                        else '<mem>{"op":"NOOP"}</mem>')
            prefix, actor = encode_turn(tokenizer, messages, envelope + wire)
    response = envelope + wire
    if not session.consume(state, response)[2]:
        raise ValueError("Invalid reference envelope")
    sizes = dict(prefix_tokens=len(prefix), actor_tokens=len(actor),
                 total_tokens=len(prefix) + len(actor))
    return messages, response, sizes


def build_rival_sft_dataset(source, arm, *, split=Split.TRAIN, tokenizer=None, memory_bank=None,
                            max_turns=24, allow_sensor_patch=True):
    """One supervised envelope and wire action per live reference turn."""
    _check_arm(arm)
    specs = _parents(source, split)
    if arm == "flat_memory" and memory_bank is None and isinstance(source, ReleaseManifest):
        memory_bank = build_offline_flat_memory_bank(source)
    rows = []
    for spec in specs:
        session = RivalSession(arm, memory_bank)
        turns = []

        def capture(state, action):
            messages, response, sizes = _demonstration(session, state, action, tokenizer)
            meta = dict(parent_id=spec.parent_id, split=spec.split.value, arm=arm, domain=state.domain,
                        lambda_c=str(state.lambda_c), turn=len(turns), verb=action.verb.value,
                        rollout="reference", student=False, **sizes)
            turns.append(dict(prompt_messages=messages, assistant_wire_action=response,
                              turn_metadata=meta))

        outcome = _reference_rollout(spec, capture, max_turns=max_turns,
                                     allow_sensor_patch=allow_sensor_patch)
        for turn in turns:
            turn["episode_outcome"] = _plain(outcome)
        rows.extend(turns)
    return rows
