"""g2a_v2 public protocol, memory views and persistent neutral execution."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import gcd
from types import MappingProxyType
from typing import Mapping

from hegel_o2o.manifest import SplitCustodyError

from . import types as prices
from .architectures import DependencyIndex
from .env import NeutralPersistentEnv, _degree, execute
from .types import Action, Expr, H, PersistentWorldSpec, PublicEpisode, Reply, Split, Version, affine


NEURAL_ARMS = ("hegel_o2o", "graph_cache", "flat_rl", "r1_tool")
PROTOCOL = "g2a_v2"
RENDERER_VERSION = "g2a_v2_r3"
MAX_PROMPT_TOKENS = 1152
MAX_GEN_TOKENS = 384
DEFAULT_ROLLOUT_MAX_NEW_TOKENS = 96
MAX_TOTAL_TOKENS = 1536
MAX_MEMORY_TOKENS = 288
MAX_PRIMITIVE_CALLS = 32
MAX_MODEL_DECISIONS = 24
MAX_CONSECUTIVE_REPEATS = 3
_MAX_DIGITS = 12
_MAX_EXPRESSION_DEPTH = 4
REPLAY_FP32_TOLERANCE = 1e-5
REPLAY_P95_TOLERANCE = .025
REPLAY_MAX_TOLERANCE = .50


def _cents(price):
    return int(100 * price)


def _replay_ok(stats, *, fp32=False):
    """Check the token distribution and its tail against fixed protocol limits."""
    p95 = stats.get("p95_abs_sampling_replay_logprob_diff")
    peak = stats.get("max_abs_sampling_replay_logprob_diff")
    return (type(p95) in (int, float) and type(peak) in (int, float)
            and 0 <= p95 <= peak <= (REPLAY_FP32_TOLERANCE if fp32 else REPLAY_MAX_TOLERANCE)
            and p95 <= (REPLAY_FP32_TOLERANCE if fp32 else REPLAY_P95_TOLERANCE))


def tariff_line():
    fees = (prices.INSPECT, prices.PROBE, prices.PROBE, prices.PATCH + prices.VERIFY,
            prices.LIFT + prices.VERIFY, prices.REBIND, prices.SUBMIT, prices.ABSTAIN)
    return "P " + " ".join(f"{op}{_cents(fee)}" for op, fee in zip("IOXPLRSA", fees))


def validate_g2a_turn_tokens(prefix_ids, actor_ids):
    n, m = len(prefix_ids), len(actor_ids)
    if n > MAX_PROMPT_TOKENS or not 1 <= m <= MAX_GEN_TOKENS or n + m > MAX_TOTAL_TOKENS:
        raise ValueError(f"{PROTOCOL} token overflow or empty action (prompt={n}, action={m})")


def token_count(text, tokenizer=None):
    """All wire text is ASCII. One token per byte bounds a byte-level tokenizer."""
    if tokenizer is None:
        return len(text.encode())
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:  # minimal CPU codecs
        return len(tokenizer.encode(text))


def tokenizer_provenance(tokenizer):
    """Use the exact G0 canary serialization for a HuggingFace fast tokenizer."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        # Byte counting and minimal CPU codecs cannot certify an HF bank.
        serialized = ("utf8-byte-count" if tokenizer is None else
                      f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}")
    else:
        serialized = backend.to_str()
    template = getattr(tokenizer, "chat_template", None) or ""
    if isinstance(template, dict):
        template = json.dumps(template, sort_keys=True)
    return dict(tokenizer_sha256=sha256(serialized.encode()).hexdigest(),
                chat_template_sha256=sha256(template.encode()).hexdigest(),
                tokenizer_kind="hf" if backend is not None else "fallback")


@dataclass(frozen=True)
class NeuralCommand:
    op: str
    ids: tuple[int, ...] = ()
    index: int | None = None
    query: F | None = None
    program: Expr | None = None
    deliveries: tuple[tuple[str, F], ...] = ()


def _rational(s):
    if not isinstance(s, str) or not re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", s):
        raise ValueError("Expected an exact rational string")
    try:
        return F(s)
    except ZeroDivisionError as exc:
        raise ValueError("Zero denominator") from exc


def _expression(obj, depth=0):
    if depth > _MAX_EXPRESSION_DEPTH:
        raise ValueError("Expression too deep")
    if type(obj) is int or obj == "x":
        return obj
    if isinstance(obj, list) and len(obj) == 3:
        return (obj[0], _expression(obj[1], depth + 1), _expression(obj[2], depth + 1))
    return _rational(obj)


def _literal(pairs):
    result = {}
    for key, value in pairs:
        if not re.fullmatch("n?[0-9]{2}", key):
            raise ValueError(f"Invalid delivery ID {key!r}")
        node = "n" + key[-2:]
        if node in result:
            raise ValueError(f"Duplicate delivery for {node}")
        result[node] = _rational(value)
    return result


def _index(i):
    if type(i) is not int or i < 0:
        raise ValueError("Expected nonnegative integer index")
    return i


def _command(op, args):
    if op == "A" and not args:
        return NeuralCommand(op)
    if op == "S":
        if not args:
            return NeuralCommand(op)
        if len(args) == 1 and isinstance(args[0], dict) and args[0]:
            return NeuralCommand(op, deliveries=tuple(sorted(args[0].items())))
    if op == "O" and len(args) == 2:
        query = _rational(args[1])
        if str(query) != args[1]:
            raise ValueError("Expected canonical probe query")
        return NeuralCommand(op, (_index(args[0]),), query=query)
    if op in ("I", "V") and 1 <= len(args) <= (6 if op == "I" else 8):
        ids = tuple(_index(i) for i in args)
        if op == "I" and len(set(ids)) != len(ids):
            raise ValueError("Duplicate inspection")
        return NeuralCommand(op, ids)
    if args and op in ("E", "P", "L", "R"):
        ids = (_index(args[0]),)
        if op == "E" and len(args) in (1, 2):
            return NeuralCommand(op, ids, query=_rational(args[1]) if len(args) == 2 else None)
        if op == "P" and len(args) == 2:
            return NeuralCommand(op, ids, program=_rational(args[1]))
        if op == "R" and len(args) == 2:
            return NeuralCommand(op, ids, index=_index(args[1]))
        if op == "L" and len(args) in (2, 3):
            program = (affine(_rational(args[1]), _rational(args[2])) if len(args) == 3
                       else _expression(args[1]))
            if _degree(program) > 3:
                raise ValueError("Maximum polynomial degree is three")
            return NeuralCommand(op, ids, program=program)
    raise ValueError(f"Unknown command or invalid arity for {op!r}")


def _check_episode(command, ep):
    nodes = {n.node_id for n in ep.nodes}
    if any(f"n{i:02d}" not in nodes for i in command.ids):
        raise ValueError("Unknown node ID")
    if command.op == "O":
        if len(command.ids) != 1 or command.query is None or command.index is not None:
            raise ValueError("Unknown probe")
        address = f"n{command.ids[0]:02d}", command.query
        matches = [p for p in ep.probes if (p.node_id, p.query) == address]
        if len(matches) != 1:
            raise ValueError("Unknown probe")
        return matches[0]
    if command.deliveries and set(dict(command.deliveries)) != {o.node_id for o in ep.obligations}:
        raise ValueError("Literal submission must contain exactly the complete obligation set")


def parse_command(text: str, ep: PublicEpisode | None = None) -> NeuralCommand:
    if not isinstance(text, str) or _G2aSyntaxMask.advance("", text) != "done":
        raise ValueError(f"Expected one {PROTOCOL} JSON array")
    obj = json.loads(text, object_pairs_hook=_literal)
    if not isinstance(obj, list) or not obj or not isinstance(obj[0], str):
        raise ValueError("Missing command")
    cmd = _command(obj[0], obj[1:])
    if any(i > 99 for i in cmd.ids):
        raise ValueError("ID outside n00..n99")
    if ep is not None:
        _check_episode(cmd, ep)
    return cmd


def compile_command(command: NeuralCommand | str, ep: PublicEpisode, *,
                    released=False) -> tuple[Action, ...]:
    """Pure expansion. A bare submit template is filled only from its own evaluations."""
    cmd = parse_command(command) if isinstance(command, str) else command
    probe = _check_episode(cmd, ep)
    op = cmd.op
    keys = tuple(f"n{i:02d}" for i in cmd.ids)
    if op in ("I", "V"):
        return tuple(Action("inspect_dep" if op == "I" else "read", k) for k in keys)
    if op == "O":
        return (Action("observe", probe_id=probe.probe_id),)
    if op == "E":
        return (Action("evaluate", keys[0], ep.query if cmd.query is None else cmd.query),)
    if op == "P":
        scope = ep.clamp if ep.clamp is not None and not released else ep.query
        return (Action("write", keys[0], mode="local_patch", program_spec=cmd.program, scope=scope),)
    if op == "L":
        return (Action("write", keys[0], mode="schema_lift", program_spec=cmd.program),)
    if op == "R":
        return (Action("rebind", keys[0], clause_idx=cmd.index),)
    if op == "S":
        if cmd.deliveries:
            return (Action("submit", deliveries=dict(cmd.deliveries)),)
        return (*[Action("evaluate", ob.node_id, ep.query) for ob in ep.obligations], Action("submit"))
    if op == "A":
        return (Action("abstain"),)
    raise ValueError(f"Unsupported command {op!r}")


def _support(dep):
    return "|".join("&".join(k[1:] for k in clause) if len(dep.support_clauses) == 1
                    else "(" + "&".join(k[1:] for k in clause) + ")"
                    for clause in dep.support_clauses) or "-"


def _annotate_visible_or_clauses(block: str) -> str:
    """Repeat Q/G membership on both alternatives only when both IDs are visible."""
    visible = {key: tag for tag, body in re.findall(r"\b([QG])\[([,\d]*)\]", block)
               for key in body.split(",") if key}

    def mark(match):
        a, b = match.groups()
        if a not in visible or b not in visible:
            return match[0]
        return f"({a}{visible[a]})|({b}{visible[b]})"

    return re.sub(r"\((\d\d)\)\|\((\d\d)\)", mark, block)


def _program(expr):
    if isinstance(expr, tuple):
        op, a, b = expr
        if op == "+" and isinstance(a, tuple) and a[0] == "*" and a[2] == "x":
            return f"L({_program(a[1])},{_program(b)})"
        return f"({_program(a)}{op}{_program(b)})"
    return str(expr)


def _compact_summary(summary):
    return re.sub(r"Fraction\((-?\d+), (\d+)\)", lambda m: str(F(*map(int, m.groups()))),
                  summary).replace(" ", "").replace("'", "")


def _version(v: Version):
    mode = {"nominal": "N", "schema_lift": "L", "local_patch": "P"}
    history = _compact_summary(v.last_accepted_summary)
    lift = _compact_summary(v.lift_summary) if v.lift_summary != v.last_accepted_summary else ""
    return (f"#{v.version}{mode[v.mode]}a={v.active_clause_idx}"
            f"/{mode[v.last_accepted_mode]}{history}" + (f" L{lift}" if lift else ""))


def _fit(header, records, tokenizer, limit=MAX_MEMORY_TOKENS):
    """Keep a priority-ordered prefix of complete records, including the header."""
    lines = [header, *records]
    full = " ".join(lines)
    if token_count(full, tokenizer) <= limit:
        return full, len(lines) - 1
    if token_count(header, tokenizer) > limit:
        raise ValueError("No space for memory header")
    lo, hi = 1, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if token_count(" ".join(lines[:mid]), tokenizer) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(lines[:lo]), lo - 1


@dataclass(frozen=True)
class _MemoryLine:
    """Keep the typed record with its wire text through both budget checks."""

    text: str
    kind: str
    key: str = ""
    value: object = None


def _rejection_code(reason):
    """Translate executor failures to a fixed public vocabulary."""
    if reason == "Unknown probe":
        return "probe"
    if reason.startswith(("Unknown node", "ID outside")):
        return "node"
    if "budget" in reason:
        return "budget"
    if reason == "Duplicate inspection":
        return "dup"
    if "inspect_dep" in reason or reason == "Rejected evaluate":
        return "eval"
    if reason == "Rejected write":
        return "write"
    if reason == "Rejected rebind":
        return "rebind"
    if "limit" in reason:
        return "limit"
    return "syntax"


def _rejection_marker(text, reason):
    """Echo at most two short public arguments, never the executor message."""
    code = _rejection_code(reason)
    match = re.match(r'\[ *"([IOEVPLRSA])"', text) if isinstance(text, str) else None
    if not match:
        return f"!?:{code}"
    op, args = match[1], ()
    # The mask can already have rejected a duplicate I or out-of-range ID
    # before parsing. Diagnose these without accepting the command.
    if len(text) <= MAX_TOTAL_TOKENS:
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            obj = []
        if isinstance(obj, list):
            args = obj[1:]
    if op in "SA":
        return f"!{op}:{code}"
    ids = args if op in "IV" else args[:1]
    if ids and all(type(i) is int for i in ids):
        if any(not 0 <= i <= 99 for i in ids):
            code = "node"
        elif op == "I" and len(set(ids)) != len(ids):
            code = "dup"
        shown = list(map(str, ids[:2]))
        if (op in "OE" and len(args) == 2 and isinstance(args[1], str)
                and re.fullmatch(r"-?[0-9]+(?:/[0-9]+)?", args[1])):
            shown.append(args[1])
        detail = ",".join(shown)
        if len(detail) <= 7:
            return f"!{op}({detail}):{code}"
    return f"!{op}:{code}"


class _Evidence:
    """Scratch evidence is public and reset for every arm at episode boundaries."""

    def render(self, tokenizer=None, *, limit=MAX_MEMORY_TOKENS):
        return self._fitted(tokenizer, limit)[0]

    def clone(self):
        return copy.deepcopy(self)

    def begin(self, ep):
        self.ep = ep
        self.probes = {p.probe_id: p for p in ep.probes}
        self.inspected = {}
        self.reads = {}
        self.observations = {}
        self.evaluations = {}
        self.writes = {}
        self.rebindings = {}
        self.evidence = []

    def record(self, action, reply):
        verb, k, v = action.verb, action.node_id, reply.value
        if verb == "inspect_dep":
            self.inspected[k] = v
            item = f"I{k[1:]}={_support(v)}"
        elif verb == "observe":
            p = self.probes[action.probe_id]
            k = p.node_id
            self.observations[k, p.query] = v
            item = f"O{k[1:]}@{p.query}={v}"
        elif verb == "evaluate":
            self.evaluations[k, action.query] = v
            item = f"E{k[1:]}@{action.query}={v}"
        elif verb == "read":
            self.reads[k] = v
            item = f"V{k[1:]}{_version(v)}"
        elif verb in ("write", "rebind"):
            if v:
                self.evaluations.clear()
                if verb == "write":
                    self.writes[k] = action
                else:
                    self.rebindings[k] = action.clause_idx
            item = (f"R{k[1:]}={action.clause_idx}" if verb == "rebind" else
                    f"{'P' if action.scope is not None else 'L'}{k[1:]}={_program(action.program_spec)}")
            item += "+" if v else "!"
            if not v and len(item) > 10:
                item = f"!{item[0]}({k[1:]}):{_rejection_code('Rejected ' + verb)}"
        else:
            return
        self.evidence.append(item)
        return k, item


class GraphNeuralMemory(_Evidence, DependencyIndex):
    """Paid dependencies and conventional executable/version cache."""

    header = "M G"

    def __init__(self):
        DependencyIndex.__init__(self)
        self.versions = Counter()
        self.bindings = {}
        self.programs = {}
        self.last_patches = {}
        self.revisions = Counter()

    def persistent_fingerprint(self):
        # begin() recomputes grounding without this episode's contradictions
        # and discards any cached values lacking a grounded proof.
        values = self.values
        if values:
            index = copy.copy(self)
            index.quarantine(set(), self.sensors)
            values = index.values
        return (tuple(sorted(self.ledger.items())), tuple(sorted(self.edges)),
                tuple(sorted(values.items())), self.commissioning_obligation_ids,
                self.demand_changed, tuple(sorted(self.versions.items())),
                tuple(sorted(self.bindings.items())), tuple(sorted(self.revisions.items())),
                tuple(self.programs.items()), tuple(self.last_patches.items()))

    def begin(self, ep):
        _Evidence.begin(self, ep)
        DependencyIndex.begin(self, ep)
        self.sensors = {p.node_id for p in ep.probes if not p.aggregate and p.query == ep.query}
        self.contradictions = set()
        self.quarantine(set(), self.sensors)

    def record(self, action, reply):
        _Evidence.record(self, action, reply)
        DependencyIndex.record(self, action, reply)
        verb, k, v = action.verb, action.node_id, reply.value
        if verb == "inspect_dep":
            self.revisions[k] += 1
        elif verb == "read":
            self.versions[k] = v.version
            self.bindings[k] = v.active_clause_idx
            return
        elif verb == "rebind" and v:
            self.bindings[k] = action.clause_idx
            self.revisions[k] += 1
        elif verb == "write" and v:
            self.versions[k] += 1
            if action.mode == "schema_lift":
                self.programs[k] = action.program_spec
                self.last_patches.pop(k, None)
            else:
                self.last_patches[k] = (action.scope, action.program_spec)
            self.contradictions.discard(k)
            self.values.clear()
        elif verb == "observe":
            p = self.probes[action.probe_id]
            k = p.node_id
            if k not in self.sensors or p.query != self.ep.query:
                return
            n = next(n for n in self.ep.nodes if n.node_id == k)
            if n.scale is None:
                return
            predicted = (execute(self.programs[k], p.query) if k in self.programs
                         else n.scale * p.query + n.offset)
            if v != self.evaluations.get((k, p.query), predicted):
                self.contradictions.add(k)
        else:
            return
        self.quarantine(self.contradictions, self.sensors)

    def _fitted(self, tokenizer, limit):
        records = tuple(self._records())
        while True:
            block, count = _fit(self.header, (r.text for r in records), tokenizer, limit)
            records = records[:count]
            if ")|(" not in block:
                return block, records
            block = _annotate_visible_or_clauses(block)
            if token_count(block, tokenizer) <= limit:
                return block, records
            # Drop a whole trailing record and recompute from the surviving lists.
            records = records[:-1]

    def _program_records(self):
        for k, expr in self.programs.items():
            yield _MemoryLine(f"{k[1:]}#{self.versions[k]} {_program(expr)}",
                              "lift", k, (self.versions[k], expr))
        for k, (q, val) in self.last_patches.items():
            yield _MemoryLine(f"{k[1:]}#{self.versions[k]} P({q},{val})",
                              "patch", k, (self.versions[k], (q, val)))

    def _records(self):
        yield from self._program_records()
        if self.commissioning_obligation_ids is not None:
            yield _MemoryLine(f"changed={int(self.demand_changed)}", "changed", value=self.demand_changed)
        for tag, group in (("Q", self.quarantined), ("G", self.grounded)):
            text = tag + "[" + ",".join(k[1:] for k in sorted(group)) + "]"
            yield _MemoryLine(text, tag, value=frozenset(group))
        # Keep branching clients and current obligations ahead of single-edge records.
        demand = {o.node_id for o in self.ep.obligations}
        simple, inspected = [], []
        for k in sorted(self.ledger, key=lambda n: (-len(self.ledger[n].support_clauses),
                                                    n not in demand, n)):
            dep = self.ledger[k]
            if (k not in self.inspected and self.revisions[k] == 1 and len(dep.support_clauses) == 1
                    and len(dep.support_clauses[0]) == 1):
                simple.append(_MemoryLine(("#1 " if not simple else "") + f"{k[1:]}={_support(dep)}",
                                          "dep", k, (1, dep.support_clauses, None)))
                continue
            active, binding = None, ""
            if len(dep.support_clauses) > 1:
                active = self.bindings.get(k)
                binding = f" a={active if active is not None else '?'}"
            line = _MemoryLine(f"{k[1:]}#{self.revisions[k]}={_support(dep)}{binding}",
                               "dep", k, (self.revisions[k], dep.support_clauses, active))
            if k in self.inspected and not binding:
                # Reacquired support is already in E. Do not evict another
                # necessary edge just to repeat the latest inspection in M.
                inspected.append(line)
            else:
                yield line
        # Share the version prefix across unary records to retain the paid
        # control paths even for a full 19-node commissioning batch.
        yield from simple
        yield from inspected


class HegelNeuralMemory(GraphNeuralMemory):
    """Bind corroboration and exceptional points to a specific installed lift."""

    header = "M H"

    def __init__(self):
        super().__init__()
        self.lift_versions = {}
        self.witnesses = {}
        self.exceptions = {}
        self.current_episode_witnesses = set()

    def begin(self, ep):
        super().begin(ep)
        self.current_episode_witnesses.clear()

    def persistent_fingerprint(self):
        def points(records):
            return tuple((k, tuple(v.items())) for k, v in sorted(records.items()))

        return (*super().persistent_fingerprint(), tuple(sorted(self.lift_versions.items())),
                points(self.witnesses), points(self.exceptions))

    def record(self, action, reply):
        super().record(action, reply)
        if action.verb == "observe":
            p = self.probes[action.probe_id]
            k = p.node_id
            if (p.query != self.ep.query and k in self.programs
                    and execute(self.programs[k], p.query) == reply.value):
                self.witnesses[k][self.ep.t, p.query] = reply.value
                self.current_episode_witnesses.add((k, self.ep.t, p.query))
        elif action.verb == "write" and reply.value:
            k = action.node_id
            if action.mode == "schema_lift":
                self.lift_versions[k] = self.versions[k]
                self.exceptions[k] = {}
                self.witnesses[k] = {
                    (self.ep.t, q): v for (n, q), v in self.observations.items()
                    if n == k and q != self.ep.query and execute(action.program_spec, q) == v
                }
                self.current_episode_witnesses = {
                    point for point in self.current_episode_witnesses if point[0] != k
                }
                self.current_episode_witnesses.update((k, t, q) for t, q in self.witnesses[k])
            elif k in self.programs:
                self.exceptions[k][self.ep.t, action.scope] = action.program_spec

    @staticmethod
    def _scope_text(k, tag, points):
        text = ",".join(f"{q}={v}" for q, v in points)
        return f"{k[1:]} {tag}[{text}]"

    def masked_records(self, fitted, mask_current, mask_history):
        """Filter individual dated points within already fitted W/X groups."""
        for line in fitted:
            tag, k = line.kind, line.key
            if tag not in ("W", "X"):
                yield line.text
                continue
            source = self.witnesses[k] if tag == "W" else self.exceptions[k]
            points = [(q, v) for (t, q), v in source.items()
                      if not (mask_history and t != self.ep.t)
                      and not (mask_current and tag == "W" and
                               (k, t, q) in self.current_episode_witnesses)]
            if points:
                yield self._scope_text(k, tag, points)

    def _program_records(self):
        for k, expr in self.programs.items():
            yield _MemoryLine(f"{k[1:]}#{self.lift_versions[k]} {_program(expr)}",
                              "lift", k, (self.lift_versions[k], expr))
            for tag, records in (("W", self.witnesses[k]), ("X", self.exceptions[k])):
                if records:
                    points = tuple((q, v) for (_, q), v in records.items())
                    yield _MemoryLine(self._scope_text(k, tag, points), tag, k, points)
        for k, (q, v) in self.last_patches.items():
            if (self.ep.t, q) in self.exceptions.get(k, {}) or k not in self.programs:
                yield _MemoryLine(f"{k[1:]}#{self.versions[k]} P({q},{v})",
                                  "patch", k, (self.versions[k], (q, v)))


@dataclass(frozen=True)
class FlatRecord:
    key: str
    kind: str
    version: int
    episode: int
    text: str
    value: object


class StrongFlatBank(_Evidence):
    """One exact-ID/recency retrieval at batch arrival, plus working evidence."""

    def __init__(self, k=16, tokenizer=None):
        if not 1 <= k <= 16:
            raise ValueError("Flat retrieval requires 1..16 records")
        self.k, self.tokenizer = k, tokenizer
        self.bank = {}
        self.recalled = ()

    def persistent_fingerprint(self):
        # Within-episode recency breaks retrieval ties. Write records carry
        # their actual program in the text and only an acceptance bit in value.
        return tuple(sorted((r.key, r.version, r.episode, r.kind, (rank, r.text, r.value))
                            for rank, r in enumerate(self.bank.values())))

    def clone(self):
        return copy.deepcopy(self, {id(self.tokenizer): self.tokenizer})

    def begin(self, ep):
        super().begin(ep)
        keys = {o.node_id for o in ep.obligations} | {p.node_id for p in ep.probes}
        self.recalled = self.retrieve(keys)

    def retrieve(self, keys):
        # Reverse insertion order gives a stable within-episode recency tie-break.
        ranked = sorted(reversed(self.bank.values()), key=lambda r: r.key not in keys)[:self.k]
        _, count = _fit("M F", (r.text for r in ranked), self.tokenizer)
        return tuple(ranked[:count])

    def lookup(self, key):
        return self.inspected.get(key) or next(
            (r.value for r in self.recalled if r.kind == "dep" and r.key == key), None)

    def record(self, action, reply):
        data = super().record(action, reply)
        if data is None or reply.value is False:
            return
        key, item = data
        kind = {"inspect_dep": "dep", "write": "wr", "observe": "obs",
                "evaluate": "eval", "read": "rd", "rebind": "rb"}[action.verb]
        prior = self.bank.pop((kind, key), None)
        version = prior.version + 1 if prior else 1
        text = f"t{self.ep.t} {kind}{item[1:] if kind != 'wr' else item}#{version}"
        self.bank[kind, key] = FlatRecord(key, kind, version, self.ep.t, text, reply.value)

    def _fitted(self, tokenizer, limit):
        block, count = _fit("M F", (r.text for r in self.recalled), tokenizer or self.tokenizer, limit)
        return block, self.recalled[:count]


class R1NeuralMemory(_Evidence):
    """Only diagnostics survive begin(). Neither counter enters the actor view."""

    def __init__(self):
        self.env_reads = self.redundant_writes = 0

    def persistent_fingerprint(self):
        return ()

    def lookup(self, key):
        return self.inspected.get(key)

    def record(self, action, reply):
        super().record(action, reply)
        if action.verb == "read":
            self.env_reads += 1
        if action.mode == "local_patch" and reply.value:
            node = next(n for n in self.ep.nodes if n.node_id == action.node_id)
            if node.scale is not None and node.scale * action.scope + node.offset == action.program_spec:
                self.redundant_writes += 1

    def _fitted(self, tokenizer, limit):
        # All scratch evidence is already present in the mandatory E line.
        return _fit("M R", reversed(self.evidence), tokenizer, limit)[0], ()


def _public_header(ep):
    clamp = "" if ep.clamp is None else f" clamp={ep.clamp}"
    header = f"t={ep.t+1}/{H} x={ep.query} single={int(ep.single_setting)}{clamp}"
    demand = "D " + " ".join(f"{o.node_id[1:]}:{o.weight}" for o in ep.obligations)
    nodes = "N " + "; ".join(f"{n.node_id[1:]}=({n.scale},{n.offset})"
                             for n in ep.nodes if n.scale is not None)
    menu = "Q " + " ".join(f"{p.node_id[1:]}@{p.query}" +
                           (f"*{_cents(p.cost)}" if p.cost != prices.PROBE else "")
                           for p in ep.probes)
    return header, "\n".join((tariff_line(), demand, nodes, menu))


def _visible_receipts(reply):
    # Large summaries remain accessible through explicit V. Preserve only the
    # node, version and mode here when the complete receipt does not fit.
    recent = map(_compact_summary, reply.receipts[-2:])
    return tuple(s if len(s) <= 144 else s.partition("summary=")[0] for s in recent)


def _public_text(session):
    header, menu = getattr(session, "header", None) or _public_header(session.ep)
    header += (f" calls={MAX_PRIMITIVE_CALLS - session.primitive_calls}"
               f" turns={MAX_MODEL_DECISIONS - session.model_decisions}"
               f" scalls={len(session.ep.obligations) + 1}")
    r = session.reply
    budget = (f"B={_cents(r.remaining)} sub={_cents(r.submit_cost)} free={_cents(r.spendable)}"
              f" abst={_cents(prices.ABSTAIN)}")
    evidence = "E " + " ".join(session.memory.evidence)
    receipts = "V " + " ".join(_visible_receipts(r))
    return "\n".join((header, budget, menu, evidence, receipts)) + "\n"


def _rendered(session, memory_override, tokenizer):
    if session.ep is None:
        raise RuntimeError("No open episode")
    memory = session.memory
    if memory_override is not None:
        if session.alternate is None or (memory_override != session.alternate_arm
                                         and memory_override is not session.alternate):
            raise ValueError("Only Hegel/Graph crossover on this public history is supported")
        memory = session.alternate
    tok = getattr(session, "tokenizer", None) if tokenizer is None else tokenizer
    base = _public_text(session)
    block, records = memory._fitted(tok, MAX_MEMORY_TOKENS)
    if token_count(base + block, tok) > MAX_PROMPT_TOKENS:
        # Token merges at the newline boundary can change the exact length.
        limit = min(MAX_MEMORY_TOKENS, MAX_PROMPT_TOKENS - token_count(base, tok))
        while limit > 0:
            block, records = memory._fitted(tok, limit)
            if token_count(base + block, tok) <= MAX_PROMPT_TOKENS:
                break
            limit -= 1
        else:
            raise ValueError(f"Essential public evidence exceeds the {PROTOCOL} prompt budget")
    return base + block, records


def render_prompt(session, *, memory_override=None, tokenizer=None, memory_header_override=None,
                  mask_current_witnesses=False, mask_historical_scope=False) -> str:
    """Apply attribution controls after both normal token-budget checks."""
    prompt, records = _rendered(session, memory_override, tokenizer)
    if memory_header_override is None and not (mask_current_witnesses or mask_historical_scope):
        return prompt
    public, block = prompt.rsplit("\n", 1)
    memory = session.memory if memory_override is None else session.alternate
    if memory_header_override is not None:
        if not re.fullmatch(r"M [A-Z]", memory_header_override):
            raise ValueError("Expected a single memory header")
        block = memory_header_override + block[3:]
    if isinstance(memory, GraphNeuralMemory):
        # Start from the unannotated fitted records, without backfilling masked space.
        lines = (r.text for r in records)
        if isinstance(memory, HegelNeuralMemory) and (mask_current_witnesses or mask_historical_scope):
            lines = memory.masked_records(records, mask_current_witnesses, mask_historical_scope)
        block = _annotate_visible_or_clauses(" ".join((block[:3], *lines)))
    result = public + "\n" + block
    tok = getattr(session, "tokenizer", None) if tokenizer is None else tokenizer
    if token_count(block, tok) > MAX_MEMORY_TOKENS or token_count(result, tok) > MAX_PROMPT_TOKENS:
        raise ValueError("Attribution control exceeds token limit")
    return result


@dataclass(frozen=True)
class _Support:
    # I exposes clauses only. Reverse edges and internal coefficients are private.
    support_clauses: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class _VisibleMemory:
    prompt_text: str
    receipts: tuple[str, ...]
    dependencies: Mapping[str, _Support]
    revisions: Mapping[str, int]
    bindings: Mapping[str, int]
    programs: Mapping[str, Expr]
    last_patches: Mapping[str, tuple[F, F]]
    versions: Mapping[str, int]
    witnesses: Mapping[str, tuple[tuple[F, F], ...]]
    exceptions: Mapping[str, tuple[tuple[F, F], ...]]
    grounded: frozenset[str]
    quarantined: frozenset[str]
    demand_changed: bool | None
    recalled: tuple[FlatRecord, ...]
    reads: Mapping[str, Version]
    observations: Mapping[tuple[str, F], F]
    evaluations: Mapping[tuple[str, F], F]
    writes: Mapping[str, Action]
    rebindings: Mapping[str, int]

    def lookup(self, key):
        return self.dependencies.get(key)


def visible_memory(session, *, memory_override=None, tokenizer=None) -> _VisibleMemory:
    """Freeze the exact fitted M records plus mandatory public E and V evidence."""
    prompt, records = _rendered(session, memory_override, tokenizer)
    deps, revisions, bindings, programs, patches, versions = {}, {}, {}, {}, {}, {}
    witnesses, exceptions, recalled = {}, {}, []
    grounded = quarantined = frozenset()
    changed = None
    for r in records:
        k, value = r.key, r.value
        if isinstance(r, FlatRecord):
            if r.kind == "dep":
                deps[k] = _Support(value.support_clauses)
                r = replace(r, value=deps[k])
            recalled.append(r)
        elif r.kind == "dep":
            revisions[k], clauses, active = value
            deps[k] = _Support(clauses)
            if active is not None:
                bindings[k] = active
        elif r.kind == "lift":
            versions[k], programs[k] = value
        elif r.kind == "patch":
            versions[k], patches[k] = value
        elif r.kind == "W":
            witnesses[k] = value
        elif r.kind == "X":
            exceptions[k] = value
        elif r.kind == "G":
            grounded = value
        elif r.kind == "Q":
            quarantined = value
        elif r.kind == "changed":
            changed = value

    # Crossover replaces M alone. E always belongs to the native public history.
    m = session.memory
    deps.update((k, _Support(v.support_clauses)) for k, v in m.inspected.items())
    return _VisibleMemory(
        prompt_text=prompt, receipts=_visible_receipts(session.reply),
        dependencies=MappingProxyType(deps), revisions=MappingProxyType(revisions),
        bindings=MappingProxyType(bindings), programs=MappingProxyType(programs),
        last_patches=MappingProxyType(patches), versions=MappingProxyType(versions),
        witnesses=MappingProxyType(witnesses), exceptions=MappingProxyType(exceptions),
        grounded=grounded, quarantined=quarantined, demand_changed=changed, recalled=tuple(recalled),
        reads=MappingProxyType(m.reads.copy()), observations=MappingProxyType(m.observations.copy()),
        evaluations=MappingProxyType(m.evaluations.copy()), writes=MappingProxyType(m.writes.copy()),
        rebindings=MappingProxyType(m.rebindings.copy()))


@dataclass(frozen=True)
class CommandResult:
    syntax_valid: bool
    exec_valid: bool
    truncated: bool = False
    error: str = ""


_MEMORY = dict(zip(NEURAL_ARMS, (HegelNeuralMemory, GraphNeuralMemory, StrongFlatBank,
                                R1NeuralMemory)))
_CROSSOVER = {"hegel_o2o": "graph_cache", "graph_cache": "hegel_o2o"}


class G2aNeuralSession:
    """One persistent world. Only the host owns the environment and score journal."""

    def __init__(self, world: PersistentWorldSpec, arm: str, tokenizer=None):
        if world.split not in (Split.TRAIN, Split.DEV):
            raise SplitCustodyError("Neural sessions are restricted to TRAIN and DEV")
        if arm not in NEURAL_ARMS:
            raise ValueError(f"Unknown neural arm {arm!r}")
        self.arm, self.tokenizer = arm, tokenizer
        self.env = NeutralPersistentEnv(world)
        self.memory = StrongFlatBank(tokenizer=tokenizer) if arm == "flat_rl" else _MEMORY[arm]()
        self.alternate_arm = _CROSSOVER.get(arm)
        self.alternate = _MEMORY[self.alternate_arm]() if self.alternate_arm else None
        self.ep = self.reply = None
        self.probes = ()
        self.journal: list[tuple[Action, Reply]] = []
        self.results: list[CommandResult] = []
        self.truncations = self.illegal_actions = self.repeat_stops = 0
        self.truncated = False
        self.had_rejection = False

    @property
    def world_scores(self):
        return tuple(self.env.scores)

    def persistent_fingerprint(self):
        """Host-only snapshot of durable programs, bindings, receipts and arm memory."""
        env = self.env
        state = (tuple(sorted(env._lifts.items())), tuple(sorted(env._active_clause_idx.items())),
                 tuple(sorted(env._history.items())), env._receipts)
        return state, self.memory.persistent_fingerprint()

    def clone(self):
        # In particular, copy the environment's episode iterator, memos, patches,
        # history and score list. The read-only codec is the only shared service.
        memo = {id(self.tokenizer): self.tokenizer, id(self.memory): self.memory.clone()}
        if self.alternate is not None:
            memo[id(self.alternate)] = self.alternate.clone()
        return copy.deepcopy(self, memo)

    def open_episode(self):
        if self.ep is not None:
            raise RuntimeError("Episode already open")
        start = Action("start")
        self.reply = self.env.step(start)
        self.journal.append((start, self.reply))
        self.ep = self.reply.episode
        self.header = _public_header(self.ep)
        self.probes = self.ep.probes
        self.memory.begin(self.ep)
        if self.alternate is not None:
            self.alternate.begin(self.ep)
        self.primitive_calls = 1  # include the host's start call
        self.model_decisions = self.consecutive_repeats = 0
        self.last_command = None
        self.truncated = False
        self.had_rejection = False
        return self.ep

    def _step(self, action):
        # A failed environment call consumes a slot even when it returns no reply.
        self.primitive_calls += 1
        self.reply = self.env.step(action)
        self.journal.append((action, self.reply))
        self.memory.record(action, self.reply)
        if self.alternate is not None:
            self.alternate.record(action, self.reply)
        self.ep = self.reply.episode
        return self.reply.value

    def _finish_turn(self, syntax, valid, error="", *, text="", truncate=False):
        if not valid:
            self.illegal_actions += 1
            self.had_rejection = True
            # False write/rebind replies already left a compact "!" in record().
            if self.ep is not None and error not in ("Rejected write", "Rejected rebind"):
                marker = _rejection_marker(text, error)
                self.memory.evidence.append(marker)
                if self.alternate is not None:
                    self.alternate.evidence.append(marker)
        if self.ep is not None:
            # Preserve all current evidence. A pathological synthetic execution
            # can yield hundreds of digits even from a short legal command.
            base = _public_text(self)
            if len(base) + 3 > MAX_PROMPT_TOKENS:
                try:
                    render_prompt(self)
                except ValueError:
                    truncate, error = True, "Essential evidence exceeds prompt limit"
        if self.ep is not None and (truncate or self.model_decisions >= MAX_MODEL_DECISIONS):
            self.truncations += 1
            self.truncated = True
            self._step(Action("abstain"))
        result = CommandResult(syntax, valid, self.truncated, error)
        self.results.append(result)
        return result

    def _check_budget(self, actions):
        cost = F()
        for a in actions:
            if a.verb == "observe":
                cost += next(p.cost for p in self.probes if p.probe_id == a.probe_id)
            elif a.verb == "evaluate" and a.query != self.ep.query:
                cost += prices.PROBE
            elif a.verb == "write":
                cost += prices.VERIFY + (prices.LIFT if a.mode == "schema_lift" else prices.PATCH)
            elif a.verb == "inspect_dep":
                cost += prices.INSPECT
            elif a.verb == "rebind":
                cost += prices.REBIND
        # Preserve a legal terminal call even for an invalid or truncated rollout.
        reserve = prices.SUBMIT if actions[-1].verb == "submit" else prices.ABSTAIN
        if cost + reserve > self.reply.remaining:
            raise ValueError("Insufficient budget including terminal reserve")

    def apply_command(self, text: str) -> CommandResult:
        if self.ep is None:
            raise RuntimeError("No open episode")
        self.model_decisions += 1
        try:
            cmd = parse_command(text)
        except (TypeError, ValueError, RecursionError) as exc:
            cmd = None
            parse_error = str(exc)
        # Count every attempt, including failures before execution. Parsed
        # commands share an identity even when padding exceeds the token limit.
        key = cmd if cmd is not None else (
            "malformed", text.strip() if isinstance(text, str) else None)
        self.consecutive_repeats = self.consecutive_repeats + 1 if key == self.last_command else 1
        self.last_command = key
        if self.consecutive_repeats > MAX_CONSECUTIVE_REPEATS:
            self.repeat_stops += 1
            return self._finish_turn(cmd is not None, False, "Repeated command limit",
                                     text=text, truncate=True)
        if cmd is None:
            return self._finish_turn(False, False, parse_error, text=text)
        try:
            if token_count(text, self.tokenizer) > MAX_GEN_TOKENS:
                raise ValueError("Action exceeds generation limit")
        except (TypeError, ValueError, RecursionError) as exc:
            return self._finish_turn(False, False, str(exc), text=text)
        try:
            released = self.ep.clamp is not None and any(
                q != self.ep.clamp for _, q in self.memory.observations)
            actions = compile_command(cmd, self.ep, released=released)
            terminal = cmd.op in ("S", "A")
            if self.primitive_calls + len(actions) + int(not terminal) > MAX_PRIMITIVE_CALLS:
                return self._finish_turn(True, False, "Primitive call limit", text=text, truncate=True)
            self._check_budget(actions)
            answers = {}
            for action in actions:
                if action.verb == "submit" and action.deliveries is None:
                    action = Action("submit", deliveries=answers)
                value = self._step(action)
                if action.verb == "evaluate":
                    answers[action.node_id] = value
                if value is False:
                    return self._finish_turn(True, False, f"Rejected {action.verb}", text=text)
        except (KeyError, ValueError) as exc:
            return self._finish_turn(True, False, str(exc), text=text)
        return self._finish_turn(True, True)

    def run_episode(self, decision_fn):
        if self.ep is None:
            self.open_episode()
        while self.ep is not None:
            self.apply_command(decision_fn(self))
        return self.world_scores[-1]


@dataclass(frozen=True, slots=True)
class _WireState:
    phase: str
    op: str = ""
    token: str = ""
    ids: tuple[str, ...] = ()
    # Bounded stack of (operator, degree of completed left child).
    stack: tuple[tuple[str, int | None], ...] = ()
    digits: int = 0


_WIRE_SPACE = frozenset((
    "quote", "after_op", "node", "after_node", "index", "expr", "op_quote",
    "operand", "end_expr", "affine_tail", "scalar", "object", "key", "colon",
    "entry_end", "end",
))
_WIRE_CHARS = frozenset(' 0123456789IOEVPLRSAxn"+-*/[]{}:,')


def _possible_denominator(n, d, remaining):
    """Keep only prefixes with a reduced, non-integer completion."""
    if d > 1 and gcd(n, d) == 1:
        return True
    return remaining > 0 and any(_possible_denominator(n, 10 * d + i, remaining - 1)
                                 for i in range(10))


@lru_cache(maxsize=32768)
def _wire_char(state, c):
    """One ASCII transition. No prefix rescans, even inside a nested expression."""
    if state == "":
        return _WireState("quote") if c == "[" else None
    if state is None or state == "done":
        return None
    phase, op, word, ids, stack = state.phase, state.op, state.token, state.ids, state.stack
    digit = "0" <= c <= "9"
    if digit and state.digits == _MAX_DIGITS:
        return None
    if c == " " and phase in _WIRE_SPACE:
        return state

    def go(phase, token="", *, ids=ids, stack=stack, digits=0):
        return _WireState(phase, op, token, ids, stack, digits)

    def finish(degree, *, quoted=False, zero=False):
        if not stack:
            return go("affine_tail" if quoted else "end")
        operator, left = stack[-1]
        if left is None:
            return go("operand", stack=stack[:-1] + ((operator, degree),))
        if operator == "/" and (degree or zero):
            return None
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
        if c == "," and op != "A":
            return go("object" if op == "S" else "node")
    if phase in ("node", "node_digits"):
        if digit:
            key = word + c
            if len(key) <= 2 and word != "0" and not (
                    op == "I" and key in ids and (len(key) == 2 or key == "0")):
                return go("node_digits", key)
        elif word and (op != "I" or word not in ids):
            return _wire_char(go("after_node", ids=ids + (word,)), c)
    if phase == "after_node":
        if c == "]" and op in "IVE":
            return "done"
        if c == ",":
            if op in "IV":
                return go("node") if len(ids) < (6 if op == "I" else 8) else None
            return go({"R": "index", "L": "expr"}.get(op, "scalar"))
    if phase == "index" and digit:
        return go("end") if c == "0" else go("index_digits", digits=1)
    if phase == "index_digits":
        return go(phase, digits=state.digits + 1) if digit else _wire_char(go("end"), c)
    if phase == "object" and c == "{":
        return go("key")
    if phase == "key" and c == '"':
        return go("key_start")
    if phase == "key_start" and c == "n":
        return go("key_digits")
    if phase in ("key_start", "key_digits") and digit:
        key = word + c
        if len(key) == 1:
            if sum(k.startswith(key) for k in ids) == 10:
                return None
            return go("key_digits", key)
        if key not in ids:
            return go("key_end", ids=ids + (key,))
    if phase == "key_end" and c == '"':
        return go("colon")
    if phase == "colon" and c == ":":
        return go("scalar")
    if phase == "entry_end":
        if c == "}":
            return go("end")
        if c == "," and len(ids) < 100:
            return go("key")
    if phase == "affine_tail" and c == ",":
        return _WireState("scalar", "intercept")
    if phase == "scalar" and op == "O" and c == '"':
        return go("probe_query")
    if phase == "probe_query":
        # A probe has exactly one wire spelling. Track both components here
        # so reducible fractions and integer aliases cannot close the query.
        numerator, slash, denominator = word.partition("/")
        if not slash:
            if c == "-" and not word:
                return go(phase, c)
            if digit and word != "0" and word + c != "-0":
                return go(phase, word + c, digits=state.digits + 1)
            if c == "/" and state.digits and word != "0":
                return go(phase, word + c)
            if c == '"' and state.digits:
                return go("end")
        elif digit and (denominator or c != "0"):
            d = int(denominator + c)
            if not _possible_denominator(int(numerator), d, _MAX_DIGITS - state.digits - 1):
                return None
            return go(phase, word + c, digits=state.digits + 1)
        elif c == '"' and denominator and int(denominator) > 1:
            if gcd(int(numerator), int(denominator)) == 1:
                return go("end")
        return None
    if phase in ("scalar", "expr") and c == '"':
        return go("leaf" if phase == "expr" else "fraction")
    scalar_only = stack and stack[-1][0] == "/" and stack[-1][1] is not None
    if phase == "leaf" and c == "x" and not scalar_only:
        # Reject a fourth power as soon as the variable would force it.
        # Waiting until an outer bracket would leave a prefix with no exit.
        if sum(left or 0 for operator, left in stack if operator == "*") >= 3:
            return None
        return go("x_end")
    if phase == "x_end" and c == '"':
        return finish(1)
    # Count each component independently, retaining only the numerator's zero flag.
    # Reserve the final digit for a nonzero value where zero cannot close the literal.
    if phase in ("leaf", "fraction") and c == "-":
        return go("numerator_start")
    if phase in ("leaf", "fraction", "numerator_start", "numerator") and digit:
        zero = c == "0" and word != "1"
        if scalar_only and zero and state.digits + 1 == _MAX_DIGITS:
            return None
        return go("numerator", "0" if zero else "1", digits=state.digits + 1)
    if phase == "numerator" and c == "/" and not (scalar_only and word == "0"):
        return go("denominator_start", word)
    if phase in ("denominator_start", "denominator") and digit:
        zero = c == "0" and phase == "denominator_start"
        if zero and state.digits + 1 == _MAX_DIGITS:
            return None
        return go("denominator_start" if zero else "denominator", word, digits=state.digits + 1)
    if phase in ("numerator", "denominator") and c == '"':
        if op == "S":
            return go("entry_end")
        if op == "L":
            return finish(0, quoted=True, zero=word == "0")
        return go("end")
    if phase == "expr":
        if c == "[" and len(stack) < _MAX_EXPRESSION_DEPTH and not scalar_only:
            return go("op_quote")
        if c == "-":
            return go("integer_start")
    if phase in ("expr", "integer_start") and digit:
        if scalar_only and c == "0":
            return None
        return go("integer", "0" if c == "0" else "1", digits=1)
    if phase == "integer":
        if digit:
            return go(phase, word, digits=state.digits + 1) if word != "0" else None
        return _wire_char(finish(0, zero=word == "0"), c)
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
    if phase in ("end", "affine_tail") and c == "]":
        return "done"
    return None


class _G2aSyntaxMask:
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
        self._allowed = lru_cache(maxsize=4096)(self._walk)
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

    def _walk(self, state):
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
                following = _wire_char(current, c)
                if following is not None:
                    todo.append((following, child))
        return tuple(sorted(allowed))

    @staticmethod
    def _tensor_mask(size, allowed, device):
        import torch

        mask = torch.zeros(size, dtype=torch.bool, device=device)
        if allowed:
            mask[list(allowed)] = True
        return mask

    def step_mask(self, vocab_size, state, step, *, device=None):
        """Boolean keep mask. Padding outside the tokenizer is always blocked."""
        allowed = tuple(i for i in self._allowed(state) if 0 <= i < vocab_size)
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
