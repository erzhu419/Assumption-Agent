"""Immutable host records and the public, typed action language.

Each action is a paired verb tag containing one JSON object. Record boundaries
are parsed by a JSON decoder, so a closing tag inside a string is harmless.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from fractions import Fraction
from typing import Any


class NodeStatus(str, Enum):
    CERT = "CERT"
    REFUTED = "REFUTED"
    SUSPECT = "SUSPECT"
    LIMIT_CASE = "LIMIT_CASE"
    PROVISIONAL = "PROVISIONAL"


class EvidenceKind(str, Enum):
    PROVED = "PROVED"
    DISPROVED = "DISPROVED"
    BOUNDED_PASS = "BOUNDED_PASS"
    FINITE_WITNESS = "FINITE_WITNESS"
    TIMEOUT = "TIMEOUT"
    UNKNOWN = "UNKNOWN"


class EpisodeState(str, Enum):
    ACTIVE = "ACTIVE"
    SEALED_COMMITTED = "SEALED_COMMITTED"
    SEALED_ABSTAINED = "SEALED_ABSTAINED"


class ActionVerb(str, Enum):
    ROUTE_TREE = "route_tree"
    ASSUME = "assume"
    PROBE = "probe"
    REFUTE = "refute"
    INVALIDATE_BLANKET = "invalidate_blanket"
    AUFHEBUNG_LIFT = "aufhebung_lift"
    COMMIT = "commit"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class FrozenMap(Mapping):
    """Small, copy-safe immutable mapping for nested records."""

    _pairs: tuple = ()

    def __init__(self, values: Mapping | None = None):
        pairs = () if values is None else tuple((freeze(k), freeze(v)) for k, v in values.items())
        object.__setattr__(self, "_pairs", pairs)

    def __getitem__(self, key):
        for k, value in self._pairs:
            if k == key:
                return value
        raise KeyError(key)

    def __len__(self) -> int:
        return len(self._pairs)

    def __iter__(self) -> Iterator:
        return (k for k, _ in self._pairs)

    __eq__ = Mapping.__eq__

    def __hash__(self):
        return hash(frozenset(self._pairs))


def _check_record_child(child: Any) -> None:
    if isinstance(child, (tuple, frozenset)):
        for member in child:
            _check_record_child(member)
    elif isinstance(child, (list, set)) or (
        isinstance(child, Mapping) and not isinstance(child, FrozenMap)
    ):
        raise TypeError("Mutable record field")
    else:
        freeze(child)


def freeze(value: Any) -> Any:
    if isinstance(value, FrozenMap):
        return value
    if isinstance(value, Mapping):
        return FrozenMap(value)
    if isinstance(value, (tuple, list)):
        return tuple(freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(freeze(v) for v in value)
    if value is None or isinstance(value, (int, str, bytes, Fraction, float, Enum)):
        return value
    if not isinstance(value, type) and is_dataclass(value) and value.__dataclass_params__.frozen:
        for item in fields(value):
            _check_record_child(getattr(value, item.name))
        return value
    raise TypeError(f"Unsupported payload type {type(value).__name__}")


def exact(value: int | Fraction) -> Fraction:
    if type(value) not in (int, Fraction):
        raise TypeError("Use an integer or Fraction for exact quantities")
    return Fraction(value)


def _name(value: str) -> None:
    if not isinstance(value, str) or not value or len(value) > 128 or not value.isprintable() or value.strip() != value:
        raise ValueError("Expected a nonempty printable identifier")


def record_identity(value):
    """Type-preserving canonical form for immutable certificate payloads."""
    if isinstance(value, Mapping):
        pairs = [(record_identity(k), record_identity(v)) for k, v in value.items()]
        return "map", sorted(pairs, key=json.dumps)
    if isinstance(value, frozenset):
        return "set", sorted(map(record_identity, value), key=json.dumps)
    if isinstance(value, tuple):
        return "tuple", tuple(map(record_identity, value))
    if is_dataclass(value):
        return type(value).__qualname__, [(f.name, record_identity(getattr(value, f.name)))
                                         for f in fields(value)]
    return type(value).__qualname__, repr(value)


@dataclass(frozen=True)
class EpistemicNode:
    node_id: str
    version: int = 1
    schema_id: str = "base"
    claim: str = ""
    scope_guard_id: str | None = None
    artifact: Any = None
    status: NodeStatus = NodeStatus.CERT
    evidence_kind: EvidenceKind = EvidenceKind.PROVED
    support_clauses: tuple[tuple[str, ...], ...] = ()
    parent_id: str | None = None
    namespace_tags: tuple[str, ...] = ()
    provenance: Any = ()

    def __post_init__(self):
        _name(self.node_id)
        _name(self.schema_id)
        if type(self.version) is not int or not 1 <= self.version <= 999999 or not isinstance(self.claim, str):
            raise ValueError("Invalid node version or claim")
        if not isinstance(self.status, NodeStatus) or not isinstance(self.evidence_kind, EvidenceKind):
            raise TypeError("Invalid verdict")
        for key in (self.parent_id, self.scope_guard_id):
            if key is not None:
                _name(key)
        if (not isinstance(self.support_clauses, (list, tuple))
                or not all(isinstance(c, (list, tuple)) for c in self.support_clauses)
                or not isinstance(self.namespace_tags, (list, tuple))):
            raise TypeError("Use sequences of clauses and namespace identifiers")
        clauses = tuple(tuple(c) for c in self.support_clauses)
        for clause in clauses:
            if not clause:
                raise ValueError("A node proof needs a premise")
            for key in clause:
                _name(key)
        tags = tuple(self.namespace_tags)
        for tag in tags:
            _name(tag)
        object.__setattr__(self, "support_clauses", clauses)
        object.__setattr__(self, "namespace_tags", tags)
        object.__setattr__(self, "artifact", freeze(self.artifact))
        object.__setattr__(self, "provenance", freeze(self.provenance))

    @property
    def artifact_digest(self) -> str:
        encoded = json.dumps(record_identity(self.artifact), separators=(",", ":"))
        return hashlib.sha256(encoded.encode()).hexdigest()

    @property
    def binding(self) -> tuple[str, int, str]:
        return self.node_id, self.version, self.artifact_digest


@dataclass(frozen=True)
class ObservationEntry:
    entry_id: int
    step: int
    kind: str
    target_id: str | None
    outcome: Any
    cost_key: str | None = None
    cost_amount: Fraction = Fraction(0)
    verified: bool = False
    payload: Any = None
    version: int | None = None
    artifact_digest: str | None = None
    evidence_kind: EvidenceKind | None = None
    backend: str | None = None

    @property
    def binding(self):
        return self.target_id, self.version, self.artifact_digest

    def __post_init__(self):
        cost = exact(self.cost_amount)
        if any(type(i) is not int or i < 0 for i in (self.step, self.entry_id)):
            raise ValueError("Invalid ledger position")
        _name(self.kind)
        if self.target_id is not None:
            _name(self.target_id)
        if self.cost_key is not None:
            _name(self.cost_key)
        if cost < 0 or (cost and not self.cost_key) or type(self.verified) is not bool:
            raise ValueError("Invalid receipt")
        if self.evidence_kind is not None and not isinstance(self.evidence_kind, EvidenceKind):
            raise ValueError("Invalid evidence kind")
        if self.version is not None or self.artifact_digest is not None or self.evidence_kind is not None:
            if (not self.target_id or type(self.version) is not int or not 1 <= self.version <= 999999
                    or not re.fullmatch("[0-9a-f]{64}", self.artifact_digest or "")):
                raise ValueError("Missing certificate binding")
        object.__setattr__(self, "cost_amount", cost)
        object.__setattr__(self, "outcome", freeze(self.outcome))
        object.__setattr__(self, "payload", freeze(self.payload))


@dataclass(frozen=True)
class Obligation:
    obligation_id: str
    weight: Fraction
    domain: str
    query: Any
    legacy_scope_member: bool = False
    untouched_sentinel: bool = False
    metadata: Mapping = field(default_factory=FrozenMap)

    def __post_init__(self):
        _name(self.obligation_id)
        _name(self.domain)
        if type(self.legacy_scope_member) is not bool or type(self.untouched_sentinel) is not bool:
            raise TypeError("Invalid obligation flags")
        if exact(self.weight) < 0:
            raise ValueError("Negative obligation weight")
        object.__setattr__(self, "weight", exact(self.weight))
        object.__setattr__(self, "query", freeze(self.query))
        object.__setattr__(self, "metadata", FrozenMap(self.metadata))


def _tariff_key(key: str) -> None:
    if not isinstance(key, str) or not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", key):
        raise ValueError("Invalid tariff key")


@dataclass(frozen=True)
class TariffTable:
    probe: Fraction = Fraction(1, 10)
    tree_miss: Fraction = Fraction(1, 100)
    verify: Fraction = Fraction(1, 20)
    rebuild: Fraction = Fraction(1)
    schema_lift: Fraction = Fraction(1, 2)
    abstain: Fraction = Fraction(1, 10)
    overrides: Mapping[str, Fraction] = field(default_factory=FrozenMap)

    def __post_init__(self):
        prices = {f.name: exact(getattr(self, f.name)) for f in fields(self) if f.name != "overrides"}
        overrides = {key: exact(v) for key, v in self.overrides.items()}
        for key in overrides:
            _name(key)
            _tariff_key(key)
            if key in prices:
                raise ValueError("Use the base tariff field for an unqualified price")
        if min((*prices.values(), *overrides.values())) < 0:
            raise ValueError("Negative tariff")
        for key, value in prices.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, "overrides", FrozenMap(overrides))

    def resolve(self, key: str, domain: str = "") -> tuple[str, Fraction]:
        """Resolve the billed key once so a journal can be repriced exactly."""
        _tariff_key(key)
        if domain:
            _tariff_key(domain)
        base = key.partition(".")[0]
        candidates = (f"{domain}.{key}", key, f"{domain}.{base}") if domain else (key,)
        for candidate in candidates:
            if candidate in self.overrides:
                return candidate, self.overrides[candidate]
        if base in {"probe", "tree_miss", "verify", "rebuild", "schema_lift", "abstain"}:
            return base, getattr(self, base)
        raise KeyError(key)

    def price(self, key: str, domain: str = "") -> Fraction:
        return self.resolve(key, domain)[1]

    def digest(self) -> str:
        schedule = {f.name: str(getattr(self, f.name)) for f in fields(self) if f.name != "overrides"}
        schedule.update({k: str(v) for k, v in self.overrides.items()})
        return hashlib.sha256(json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _json(value):
    """Reserve a tagged pair for exact non-integer measurements."""
    if type(value) is Fraction:
        return {"$fraction": [value.numerator, value.denominator]}
    if isinstance(value, Mapping):
        if not all(type(k) is str and k != "$fraction" for k in value):
            raise ValueError("Invalid or reserved wire key")
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if value is None or type(value) in (int, bool, str):
        return value
    raise ValueError("Unsupported wire value")


def _wire_value(value):
    _json(value)
    return freeze(value)


@dataclass(frozen=True)
class ProbeQuery:
    name: str
    arguments: Mapping = field(default_factory=FrozenMap)

    def __post_init__(self):
        _name(self.name)
        if not isinstance(self.arguments, Mapping):
            raise ValueError("Probe arguments must be an object")
        object.__setattr__(self, "arguments", _wire_value(self.arguments))


@dataclass(frozen=True)
class TaskDelivery:
    obligation_id: str
    value: Any

    def __post_init__(self):
        _name(self.obligation_id)
        if self.value is None:
            raise ValueError("A delivery needs an answer")
        object.__setattr__(self, "value", _wire_value(self.value))


@dataclass(frozen=True)
class CommitVector:
    """A single terminal submission of (public target handle, delivery) pairs."""

    entries: tuple[tuple[str, TaskDelivery], ...]

    def __post_init__(self):
        entries = tuple((handle, answer) for handle, answer in self.entries)
        for handle, answer in entries:
            _name(handle)
            if not isinstance(answer, TaskDelivery):
                raise ValueError("Expected a task delivery")
        if not entries or len({d.obligation_id for _, d in entries}) != len(entries):
            raise ValueError("Empty or duplicate terminal decisions")
        object.__setattr__(self, "entries", entries)


@dataclass(frozen=True)
class LiftCandidate:
    mode: str
    artifact: Any

    def __post_init__(self):
        from .schema_lift import SchemaAST

        if self.mode == "schema_lift":
            if not isinstance(self.artifact, SchemaAST):
                raise ValueError("A schema lift requires a validated AST")
        elif self.mode == "patch" and isinstance(self.artifact, SchemaAST):
            return
        elif (self.mode == "patch" and isinstance(self.artifact, Mapping)
              and set(self.artifact) == {"root", "old_fields"}):
            object.__setattr__(self, "artifact", SchemaAST.from_dict(self.artifact))
        elif self.mode in ("patch", "specialize") and self.artifact is not None:
            object.__setattr__(self, "artifact", _wire_value(self.artifact))
        else:
            raise ValueError("Invalid lift mode or candidate")


@dataclass(frozen=True)
class WireAction:
    verb: ActionVerb
    target_id: str | None = None
    payload: ProbeQuery | TaskDelivery | CommitVector | LiftCandidate | Mapping | str | None = None

    def __post_init__(self):
        v = self.verb
        if not isinstance(v, ActionVerb):
            raise ValueError("Unknown verb")
        if v in (ActionVerb.PROBE, ActionVerb.ABSTAIN) or (
            v is ActionVerb.COMMIT and isinstance(self.payload, CommitVector)
        ):
            if self.target_id is not None:
                raise ValueError("Unexpected target")
        else:
            _name(self.target_id)
        expected = {
            ActionVerb.PROBE: ProbeQuery, ActionVerb.COMMIT: (TaskDelivery, CommitVector),
            ActionVerb.AUFHEBUNG_LIFT: LiftCandidate, ActionVerb.ASSUME: str,
            ActionVerb.REFUTE: Mapping,
        }.get(v, type(None))
        if not isinstance(self.payload, expected):
            raise ValueError("Wrong payload for verb")
        if v == ActionVerb.REFUTE:
            object.__setattr__(self, "payload", _wire_value(self.payload))
        if v == ActionVerb.ASSUME and not self.payload.strip():
            raise ValueError("Empty assumption")


def _body(action: WireAction) -> dict:
    body = {} if action.target_id is None else {"target_id": action.target_id}
    payload = action.payload
    if isinstance(payload, ProbeQuery):
        body["query"] = {"name": payload.name, "arguments": _json(payload.arguments)}
    elif isinstance(payload, TaskDelivery):
        body["delivery"] = {"obligation_id": payload.obligation_id, "value": _json(payload.value)}
    elif isinstance(payload, CommitVector):
        body["deliveries"] = [
            {"target_id": handle, "obligation_id": d.obligation_id, "value": _json(d.value)}
            for handle, d in payload.entries
        ]
    elif isinstance(payload, LiftCandidate):
        from .schema_lift import SchemaAST

        body["mode"] = payload.mode
        body["artifact"] = (payload.artifact.to_dict() if isinstance(payload.artifact, SchemaAST)
                            else _json(payload.artifact))
    elif payload is not None:
        body["claim" if action.verb == ActionVerb.ASSUME else "witness"] = _json(payload)
    return body


def format_wire_action(action: WireAction, *, compact: bool = False, short_schema: bool = False) -> str:
    tag = action.verb.value
    obj = _body(action)
    if compact and isinstance(action.payload, LiftCandidate) and action.payload.mode == "schema_lift":
        obj["artifact"] = action.payload.artifact.to_compact(short_ops=short_schema)
    body = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return f"<{tag}>{body}</{tag}>"


def _parse(verb: ActionVerb, body: dict, *, allow_short_schema: bool = False) -> WireAction:
    if type(body) is not dict:
        raise ValueError("Expected a JSON object")
    payload = None
    if verb == ActionVerb.PROBE:
        payload = ProbeQuery(**body["query"])
    elif verb == ActionVerb.COMMIT:
        if "deliveries" in body:
            rows = body["deliveries"]
            if type(rows) is not list or any(
                type(row) is not dict or set(row) != {"target_id", "obligation_id", "value"}
                for row in rows
            ):
                raise ValueError("Invalid decision vector")
            payload = CommitVector(tuple((row["target_id"], TaskDelivery(row["obligation_id"], row["value"]))
                                         for row in rows))
        else:
            payload = TaskDelivery(**body["delivery"])
    elif verb == ActionVerb.AUFHEBUNG_LIFT:
        artifact = body["artifact"]
        if body["mode"] == "schema_lift":
            from .schema_lift import SchemaAST
            artifact = (SchemaAST.from_compact(artifact, allow_short_schema=allow_short_schema)
                        if type(artifact) is list else SchemaAST.from_dict(artifact))
        payload = LiftCandidate(body["mode"], artifact)
    elif verb == ActionVerb.ASSUME:
        payload = body["claim"]
    elif verb == ActionVerb.REFUTE:
        payload = body["witness"]
    action = WireAction(verb, body.get("target_id"), payload)
    if body.keys() != _body(action).keys():
        raise ValueError("Missing or unexpected action fields")
    return action


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    if "$fraction" in obj:
        parts = obj["$fraction"]
        if (len(obj) != 1 or type(parts) is not list or len(parts) != 2
                or any(type(v) is not int for v in parts) or parts[1] <= 0):
            raise ValueError("Invalid rational number")
        return Fraction(*parts)
    return obj


def _invalid_number(value):
    raise ValueError("Use integers or an explicit rational representation")


def parse_wire_actions(text: str, *, allow_short_schema: bool = False) -> tuple[WireAction, ...]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected at least one action")
    decoder = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_invalid_number, parse_float=_invalid_number)
    actions = []
    remaining = text.strip()
    while remaining:
        match = re.match(r"<([a-z_]+)>\s*", remaining)
        if not match:
            raise ValueError("Expected an opening tag")
        verb = ActionVerb(match[1])
        try:
            body, end = decoder.raw_decode(remaining, match.end())
            actions.append(_parse(verb, body, allow_short_schema=allow_short_schema))
        except (TypeError, KeyError, RecursionError, AttributeError) as exc:
            raise ValueError("Malformed action payload") from exc
        remaining = remaining[end:].lstrip()
        close = f"</{verb.value}>"
        if not remaining.startswith(close):
            raise ValueError("Missing or mismatched closing tag")
        remaining = remaining[len(close):].lstrip()
    return tuple(actions)
