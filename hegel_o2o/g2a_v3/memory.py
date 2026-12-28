"""Canonical current state and budgeted histories from public replies alone."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as F

from .env import MAX_PROMPT_TOKENS
from .generator import S_RECALL, X_VALUES
from .types import (
    ABSTAIN, EXCEPTION_X, H, INSPECT, K, LIFT, PATCH, PROBE, REBIND, SUBMIT,
    VERIFY, Law, Pins, Point, PublicEpisode, Reply, Versions,
)


NEUTRAL_HEADER = "M S"
MAX_EVIDENCE_BYTES = 384


def token_count(text: str, tokenizer=None) -> int:
    """Count the entire rendered string, including inter-record separators."""
    if tokenizer is None:
        return len(text.encode("ascii"))
    return len(tokenizer.encode(text, add_special_tokens=False))


def _pin_text(pins: Pins) -> str:
    return "|".join(",".join(f"{d:02}={v}" for d, v in branch) for branch in pins)


def _parse_pins(text: str) -> Pins:
    return tuple(tuple(tuple(map(int, pin.split("="))) for pin in branch.split(","))
                 for branch in text.split("|"))


def _pins(ep: PublicEpisode, exception: bool = False) -> Pins:
    """A conjunction of premises per branch, with OR between branches."""
    dv = dict(ep.dv)
    branches = ((9,),) if exception else ep.clauses
    return tuple(sorted(tuple((d, dv[d]) for d in sorted(branch)) for branch in branches
                        if all(d in ep.grounded for d in branch)))


@dataclass(frozen=True)
class Certificate:
    k: int
    regime: str
    law: Law | None
    point: Point | None
    pins: Pins
    witnesses: tuple[Point, ...]

    @property
    def kind(self) -> str:
        return "L" if self.law is not None else "X"

    def valid(self, ep: PublicEpisode) -> bool:
        if self.k != K or self.regime != ep.regime:
            return False
        if ep.exception != (self.point is not None):
            return False
        if self.point is not None and self.point[0] != ep.query:
            return False
        # Comparing whole branches checks every premise, including its
        # current grounding, exact version and continued role in the graph.
        current = _pins(ep, ep.exception)
        return any(branch in current for branch in self.pins)

    def render(self) -> str:
        key = f"{self.k:02}@{self.regime}#{_pin_text(self.pins)}"
        if self.law is not None:
            a, b = self.law
            return f"H[{key}:L({a},{b})]"
        q, y = self.point
        return f"X[{key}:{q}={y}]"


@dataclass(frozen=True)
class GenericRecord:
    """L stores a,b. O and P store q,y. U stores old,new external versions.

    A monitoring probe returns a complete bundle of (channel, reading)
    pairs. Its source bank, timestamp and query are encoded only once.
    """

    t: int
    k: int
    regime: str
    kind: str
    x: F
    y: F | tuple[tuple[int, F], ...]
    pins: Pins = ()

    @property
    def law(self) -> Law | None:
        return (self.x, self.y) if self.kind == "L" else None

    @property
    def point(self) -> Point | None:
        if self.kind in ("O", "P") and not isinstance(self.y, tuple):
            return self.x, self.y
        return None

    @property
    def key(self) -> tuple:
        if isinstance(self.y, tuple):
            return self.kind, tuple(k for k, _ in self.y)
        if self.kind == "U":
            return self.kind, self.k
        return self.kind, self.k, self.regime, self.x if self.point else None


# All delimiters are outside the exact-rational alphabet. The record carries
# its own lineage so eviction of a version event cannot change its meaning.
_SEPARATORS = {"L": ",", "O": "=", "P": ">", "U": "~"}


def encode_generic_record(record: GenericRecord) -> str:
    r = record
    if isinstance(r.y, tuple):
        # Consecutive channel IDs are implicit after the first ID.
        value = ",".join(str(v) if i and k == r.y[i-1][0] + 1 else f"{k:02}:{v}"
                         for i, (k, v) in enumerate(r.y))
    else:
        value = str(r.y)
    pair = f"{r.x}{_SEPARATORS[r.kind]}{value}"
    suffix = "#" + _pin_text(r.pins) if r.pins else ""
    return f"{r.t}:{r.k:02}{r.regime}:{pair}{suffix}"


def decode_generic_record(text: str) -> GenericRecord:
    """Decode a complete canonical positional record, rejecting partial data."""
    head, sep, suffix = text.partition("#")
    t, key, pair = head.split(":", 2)
    pins = _parse_pins(suffix) if sep else ()
    for kind, delim in _SEPARATORS.items():
        if delim not in pair or ("=" in pair and kind != "O"):
            continue
        x, y = pair.split(delim)
        if kind == "O" and ":" in y:
            readings = []
            for part in y.split(","):
                prefix, explicit, v = part.rpartition(":")
                if not explicit and not readings:
                    raise ValueError("Missing first channel")
                k = int(prefix) if explicit else readings[-1][0] + 1
                readings.append((k, F(v)))
            value = tuple(readings)
        else:
            value = F(y)
        record = GenericRecord(int(t), int(key[:2]), key[2:], kind, F(x), value, pins)
        if encode_generic_record(record) == text:
            return record
    raise ValueError("Invalid positional history record")


def _ids(ids) -> str:
    return ",".join(f"{d:02}" for d in sorted(ids))


def project_current(reply: Reply) -> str:
    """Pi_current is a function of the public system, never the access log."""
    ep, dep = reply.episode, reply.deployment
    if dep.patch is None:
        program = f"L({dep.law[0]},{dep.law[1]})"
    else:
        program = f"P({dep.patch[0]},{dep.patch[1]})"
    parts = [NEUTRAL_HEADER, f"{K:02} {program}",
             f"Q[{_ids(ep.quarantine)}]", f"G[{_ids(ep.grounded)}]"]
    if ep.clauses:
        clauses = sorted(tuple(sorted(c)) for c in ep.clauses)
        text = "|".join("&".join(f"{d:02}" for d in c) for c in clauses)
        if len(clauses) > 1:
            active = clauses.index(tuple(sorted(ep.clauses[dep.binding])))
            text += f":{active}"
        parts.append(f"{K:02}={text}")
    if ep.relays:
        parts.append(f"{_ids(ep.relays)}={K:02}")
    parts.append(f"U[{_pin_text((tuple(sorted(ep.dv)),))}]")
    return " ".join(parts)


def _evidence(reply: Reply) -> str:
    op, value, probe = reply.op, reply.value, reply.probe
    if op in ("L", "P", "R"):
        return op + ("+" if value else "!")
    if probe is not None:
        if isinstance(value, tuple):
            value = ",".join(f"{k:02}:{v}" for k, v in value)
        return f"{op}{probe.k:02}@{probe.query}={value}"
    if op == "I":
        return "I" + _ids(k for k, _ in value)
    if op == "V":
        x, y = value.patch or value.law
        return f"V{K:02}={value.active_mode}({x},{y}):{value.binding}"
    return op


class GraphCurrentMemory:
    """Only the canonical projection persists. E is episode-local scratch."""

    header = NEUTRAL_HEADER
    records: tuple[GenericRecord, ...] = ()
    certificates: tuple[Certificate, ...] = ()

    def __init__(self, limit: int | None = None, tokenizer=None):
        self.limit = limit
        self.tokenizer = tokenizer
        self._base = self.header
        self.evidence: tuple[str, ...] = ()

    def base(self) -> str:
        return self._base

    def render(self) -> str:
        return self.base()

    def _fits(self) -> bool:
        return self.limit is None or token_count(self.render(), self.tokenizer) <= self.limit

    def update(self, reply: Reply) -> None:
        self._base = project_current(reply)
        if self.limit is not None and token_count(self._base, self.tokenizer) > self.limit:
            raise ValueError("Mandatory current projection exceeds memory budget")
        self.evidence = self.evidence + (_evidence(reply),) if reply.op else ()
        # Keep the newest complete observations. Even 12-digit fractions can
        # expand on evaluation, and E is independent of the persistent K cap.
        while len(" ".join(self.evidence)) > MAX_EVIDENCE_BYTES:
            self.evidence = self.evidence[1:]


def _derange(value: F, support: tuple[F, ...]) -> F:
    """Rotate within an equal-width subset of the public prior."""
    peers = [v for v in support if len(str(v)) == len(str(value))]
    return peers[(peers.index(value) + 1) % len(peers)]


def _permuted(c: Certificate) -> Certificate:
    """Change only recall content. Witnesses must agree with the displayed value."""
    if c.point is not None:
        q, y = c.point
        point = (q, _derange(y, X_VALUES))
        return replace(c, point=point, witnesses=(point,))
    if c.regime in ("A", "C"):
        a, b = c.law
        a = _derange(a, S_RECALL)
        return replace(c, law=(a, b), witnesses=((F(0), b), (F(1), a + b)))
    return c


class HegelScopeMemory(GraphCurrentMemory):
    """Only the certificates serialized in M are available to the controller."""

    def __init__(self, limit: int | None = None, tokenizer=None, *,
                 mask_historical_scope: bool = False, permute_historical_scope: bool = False):
        super().__init__(limit, tokenizer)
        self.mask_historical_scope = self.permute_historical_scope = False
        self.apply_control(mask_historical_scope=mask_historical_scope,
                           permute_historical_scope=permute_historical_scope)

    def apply_control(self, *, mask_historical_scope: bool = False,
                      permute_historical_scope: bool = False) -> None:
        """Apply an intervention once, including to a supplied populated store."""
        mask = self.mask_historical_scope or mask_historical_scope
        permute = self.permute_historical_scope or permute_historical_scope
        if mask and permute:
            raise ValueError("Masking and permutation are mutually exclusive")
        if mask == self.mask_historical_scope and permute == self.permute_historical_scope:
            return
        if mask:
            self.certificates = ()
        elif permute:
            self.certificates = tuple(_permuted(c) for c in self.certificates)
        self.mask_historical_scope, self.permute_historical_scope = mask, permute

    def render(self) -> str:
        return " ".join([self.base(), *(c.render() for c in self.certificates)])

    def update(self, reply: Reply) -> None:
        super().update(reply)
        if self.mask_historical_scope:
            return
        ep, probe = reply.episode, reply.probe
        certificate = None
        if reply.op == "L" and reply.value is True:
            law = reply.deployment.law
            a, b = law
            # The verified affine program implies these canonical witnesses.
            # They are recoverable exactly from the two rendered coefficients.
            witnesses = ((F(0), b), (F(1), a + b))
            certificate = Certificate(K, ep.regime, law, None, _pins(ep), witnesses)
        elif (reply.op == "O" and probe.k == K and probe.query == EXCEPTION_X
              and ep.regime == "A"):
            point = (probe.query, reply.value)
            certificate = Certificate(K, ep.regime, None, point, _pins(ep, True), (point,))
        if certificate is not None:
            if self.permute_historical_scope:
                certificate = _permuted(certificate)
            self.certificates = tuple(c for c in self.certificates
                                      if (c.regime, c.kind) != (ep.regime, certificate.kind))
            self.certificates += (certificate,)
        while self.certificates and not self._fits():
            self.certificates = self.certificates[1:]


class GraphGenericHistMemory(GraphCurrentMemory):
    """Chronological FIFO or ordinary latest-per-key cache, no scope filter.

    Evict whole records online. No hidden full history can resurrect a record
    when a later deployment happens to have a shorter serialized form.
    """

    def __init__(self, latest_per_key: bool = False, *, limit: int | None = None, tokenizer=None):
        super().__init__(limit, tokenizer)
        self.latest_per_key = latest_per_key
        self._dv: Versions = ()

    def render(self) -> str:
        return " ".join([self.base(), *(encode_generic_record(r) for r in self.records)])

    def _append(self, record: GenericRecord) -> None:
        if self.latest_per_key:
            self.records = tuple(r for r in self.records if r.key != record.key)
        self.records += (record,)

    def update(self, reply: Reply) -> None:
        super().update(reply)
        ep, probe = reply.episode, reply.probe
        if not reply.op:
            old = dict(self._dv)
            self._dv = tuple(sorted(ep.dv))
            for d, v in self._dv:
                if d in old and old[d] != v:
                    self._append(GenericRecord(ep.t, d, ep.regime, "U", F(old[d]), F(v)))
        if reply.op == "O":
            x = probe.query
            exception = probe.k == K and ep.regime == "A" and x == EXCEPTION_X
            pins = _pins(ep, True) if exception else ()
            self._append(GenericRecord(ep.t, probe.k, ep.regime, "O", x, reply.value, pins))
        elif reply.op == "L" and reply.value is True:
            self._append(GenericRecord(ep.t, K, ep.regime, "L", *reply.deployment.law, _pins(ep)))
        elif reply.op == "P" and reply.value is True:
            self._append(GenericRecord(ep.t, K, ep.regime, "P", *reply.deployment.patch,
                                       _pins(ep, ep.exception)))
        while self.records and not self._fits():
            self.records = self.records[1:]


def render_v3_prompt(reply: Reply, memory: GraphCurrentMemory) -> str:
    """Full common actor view. Pass the already updated memory."""
    ep = reply.episode
    header = f"t={ep.t}/{H} reg={ep.regime} x={ep.query}"
    if ep.clamp is not None:
        header += f" clamp={ep.clamp}"
    demand = f"{K:02}"
    if ep.t == 0:
        demand += " I" + _ids(ep.relays or (K,))
    prices = dict(I=INSPECT, E=0, Eoff=PROBE, V=0, P=PATCH + VERIFY, L=LIFT + VERIFY,
                  R=REBIND, S=SUBMIT, A=ABSTAIN)
    menu = " ".join(f"{p.k:02}@{p.query}*{100 * p.cost}" + ("!" if p in ep.required else "")
                    for p in ep.probes)
    mandatory = "\n".join((
        header,
        f"B {100 * reply.remaining}",
        "P " + " ".join(f"{op}={100 * c}" for op, c in prices.items()),
        "D " + demand,
        f"N {K:02} b={ep.bias}",
        "Q " + menu,
        "E " + " ".join(memory.evidence),
        "V " + " ".join(reply.receipts),
        memory.base(),
    ))
    # The unbounded generic archive used for round-trip audits can be much
    # larger than a prompt. Its records contain no spaces. Drop whole oldest
    # records from the view only and measure the full string in both units.
    history = memory.render()[len(memory.base()):]
    while True:
        prompt = mandatory + history
        if (token_count(prompt) <= MAX_PROMPT_TOKENS and
                (memory.tokenizer is None or token_count(prompt, memory.tokenizer) <= MAX_PROMPT_TOKENS)):
            return prompt
        if not history:
            raise ValueError("Mandatory public fields exceed the prompt budget")
        end = history.find(" ", 1)
        history = history[end:] if end >= 0 else ""


def decode_demand_record(text: str) -> GenericRecord:
    """Restore the public demand ID omitted before the regime letter."""
    t, rest = text.split(":", 1)
    if not rest:
        raise ValueError("Missing record body")
    if not rest[0].isdigit():
        text = f"{t}:{K:02}{rest}"
    return decode_generic_record(text)


def encode_demand_record(record: GenericRecord) -> str:
    text = encode_generic_record(record)
    if record.k == K:
        t, rest = text.split(":", 1)
        text = f"{t}:{rest[2:]}"
    if decode_demand_record(text) != record:
        raise ValueError("Demand record failed to round-trip")
    return text


class DemandAwareGenericMemory(GraphGenericHistMemory):
    """Latest per key, preserving monitor bank identity and prioritizing demand."""

    def __init__(self, limit: int | None = 192, tokenizer=None):
        super().__init__(True, limit=limit, tokenizer=tokenizer)

    def render(self) -> str:
        return " ".join([self.base(), *(encode_demand_record(r) for r in self.records)])

    def _append(self, record: GenericRecord) -> None:
        def key(r):
            return (r.key, r.k, r.x) if isinstance(r.y, tuple) else r.key

        self.records = tuple(r for r in self.records if key(r) != key(record)) + (record,)

    def update(self, reply: Reply) -> None:
        # Defer the parent's FIFO eviction until all events in the reply have
        # been appended. Only surviving records feed the next transition.
        limit, self.limit = self.limit, None
        try:
            super().update(reply)
        finally:
            self.limit = limit
        while not self._fits():
            if not self.records:
                raise ValueError("Mandatory current projection exceeds memory budget")
            i = next((j for j, r in enumerate(self.records) if r.k != K), 0)
            self.records = self.records[:i] + self.records[i + 1:]
