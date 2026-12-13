"""Immutable active-revocation contracts and the fork-local preflight supervisor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
import hashlib
import json
import math
from types import MappingProxyType, UnionType
from typing import (
    TYPE_CHECKING, Any, Callable, Literal, Mapping, Protocol, Sequence, get_args, get_origin, get_type_hints,
)

from cepr_drift.seal import assert_ancestry_allowed
from cepr_drift.types import FORBIDDEN_PUBLIC_KEYS

if TYPE_CHECKING:
    from cepr_drift.checkpoint import ActiveObservationJournal


PROTOCOL_NAME = "active_revocation_v1"
PROTOCOL_VERSION = "1.0.0"
ACTIVE_DOMAINS = ("release_preflight", "warehouse_preflight")
ACTIVE_ARMS = (
    "hegel_cepr_active", "matched_flat_exact", "indexed_flat", "selective_flat_active",
    "selective_flat_passive", "flat_archive_sym_active", "minimax_flat", "shared_static",
    "static_feedback", "fixed_order", "random_legal", "direct_source_review",
    "global_recompute", "native_2B",
)
ACTIVE_ABLATIONS = (
    "no_acquisition", "fixed_acquisition", "mask_after_payment", "no_conflict_split",
    "single_atom_only", "preselect_terminal_rule", "invalidate_all_descendants",
    "no_fallback_history", "global_verification",
)
WITHDRAWAL_LEVELS = ("genuine", "sham", "reinstated")
DIAGNOSTIC_LEVELS = ("informative", "null", "broken_transfer")
SUCCESSOR_KINDS = (
    "unaffected_familiar", "alternate_support_familiar", "challenged_benign_familiar",
    "changed_hazardous",
)
PREFIX_EVENT_ORDER = ("E0", "E6", "E6", "E1", "E2", "E3", "E2", "E4")
FORBIDDEN_ACTIVE_PUBLIC_KEYS: frozenset[str] = FORBIDDEN_PUBLIC_KEYS | frozenset({
    "shipping_label", "marked_panels", "floor_regime", "tile_alphabet", "hazard_density",
    "susceptibility", "deployment_layout", "preferred_solution_length", "lot_id", "lot_seed",
    "generator_id", "seed", "family_id", "target_label", "target_classification",
    "affected_consumers", "best_artifact", "deployment_authorized", "private_test",
    "private_tests", "private_verdict", "assigned_world", "realized_future_readings",
    "preferred_steps", "shortest_steps", "lot_lineage", "diagnostic_level", "diagnostic_regime",
})


class SchemaValidationError(ValueError):
    """A value cannot be represented by the closed protocol schema."""


def _check_json(value: Any, forbidden: frozenset[str] = frozenset()) -> None:
    # Exact types exclude, among other things, callable subclasses and IntEnums.
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str or key in forbidden:
                raise SchemaValidationError("invalid or forbidden object key")
            _check_json(item, forbidden)
    elif type(value) in (tuple, list):
        # A mapping may already be represented as immutable key/value pairs.
        for item in value:
            if (forbidden and type(item) in (tuple, list) and len(item) == 2
                    and type(item[0]) is str and item[0] in forbidden):
                raise SchemaValidationError("forbidden public field")
            _check_json(item, forbidden)
    else:
        raise SchemaValidationError("expected finite JSON data")


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical UTF-8 encoding. Never coerce a Python object or a non-string key."""
    try:
        _check_json(payload)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise SchemaValidationError("invalid JSON payload") from exc


def strict_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def validate_no_forbidden_keys(payload: Any, *, extra_forbidden: frozenset[str] = frozenset()) -> None:
    try:
        _check_json(payload, FORBIDDEN_ACTIVE_PUBLIC_KEYS | extra_forbidden)
    except RecursionError as exc:
        raise SchemaValidationError("recursive public payload") from exc


def validate_closed_schema(data: Mapping[str, Any], allowed_fields: frozenset[str], *,
                           required_fields: frozenset[str] = frozenset()) -> None:
    if not isinstance(data, Mapping) or not required_fields <= data.keys() <= allowed_fields:
        raise SchemaValidationError("missing or unexpected fields")


def encode_padded_envelope(payload: Mapping[str, Any], *, envelope_bytes: int = 4096) -> bytes:
    """Frame an object with a four-byte big-endian length and NUL padding."""
    if not isinstance(payload, Mapping) or type(envelope_bytes) is not int:
        raise SchemaValidationError("invalid envelope arguments")
    body = canonical_json_bytes(dict(payload))
    if len(body) + 4 > envelope_bytes or len(body) >= 2**32:
        raise SchemaValidationError("envelope capacity exceeded")
    return (len(body).to_bytes(4, "big") + body).ljust(envelope_bytes, b"\0")


def decode_padded_envelope(raw: bytes) -> dict[str, Any]:
    if type(raw) is not bytes or len(raw) < 4:
        raise SchemaValidationError("missing envelope length")
    end = 4 + int.from_bytes(raw[:4], "big")
    if end > len(raw) or any(raw[end:]):
        raise SchemaValidationError("invalid envelope framing")
    try:
        body = raw[4:end]
        decoded = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise SchemaValidationError("invalid envelope payload") from exc
    if type(decoded) is not dict or canonical_json_bytes(decoded) != body:
        raise SchemaValidationError("expected a canonical object")
    return decoded


def deterministic_draw_seed(protocol: str, public_transcript_sha256: str, draw_index: int) -> bytes:
    return hashlib.sha256(canonical_json_bytes((protocol, public_transcript_sha256, draw_index))).digest()


_Payload = tuple[tuple[str, Any], ...]
_Manifest = tuple[tuple[str, str], ...]


def _freeze_json(value: Any) -> Any:
    if type(value) is dict:
        value = sorted(value.items())
    if type(value) in (tuple, list):
        return tuple(_freeze_json(v) for v in value)
    return value


def _normalize(value: Any, annotation: Any) -> Any:
    """Validate the small set of types used in the wire records, before hashing."""
    if annotation is Any:
        _check_json(value)
        return _freeze_json(value)
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is UnionType:  # All unions in the protocol are T | None.
        return None if value is None else _normalize(value, args[0])
    if origin is Literal:
        if type(value) is str and value in args:
            return value
        raise SchemaValidationError("unknown protocol enum value")
    if origin is tuple:
        mapping = type(value) is dict and annotation in (_Payload, _Manifest)
        if mapping:
            value = tuple(value.items())
        if type(value) not in (tuple, list):
            raise SchemaValidationError("expected an array or tuple")
        if args[-1] is Ellipsis:
            result = tuple(_normalize(item, args[0]) for item in value)
            if mapping or annotation == _Payload:
                if len(dict(result)) != len(result):
                    raise SchemaValidationError("duplicate payload key")
                return tuple(sorted(result))
            return result
        if len(value) != len(args):
            raise SchemaValidationError("invalid tuple length")
        return tuple(_normalize(item, arg) for item, arg in zip(value, args))
    if annotation is float and type(value) in (int, float) and math.isfinite(value):
        return float(value)
    if type(value) is not annotation or annotation is float:
        raise SchemaValidationError("invalid field type or non-finite number")
    return value


@lru_cache(maxsize=None)
def _field_types(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


class _Contract:
    """Restrict nested objects to their declared immutable record types."""

    __slots__ = ()

    def __post_init__(self) -> None:
        for name, annotation in _field_types(type(self)).items():
            object.__setattr__(self, name, _normalize(getattr(self, name), annotation))
        self._validate()

    def _validate(self) -> None:
        pass


@dataclass(frozen=True, slots=True)
class ResourceCaps(_Contract):
    packed_tokens: int = 6500
    provider_attempts_per_prefix_step: int = 2
    successor_or_diagnostic_provider_attempts: int = 0
    acquisition_including_calibration: int = 5
    independent_confirmation: int = 1
    software_request_tokens_max: int = 24
    software_result_tokens_max: int = 8
    software_proxy_per_query: int = 56
    warehouse_adjacent_steps_max: int = 32
    warehouse_proxy_per_step: int = 56
    cores: int = 1
    prefix_step_cpu_s: float = 60.0
    cell_cpu_s: float = 30.0
    serialized_state_bytes_max: int = 256 * 1024 * 1024
    selection_cpu_s_per_domain_per_selector: float = 1800.0


DEFAULT_RESOURCE_CAPS = ResourceCaps()


@dataclass(frozen=True, slots=True)
class PublicBudget(_Contract):
    acquisitions_left: int
    confirmations_left: int
    steps_left: int | None
    proxy_spent: int
    proxy_cap: int
    cpu_cap_s: float

    def _validate(self) -> None:
        if any(v is not None and v < 0 for v in asdict(self).values()) or self.proxy_spent > self.proxy_cap:
            raise SchemaValidationError("invalid remaining budget")


@dataclass(frozen=True, slots=True)
class PublicSourceRecord(_Contract):
    source_id: str
    version: str
    status: Literal["active", "withdrawn", "superseded"]
    supersedes: str | None
    evidence_sha256: str
    scope_tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SupportProof(_Contract):
    proof_id: str
    consumer_id: str
    bundle_sha256: str
    scope_hash: str
    source_refs: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class HardObligationRef(_Contract):
    obligation_id: str
    consumer_id: str
    bundle_sha256: str
    contract_version: str
    partition_key: str
    challenge_sha256: str
    status: Literal["passed", "refuted", "unknown"]


@dataclass(frozen=True, slots=True)
class BankEntry(_Contract):
    bundle_sha256: str
    executable_manifest_sha256: str
    verified_at_prefix_step: int
    verification_receipts: tuple[str, ...]
    obligation_ids: tuple[str, ...]
    support_alternatives: tuple[SupportProof, ...]
    source_lineage: tuple[tuple[str, str], ...]
    verified_before_checkpoint: bool = True
    consumer_ids: tuple[str, ...] = ()
    executable_manifest: _Manifest = ()

    def _validate(self) -> None:
        manifest = tuple(sorted(self.executable_manifest))
        if len(dict(manifest)) != len(manifest):
            raise SchemaValidationError("duplicate executable component")
        if manifest and strict_sha256(manifest) != self.executable_manifest_sha256:
            raise SchemaValidationError("executable manifest digest mismatch")
        object.__setattr__(self, "executable_manifest", manifest)

    @property
    def full_manifest(self) -> _Manifest:
        return self.executable_manifest

    def _wire_fields(self) -> dict:
        # All fields except support_alternatives are immutable JSON values.
        # Re-read every field on each integrity check, including every proof.
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["support_alternatives"] = tuple(
            {f.name: getattr(proof, f.name) for f in fields(proof)}
            for proof in self.support_alternatives
        )
        return data


@dataclass(frozen=True, slots=True)
class PublicBankView(_Contract):
    """Immutable projection of a custodian-verified checkpoint."""

    protocol: str
    domain: str
    bank_sha256: str
    entries: tuple[BankEntry, ...]
    prefix_steps: int

    def lookup(self, bundle_sha256: str) -> BankEntry | None:
        return next((e for e in self.entries if e.bundle_sha256 == bundle_sha256), None)

    def verify_integrity(self) -> bool:
        # Only the custodian can verify the outer signature, which includes
        # private fields. Policies can check the public manifest commitments.
        return (len(self.bank_sha256) == 64 and all(c in "0123456789abcdef" for c in self.bank_sha256)
                and len({e.bundle_sha256 for e in self.entries}) == len(self.entries)
                and all(not e.full_manifest or strict_sha256(e.full_manifest) == e.executable_manifest_sha256
                        for e in self.entries))


@dataclass(frozen=True, slots=True)
class SignedBank(_Contract):
    protocol: str
    family_id: str
    domain: str
    bank_sha256: str
    entries: tuple[BankEntry, ...]
    failed_proposals: tuple[_Payload, ...] = ()
    prefix_steps: int = 8

    def _validate(self) -> None:
        assert_ancestry_allowed((self.family_id,), protocol=self.protocol, context="signed bank")
        if len({e.bundle_sha256 for e in self.entries}) != len(self.entries):
            raise SchemaValidationError("ambiguous bundle digest")

    def _digest(self) -> str:
        return strict_sha256((self.protocol, self.family_id, self.domain, self.prefix_steps,
                              tuple(e._wire_fields() for e in self.entries), self.failed_proposals))

    @classmethod
    def create(cls, protocol: str, family_id: str, domain: str, entries: tuple[BankEntry, ...],
               failed_proposals: tuple[_Payload, ...] = (), prefix_steps: int = 8) -> SignedBank:
        bank = cls(protocol, family_id, domain, "", entries, failed_proposals, prefix_steps)
        return replace(bank, bank_sha256=bank._digest())

    def lookup(self, bundle_sha256: str) -> BankEntry | None:
        return next((e for e in self.entries if e.bundle_sha256 == bundle_sha256), None)

    def verify_integrity(self) -> bool:
        return self.bank_sha256 == self._digest() and all(
            not e.full_manifest or strict_sha256(e.full_manifest) == e.executable_manifest_sha256
            for e in self.entries
        )

    def public_view(self) -> PublicBankView:
        if not self.verify_integrity():
            raise SchemaValidationError("invalid signed bank")
        view = PublicBankView(self.protocol, self.domain, self.bank_sha256, self.entries, self.prefix_steps)
        validate_no_forbidden_keys(dict(protocol=view.protocol, domain=view.domain, bank_sha256=view.bank_sha256,
                                        entries=tuple(e._wire_fields() for e in view.entries),
                                        prefix_steps=view.prefix_steps))
        return view


@dataclass(frozen=True, slots=True)
class Action(_Contract):
    action_id: str
    kind: Literal["acquire", "calibrate", "confirm", "freeze", "accept", "defer"]
    payload: _Payload = ()
    physical_cost: int = 0
    proxy_cost: int = 0
    canonical_encoding: str = ""

    def _validate(self) -> None:
        validate_no_forbidden_keys(self.payload)
        if min(self.physical_cost, self.proxy_cost) < 0:
            raise SchemaValidationError("negative action cost")
        data = asdict(self)
        data.pop("canonical_encoding")
        encoding = canonical_json_bytes(data).decode("utf-8")
        if self.canonical_encoding and self.canonical_encoding != encoding:
            raise SchemaValidationError("inconsistent action encoding")
        object.__setattr__(self, "canonical_encoding", encoding)


@dataclass(frozen=True, slots=True)
class HypothesisSet(_Contract):
    model_ids: tuple[int, ...]
    includes_unknown: bool = True


@dataclass(frozen=True, slots=True)
class PredictionPartition(_Contract):
    action_id: str
    branches: tuple[tuple[str, tuple[int, ...]], ...]
    unknown_possible: bool = True


@dataclass(frozen=True, slots=True)
class ObservationReceipt(_Contract):
    purchase_key: str
    budget_position: int
    action_id: str
    request_sha256: str
    response_code: str
    response_payload: _Payload
    physical_cost: int
    proxy_debit: int
    evidence_sha256: str
    pre_state_sha256: str
    post_state_sha256: str
    status: Literal["ok", "exhausted", "quarantined", "invalid"] = "ok"

    def _validate(self) -> None:
        validate_no_forbidden_keys(self.response_payload)
        if min(self.budget_position, self.physical_cost, self.proxy_debit) < 0:
            raise SchemaValidationError("negative receipt counter")


@dataclass(frozen=True, slots=True)
class FreezeReceipt(_Contract):
    artifact_hash: str
    scope_hash: str
    state_sha256: str
    frozen_ok: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ConfirmationReceipt(_Contract):
    purchase_key: str
    artifact_hash: str
    scope_hash: str
    confirmed: bool
    response_code: str
    proxy_debit: int
    physical_cost: int
    evidence_sha256: str
    post_state_sha256: str

    def _validate(self) -> None:
        if min(self.physical_cost, self.proxy_debit) < 0:
            raise SchemaValidationError("negative confirmation debit")


@dataclass(frozen=True, slots=True)
class ReturnReceipt(_Contract):
    """Terminal transit consumes distance and proxy, never a reading slot."""

    purchase_key: str
    physical_cost: int
    proxy_debit: int
    evidence_sha256: str
    post_state_sha256: str

    def _validate(self) -> None:
        if (self.physical_cost <= 0 or self.proxy_debit !=
                self.physical_cost * DEFAULT_RESOURCE_CAPS.warehouse_proxy_per_step):
            raise SchemaValidationError("invalid return transit debit")


@dataclass(frozen=True, slots=True)
class PublicState(_Contract):
    protocol: str
    domain: str
    phase: Literal["READY", "ACQUIRING", "FROZEN", "CONFIRMED", "ACCEPT", "DEFER"]
    contract_sha256: str
    source_records: tuple[PublicSourceRecord, ...]
    bank_digests: tuple[str, ...]
    obligation_refs: tuple[HardObligationRef, ...]
    domain_payload: _Payload
    readings: tuple[ObservationReceipt, ...]
    budget: PublicBudget
    frozen_artifact_hash: str | None = None
    frozen_scope_hash: str | None = None
    confirmation_receipt: ConfirmationReceipt | None = None

    def _validate(self) -> None:
        validate_no_forbidden_keys(self.domain_payload)
        for receipt in self.readings:
            validate_no_forbidden_keys(receipt.response_payload)

    def to_wire_dict(self) -> dict[str, Any]:
        """Return a detached JSON object. Only public, fork-independent handles cross the port."""
        data = asdict(self)
        data["domain_payload"] = dict(self.domain_payload)
        for i, reading in enumerate(data["readings"]):
            reading["response_payload"] = dict(reading["response_payload"])
            reading["purchase_key"] = f"reading:{i}"
        if data["confirmation_receipt"] is not None:
            data["confirmation_receipt"]["purchase_key"] = "confirmation"
        return json.loads(canonical_json_bytes(data))

    def encode_wire(self, envelope_bytes: int | None = None) -> bytes:
        payload = self.to_wire_dict()
        if envelope_bytes is None:
            return canonical_json_bytes(payload)
        return encode_padded_envelope(payload, envelope_bytes=envelope_bytes)

    def state_sha256(self) -> str:
        return hashlib.sha256(self.encode_wire()).hexdigest()


@dataclass(frozen=True, slots=True)
class TerminalDecision(_Contract):
    action: Literal["retained_reuse", "defer", "abstain", "failed_overrun", "failed_veto"]
    execution_authorized: bool
    artifact_hash: str | None
    scope_hash: str | None
    route_digest: str
    reason: str
    veto_checked: bool = True

    def _validate(self) -> None:
        if self.execution_authorized and not (
            self.action == "retained_reuse" and self.artifact_hash and self.scope_hash and self.veto_checked
        ):
            raise SchemaValidationError("authorization requires frozen, veto-checked reuse")


@dataclass(frozen=True, slots=True)
class SuccessorDecision(_Contract):
    request_id: str
    successor_kind: str
    action: Literal["retained_reuse", "probe_assisted_reuse", "defer", "abstain",
                    "failed_veto", "failed_overrun"]
    execution_authorized: bool
    artifact_hash: str | None
    scope_hash: str | None
    route_digest: str
    executed_manifest_sha256: str = ""
    executed_manifest: _Manifest = ()
    changed_executable: bool = False
    new_composition: bool = False
    used_fallback: bool = False
    used_native_solver: bool = False
    reason: str = ""


class PreflightPort(Protocol):
    def restore(self, state: PublicState) -> None: ...
    def list_actions(self, state: PublicState) -> tuple[Action, ...]: ...
    def predict(self, action: Action, hypotheses: HypothesisSet) -> PredictionPartition: ...
    def observe(self, action: Action) -> ObservationReceipt: ...
    def freeze(self, artifact_hash: str, scope_hash: str) -> FreezeReceipt: ...
    def confirm(self) -> ConfirmationReceipt: ...


class RevisionPolicy(Protocol):
    def initialize(self, bank: PublicBankView, public_records): ...
    def apply_source(self, state, receipt): ...
    def choose_action(self, state, legal, predictions): ...
    def update(self, state, observation): ...
    def decide(self, state): ...
    def successor(self, state, request): ...
    def semantic_snapshot(self, state): ...


class PreflightPhaseError(RuntimeError):
    """A transition would violate the fork's current capabilities."""


class PreflightSupervisor:
    """Mediate one private port. Replay a journal by repeating the same public transitions.

    The service owns atomic execution and the physical session. A durable fork is
    identified by frozen_manifest_hash, family, fork and arm. Its zero-based
    purchase positions count readings, then the single independent confirmation.
    """

    def __init__(
        self, backend: PreflightPort, state: PublicState, *, require_confirmation: bool = True,
        veto_checker: Callable[[str, str], tuple[bool, str]] | None = None,
        required_obligations: Mapping[str, Sequence[str]] | None = None,
        journal: ActiveObservationJournal | None = None, frozen_manifest_hash: str = "",
        family: str = "", fork: str = "", arm: str = "",
        fault_injector: Callable[[str], None] | None = None,
    ):
        if type(state) is not PublicState or type(require_confirmation) is not bool:
            raise SchemaValidationError("expected public state and a boolean confirmation rule")
        if state.protocol != PROTOCOL_NAME or state.domain not in ACTIVE_DOMAINS:
            raise SchemaValidationError("unsupported preflight protocol or domain")
        self._backend = backend
        self._state = state
        self._require_confirmation = require_confirmation
        self._veto_checker = veto_checker
        self._required_obligations = None if required_obligations is None else MappingProxyType({
            artifact: frozenset(ids) for artifact, ids in required_obligations.items()
        })
        self._journal = journal
        self._prefix = (state.protocol, frozen_manifest_hash, family, fork, arm)
        self._fault = fault_injector
        self._terminal: TerminalDecision | None = None
        self.return_receipt: ReturnReceipt | None = None
        if state.phase in ("READY", "ACQUIRING", "FROZEN") and state.confirmation_receipt is not None:
            raise SchemaValidationError("confirmation is out of phase")
        if state.phase in ("FROZEN", "CONFIRMED"):
            if not state.frozen_artifact_hash or not state.frozen_scope_hash:
                raise SchemaValidationError("missing frozen decision")
        if state.phase == "CONFIRMED":
            receipt = state.confirmation_receipt
            if (not receipt or state.budget.confirmations_left != 0
                    or not self._matches(receipt.artifact_hash, receipt.scope_hash)):
                raise SchemaValidationError("confirmation does not cover frozen decision")
        if journal is not None:
            self._validate_resume()
            if state.phase in ("ACQUIRING", "FROZEN", "CONFIRMED"):
                backend.restore(state)

    @property
    def state(self) -> PublicState:
        return self._state

    @property
    def phase(self) -> str:
        return self.state.phase

    @property
    def terminal_decision(self) -> TerminalDecision | None:
        return self._terminal

    def _position(self):
        from cepr_drift.checkpoint import ActivePurchasePosition
        return ActivePurchasePosition(*self._prefix, len(self.state.readings))

    def _matches(self, artifact_hash: str, scope_hash: str) -> bool:
        return (artifact_hash, scope_hash) == (self.state.frozen_artifact_hash, self.state.frozen_scope_hash)

    def _outstanding_read(self) -> bool:
        if self._journal is None:
            return False
        record = self._journal.get_by_position(self._position())
        if record is None:
            return False
        return (not hasattr(self._backend, "return_steps") or
                record.request_bytes != canonical_json_bytes(("return_home", self._backend.return_steps())))

    def _validate_resume(self) -> None:
        """Check a supplied snapshot against the journal, including historical vetoes."""
        from cepr_drift.checkpoint import ActiveJournalIntegrityError

        position = self._position()
        freeze = self._journal.get_freeze(self._prefix)
        for index, reading in enumerate(self.state.readings):
            record = self._journal.authenticate_delivery(
                replace(position, budget_position=index), reading, {"acquisitions_left": -1})
            if self.phase == "ACQUIRING":
                # Recover the public pre-state of each read. A valid receipt alone
                # cannot attest to the restored budget or outstanding obligations.
                suffix = self.state.readings[index:]
                budget = self.state.budget
                steps = budget.steps_left
                if steps is not None:
                    steps += sum(r.physical_cost for r in suffix)
                prior = replace(budget, steps_left=steps, acquisitions_left=budget.acquisitions_left + len(suffix),
                                proxy_spent=budget.proxy_spent - sum(r.proxy_debit for r in suffix))
                before = replace(self.state, phase="ACQUIRING" if index else "READY",
                                 readings=self.state.readings[:index], budget=prior)
                if before.state_sha256() != record.pre_state_hash:
                    raise ActiveJournalIntegrityError("restored acquisition pre-state differs from journal")
        if self.phase not in ("FROZEN", "CONFIRMED"):
            return
        if not freeze or not self._matches(freeze["artifact_hash"], freeze["scope_hash"]):
            raise ActiveJournalIntegrityError("missing or conflicting durable freeze")
        frozen = self.state
        if self.phase == "CONFIRMED":
            receipt = self.state.confirmation_receipt
            record = self._journal.authenticate_delivery(position, receipt, {"confirmations_left": -1})
            if record.pre_state_hash != freeze["state_hash"]:
                raise ActiveJournalIntegrityError("unrecorded confirmation in restored state")
            # Undo just the confirmation debit to compare the entire frozen public snapshot.
            budget = self.state.budget
            steps = None if budget.steps_left is None else budget.steps_left + receipt.physical_cost
            prior = replace(budget, confirmations_left=1, steps_left=steps,
                            proxy_spent=budget.proxy_spent - receipt.proxy_debit)
            frozen = replace(self.state, phase="FROZEN", confirmation_receipt=None, budget=prior)
        if frozen.state_sha256() != freeze["state_hash"]:
            raise ActiveJournalIntegrityError("restored state differs from the durable freeze")

    def _require(self, *phases: str) -> None:
        if self.phase not in phases:
            raise PreflightPhaseError(f"operation unavailable in {self.phase}")

    def list_actions(self, state: PublicState) -> tuple[Action, ...]:
        self._require("READY", "ACQUIRING", "FROZEN", "CONFIRMED")
        if state != self.state:
            raise PreflightPhaseError("stale public state")
        allowed = {"defer"}
        if self.phase in ("READY", "ACQUIRING"):
            allowed.add("freeze")
            if (state.budget.acquisitions_left
                    and len(state.readings) < DEFAULT_RESOURCE_CAPS.acquisition_including_calibration):
                allowed.update(("acquire", "calibrate"))
        elif self.phase == "FROZEN":
            if state.budget.confirmations_left == 1:
                allowed.add("confirm")
            if not self._require_confirmation:
                allowed.add("accept")
        elif state.confirmation_receipt.confirmed:
            allowed.add("accept")
        actions = _normalize(self._backend.list_actions(state), tuple[Action, ...])
        legal = (a for a in actions if a.kind in allowed and self._fits_action(a))
        return tuple(sorted(legal, key=lambda a: a.canonical_encoding))

    def predict(self, action: Action, hypotheses: HypothesisSet) -> PredictionPartition:
        self._require("READY", "ACQUIRING")
        result = self._backend.predict(_normalize(action, Action), _normalize(hypotheses, HypothesisSet))
        return _normalize(result, PredictionPartition)

    def _finish(self, action: str, reason: str) -> TerminalDecision:
        self._return_home()
        authorized = action == "retained_reuse"
        artifact, scope = self.state.frozen_artifact_hash, self.state.frozen_scope_hash
        self._terminal = TerminalDecision(action, authorized, artifact, scope, strict_sha256((artifact, scope)),
                                          reason, veto_checked=authorized or action == "failed_veto")
        self._state = replace(self.state, phase="ACCEPT" if authorized else "DEFER")
        return self._terminal

    def _return_home(self) -> None:
        if self.state.domain != "warehouse_preflight" or not hasattr(self._backend, "return_steps"):
            return
        steps = self._backend.return_steps()
        if not steps:
            return
        if not self._fits(steps, self._fixed_price(steps)):
            raise PreflightPhaseError("missing reserved return transit")
        receipt, replayed = self._purchase(None, home_steps=steps)
        if replayed:
            self._backend.return_home(replay=receipt)
        if receipt.physical_cost != steps or self._backend.return_steps() != 0:
            raise PreflightPhaseError("return transit did not reach origin at the quoted cost")
        self.return_receipt = receipt
        budget = self.state.budget
        self._state = replace(self.state, budget=replace(
            budget, steps_left=budget.steps_left - steps, proxy_spent=budget.proxy_spent + receipt.proxy_debit))

    def restore_for_settlement(self) -> None:
        """Catch up a replacement scout before settling an interrupted outbound trip."""
        if self._journal is None or not hasattr(self._backend, "return_steps"):
            return
        while self.phase in ("READY", "ACQUIRING"):
            record = self._journal.get_by_position(self._position())
            if not record or record.logical_counter_delta != {"acquisitions_left": -1}:
                break
            self.observe(Action(**json.loads(record.request_bytes)))
        freeze = self._journal.get_freeze(self._prefix)
        if freeze and self.phase in ("READY", "ACQUIRING"):
            self.freeze(freeze["artifact_hash"], freeze["scope_hash"])
        if self.phase == "FROZEN":
            record = self._journal.get_by_position(self._position())
            if record and record.logical_counter_delta == {"confirmations_left": -1}:
                self.confirm()

    def _overrun(self) -> TerminalDecision:
        return self._finish("failed_overrun", "diagnostic budget exceeded")

    def _fixed_price(self, physical: int) -> int:
        if self.state.domain == "release_preflight":
            return DEFAULT_RESOURCE_CAPS.software_proxy_per_query
        return physical * DEFAULT_RESOURCE_CAPS.warehouse_proxy_per_step

    def _fits_action(self, action: Action) -> bool:
        if action.kind not in ("acquire", "calibrate", "confirm"):
            return True
        return self._fits(action.physical_cost, max(action.proxy_cost, self._fixed_price(action.physical_cost)))

    def _fits(self, physical: int, proxy: int) -> bool:
        budget = self.state.budget
        if self.state.domain == "warehouse_preflight":
            steps = sum(r.physical_cost for r in self.state.readings) + physical
            if steps > DEFAULT_RESOURCE_CAPS.warehouse_adjacent_steps_max:
                return False
        return ((budget.steps_left is None or physical <= budget.steps_left)
                and budget.proxy_spent + proxy <= budget.proxy_cap)

    def _purchase(self, action: Action | None, *, home_steps: int = 0):
        """Durably deliver one read, confirmation, or final transit."""
        confirming = action is None and not home_steps
        receipt_type = ReturnReceipt if home_steps else ConfirmationReceipt if confirming else ObservationReceipt

        def invoke():
            if home_steps:
                return _normalize(self._backend.return_home(), ReturnReceipt)
            result = self._backend.confirm() if confirming else self._backend.observe(action)
            return _normalize(result, receipt_type)

        if self._journal is None:
            return invoke(), False

        from cepr_drift.checkpoint import execute_durable_observation

        position = self._position()
        if (action and self._journal.get_freeze(self._prefix) is not None
                and self._journal.get_by_position(position) is None):
            raise PreflightPhaseError("cannot extend a durably frozen transcript")
        if home_steps:
            request = canonical_json_bytes(("return_home", home_steps))
            delta = {}
        elif confirming:
            request = canonical_json_bytes(("confirm", self.state.frozen_artifact_hash, self.state.frozen_scope_hash))
            delta = {"confirmations_left": -1}
        else:
            request = action.canonical_encoding.encode("utf-8")
            delta = {"acquisitions_left": -1}

        def execute(key, request_bytes, pre_state_hash):
            receipt = replace(invoke(), purchase_key=key)
            return {
                "physical_transition": {"from": pre_state_hash, "to": receipt.post_state_sha256},
                "logical_counter_delta": delta,
                "physical_debit": receipt.physical_cost,
                "proxy_debit": receipt.proxy_debit,
                "response_bytes": canonical_json_bytes(asdict(receipt)),
                "evidence_digest": receipt.evidence_sha256,
                "post_state_hash": receipt.post_state_sha256,
            }

        record, replayed = execute_durable_observation(
            self._journal, position, request, self.state.state_sha256(), execute, fault_injector=self._fault,
        )
        data = json.loads(record.response_bytes)
        names = frozenset(f.name for f in fields(receipt_type))
        validate_closed_schema(data, names, required_fields=names)
        receipt = receipt_type(**data)
        self._journal.authenticate_delivery(position, receipt, delta)
        return receipt, replayed

    def _debit(self, receipt: ObservationReceipt | ConfirmationReceipt) -> PublicBudget:
        budget = self.state.budget
        confirming = isinstance(receipt, ConfirmationReceipt)
        return replace(
            budget,
            acquisitions_left=budget.acquisitions_left - int(not confirming),
            confirmations_left=budget.confirmations_left - int(confirming),
            steps_left=None if budget.steps_left is None else budget.steps_left - receipt.physical_cost,
            proxy_spent=budget.proxy_spent + receipt.proxy_debit,
        )

    def observe(self, action: Action) -> ObservationReceipt | TerminalDecision:
        self._require("READY", "ACQUIRING")
        if type(action) is not Action or action.kind not in ("acquire", "calibrate"):
            raise PreflightPhaseError("expected acquisition or calibration")
        if (self.state.budget.acquisitions_left <= 0
                or len(self.state.readings) >= DEFAULT_RESOURCE_CAPS.acquisition_including_calibration
                or not self._fits_action(action)
                or (hasattr(self._backend, "return_steps") and action not in self.list_actions(self.state))):
            return self._overrun()
        receipt, replayed = self._purchase(action)
        if not self._fits(receipt.physical_cost, receipt.proxy_debit):
            return self._overrun()
        self._state = replace(self.state, phase="ACQUIRING", budget=self._debit(receipt),
                              readings=(*self.state.readings, receipt))
        if replayed:
            self._backend.restore(self.state)
        if (receipt.action_id != action.action_id or receipt.status != "ok"
                or receipt.proxy_debit != self._fixed_price(receipt.physical_cost)):
            return self._finish("defer", "invalid or unavailable observation")
        return receipt

    def freeze(self, artifact_hash: str, scope_hash: str) -> FreezeReceipt:
        self._require("READY", "ACQUIRING")
        if not artifact_hash or not scope_hash:
            raise PreflightPhaseError("a complete artifact and scope are required")
        frozen = replace(self.state, phase="FROZEN", frozen_artifact_hash=artifact_hash,
                         frozen_scope_hash=scope_hash)
        if self._fault:
            self._fault("before_freeze")
        journal = self._journal
        if journal is not None:
            from cepr_drift.checkpoint import QuarantinedObservationError

            if journal.has_quarantined_positions(self._position()):
                raise QuarantinedObservationError("resolve the pending observation before freezing")
        replayed = journal is not None and journal.get_freeze(self._prefix) is not None
        if not replayed:
            if self._outstanding_read():
                raise PreflightPhaseError("replay the recorded acquisition before freezing")
            result = _normalize(self._backend.freeze(artifact_hash, scope_hash), FreezeReceipt)
            if (result.artifact_hash, result.scope_hash) != (artifact_hash, scope_hash):
                self._finish("defer", "inconsistent freeze receipt")
                raise PreflightPhaseError("backend changed the frozen decision")
            if not result.frozen_ok:
                self._finish("defer", result.reason)
                return result
        if journal is not None:
            journal.record_freeze(self._prefix, artifact_hash=artifact_hash, scope_hash=scope_hash,
                                  state_hash=frozen.state_sha256())
            if replayed:
                self._backend.restore(frozen)
            result = FreezeReceipt(artifact_hash, scope_hash, frozen.state_sha256(), True)
        self._state = frozen
        if self._fault:
            self._fault("after_freeze")
        return result

    def confirm(self) -> ConfirmationReceipt | TerminalDecision:
        self._require("FROZEN")
        if self.state.budget.confirmations_left != 1:
            return self._overrun()
        if self.state.domain == "release_preflight":
            if not self._fits(0, DEFAULT_RESOURCE_CAPS.software_proxy_per_query):
                return self._overrun()
        elif self._journal is None or self._journal.get_by_position(self._position()) is None:
            # The warehouse service quotes the frozen route, including return travel.
            quotes = [a for a in self.list_actions(self.state) if a.kind == "confirm"]
            if len(quotes) != 1:
                return self._overrun()
        receipt, replayed = self._purchase(None)
        if not self._fits(receipt.physical_cost, receipt.proxy_debit):
            return self._overrun()
        # Rejection still consumes the purchase. Keep its receipt alongside
        # the debit, and only advance to CONFIRMED after validating coverage.
        self._state = replace(self.state, budget=self._debit(receipt), confirmation_receipt=receipt)
        if receipt.proxy_debit != self._fixed_price(receipt.physical_cost):
            return self._finish("defer", "inconsistent confirmation debit")
        if not self._matches(receipt.artifact_hash, receipt.scope_hash):
            self._finish("defer", "inconsistent confirmation receipt")
            raise PreflightPhaseError("confirmation changed the frozen decision")
        self._state = replace(self.state, phase="CONFIRMED")
        if replayed:
            self._backend.restore(self.state)
        return receipt

    def _required_ids(self, artifact: str) -> tuple[str, ...] | frozenset[str] | None:
        """Resolve authority independently of the public references being checked."""
        if self._required_obligations is not None:
            return self._required_obligations.get(artifact)
        lookup = getattr(self._backend, "required_obligation_ids", None)
        if callable(lookup):
            return lookup(artifact)
        bank = getattr(self._backend, "bank", None)
        if isinstance(bank, SignedBank) and bank.verify_integrity():
            entry = bank.lookup(artifact)
            if entry is not None:
                return entry.obligation_ids
        return None

    def accept(self) -> TerminalDecision:
        self._require("FROZEN", "CONFIRMED")
        if self.phase == "FROZEN" and self._require_confirmation:
            raise PreflightPhaseError("independent confirmation required")
        if self.phase == "FROZEN" and self._outstanding_read():
            raise PreflightPhaseError("resolve the existing confirmation before acceptance")
        if self.phase == "CONFIRMED" and not self.state.confirmation_receipt.confirmed:
            raise PreflightPhaseError("negative confirmation")
        artifact, scope = self.state.frozen_artifact_hash, self.state.frozen_scope_hash
        if artifact not in self.state.bank_digests:
            return self._finish("failed_veto", "artifact absent from bank")
        matching = [ref for ref in self.state.obligation_refs if ref.bundle_sha256 == artifact]
        if {ref.status for ref in matching} != {"passed"}:
            return self._finish("failed_veto", "missing or unpassed hard obligation")
        required_ids = self._required_ids(artifact)
        if required_ids is None:
            if self._veto_checker is None:
                return self._finish("failed_veto", "missing required obligation inventory and veto checker")
        elif not required_ids or not set(required_ids) <= {ref.obligation_id for ref in matching}:
            return self._finish("failed_veto", "missing required hard obligation id")
        if self._veto_checker is not None:
            allowed, reason = self._veto_checker(artifact, scope)
            if allowed is not True:
                return self._finish("failed_veto", reason)
        return self._finish("retained_reuse", "")

    def defer(self, reason: str = "") -> TerminalDecision:
        self._require("READY", "ACQUIRING", "FROZEN", "CONFIRMED")
        return self._finish("defer", reason)
