"""Durable per-attempt and completed-episode journal for local proposal replay."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path

from cepr_drift.live_transport import ATTEMPT_ALLOWANCE, OneResponse, PILOT_MODELS, attests_reserved_tier
from cepr_drift.proposers import (ControlledProposer, LiveCodexProposer, ProposalResponse, ProposerInfraError,
                                  ProposerError, LiveBudgetExhausted, PaidMalformedOutput, CandidateResourceExhaustion,
                                  LiveIntegrityFailure, reconciled_attempt_usage)
from cepr_drift.types import TokenUsage, canonical_sha256


class EpisodeJournal:
    def __init__(self, path, manifest):
        self.path = Path(path) if path else None
        self.manifest = manifest
        self.entries = []
        self.pending_attempts = {}
        self.file = None
        self.live_launches = 0
        self.receipted_spend = 0
        self.reservations = {}
        self.transport_attestations = []
        self.max_live_calls = manifest.get("max_live_calls")
        self.max_spend_proxy = manifest.get("max_spend_proxy")
        self.block_offsets = {}

    @property
    def held_allowance(self):
        return len(self.reservations) * ATTEMPT_ALLOWANCE

    def spend_summary(self):
        return {"live_launches": self.live_launches, "receipted_spend_proxy": self.receipted_spend,
                "unreconciled_usage_attempts": len(self.reservations),
                "unreconciled_reservations_proxy": self.held_allowance,
                "attempt_allowance_proxy": ATTEMPT_ALLOWANCE, "max_live_calls": self.max_live_calls,
                "max_spend_proxy": self.max_spend_proxy}

    def _apply_reservation(self, key, row):
        if key in self.reservations or row["allowance"] != ATTEMPT_ALLOWANCE:
            raise ValueError("Invalid or duplicate live attempt reservation")
        self.live_launches += 1
        self.reservations[key] = row

    def check_launch(self, model, launches, spend_with_reservations):
        if self.reservations:
            raise LiveIntegrityFailure("Previous live launch has an unresolved usage reservation")
        if model not in PILOT_MODELS:
            raise LiveBudgetExhausted("No bounded provider route for this model")
        if self.max_live_calls is None or self.max_spend_proxy is None:
            raise LiveBudgetExhausted("Live call and spend limits are required")
        if launches >= self.max_live_calls:
            raise LiveBudgetExhausted("Live launch cap reached")
        if spend_with_reservations + ATTEMPT_ALLOWANCE > self.max_spend_proxy:
            raise LiveBudgetExhausted("Insufficient proxy allowance for one bounded launch")

    def reserve(self, key, signature, model, reasoning_effort):
        self.check_launch(model, self.live_launches, self.receipted_spend + self.held_allowance)
        if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
            raise LiveBudgetExhausted("A reserved provider reasoning effort is required")
        if (model != self.manifest.get("model", model)
                or reasoning_effort != self.manifest.get("reasoning_effort", reasoning_effort)):
            raise ValueError("Requested tier differs from the checkpoint manifest")
        row = {"kind": "attempt_reservation", "attempt_key": list(key), "request_sha256": signature,
               "model": model, "reasoning_effort": reasoning_effort, "allowance": ATTEMPT_ALLOWANCE}
        self.append(row)
        self._apply_reservation(key, row)
        return OneResponse(model, reasoning_effort, key)

    def settle(self, row):
        key = tuple(row["attempt_key"])
        reservation = self.reservations.get(key)
        if not reservation or reservation["request_sha256"] != row["request_sha256"]:
            raise ValueError("Provider receipt has no matching launch reservation")
        attestation = row.get("transport_attestation")
        if attestation is not None:
            if attestation["attempt_key"] != list(key):
                raise ValueError("Transport attestation belongs to a different reserved attempt")
            self.transport_attestations.append(attestation)
        # No receipt can mean the provider executed the request before disconnect.
        # Keep its entire allowance held, even on an apparent CLI argument error.
        if row["usage"]:
            receipts = [TokenUsage(**usage) for usage in row["usage"]]
            self.receipted_spend += sum(usage.proxy_v2_cost for usage in receipts)
            if (reconciled_attempt_usage(receipts, row.get("usage_conflict"))
                    and attests_reserved_tier(attestation, key, reservation.get("model"),
                                              reservation.get("reasoning_effort"))):
                del self.reservations[key]

    def __enter__(self):
        if self.path is None:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.file.seek(0)
            seen = set()
            while True:
                offset = self.file.tell()
                line = self.file.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    # Writes end with a newline. A killed writer can leave a torn final entry.
                    self.file.truncate(offset)
                    break
                obj = json.loads(line)
                digest = obj.pop("sha256")
                if canonical_sha256(obj) != digest:
                    raise ValueError("Checkpoint checksum mismatch")
                if offset == 0:
                    if obj != self.manifest:
                        raise ValueError("Checkpoint run configuration or fixture manifest differs")
                    continue
                if self.manifest.get("journal_kind") == "live_block_index":
                    if obj.get("kind") == "blocks_ready" and not self.block_offsets:
                        self.block_offsets = obj["offsets"]
                    elif obj.get("kind") == "block_progress" and obj["track"] in self.block_offsets:
                        if obj["offset"] <= self.block_offsets[obj["track"]]:
                            raise ValueError("Block journal offset failed to advance")
                        self.block_offsets[obj["track"]] = obj["offset"]
                    else:
                        raise ValueError("Invalid live block index record")
                    continue
                if obj.get("kind") == "attempt_usage":
                    self.settle(obj)
                    *prefix, proposal, attempt = obj["attempt_key"]
                    attempts = self.pending_attempts[tuple(prefix)][proposal]
                    if attempt != len(attempts) or attempts[-1]["status"] != "unknown_after_crash":
                        raise ValueError("Out-of-order provider receipt")
                    attempts[-1] = obj
                    continue
                if obj.get("kind") == "attempt_reservation":
                    self._apply_reservation(tuple(obj["attempt_key"]), obj)
                    arm, suite, track, step, proposal, attempt = obj["attempt_key"]
                    key = (arm, suite, track, step)
                    if key in seen or (self.pending_attempts and key not in self.pending_attempts):
                        raise ValueError("Attempt record out of episode order")
                    calls = self.pending_attempts.setdefault(key, {})
                    if attempt == 1 and proposal == len(calls):
                        calls[proposal] = []
                    elif not calls or proposal != len(calls) - 1:
                        raise ValueError("Out-of-order checkpoint proposal")
                    attempts = calls[proposal]
                    if attempt != len(attempts) + 1:
                        raise ValueError("Duplicate or out-of-order checkpoint attempt")
                    attempts.append({**obj, "status": "unknown_after_crash", "transcript": "",
                                     "usage": [], "cpu_sec": 0.})
                    continue
                row = obj["row"]
                key = (row["arm_name"], row["suite_name"], row["track_name"], row["step_idx"])
                if key in seen:
                    raise ValueError(f"Duplicate completed checkpoint episode {key}")
                if self.pending_attempts and key not in self.pending_attempts:
                    raise ValueError("Checkpoint episode disagrees with preceding attempts")
                self.pending_attempts.pop(key, None)
                seen.add(key)
                self.entries.append(obj)
            if self.file.tell() == 0 or self.file.seek(0, os.SEEK_END) == 0:
                self.append(self.manifest)
                directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            return self
        except BaseException:
            self.file.close()
            raise

    def append(self, payload):
        if self.file is not None:
            data = {**payload, "sha256": canonical_sha256(payload)}
            self.file.write((json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode())
            self.file.flush()
            os.fsync(self.file.fileno())

    def resume_episode(self, backend, key):
        if self.pending_attempts and key not in self.pending_attempts:
            raise ValueError("Interrupted checkpoint episode differs from the selected stream")
        return ProposalJournal(backend, journal=self, episode_key=key,
                               pending=self.pending_attempts.pop(key, {}))

    def __exit__(self, *_):
        if self.file is not None:
            self.file.close()


def open_run_journal(path, manifest):
    if manifest["mode"] == "live_llm" and len(manifest["tracks"]) > 1:
        return BlockJournal(path, manifest)
    return EpisodeJournal(path, manifest)


class BlockJournal:
    """Lock one seed/tier run while persisting its track histories independently."""
    def __init__(self, path, manifest):
        self.path = Path(path)
        self.manifest = manifest
        self.index = EpisodeJournal(path, {**manifest, "journal_kind": "live_block_index"})
        self.blocks = {}
        self.entries = []
        self.pending_attempts = {}
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.stack.enter_context(self.index)
            tracks = self.manifest["tracks"]
            directory = self.path.with_name(self.path.name + ".blocks")
            sealed = bool(self.index.block_offsets)
            if sealed and set(self.index.block_offsets) != set(tracks):
                raise ValueError("Live block manifest disagrees with selected tracks")
            if sealed and not directory.is_dir():
                raise ValueError("Missing or truncated live block checkpoint directory")
            if not sealed:
                directory.mkdir(exist_ok=True)
            for track in tracks:
                if Path(track).name != track or track in (".", ".."):
                    raise ValueError("Invalid checkpoint track")
                path = directory / (track + ".jsonl")
                if sealed and (not path.is_file() or path.stat().st_size < self.index.block_offsets[track]):
                    raise ValueError(f"Missing or truncated live block checkpoint for {track}")
                child = EpisodeJournal(path, {**self.manifest, "block_track": track})
                self.blocks[track] = self.stack.enter_context(child)
                if not sealed and (child.live_launches or child.entries):
                    raise ValueError("Populated live block without its run index")
                self.entries.extend(child.entries)
                self.pending_attempts.update(child.pending_attempts)
            if not sealed:
                # Every track header and directory entry must survive before the first
                # launch. A lost file from an established run can never become a new block.
                parent = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(parent)
                finally:
                    os.close(parent)
                offsets = {track: child.file.tell() for track, child in self.blocks.items()}
                self.index.append({"kind": "blocks_ready", "offsets": offsets})
                self.index.block_offsets = offsets
            if len(self.pending_attempts) > 1:
                raise ValueError("Multiple interrupted episodes across live blocks")
            arms = self.manifest["arms"]
            self.entries.sort(key=lambda e: (arms.index(e["row"]["arm_name"]),
                                             tracks.index(e["row"]["track_name"]), e["row"]["step_idx"]))
            return self
        except BaseException:
            self.stack.close()
            raise

    def _progress(self, track):
        # Seal the durable block size before returning to the caller. In particular
        # a reservation and its watermark both reach disk before the CLI can launch.
        self.index.append({"kind": "block_progress", "track": track, "offset": self.blocks[track].file.tell()})

    def reserve(self, key, signature, model, reasoning_effort):
        summary = self.spend_summary()
        if summary["unreconciled_usage_attempts"]:
            raise LiveIntegrityFailure("Previous live launch has an unresolved usage reservation")
        self.index.check_launch(model, summary["live_launches"],
                                summary["receipted_spend_proxy"] + summary["unreconciled_reservations_proxy"])
        track = key[2]
        gate = self.blocks[track].reserve(key, signature, model, reasoning_effort)
        self._progress(track)
        return gate

    @property
    def transport_attestations(self):
        return [receipt for child in self.blocks.values() for receipt in child.transport_attestations]

    def append(self, payload):
        track = payload["row"]["track_name"] if "row" in payload else payload["attempt_key"][2]
        self.blocks[track].append(payload)
        self._progress(track)

    def settle(self, row):
        self.blocks[row["attempt_key"][2]].settle(row)

    def resume_episode(self, backend, key):
        if self.pending_attempts and key not in self.pending_attempts:
            raise ValueError("Interrupted checkpoint episode differs from the selected stream")
        return ProposalJournal(backend, journal=self, episode_key=key, pending=self.pending_attempts.pop(key, {}))

    def spend_summary(self):
        summary = self.index.spend_summary()
        summaries = [child.spend_summary() for child in self.blocks.values()]
        for field in ("live_launches", "receipted_spend_proxy", "unreconciled_usage_attempts",
                      "unreconciled_reservations_proxy"):
            summary[field] = sum(child[field] for child in summaries)
        summary["block_files"] = {track: str(child.path.relative_to(self.path.parent))
                                  for track, child in self.blocks.items()}
        return summary

    def __exit__(self, *_):
        self.stack.close()


class ProposalJournal:
    """Rehydrate a partial track using verified responses without reissuing calls."""

    def __init__(self, backend, replay=None, *, journal=None, episode_key=None, pending=None):
        self.backend = backend
        self.mode = backend.mode
        self.replay = replay
        self.calls = []
        self.journal = journal
        self.episode_key = episode_key
        self.pending = pending or {}

    def _record_call(self, item):
        if isinstance(self.backend, LiveCodexProposer):
            item["supports_schema"] = self.backend._supports_schema
        self.calls.append(item)

    def propose(self, request):
        signature = canonical_sha256([request.target_components, request.budgeted_context])
        if self.replay is not None:
            if len(self.calls) >= len(self.replay):
                raise ValueError("Checkpoint replay requested an unrecorded proposal")
            item = self.replay[len(self.calls)]
            if item["request_sha256"] != signature:
                raise ValueError("Checkpoint request mismatch while restoring agent state")
            self.calls.append(item)
            if isinstance(self.backend, LiveCodexProposer):
                self.backend._supports_schema = item["supports_schema"]
            if "error" in item:
                kind = {"budget_exhausted": LiveBudgetExhausted, "paid_malformed_output": PaidMalformedOutput,
                        "candidate_resource_exhaustion": CandidateResourceExhaustion,
                        "provider_transport_outage": ProposerInfraError}[item["failure_category"]]
                exc = kind(item["error"], [TokenUsage(**r) for r in item["receipts"]],
                           item["attempts"], item["unmetered_attempts"], item["cpu_sec"])
                exc.output_bytes, exc.schema_modes = item["output_bytes"], item["schema_modes"]
                raise exc
            data = dict(item["response"])
            data["call_receipts"] = tuple(TokenUsage(**r) for r in data["call_receipts"])
            data["token_usage"] = TokenUsage(**data["token_usage"])
            data["coupled_components"] = tuple(data["coupled_components"])
            if isinstance(self.backend, ControlledProposer):
                self.backend._last_prompt_by_track[request.track_name] = request.budgeted_context
            return ProposalResponse(**data)
        kwargs = {}
        if self.journal is not None and self.mode == "live_llm":
            proposal = len(self.calls)
            attempts = self.pending.pop(proposal, ())
            if any(row["request_sha256"] != signature for row in attempts):
                raise ValueError("Interrupted checkpoint request mismatch")

            def persist_attempt(row):
                row = {**row, "request_sha256": signature}
                self.journal.append(row)
                self.journal.settle(row)

            kwargs = {"attempt_key_prefix": (*self.episode_key, proposal), "recorded_attempts": attempts,
                      "attempt_journal_callback": persist_attempt,
                      "has_unreconciled_usage": lambda: self.journal.spend_summary()["unreconciled_usage_attempts"] > 0,
                      "reserve_attempt": lambda key: self.journal.reserve(key, signature, self.backend.model,
                                                                          self.backend.reasoning_effort)}
        try:
            response = self.backend.propose(request, **kwargs)
        except ProposerError as exc:
            self._record_call({"request_sha256": signature, "error": str(exc), "attempts": exc.attempts,
                               "failure_category": exc.failure_category, "output_bytes": exc.output_bytes,
                               "schema_modes": exc.schema_modes,
                               "unmetered_attempts": exc.unmetered_attempts, "cpu_sec": exc.subprocess_cpu_sec,
                               "receipts": [asdict(r) for r in exc.call_receipts]})
            raise
        self._record_call({"request_sha256": signature, "response": asdict(response)})
        return response


# The active journal has its own header, state machine and accounting. It must
# never infer a purchase from an EpisodeJournal provider attempt.
from base64 import b64decode, b64encode
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
import math
from typing import Any, Mapping

from cepr_drift.preflight import PROTOCOL_NAME, canonical_json_bytes, strict_sha256
from cepr_drift.seal import assert_ancestry_allowed, assert_not_sealed_manifest


class ActiveJournalIntegrityError(ValueError):
    """A record disagrees with the frozen run or a previous transition."""


class QuarantinedObservationError(RuntimeError):
    """The service must reconcile a possibly executed purchase before proceeding."""


ACTIVE_PURCHASE_STATES = ("RESERVED", "EXECUTED_AND_DEBITED", "RESPONSE_COMMITTED", "DELIVERED")


def _require_count(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ActiveJournalIntegrityError("Expected a nonnegative integer position or debit")


def _require_ids(*values: str) -> None:
    if not all(type(value) is str and value for value in values):
        raise ActiveJournalIntegrityError("Active journal identifiers must be nonempty strings")


def _encode_bytes(data: bytes) -> str:
    if type(data) is not bytes:
        raise ActiveJournalIntegrityError("Expected exact request or response bytes")
    return b64encode(data).decode("ascii")


def _journal_line(event: dict[str, Any]) -> bytes:
    return canonical_json_bytes({**event, "sha256": strict_sha256(event)}) + b"\n"


@dataclass(frozen=True)
class ActivePurchasePosition:
    protocol: str
    frozen_manifest_hash: str
    family: str
    fork: str
    arm: str
    budget_position: int

    def __post_init__(self):
        _require_ids(*self.position_key()[:-1])
        _require_count(self.budget_position)
        assert_ancestry_allowed((self.family, self.fork, self.arm), context="active purchase")

    def position_key(self) -> tuple[str, str, str, str, str, int]:
        return self.protocol, self.frozen_manifest_hash, self.family, self.fork, self.arm, self.budget_position

    def compute_purchase_key(self, request_hash: str) -> str:
        _require_ids(request_hash)
        return strict_sha256((*self.position_key(), request_hash))


@dataclass(frozen=True)
class ActivePurchaseRecord:
    purchase_key: str
    position: ActivePurchasePosition
    request_hash: str
    request_bytes_b64: str
    pre_state_hash: str
    state: str
    physical_transition: Any = None
    logical_counter_delta: Any = None
    physical_debit: int = 0
    proxy_debit: int = 0
    response_bytes_b64: str = ""
    evidence_digest: str = ""
    post_state_hash: str = ""
    quarantined: bool = False

    @property
    def request_bytes(self) -> bytes:
        return b64decode(self.request_bytes_b64, validate=True)

    @property
    def response_bytes(self) -> bytes:
        return b64decode(self.response_bytes_b64, validate=True)


_DEBIT_FIELDS = {"physical_transition", "logical_counter_delta", "physical_debit", "proxy_debit"}
_EVENT_FIELDS = {
    "RESERVED": {"position", "request_hash", "request_bytes_b64", "pre_state_hash", "max_proxy_debit"},
    "EXECUTED_AND_DEBITED": _DEBIT_FIELDS,
    "RESPONSE_COMMITTED": {"response_bytes_b64", "evidence_digest", "post_state_hash"},
    "DELIVERED": set(),
}
_PREVIOUS_STATE = dict(zip(ACTIVE_PURCHASE_STATES[1:], ACTIVE_PURCHASE_STATES))


class ActiveObservationJournal:
    """Exclusive, append-only purchase log. Rebuild both indexes from the same validated events."""

    def __init__(self, path, manifest: Mapping[str, Any]):
        self.path = Path(path)
        assert_not_sealed_manifest(manifest, context="active observation journal")
        if manifest.get("protocol", PROTOCOL_NAME) != PROTOCOL_NAME:
            raise ActiveJournalIntegrityError("Wrong active journal protocol")
        self._header = {"journal_kind": "active_observation_v1",
                        "manifest": json.loads(canonical_json_bytes(dict(manifest)))}
        self._file = None
        self._positions = {}
        self._records = {}
        self._pending = {}
        self._limits = {}
        self._freezes = {}
        self._accounting = {}

    def __enter__(self):
        if self._file is not None:
            raise RuntimeError("Journal is already open")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a+b")
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._positions.clear()
            self._records.clear()
            self._pending.clear()
            self._limits.clear()
            self._freezes.clear()
            self._accounting.clear()
            self._restore()
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        if self._file is not None:
            stream, self._file = self._file, None
            stream.close()

    def _restore(self):
        stream = self._file
        stream.seek(0)
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                if not offset and not _journal_line(self._header).startswith(line):
                    raise ActiveJournalIntegrityError("Unrecognized torn journal header")
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            try:
                event = json.loads(line)
                event.pop("sha256")
                if _journal_line(event) != line:
                    raise ActiveJournalIntegrityError("Active journal checksum mismatch")
                if not offset:
                    if canonical_json_bytes(event) != canonical_json_bytes(self._header):
                        raise ActiveJournalIntegrityError("Active journal manifest mismatch")
                elif event.get("kind") == "freeze":
                    self._freeze(event, replay=True)
                elif event.get("kind") == "fork_accounting":
                    self._fork_accounting(event, replay=True)
                else:
                    self._transition(event, replay=True)
            except ActiveJournalIntegrityError:
                raise
            except (ValueError, TypeError, AttributeError, KeyError, QuarantinedObservationError) as exc:
                raise ActiveJournalIntegrityError(f"Invalid active journal record at byte {offset}") from exc

        if stream.seek(0, os.SEEK_END) == 0:
            self._append(self._header)
            directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        for key in self._pending.values():
            self._quarantine_if_pending(key)

    def _require_open(self):
        if self._file is None:
            raise RuntimeError("Active observation journal must be open")

    def _append(self, event):
        self._require_open()
        line = _journal_line(event)
        try:
            self._file.write(line)
            self._file.flush()
            os.fsync(self._file.fileno())
        except BaseException:
            # Never append after an uncertain write until the file has been scanned again.
            self.__exit__()
            raise

    def get_by_position(self, position: ActivePurchasePosition) -> ActivePurchaseRecord | None:
        return self.get_by_key(self._positions.get(position.position_key()))

    def get_by_key(self, purchase_key: str) -> ActivePurchaseRecord | None:
        # Transition and counter payloads can be nested JSON objects.
        return deepcopy(self._records.get(purchase_key))

    def pending_for(self, prefix) -> ActivePurchaseRecord | None:
        return self.get_by_key(self._pending.get(self._validate_prefix(prefix)))

    def authenticate_delivery(self, position, receipt, counter_delta):
        """Check the receipt against the entire durable transition before backend restore."""
        self._require_open()
        record = self.get_by_position(position)
        if (record is None or record.state != "DELIVERED" or record.quarantined
                or record.response_bytes != canonical_json_bytes(asdict(receipt))
                or record.purchase_key != receipt.purchase_key
                or record.logical_counter_delta != counter_delta
                or record.physical_transition != {"from": record.pre_state_hash, "to": receipt.post_state_sha256}
                or record.physical_debit != receipt.physical_cost or record.proxy_debit != receipt.proxy_debit
                or record.evidence_digest != receipt.evidence_sha256
                or record.post_state_hash != receipt.post_state_sha256):
            raise ActiveJournalIntegrityError("response does not match the durable service transition")
        return record

    def _quarantine_if_pending(self, key):
        record = self._records.get(key)
        if record and record.state in ("RESERVED", "EXECUTED_AND_DEBITED"):
            self._records[key] = replace(record, quarantined=True)

    def has_quarantined_positions(self, position: ActivePurchasePosition | None = None) -> bool:
        if position is None:
            return any(self._records[key].quarantined for key in self._pending.values())
        key = self._pending.get(position.position_key()[:-1])
        return key is not None and self._records[key].quarantined

    def total_physical_debits(self) -> int:
        return sum(record.physical_debit for record in self._records.values())

    def total_proxy_debits(self) -> int:
        return sum(record.proxy_debit for record in self._records.values())

    def _check_pending(self, prefix):
        if prefix in self._pending or (isinstance(prefix, str) and self._pending):
            raise QuarantinedObservationError("Unresolved purchase on this fork")

    def _validate_prefix(self, prefix):
        # An opaque key identifies a freeze within this journal's manifest.
        # Use a full prefix to distinguish multiple forks in the same file.
        if type(prefix) is str:
            _require_ids(prefix)
            assert_ancestry_allowed((prefix,), context="active freeze")
            return prefix
        if type(prefix) not in (tuple, list) or len(prefix) != 5:
            raise ActiveJournalIntegrityError("Invalid active position prefix")
        _require_ids(*prefix)
        protocol, manifest_hash, family, fork, arm = prefix
        assert_ancestry_allowed((family, fork, arm), context="active fork")
        expected_hash = self._header["manifest"].get("frozen_manifest_hash", manifest_hash)
        if protocol != PROTOCOL_NAME or manifest_hash != expected_hash:
            raise ActiveJournalIntegrityError("Fork does not match the frozen manifest")
        return tuple(prefix)

    def _reservation(self, key, fields):
        fields = fields.copy()
        limit = fields.pop("max_proxy_debit")
        _require_count(limit)
        position = ActivePurchasePosition(**fields.pop("position"))
        prefix = self._validate_prefix(position.position_key()[:-1])
        _require_ids(fields["pre_state_hash"])
        record = ActivePurchaseRecord(key, position, state="RESERVED", **fields)
        if (sha256(record.request_bytes).hexdigest() != record.request_hash or
                position.compute_purchase_key(record.request_hash) != key):
            raise ActiveJournalIntegrityError("Invalid purchase identity")
        if position.position_key() in self._positions or key in self._records:
            raise ActiveJournalIntegrityError("Occupied budget position")
        self._check_pending(prefix)
        return record

    def _transition(self, event, *, replay=False, reconcile=False) -> ActivePurchaseRecord:
        fields = event.copy()
        state = fields.pop("state")
        key = fields.pop("purchase_key")
        if state not in _EVENT_FIELDS or fields.keys() != _EVENT_FIELDS[state]:
            raise ActiveJournalIntegrityError("Unknown or incomplete purchase transition")
        if state == "RESERVED":
            record = self._reservation(key, fields)
        else:
            old = self._records.get(key)
            if not old or old.state != _PREVIOUS_STATE[state]:
                raise ActiveJournalIntegrityError(f"Out-of-order transition to {state}")
            if old.quarantined and not reconcile:
                raise QuarantinedObservationError("Authoritative service receipt required")
            if state == "EXECUTED_AND_DEBITED":
                _require_count(fields["physical_debit"])
                _require_count(fields["proxy_debit"])
                if self._limits[key] and fields["proxy_debit"] > self._limits[key]:
                    raise ActiveJournalIntegrityError("Debit exceeds reservation")
            elif state == "RESPONSE_COMMITTED":
                _require_ids(fields["evidence_digest"], fields["post_state_hash"])
                b64decode(fields["response_bytes_b64"], validate=True)
                fields["quarantined"] = False
            elif state == "DELIVERED":
                self._check_pending(old.position.position_key()[:-1])
            record = replace(old, state=state, **fields)

        if not replay:
            self._append(event)
        if state == "RESERVED":
            self._positions[record.position.position_key()] = key
            self._limits[key] = event["max_proxy_debit"]
            self._pending[record.position.position_key()[:-1]] = key
        elif state == "RESPONSE_COMMITTED":
            del self._pending[record.position.position_key()[:-1]]
        self._records[key] = record
        return deepcopy(record)

    def reserve(self, position, request_bytes, pre_state_hash, *, max_proxy_debit: int = 0) -> ActivePurchaseRecord:
        encoded = _encode_bytes(request_bytes)
        digest = sha256(request_bytes).hexdigest()
        return self._transition({
            "state": "RESERVED", "purchase_key": position.compute_purchase_key(digest),
            "position": asdict(position), "request_hash": digest, "request_bytes_b64": encoded,
            "pre_state_hash": pre_state_hash, "max_proxy_debit": max_proxy_debit,
        })

    def mark_executed_and_debited(self, purchase_key, *, physical_transition, logical_counter_delta,
                                  physical_debit: int, proxy_debit: int) -> ActivePurchaseRecord:
        return self._transition({
            "state": "EXECUTED_AND_DEBITED", "purchase_key": purchase_key,
            "physical_transition": json.loads(canonical_json_bytes(physical_transition)),
            "logical_counter_delta": json.loads(canonical_json_bytes(logical_counter_delta)),
            "physical_debit": physical_debit, "proxy_debit": proxy_debit,
        })

    def commit_response(self, purchase_key, *, response_bytes: bytes, evidence_digest: str,
                        post_state_hash: str) -> ActivePurchaseRecord:
        return self._transition({
            "state": "RESPONSE_COMMITTED", "purchase_key": purchase_key,
            "response_bytes_b64": _encode_bytes(response_bytes), "evidence_digest": evidence_digest,
            "post_state_hash": post_state_hash,
        })

    def mark_delivered(self, purchase_key) -> ActivePurchaseRecord:
        return self._transition({"state": "DELIVERED", "purchase_key": purchase_key})

    def reconcile_quarantined(self, purchase_key, *, physical_transition, logical_counter_delta,
                              physical_debit: int, proxy_debit: int, response_bytes: bytes,
                              evidence_digest: str, post_state_hash: str) -> ActivePurchaseRecord:
        """Commit an authoritative service response. Delivery still uses the ordinary replay path."""
        old = self._records.get(purchase_key)
        if not old or not old.quarantined:
            raise ActiveJournalIntegrityError("Reconciliation requires a quarantined purchase")
        _require_ids(evidence_digest, post_state_hash)
        response = _encode_bytes(response_bytes)
        debit = {"physical_transition": physical_transition, "logical_counter_delta": logical_counter_delta,
                 "physical_debit": physical_debit, "proxy_debit": proxy_debit}
        if old.state == "RESERVED":
            self._transition({"state": "EXECUTED_AND_DEBITED", "purchase_key": purchase_key,
                              **json.loads(canonical_json_bytes(debit))}, reconcile=True)
        elif canonical_json_bytes(debit) != canonical_json_bytes({k: getattr(old, k) for k in _DEBIT_FIELDS}):
            raise ActiveJournalIntegrityError("Authoritative debit conflicts with recorded debit")
        return self._transition({
            "state": "RESPONSE_COMMITTED", "purchase_key": purchase_key,
            "response_bytes_b64": response, "evidence_digest": evidence_digest,
            "post_state_hash": post_state_hash,
        }, reconcile=True)

    def _freeze(self, event, *, replay=False):
        self._require_open()
        if event.keys() != {"kind", "position_prefix_key", "artifact_hash", "scope_hash", "state_hash"}:
            raise ActiveJournalIntegrityError("Malformed freeze record")
        prefix = self._validate_prefix(event["position_prefix_key"])
        _require_ids(event["artifact_hash"], event["scope_hash"], event["state_hash"])
        self._check_pending(prefix)
        record = {**event, "position_prefix_key": prefix}
        if prefix in self._freezes:
            if replay or self._freezes[prefix] != record:
                raise ActiveJournalIntegrityError("Duplicate or conflicting freeze")
        else:
            if not replay:
                self._append(record)
            self._freezes[prefix] = record
        return record.copy()

    def record_freeze(self, position_prefix_key, *, artifact_hash: str, scope_hash: str,
                      state_hash: str) -> dict[str, Any]:
        return self._freeze({"kind": "freeze", "position_prefix_key": position_prefix_key,
                             "artifact_hash": artifact_hash, "scope_hash": scope_hash, "state_hash": state_hash})

    def get_freeze(self, position_prefix_key) -> dict[str, Any] | None:
        record = self._freezes.get(self._validate_prefix(position_prefix_key))
        return record.copy() if record else None

    def _fork_accounting(self, event, *, replay=False):
        self._require_open()
        if event.keys() != {"kind", "position_prefix_key", "consumed_online_cpu_sec", "worker_cpu_sec",
                            "exhausted", "exhaustion_reason", "purchase_cpu_sec"}:
            raise ActiveJournalIntegrityError("Malformed fork accounting")
        prefix = self._validate_prefix(event["position_prefix_key"])
        total, worker = event["consumed_online_cpu_sec"], event["worker_cpu_sec"]
        exhausted, reason = event["exhausted"], event["exhaustion_reason"]
        charges = event["purchase_cpu_sec"]
        if (type(exhausted) is not bool or type(reason) is not str or bool(reason) != exhausted
                or type(charges) is not dict or any(
                    type(t) not in (int, float) or not 0 <= t < math.inf
                    for t in (total, worker, *charges.values()))):
            raise ActiveJournalIntegrityError("Invalid fork accounting")
        for key in charges:
            purchase = self._records.get(key)
            if (not purchase or purchase.state != "DELIVERED"
                    or purchase.position.position_key()[:-1] != prefix):
                raise ActiveJournalIntegrityError("CPU charge without a matching delivery")
        if worker + sum(charges.values()) > total + 1e-9:
            raise ActiveJournalIntegrityError("CPU components exceed fork total")
        prior = self._accounting.get(prefix)
        record = {**event, "position_prefix_key": prefix, "purchase_cpu_sec": charges.copy()}
        if prior and (total < prior["consumed_online_cpu_sec"] or worker < prior["worker_cpu_sec"]
                      or not prior["purchase_cpu_sec"].items() <= charges.items()
                      or (prior["exhausted"] and reason != prior["exhaustion_reason"])):
            raise ActiveJournalIntegrityError("Fork accounting cannot roll back")
        if not replay and record != prior:
            self._append(record)
        self._accounting[prefix] = record
        return deepcopy(record)

    def record_fork_accounting(self, prefix, *, consumed_online_cpu_sec, exhausted, exhaustion_reason,
                               worker_cpu_sec=0.0, purchase_cpu_sec=None):
        """Cumulative online cost. Per-purchase shares are already included in the total."""
        if purchase_cpu_sec is None:
            previous = self.get_fork_accounting(prefix)
            purchase_cpu_sec = previous["purchase_cpu_sec"] if previous else {}
        return self._fork_accounting({
            "kind": "fork_accounting", "position_prefix_key": prefix,
            "consumed_online_cpu_sec": consumed_online_cpu_sec, "worker_cpu_sec": worker_cpu_sec,
            "exhausted": exhausted, "exhaustion_reason": exhaustion_reason,
            "purchase_cpu_sec": purchase_cpu_sec,
        })

    def get_fork_accounting(self, prefix):
        return deepcopy(self._accounting.get(self._validate_prefix(prefix)))


def execute_durable_observation(journal, position, request_bytes, pre_state_hash, executor, *,
                                fault_injector=None) -> tuple[ActivePurchaseRecord, bool]:
    """Execute once or replay. The service must durably commit by purchase key before returning."""
    def hook(name):
        if fault_injector is not None:
            fault_injector(name)

    journal._require_open()
    if journal.has_quarantined_positions(position):
        raise QuarantinedObservationError("Reconcile this fork before issuing another observation")
    existing = journal.get_by_position(position)
    if existing is not None:
        if (type(request_bytes) is not bytes or existing.request_bytes != request_bytes
                or existing.pre_state_hash != pre_state_hash):
            raise ActiveJournalIntegrityError("Request or pre-state differs at occupied budget position")
        key = existing.purchase_key
        journal._quarantine_if_pending(key)
        journal._check_pending(position.position_key()[:-1])
        if existing.state == "DELIVERED":
            return existing, True
    else:
        journal._check_pending(position.position_key()[:-1])
        hook("before_reserve")
        key = journal.reserve(position, request_bytes, pre_state_hash).purchase_key
        try:
            hook("after_reserve")
            result = executor(key, request_bytes, pre_state_hash)
            hook("before_debit_log")
            journal.mark_executed_and_debited(key, **{name: result[name] for name in _DEBIT_FIELDS})
            hook("after_debit_log")
            journal.commit_response(key, response_bytes=result["response_bytes"],
                                    evidence_digest=result["evidence_digest"], post_state_hash=result["post_state_hash"])
            hook("after_response_commit")
        except BaseException:
            journal._quarantine_if_pending(key)
            raise

    hook("before_deliver")
    delivered = journal.mark_delivered(key)
    hook("after_deliver")
    return delivered, existing is not None
