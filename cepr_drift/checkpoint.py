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
