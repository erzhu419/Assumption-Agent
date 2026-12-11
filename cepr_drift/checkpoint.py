"""Durable per-attempt and completed-episode journal for local proposal replay."""

from __future__ import annotations

from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path

from cepr_drift.proposers import ControlledProposer, LiveCodexProposer, ProposalResponse, ProposerInfraError, ProposerError
from cepr_drift.types import TokenUsage, canonical_sha256


class EpisodeJournal:
    def __init__(self, path, manifest):
        self.path = Path(path) if path else None
        self.manifest = manifest
        self.entries = []
        self.pending_attempts = {}
        self.file = None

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
                if obj.get("kind") == "attempt_usage":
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
                    attempts.append(obj)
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
                raise ProposerInfraError(item["error"], [TokenUsage(**r) for r in item["receipts"]],
                                         item["attempts"], item["unmetered_attempts"], item["cpu_sec"])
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
                self.journal.append({**row, "request_sha256": signature})

            kwargs = {"attempt_key_prefix": (*self.episode_key, proposal), "recorded_attempts": attempts,
                      "attempt_journal_callback": persist_attempt}
        try:
            response = self.backend.propose(request, **kwargs)
        except ProposerError as exc:
            self._record_call({"request_sha256": signature, "error": str(exc), "attempts": exc.attempts,
                               "unmetered_attempts": exc.unmetered_attempts, "cpu_sec": exc.subprocess_cpu_sec,
                               "receipts": [asdict(r) for r in exc.call_receipts]})
            raise
        self._record_call({"request_sha256": signature, "response": asdict(response)})
        return response
