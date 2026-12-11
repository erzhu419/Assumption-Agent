"""Durable completed-episode journal and local replay of previously paid proposals."""

from __future__ import annotations

from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path

from cepr_drift.proposers import ControlledProposer, ProposalResponse, ProposerInfraError, ProposerError
from cepr_drift.types import TokenUsage, canonical_sha256


class EpisodeJournal:
    def __init__(self, path, manifest):
        self.path = Path(path) if path else None
        self.manifest = manifest
        self.entries = []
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
                row = obj["row"]
                key = (row["arm_name"], row["suite_name"], row["track_name"], row["step_idx"])
                if key in seen:
                    raise ValueError(f"Duplicate completed checkpoint episode {key}")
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

    def __exit__(self, *_):
        if self.file is not None:
            self.file.close()


class ProposalJournal:
    """Rehydrate a partial track using verified responses without reissuing calls."""

    def __init__(self, backend, replay=None):
        self.backend = backend
        self.mode = backend.mode
        self.replay = replay
        self.calls = []

    def propose(self, request):
        signature = canonical_sha256([request.target_components, request.budgeted_context])
        if self.replay is not None:
            if len(self.calls) >= len(self.replay):
                raise ValueError("Checkpoint replay requested an unrecorded proposal")
            item = self.replay[len(self.calls)]
            if item["request_sha256"] != signature:
                raise ValueError("Checkpoint request mismatch while restoring agent state")
            self.calls.append(item)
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
        try:
            response = self.backend.propose(request)
        except ProposerError as exc:
            self.calls.append({"request_sha256": signature, "error": str(exc), "attempts": exc.attempts,
                               "unmetered_attempts": exc.unmetered_attempts, "cpu_sec": exc.subprocess_cpu_sec,
                               "receipts": [asdict(r) for r in exc.call_receipts]})
            raise
        self.calls.append({"request_sha256": signature, "response": asdict(response)})
        return response
