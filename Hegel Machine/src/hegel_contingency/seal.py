"""Canonical identifier for a frozen decision stack. No confirmation data here."""
from dataclasses import dataclass
import hashlib
import json
import re

PARTS = frozenset(("backbone", "sensors", "features", "prior", "thresholds",
                   "physical_support", "operational_envelope", "lattice", "verifier",
                   "guard", "arbitration", "recovery", "fallback", "tracker",
                   "latency_model", "rng_contract"))


@dataclass(frozen=True, slots=True)
class PolicySeal:
    track: str
    code_commit: str
    components: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if self.track not in ("P", "S", "N") or not re.fullmatch("[0-9a-f]{40}", self.code_commit):
            raise ValueError("track and complete git SHA required")
        pairs = tuple(sorted((k, digest) for k, digest in self.components))
        if len(pairs) != len(PARTS) or {k for k, _ in pairs} != PARTS:
            raise ValueError("missing, duplicate or unknown stack component")
        if not all(re.fullmatch("[0-9a-f]{64}", d) for _, d in pairs):
            raise ValueError("expected lowercase SHA-256 for each component")
        object.__setattr__(self, "components", pairs)

    def digest(self):
        data = {"schema": "policy/1", "track": self.track, "git": self.code_commit,
                "parts": dict(self.components)}
        return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",",":"),
                                         allow_nan=False).encode()).hexdigest()
