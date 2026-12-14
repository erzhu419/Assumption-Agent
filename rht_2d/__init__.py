"""2D Recursive Hegel Machine (RHT-2D) package."""

from rht_2d.contracts import (
    ClaimContract,
    ClaimKind,
    CommutativityStatus,
    CounterexampleRecord,
    EpisodeOutcome,
    EpisodePublicView,
    EvidenceStatus,
    ExecutionReceipt,
    GuardClause,
    InteractiveArena,
    KleeneGuard,
    KleeneValue,
    ObservationMap,
    PermissionTier,
    ProbeResult,
    ReplayResult,
    ReplicaSandbox,
    ScaleMap,
    SupportEnvelope,
    TaskView,
    WithdrawalReceipt,
    WormholeKind,
    canonical_json,
    canonical_sha256,
)

__all__ = [
    "ClaimContract",
    "ClaimKind",
    "CommutativityStatus",
    "CounterexampleRecord",
    "EpisodeOutcome",
    "EpisodePublicView",
    "EvidenceStatus",
    "ExecutionReceipt",
    "GuardClause",
    "InteractiveArena",
    "KleeneGuard",
    "KleeneValue",
    "ObservationMap",
    "PermissionTier",
    "ProbeResult",
    "ReplayResult",
    "ReplicaSandbox",
    "ScaleMap",
    "SupportEnvelope",
    "TaskView",
    "WithdrawalReceipt",
    "WormholeKind",
    "canonical_json",
    "canonical_sha256",
    "CodexAccountPool",
    "RHT2DEngine",
    "run_stream",
    "run_synergy_suite",
]


def __getattr__(name):
    # Avoid loading the CLI in advance of python -m, or in sandbox workers.
    if name == "CodexAccountPool":
        from .llm import CodexAccountPool
        return CodexAccountPool
    if name == "RHT2DEngine":
        from .engine import RHT2DEngine
        return RHT2DEngine
    if name in ("run_stream", "run_synergy_suite"):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(name)
