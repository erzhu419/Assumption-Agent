"""2D Recursive Hegel Machine (RHT-2D) package."""

from rht_2d.contracts import (
    AmortizationReceipt,
    Artifact,
    ArtifactHealth,
    ArtifactHealthState,
    ArtifactIncident,
    ArtifactKey,
    CalCertificate,
    ClaimContract,
    ClaimKind,
    CommutativityStatus,
    ControlObservation,
    CounterexampleRecord,
    DecisionEvidence,
    DecisionLoss,
    DecisionProof,
    DecodeCommitment,
    DecoderCandidate,
    EpisodeOutcome,
    EpisodePublicView,
    EvidenceRef,
    EvidenceStatus,
    ExecutionReceipt,
    ExecutionScope,
    GuardClause,
    InteractiveArena,
    KleeneGuard,
    KleeneValue,
    LocalBinding,
    ObservationMap,
    OptionStats,
    PendingInquiryUpgrade,
    PermissionTier,
    ProbeResult,
    ReplayResult,
    ReplicaSandbox,
    ScaleMap,
    ShadowRepresentationCandidate,
    SupportEnvelope,
    TaskView,
    WithdrawalReceipt,
    WormholeKind,
    canonical_json,
    canonical_sha256,
)
from rht_2d.health import ArtifactHealthRegistry

__all__ = [
    "AmortizationReceipt",
    "Artifact",
    "ArtifactHealth",
    "ArtifactHealthRegistry",
    "ArtifactHealthState",
    "ArtifactIncident",
    "ArtifactKey",
    "CalCertificate",
    "ClaimContract",
    "ClaimKind",
    "CommutativityStatus",
    "ControlObservation",
    "CounterexampleRecord",
    "DecisionEvidence",
    "DecisionLoss",
    "DecisionProof",
    "DecodeCommitment",
    "DecoderCandidate",
    "EpisodeOutcome",
    "EpisodePublicView",
    "EvidenceRef",
    "EvidenceStatus",
    "ExecutionReceipt",
    "ExecutionScope",
    "GuardClause",
    "InteractiveArena",
    "KleeneGuard",
    "KleeneValue",
    "LocalBinding",
    "ObservationMap",
    "OptionStats",
    "PendingInquiryUpgrade",
    "PermissionTier",
    "ProbeResult",
    "ReplayResult",
    "ReplicaSandbox",
    "ScaleMap",
    "ShadowRepresentationCandidate",
    "SupportEnvelope",
    "TaskView",
    "WithdrawalReceipt",
    "WormholeKind",
    "canonical_json",
    "canonical_sha256",
    "CodexAccountPool",
    "RHT2DEngine",
    "run_ablation_suite",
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
    if name in ("run_ablation_suite", "run_stream", "run_synergy_suite"):
        from . import runner
        return getattr(runner, name)
    raise AttributeError(name)
