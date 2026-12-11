"""CEPR-Drift: Jacobian-free contract-driven Hegel Machine and continual drift benchmark."""

from cepr_drift.types import (
    CostLedgerEntry,
    DependencyBlanket,
    EpisodePublicView,
    EpisodeRecord,
    GuardClause,
    HypothesisNode,
    LogicalGuard,
    ObservableContext,
    ProbeReceipt,
    SupportEnvelope,
    SupportResult,
    TokenUsage,
    VerifierVerdict,
    WithdrawalTicket,
)

__all__ = [
    "CostLedgerEntry",
    "DependencyBlanket",
    "EpisodePublicView",
    "EpisodeRecord",
    "GuardClause",
    "HypothesisNode",
    "LogicalGuard",
    "ObservableContext",
    "ProbeReceipt",
    "SupportEnvelope",
    "SupportResult",
    "TokenUsage",
    "VerifierVerdict",
    "WithdrawalTicket",
    "FlatArchiveSymmetricAgent",
    "SelectiveFlatArchiveAgent",
    "HegelCEPREngine",
    "MonolithicHelperAgent",
    "NativeClassicalAgent",
    "TraceEvoHarnessAgent",
    "run_benchmark",
]


def __getattr__(name: str):
    """Keep the planning solver import optional when only the public types are used."""
    if name == "run_benchmark":
        from cepr_drift.runner import run_benchmark

        return run_benchmark
    if name in {
        "SelectiveFlatArchiveAgent", "FlatArchiveSymmetricAgent", "HegelCEPREngine", "MonolithicHelperAgent",
        "NativeClassicalAgent", "TraceEvoHarnessAgent",
    }:
        from cepr_drift import engine

        return getattr(engine, name)
    raise AttributeError(name)
