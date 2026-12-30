"""Shared search API. Exact proofs and statistical helpers live in interval and stats."""

from .engine import run_all_arms, run_arm, verify_cuts_against_oracle
from .types import (
    ARM_NAMES, ArenaAdapter, ArmRunResult, BoxBound, BoxSpec, BudgetLedger,
    Candidate, CertStatus, CutLogEntry, EvalResult, OracleArenaAdapter,
    ResourceCutRow, ResourceProofAdapter, Support, ViolationCert,
)

__all__ = [
    "ARM_NAMES", "ArenaAdapter", "ArmRunResult", "BoxBound", "BoxSpec",
    "BudgetLedger", "Candidate", "CertStatus", "CutLogEntry", "EvalResult",
    "OracleArenaAdapter", "ResourceCutRow", "ResourceProofAdapter", "Support",
    "ViolationCert", "run_all_arms", "run_arm", "verify_cuts_against_oracle",
]
