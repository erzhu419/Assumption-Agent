"""Hegel Machine U5 — Bounded-Resource Living-Tree Grounding & Sublation of Uncertain External Priors."""

from .u5_manifest import (
    DEFAULT_U5_BUDGET,
    PriorHeritagePackage,
    PriorRelationIR,
    PriorTemplateIR,
    U5_PRIMARY_ARMS,
    U5_SECONDARY_ARMS,
    U5_STRESS_REGIMES,
    U5BudgetConfig,
    U5ResourceLedger,
    manifest_dict,
    manifest_sha256,
)
from .u5_runner import run_single_lineage_arm, run_u5_suite

__all__ = [
    "DEFAULT_U5_BUDGET",
    "PriorHeritagePackage",
    "PriorRelationIR",
    "PriorTemplateIR",
    "U5_PRIMARY_ARMS",
    "U5_SECONDARY_ARMS",
    "U5_STRESS_REGIMES",
    "U5BudgetConfig",
    "U5ResourceLedger",
    "manifest_dict",
    "manifest_sha256",
    "run_single_lineage_arm",
    "run_u5_suite",
]
