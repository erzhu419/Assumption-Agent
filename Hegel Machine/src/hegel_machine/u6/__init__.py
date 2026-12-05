"""Hegel Machine U6: Budget-Constrained Compositional Revision, Aligned Robust MDL
Relation Revocation, and Calibrated Holdout Certification.

Strictly isolated from sealed Paper-1 U4 and sealed Paper-2 U5 (`src/hegel_machine/u5/`).
Specification: `workflow/01_plan/U6_FROZEN_SPEC_v5.md` (GO_BUILD commit dc3d2f424).
"""

from .u6_manifest import (
    U6_SPEC_VERSION,
    U6_TOL,
    U6_CATALOG_TYPES,
    manifest_sha256,
)

__all__ = [
    "U6_SPEC_VERSION",
    "U6_TOL",
    "U6_CATALOG_TYPES",
    "manifest_sha256",
]
