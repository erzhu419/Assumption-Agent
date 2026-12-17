"""Offline Hegel-DQ measurement design, identifiability and preflight tools."""

from .invariance_probe import (
    compute_cross_ratio_invariant,
    crossed_additivity_interaction,
    optical_malus_duhem_quine_check,
)
from .measurement_network import (
    ComparisonEdge,
    MeasurementNetwork,
    crossover_budget,
    local_schur_diagnostic,
    run_phase0_analytic_controls,
)

__all__ = [
    "ComparisonEdge",
    "MeasurementNetwork",
    "audit_causal_chamber",
    "audit_libforsecuse",
    "compute_cross_ratio_invariant",
    "crossed_additivity_interaction",
    "crossover_budget",
    "load_libforsecuse_raw",
    "load_metas_csv",
    "local_schur_diagnostic",
    "optical_malus_duhem_quine_check",
    "run_phase0_analytic_controls",
    "verify_metas",
]


def __getattr__(name):
    """Load archive dependencies on demand and keep the audit runnable via python -m."""
    if name in {"load_libforsecuse_raw", "load_metas_csv", "verify_metas"}:
        from . import libforsecuse_loader

        return getattr(libforsecuse_loader, name)
    if name in {"audit_libforsecuse", "audit_causal_chamber"}:
        from . import real_signal_audit

        return getattr(real_signal_audit, name)
    raise AttributeError(name)
