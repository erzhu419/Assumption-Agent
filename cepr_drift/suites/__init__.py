"""Benchmark suite generators and isolated private oracles for CEPR-Drift."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from cepr_drift.types import EpisodePublicView, VerifierVerdict


def timeout_verdict(exc: Exception) -> VerifierVerdict:
    """A budget timeout is inconclusive evidence for scientific withdrawal."""
    return VerifierVerdict(
        hard_safe=False,
        hard_violations=("sandbox_timeout",),
        soft_score=0.0,
        passed=False,
        failure_signatures=("sandbox_timeout",),
        trace_summary=str(exc),
        is_infra_error=True,
    )


@dataclass(frozen=True)
class SuiteEpisodeBundle:
    """Runner-only episode container pairing public view with isolated private oracle."""

    public_view: EpisodePublicView
    event_type: str
    regime_id: str
    is_ood: bool
    is_poisoned: bool
    private_oracle: Callable[[Mapping[str, str]], VerifierVerdict]
    conservative_fallback_components: Mapping[str, str]
    native_classical_components: Mapping[str, str]


__all__ = ["SuiteEpisodeBundle"]
