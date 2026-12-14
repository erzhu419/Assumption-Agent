"""Typed transfers, composition of their guarantees and cross-layer checks."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable

from .contracts import (
    CommutativityStatus,
    KleeneGuard,
    KleeneValue,
    PermissionTier,
    SupportEnvelope,
    WormholeKind,
)


def support_class(support: SupportEnvelope, features: dict[str, Any]) -> str:
    """An unspecified envelope is unrestricted. A learned envelope requires its observables."""
    numeric = support.observed_numeric_bounds.keys() | support.gray_zone_bounds.keys()
    categorical = support.observed_categorical_values
    if not (numeric or categorical or support.positive_witness_digests or support.negative_witness_digests):
        return "IN_SUPPORT"
    for key in numeric:
        value = features.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            return "OUT_OF_SUPPORT"
    if any(not isinstance(features.get(key), (str, bool)) for key in categorical):
        return "OUT_OF_SUPPORT"
    return support.classify(features)


@dataclass
class WormholeBridge:
    """A transfer needs a grounded source, an independent bridge claim and an active guard."""

    bridge_id: str
    kind: WormholeKind
    source_id: str
    target_id: str
    bridge_claim_id: str
    role_mapping: dict[str, str] = field(default_factory=dict)
    guard: KleeneGuard = field(default_factory=KleeneGuard)
    support: SupportEnvelope = field(default_factory=SupportEnvelope)
    hop_error: float = 0.0
    lipschitz_amp: float = 1.0
    postcondition_contract: dict[str, Any] = field(default_factory=dict)
    permission_tier: PermissionTier = PermissionTier.RETRIEVE_CANDIDATE
    active: bool = True

    def __post_init__(self) -> None:
        if not self.bridge_claim_id or self.bridge_claim_id in (self.source_id, self.target_id):
            raise ValueError("A transfer requires its own bridge proposition")
        _check_bound(self.hop_error)
        _check_bound(self.lipschitz_amp)

    def is_active(self, features: dict[str, Any]) -> bool:
        """Check local applicability G_w. The proof projection checks the premises."""
        return (
            self.active
            and self.guard.evaluate(features) == KleeneValue.TRUE
            and support_class(self.support, features) == "IN_SUPPORT"
        )


@dataclass
class HorizontalBridge(WormholeBridge):
    kind: WormholeKind = field(default=WormholeKind.HORIZONTAL, init=False)


@dataclass
class VerticalLens(WormholeBridge):
    kind: WormholeKind = field(default=WormholeKind.VERTICAL, init=False)


@dataclass
class DiagonalInquiryTemplate(WormholeBridge):
    kind: WormholeKind = field(default=WormholeKind.DIAGONAL, init=False)


def _check_bound(value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError("Bounds must be finite and nonnegative")


def compose_non_transitive_error(e0: float, hops: list[tuple[float, float]]) -> float:
    """Fold (hop_error, lipschitz_amp) pairs in travel order, including the initial error."""
    _check_bound(e0)
    error = float(e0)
    for epsilon, amp in hops:
        _check_bound(epsilon)
        _check_bound(amp)
        error = max(1.0, amp) * error + epsilon
    return error


def effective_chain_permission(
    source_permission: PermissionTier,
    bridges: list[WormholeBridge],
    e0: float,
    target_tolerance: float,
    *,
    features: dict[str, Any] | None = None,
) -> PermissionTier:
    """Cap an otherwise proven transfer at its weakest hop, or retrieval on loss of applicability."""
    _check_bound(target_tolerance)
    error = compose_non_transitive_error(e0, [(w.hop_error, w.lipschitz_amp) for w in bridges])
    if error > target_tolerance or any(not w.is_active(features or {}) for w in bridges):
        return PermissionTier.RETRIEVE_CANDIDATE
    return min([source_permission, *(w.permission_tier for w in bridges)])


def compose_postconditions(
    bridges: list[WormholeBridge],
    *,
    initial: Any = None,
    apply: Callable[[Any, dict[str, Any]], Any] | None = None,
) -> Any:
    """Fold domain-specific guarantees as E_k(...E_1(initial)), or return the ordered contracts."""
    contracts = tuple(deepcopy(w.postcondition_contract) for w in bridges)
    if apply is None:
        return contracts
    value = initial
    for contract in contracts:
        value = apply(value, contract)
    return value


def evaluate_commuting_square(
    p1_out: Any,
    p2_out: Any,
    tol: float,
    comparable: bool = True,
    enough_samples: bool = True,
    *,
    distance: Callable[[Any, Any], float] | None = None,
) -> tuple[CommutativityStatus, dict[str, Any]]:
    """Compare external observations with a task metric, defaulting to absolute or discrete distance."""
    _check_bound(tol)
    details: dict[str, Any] = {"tolerance": tol}
    if not comparable:
        return CommutativityStatus.INCOMPARABLE, details
    if not enough_samples or p1_out is None or p2_out is None:
        return CommutativityStatus.UNRESOLVED, details
    if distance is not None:
        gap = distance(p1_out, p2_out)
    elif type(p1_out) in (int, float) and type(p2_out) in (int, float):
        gap = abs(p1_out - p2_out)
    else:
        gap = float(p1_out != p2_out)
    if not math.isfinite(gap):
        return CommutativityStatus.UNRESOLVED, details
    _check_bound(gap)
    details["distance"] = gap
    if gap <= tol:
        return CommutativityStatus.COMMUTES, details

    # The discrepancy challenges path compatibility without refuting either path alone.
    details["obligation"] = {
        "kind": "discover_cross_layer_predicate",
        "path_outputs": deepcopy([p1_out, p2_out]),
        "distance": gap,
        "tolerance": tol,
        "goal": "Find a predicate under which both paths agree within tolerance on held-out squares.",
    }
    return CommutativityStatus.VIOLATED, details


# Phase 1A build-plan names for the same operations.
compose_error_bound = compose_non_transitive_error
check_commutativity_square = evaluate_commuting_square
