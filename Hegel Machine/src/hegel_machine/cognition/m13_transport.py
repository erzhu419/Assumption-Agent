"""Public response matching, crossed calibration and selective reverification."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
import math
from typing import Callable, Mapping, Sequence

import numpy as np

from .m11_contracts import canonical_json_hash
from .m13_contracts import (
    AssetRetentionStatus, ContractLifecycle, DecoderContract, ObservationContract,
    PolicyContract, TransportEdge, TransportPermission,
)


def _samples(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite readings")
    return x


@dataclass(frozen=True)
class ResponseSignature:
    """Offset-invariant response measured at known public reference levels."""

    slope: float
    max_residual: float

    def __post_init__(self):
        if (not math.isfinite(self.slope) or self.slope == 0
                or not math.isfinite(self.max_residual) or self.max_residual < 0):
            raise ValueError("Invalid response")

    @classmethod
    def from_readings(cls, levels, readings):
        x, y = _samples(levels), _samples(readings)
        if len(x) != len(y) or np.ptp(x) == 0:
            raise ValueError("Need distinct paired reference levels")
        x, y = x - x.mean(), y - y.mean()
        gain = float((x @ y) / (x @ x))
        return cls(gain, float(np.max(np.abs(y - gain * x))))

    def compatible(self, other: ResponseSignature, tolerance: float) -> bool:
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Invalid response tolerance")
        return (self.slope * other.slope > 0 and
                max(abs(self.slope - other.slope), self.max_residual, other.max_residual) <= tolerance)


@dataclass(frozen=True)
class CrossedEstimate:
    mean: float
    variance: float
    local_variance: float

    def __post_init__(self):
        if not math.isfinite(self.mean) or any(
            not math.isfinite(v) or v < 0 for v in (self.variance, self.local_variance)
        ):
            raise ValueError("Invalid crossed estimate")

    @property
    def advantage(self) -> bool:
        return self.variance < self.local_variance and not math.isclose(
            self.variance, self.local_variance, rel_tol=1e-14
        )

    def bias_squared(self, target: Sequence[float]) -> float:
        return (float(_samples(target).mean()) - self.mean)**2

    def consistent(self, target, *, max_bias_squared: float,
                   expected: ResponseSignature, observed: ResponseSignature,
                   gain_tolerance: float) -> bool:
        if not math.isfinite(max_bias_squared) or max_bias_squared < 0:
            raise ValueError("Invalid bias tolerance")
        return (expected.compatible(observed, gain_tolerance)
                and self.bias_squared(target) <= max_bias_squared)


class CrossedCalibrationEstimator:
    """Independent equal-noise cells of an additive instrument/role model."""

    @staticmethod
    def estimate(bp, aq, ap, *, sigma_squared: float, m: int) -> CrossedEstimate:
        if not math.isfinite(sigma_squared) or sigma_squared < 0 or type(m) is not int or m <= 0:
            raise ValueError("Invalid sample size or variance")
        b, a, anchor = map(_samples, (bp, aq, ap))
        mean = float(b.mean() + a.mean() - anchor.mean())
        variance = sigma_squared * math.fsum(1 / len(x) for x in (b, a, anchor))
        return CrossedEstimate(mean, variance, sigma_squared / m)


@dataclass(frozen=True)
class Binding:
    domain: str  # provenance only
    lens: ObservationContract
    decoder: DecoderContract
    policy: PolicyContract
    response: ResponseSignature

    def key(self):
        return canonical_json_hash([self.lens.digest(), self.decoder.digest(), self.policy.digest(),
                                    self.response.slope, self.response.max_residual], length=64)


def _role_map(source: Mapping, required: Mapping) -> dict[str, str] | None:
    """Prefer equal typed names, then a unique remaining compatible unit."""
    mapping = {k: k for k, unit in required.items() if source.get(k) == unit}
    for role, unit in required.items():
        if role in mapping.values():
            continue
        candidates = [k for k, v in source.items() if k not in mapping and v == unit]
        if len(candidates) != 1:
            return None
        mapping[candidates[0]] = role
    return mapping


class M13TransportRegistry:
    """Keep versioned executable records. Domain names are never match criteria.

    The public control schema describes actions, units and effects. A policy's
    support_envelope declares this schema and the units of its latent roles.
    """

    def __init__(self):
        self._bindings: dict[str, Binding] = {}
        self._edges: dict[str, TransportEdge] = {}
        self._sources: dict[str, tuple[str, str]] = {}
        self._versions: dict[tuple[type, str], tuple[int, str]] = {}

    @staticmethod
    def _versions_of(binding: Binding):
        return {(type(obj), name): (obj.version, obj.digest())
                for obj, name in ((binding.lens, binding.lens.lens_id),
                                  (binding.decoder, binding.decoder.decoder_id),
                                  (binding.policy, binding.policy.policy_id))}

    @property
    def edges(self) -> tuple[TransportEdge, ...]:
        return tuple(self._edges.values())

    @property
    def bindings(self) -> tuple[Binding, ...]:
        return tuple(self._bindings.values())

    def register(self, binding: Binding) -> str:
        lens, decoder, policy = binding.lens, binding.decoder, binding.policy
        if any(c.lifecycle not in (ContractLifecycle.VALIDATED, ContractLifecycle.PROMOTED)
               for c in (lens, decoder, policy)):
            raise ValueError("Only validated contracts are reusable")
        roles = policy.support_envelope.get("roles", {})
        inputs = lens.schema_spec["inputs"]
        if (lens.decoder_id != decoder.decoder_id or not policy.support_envelope.get("control")
                or decoder.dependencies("raw") - {op["out"] for op in lens.protocol_ops}
                or decoder.dependencies("public") - inputs.keys()
                or policy.public_dependencies() - inputs.keys()
                or set(roles) != set(policy.required_latent_roles)
                or _role_map(lens.schema_spec["outputs"], roles) is None):
            raise ValueError("Unbound decoder or incompatible policy schema")
        # A replacement decoder can supersede every dependent pair without
        # imposing a new version on its unchanged protocol or policy.
        versions = self._versions_of(binding)
        for identity, version in versions.items():
            current = self._versions.get(identity)
            if current and current != version and current[0] >= version[0]:
                raise ValueError("Stale or conflicting contract version")
        self._versions.update(versions)
        stale = {key for key, prior in self._bindings.items()
                 if any(self._versions[name] != value
                        for name, value in self._versions_of(prior).items())}
        for key in stale:
            del self._bindings[key]
        for edge_id, sources in self._sources.items():
            if stale.intersection(sources):
                self._edges[edge_id] = replace(
                    self._edges[edge_id], permission=TransportPermission.CANDIDATE,
                    status=AssetRetentionStatus.DORMANT,
                )
        key = binding.key()
        self._bindings[key] = binding
        return key

    def recombine(self, *, target_domain: str, inputs: Mapping, control: Mapping,
                  response: ResponseSignature, error_budget: Mapping[str, float],
                  gain_tolerance: float = 1e-8) -> TransportEdge | None:
        """Retrieve an instrument and a policy independently. No proposer is involved."""
        for left_id, left in sorted(self._bindings.items()):
            schema = left.lens.schema_spec
            if not left.response.compatible(response, gain_tolerance):
                continue
            role_map = _role_map(schema["inputs"], inputs)
            if not role_map or role_map.keys() != schema["inputs"].keys():
                continue
            for right_id, right in sorted(self._bindings.items()):
                # The left instrument supplies the measurement. Only the typed
                # policy interface and allowed operations travel from the right.
                support = right.policy.support_envelope
                if (support["control"] != control
                        or any(inputs.get(k) != right.lens.schema_spec["inputs"][k]
                               for k in right.policy.public_dependencies())):
                    continue
                latent_map = _role_map(schema["outputs"], support["roles"])
                if not latent_map:
                    continue
                ops = {op["op"]: op["op"] for op in left.lens.protocol_ops}
                if not ops.keys() <= set(right.lens.schema_spec["allowed_ops"]):
                    continue
                key = canonical_json_hash([left_id, right_id, target_domain, role_map,
                                           dict(error_budget)], length=64)
                if key not in self._edges:
                    self._edges[key] = TransportEdge(
                        key, left.domain, target_domain, left.lens.lens_id, left.decoder.decoder_id,
                        right.policy.policy_id, role_map, ops, latent_map,
                        (left.decoder.digest(), right.decoder.digest()),
                        TransportPermission.CANDIDATE, error_budget, AssetRetentionStatus.PROVISIONAL,
                    )
                    self._sources[key] = left_id, right_id
                return self._edges[key]
        return None

    def validate(self, edge_id: str, estimate: CrossedEstimate, target, *,
                 observed: ResponseSignature, max_bias_squared: float,
                 gain_tolerance: float = 1e-8) -> TransportEdge:
        """Reject empirical bias exceeding either tolerance or the calibration allocation.

        The target contrasts here must be expressed in the same payoff units as
        eps_calibration. A passing sample is evidence, not a universal guarantee.
        """
        edge = self._edges[edge_id]
        if edge.status == AssetRetentionStatus.DORMANT:
            raise ValueError("A source contract was superseded")
        source = self._bindings[self._sources[edge_id][0]]
        valid = estimate.consistent(
            target, max_bias_squared=max_bias_squared, expected=source.response,
            observed=observed, gain_tolerance=gain_tolerance,
        )
        if valid and math.sqrt(estimate.bias_squared(target)) <= edge.error_budget["eps_calibration"]:
            if edge.status == AssetRetentionStatus.QUARANTINED:
                raise ValueError("Recalibrate under a new version before revalidation")
            edge = replace(edge, permission=TransportPermission.EMPIRICALLY_VALIDATED,
                           status=AssetRetentionStatus.ACTIVE)
        else:
            edge = replace(edge, permission=TransportPermission.CANDIDATE,
                           status=AssetRetentionStatus.QUARANTINED)
        self._edges[edge_id] = edge
        return edge

    def certify(self, edge_id: str, *, action_margin: float) -> TransportEdge:
        """Certification is conditional on the declared conservative error bounds."""
        edge = self._edges[edge_id]
        if (edge.permission != TransportPermission.EMPIRICALLY_VALIDATED
                or not math.isfinite(action_margin) or action_margin <= 2 * edge.total_eps_q()):
            raise ValueError("Insufficient evidence or action margin")
        edge = replace(edge, permission=TransportPermission.CERTIFIED)
        self._edges[edge_id] = edge
        return edge

    def score(self, edge_id: str, public_view: Mapping, telemetry: Mapping) -> dict[str, float]:
        """Run a certified scalar binding and recheck its margin at the new point."""
        edge = self._edges[edge_id]
        if edge.permission != TransportPermission.CERTIFIED or edge.status != AssetRetentionStatus.ACTIVE:
            raise ValueError("Uncertified or inactive transport")
        left, right = (self._bindings[k] for k in self._sources[edge_id])
        source_view = {k: public_view[v] for k, v in edge.role_map_u.items()}
        z, variance, valid = left.decoder.decode(source_view, telemetry)
        if not valid or len(edge.latent_map_r) != 1:
            raise ValueError("Invalid scalar decoding")
        role = next(iter(edge.latent_map_r.values()))
        scores = right.policy.action_scores(public_view, {role: z}, {role: variance})
        ordered = sorted(scores.values(), reverse=True)
        if len(ordered) < 2 or ordered[0] - ordered[1] <= 2 * edge.total_eps_q():
            raise ValueError("Insufficient deployment margin")
        return scores


class M13DependencyBlanket:
    """Directed dependencies with dormant routes retained for guard edits.

    Nodes are version-qualified public identifiers. A guard determines whether
    its routed obligation is live. All other edges are unconditional.
    """

    def __init__(self):
        self._children: dict[str, set[str]] = defaultdict(set)
        self._guards: dict[str, bool] = {}
        self._routes: dict[str, str] = {}
        self._obligations: set[str] = set()
        self._quarantined: set[str] = set()

    def add_dependency(self, parent: str, child: str):
        self._children[parent].add(child)

    def add_binding(self, instrument: str, calibration: str, decoder: str, latent_role: str,
                    policy: str, obligation: str, *, protocol: str | None = None):
        chain = (instrument, calibration, decoder, latent_role, policy, obligation)
        for parent, child in zip(chain, chain[1:]):
            self.add_dependency(parent, child)
        if protocol is not None:
            self.add_dependency(protocol, decoder)
        self._obligations.add(obligation)

    def add_route(self, guard: str, obligation: str, *, active: bool):
        if obligation in self._routes and self._routes[obligation] != guard:
            raise ValueError("Register a combined guard for a multiply guarded obligation")
        if guard in self._guards and self._guards[guard] != active:
            raise ValueError("Inconsistent guard state")
        self._guards[guard] = active
        self._routes[obligation] = guard
        self.add_dependency(guard, obligation)
        self._obligations.add(obligation)

    def _enabled(self, node, updates):
        guard = self._routes.get(node)
        return guard is None or updates.get(guard, self._guards[guard])

    def _reachable(self, changed, *, guard_updates=None) -> set[str]:
        """Reachability in the union of old and prospective active routes."""
        updates = guard_updates or {}
        if updates.keys() - self._guards.keys():
            raise ValueError("Unknown guard")
        pending = list(changed) + [g for g, v in updates.items() if v != self._guards[g]]
        seen = set()
        while pending:
            node = pending.pop()
            if node in seen or not (self._enabled(node, {}) or self._enabled(node, updates)):
                continue
            seen.add(node)
            pending.extend(self._children.get(node, ()))
        return seen

    def compute_impacted_set(self, changed, *, guard_updates=None) -> set[str]:
        return self._reachable(changed, guard_updates=guard_updates) & self._obligations

    def quarantine(self, node: str, previous: Mapping) -> dict:
        """Revoke a versioned source and invalidate its dependent obligations."""
        self._quarantined.add(node)
        return self.reverify({node}, previous, lambda _: False)

    def live_dependents(self, node: str) -> set[str]:
        """Exclude all descendants of revoked sources, including late evidence."""
        return self._reachable({node}) - self._reachable(self._quarantined) - {node}

    def reverify(self, changed, previous: Mapping, verify: Callable, *, guard_updates=None) -> dict:
        """Apply selective invalidation and commit new guard states after verification."""
        updates = guard_updates or {}
        impacted = self.compute_impacted_set(changed, guard_updates=updates)
        result = {k: verify(k) if k in impacted or k not in previous else previous[k]
                  for k in sorted(self._obligations) if self._enabled(k, updates)}
        self._guards.update(updates)
        return result

    def verify_blanket_parity_with_full_reverify(
        self, changed, previous: Mapping, verify: Callable, *, guard_updates=None,
    ) -> bool:
        """Compare every reused or refreshed verdict with a fresh full pass."""
        selective = deepcopy(self).reverify(changed, previous, verify, guard_updates=guard_updates)
        full = {k: verify(k) for k in sorted(self._obligations)
                if self._enabled(k, guard_updates or {})}
        return selective == full
