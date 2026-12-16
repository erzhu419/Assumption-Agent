"""Public response matching, crossed calibration and selective reverification."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
import math
from statistics import NormalDist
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
    """Additive instrument/role contrast of three estimated cell means."""

    @staticmethod
    def estimate_correlated(means, cov_matrix, local_variance: float) -> CrossedEstimate:
        """Use the covariance of the means, including any shared observations."""
        values = _samples(means)
        cov = np.asarray(cov_matrix, dtype=float)
        if (values.shape != (3,) or cov.shape != (3, 3) or not np.isfinite(cov).all()
                or not np.allclose(cov, cov.T, rtol=1e-12, atol=0)):
            raise ValueError("Expected three means and their finite symmetric covariance")
        # Permit rounding error in a singular covariance, e.g. a reused anchor.
        tol = 16 * np.finfo(float).eps * np.max(np.abs(cov))
        if np.any(cov.diagonal() < 0) or np.linalg.eigvalsh(cov).min() < -tol:
            raise ValueError("Covariance must be positive semidefinite")
        w = np.array([1, 1, -1])
        # Sum the signed terms of w.T @ cov @ w without losing small terms
        # to cancellation between shared measurements.
        variance = math.fsum((np.outer(w, w) * cov).flat)
        return CrossedEstimate(math.fsum(w * values), max(0.0, variance), local_variance)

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

    def __init__(self, blanket: M13DependencyBlanket | None = None,
                 verified_map: Mapping[str, bool] | None = None):
        self._bindings: dict[str, Binding] = {}
        self._edges: dict[str, TransportEdge] = {}
        self._sources: dict[str, tuple[str, str]] = {}
        self._versions: dict[tuple[type, str], tuple[int, str]] = {}
        self._blanket = blanket
        self._verified = verified_map
        self._rejected_pairs: set[tuple[str, str]] = set()
        self._calibration_bounds: dict[str, float] = {}
        # A transaction can test an edge repeatedly, then supersede its sources.
        # Keep the worst observation separately from the latest usable bound.
        self._rollback_bounds: dict[str, float] | None = None
        self._validations = 0
        self._posterior_ids: dict[str, str] = {}
        self._invalidated_posteriors: set[str] = set()

    @staticmethod
    def _versions_of(binding: Binding):
        return {(type(obj), name): (obj.version, obj.digest())
                for obj, name in ((binding.lens, binding.lens.lens_id),
                                  (binding.decoder, binding.decoder.decoder_id),
                                  (binding.policy, binding.policy.policy_id))}

    @property
    def edges(self) -> tuple[TransportEdge, ...]:
        return tuple(self._edges.values())

    def _versions_current(self, versions) -> bool:
        for identity, version in versions.items():
            current = self._versions.get(identity)
            if current and current != version and current[0] >= version[0]:
                return False
        return True

    @property
    def bindings(self) -> tuple[Binding, ...]:
        return tuple(self._bindings.values())

    def _rejected(self, left_id: str, right_id: str) -> bool:
        if not self._rejected_pairs:
            return False
        left, right = self._bindings[left_id], self._bindings[right_id]
        return ((left_id, right_id) in self._rejected_pairs or
                (left.decoder.digest(), right.policy.digest()) in self._rejected_pairs)

    def is_eligible(self, key: str) -> bool:
        """Check a validated binding against current verification and rejection records."""
        if key not in self._bindings or self._rejected(key, key):
            return False
        # A standalone registry accepts only validated contracts at registration.
        verified = {key: True} if self._verified is None else self._verified
        if self._blanket is None:
            return verified.get(key) is True
        return self._blanket.is_eligible(key, verified)

    def is_pair_eligible(self, left_id: str, right_id: str) -> bool:
        return (self.is_eligible(left_id) and self.is_eligible(right_id)
                and not self._rejected(left_id, right_id))

    def allows_candidate(self, binding: Binding) -> bool:
        """A proposal may combine new sources but cannot relabel a rejected pair."""
        key = binding.key()
        if key in self._bindings:
            return self.is_eligible(key)
        if (binding.decoder.digest(), binding.policy.digest()) in self._rejected_pairs:
            return False
        if not self._versions_current(self._versions_of(binding)):
            return False
        if self._blanket is not None:
            for node in (key, binding.lens.digest(), binding.decoder.digest(), binding.policy.digest()):
                if not self._blanket.is_eligible(node, {node: True}):
                    return False
        return True

    def _revoked(self, node):
        return (node in self._invalidated_posteriors
                or (node is not None and self._blanket is not None
                    and not self._blanket.is_eligible(node, {node: True})))

    def edge_sources(self, edge_id: str) -> tuple[Binding, Binding]:
        """Resolve the original source versions without reselecting by name."""
        left_id, right_id = self._sources[edge_id]
        if not self.is_pair_eligible(left_id, right_id) or self._revoked(edge_id):
            raise ValueError("Ineligible or superseded transport sources")
        return self._bindings[left_id], self._bindings[right_id]

    def _reject_pair(self, edge_id: str):
        """Quarantine all existing variants and forbid new budget or domain aliases."""
        left_id, right_id = self._sources[edge_id]
        self._rejected_pairs.add((left_id, right_id))
        self._rejected_pairs.add((self._bindings[left_id].decoder.digest(),
                                  self._bindings[right_id].policy.digest()))
        for key, (left, right) in self._sources.items():
            if left in self._bindings and right in self._bindings and self._rejected(left, right):
                self._edges[key] = replace(
                    self._edges[key], permission=TransportPermission.CANDIDATE,
                    status=AssetRetentionStatus.QUARANTINED,
                )
                self._calibration_bounds.pop(key, None)

    def register(self, binding: Binding, *, on_scan: Callable[[str], None] | None = None) -> str:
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
        if not self._versions_current(versions):
            raise ValueError("Stale or conflicting contract version")
        replacing = any(k in self._versions and self._versions[k] != v for k, v in versions.items())
        self._versions.update(versions)
        stale = set()
        if replacing:
            for key, prior in self._bindings.items():
                if on_scan is not None:
                    on_scan(key)
                if not self._versions_current(self._versions_of(prior)):
                    stale.add(key)
        for key in stale:
            del self._bindings[key]
        for edge_id, sources in self._sources.items():
            if (stale.intersection(sources)
                    and self._edges[edge_id].status != AssetRetentionStatus.QUARANTINED):
                self._edges[edge_id] = replace(
                    self._edges[edge_id], permission=TransportPermission.CANDIDATE,
                    status=AssetRetentionStatus.DORMANT,
                )
                self._calibration_bounds.pop(edge_id, None)
        key = binding.key()
        self._bindings[key] = binding
        if self._blanket is not None:
            self._blanket.add_obligation(key, (lens.digest(), decoder.digest(), policy.digest()))
        return key

    def recombine(self, *, target_domain: str, inputs: Mapping, control: Mapping,
                  response: ResponseSignature, error_budget: Mapping[str, float],
                  gain_tolerance: float = 1e-8, instrument_id: str | None = None,
                  on_scan: Callable[[str], None] | None = None) -> TransportEdge | None:
        """Retrieve an instrument and a policy independently. No proposer is involved."""
        for left_id, left in sorted(self._bindings.items()):
            if on_scan is not None:
                on_scan(left_id)
            if not self.is_eligible(left_id) or (instrument_id is not None
                                                 and left.decoder.instrument_id != instrument_id):
                continue
            schema = left.lens.schema_spec
            if not left.response.compatible(response, gain_tolerance):
                continue
            role_map = _role_map(schema["inputs"], inputs)
            if not role_map or role_map.keys() != schema["inputs"].keys():
                continue
            for right_id, right in sorted(self._bindings.items()):
                if on_scan is not None:
                    on_scan(right_id)
                if not self.is_eligible(right_id) or self._rejected(left_id, right_id):
                    continue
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
                    if self._blanket is not None:
                        self._blanket.add_dependency(left_id, key)
                        self._blanket.add_dependency(right_id, key)
                return self._edges[key]
        return None

    def invalidate_posterior(self, posterior_id: str) -> None:
        """Permanently retire certificates derived from this evidence revision."""
        self._invalidated_posteriors.add(posterior_id)
        # Implicit calibrations reach edges through the decoder and its binding.
        affected = set()
        if self._blanket is not None:
            affected = self._blanket._reachable({posterior_id})
            self._blanket.quarantine(posterior_id, {})
        for key, edge in self._edges.items():
            if key in affected or self._posterior_ids.get(key) == posterior_id:
                self._edges[key] = replace(edge, permission=TransportPermission.CANDIDATE,
                                           status=AssetRetentionStatus.QUARANTINED)

    def _check_posterior(self, posterior_id, *required):
        if (any(value is not None and value != posterior_id for value in required)
                or self._revoked(posterior_id)):
            raise ValueError("Stale posterior certificate")

    def validate(self, edge_id: str, estimate: CrossedEstimate, target, *,
                 observed: ResponseSignature, max_bias_squared: float,
                 gain_tolerance: float = 1e-8, target_variance: float = 0.,
                 covariance: float = 0., posterior_id: str | None = None) -> TransportEdge:
        """Test empirical compatibility and retain a separate certification bound.

        The target is fixed by default. For a noisy target use the variance
        of the paired difference. Under Gaussian errors, assigning test k
        alpha = 0.05 / (k * (k + 1)) bounds the family error by 5% over all
        validations in this registry. This union bound allows correlated tests.
        """
        edge = self._edges[edge_id]
        source, _ = self.edge_sources(edge_id)
        self._check_posterior(posterior_id)
        if (not math.isfinite(target_variance) or target_variance < 0
                or not math.isfinite(covariance)
                or abs(covariance) > (1 + 1e-12) * math.sqrt(estimate.variance) * math.sqrt(target_variance)):
            raise ValueError("Invalid target variance or covariance")
        diff_var = max(0., estimate.variance + target_variance - 2 * covariance)
        valid = estimate.consistent(
            target, max_bias_squared=max_bias_squared, expected=source.response,
            observed=observed, gain_tolerance=gain_tolerance,
        )
        self._validations += 1
        bias = math.sqrt(estimate.bias_squared(target))
        if not valid or bias > edge.error_budget["eps_calibration"]:
            self._reject_pair(edge_id)
            return self._edges[edge_id]
        k = self._validations
        z_crit = -NormalDist().inv_cdf(0.025 / (k * (k + 1)))
        bound = bias + z_crit * math.sqrt(diff_var)
        self._calibration_bounds[edge_id] = bound
        if self._rollback_bounds is not None:
            self._rollback_bounds[edge_id] = max(bound, self._rollback_bounds.get(edge_id, 0.))
        if posterior_id is None:
            self._posterior_ids.pop(edge_id, None)
        else:
            self._posterior_ids[edge_id] = posterior_id
        self._edges[edge_id] = replace(edge, permission=TransportPermission.EMPIRICALLY_VALIDATED,
                                       status=AssetRetentionStatus.ACTIVE)
        return self._edges[edge_id]

    def certify(self, edge_id: str, *, action_margin: float,
                expected_posterior_id: str | None = None) -> TransportEdge:
        """Certification is conditional on the declared conservative error bounds."""
        edge = self._edges[edge_id]
        posterior_id = self._posterior_ids.get(edge_id)
        if posterior_id is None and edge.permission == TransportPermission.EMPIRICALLY_VALIDATED:
            posterior_id = expected_posterior_id
        self._check_posterior(posterior_id, expected_posterior_id)
        self.edge_sources(edge_id)
        # A failed proposal can retain an adverse bound without granting validation.
        bound = self._calibration_bounds.get(edge_id)
        if bound is not None and bound > edge.error_budget["eps_calibration"]:
            raise ValueError("Calibration allocation below the simultaneous uncertainty bound")
        if (edge.permission != TransportPermission.EMPIRICALLY_VALIDATED or bound is None
                or not math.isfinite(action_margin) or action_margin <= 2 * edge.total_eps_q()):
            raise ValueError("Insufficient evidence or action margin")
        edge = replace(edge, permission=TransportPermission.CERTIFIED)
        self._edges[edge_id] = edge
        if posterior_id is not None:
            self._posterior_ids[edge_id] = posterior_id
        return edge

    def score(self, edge_id: str, public_view: Mapping, telemetry: Mapping, *,
              expected_posterior_id: str | None = None,
              current_posterior_id: str | None = None) -> dict[str, float]:
        """Run a certified scalar binding and recheck its margin at the new point."""
        edge = self._edges[edge_id]
        self._check_posterior(self._posterior_ids.get(edge_id),
                              expected_posterior_id, current_posterior_id)
        if edge.permission != TransportPermission.CERTIFIED or edge.status != AssetRetentionStatus.ACTIVE:
            raise ValueError("Uncertified or inactive transport")
        left, right = self.edge_sources(edge_id)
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


CrossedTransportRegistry = M13TransportRegistry


class M13DependencyBlanket:
    """Directed dependencies with dormant routes retained for guard edits.

    Nodes are version-qualified public identifiers. A guard determines whether
    its routed obligation is live. All other edges are unconditional.
    """

    def __init__(self):
        self._children: dict[str, set[str]] = defaultdict(set)
        self._parents: dict[str, set[str]] = defaultdict(set)
        self._guards: dict[str, bool] = {}
        self._routes: dict[str, str] = {}
        self._obligations: set[str] = set()
        self._revoked: set[str] = set()

    def add_dependency(self, parent: str, child: str):
        self._children[parent].add(child)
        self._parents[child].add(parent)

    def add_obligation(self, obligation: str, dependencies: Sequence[str]):
        self._obligations.add(obligation)
        for parent in dependencies:
            self.add_dependency(parent, obligation)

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

    def _admissible(self, node: str, updates: Mapping) -> bool:
        """Check all ancestors, including dependencies added after revocation."""
        pending = [node]
        seen = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            if current in self._revoked or not self._enabled(current, updates):
                return False
            seen.add(current)
            pending.extend(self._parents.get(current, ()))
        return True

    def is_eligible(self, node_id: str, verified_map: Mapping) -> bool:
        """A cached verdict is usable only on a live route outside the cut."""
        return verified_map.get(node_id) is True and self._admissible(node_id, {})

    def eligible_obligations(self, verified_map: Mapping) -> set[str]:
        return {k for k in self._obligations if self.is_eligible(k, verified_map)}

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

    def quarantine(self, node: str, previous: Mapping, *, on_reverify=None) -> dict:
        """Revoke a versioned source and invalidate its dependent obligations."""
        self._revoked.add(node)
        return self.reverify({node}, previous, lambda _: False, on_reverify=on_reverify)

    def live_dependents(self, node: str) -> set[str]:
        """Exclude all descendants of revoked sources, including late evidence."""
        return {k for k in self._reachable({node}) if k != node and self._admissible(k, {})}

    def reverify(self, changed, previous: Mapping, verify: Callable, *,
                 guard_updates=None, on_reverify=None) -> dict:
        """Apply selective invalidation and commit new guard states after verification."""
        updates = guard_updates or {}
        impacted = self.compute_impacted_set(changed, guard_updates=updates)
        result = {}
        for key in sorted(self._obligations):
            if not self._enabled(key, updates):
                continue
            refresh = key in impacted or key not in previous
            if refresh and on_reverify is not None:
                on_reverify(key)
            result[key] = (self._admissible(key, updates)
                           and (verify(key) if refresh else previous[key]) is True)
        self._guards.update(updates)
        return result

    def verify_blanket_parity_with_full_reverify(
        self, changed, previous: Mapping, verify: Callable, *, guard_updates=None,
    ) -> bool:
        """Compare every reused or refreshed verdict with a fresh full pass."""
        selective = deepcopy(self).reverify(changed, previous, verify, guard_updates=guard_updates)
        full = {k: self._admissible(k, guard_updates or {}) and verify(k) is True
                for k in sorted(self._obligations)
                if self._enabled(k, guard_updates or {})}
        return selective == full
