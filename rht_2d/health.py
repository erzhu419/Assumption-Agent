"""Execution health by implementation and input contract, independent of proof state."""

from __future__ import annotations

from dataclasses import replace

from .contracts import (
    ArtifactHealth, ArtifactHealthState, ArtifactIncident, ArtifactKey, ExecutionReceipt,
    ExecutionScope, PermissionTier,
)


_HEALTHY = ArtifactHealth(ArtifactHealthState.HEALTHY)
_PERMISSIONS = {
    ArtifactHealthState.HEALTHY: PermissionTier.VALIDATED_PRUNING,
    ArtifactHealthState.DEGRADED: PermissionTier.LOCAL_SOLVER_GUIDANCE,
    ArtifactHealthState.HALF_OPEN: PermissionTier.BOUNDED_TRIAL,
    ArtifactHealthState.OPEN: PermissionTier.RETRIEVE_CANDIDATE,
}
_Binding = tuple[ArtifactKey, ExecutionScope]


class ArtifactHealthRegistry:
    """Count matching opportunities only on dispatch. Permission queries are pure."""

    def __init__(self) -> None:
        self._health: dict[_Binding, ArtifactHealth] = {}
        self._last_exposure: dict[_Binding, str] = {}
        self.incidents: list[ArtifactIncident] = []

    def get(self, key: ArtifactKey, scope: ExecutionScope) -> ArtifactHealth:
        return self._health.get((key, scope), _HEALTHY)

    def p_health(self, key: ArtifactKey, scope: ExecutionScope) -> PermissionTier:
        return _PERMISSIONS[self.get(key, scope).state]

    def effective_permission(self, p_proof: PermissionTier, key: ArtifactKey, scope: ExecutionScope,
                             p_bridge: PermissionTier | None = None,
                             p_cal: PermissionTier | None = None) -> PermissionTier:
        limits = (p_proof, self.p_health(key, scope), p_bridge, p_cal)
        return min(tier for tier in limits if tier is not None)

    def is_admissible(self, key: ArtifactKey, scope: ExecutionScope,
                      min_tier: PermissionTier = PermissionTier.BOUNDED_TRIAL) -> bool:
        return self.p_health(key, scope) >= min_tier

    def expose(self, key: ArtifactKey, scope: ExecutionScope, episode_id: str) -> bool:
        """Admit a dispatch, counting at most once when several slots share a binding.

        An eligible timeout gets exactly one HALF_OPEN attempt. Until its outcome
        is recorded, another dispatch cannot consume the same opportunity.
        """
        binding = key, scope
        health = self.get(key, scope)
        if health.state == ArtifactHealthState.HALF_OPEN:
            return False
        if self._last_exposure.get(binding) != episode_id:
            self._last_exposure[binding] = episode_id
            health = replace(health, exposure_count=health.exposure_count + 1)
            if (health.state == ArtifactHealthState.OPEN and health.next_eligible_exposure
                    and health.exposure_count >= health.next_eligible_exposure):
                health = replace(health, state=ArtifactHealthState.HALF_OPEN)
            self._health[binding] = health
        return self.is_admissible(key, scope)

    @staticmethod
    def _check_binding(key: ArtifactKey, scope: ExecutionScope, receipt: ExecutionReceipt) -> None:
        if (receipt.code_digest != key.code_digest
                or (receipt.scope_digest and receipt.scope_digest != scope.digest)):
            raise ValueError("Receipt does not match the artifact and scope")

    def record_failure(self, key: ArtifactKey, scope: ExecutionScope, receipt: ExecutionReceipt, *,
                       phase: str, source_slot: str, law_id: str = "") -> ArtifactIncident:
        self._check_binding(key, scope, receipt)
        if receipt.passed or receipt.error_kind in ("none", "scientific_mismatch"):
            raise ValueError("Expected an operational failure")
        health = self.get(key, scope)
        # A zero deadline keeps deterministic failures isolated until explicit
        # validation. Timeout delays count matching episodes and saturate at four.
        deadline = 0
        if receipt.error_kind == "timeout":
            deadline = health.exposure_count + (1 << min(health.failure_count, 2))
        # A replay's receipt names an older sample. Keep the dispatch episode
        # supplied to expose() so replays in this window cannot advance backoff.
        self._last_exposure.setdefault((key, scope), receipt.episode_id)
        self._health[key, scope] = replace(
            health, state=ArtifactHealthState.OPEN, failure_count=health.failure_count + 1,
            last_error_kind=receipt.error_kind, last_error_detail=receipt.error_detail,
            failure_receipts=(*health.failure_receipts, receipt.receipt_id),
            next_eligible_exposure=deadline,
        )
        incident = ArtifactIncident(
            incident_id="incident:" + receipt.receipt_id, artifact_key=key, scope=scope,
            episode_id=receipt.episode_id, receipt_id=receipt.receipt_id,
            error_kind=receipt.error_kind, error_detail=receipt.error_detail, phase=phase,
            source_slot=source_slot, law_id=law_id,
        )
        self.incidents.append(incident)
        return incident

    def record_success(self, key: ArtifactKey, scope: ExecutionScope, receipt: ExecutionReceipt) -> None:
        self._check_binding(key, scope, receipt)
        if not receipt.passed:
            raise ValueError("Expected a successful execution")
        self._health[key, scope] = replace(
            self.get(key, scope), state=ArtifactHealthState.HEALTHY, failure_count=0,
            last_error_kind="", last_error_detail="", next_eligible_exposure=0,
            last_known_good=receipt.receipt_id,
        )

    def record_patch(self, key: ArtifactKey, scope: ExecutionScope, code_digest: str) -> bool:
        """Reserve a new candidate digest once for this failed binding."""
        health = self.get(key, scope)
        if code_digest == key.code_digest or code_digest in health.attempted_patch_digests:
            return False
        self._health[key, scope] = replace(
            health, attempted_patch_digests=(*health.attempted_patch_digests, code_digest),
        )
        return True

    def mark_recovered(self, incident_id: str, recovered_by: str) -> ArtifactIncident:
        """Link the fallback without reopening the implementation it replaced."""
        for index in reversed(range(len(self.incidents))):
            incident = self.incidents[index]
            if incident.incident_id == incident_id:
                updated = replace(incident, recovered_by=recovered_by)
                self.incidents[index] = updated
                return updated
        raise KeyError(incident_id)
