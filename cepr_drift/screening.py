"""Jacobian-free perturbation/twin screening, structural early trigger, and tiered revocable retention."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from cepr_drift.types import HypothesisNode, ObservableContext, VerifierVerdict


@dataclass(frozen=True)
class IdentifiabilityResult:
    """Outcome of held-out slice perturbation & non-vacuity screening."""

    passed: bool
    reason: str
    candidate_val_score: float
    baseline_val_score: float
    score_delta: float
    val_verdict: Optional[VerifierVerdict] = None


def check_slice_identifiability(
    candidate_components: Mapping[str, str],
    parent_or_baseline_components: Optional[Mapping[str, str]],
    val_slice_verifier: Optional[Callable[[Mapping[str, str]], VerifierVerdict]],
    require_positive_gain_if_baseline_failed: bool = True,
    min_gain: float = 1e-4,
    max_bloat_chars: int = 6000,
) -> IdentifiabilityResult:
    """Verify candidate achieves genuine non-vacuous generalization on held-out public validation slices."""
    if val_slice_verifier is None:
        return IdentifiabilityResult(
            passed=True,
            reason="no_val_slices_supplied",
            candidate_val_score=1.0,
            baseline_val_score=1.0,
            score_delta=0.0,
            val_verdict=None,
        )

    cand_verdict = val_slice_verifier(candidate_components)
    if cand_verdict.is_infra_error or cand_verdict.failure_category == "candidate_resource_exhaustion":
        return IdentifiabilityResult(False, "validation_unavailable", 0., 0., 0., cand_verdict)
    if not cand_verdict.hard_safe:
        return IdentifiabilityResult(
            passed=False,
            reason="candidate_hard_unsafe_on_val_slice",
            candidate_val_score=cand_verdict.soft_score,
            baseline_val_score=0.0,
            score_delta=cand_verdict.soft_score,
            val_verdict=cand_verdict,
        )

    if not cand_verdict.passed:
        return IdentifiabilityResult(
            passed=False,
            reason="candidate_failed_val_slice_overfit_screen",
            candidate_val_score=cand_verdict.soft_score,
            baseline_val_score=0.0,
            score_delta=0.0,
            val_verdict=cand_verdict,
        )

    if parent_or_baseline_components is None:
        return IdentifiabilityResult(
            passed=True,
            reason="ok_no_parent",
            candidate_val_score=cand_verdict.soft_score,
            baseline_val_score=0.0,
            score_delta=cand_verdict.soft_score,
            val_verdict=cand_verdict,
        )

    base_verdict = val_slice_verifier(parent_or_baseline_components)
    if base_verdict.is_infra_error or base_verdict.failure_category == "candidate_resource_exhaustion":
        return IdentifiabilityResult(False, "validation_unavailable", cand_verdict.soft_score,
                                     0., 0., base_verdict)
    delta = cand_verdict.soft_score - base_verdict.soft_score

    if delta < -1e-6:
        return IdentifiabilityResult(
            passed=False,
            reason="val_slice_regression_vs_parent",
            candidate_val_score=cand_verdict.soft_score,
            baseline_val_score=base_verdict.soft_score,
            score_delta=delta,
            val_verdict=cand_verdict,
        )

    if require_positive_gain_if_baseline_failed and (not base_verdict.passed) and delta < min_gain:
        return IdentifiabilityResult(
            passed=False,
            reason="vacuous_patch_zero_val_gain",
            candidate_val_score=cand_verdict.soft_score,
            baseline_val_score=base_verdict.soft_score,
            score_delta=delta,
            val_verdict=cand_verdict,
        )

    cand_len = sum(len(v) for v in candidate_components.values())
    base_len = sum(len(v) for v in parent_or_baseline_components.values())
    if delta < min_gain and (cand_len - base_len) > max_bloat_chars:
        return IdentifiabilityResult(
            passed=False,
            reason="degenerate_wrapper_bloat",
            candidate_val_score=cand_verdict.soft_score,
            baseline_val_score=base_verdict.soft_score,
            score_delta=delta,
            val_verdict=cand_verdict,
        )

    return IdentifiabilityResult(
        passed=True,
        reason="ok",
        candidate_val_score=cand_verdict.soft_score,
        baseline_val_score=base_verdict.soft_score,
        score_delta=delta,
        val_verdict=cand_verdict,
    )


@dataclass(frozen=True)
class TwinSoundnessResult:
    """Outcome of counterfactual feasible-twin soundness check (0 unsound prunings allowed)."""

    passed: bool
    unsound_count: int
    total_twins: int
    reason: str


def check_feasible_twin_soundness(
    guard_or_veto_accept_fn: Callable[[Any], bool],
    twin_cases: Sequence[Any],
) -> TwinSoundnessResult:
    """Verify guard/veto NEVER rejects a mutated feasible twin (0 unsound prunings)."""
    if not twin_cases:
        return TwinSoundnessResult(passed=True, unsound_count=0, total_twins=0, reason="no_twins")

    unsound = 0
    for twin in twin_cases:
        if not bool(guard_or_veto_accept_fn(twin)):
            unsound += 1

    if unsound > 0:
        return TwinSoundnessResult(
            passed=False,
            unsound_count=unsound,
            total_twins=len(twin_cases),
            reason=f"unsound_pruning_rejected_{unsound}_of_{len(twin_cases)}_feasible_twins",
        )
    return TwinSoundnessResult(
        passed=True,
        unsound_count=0,
        total_twins=len(twin_cases),
        reason="ok",
    )


@dataclass(frozen=True)
class TriggerResult:
    """Outcome of Structural-Violation Early Trigger check."""

    triggered: bool
    reason: str
    dominant_signature: Optional[str] = None


def check_structural_violation_trigger(
    verdict: VerifierVerdict,
    recent_failure_signatures: Sequence[str] = (),
    cluster_threshold: int = 3,
) -> TriggerResult:
    """Trigger immediate revision on any hard_safe=False or >=3 clustered structural/sign/tail anomalies."""
    if not verdict.hard_safe:
        sig = verdict.hard_violations[0] if verdict.hard_violations else "hard_safety_violation"
        return TriggerResult(triggered=True, reason="hard_safety_breach", dominant_signature=sig)

    combined = list(recent_failure_signatures) + list(verdict.failure_signatures)
    if combined:
        counts = Counter(combined)
        top_sig, top_count = counts.most_common(1)[0]
        if top_count >= cluster_threshold:
            return TriggerResult(
                triggered=True,
                reason="structural_signature_cluster",
                dominant_signature=top_sig,
            )

        # Check directional sign runs (e.g., sign:+ or sign:-) or tail concentration anomalies
        sign_run = 0
        previous_sign = ""
        longest = {"+": 0, "-": 0}
        for signature in combined:
            sign = ""
            if "sign:+" in signature or "bias_pos" in signature:
                sign = "+"
            elif "sign:-" in signature or "bias_neg" in signature:
                sign = "-"
            if sign:
                sign_run = sign_run + 1 if sign == previous_sign else 1
                longest[sign] = max(longest[sign], sign_run)
            previous_sign = sign
        tail_hits = sum(1 for s in combined if "tail_anomaly" in s or "tail_concentration" in s)
        if longest["+"] >= cluster_threshold:
            return TriggerResult(
                triggered=True,
                reason="directional_positive_sign_run",
                dominant_signature="sign:+",
            )
        if longest["-"] >= cluster_threshold:
            return TriggerResult(
                triggered=True,
                reason="directional_negative_sign_run",
                dominant_signature="sign:-",
            )
        if tail_hits >= cluster_threshold:
            return TriggerResult(
                triggered=True,
                reason="tail_concentration_anomaly",
                dominant_signature="tail_concentration",
            )

    if not verdict.passed:
        sig = verdict.failure_signatures[0] if verdict.failure_signatures else "soft_threshold_miss"
        return TriggerResult(triggered=True, reason="verdict_not_passed", dominant_signature=sig)

    return TriggerResult(triggered=False, reason="clean", dominant_signature=None)


@dataclass
class RetentionAnchor:
    """Historical verified public batch anchor for tiered hard/soft retention and poisoning revocation."""

    anchor_id: str
    created_step: int
    contexts: tuple[ObservableContext, ...]
    anchor_verifier: Callable[[Mapping[str, str]], VerifierVerdict]
    baseline_soft_score: float
    owning_node_ids: tuple[str, ...]
    touched_components: frozenset[str]
    conflict_steps: set[int] = field(default_factory=set)
    revoked: bool = False
    retain_soft: bool = True
    conflict_batch_digests: set[str] = field(default_factory=set)
    conflict_observation_digests: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class RetentionGateResult:
    """Decision of tiered hard/soft retention and revocable poisoning gate."""

    passed: bool
    reason: str
    hard_breaches: tuple[str, ...]
    max_soft_drop: float
    newly_conflicted_anchors: tuple[str, ...]
    newly_revoked_anchor_ids: tuple[str, ...]
    newly_revoked_node_ids: tuple[str, ...]
    anchors_checked: int


def evaluate_tiered_retention(
    eval_bundle_for_contexts_fn: Callable[[Sequence[ObservableContext]], Mapping[str, str]],
    anchors: Sequence[RetentionAnchor],
    current_step: int,
    enable_revocable_retention: bool = True,
    soft_risk_budget: float = 0.25,
    revocation_conflict_threshold: int = 2,
    blanket_components: Optional[frozenset[str]] = None,
    corroborated_anchor_ids: Optional[frozenset[str]] = None,
    batch_digest: Optional[str] = None,
    observation_digests: Optional[frozenset[str]] = None,
    checked_verdicts: Optional[Mapping[str, VerifierVerdict]] = None,
) -> RetentionGateResult:
    """Enforce 0% hard-safety regression while allowing soft_risk_budget and >=2-batch poisoning revocation."""
    hard_breaches: list[str] = []
    newly_conflicted: list[str] = []
    newly_revoked_anchors: list[str] = []
    newly_revoked_nodes: list[str] = []
    max_unrevoked_soft_drop = 0.0
    checked = 0

    for anchor in anchors:
        if blanket_components is not None and not (anchor.touched_components & blanket_components):
            continue

        checked += 1
        routed_bundle = eval_bundle_for_contexts_fn(anchor.contexts)
        # The controller can supply the training verdict from its exhaustive
        # hard-ledger pass. Only the original observation owns a soft claim.
        verdict = (anchor.anchor_verifier(routed_bundle) if checked_verdicts is None
                   else checked_verdicts[anchor.anchor_id])

        if verdict.is_infra_error or verdict.failure_category == "candidate_resource_exhaustion":
            return RetentionGateResult(False, "anchor_verification_unavailable", (), 0.0,
                                       (), (), (), checked)
        if not verdict.safety_verified:
            hard_breaches.append(f"{anchor.anchor_id}:{','.join(verdict.hard_violations)}")
            continue

        # Soft claims may be withdrawn. Hard invariants survive withdrawal.
        if anchor.revoked or not anchor.retain_soft:
            continue

        drop = max(0.0, anchor.baseline_soft_score - verdict.soft_score)
        if drop > 1e-6 or not verdict.passed:
            effective_drop = max(drop, 0.05 if not verdict.passed else 0.0)
            if not enable_revocable_retention:
                return RetentionGateResult(
                    passed=False,
                    reason=f"rigid_retention_veto_on_{anchor.anchor_id}",
                    hard_breaches=(),
                    max_soft_drop=effective_drop,
                    newly_conflicted_anchors=(anchor.anchor_id,),
                    newly_revoked_anchor_ids=(),
                    newly_revoked_node_ids=(),
                    anchors_checked=checked,
                )

            fresh_batch = batch_digest is None or batch_digest not in anchor.conflict_batch_digests
            fresh_obs = (
                observation_digests is None
                or bool(set(observation_digests) - anchor.conflict_observation_digests)
            )
            fresh = fresh_batch and fresh_obs
            corroborated = corroborated_anchor_ids is None or anchor.anchor_id in corroborated_anchor_ids
            projected_conflicts = anchor.conflict_steps.copy()
            if fresh and corroborated:
                newly_conflicted.append(anchor.anchor_id)
                projected_conflicts.add(int(current_step))
            confirmations = len(projected_conflicts)
            if batch_digest is not None:
                confirmations = min(confirmations, len(anchor.conflict_batch_digests) + int(fresh and corroborated))
            if confirmations >= revocation_conflict_threshold:
                newly_revoked_anchors.append(anchor.anchor_id)
                for nid in anchor.owning_node_ids:
                    if nid not in newly_revoked_nodes:
                        newly_revoked_nodes.append(nid)
            else:
                if effective_drop > max_unrevoked_soft_drop:
                    max_unrevoked_soft_drop = effective_drop

    if hard_breaches:
        return RetentionGateResult(
            passed=False,
            reason="hard_safety_anchor_regression",
            hard_breaches=tuple(hard_breaches),
            max_soft_drop=max_unrevoked_soft_drop,
            newly_conflicted_anchors=tuple(newly_conflicted),
            newly_revoked_anchor_ids=(),
            newly_revoked_node_ids=(),
            anchors_checked=checked,
        )

    if max_unrevoked_soft_drop > soft_risk_budget + 1e-9:
        return RetentionGateResult(
            passed=False,
            reason=f"soft_drop_{max_unrevoked_soft_drop:.4f}_exceeds_budget_{soft_risk_budget:.4f}",
            hard_breaches=(),
            max_soft_drop=max_unrevoked_soft_drop,
            newly_conflicted_anchors=tuple(newly_conflicted),
            newly_revoked_anchor_ids=(),
            newly_revoked_node_ids=(),
            anchors_checked=checked,
        )

    return RetentionGateResult(
        passed=True,
        reason="ok",
        hard_breaches=(),
        max_soft_drop=max_unrevoked_soft_drop,
        newly_conflicted_anchors=tuple(newly_conflicted),
        newly_revoked_anchor_ids=tuple(newly_revoked_anchors),
        newly_revoked_node_ids=tuple(newly_revoked_nodes),
        anchors_checked=checked,
    )


def commit_retention_updates(
    anchors: Sequence[RetentionAnchor],
    nodes_by_component: Mapping[str, list[HypothesisNode]],
    gate_result: RetentionGateResult,
    current_step: int,
    batch_digest: Optional[str] = None,
    observation_digests: Optional[frozenset[str]] = None,
) -> int:
    """Apply conflict tracking and formal 'revoked_poisoned' status transitions in-place."""
    # Independently verified contradictions remain evidence when the risk
    # budget vetoes deployment. A failed gate can never retire a node.
    soft_budget_veto = (not gate_result.passed and gate_result.reason.startswith("soft_drop_"))
    if not gate_result.passed and not soft_budget_veto:
        return 0

    conflicted_set = set(gate_result.newly_conflicted_anchors)
    revoked_anchor_set = set(gate_result.newly_revoked_anchor_ids) if gate_result.passed else set()
    revoked_node_set = set(gate_result.newly_revoked_node_ids) if gate_result.passed else set()

    anchor_by_node: dict[str, set[int]] = {}
    for anchor in anchors:
        if anchor.anchor_id in conflicted_set:
            anchor.conflict_steps.add(int(current_step))
            if batch_digest is not None:
                anchor.conflict_batch_digests.add(batch_digest)
            if observation_digests is not None:
                anchor.conflict_observation_digests.update(observation_digests)
        if anchor.anchor_id in revoked_anchor_set:
            anchor.revoked = True
        for nid in anchor.owning_node_ids:
            anchor_by_node.setdefault(nid, set()).update(anchor.conflict_steps)

    revoked_count = 0
    for comp_id, comp_nodes in nodes_by_component.items():
        for idx, node in enumerate(comp_nodes):
            c_steps = anchor_by_node.get(node.node_id)
            new_status = node.status
            if node.node_id in revoked_node_set and node.status != "revoked_poisoned":
                new_status = "revoked_poisoned"
                revoked_count += 1
            if c_steps or new_status != node.status:
                merged_conflicts = tuple(sorted(set(node.conflict_batches) | (c_steps or set())))
                comp_nodes[idx] = HypothesisNode(
                    node_id=node.node_id,
                    component_id=node.component_id,
                    code=node.code,
                    code_digest=node.code_digest,
                    guard=node.guard,
                    support=node.support,
                    status=new_status,
                    parent_id=node.parent_id,
                    created_step=node.created_step,
                    priority=node.priority,
                    conflict_batches=merged_conflicts,
                    coupled_components=node.coupled_components,
                    coupled_bundle_id=node.coupled_bundle_id,
                    witness_contexts=node.witness_contexts,
                )
    return revoked_count
