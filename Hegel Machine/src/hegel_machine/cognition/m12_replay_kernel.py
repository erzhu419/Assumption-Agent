"""M12.0–M12.1 — Trajectory Instrumentation & Exact Counterfactual Replay Kernel (`R3-04` / `R3-07c`).

Enforces three distinct cryptographic state/transition identities and atomic snapshot verification
without mutating `m11_dialectical_engine.py` or `m11_theory_state.py`:

  1. **Three Cryptographic Identities (`R3-04`)**:
     - `theory_semantic_digest`: `theory.theory_sha256()` (structural theory semantics).
     - `decision_state_digest`: 64-hex SHA-256 of the FULL decision-relevant state — `theory_version`,
       `next_candidate_seq` allocator, ordered `nodes` & role maps, `forest` edges, `certificates`,
       ordered `obligations` (including `ever_validated`, `first_validated_at`, `epistemic_status`,
       `execution_status`, `residual_rmse`, `explanation_path`, `certificate_hash`), and incoming `obs`.
     - `transition_record_digest`: 64-hex SHA-256 binding `(pre_decision_state_digest, action_digest,
       config_digest, post_decision_state_digest, post_snapshot_digest, canonical_outcome, historical_cost)`.

  2. **Collision-Free Lookup Key & Strict Conflict Rejection**:
     - `K_new = SHA256(decision_state_digest, action_digest, config_digest)` where `action_digest` binds
       the candidate patch or deterministic macro-action specification and `config_digest` binds
       `(verifier_version, arm, allowed_actions, use_blanket, has_active_query_oracle, has_external_proposer)`.
     - Inserting the same `K_new` with a differing post-state or outcome raises `ReplayKeyConflictError`
       immediately (NEVER silent last-write-wins overwrite).

  3. **Three Explicit Replay Outcomes & Dual Cost Accounting**:
     - `"verified_exact_transition"` (`executed=True`): stored snapshot exists, content SHA-256 matches
       `post_snapshot_digest`, temporary clone restore verifies `post_theory_sha256`,
       `post_decision_state_digest`, graph integrity, historical retention on `ever_validated` obligations,
       and `final_rmse` parity before committing atomically to `theory`.
     - `"recorded_result_only"` (`executed=False`): transition record exists without `post_theory_snapshot`
       (`store_post_snapshots=False`); returns recorded metrics with `executed=False` without mutating state.
     - `"unknown_unrecorded"` (`executed=False`): unseen state, action, or config (`0` fabricated rewards).
     - Records BOTH `actual_replay_cost` AND `replayed_historical_cost` on every `ReplayOutcome`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

from .m11_contracts import (
    M11_ACTION_SPACE,
    M11StepReport,
    WorldObservation,
    canonical_json_hash,
)
from .m11_dialectical_engine import CandidateProposal, DialecticalRevisionEngine
from .m11_revision_blanket import ContradictionEngine
from .m11_theory_state import GlobalTheoryState


DEFAULT_VERIFIER_VERSION: str = "m11_v2"
REPLAY_SCHEMA_VERSION: str = "m12_exact_replay_v2_r3"


class ReplayKeyConflictError(ValueError):
    """Raised when two transitions share `K_new` (`state + action + config`) with differing post-state/outcome."""


class ReplayIntegrityError(ValueError):
    """Raised when a stored replay record or snapshot fails cryptographic or post-restore verification."""


def _safe_float_json(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def compute_theory_semantic_digest(theory: GlobalTheoryState) -> str:
    """Structural theory semantic digest (`theory.theory_sha256()`)."""
    return str(theory.theory_sha256())


def compute_evidence_prefix_digest(
    theory: GlobalTheoryState,
    incoming_obs: WorldObservation,
) -> str:
    """Compute canonical 64-hex SHA-256 over the ordered historical obligation prefix + incoming `obs`."""
    prefix_items = [
        (eid, obl.observation_digest)
        for eid, obl in theory.obligations.items()
        if eid != incoming_obs.evidence_id
    ]
    return canonical_json_hash(
        {
            "historical_prefix": prefix_items,
            "incoming_evidence": (incoming_obs.evidence_id, incoming_obs.observation_digest()),
        },
        length=64,
    )


def compute_decision_state_digest(
    theory: GlobalTheoryState,
    incoming_obs: WorldObservation | None = None,
    *,
    extra_decision_context: dict[str, Any] | None = None,
) -> str:
    """Compute 64-hex SHA-256 of the FULL decision-relevant state (`H_t`, ledger statuses, allocator, `obs_t`)."""
    obligations_payload = {
        str(eid): obl.to_dict()
        for eid, obl in theory.obligations.items()
    }
    incoming_payload = (
        {
            "evidence_id": incoming_obs.evidence_id,
            "step_index": int(incoming_obs.step_index),
            "domain": incoming_obs.domain,
            "observation_digest": incoming_obs.observation_digest(),
        }
        if incoming_obs is not None
        else None
    )
    return canonical_json_hash(
        {
            "schema_version": "m12_decision_state_v2",
            "theory_semantic_digest": theory.theory_sha256(),
            "theory_version": int(theory.theory_version),
            "next_candidate_seq": int(theory.next_candidate_seq),
            "node_order": [str(nid) for nid in theory.nodes.keys()],
            "nodes": {str(nid): nd.to_dict() for nid, nd in theory.nodes.items()},
            "forest": theory._serialize_forest(),
            "certificates": [asdict(cert) for cert in theory.certificates],
            "obligation_order": [str(eid) for eid in theory.obligations.keys()],
            "obligations": obligations_payload,
            "incoming_observation": incoming_payload,
            "extra_decision_context": extra_decision_context or {},
        },
        length=64,
    )


def compute_snapshot_content_digest(snapshot: dict[str, Any] | None) -> str | None:
    """Compute canonical 64-hex SHA-256 over the full serialized `GlobalTheoryState` snapshot."""
    if snapshot is None:
        return None
    return canonical_json_hash(snapshot, length=64)


def compute_action_spec_digest(
    action_key: str,
    *,
    patch_spec: dict[str, Any] | None = None,
    allowed_actions: list[str] | tuple[str, ...] | frozenset[str] | None = None,
) -> str:
    """Bind concrete `TheoryPatch` or deterministic macro-action scope into a 64-hex `action_digest`."""
    sorted_allowed = (
        sorted(str(a) for a in allowed_actions)
        if allowed_actions is not None
        else [str(action_key)]
    )
    execution_kind = (
        "explicit_patch"
        if patch_spec is not None
        else ("single_macro_action" if len(sorted_allowed) == 1 else "multi_family_macro_search")
    )
    return canonical_json_hash(
        {
            "schema_version": "m12_action_spec_v2",
            "execution_kind": execution_kind,
            "action_key": str(action_key),
            "allowed_actions": sorted_allowed,
            "patch_spec": patch_spec,
        },
        length=64,
    )


def compute_replay_config_digest(
    *,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
    arm: str = "FullHegel",
    allowed_actions: list[str] | tuple[str, ...] | frozenset[str] | None = None,
    use_blanket: bool = True,
    has_active_query_oracle: bool = False,
    has_external_proposer: bool = False,
    extra_config: dict[str, Any] | None = None,
) -> str:
    """Compute 64-hex SHA-256 of the deterministic generator/fitter/verifier execution configuration."""
    acts = (
        sorted(str(a) for a in allowed_actions)
        if allowed_actions is not None
        else sorted(str(a) for a in M11_ACTION_SPACE)
    )
    return canonical_json_hash(
        {
            "schema_version": "m12_replay_config_v2",
            "verifier_version": str(verifier_version),
            "arm": str(arm),
            "allowed_actions": acts,
            "use_blanket": bool(use_blanket),
            "has_active_query_oracle": bool(has_active_query_oracle),
            "has_external_proposer": bool(has_external_proposer),
            "fitter_solver_version": "bounded_lsq_multistart_v2",
            "extra_config": extra_config or {},
        },
        length=64,
    )


def build_single_action_replay_config(
    action_name: str,
    *,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
    arm: str = "FullHegel",
    use_blanket: bool = True,
    has_active_query_oracle: bool = False,
) -> dict[str, Any]:
    """Build canonical execution config dict matching `execute_single_action_counterfactual`."""
    return {
        "verifier_version": str(verifier_version),
        "arm": str(arm),
        "allowed_actions": [str(action_name)],
        "use_blanket": bool(use_blanket),
        "has_active_query_oracle": bool(has_active_query_oracle),
        "has_external_proposer": False,
    }


def extract_engine_replay_config(
    engine: DialecticalRevisionEngine,
    *,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
) -> dict[str, Any]:
    """Extract canonical execution config dict from a live `DialecticalRevisionEngine`."""
    return {
        "verifier_version": str(verifier_version),
        "arm": str(engine.arm),
        "allowed_actions": sorted(str(a) for a in engine.allowed_actions),
        "use_blanket": bool(engine.use_blanket),
        "has_active_query_oracle": bool(engine.active_query_oracle is not None),
        "has_external_proposer": bool(engine.external_proposer is not None),
    }


def compute_transition_lookup_key(
    decision_state_digest: str,
    action_digest: str,
    config_digest: str,
) -> str:
    """Compute `K_new = SHA256(decision_state_digest, action_digest, config_digest)`."""
    return canonical_json_hash(
        {
            "schema_version": "m12_transition_key_v2",
            "decision_state_digest": str(decision_state_digest),
            "action_digest": str(action_digest),
            "config_digest": str(config_digest),
        },
        length=64,
    )


def _canonical_step_outcome_projection(step_report: dict[str, Any]) -> dict[str, Any]:
    """Timing-invariant projection of `step_report` for deterministic conflict & record-integrity hashing."""
    if not step_report:
        return {}
    proj = {
        k: v
        for k, v in step_report.items()
        if k not in {"wall_clock_ms", "elapsed_ms"}
    }
    for float_key in ("initial_rmse", "final_rmse", "historical_retention_rate", "total_mdl_bits"):
        if float_key in proj and proj[float_key] is not None:
            proj[float_key] = round(float(proj[float_key]), 12)
    return proj


def _canonical_historical_cost_counts(cost_dict: dict[str, Any]) -> dict[str, int]:
    return {
        "explain_obligation_calls": int(cost_dict.get("explain_obligation_calls", 0)),
        "candidate_eval_calls": int(cost_dict.get("candidate_eval_calls", 0)),
        "rejected_candidate_work_calls": int(cost_dict.get("rejected_candidate_work_calls", 0)),
        "cert_reuse_calls": int(cost_dict.get("cert_reuse_calls", 0)),
    }


def compute_transition_record_digest(
    *,
    pre_theory_sha256: str,
    pre_decision_state_digest: str,
    evidence_prefix_digest: str,
    action_digest: str,
    config_digest: str,
    chosen_action: str,
    post_theory_sha256: str,
    post_decision_state_digest: str,
    post_snapshot_digest: str | None,
    step_report: dict[str, Any],
    historical_cost: dict[str, Any],
) -> str:
    """Compute 64-hex `transition_record_digest` binding input identities, action, config, post-state, and outcome."""
    return canonical_json_hash(
        {
            "schema_version": REPLAY_SCHEMA_VERSION,
            "pre_theory_sha256": str(pre_theory_sha256),
            "pre_decision_state_digest": str(pre_decision_state_digest),
            "evidence_prefix_digest": str(evidence_prefix_digest),
            "action_digest": str(action_digest),
            "config_digest": str(config_digest),
            "chosen_action": str(chosen_action),
            "post_theory_sha256": str(post_theory_sha256),
            "post_decision_state_digest": str(post_decision_state_digest),
            "post_snapshot_digest": post_snapshot_digest,
            "canonical_outcome": _canonical_step_outcome_projection(step_report),
            "historical_cost_counts": _canonical_historical_cost_counts(historical_cost),
        },
        length=64,
    )


@dataclass
class RevisionTrajectoryStep:
    """Append-only trajectory record emitted for one executed `(s_t, obs_t) -> s_{t+1}` revision step."""

    step_index: int
    pre_theory_sha256: str
    evidence_prefix_digest: str
    incoming_evidence_id: str
    incoming_observation_digest: str
    diagnosis_summary: dict[str, Any]
    candidate_records: list[dict[str, Any]]
    chosen_action: str
    post_theory_sha256: str
    verifier_version: str = DEFAULT_VERIFIER_VERSION
    action_key: str = ""
    pre_decision_state_digest: str = ""
    post_decision_state_digest: str = ""
    action_digest: str = ""
    config_digest: str = ""
    execution_config: dict[str, Any] = field(default_factory=dict)
    patch_spec: dict[str, Any] | None = None
    post_snapshot_digest: str | None = None
    transition_key_sha256: str = ""
    transition_record_digest: str = ""
    historical_cost: dict[str, Any] = field(default_factory=dict)
    step_report: dict[str, Any] = field(default_factory=dict)
    post_theory_snapshot: dict[str, Any] | None = None
    is_counterfactual_branch: bool = False

    def __post_init__(self) -> None:
        if not self.action_key:
            self.action_key = self.chosen_action
        if not self.pre_decision_state_digest:
            self.pre_decision_state_digest = canonical_json_hash(
                {
                    "legacy_pre_theory_sha256": self.pre_theory_sha256,
                    "legacy_evidence_prefix_digest": self.evidence_prefix_digest,
                },
                length=64,
            )
        if not self.post_decision_state_digest:
            if self.post_theory_snapshot is not None:
                recovered = GlobalTheoryState.from_dict(self.post_theory_snapshot)
                self.post_decision_state_digest = compute_decision_state_digest(recovered)
            else:
                self.post_decision_state_digest = self.post_theory_sha256
        if not self.execution_config:
            self.execution_config = {
                "verifier_version": self.verifier_version,
                "arm": "FullHegel",
                "allowed_actions": (
                    [self.action_key] if self.is_counterfactual_branch else sorted(str(a) for a in M11_ACTION_SPACE)
                ),
                "use_blanket": True,
                "has_active_query_oracle": False,
                "has_external_proposer": False,
            }
        if not self.action_digest:
            self.action_digest = compute_action_spec_digest(
                self.action_key,
                patch_spec=self.patch_spec,
                allowed_actions=self.execution_config.get("allowed_actions"),
            )
        if not self.config_digest:
            self.config_digest = compute_replay_config_digest(
                verifier_version=str(self.execution_config.get("verifier_version", self.verifier_version)),
                arm=str(self.execution_config.get("arm", "FullHegel")),
                allowed_actions=self.execution_config.get("allowed_actions"),
                use_blanket=bool(self.execution_config.get("use_blanket", True)),
                has_active_query_oracle=bool(self.execution_config.get("has_active_query_oracle", False)),
                has_external_proposer=bool(self.execution_config.get("has_external_proposer", False)),
            )
        if self.post_snapshot_digest is None and self.post_theory_snapshot is not None:
            self.post_snapshot_digest = compute_snapshot_content_digest(self.post_theory_snapshot)
        if not self.historical_cost:
            ver_calls = sum(int(c.get("verifier_calls", 0)) for c in self.candidate_records)
            cert_reuses = sum(int(c.get("cert_reuse", c.get("cert_reuses", 0))) for c in self.candidate_records)
            rej_calls = sum(1 for c in self.candidate_records if not c.get("approved", False))
            self.historical_cost = {
                "explain_obligation_calls": int(ver_calls),
                "candidate_eval_calls": len(self.candidate_records),
                "rejected_candidate_work_calls": int(rej_calls),
                "cert_reuse_calls": int(cert_reuses),
                "elapsed_ms": round(sum(float(c.get("elapsed_ms", 0.0)) for c in self.candidate_records), 4),
            }
        if not self.transition_key_sha256:
            self.transition_key_sha256 = compute_transition_lookup_key(
                self.pre_decision_state_digest,
                self.action_digest,
                self.config_digest,
            )
        if not self.transition_record_digest:
            self.transition_record_digest = compute_transition_record_digest(
                pre_theory_sha256=self.pre_theory_sha256,
                pre_decision_state_digest=self.pre_decision_state_digest,
                evidence_prefix_digest=self.evidence_prefix_digest,
                action_digest=self.action_digest,
                config_digest=self.config_digest,
                chosen_action=self.chosen_action,
                post_theory_sha256=self.post_theory_sha256,
                post_decision_state_digest=self.post_decision_state_digest,
                post_snapshot_digest=self.post_snapshot_digest,
                step_report=self.step_report,
                historical_cost=self.historical_cost,
            )

    def transition_key(self) -> str:
        """Canonical 64-hex `K_new = SHA256(decision_state_digest, action_digest, config_digest)`."""
        return self.transition_key_sha256

    @property
    def lookup_key(self) -> str:
        return self.transition_key_sha256

    def verify_record_integrity(self) -> None:
        """Verify `transition_key_sha256`, `post_snapshot_digest`, and `transition_record_digest`."""
        expected_key = compute_transition_lookup_key(
            self.pre_decision_state_digest,
            self.action_digest,
            self.config_digest,
        )
        if self.transition_key_sha256 != expected_key:
            raise ReplayIntegrityError(
                f"invalid_snapshot_integrity: transition_key_sha256 mismatch ({self.transition_key_sha256} != {expected_key})"
            )
        recomputed_snap_dig = compute_snapshot_content_digest(self.post_theory_snapshot)
        if self.post_theory_snapshot is not None and recomputed_snap_dig != self.post_snapshot_digest:
            raise ReplayIntegrityError(
                "invalid_snapshot_integrity: stored post_theory_snapshot content does not match post_snapshot_digest"
            )
        if self.post_theory_snapshot is None and self.post_snapshot_digest is not None:
            raise ReplayIntegrityError(
                "invalid_snapshot_integrity: post_theory_snapshot is missing while post_snapshot_digest is non-null"
            )
        expected_rec_dig = compute_transition_record_digest(
            pre_theory_sha256=self.pre_theory_sha256,
            pre_decision_state_digest=self.pre_decision_state_digest,
            evidence_prefix_digest=self.evidence_prefix_digest,
            action_digest=self.action_digest,
            config_digest=self.config_digest,
            chosen_action=self.chosen_action,
            post_theory_sha256=self.post_theory_sha256,
            post_decision_state_digest=self.post_decision_state_digest,
            post_snapshot_digest=self.post_snapshot_digest,
            step_report=self.step_report,
            historical_cost=self.historical_cost,
        )
        if self.transition_record_digest != expected_rec_dig:
            raise ReplayIntegrityError(
                "invalid_snapshot_integrity: transition_record_digest mismatch (record fields modified after signing)"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": REPLAY_SCHEMA_VERSION,
            "step_index": int(self.step_index),
            "pre_theory_sha256": self.pre_theory_sha256,
            "pre_decision_state_digest": self.pre_decision_state_digest,
            "evidence_prefix_digest": self.evidence_prefix_digest,
            "incoming_evidence_id": self.incoming_evidence_id,
            "incoming_observation_digest": self.incoming_observation_digest,
            "diagnosis_summary": deepcopy(self.diagnosis_summary),
            "candidate_records": deepcopy(self.candidate_records),
            "chosen_action": self.chosen_action,
            "action_key": self.action_key,
            "action_digest": self.action_digest,
            "config_digest": self.config_digest,
            "execution_config": deepcopy(self.execution_config),
            "patch_spec": deepcopy(self.patch_spec),
            "post_theory_sha256": self.post_theory_sha256,
            "post_decision_state_digest": self.post_decision_state_digest,
            "post_snapshot_digest": self.post_snapshot_digest,
            "transition_key_sha256": self.transition_key_sha256,
            "transition_record_digest": self.transition_record_digest,
            "historical_cost": deepcopy(self.historical_cost),
            "verifier_version": self.verifier_version,
            "step_report": deepcopy(self.step_report),
            "post_theory_snapshot": deepcopy(self.post_theory_snapshot),
            "is_counterfactual_branch": bool(self.is_counterfactual_branch),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RevisionTrajectoryStep":
        return cls(
            step_index=int(data["step_index"]),
            pre_theory_sha256=str(data["pre_theory_sha256"]),
            pre_decision_state_digest=str(data.get("pre_decision_state_digest", "")),
            evidence_prefix_digest=str(data["evidence_prefix_digest"]),
            incoming_evidence_id=str(data["incoming_evidence_id"]),
            incoming_observation_digest=str(data["incoming_observation_digest"]),
            diagnosis_summary=deepcopy(data.get("diagnosis_summary") or {}),
            candidate_records=deepcopy(data.get("candidate_records") or []),
            chosen_action=str(data["chosen_action"]),
            action_key=str(data.get("action_key") or data["chosen_action"]),
            action_digest=str(data.get("action_digest", "")),
            config_digest=str(data.get("config_digest", "")),
            execution_config=deepcopy(data.get("execution_config") or {}),
            patch_spec=deepcopy(data.get("patch_spec")),
            post_theory_sha256=str(data["post_theory_sha256"]),
            post_decision_state_digest=str(data.get("post_decision_state_digest", "")),
            post_snapshot_digest=data.get("post_snapshot_digest"),
            transition_key_sha256=str(data.get("transition_key_sha256", "")),
            transition_record_digest=str(data.get("transition_record_digest", "")),
            historical_cost=deepcopy(data.get("historical_cost") or {}),
            verifier_version=str(data.get("verifier_version", DEFAULT_VERIFIER_VERSION)),
            step_report=deepcopy(data.get("step_report") or {}),
            post_theory_snapshot=deepcopy(data.get("post_theory_snapshot")),
            is_counterfactual_branch=bool(data.get("is_counterfactual_branch", False)),
        )


def _serialize_step_report(report: M11StepReport) -> dict[str, Any]:
    raw = asdict(report)
    raw["initial_rmse"] = _safe_float_json(report.initial_rmse)
    raw["final_rmse"] = _safe_float_json(report.final_rmse)
    return raw


def _deserialize_step_report(data: dict[str, Any]) -> M11StepReport:
    d = deepcopy(data)
    d["initial_rmse"] = float("inf") if d.get("initial_rmse") is None else float(d["initial_rmse"])
    d["final_rmse"] = float("inf") if d.get("final_rmse") is None else float(d["final_rmse"])
    return M11StepReport(**d)


class TrajectoryRecorder:
    """Non-invasive instance wrapper logging complete M12.0–M12.1 decision, identity, & cost traces."""

    def __init__(
        self,
        jsonl_path: str | Path | None = None,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
        store_post_snapshots: bool = True,
    ) -> None:
        self.jsonl_path: Path | None = Path(jsonl_path) if jsonl_path is not None else None
        self.verifier_version = str(verifier_version)
        self.store_post_snapshots = bool(store_post_snapshots)
        self.steps: list[RevisionTrajectoryStep] = []
        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def _append_step(self, step_rec: RevisionTrajectoryStep) -> None:
        self.steps.append(step_rec)
        if self.jsonl_path is not None:
            line = json.dumps(step_rec.to_dict(), sort_keys=True, ensure_ascii=False) + "\n"
            with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(line)

    def run_step(
        self,
        engine: DialecticalRevisionEngine,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        *,
        action_key_override: str | None = None,
        patch_spec: dict[str, Any] | None = None,
        is_counterfactual_branch: bool = False,
    ) -> M11StepReport:
        """Execute `engine.hegel_step(theory, obs)` while recording full `R3-04` state/action/config digests."""
        pre_sha = compute_theory_semantic_digest(theory)
        prefix_digest = compute_evidence_prefix_digest(theory, obs)
        pre_decision_digest = compute_decision_state_digest(theory, obs)
        exec_cfg = extract_engine_replay_config(engine, verifier_version=self.verifier_version)
        cfg_digest = compute_replay_config_digest(
            verifier_version=exec_cfg["verifier_version"],
            arm=exec_cfg["arm"],
            allowed_actions=exec_cfg["allowed_actions"],
            use_blanket=exec_cfg["use_blanket"],
            has_active_query_oracle=exec_cfg["has_active_query_oracle"],
            has_external_proposer=exec_cfg["has_external_proposer"],
        )

        # Capture pre-step diagnosis without mutating `theory.obligations` or `verification_receipts`
        pred_pre = theory.predict_observation_detailed(obs)
        diag_pre = ContradictionEngine.diagnose(theory, obs, prediction=pred_pre)
        diag_summary = {
            "conflict_kind": diag_pre.conflict_kind,
            "initial_execution_status": pred_pre.execution_status,
            "initial_rmse": _safe_float_json(diag_pre.residual_rmse),
            "tolerance": float(obs.tolerance),
            "recommended_actions": list(diag_pre.recommended_actions),
        }

        candidate_records: list[dict[str, Any]] = []
        orig_eval_fn = engine.evaluate_candidate
        step_ev_start = len(theory.verification_receipts.events)
        t_step0 = time.perf_counter()

        def _instrumented_evaluate_candidate(
            th_arg: GlobalTheoryState,
            obs_arg: WorldObservation,
            proposal: CandidateProposal,
            **kwargs: Any,
        ) -> CandidateProposal:
            ev_idx_start = len(th_arg.verification_receipts.events)
            t_c0 = time.perf_counter()
            evaluated_prop = orig_eval_fn(th_arg, obs_arg, proposal, **kwargs)
            c_elapsed_ms = (time.perf_counter() - t_c0) * 1000.0
            new_events = th_arg.verification_receipts.events[ev_idx_start:]
            verifier_calls = sum(1 for e in new_events if e["kind"] == "explain_obligation")
            cert_reuses = sum(1 for e in new_events if e["kind"] == "cert_reuse")

            cand_sha = evaluated_prop.candidate_theory.theory_sha256()
            patch_digest = canonical_json_hash(
                {
                    "action": evaluated_prop.action,
                    "primary_node_id": evaluated_prop.primary_node_id,
                    "candidate_theory_sha256": cand_sha,
                },
                length=64,
            )
            candidate_records.append(
                {
                    "action": evaluated_prop.action,
                    "primary_node_id": evaluated_prop.primary_node_id,
                    "patch_digest": patch_digest,
                    "approved": bool(evaluated_prop.gate_passed),
                    "objective": _safe_float_json(evaluated_prop.objective_score),
                    "predicted_loss": _safe_float_json(evaluated_prop.new_loss),
                    "history_loss": _safe_float_json(evaluated_prop.history_loss),
                    "mdl_bits": _safe_float_json(evaluated_prop.mdl_bits),
                    "rejection_reason": "" if evaluated_prop.gate_passed else str(evaluated_prop.gate_reason),
                    "verifier_calls": int(verifier_calls),
                    "cert_reuses": int(cert_reuses),
                    "elapsed_ms": round(float(c_elapsed_ms), 4),
                }
            )
            return evaluated_prop

        engine.evaluate_candidate = _instrumented_evaluate_candidate  # type: ignore[method-assign]
        try:
            report = engine.hegel_step(theory, obs)
        finally:
            engine.evaluate_candidate = orig_eval_fn  # type: ignore[method-assign]

        step_elapsed_ms = (time.perf_counter() - t_step0) * 1000.0
        step_events = theory.verification_receipts.events[step_ev_start:]
        historical_cost = {
            "explain_obligation_calls": sum(1 for e in step_events if e["kind"] == "explain_obligation"),
            "candidate_eval_calls": sum(1 for e in step_events if e["kind"] == "candidate_eval"),
            "rejected_candidate_work_calls": sum(1 for e in step_events if e["kind"] == "rejected_candidate_work"),
            "cert_reuse_calls": sum(1 for e in step_events if e["kind"] == "cert_reuse"),
            "elapsed_ms": round(float(step_elapsed_ms), 4),
        }

        post_sha = compute_theory_semantic_digest(theory)
        post_decision_digest = compute_decision_state_digest(theory)
        act_key = action_key_override if action_key_override is not None else report.chosen_action
        act_digest = compute_action_spec_digest(
            act_key,
            patch_spec=patch_spec,
            allowed_actions=exec_cfg["allowed_actions"],
        )
        snap = theory.snapshot() if self.store_post_snapshots else None
        snap_digest = compute_snapshot_content_digest(snap)
        step_rep_dict = _serialize_step_report(report)
        lookup_key = compute_transition_lookup_key(pre_decision_digest, act_digest, cfg_digest)
        rec_digest = compute_transition_record_digest(
            pre_theory_sha256=pre_sha,
            pre_decision_state_digest=pre_decision_digest,
            evidence_prefix_digest=prefix_digest,
            action_digest=act_digest,
            config_digest=cfg_digest,
            chosen_action=report.chosen_action,
            post_theory_sha256=post_sha,
            post_decision_state_digest=post_decision_digest,
            post_snapshot_digest=snap_digest,
            step_report=step_rep_dict,
            historical_cost=historical_cost,
        )

        step_rec = RevisionTrajectoryStep(
            step_index=obs.step_index,
            pre_theory_sha256=pre_sha,
            pre_decision_state_digest=pre_decision_digest,
            evidence_prefix_digest=prefix_digest,
            incoming_evidence_id=obs.evidence_id,
            incoming_observation_digest=obs.observation_digest(),
            diagnosis_summary=diag_summary,
            candidate_records=candidate_records,
            chosen_action=report.chosen_action,
            action_key=act_key,
            action_digest=act_digest,
            config_digest=cfg_digest,
            execution_config=exec_cfg,
            patch_spec=patch_spec,
            post_theory_sha256=post_sha,
            post_decision_state_digest=post_decision_digest,
            post_snapshot_digest=snap_digest,
            transition_key_sha256=lookup_key,
            transition_record_digest=rec_digest,
            historical_cost=historical_cost,
            verifier_version=self.verifier_version,
            step_report=step_rep_dict,
            post_theory_snapshot=snap,
            is_counterfactual_branch=is_counterfactual_branch,
        )
        self._append_step(step_rec)
        return report

    def wrap_engine(self, engine: DialecticalRevisionEngine) -> DialecticalRevisionEngine:
        """Attach recorder transparently to `engine.hegel_step` without mutating `DialecticalRevisionEngine` class."""
        orig_hegel_step = engine.hegel_step

        def _wrapped_hegel_step(theory: GlobalTheoryState, obs: WorldObservation) -> M11StepReport:
            engine.hegel_step = orig_hegel_step  # type: ignore[method-assign]
            try:
                return self.run_step(engine, theory, obs)
            finally:
                engine.hegel_step = _wrapped_hegel_step  # type: ignore[method-assign]

        engine.hegel_step = _wrapped_hegel_step  # type: ignore[method-assign]
        return engine

    @staticmethod
    def load_jsonl(path: str | Path) -> list[RevisionTrajectoryStep]:
        p = Path(path)
        if not p.exists():
            return []
        steps: list[RevisionTrajectoryStep] = []
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped:
                steps.append(RevisionTrajectoryStep.from_dict(json.loads(stripped)))
        return steps


# ============================================================================
# 2. Exact Counterfactual Replay Kernel (`M12.1` + `R3-04`)
# ============================================================================


@dataclass
class ReplayOutcome:
    """Result of querying `ExactCounterfactualReplayKernel.replay_step`.

    `source` is one of:
      - `"verified_exact_transition"` (`executed=True`)
      - `"recorded_result_only"` (`executed=False`, snapshot absent)
      - `"unknown_unrecorded"` (`executed=False`, state/action/config unrecorded)
      - `"true_counterfactual_exec"` (`executed=True`, live fallback executed)
      - `"invalid_snapshot_integrity"` (`executed=False`, when `strict_integrity_errors=False`)
    """

    source: str
    executed: bool
    proposed_action: str
    pre_theory_sha256: str
    pre_decision_state_digest: str
    evidence_prefix_digest: str
    action_digest: str
    config_digest: str
    transition_key_sha256: str
    verifier_version: str
    post_theory_sha256: str | None
    post_decision_state_digest: str | None
    transition_record_digest: str | None
    step_report: M11StepReport | None
    verifier_calls_charged: int
    actual_replay_cost: dict[str, Any]
    replayed_historical_cost: dict[str, Any] | None
    elapsed_ms: float
    reason: str = ""

    @property
    def is_exact_hit(self) -> bool:
        return self.source == "verified_exact_transition"


FallbackCounterfactualFn = Callable[
    [GlobalTheoryState, WorldObservation, str],
    M11StepReport,
]


class ExactCounterfactualReplayKernel:
    """State-exact replay kernel enforcing `K_new` uniqueness, conflict rejection, and atomic restore."""

    def __init__(
        self,
        steps: list[RevisionTrajectoryStep] | None = None,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
    ) -> None:
        self.verifier_version = str(verifier_version)
        self._index: dict[str, RevisionTrajectoryStep] = {}
        self._by_decision_state: dict[str, list[RevisionTrajectoryStep]] = {}
        self._seen_structural_shas: set[str] = set()
        self._seen_prefixes: set[tuple[str, str]] = set()
        self._seen_decision_states: set[str] = set()
        self._seen_state_verifiers: set[tuple[str, str]] = set()
        self.idempotent_duplicate_count: int = 0
        self.conflict_count: int = 0
        for step in steps or []:
            self.add_step(step)

    @staticmethod
    def _steps_semantically_identical(existing: RevisionTrajectoryStep, candidate: RevisionTrajectoryStep) -> bool:
        return (
            existing.post_theory_sha256 == candidate.post_theory_sha256
            and existing.post_decision_state_digest == candidate.post_decision_state_digest
            and existing.post_snapshot_digest == candidate.post_snapshot_digest
            and existing.chosen_action == candidate.chosen_action
            and _canonical_step_outcome_projection(existing.step_report)
            == _canonical_step_outcome_projection(candidate.step_report)
        )

    def add_step(self, step: RevisionTrajectoryStep) -> None:
        """Insert a `RevisionTrajectoryStep`; raises `ReplayKeyConflictError` on any conflicting `K_new`."""
        step.verify_record_integrity()
        k_new = step.transition_key()
        existing = self._index.get(k_new)
        if existing is not None:
            if not self._steps_semantically_identical(existing, step):
                self.conflict_count += 1
                raise ReplayKeyConflictError(
                    f"Conflicting replay transition for K_new={k_new}: "
                    f"existing post_sha={existing.post_theory_sha256} (post_decision={existing.post_decision_state_digest}) "
                    f"!= new post_sha={step.post_theory_sha256} (post_decision={step.post_decision_state_digest})"
                )
            self.idempotent_duplicate_count += 1
            return

        self._index[k_new] = step
        self._by_decision_state.setdefault(step.pre_decision_state_digest, []).append(step)
        self._seen_structural_shas.add(step.pre_theory_sha256)
        self._seen_prefixes.add((step.pre_theory_sha256, step.evidence_prefix_digest))
        self._seen_decision_states.add(step.pre_decision_state_digest)
        self._seen_state_verifiers.add((step.pre_decision_state_digest, step.verifier_version))

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
    ) -> "ExactCounterfactualReplayKernel":
        steps = TrajectoryRecorder.load_jsonl(jsonl_path)
        return cls(steps=steps, verifier_version=verifier_version)

    def recorded_transition_count(self) -> int:
        return len(self._index)

    def available_actions(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        *,
        verifier_version: str | None = None,
    ) -> list[str]:
        """Return all actions with exact recorded transitions at `compute_decision_state_digest(theory, obs)`."""
        v_ver = self.verifier_version if verifier_version is None else str(verifier_version)
        dec_dig = compute_decision_state_digest(theory, obs)
        candidates = self._by_decision_state.get(dec_dig, [])
        return sorted({st.action_key for st in candidates if st.verifier_version == v_ver})

    def _diagnose_miss(
        self,
        pre_sha: str,
        prefix_dig: str,
        pre_dec_dig: str,
        v_ver: str,
    ) -> str:
        if pre_dec_dig not in self._seen_decision_states:
            if pre_sha not in self._seen_structural_shas:
                return "divergent_pre_theory_state"
            if (pre_sha, prefix_dig) not in self._seen_prefixes:
                return "divergent_evidence_prefix"
            return "divergent_decision_state"
        if (pre_dec_dig, v_ver) not in self._seen_state_verifiers:
            return "verifier_version_mismatch"
        return "unrecorded_counterfactual_action"

    def _resolve_hit(
        self,
        *,
        pre_dec_dig: str,
        proposed_action: str,
        v_ver: str,
        patch_spec: dict[str, Any] | None,
        execution_config: dict[str, Any] | DialecticalRevisionEngine | None,
    ) -> tuple[RevisionTrajectoryStep | None, str, str, str]:
        if execution_config is not None:
            cfg_dict = (
                extract_engine_replay_config(execution_config, verifier_version=v_ver)
                if isinstance(execution_config, DialecticalRevisionEngine)
                else dict(execution_config)
            )
            allowed = cfg_dict.get("allowed_actions")
            act_dig = compute_action_spec_digest(proposed_action, patch_spec=patch_spec, allowed_actions=allowed)
            cfg_dig = compute_replay_config_digest(
                verifier_version=str(cfg_dict.get("verifier_version", v_ver)),
                arm=str(cfg_dict.get("arm", "FullHegel")),
                allowed_actions=allowed,
                use_blanket=bool(cfg_dict.get("use_blanket", True)),
                has_active_query_oracle=bool(cfg_dict.get("has_active_query_oracle", False)),
                has_external_proposer=bool(cfg_dict.get("has_external_proposer", False)),
            )
            k_new = compute_transition_lookup_key(pre_dec_dig, act_dig, cfg_dig)
            return self._index.get(k_new), act_dig, cfg_dig, k_new

        # Default lookup at exact `pre_decision_state_digest` + `proposed_action` + `verifier_version`:
        # prefers exact single-action counterfactual config (`allowed_actions == [proposed_action]`) when present.
        candidates = [
            st
            for st in self._by_decision_state.get(pre_dec_dig, [])
            if st.action_key == str(proposed_action)
            and st.verifier_version == v_ver
            and st.patch_spec == patch_spec
        ]
        if candidates:
            single_act_matches = [
                st
                for st in candidates
                if list(st.execution_config.get("allowed_actions") or []) == [str(proposed_action)]
            ]
            chosen = single_act_matches[0] if single_act_matches else candidates[0]
            return chosen, chosen.action_digest, chosen.config_digest, chosen.transition_key_sha256

        default_cfg = build_single_action_replay_config(proposed_action, verifier_version=v_ver)
        act_dig = compute_action_spec_digest(
            proposed_action,
            patch_spec=patch_spec,
            allowed_actions=default_cfg["allowed_actions"],
        )
        cfg_dig = compute_replay_config_digest(
            verifier_version=v_ver,
            arm=default_cfg["arm"],
            allowed_actions=default_cfg["allowed_actions"],
            use_blanket=default_cfg["use_blanket"],
            has_active_query_oracle=default_cfg["has_active_query_oracle"],
            has_external_proposer=default_cfg["has_external_proposer"],
        )
        k_new = compute_transition_lookup_key(pre_dec_dig, act_dig, cfg_dig)
        return None, act_dig, cfg_dig, k_new

    @staticmethod
    def _verify_and_stage_snapshot_restore(
        prior_theory: GlobalTheoryState,
        incoming_obs: WorldObservation,
        hit: RevisionTrajectoryStep,
        deserialized_report: M11StepReport | None,
    ) -> GlobalTheoryState:
        """Verify record & snapshot digests, stage restore in a temporary clone, and check post-state invariants."""
        hit.verify_record_integrity()
        assert hit.post_theory_snapshot is not None

        tmp_state = prior_theory.clone()
        try:
            tmp_state.restore(hit.post_theory_snapshot)
            tmp_state.validate_graph_integrity()
        except Exception as exc:
            raise ReplayIntegrityError(f"invalid_snapshot_integrity: restore/graph validation failed: {exc}") from exc

        if tmp_state.theory_sha256() != hit.post_theory_sha256:
            raise ReplayIntegrityError(
                f"invalid_snapshot_integrity: restored theory_sha256 ({tmp_state.theory_sha256()}) "
                f"!= advertised post_theory_sha256 ({hit.post_theory_sha256})"
            )

        restored_dec_dig = compute_decision_state_digest(tmp_state)
        if restored_dec_dig != hit.post_decision_state_digest:
            raise ReplayIntegrityError(
                f"invalid_snapshot_integrity: restored decision_state_digest ({restored_dec_dig}) "
                f"!= advertised post_decision_state_digest ({hit.post_decision_state_digest})"
            )

        # Enforce M11 non-negotiable historical retention invariant on every previously validated obligation!
        for eid, prior_obl in prior_theory.obligations.items():
            if prior_obl.ever_validated:
                post_obl = tmp_state.obligations.get(eid)
                if post_obl is None or not post_obl.ever_validated:
                    raise ReplayIntegrityError(
                        f"invalid_snapshot_integrity: ever_validated obligation {eid!r} lost validation flag on restore"
                    )
                recheck = tmp_state.explain_obligation(prior_obl.observation, update_ledger=False)
                if (
                    recheck.execution_status != "VALID_IN_SCOPE"
                    or not math.isfinite(recheck.residual_rmse)
                    or recheck.residual_rmse > prior_obl.observation.tolerance + 1e-12
                ):
                    raise ReplayIntegrityError(
                        f"invalid_snapshot_integrity: historical retention violated on {eid!r} "
                        f"(status={recheck.execution_status}, rmse={recheck.residual_rmse} > {prior_obl.observation.tolerance})"
                    )

        # Enforce prediction RMSE parity on `incoming_obs` against `hit.step_report`!
        if deserialized_report is not None and math.isfinite(deserialized_report.final_rmse):
            obs_recheck = tmp_state.explain_obligation(incoming_obs, update_ledger=False)
            if (
                not math.isfinite(obs_recheck.residual_rmse)
                or abs(obs_recheck.residual_rmse - deserialized_report.final_rmse) > 1e-8
            ):
                raise ReplayIntegrityError(
                    f"invalid_snapshot_integrity: restored incoming_obs RMSE ({obs_recheck.residual_rmse}) "
                    f"!= step_report.final_rmse ({deserialized_report.final_rmse})"
                )

        return tmp_state

    def replay_step(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        proposed_action: str,
        *,
        patch_spec: dict[str, Any] | None = None,
        execution_config: dict[str, Any] | DialecticalRevisionEngine | None = None,
        fallback_execute_fn: FallbackCounterfactualFn | None = None,
        verifier_version: str | None = None,
        mutate_theory: bool = True,
        strict_integrity_errors: bool = True,
    ) -> ReplayOutcome:
        """Replay `(theory, obs, proposed_action)` strictly on `K_new` match with atomic restore verification."""
        t0 = time.perf_counter()
        v_ver = self.verifier_version if verifier_version is None else str(verifier_version)
        pre_sha = compute_theory_semantic_digest(theory)
        prefix_dig = compute_evidence_prefix_digest(theory, obs)
        pre_dec_dig = compute_decision_state_digest(theory, obs)

        hit, act_dig, cfg_dig, k_new = self._resolve_hit(
            pre_dec_dig=pre_dec_dig,
            proposed_action=str(proposed_action),
            v_ver=v_ver,
            patch_spec=patch_spec,
            execution_config=execution_config,
        )

        if hit is not None:
            rep = _deserialize_step_report(hit.step_report) if hit.step_report else None

            # Case A: Snapshot absent (`store_post_snapshots=False`) -> `recorded_result_only` (`executed=False`)!
            if hit.post_theory_snapshot is None:
                try:
                    hit.verify_record_integrity()
                except ReplayIntegrityError as exc:
                    if strict_integrity_errors:
                        raise
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return ReplayOutcome(
                        source="invalid_snapshot_integrity",
                        executed=False,
                        proposed_action=proposed_action,
                        pre_theory_sha256=pre_sha,
                        pre_decision_state_digest=pre_dec_dig,
                        evidence_prefix_digest=prefix_dig,
                        action_digest=act_dig,
                        config_digest=cfg_dig,
                        transition_key_sha256=k_new,
                        verifier_version=v_ver,
                        post_theory_sha256=None,
                        post_decision_state_digest=None,
                        transition_record_digest=hit.transition_record_digest,
                        step_report=None,
                        verifier_calls_charged=0,
                        actual_replay_cost={"explain_obligation_calls": 0, "candidate_eval_calls": 0, "elapsed_ms": round(elapsed_ms, 4)},
                        replayed_historical_cost=None,
                        elapsed_ms=elapsed_ms,
                        reason=str(exc),
                    )

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return ReplayOutcome(
                    source="recorded_result_only",
                    executed=False,
                    proposed_action=proposed_action,
                    pre_theory_sha256=pre_sha,
                    pre_decision_state_digest=pre_dec_dig,
                    evidence_prefix_digest=prefix_dig,
                    action_digest=act_dig,
                    config_digest=cfg_dig,
                    transition_key_sha256=k_new,
                    verifier_version=v_ver,
                    post_theory_sha256=hit.post_theory_sha256,
                    post_decision_state_digest=hit.post_decision_state_digest,
                    transition_record_digest=hit.transition_record_digest,
                    step_report=rep,
                    verifier_calls_charged=0,
                    actual_replay_cost={
                        "explain_obligation_calls": 0,
                        "candidate_eval_calls": 0,
                        "elapsed_ms": round(elapsed_ms, 4),
                    },
                    replayed_historical_cost=deepcopy(hit.historical_cost),
                    elapsed_ms=elapsed_ms,
                    reason="snapshot_missing_recorded_metrics_only",
                )

            # Case B: Snapshot present -> verify digests & invariants in `tmp_state`, then commit atomically!
            try:
                self._verify_and_stage_snapshot_restore(theory, obs, hit, rep)
            except ReplayIntegrityError as exc:
                if strict_integrity_errors:
                    raise
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return ReplayOutcome(
                    source="invalid_snapshot_integrity",
                    executed=False,
                    proposed_action=proposed_action,
                    pre_theory_sha256=pre_sha,
                    pre_decision_state_digest=pre_dec_dig,
                    evidence_prefix_digest=prefix_dig,
                    action_digest=act_dig,
                    config_digest=cfg_dig,
                    transition_key_sha256=k_new,
                    verifier_version=v_ver,
                    post_theory_sha256=None,
                    post_decision_state_digest=None,
                    transition_record_digest=hit.transition_record_digest,
                    step_report=None,
                    verifier_calls_charged=0,
                    actual_replay_cost={"explain_obligation_calls": 0, "candidate_eval_calls": 0, "elapsed_ms": round(elapsed_ms, 4)},
                    replayed_historical_cost=None,
                    elapsed_ms=elapsed_ms,
                    reason=str(exc),
                )

            if mutate_theory:
                theory.restore(hit.post_theory_snapshot)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ReplayOutcome(
                source="verified_exact_transition",
                executed=True,
                proposed_action=proposed_action,
                pre_theory_sha256=pre_sha,
                pre_decision_state_digest=pre_dec_dig,
                evidence_prefix_digest=prefix_dig,
                action_digest=act_dig,
                config_digest=cfg_dig,
                transition_key_sha256=k_new,
                verifier_version=v_ver,
                post_theory_sha256=hit.post_theory_sha256,
                post_decision_state_digest=hit.post_decision_state_digest,
                transition_record_digest=hit.transition_record_digest,
                step_report=rep,
                verifier_calls_charged=0,
                actual_replay_cost={
                    "explain_obligation_calls": 0,
                    "candidate_eval_calls": 0,
                    "elapsed_ms": round(elapsed_ms, 4),
                },
                replayed_historical_cost=deepcopy(hit.historical_cost),
                elapsed_ms=elapsed_ms,
                reason="verified_decision_state_action_config_snapshot_match",
            )

        miss_reason = self._diagnose_miss(pre_sha, prefix_dig, pre_dec_dig, v_ver)
        if fallback_execute_fn is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ReplayOutcome(
                source="unknown_unrecorded",
                executed=False,
                proposed_action=proposed_action,
                pre_theory_sha256=pre_sha,
                pre_decision_state_digest=pre_dec_dig,
                evidence_prefix_digest=prefix_dig,
                action_digest=act_dig,
                config_digest=cfg_dig,
                transition_key_sha256=k_new,
                verifier_version=v_ver,
                post_theory_sha256=None,
                post_decision_state_digest=None,
                transition_record_digest=None,
                step_report=None,
                verifier_calls_charged=0,
                actual_replay_cost={
                    "explain_obligation_calls": 0,
                    "candidate_eval_calls": 0,
                    "elapsed_ms": round(elapsed_ms, 4),
                },
                replayed_historical_cost=None,
                elapsed_ms=elapsed_ms,
                reason=miss_reason,
            )

        work_theory = theory if mutate_theory else theory.clone()
        ev_before = len(work_theory.verification_receipts.events)
        live_rep = fallback_execute_fn(work_theory, obs, proposed_action)
        new_events = work_theory.verification_receipts.events[ev_before:]
        real_verifier_calls = max(
            1,
            sum(1 for e in new_events if e["kind"] == "explain_obligation"),
        )
        cand_eval_calls = sum(1 for e in new_events if e["kind"] == "candidate_eval")
        rej_calls = sum(1 for e in new_events if e["kind"] == "rejected_candidate_work")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        actual_cost = {
            "explain_obligation_calls": int(real_verifier_calls),
            "candidate_eval_calls": int(cand_eval_calls),
            "rejected_candidate_work_calls": int(rej_calls),
            "elapsed_ms": round(elapsed_ms, 4),
        }
        return ReplayOutcome(
            source="true_counterfactual_exec",
            executed=True,
            proposed_action=proposed_action,
            pre_theory_sha256=pre_sha,
            pre_decision_state_digest=pre_dec_dig,
            evidence_prefix_digest=prefix_dig,
            action_digest=act_dig,
            config_digest=cfg_dig,
            transition_key_sha256=k_new,
            verifier_version=v_ver,
            post_theory_sha256=work_theory.theory_sha256(),
            post_decision_state_digest=compute_decision_state_digest(work_theory),
            transition_record_digest=None,
            step_report=live_rep,
            verifier_calls_charged=int(real_verifier_calls),
            actual_replay_cost=actual_cost,
            replayed_historical_cost=None,
            elapsed_ms=elapsed_ms,
            reason=f"fallback_executed_after:{miss_reason}",
        )


# ============================================================================
# 3. Single-Action Counterfactual Executor & Branching Dataset Builder
# ============================================================================


def configure_single_action_engine(
    engine: DialecticalRevisionEngine,
    proposed_action: str,
) -> DialecticalRevisionEngine:
    """Restrict `engine` strictly to `proposed_action` (suppressing `_propose_local_expressions` leakage when != `Specialize`)."""
    act = str(proposed_action)
    engine.allowed_actions = frozenset({act})
    if act != "Specialize":
        engine._propose_local_expressions = lambda *args, **kwargs: []  # type: ignore[method-assign]
    return engine


def execute_single_action_counterfactual(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    proposed_action: str,
    *,
    engine_factory: Callable[[], DialecticalRevisionEngine] | None = None,
) -> M11StepReport:
    """Execute a genuine single-action counterfactual step restricted to `proposed_action`."""
    eng = engine_factory() if engine_factory is not None else DialecticalRevisionEngine(arm="FullHegel")
    configure_single_action_engine(eng, proposed_action)
    return eng.hegel_step(theory, obs)


def generate_branching_replay_dataset(
    worlds: list[Any],
    engine_factory: Callable[[], DialecticalRevisionEngine] | None = None,
    *,
    branch_actions: tuple[str, ...] = (
        "LocalRefit",
        "Specialize",
        "Generalize",
        "Reground",
        "Unify",
        "Collapse",
    ),
    max_branch_snapshots_per_world: int = 4,
    jsonl_path: str | Path | None = None,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
) -> tuple[list[RevisionTrajectoryStep], ExactCounterfactualReplayKernel]:
    """Roll out `worlds` and enumerate distinct legal counterfactual actions at contradiction snapshots."""
    factory = engine_factory or (lambda: DialecticalRevisionEngine(arm="FullHegel"))
    recorder = TrajectoryRecorder(jsonl_path=jsonl_path, verifier_version=verifier_version, store_post_snapshots=True)

    for world in worlds:
        observations: list[WorldObservation] = (
            list(world.observations) if hasattr(world, "observations") else list(world)
        )
        theory = GlobalTheoryState()
        primary_engine = factory()
        branched_here = 0

        for obs in observations:
            pre_clone = theory.clone()
            primary_rep = recorder.run_step(primary_engine, theory, obs, is_counterfactual_branch=False)

            is_nontrivial_step = (not math.isfinite(primary_rep.initial_rmse)) or (
                primary_rep.initial_rmse > obs.tolerance
            )
            if is_nontrivial_step and branched_here < max_branch_snapshots_per_world:
                branched_here += 1
                for alt_act in branch_actions:
                    alt_theory = pre_clone.clone()
                    alt_engine = configure_single_action_engine(factory(), alt_act)
                    recorder.run_step(
                        alt_engine,
                        alt_theory,
                        obs,
                        action_key_override=alt_act,
                        is_counterfactual_branch=True,
                    )

    kernel = ExactCounterfactualReplayKernel(steps=recorder.steps, verifier_version=verifier_version)
    return recorder.steps, kernel


__all__ = [
    "DEFAULT_VERIFIER_VERSION",
    "REPLAY_SCHEMA_VERSION",
    "ExactCounterfactualReplayKernel",
    "FallbackCounterfactualFn",
    "ReplayIntegrityError",
    "ReplayKeyConflictError",
    "ReplayOutcome",
    "RevisionTrajectoryStep",
    "TrajectoryRecorder",
    "build_single_action_replay_config",
    "configure_single_action_engine",
    "compute_action_spec_digest",
    "compute_decision_state_digest",
    "compute_evidence_prefix_digest",
    "compute_replay_config_digest",
    "compute_snapshot_content_digest",
    "compute_theory_semantic_digest",
    "compute_transition_lookup_key",
    "compute_transition_record_digest",
    "execute_single_action_counterfactual",
    "extract_engine_replay_config",
    "generate_branching_replay_dataset",
]
