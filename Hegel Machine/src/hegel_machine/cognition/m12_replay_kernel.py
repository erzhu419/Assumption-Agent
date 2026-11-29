"""M12.0–M12.1 — Trajectory Instrumentation & Exact Counterfactual Replay Kernel.

Prepares zero-leakage, state-exact revision trajectory data for future M12.2 meta-dialectical
policy learning without mutating `m11_dialectical_engine.py`:
  1. `RevisionTrajectoryStep` & `TrajectoryRecorder`: wraps `DialecticalRevisionEngine` at the
     instance level to log append-only JSONL records capturing `pre_theory_sha256`,
     `evidence_prefix_digest`, `diagnosis_summary`, ALL evaluated `candidate_records` (both
     approved and rejected, with `patch_digest`, `objective`, `predicted_loss`, `rejection_reason`,
     `verifier_calls`, and `elapsed_ms`), `chosen_action`, `post_theory_sha256`, and `verifier_version`.
  2. `ExactCounterfactualReplayKernel`: indexes transitions strictly by the 4-tuple
     `(pre_theory_sha256, evidence_prefix_digest, action_key, verifier_version)`.
     - Returns `source="exact_cache_hit"` ONLY on 100% verbatim state + prefix + action + verifier match.
     - NEVER fabricates counterfactual rewards or next states when `s'_t != s_t`, prefix diverges,
       action was unrecorded, or `verifier_version` changed: returns `source="unknown_unrecorded"`
       (when `fallback_execute_fn is None`) or executes true counterfactual branching via
       `fallback_execute_fn` (`source="true_counterfactual_exec"`, charging full real verifier cost).
  3. `generate_branching_replay_dataset`: enumerates legal alternative actions at decision snapshots
     on zero-token worlds to produce genuine counterfactual branching trajectories.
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
    M11StepReport,
    WorldObservation,
    canonical_json_hash,
)
from .m11_dialectical_engine import CandidateProposal, DialecticalRevisionEngine
from .m11_revision_blanket import ContradictionEngine
from .m11_theory_state import GlobalTheoryState


DEFAULT_VERIFIER_VERSION: str = "m11_v2"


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


def _safe_float_json(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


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
    step_report: dict[str, Any] = field(default_factory=dict)
    post_theory_snapshot: dict[str, Any] | None = None
    is_counterfactual_branch: bool = False

    def __post_init__(self) -> None:
        if not self.action_key:
            self.action_key = self.chosen_action

    def transition_key(self) -> tuple[str, str, str, str]:
        return (
            self.pre_theory_sha256,
            self.evidence_prefix_digest,
            self.action_key,
            self.verifier_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "pre_theory_sha256": self.pre_theory_sha256,
            "evidence_prefix_digest": self.evidence_prefix_digest,
            "incoming_evidence_id": self.incoming_evidence_id,
            "incoming_observation_digest": self.incoming_observation_digest,
            "diagnosis_summary": deepcopy(self.diagnosis_summary),
            "candidate_records": deepcopy(self.candidate_records),
            "chosen_action": self.chosen_action,
            "action_key": self.action_key,
            "post_theory_sha256": self.post_theory_sha256,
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
            evidence_prefix_digest=str(data["evidence_prefix_digest"]),
            incoming_evidence_id=str(data["incoming_evidence_id"]),
            incoming_observation_digest=str(data["incoming_observation_digest"]),
            diagnosis_summary=deepcopy(data.get("diagnosis_summary") or {}),
            candidate_records=deepcopy(data.get("candidate_records") or []),
            chosen_action=str(data["chosen_action"]),
            action_key=str(data.get("action_key") or data["chosen_action"]),
            post_theory_sha256=str(data["post_theory_sha256"]),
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
    """Non-invasive instance wrapper logging complete M12.0 decision & candidate verification traces."""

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
        is_counterfactual_branch: bool = False,
    ) -> M11StepReport:
        """Execute `engine.hegel_step(theory, obs)` while intercepting all candidate evaluations."""
        pre_sha = theory.theory_sha256()
        prefix_digest = compute_evidence_prefix_digest(theory, obs)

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

        post_sha = theory.theory_sha256()
        act_key = action_key_override if action_key_override is not None else report.chosen_action
        step_rec = RevisionTrajectoryStep(
            step_index=obs.step_index,
            pre_theory_sha256=pre_sha,
            evidence_prefix_digest=prefix_digest,
            incoming_evidence_id=obs.evidence_id,
            incoming_observation_digest=obs.observation_digest(),
            diagnosis_summary=diag_summary,
            candidate_records=candidate_records,
            chosen_action=report.chosen_action,
            action_key=act_key,
            post_theory_sha256=post_sha,
            verifier_version=self.verifier_version,
            step_report=_serialize_step_report(report),
            post_theory_snapshot=(theory.snapshot() if self.store_post_snapshots else None),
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
# 2. Exact Counterfactual Replay Kernel (`M12.1`)
# ============================================================================


@dataclass
class ReplayOutcome:
    """Result of querying `ExactCounterfactualReplayKernel.replay_step`."""

    source: str  # "exact_cache_hit" | "unknown_unrecorded" | "true_counterfactual_exec"
    executed: bool
    proposed_action: str
    pre_theory_sha256: str
    evidence_prefix_digest: str
    verifier_version: str
    post_theory_sha256: str | None
    step_report: M11StepReport | None
    verifier_calls_charged: int
    elapsed_ms: float
    reason: str = ""


FallbackCounterfactualFn = Callable[
    [GlobalTheoryState, WorldObservation, str],
    M11StepReport,
]


class ExactCounterfactualReplayKernel:
    """State-exact replay kernel rejecting off-trajectory reward fabrication."""

    def __init__(
        self,
        steps: list[RevisionTrajectoryStep] | None = None,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
    ) -> None:
        self.verifier_version = str(verifier_version)
        self._index: dict[tuple[str, str, str, str], RevisionTrajectoryStep] = {}
        self._seen_states: set[str] = set()
        self._seen_state_prefixes: set[tuple[str, str]] = set()
        self._seen_state_prefix_verifiers: set[tuple[str, str, str]] = set()
        for step in steps or []:
            self.add_step(step)

    def add_step(self, step: RevisionTrajectoryStep) -> None:
        key = step.transition_key()
        self._index[key] = step
        self._seen_states.add(step.pre_theory_sha256)
        self._seen_state_prefixes.add((step.pre_theory_sha256, step.evidence_prefix_digest))
        self._seen_state_prefix_verifiers.add(
            (step.pre_theory_sha256, step.evidence_prefix_digest, step.verifier_version)
        )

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
        """Return all actions with exact recorded transitions at `(theory, obs, verifier_version)`."""
        v_ver = self.verifier_version if verifier_version is None else str(verifier_version)
        pre_sha = theory.theory_sha256()
        pref_dig = compute_evidence_prefix_digest(theory, obs)
        return sorted(
            act
            for (s_sha, p_dig, act, ver) in self._index.keys()
            if s_sha == pre_sha and p_dig == pref_dig and ver == v_ver
        )

    def _diagnose_miss(self, pre_sha: str, prefix_dig: str, v_ver: str) -> str:
        if pre_sha not in self._seen_states:
            return "divergent_pre_theory_state"
        if (pre_sha, prefix_dig) not in self._seen_state_prefixes:
            return "divergent_evidence_prefix"
        if (pre_sha, prefix_dig, v_ver) not in self._seen_state_prefix_verifiers:
            return "verifier_version_mismatch"
        return "unrecorded_counterfactual_action"

    def replay_step(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        proposed_action: str,
        *,
        fallback_execute_fn: FallbackCounterfactualFn | None = None,
        verifier_version: str | None = None,
        mutate_theory: bool = True,
    ) -> ReplayOutcome:
        """Replay `(theory, obs, proposed_action)` ONLY on exact `(state, prefix, action, verifier)` match."""
        t0 = time.perf_counter()
        v_ver = self.verifier_version if verifier_version is None else str(verifier_version)
        pre_sha = theory.theory_sha256()
        prefix_dig = compute_evidence_prefix_digest(theory, obs)
        key = (pre_sha, prefix_dig, str(proposed_action), v_ver)

        hit = self._index.get(key)
        if hit is not None:
            if mutate_theory and hit.post_theory_snapshot is not None:
                theory.restore(hit.post_theory_snapshot)
            rep = _deserialize_step_report(hit.step_report) if hit.step_report else None
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ReplayOutcome(
                source="exact_cache_hit",
                executed=True,
                proposed_action=proposed_action,
                pre_theory_sha256=pre_sha,
                evidence_prefix_digest=prefix_dig,
                verifier_version=v_ver,
                post_theory_sha256=hit.post_theory_sha256,
                step_report=rep,
                verifier_calls_charged=0,
                elapsed_ms=elapsed_ms,
                reason="exact_state_prefix_action_verifier_match",
            )

        miss_reason = self._diagnose_miss(pre_sha, prefix_dig, v_ver)
        if fallback_execute_fn is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ReplayOutcome(
                source="unknown_unrecorded",
                executed=False,
                proposed_action=proposed_action,
                pre_theory_sha256=pre_sha,
                evidence_prefix_digest=prefix_dig,
                verifier_version=v_ver,
                post_theory_sha256=None,
                step_report=None,
                verifier_calls_charged=0,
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ReplayOutcome(
            source="true_counterfactual_exec",
            executed=True,
            proposed_action=proposed_action,
            pre_theory_sha256=pre_sha,
            evidence_prefix_digest=prefix_dig,
            verifier_version=v_ver,
            post_theory_sha256=work_theory.theory_sha256(),
            step_report=live_rep,
            verifier_calls_charged=real_verifier_calls,
            elapsed_ms=elapsed_ms,
            reason=f"fallback_executed_after:{miss_reason}",
        )


# ============================================================================
# 3. Single-Action Counterfactual Executor & Branching Dataset Builder
# ============================================================================


def execute_single_action_counterfactual(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    proposed_action: str,
    *,
    engine_factory: Callable[[], DialecticalRevisionEngine] | None = None,
) -> M11StepReport:
    """Execute a genuine single-action counterfactual step restricted to `proposed_action`."""
    eng = engine_factory() if engine_factory is not None else DialecticalRevisionEngine(arm="FullHegel")
    eng.allowed_actions = frozenset({str(proposed_action)})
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
                    if alt_act == primary_rep.chosen_action:
                        continue
                    alt_theory = pre_clone.clone()
                    alt_engine = factory()
                    alt_engine.allowed_actions = frozenset({alt_act})
                    recorder.run_step(
                        alt_engine,
                        alt_theory,
                        obs,
                        action_key_override=alt_act,
                        is_counterfactual_branch=True,
                    )

    kernel = ExactCounterfactualReplayKernel(steps=recorder.steps, verifier_version=verifier_version)
    return recorder.steps, kernel
