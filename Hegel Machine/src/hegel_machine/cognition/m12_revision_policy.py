"""M12.2 — Learned Dialectical Revision Policy, Safety-Preserving Guided Search, & N=24 Suite (`R3-08c`).

Implements Round 3 closures (`P0-04`, `P1-07`, `P1-08`, `P2-03`, `R3-04`, `R3-07c`, `R3-08c`) without
mutating `m11_dialectical_engine.py` or `m11_theory_state.py`:

  1. **Public Leak-Free Cost-Aware Feature Extraction (`extract_policy_state_features`)**:
     Extracts 24 strictly public structural, diagnostic, and revision-blanket cost features (including
     affected obligation count, estimated dependency closure size, obligation backlog, residual ratio,
     parameter dimension proxy, and estimated row-level verification work).
  2. **Deterministic Contextual Cost-Aware Ranking Policy (`LearnedRevisionPolicy`)**:
     Fits L2-regularized Newton-IRLS feasibility heads `P(gate_passed | psi)`, Ridge utility heads
     `E[exp(-2.5 * (J - J_min)) | psi]`, Ridge log-verification-cost heads `E[log1p(V) | psi]`, and a
     train-only global static prior order (`train_only_static_order`), distinguishing
     `canonical_weights_sha256` from raw `file_bytes_sha256`.
  3. **Honest Logged-Support & Transition Consistency Check (`evaluate_logged_support_transition_consistency`)**:
     Executes the deployed policy ranking rule WITHOUT peeking at logged future success outcomes,
     reporting `drift_status = "not_evaluated"` (`zero_drift_verified = None`) whenever `exact_cache_hits == 0`.
  4. **Fair Identical Guided Search Contract (`PolicyGuidedRevisionEngine`)**:
     Shares identical candidate generation, `guided_family_budget = 2`, fail-safe fallback, sparse `Unify`
     eligibility, and `max_candidate_evals_per_step` hard evaluation cap across `learned`, `random`, and
     `static_train_prior` modes while tracking `policy_cpu_ms` and `fit_eval_cpu_ms`.
  5. **Frozen `N = 24` Confirmation Suite Builder (`build_m12_confirmation_n24_suite`)**:
     2x2 crossed design (`12` `same_family_new_parameters` [`6` medium + `6` deeper 3–4 layer coupled] +
     `12` `structural_and_mechanism_holdout` [`6` medium + `6` deeper 3–4 layer coupled], `0` fake nodes).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .m11_benchmark_worlds import (
    HiddenWorldEpisode,
    _SAFE_FEATURE_POOLS,
    _confounded_posterior_z,
    _deterministic_box_muller_noise,
    _make_observation,
    _make_probe,
    assert_world_zero_leakage,
    build_blind_multiworld_suite,
)
from .m11_contracts import (
    EvaluationProbe,
    M11StepReport,
    RevisionBlanketResult,
    WorldObservation,
    canonical_json_hash,
)
from .m11_dialectical_engine import CandidateProposal, DialecticalRevisionEngine
from .m11_revision_blanket import (
    ConflictDiagnosis,
    ContradictionEngine,
    DynamicRevisionBlanket,
    M11_CONFLICT_CAUSES,
)
from .m11_theory_state import GlobalTheoryState
from .m12_replay_kernel import (
    DEFAULT_VERIFIER_VERSION,
    ExactCounterfactualReplayKernel,
    RevisionTrajectoryStep,
    TrajectoryRecorder,
    build_single_action_replay_config,
    configure_single_action_engine,
    compute_decision_state_digest,
    compute_evidence_prefix_digest,
    execute_single_action_counterfactual,
)


POLICY_OPERATOR_FAMILIES: tuple[str, ...] = (
    "LocalRefit",
    "AncestorReweight",
    "Specialize",
    "LocalExpr",
    "Generalize",
    "Reground",
    "Unify",
    "Collapse",
    "Merge",
)

# Natural local-to-global complexity tie-break order
STATIC_HEURISTIC_FAMILY_ORDER: tuple[str, ...] = (
    "LocalRefit",
    "AncestorReweight",
    "Specialize",
    "LocalExpr",
    "Unify",
    "Generalize",
    "Reground",
    "Collapse",
    "Merge",
)

PUBLIC_BASE_FEATURE_NAMES: tuple[str, ...] = (
    *[f"conflict_is_{c}" for c in M11_CONFLICT_CAUSES],
    "has_active_explanation_path",
    "log_rmse_to_tol_ratio",
    "is_interventional",
    "log_rows_per_feature",
    "is_sparse_batch",
    "active_domain_nodes_scaled",
    "active_scoped_branches_scaled",
    "has_shared_ancestor_in_path",
    "cross_domain_donor_nodes_scaled",
    "unresolved_backlog_scaled",
    "blanket_reverify_fraction",
    "blanket_expanded_global",
    # Lightweight public cost-aware features (`R3-08c` / `P2-03`):
    "affected_obligations_log",
    "dependency_closure_size_log",
    "total_obligations_backlog_log",
    "candidate_param_dim_scaled",
    "estimated_verify_rows_log",
)


def extract_policy_state_features(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult,
) -> np.ndarray:
    """Extract strictly public, zero-leakage 24-D state & cost vector `phi(H_t, obs_t, diag_t, blanket_t)`."""
    conflict_onehot = [1.0 if diagnosis.conflict_kind == c else 0.0 for c in M11_CONFLICT_CAUSES]
    has_path = 1.0 if bool(diagnosis.explanation_path) else 0.0

    raw_ratio = diagnosis.residual_rmse / max(float(obs.tolerance), 1e-6)
    log_ratio = math.log1p(min(50.0, raw_ratio)) if math.isfinite(raw_ratio) and raw_ratio >= 0.0 else 4.0

    is_int = 1.0 if obs.is_interventional else 0.0
    n_rows = len(obs.x_rows)
    n_feats = max(1, len(obs.feature_names))
    log_density = math.log1p(float(n_rows) / float(n_feats))
    is_sparse = 1.0 if n_rows <= (len(obs.feature_names) + 3) else 0.0

    dom_active = theory.active_nodes(obs.domain)
    dom_active_scaled = min(10.0, float(len(dom_active))) / 5.0
    scoped_cnt = sum(1 for nd in dom_active if nd.layer_role == "scoped_branch")
    scoped_scaled = min(10.0, float(scoped_cnt)) / 5.0

    has_shared_anc = 1.0 if (
        len(diagnosis.explanation_path) >= 2
        or any(
            theory.nodes.get(nid) is not None and theory.nodes[nid].domain in {"*", "global", "abstract"}
            for nid in diagnosis.explanation_path
        )
    ) else 0.0

    donor_cnt = sum(1 for nd in theory.active_nodes() if nd.domain != obs.domain)
    donor_scaled = min(10.0, float(donor_cnt)) / 5.0

    unresolved_cnt = sum(
        1 for obl in theory.obligations.values() if obl.epistemic_status in {"unresolved", "refuted"}
    )
    unresolved_scaled = min(10.0, float(unresolved_cnt)) / 5.0

    n_obls = max(1, len(theory.obligations))
    n_reverify = len(blanket.obligations_to_reverify)
    reverify_frac = min(1.0, float(n_reverify) / float(n_obls))
    exp_global = 1.0 if blanket.expanded_to_global else 0.0

    # Public cost-aware features
    affected_obls_log = math.log1p(float(n_reverify))
    dep_closure_log = math.log1p(float(len(blanket.b_verify_nodes)))
    total_backlog_log = math.log1p(float(len(theory.obligations)))
    param_dim_scaled = min(10.0, float(len(obs.feature_names) + 1)) / 5.0
    est_verify_rows = n_rows + sum(
        len(theory.obligations[eid].observation.x_rows)
        for eid in blanket.obligations_to_reverify
        if eid in theory.obligations
    )
    est_verify_rows_log = math.log1p(float(est_verify_rows))

    return np.asarray(
        [
            *conflict_onehot,
            has_path,
            log_ratio,
            is_int,
            log_density,
            is_sparse,
            dom_active_scaled,
            scoped_scaled,
            has_shared_anc,
            donor_scaled,
            unresolved_scaled,
            reverify_frac,
            exp_global,
            affected_obls_log,
            dep_closure_log,
            total_backlog_log,
            param_dim_scaled,
            est_verify_rows_log,
        ],
        dtype=float,
    )


def _expand_contextual_design(phi_norm: np.ndarray) -> np.ndarray:
    """Expand standardized base features `phi` (`N, 24`) with structural & cost regime interactions + bias."""
    single = phi_norm.ndim == 1
    arr = phi_norm.reshape(1, -1) if single else phi_norm
    n = arr.shape[0]

    # Conflict indicators (`0..6`) crossed with key structural & cost indicators:
    # 7=has_path, 9=is_interventional, 11=is_sparse, 12=dom_active, 14=has_shared_anc, 15=donor, 19=affected_obls_log
    conflicts = arr[:, :7]
    key_indices = [idx for idx in (7, 9, 11, 12, 14, 15, 19) if idx < arr.shape[1]]
    key_struct = arr[:, key_indices]
    interactions = [conflicts * key_struct[:, [k]] for k in range(key_struct.shape[1])]
    psi = np.hstack([arr, *interactions, np.ones((n, 1), dtype=float)])
    return psi[0] if single else psi


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _fit_l2_logistic_irls(psi: np.ndarray, y_bin: np.ndarray, l2_reg: float = 1.2, max_iter: int = 25) -> np.ndarray:
    """Deterministic Newton-IRLS solver for L2-regularized binary logistic regression."""
    n, d = psi.shape
    w = np.zeros(d, dtype=float)
    if n == 0:
        return w
    reg_mat = l2_reg * np.eye(d, dtype=float)
    reg_mat[-1, -1] = 0.05  # weak regularization on intercept

    for _ in range(max_iter):
        probs = _sigmoid(psi @ w)
        grad = psi.T @ (probs - y_bin) + reg_mat @ w
        weights_diag = np.maximum(probs * (1.0 - probs), 1e-5)
        hess = (psi.T * weights_diag[None, :]) @ psi + reg_mat
        step = np.linalg.solve(hess, grad)
        w = w - step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return w


def _fit_l2_ridge(psi: np.ndarray, y_target: np.ndarray, l2_reg: float = 1.0) -> np.ndarray:
    n, d = psi.shape
    if n == 0:
        return np.zeros(d, dtype=float)
    reg_mat = l2_reg * np.eye(d, dtype=float)
    reg_mat[-1, -1] = 0.05
    return np.linalg.solve(psi.T @ psi + reg_mat, psi.T @ y_target)


def compute_file_bytes_sha256(path: str | Path) -> str:
    """Exact raw-file byte SHA-256 (distinct from `canonical_weights_sha256`)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ============================================================================
# 1. Counterfactual Training Snapshot Collection (`M12.0–M12.1` -> `M12.2`)
# ============================================================================


@dataclass
class CounterfactualDecisionSnapshot:
    """One decision state `(s_t, obs_t)` with counterfactual outcomes & costs across operator families."""

    pre_theory_sha256: str
    pre_decision_state_digest: str
    evidence_prefix_digest: str
    incoming_evidence_id: str
    state_features: list[float]
    family_outcomes: dict[str, dict[str, Any]]


def generate_proposals_for_family(
    engine: DialecticalRevisionEngine,
    family: str,
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    initial_rmse: float,
) -> list[CandidateProposal]:
    """Invoke ONLY the proposal generator for `family` on `engine` (zero wasted fitting on other families)."""
    if family == "LocalRefit":
        return engine._propose_local_refit(theory, obs, diagnosis.explanation_path)
    if family == "AncestorReweight":
        return engine._propose_ancestor_reweight(theory, obs, diagnosis.explanation_path)
    if family == "Specialize":
        return engine._propose_specialize(theory, obs, diagnosis.explanation_path)
    if family == "LocalExpr":
        return engine._propose_local_expressions(theory, obs, diagnosis)
    if family == "Generalize":
        return engine._propose_generalize(theory, obs, initial_rmse)
    if family == "Reground":
        return engine._propose_reground(theory, obs, initial_rmse)
    if family == "Unify":
        return engine._propose_unify(theory, obs, initial_rmse)
    if family == "Collapse":
        return engine._propose_collapse(theory, obs, initial_rmse)
    if family == "Merge":
        return engine._propose_merge_and_rewire(theory, obs, diagnosis.explanation_path)
    raise ValueError(f"Unknown operator family {family!r}")


def collect_policy_training_dataset(
    train_worlds: list[Any],
    *,
    jsonl_path: str | Path | None = None,
    max_snapshots_per_world: int = 24,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
) -> tuple[list[CounterfactualDecisionSnapshot], list[RevisionTrajectoryStep], ExactCounterfactualReplayKernel]:
    """Collect conflict-free M12.0–M12.1 branching trajectories & decision snapshots strictly from `train_worlds`."""
    recorder = TrajectoryRecorder(
        jsonl_path=jsonl_path,
        verifier_version=verifier_version,
        store_post_snapshots=True,
    )
    snapshots: list[CounterfactualDecisionSnapshot] = []

    for world in train_worlds:
        observations: list[WorldObservation] = (
            list(world.observations) if hasattr(world, "observations") else list(world)
        )
        oracle = getattr(world, "active_query_oracle", None)
        theory = GlobalTheoryState()
        primary_engine = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=oracle)
        snap_count = 0

        for obs in observations:
            pre_clone = theory.clone()
            init_obl = pre_clone.explain_obligation(obs, update_ledger=False, step_index=obs.step_index)
            init_rmse = init_obl.residual_rmse if init_obl.execution_status == "VALID_IN_SCOPE" else float("inf")
            diag = ContradictionEngine.diagnose(pre_clone, obs, prediction=init_obl.prediction_result)
            pre_blanket = DynamicRevisionBlanket.discover_blanket(
                pre_clone,
                obs,
                explanation_path=diag.explanation_path,
                diagnosis=diag,
            )

            is_contradiction = (
                (not math.isfinite(init_rmse) or init_rmse > obs.tolerance)
                and not (diag.conflict_kind == "noise_only" and bool(diag.explanation_path))
            )

            # Advance primary exhaustive trajectory (`config_digest` binds full action space -> zero key collision!)
            recorder.run_step(primary_engine, theory, obs, is_counterfactual_branch=False)

            if is_contradiction and snap_count < max_snapshots_per_world:
                snap_count += 1
                phi_vec = extract_policy_state_features(pre_clone, obs, diag, pre_blanket)
                pre_sha = pre_clone.theory_sha256()
                pre_dec_dig = compute_decision_state_digest(pre_clone, obs)
                pref_dig = compute_evidence_prefix_digest(pre_clone, obs)

                outcomes: dict[str, dict[str, Any]] = {}
                for fam in POLICY_OPERATOR_FAMILIES:
                    cf_th = pre_clone.clone()
                    cf_eng = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=oracle)
                    obs_bound = cf_th.append_observation(obs).observation
                    fam_props = generate_proposals_for_family(cf_eng, fam, cf_th, obs_bound, diag, init_rmse)
                    if not fam_props:
                        outcomes[fam] = {
                            "emitted": False,
                            "gate_passed": False,
                            "objective_score": None,
                            "new_loss": None,
                            "mdl_bits": None,
                            "verifier_calls": 0,
                            "candidate_eval_calls": 0,
                            "rejected_work_calls": 0,
                        }
                        continue

                    if fam != "LocalExpr":
                        # Record exact single-action counterfactual step (`config_digest` binds `allowed_actions=[fam]`)
                        br_th = pre_clone.clone()
                        br_eng = configure_single_action_engine(
                            DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=oracle),
                            fam,
                        )
                        recorder.run_step(
                            br_eng,
                            br_th,
                            obs,
                            action_key_override=fam,
                            is_counterfactual_branch=True,
                        )
                        last_step = recorder.steps[-1]
                        ver_calls = int(last_step.historical_cost.get("explain_obligation_calls", 0))
                        cand_calls = int(last_step.historical_cost.get("candidate_eval_calls", 0))
                        rej_calls = int(last_step.historical_cost.get("rejected_candidate_work_calls", 0))
                        valid_actions = {"Merge", "Rewire"} if fam == "Merge" else {fam}
                        approved_cands = [
                            c for c in last_step.candidate_records if c["approved"] and c["action"] in valid_actions
                        ]
                        if approved_cands:
                            best_c = min(approved_cands, key=lambda c: float(c["objective"]))
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": True,
                                "objective_score": float(best_c["objective"]),
                                "new_loss": float(best_c["predicted_loss"]),
                                "mdl_bits": float(best_c["mdl_bits"]),
                                "verifier_calls": ver_calls,
                                "candidate_eval_calls": cand_calls,
                                "rejected_work_calls": rej_calls,
                            }
                        else:
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": False,
                                "objective_score": None,
                                "new_loss": None,
                                "mdl_bits": None,
                                "verifier_calls": ver_calls,
                                "candidate_eval_calls": cand_calls,
                                "rejected_work_calls": rej_calls,
                            }
                    else:
                        ev_before = len(cf_th.verification_receipts.events)
                        evaluated_fam = [cf_eng.evaluate_candidate(cf_th, obs_bound, p, diagnosis=diag) for p in fam_props]
                        new_ev = cf_th.verification_receipts.events[ev_before:]
                        ver_calls = sum(1 for e in new_ev if e["kind"] == "explain_obligation")
                        cand_calls = sum(1 for e in new_ev if e["kind"] == "candidate_eval")
                        rej_calls = sum(1 for e in new_ev if e["kind"] == "rejected_candidate_work")
                        valid_fam = [p for p in evaluated_fam if p.gate_passed]
                        if valid_fam:
                            best_p = min(valid_fam, key=cf_eng._winner_key)
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": True,
                                "objective_score": float(best_p.objective_score),
                                "new_loss": float(best_p.new_loss),
                                "mdl_bits": float(best_p.mdl_bits),
                                "verifier_calls": int(ver_calls),
                                "candidate_eval_calls": int(cand_calls),
                                "rejected_work_calls": int(rej_calls),
                            }
                        else:
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": False,
                                "objective_score": None,
                                "new_loss": None,
                                "mdl_bits": None,
                                "verifier_calls": int(ver_calls),
                                "candidate_eval_calls": int(cand_calls),
                                "rejected_work_calls": int(rej_calls),
                            }

                snapshots.append(
                    CounterfactualDecisionSnapshot(
                        pre_theory_sha256=pre_sha,
                        pre_decision_state_digest=pre_dec_dig,
                        evidence_prefix_digest=pref_dig,
                        incoming_evidence_id=obs.evidence_id,
                        state_features=[float(v) for v in phi_vec],
                        family_outcomes=outcomes,
                    )
                )

    kernel = ExactCounterfactualReplayKernel(steps=recorder.steps, verifier_version=verifier_version)
    return snapshots, recorder.steps, kernel


# ============================================================================
# 2. Learned Contextual Cost-Aware Revision Policy (`LearnedRevisionPolicy`)
# ============================================================================


@dataclass
class LearnedRevisionPolicy:
    """Deterministic contextual ranking policy over `POLICY_OPERATOR_FAMILIES` with canonical weight SHA-256."""

    operator_families: tuple[str, ...] = POLICY_OPERATOR_FAMILIES
    feature_names: tuple[str, ...] = PUBLIC_BASE_FEATURE_NAMES
    feature_mean: list[float] = field(default_factory=list)
    feature_std: list[float] = field(default_factory=list)
    pass_weights: dict[str, list[float]] = field(default_factory=dict)
    advantage_weights: dict[str, list[float]] = field(default_factory=dict)
    cost_weights: dict[str, list[float]] = field(default_factory=dict)
    empirical_pass_prior: dict[str, float] = field(default_factory=dict)
    empirical_utility_over_cost_prior: dict[str, float] = field(default_factory=dict)
    train_only_static_order: tuple[str, ...] = STATIC_HEURISTIC_FAMILY_ORDER
    cost_penalty_alpha: float = 0.12
    train_snapshot_count: int = 0
    training_seed_tag: str = ""
    weights_sha256: str = ""

    @property
    def canonical_weights_sha256(self) -> str:
        return self.weights_sha256

    def compute_weights_sha256(self) -> str:
        """Compute canonical rounded-parameter SHA-256 (distinct from raw JSON `file_bytes_sha256`)."""
        return canonical_json_hash(
            {
                "schema_version": "m12_2_learned_revision_policy_v2_r3",
                "operator_families": list(self.operator_families),
                "feature_names": list(self.feature_names),
                "train_only_static_order": list(self.train_only_static_order),
                "cost_penalty_alpha": round(float(self.cost_penalty_alpha), 8),
                "feature_mean": [round(v, 10) for v in self.feature_mean],
                "feature_std": [round(v, 10) for v in self.feature_std],
                "pass_weights": {
                    k: [round(v, 10) for v in vals] for k, vals in sorted(self.pass_weights.items())
                },
                "advantage_weights": {
                    k: [round(v, 10) for v in vals] for k, vals in sorted(self.advantage_weights.items())
                },
                "cost_weights": {
                    k: [round(v, 10) for v in vals] for k, vals in sorted(self.cost_weights.items())
                },
            },
            length=64,
        )

    @classmethod
    def fit(
        cls,
        snapshots: list[CounterfactualDecisionSnapshot],
        *,
        training_seed_tag: str = "train_seed_7026",
        l2_reg: float = 1.0,
        cost_penalty_alpha: float = 0.12,
    ) -> "LearnedRevisionPolicy":
        if not snapshots:
            raise ValueError("LearnedRevisionPolicy.fit requires non-empty CounterfactualDecisionSnapshots")

        phi_mat = np.asarray([s.state_features for s in snapshots], dtype=float)
        f_mean = np.mean(phi_mat, axis=0)
        f_std = np.std(phi_mat, axis=0)
        f_std_safe = np.where(f_std < 1e-6, 1.0, f_std)
        phi_norm = (phi_mat - f_mean[None, :]) / f_std_safe[None, :]
        psi_mat = _expand_contextual_design(phi_norm)
        n_snaps, d_psi = psi_mat.shape

        pass_weights: dict[str, list[float]] = {}
        adv_weights: dict[str, list[float]] = {}
        cost_weights: dict[str, list[float]] = {}
        pass_priors: dict[str, float] = {}
        util_cost_priors: dict[str, float] = {}

        j_mins = np.full(n_snaps, np.nan, dtype=float)
        for idx, snap in enumerate(snapshots):
            passing_js = [
                float(out["objective_score"])
                for out in snap.family_outcomes.values()
                if out.get("gate_passed") and out.get("objective_score") is not None
            ]
            if passing_js:
                j_mins[idx] = min(passing_js)

        for fam in POLICY_OPERATOR_FAMILIES:
            y_pass = np.asarray(
                [1.0 if s.family_outcomes.get(fam, {}).get("gate_passed", False) else 0.0 for s in snapshots],
                dtype=float,
            )
            y_emitted = np.asarray(
                [1.0 if s.family_outcomes.get(fam, {}).get("emitted", False) else 0.0 for s in snapshots],
                dtype=float,
            )
            y_log_cost = np.asarray(
                [
                    math.log1p(max(0.0, float(s.family_outcomes.get(fam, {}).get("verifier_calls", 0))))
                    for s in snapshots
                ],
                dtype=float,
            )

            prior_p = float(np.mean(y_pass))
            pass_priors[fam] = round(prior_p, 6)

            # Empirical train-only static prior score (`gate_passed * utility / (1 + alpha * log_cost)`)
            fam_static_vals: list[float] = []
            for i, s in enumerate(snapshots):
                out_f = s.family_outcomes.get(fam, {})
                if out_f.get("gate_passed") and out_f.get("objective_score") is not None and math.isfinite(j_mins[i]):
                    u_val = math.exp(-2.5 * max(0.0, float(out_f["objective_score"]) - j_mins[i]))
                    fam_static_vals.append(u_val / (1.0 + float(cost_penalty_alpha) * float(y_log_cost[i])))
                else:
                    fam_static_vals.append(0.0)
            util_cost_priors[fam] = round(float(np.mean(fam_static_vals)), 6)

            if float(np.sum(y_pass)) == 0.0:
                w_p = np.zeros(d_psi, dtype=float)
                w_p[-1] = -6.0
                w_a = np.zeros(d_psi, dtype=float)
                w_a[-1] = 0.2
            elif float(np.sum(y_pass)) == float(n_snaps):
                w_p = np.zeros(d_psi, dtype=float)
                w_p[-1] = 6.0
                y_opt = np.asarray(
                    [
                        math.exp(-2.5 * max(0.0, float(s.family_outcomes[fam]["objective_score"]) - j_mins[i]))
                        for i, s in enumerate(snapshots)
                    ],
                    dtype=float,
                )
                w_a = _fit_l2_ridge(psi_mat, y_opt, l2_reg=l2_reg)
            else:
                w_p = _fit_l2_logistic_irls(psi_mat, y_pass, l2_reg=l2_reg)
                pass_mask = y_pass > 0.5
                y_opt_sub = np.asarray(
                    [
                        math.exp(-2.5 * max(0.0, float(snapshots[i].family_outcomes[fam]["objective_score"]) - j_mins[i]))
                        for i in np.flatnonzero(pass_mask)
                    ],
                    dtype=float,
                )
                w_a = _fit_l2_ridge(psi_mat[pass_mask], y_opt_sub, l2_reg=l2_reg)

            emit_mask = y_emitted > 0.5
            if np.any(emit_mask):
                w_c = _fit_l2_ridge(psi_mat[emit_mask], y_log_cost[emit_mask], l2_reg=l2_reg)
            else:
                w_c = np.zeros(d_psi, dtype=float)

            pass_weights[fam] = [float(v) for v in w_p]
            adv_weights[fam] = [float(v) for v in w_a]
            cost_weights[fam] = [float(v) for v in w_c]

        train_static_order = tuple(
            sorted(
                POLICY_OPERATOR_FAMILIES,
                key=lambda f: (-util_cost_priors[f], STATIC_HEURISTIC_FAMILY_ORDER.index(f)),
            )
        )

        policy = cls(
            operator_families=POLICY_OPERATOR_FAMILIES,
            feature_names=PUBLIC_BASE_FEATURE_NAMES,
            feature_mean=[float(v) for v in f_mean],
            feature_std=[float(v) for v in f_std_safe],
            pass_weights=pass_weights,
            advantage_weights=adv_weights,
            cost_weights=cost_weights,
            empirical_pass_prior=pass_priors,
            empirical_utility_over_cost_prior=util_cost_priors,
            train_only_static_order=train_static_order,
            cost_penalty_alpha=float(cost_penalty_alpha),
            train_snapshot_count=n_snaps,
            training_seed_tag=training_seed_tag,
        )
        policy.weights_sha256 = policy.compute_weights_sha256()
        return policy

    def score_families(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> dict[str, float]:
        phi = extract_policy_state_features(theory, obs, diagnosis, blanket)
        mean_arr = np.asarray(self.feature_mean, dtype=float)
        std_arr = np.asarray(self.feature_std, dtype=float)
        if phi.shape[0] != mean_arr.shape[0]:
            phi = phi[: mean_arr.shape[0]]
        phi_norm = (phi - mean_arr) / np.where(std_arr < 1e-6, 1.0, std_arr)
        psi = _expand_contextual_design(phi_norm)

        scores: dict[str, float] = {}
        for fam in self.operator_families:
            wp = np.asarray(self.pass_weights[fam], dtype=float)
            wa = np.asarray(self.advantage_weights[fam], dtype=float)
            p_hat = float(_sigmoid(np.asarray(float(np.dot(wp, psi)))).item())
            r_hat = float(np.clip(float(np.dot(wa, psi)), 0.05, 1.50))
            if fam in self.cost_weights and len(self.cost_weights[fam]) == len(psi):
                wc = np.asarray(self.cost_weights[fam], dtype=float)
                c_hat = float(np.clip(float(np.dot(wc, psi)), 0.0, 8.0))
            else:
                c_hat = 0.0
            scores[fam] = (p_hat * r_hat) / (1.0 + float(self.cost_penalty_alpha) * c_hat)
        return scores

    def rank_families(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> list[str]:
        scores = self.score_families(theory, obs, diagnosis, blanket)
        return sorted(
            self.operator_families,
            key=lambda fam: (-scores[fam], self.operator_families.index(fam)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "m12_2_learned_revision_policy_v2_r3",
            "operator_families": list(self.operator_families),
            "feature_names": list(self.feature_names),
            "train_only_static_order": list(self.train_only_static_order),
            "cost_penalty_alpha": float(self.cost_penalty_alpha),
            "feature_mean": list(self.feature_mean),
            "feature_std": list(self.feature_std),
            "pass_weights": deepcopy(self.pass_weights),
            "advantage_weights": deepcopy(self.advantage_weights),
            "cost_weights": deepcopy(self.cost_weights),
            "empirical_pass_prior": deepcopy(self.empirical_pass_prior),
            "empirical_utility_over_cost_prior": deepcopy(self.empirical_utility_over_cost_prior),
            "train_snapshot_count": int(self.train_snapshot_count),
            "training_seed_tag": self.training_seed_tag,
            "canonical_weights_sha256": self.weights_sha256,
            "weights_sha256": self.weights_sha256,
            "hash_semantics_note": (
                "canonical_weights_sha256 hashes 10-decimal rounded canonical JSON parameters; "
                "use compute_file_bytes_sha256(path) for raw JSON file byte digest."
            ),
        }

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not self.weights_sha256:
            self.weights_sha256 = self.compute_weights_sha256()
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "LearnedRevisionPolicy":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        saved_sha = str(data.get("canonical_weights_sha256") or data["weights_sha256"])
        pol = cls(
            operator_families=tuple(str(x) for x in data["operator_families"]),
            feature_names=tuple(str(x) for x in data.get("feature_names", PUBLIC_BASE_FEATURE_NAMES)),
            feature_mean=[float(v) for v in data["feature_mean"]],
            feature_std=[float(v) for v in data["feature_std"]],
            pass_weights={str(k): [float(v) for v in vals] for k, vals in data["pass_weights"].items()},
            advantage_weights={str(k): [float(v) for v in vals] for k, vals in data["advantage_weights"].items()},
            cost_weights={str(k): [float(v) for v in vals] for k, vals in (data.get("cost_weights") or {}).items()},
            empirical_pass_prior={str(k): float(v) for k, v in data["empirical_pass_prior"].items()},
            empirical_utility_over_cost_prior={
                str(k): float(v) for k, v in (data.get("empirical_utility_over_cost_prior") or {}).items()
            },
            train_only_static_order=tuple(
                str(x) for x in data.get("train_only_static_order", STATIC_HEURISTIC_FAMILY_ORDER)
            ),
            cost_penalty_alpha=float(data.get("cost_penalty_alpha", 0.12)),
            train_snapshot_count=int(data["train_snapshot_count"]),
            training_seed_tag=str(data.get("training_seed_tag", "")),
            weights_sha256=saved_sha,
        )
        if pol.weights_sha256 != pol.compute_weights_sha256():
            raise ValueError("Policy weights_sha256 / canonical_weights_sha256 integrity check failed")
        return pol


# ============================================================================
# 3. Safety-Preserving Budgeted Online Search (`PolicyGuidedRevisionEngine`)
# ============================================================================


class PolicyGuidedRevisionEngine:
    """Instance-level guided search wrapper around `DialecticalRevisionEngine` (zero gate bypass!).

    All guided modes share identical candidate generators, `guided_family_budget` (non-empty operator
    family budget before fail-safe fallback), `early_accept_new_loss`, `max_candidate_evals_per_step`
    hard evaluation cap, and M11 consistency/retention gates:
      - `mode="learned"`: contextual ranking via `LearnedRevisionPolicy`
      - `mode="static_train_prior"`: fixed global priority learned strictly from training snapshots
      - `mode="static_heuristic"`: fixed local-to-global order
      - `mode="random"`: seeded deterministic uniform random operator order per step
    """

    def __init__(
        self,
        base_engine: DialecticalRevisionEngine,
        *,
        mode: str = "learned",
        learned_policy: LearnedRevisionPolicy | None = None,
        guided_family_budget: int = 2,
        top_k_families: int | None = None,
        early_accept_new_loss: float = 0.65,
        max_candidate_evals_per_step: int = 24,
        random_seed: int = 202612,
        static_family_order: tuple[str, ...] | None = None,
    ) -> None:
        if mode not in {"learned", "static_train_prior", "static_heuristic", "random"}:
            raise ValueError(f"Unsupported PolicyGuidedRevisionEngine mode: {mode!r}")
        if mode == "learned" and learned_policy is None:
            raise ValueError("mode='learned' requires a trained LearnedRevisionPolicy")
        if mode == "static_train_prior" and learned_policy is None and static_family_order is None:
            raise ValueError("mode='static_train_prior' requires learned_policy or static_family_order")

        resolved_budget = int(top_k_families) if top_k_families is not None else int(guided_family_budget)
        self.engine = base_engine
        self.mode = mode
        self.learned_policy = learned_policy
        self.guided_family_budget = max(1, resolved_budget)
        self.top_k_families = self.guided_family_budget  # legacy attribute alias
        self.early_accept_new_loss = float(early_accept_new_loss)
        self.max_candidate_evals_per_step = max(2, int(max_candidate_evals_per_step))
        self.random_seed = int(random_seed)
        self.static_family_order = (
            tuple(static_family_order)
            if static_family_order is not None
            else (
                learned_policy.train_only_static_order
                if learned_policy is not None
                else STATIC_HEURISTIC_FAMILY_ORDER
            )
        )
        self._step_counter: int = 0
        self.policy_cpu_ms_total: float = 0.0
        self.fit_eval_cpu_ms_total: float = 0.0
        self.telemetry_log: list[dict[str, Any]] = []
        self._install_hooks()

    def budget_contract_summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "guided_family_budget": self.guided_family_budget,
            "early_accept_new_loss": self.early_accept_new_loss,
            "fail_safe_fallback_enabled": True,
            "max_candidate_evals_per_step": self.max_candidate_evals_per_step,
            "budget_semantics": (
                f"guided_family_budget={self.guided_family_budget} non-empty operator families with "
                f"identical fail-safe fallback on gate failure and hard cap max_candidate_evals_per_step="
                f"{self.max_candidate_evals_per_step}"
            ),
        }

    def _rank_for_step(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> list[str]:
        t_p0 = time.process_time()
        try:
            if self.mode == "learned":
                assert self.learned_policy is not None
                return self.learned_policy.rank_families(theory, obs, diagnosis, blanket)
            if self.mode == "static_train_prior":
                return list(self.static_family_order)
            if self.mode == "static_heuristic":
                return list(STATIC_HEURISTIC_FAMILY_ORDER)
            rng = np.random.default_rng(self.random_seed + 1009 * self._step_counter + int(obs.step_index))
            perm = list(POLICY_OPERATOR_FAMILIES)
            rng.shuffle(perm)
            return perm
        finally:
            self.policy_cpu_ms_total += (time.process_time() - t_p0) * 1000.0

    def _install_hooks(self) -> None:
        orig_eval = self.engine.evaluate_candidate
        memo_evaluated: dict[int, CandidateProposal] = {}

        def _memoized_evaluate_candidate(
            theory: GlobalTheoryState,
            obs: WorldObservation,
            proposal: CandidateProposal,
            **kwargs: Any,
        ) -> CandidateProposal:
            cached = memo_evaluated.pop(id(proposal), None)
            if cached is not None:
                return cached
            t_e0 = time.process_time()
            try:
                return orig_eval(theory, obs, proposal, **kwargs)
            finally:
                self.fit_eval_cpu_ms_total += (time.process_time() - t_e0) * 1000.0

        def _guided_collect_all_proposals(
            theory: GlobalTheoryState,
            obs: WorldObservation,
            diagnosis: ConflictDiagnosis,
            pre_blanket: RevisionBlanketResult,
            initial_rmse: float,
        ) -> list[CandidateProposal]:
            self._step_counter += 1
            memo_evaluated.clear()
            proposals: list[CandidateProposal] = []

            t_f0 = time.process_time()
            proposals.extend(self.engine._propose_reuse_or_nochange(theory, obs, diagnosis, initial_rmse))
            if "Collapse" in self.engine.allowed_actions:
                proposals.extend(self.engine._propose_collapse(theory, obs, initial_rmse))

            # Match `DialecticalRevisionEngine._collect_all_proposals` sparse `Unify` eligibility (`m11_dialectical_engine.py:3084-3090`)
            if initial_rmse <= obs.tolerance and diagnosis.explanation_path:
                if self.engine.arm in {"WormholeDAG", "FullHegel"} and len(obs.x_rows) <= len(obs.feature_names) + 2:
                    proposals.extend(
                        self.engine._propose_unify(
                            theory,
                            obs,
                            initial_rmse,
                            symbolic_only=(self.engine.arm == "FullHegel"),
                        )
                    )
                self.fit_eval_cpu_ms_total += (time.process_time() - t_f0) * 1000.0
                return proposals

            if diagnosis.conflict_kind == "noise_only" and diagnosis.explanation_path:
                self.fit_eval_cpu_ms_total += (time.process_time() - t_f0) * 1000.0
                return proposals
            self.fit_eval_cpu_ms_total += (time.process_time() - t_f0) * 1000.0

            ranked_families = self._rank_for_step(theory, obs, diagnosis, pre_blanket)
            non_empty_evaluated = 0
            step_cand_evals = 0
            any_gate_passed = False
            visited_families: list[str] = []
            fallback_triggered = False
            hard_eval_cap_hit = False

            for fam in ranked_families:
                if step_cand_evals >= self.max_candidate_evals_per_step:
                    hard_eval_cap_hit = True
                    break

                t_gen0 = time.process_time()
                fam_props = generate_proposals_for_family(
                    self.engine,
                    fam,
                    theory,
                    obs,
                    diagnosis,
                    initial_rmse,
                )
                self.fit_eval_cpu_ms_total += (time.process_time() - t_gen0) * 1000.0
                if not fam_props:
                    continue

                visited_families.append(fam)
                non_empty_evaluated += 1
                fam_best_passed: CandidateProposal | None = None

                for p in fam_props:
                    if step_cand_evals >= self.max_candidate_evals_per_step:
                        hard_eval_cap_hit = True
                        break
                    t_ev0 = time.process_time()
                    ev_p = orig_eval(theory, obs, p, diagnosis=diagnosis)
                    self.fit_eval_cpu_ms_total += (time.process_time() - t_ev0) * 1000.0
                    step_cand_evals += 1
                    memo_evaluated[id(ev_p)] = ev_p
                    proposals.append(ev_p)
                    if ev_p.gate_passed:
                        any_gate_passed = True
                        if fam_best_passed is None or ev_p.objective_score < fam_best_passed.objective_score:
                            fam_best_passed = ev_p
                        if (
                            ev_p.new_loss <= self.early_accept_new_loss
                            and non_empty_evaluated <= self.guided_family_budget
                        ):
                            break

                if (
                    fam_best_passed is not None
                    and fam_best_passed.new_loss <= self.early_accept_new_loss
                    and non_empty_evaluated <= self.guided_family_budget
                ):
                    break

                if non_empty_evaluated >= self.guided_family_budget:
                    if any_gate_passed:
                        break
                    fallback_triggered = True

            proposals.extend(
                self.engine._propose_from_external_hook(theory, obs, diagnosis, pre_blanket, initial_rmse)
            )
            self.telemetry_log.append(
                {
                    "evidence_id": obs.evidence_id,
                    "step_index": obs.step_index,
                    "ranked_top3": ranked_families[:3],
                    "visited_families": visited_families,
                    "proposals_evaluated": len(proposals),
                    "step_candidate_evals": step_cand_evals,
                    "guided_family_budget": self.guided_family_budget,
                    "fallback_triggered": fallback_triggered,
                    "hard_eval_cap_hit": hard_eval_cap_hit,
                }
            )
            return proposals

        self.engine.evaluate_candidate = _memoized_evaluate_candidate  # type: ignore[method-assign]
        self.engine._collect_all_proposals = _guided_collect_all_proposals  # type: ignore[method-assign]

    def hegel_step(self, theory: GlobalTheoryState, obs: WorldObservation) -> M11StepReport:
        return self.engine.hegel_step(theory, obs)


# ============================================================================
# 4. Honest Logged-Support & Transition Consistency Check (`P1-07` Closure)
# ============================================================================


def evaluate_logged_support_transition_consistency(
    policy: LearnedRevisionPolicy,
    worlds: list[Any],
    replay_kernel: ExactCounterfactualReplayKernel,
) -> dict[str, Any]:
    """Check logged-support coverage & transition consistency WITHOUT peeking at future success labels (`P1-07`).

    Important methodological boundary:
      - Selects `target_action` strictly from public `(th_offline, obs)` + `policy.rank_families(...)`
        with ZERO peeking into `replay_kernel`.
      - When `exact_cache_hits == 0` (e.g. unseen held-out worlds), reports `drift_status = "not_evaluated"`
        and `zero_drift_verified = None` (NEVER vacuously `True`!).
    """
    exact_hits = 0
    recorded_result_only_hits = 0
    unknown_branches = 0
    truncated_worlds = 0
    total_steps_in_worlds = 0
    steps_attempted = 0
    max_rmse_drift = 0.0
    sha_mismatch_count = 0
    decision_state_mismatch_count = 0
    actual_replay_explain_calls = 0
    replayed_hist_explain_calls = 0

    for world in worlds:
        observations: list[WorldObservation] = (
            list(world.observations) if hasattr(world, "observations") else list(world)
        )
        total_steps_in_worlds += len(observations)
        oracle = getattr(world, "active_query_oracle", None)
        th_offline = GlobalTheoryState()
        th_online = GlobalTheoryState()

        for obs in observations:
            steps_attempted += 1
            init_obl = th_offline.explain_obligation(obs, update_ledger=False, step_index=obs.step_index)
            init_rmse = init_obl.residual_rmse if init_obl.execution_status == "VALID_IN_SCOPE" else float("inf")
            diag = ContradictionEngine.diagnose(th_offline, obs, prediction=init_obl.prediction_result)
            blanket = DynamicRevisionBlanket.discover_blanket(
                th_offline,
                obs,
                explanation_path=diag.explanation_path,
                diagnosis=diag,
            )

            if init_rmse <= obs.tolerance and diag.explanation_path:
                target_action = "Reuse"
            elif diag.conflict_kind == "noise_only" and diag.explanation_path:
                target_action = "NoChange"
            else:
                # Strictly public top-1 ranking — ZERO peeking at `replay_kernel` outcomes!
                ranked = [f for f in policy.rank_families(th_offline, obs, diag, blanket) if f != "LocalExpr"]
                target_action = ranked[0]

            exec_cfg = build_single_action_replay_config(
                target_action,
                verifier_version=replay_kernel.verifier_version,
                has_active_query_oracle=(oracle is not None),
            )
            used_single_action_cfg = True
            outcome = replay_kernel.replay_step(
                th_offline,
                obs,
                target_action,
                execution_config=exec_cfg,
                fallback_execute_fn=None,
                mutate_theory=True,
            )
            # If the step was recorded along the primary exhaustive trunk (e.g. step 0 `LocalRefit` or `Reuse`),
            # also check exact state match under the exhaustive trunk config without peeking at success labels.
            if outcome.source == "unknown_unrecorded":
                used_single_action_cfg = False
                outcome = replay_kernel.replay_step(
                    th_offline,
                    obs,
                    target_action,
                    fallback_execute_fn=None,
                    mutate_theory=True,
                )

            actual_replay_explain_calls += int(outcome.actual_replay_cost.get("explain_obligation_calls", 0))
            if outcome.replayed_historical_cost is not None:
                replayed_hist_explain_calls += int(outcome.replayed_historical_cost.get("explain_obligation_calls", 0))

            if outcome.source == "verified_exact_transition":
                exact_hits += 1
                if used_single_action_cfg:
                    online_rep = execute_single_action_counterfactual(
                        th_online,
                        obs,
                        target_action,
                        engine_factory=lambda: DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=oracle),
                    )
                else:
                    online_rep = DialecticalRevisionEngine(
                        arm="FullHegel",
                        active_query_oracle=oracle,
                    ).hegel_step(th_online, obs)
                if th_offline.theory_sha256() != th_online.theory_sha256():
                    sha_mismatch_count += 1
                assert outcome.step_report is not None
                if math.isfinite(outcome.step_report.final_rmse) and math.isfinite(online_rep.final_rmse):
                    max_rmse_drift = max(
                        max_rmse_drift,
                        abs(outcome.step_report.final_rmse - online_rep.final_rmse),
                    )
                if (
                    compute_decision_state_digest(th_offline) != outcome.post_decision_state_digest
                    or compute_decision_state_digest(th_offline) != compute_decision_state_digest(th_online)
                ):
                    decision_state_mismatch_count += 1
            elif outcome.source == "recorded_result_only":
                recorded_result_only_hits += 1
                truncated_worlds += 1
                break
            else:
                unknown_branches += 1
                truncated_worlds += 1
                break

    if exact_hits == 0:
        drift_status = "not_evaluated"
        zero_drift_verified: bool | None = None
        reported_rmse_drift: float | None = None
    else:
        is_zero = (
            sha_mismatch_count == 0
            and decision_state_mismatch_count == 0
            and max_rmse_drift < 1e-12
        )
        drift_status = "verified_zero_drift" if is_zero else "drift_detected"
        zero_drift_verified = is_zero
        reported_rmse_drift = round(float(max_rmse_drift), 14)

    return {
        "evaluation_kind": "logged_support_and_transition_consistency_check",
        "total_worlds": len(worlds),
        "total_steps_in_worlds": total_steps_in_worlds,
        "steps_attempted_before_truncation": steps_attempted,
        "exact_cache_hits": exact_hits,
        "recorded_result_only_hits": recorded_result_only_hits,
        "unknown_unrecorded_branches": unknown_branches,
        "truncated_worlds": truncated_worlds,
        "logged_step_coverage_rate": round(float(exact_hits) / max(1, total_steps_in_worlds), 6),
        "sha256_mismatches_on_hits": sha_mismatch_count,
        "decision_state_mismatches_on_hits": decision_state_mismatch_count,
        "max_final_rmse_drift_on_hits": reported_rmse_drift,
        "drift_status": drift_status,
        "zero_drift_verified": zero_drift_verified,
        "total_actual_replay_explain_calls": actual_replay_explain_calls,
        "total_replayed_historical_explain_calls": replayed_hist_explain_calls,
    }


# Backwards-compatible symbol alias pointing to the non-peeking honest consistency check
evaluate_policy_offline_via_replay = evaluate_logged_support_transition_consistency


# ============================================================================
# 5. Frozen `N = 24` Confirmation Suite Builder (`R3-08c` — 2x2 Design)
# ============================================================================


def retag_world_split_id(ep: HiddenWorldEpisode, split_prefix: str) -> HiddenWorldEpisode:
    """Assign a split-unique `world_id` (`m12_train_...`, `m12_dev_...`) without mutating observations (`P2-03`)."""
    meta = deepcopy(ep.oracle_audit_metadata)
    meta["split_prefix"] = split_prefix
    retagged = HiddenWorldEpisode(
        world_id=f"{split_prefix}_{ep.world_id}",
        seed=ep.seed,
        description=ep.description,
        observations=list(ep.observations),
        heldout_probes=list(ep.heldout_probes),
        active_query_oracle=ep.active_query_oracle,
        oracle_audit_metadata=meta,
    )
    assert_world_zero_leakage(retagged)
    return retagged


def _retag_episode_namespace(
    ep: HiddenWorldEpisode,
    *,
    new_world_id: str,
    obs_prefix: str,
    extra_metadata: dict[str, Any],
) -> HiddenWorldEpisode:
    """Assign unique `world_id` and `evidence_id` prefixes while preserving mathematical data & zero leakage."""
    new_obs = [
        WorldObservation(
            evidence_id=f"{obs_prefix}_obs_{ob.step_index:02d}",
            step_index=ob.step_index,
            domain=f"{obs_prefix}_{ob.domain}",
            feature_names=ob.feature_names,
            x_rows=ob.x_rows,
            y_values=ob.y_values,
            tolerance=ob.tolerance,
            is_interventional=ob.is_interventional,
            intervened_var=ob.intervened_var,
            noise_std_hint=None,
            observable_context={},
        )
        for ob in ep.observations
    ]
    new_probes = [
        EvaluationProbe(
            probe_id=f"{new_world_id}_{pr.probe_id}",
            probe_kind=pr.probe_kind,
            domain=f"{obs_prefix}_{pr.domain}",
            feature_names=pr.feature_names,
            x_rows=pr.x_rows,
            y_values=pr.y_values,
            tolerance=pr.tolerance,
            is_interventional=pr.is_interventional,
            intervened_var=pr.intervened_var,
            active_after_step=pr.active_after_step,
        )
        for pr in ep.heldout_probes
    ]
    prefix_tag = f"{obs_prefix}_"
    orig_oracle = ep.active_query_oracle

    def _wrapped_oracle(
        domain: str,
        fnames: tuple[str, ...],
        rows: list[tuple[float, ...]],
        is_int: bool = False,
        ivar: str | None = None,
    ) -> list[float]:
        raw_dom = domain[len(prefix_tag) :] if domain.startswith(prefix_tag) else domain
        return orig_oracle(raw_dom, fnames, rows, is_int, ivar)

    meta = deepcopy(ep.oracle_audit_metadata)
    meta.update(extra_metadata)
    retagged = HiddenWorldEpisode(
        world_id=new_world_id,
        seed=ep.seed,
        description=ep.description,
        observations=new_obs,
        heldout_probes=new_probes,
        active_query_oracle=_wrapped_oracle,
        oracle_audit_metadata=meta,
    )
    assert_world_zero_leakage(retagged)
    return retagged


def _build_same_family_deep_coupled_world(idx: int, seed: int) -> HiddenWorldEpisode:
    """Build one deep 3–4 layer coupled multi-domain world (`8` real executing domains, `24` steps, `0` fake nodes)."""
    rng = np.random.default_rng(seed)
    wid = f"m12_conf24_s2_deep_same_{idx:02d}"
    opx = f"c24s2w{idx:02d}"

    # 8 real executing domains:
    # d0, d1, d2: 3-domain shared quadratic cluster (`domain="*"` promoted, then recalibrated via `AncestorReweight`)
    # d3, d4: 2-domain rational saturation pair (`Generalize` + sparse `Unify`)
    # d5: confounded causal domain (`Z -> X, Z -> Y`, then interventional `do(X)` -> `Reground`)
    # d6, d7: multi-batch validated linear domains building genuine historical obligation backlog + noise shocks
    doms = [f"{opx}_d{k}" for k in range(8)]
    pools = [_SAFE_FEATURE_POOLS[(idx * 3 + k) % len(_SAFE_FEATURE_POOLS)] for k in range(8)]
    f_map = {
        doms[0]: (pools[0][0], pools[0][1]),
        doms[1]: (pools[1][1], pools[1][0]),
        doms[2]: (pools[2][2], pools[2][0]),
        doms[3]: (pools[3][0], pools[3][1]),
        doms[4]: (pools[4][1], pools[4][2]),
        doms[5]: (pools[5][0], pools[5][1]),
        doms[6]: (pools[6][0], pools[6][1]),
        doms[7]: (pools[7][0], pools[7][1]),
    }

    a_sh = round(float(rng.uniform(1.45, 2.05)), 4)
    b_sh_init = round(float(rng.uniform(0.62, 0.88)), 4)
    b_sh_true = round(b_sh_init + float(rng.choice([-0.032, 0.032])), 4)

    a_rat = round(float(rng.uniform(3.2, 4.6)), 4)
    b_rat = round(float(rng.uniform(0.65, 1.15)), 4)

    al_c = round(float(rng.uniform(0.82, 0.98)), 4)
    be_c = round(float(rng.uniform(1.90, 2.45)), 4)
    z_lo, z_hi = 0.35, 3.30

    lin_p6 = (round(float(rng.uniform(0.2, 0.7)), 4), round(float(rng.uniform(1.2, 2.1)), 4), round(float(rng.uniform(-0.5, 0.5)), 4))
    lin_p7 = (round(float(rng.uniform(-0.4, 0.5)), 4), round(float(rng.uniform(1.0, 1.9)), 4), round(float(rng.uniform(0.3, 0.9)), 4))

    obs: list[WorldObservation] = []
    systematic_steps: list[int] = []
    noise_steps: list[int] = []

    def _add(dom: str, x_arr: np.ndarray, y_arr: np.ndarray, tol: float, *, is_noise: bool = False, is_int: bool = False, ivar: str | None = None) -> int:
        st = len(obs)
        obs.append(
            _make_observation(
                world_id=opx,
                step_index=st,
                domain=dom,
                feature_names=f_map[dom],
                x_arr=x_arr,
                y_arr=y_arr,
                tolerance=tol,
                is_interventional=is_int,
                intervened_var=ivar,
            )
        )
        if is_noise:
            noise_steps.append(st)
        else:
            systematic_steps.append(st)
        return st

    # Phase 1: Build multi-domain historical backlog (`Steps 0..11`)
    for dm, lp in ((doms[6], lin_p6), (doms[7], lin_p7)):
        for _ in range(3):
            xa = rng.uniform(0.2, 3.0, size=(22, 2))
            ya = lp[0] + lp[1] * xa[:, 0] + lp[2] * xa[:, 1] + rng.normal(0.0, 0.012, size=22)
            _add(dm, xa, ya, 0.085)

    # d0 low-v then mid/high-v -> Generalize quadratic `a_sh * x0 + b_sh_init * x0^2`
    v_lo = rng.uniform(0.04, 0.25, size=24)
    _add(doms[0], np.column_stack([v_lo, rng.uniform(-0.5, 0.5, size=24)]), a_sh * v_lo + b_sh_init * (v_lo**2) + rng.normal(0.0, 0.010, size=24), 0.080)
    v_hi = np.linspace(0.70, 2.80, 28)
    _add(doms[0], np.column_stack([v_hi, rng.uniform(-0.5, 0.5, size=28)]), a_sh * v_hi + b_sh_init * (v_hi**2) + rng.normal(0.0, 0.012, size=28), 0.110)

    # d1 & d2 join shared `domain="*"` principle via `Unify` (2 batches each so shared root protects 6 obligations!)
    for dm_peer, active_col in ((doms[1], 1), (doms[2], 0)):
        for span in ((0.35, 1.80, 10), (0.60, 2.40, 16)):
            vp = np.linspace(span[0], span[1], span[2])
            xp = rng.uniform(-0.4, 0.4, size=(span[2], 2))
            xp[:, active_col] = vp
            _add(dm_peer, xp, a_sh * vp + b_sh_init * (vp**2) + rng.normal(0.0, 0.010, size=span[2]), 0.110)

    # d3 rational saturation: small-x linear then full saturation -> `Generalize`
    r_lo = rng.uniform(0.03, 0.14, size=22)
    _add(doms[3], np.column_stack([r_lo, rng.uniform(-0.4, 0.4, size=22)]), (a_rat * r_lo) / (1.0 + b_rat * r_lo) + rng.normal(0.0, 0.008, size=22), 0.075)
    s_d3_gen = _add(
        doms[3],
        np.column_stack([np.linspace(0.35, 5.20, 32), rng.uniform(-0.4, 0.4, size=32)]),
        (a_rat * np.linspace(0.35, 5.20, 32)) / (1.0 + b_rat * np.linspace(0.35, 5.20, 32)) + rng.normal(0.0, 0.010, size=32),
        0.085,
    )

    # d5 observational confounded batch
    zt = rng.uniform(z_lo, z_hi, size=28)
    _add(
        doms[5],
        np.column_stack([al_c * zt + rng.normal(0.0, 0.006, size=28), zt + rng.normal(0.0, 0.018, size=28)]),
        be_c * zt + rng.normal(0.0, 0.014, size=28),
        0.095,
    )

    # Phase 2: Deep coupled revision challenges (`Steps 15..22`)
    # 1. Pure zero-mean noise shock on d6 (`NoChange`)
    xn6 = rng.uniform(0.2, 3.0, size=(24, 2))
    wn6 = rng.normal(0.0, 0.095, size=24)
    wn6 -= float(np.mean(wn6))
    _add(doms[6], xn6, lin_p6[0] + lin_p6[1] * xn6[:, 0] + lin_p6[2] * xn6[:, 1] + wn6, 0.075, is_noise=True)

    # 2. Sparse transfer to d4 (`n=6`, active col 0) -> `Unify` from d3!
    r_sp = np.linspace(0.25, 3.80, 6)
    s_d4_unify = _add(
        doms[4],
        np.column_stack([r_sp, rng.uniform(-0.3, 0.3, size=6)]),
        (a_rat * r_sp) / (1.0 + b_rat * r_sp) + rng.normal(0.0, 0.006, size=6),
        0.085,
    )

    # 3. Interventional `do(X)` refutation on d5 -> `Reground`!
    zt_i = rng.uniform(z_lo, z_hi, size=28)
    xi_i = rng.uniform(0.45, 3.10, size=28)
    s_d5_reg = _add(
        doms[5],
        np.column_stack([xi_i, zt_i + rng.normal(0.0, 0.018, size=28)]),
        be_c * zt_i + rng.normal(0.0, 0.014, size=28),
        0.095,
        is_int=True,
        ivar=f_map[doms[5]][0],
    )

    # 4. Shared-ancestor wide-range calibration shift on d1 -> `AncestorReweight` across d0, d1, d2!
    v_cal = np.linspace(3.10, 4.60, 26)
    x_cal = np.column_stack([rng.uniform(-0.3, 0.3, size=26), v_cal])
    s_anc_cal = _add(doms[1], x_cal, a_sh * v_cal + b_sh_true * (v_cal**2) + rng.normal(0.0, 0.010, size=26), 0.145)

    # 5. Pure zero-mean noise shock on d7 (`NoChange`)
    xn7 = rng.uniform(0.2, 3.0, size=(24, 2))
    wn7 = rng.normal(0.0, 0.095, size=24)
    wn7 -= float(np.mean(wn7))
    _add(doms[7], xn7, lin_p7[0] + lin_p7[1] * xn7[:, 0] + lin_p7[2] * xn7[:, 1] + wn7, 0.075, is_noise=True)

    # 6. Confirmatory check on d0 (`Reuse`)
    vc0 = np.linspace(1.0, 3.6, 20)
    _add(doms[0], np.column_stack([vc0, np.zeros(20)]), a_sh * vc0 + b_sh_true * (vc0**2) + rng.normal(0.0, 0.010, size=20), 0.145)

    z20 = np.zeros(20)
    vp_ood = np.linspace(3.50, 4.70, 20)
    rp_ood = np.linspace(5.40, 7.20, 20)
    zp_pr = np.linspace(0.55, 3.05, 20)
    xp_pr = np.linspace(3.05, 0.55, 20)
    y_int_pr = np.array(
        [
            be_c * _confounded_posterior_z(float(x), float(z), al_c, 0.006, 0.018, True, f_map[doms[5]][0], f_map[doms[5]][0], f_map[doms[5]][1], z_bounds=(z_lo, z_hi))
            for x, z in zip(xp_pr, zp_pr)
        ],
        dtype=float,
    )

    probes = [
        _make_probe(
            probe_id=f"{wid}_pr_d2_shared_prop",
            probe_kind="cross_domain_transfer",
            domain=doms[2],
            feature_names=f_map[doms[2]],
            x_arr=np.column_stack([vp_ood, z20]),
            y_arr=a_sh * vp_ood + b_sh_true * (vp_ood**2),
            tolerance=0.165,
            active_after_step=s_anc_cal,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_d3_ood",
            probe_kind="transition_ood",
            domain=doms[3],
            feature_names=f_map[doms[3]],
            x_arr=np.column_stack([rp_ood, z20]),
            y_arr=(a_rat * rp_ood) / (1.0 + b_rat * rp_ood),
            tolerance=0.100,
            active_after_step=s_d3_gen,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_d4_transfer",
            probe_kind="cross_domain_transfer",
            domain=doms[4],
            feature_names=f_map[doms[4]],
            x_arr=np.column_stack([rp_ood, z20]),
            y_arr=(a_rat * rp_ood) / (1.0 + b_rat * rp_ood),
            tolerance=0.110,
            active_after_step=s_d4_unify,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_d5_int",
            probe_kind="interventional_ood",
            domain=doms[5],
            feature_names=f_map[doms[5]],
            x_arr=np.column_stack([xp_pr, zp_pr]),
            y_arr=y_int_pr,
            tolerance=0.115,
            is_interventional=True,
            intervened_var=f_map[doms[5]][0],
            active_after_step=s_d5_reg,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_d0_lim",
            probe_kind="limiting_case",
            domain=doms[0],
            feature_names=f_map[doms[0]],
            x_arr=np.column_stack([np.linspace(0.05, 0.22, 20), z20]),
            y_arr=a_sh * np.linspace(0.05, 0.22, 20) + b_sh_true * (np.linspace(0.05, 0.22, 20) ** 2),
            tolerance=0.085,
            active_after_step=s_anc_cal,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for r_i, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == doms[0]:
                xv = fm[f_map[doms[0]][0]]
                yc = a_sh * xv + b_sh_true * (xv**2)
            elif domain == doms[1]:
                xv = fm[f_map[doms[1]][1]]
                yc = a_sh * xv + b_sh_true * (xv**2)
            elif domain == doms[2]:
                xv = fm[f_map[doms[2]][0]]
                yc = a_sh * xv + b_sh_true * (xv**2)
            elif domain == doms[3]:
                xv = max(0.0, fm[f_map[doms[3]][0]])
                yc = (a_rat * xv) / (1.0 + b_rat * xv)
            elif domain == doms[4]:
                xv = max(0.0, fm[f_map[doms[4]][0]])
                yc = (a_rat * xv) / (1.0 + b_rat * xv)
            elif domain == doms[5]:
                fn_x, fn_z = f_map[doms[5]]
                ze = _confounded_posterior_z(fm[fn_x], fm[fn_z], al_c, 0.006, 0.018, is_int, ivar, fn_x, fn_z, z_bounds=(z_lo, z_hi))
                yc = be_c * ze
            elif domain == doms[6]:
                yc = lin_p6[0] + lin_p6[1] * fm[f_map[doms[6]][0]] + lin_p6[2] * fm[f_map[doms[6]][1]]
            elif domain == doms[7]:
                yc = lin_p7[0] + lin_p7[1] * fm[f_map[doms[7]][0]] + lin_p7[2] * fm[f_map[doms[7]][1]]
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.010)), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"M12 N=24 Stratum 2 deep 8-domain coupled world #{idx} (same-family new parameters, 0 fake nodes).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "suite_split": "M12.2_confirmation_n24",
            "stratum": "same_family_deep_coupled",
            "family_split": "same_family_new_parameters",
            "scale_tier": "deep_coupled",
            "holdout_kind": "parameter_and_seed_holdout",
            "n_executing_domains": 8,
            "fake_unexecuted_nodes": 0,
            "systematic_steps": systematic_steps,
            "noise_only_steps": noise_steps,
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_holdout_structure_world(idx: int, seed: int, *, deep_coupled: bool) -> HiddenWorldEpisode:
    """Build medium (`4` domains) or deep coupled (`8` domains) `structural_and_mechanism_holdout` world.

    Uses held-out basis combinations NOT present in `7026/7526` training suites while remaining 100%
    expressible by M11's existing zero-token candidate grammar:
      - Family H1: Quadratic 3-factor dimensionless invariant `a * ((x0*x1)/x2) + b * ((x0*x1)/x2)**2`
      - Family H2: Dual-axis additive quadratic potential `a0*x0 + a1*x1 + b0*x0**2 + b1*x1**2`
      - Family H3: 4-factor Reynolds dimensionless quadratic `a * ((x0*x1*x2)/x3) + b * ((x0*x1*x2)/x3)**2`
    """
    rng = np.random.default_rng(seed)
    tier = "deep_coupled" if deep_coupled else "medium"
    wid = f"m12_conf24_{'s4_deep_holdout' if deep_coupled else 's3_med_holdout'}_{idx:02d}"
    opx = f"c24{'s4' if deep_coupled else 's3'}w{idx:02d}"

    variant = idx % 3
    pools = [_SAFE_FEATURE_POOLS[(idx * 5 + k) % len(_SAFE_FEATURE_POOLS)] for k in range(8)]

    obs: list[WorldObservation] = []
    systematic_steps: list[int] = []
    noise_steps: list[int] = []

    def _add(dom: str, fnames: tuple[str, ...], x_arr: np.ndarray, y_arr: np.ndarray, tol: float, *, is_noise: bool = False, is_int: bool = False, ivar: str | None = None) -> int:
        st = len(obs)
        obs.append(
            _make_observation(
                world_id=opx,
                step_index=st,
                domain=dom,
                feature_names=fnames,
                x_arr=x_arr,
                y_arr=y_arr,
                tolerance=tol,
                is_interventional=is_int,
                intervened_var=ivar,
            )
        )
        if is_noise:
            noise_steps.append(st)
        else:
            systematic_steps.append(st)
        return st

    # Primary holdout mechanism parameters
    c_lin = round(float(rng.uniform(1.30, 1.90)), 4)
    c_quad_init = round(float(rng.uniform(0.45, 0.72)), 4)
    c_quad_true = round(c_quad_init + (0.016 if deep_coupled else 0.0), 4)

    # Dual-axis parameters
    da0 = round(float(rng.uniform(1.20, 1.75)), 4)
    da1 = round(float(rng.uniform(0.95, 1.45)), 4)
    db0 = round(float(rng.uniform(0.50, 0.80)), 4)
    db1 = round(float(rng.uniform(0.45, 0.75)), 4)

    # Confounded causal domain parameters
    al_c = round(float(rng.uniform(0.84, 0.96)), 4)
    be_c = round(float(rng.uniform(1.95, 2.40)), 4)
    z_lo, z_hi = 0.35, 3.25

    dom_a = f"{opx}_da"
    dom_b = f"{opx}_db"
    dom_c = f"{opx}_dc"
    dom_d = f"{opx}_dd"

    if variant == 0:
        # Family H1: `((x0 * x1) / x2) + ((x0 * x1) / x2)**2`
        fa = (pools[0][0], pools[0][1], pools[0][2])
        fb = (pools[1][2], pools[1][0], pools[1][1])  # permuted `(denom, num1, num2)`!

        def _eval_h(x_mat: np.ndarray, perm: tuple[int, int, int], cq: float) -> np.ndarray:
            ratio = (x_mat[:, perm[0]] * x_mat[:, perm[1]]) / x_mat[:, perm[2]]
            return c_lin * ratio + cq * (ratio**2)

        perm_a = (0, 1, 2)
        perm_b = (1, 2, 0)
        # Low-ratio batch (`ratio in [0.04, 0.18]`)
        x_lo = np.column_stack([rng.uniform(0.20, 0.42, size=24), rng.uniform(0.22, 0.45, size=24), rng.uniform(1.15, 1.80, size=24)])
        _add(dom_a, fa, x_lo, _eval_h(x_lo, perm_a, c_quad_init) + rng.normal(0.0, 0.008, size=24), 0.075)
        # Mid/high-ratio transition batch (`ratio in [0.55, 1.85]`) -> `Generalize`!
        x_hi = np.column_stack([rng.uniform(0.85, 1.35, size=32), rng.uniform(0.85, 1.35, size=32), rng.uniform(0.95, 1.35, size=32)])
        s_gen_a = _add(dom_a, fa, x_hi, _eval_h(x_hi, perm_a, c_quad_init) + rng.normal(0.0, 0.010, size=32), 0.115)
        # Sparse twin transfer in `dom_b` (`n=7`) -> `Unify`!
        xb_sp = np.column_stack([rng.uniform(0.95, 1.35, size=7), rng.uniform(0.75, 1.45, size=7), rng.uniform(0.80, 1.45, size=7)])
        s_uni_b = _add(dom_b, fb, xb_sp, _eval_h(xb_sp, perm_b, c_quad_init) + rng.normal(0.0, 0.008, size=7), 0.115)
    elif variant == 1:
        # Family H3: 4-factor Reynolds `((x0*x1*x2)/x3) + ((x0*x1*x2)/x3)**2`
        fa = (pools[0][0], pools[0][1], pools[0][2], pools[0][3])
        fb = (pools[1][3], pools[1][0], pools[1][1], pools[1][2])

        def _eval_h(x_mat: np.ndarray, perm: tuple[int, int, int, int], cq: float) -> np.ndarray:
            re_val = (x_mat[:, perm[0]] * x_mat[:, perm[1]] * x_mat[:, perm[2]]) / x_mat[:, perm[3]]
            return c_lin * re_val + cq * (re_val**2)

        perm_a = (0, 1, 2, 3)
        perm_b = (1, 2, 3, 0)
        x_lo = np.column_stack([rng.uniform(0.30, 0.52, size=24), rng.uniform(0.30, 0.52, size=24), rng.uniform(0.40, 0.62, size=24), rng.uniform(1.15, 1.70, size=24)])
        _add(dom_a, fa, x_lo, _eval_h(x_lo, perm_a, c_quad_init) + rng.normal(0.0, 0.008, size=24), 0.075)
        x_hi = np.column_stack([rng.uniform(0.85, 1.25, size=34), rng.uniform(0.85, 1.25, size=34), rng.uniform(0.85, 1.20, size=34), rng.uniform(0.95, 1.35, size=34)])
        s_gen_a = _add(dom_a, fa, x_hi, _eval_h(x_hi, perm_a, c_quad_init) + rng.normal(0.0, 0.010, size=34), 0.125)
        xb_sp = np.column_stack([rng.uniform(0.95, 1.35, size=8), rng.uniform(0.80, 1.30, size=8), rng.uniform(0.80, 1.30, size=8), rng.uniform(0.85, 1.25, size=8)])
        s_uni_b = _add(dom_b, fb, xb_sp, _eval_h(xb_sp, perm_b, c_quad_init) + rng.normal(0.0, 0.008, size=8), 0.125)
    else:
        # Family H2: Dual-axis additive quadratic `da0*x0 + da1*x1 + db0*x0**2 + db1*x1**2`
        fa = (pools[0][0], pools[0][1])
        fb = (pools[1][0], pools[1][1])

        def _eval_h(x_mat: np.ndarray, perm: tuple[int, int], scale_q: float) -> np.ndarray:
            u, v = x_mat[:, perm[0]], x_mat[:, perm[1]]
            return da0 * u + da1 * v + scale_q * (db0 * (u**2) + db1 * (v**2))

        perm_a = (0, 1)
        perm_b = (0, 1)
        q_scale_init = 1.0
        x_lo = rng.uniform(0.03, 0.20, size=(24, 2))
        _add(dom_a, fa, x_lo, _eval_h(x_lo, perm_a, q_scale_init) + rng.normal(0.0, 0.008, size=24), 0.075)
        x_hi = rng.uniform(0.65, 2.50, size=(34, 2))
        s_gen_a = _add(dom_a, fa, x_hi, _eval_h(x_hi, perm_a, q_scale_init) + rng.normal(0.0, 0.012, size=34), 0.115)
        xb_sp = rng.uniform(0.35, 2.20, size=(7, 2))
        s_uni_b = _add(dom_b, fb, xb_sp, _eval_h(xb_sp, perm_b, q_scale_init) + rng.normal(0.0, 0.008, size=7), 0.115)

    # Pure noise check on `dom_a`
    xn_a = x_lo.copy()
    wn_a = rng.normal(0.0, 0.025, size=len(xn_a))
    wn_a -= float(np.mean(wn_a))
    y_na = (_eval_h(xn_a, perm_a, 1.0 if variant == 2 else c_quad_init)) + wn_a
    _add(dom_a, fa, xn_a, y_na, 0.080, is_noise=True)

    # Confounded -> Interventional `Reground` in `dom_c`, then sparse causal twin transfer in `dom_d`!
    fc = (pools[2][0], pools[2][1])
    fd = (pools[3][1], pools[3][0])
    zt1 = rng.uniform(z_lo, z_hi, size=28)
    _add(dom_c, fc, np.column_stack([al_c * zt1 + rng.normal(0.0, 0.006, size=28), zt1 + rng.normal(0.0, 0.018, size=28)]), be_c * zt1 + rng.normal(0.0, 0.014, size=28), 0.095)
    zt2 = rng.uniform(z_lo, z_hi, size=28)
    xi2 = rng.uniform(0.45, 3.10, size=28)
    s_reg_c = _add(dom_c, fc, np.column_stack([xi2, zt2 + rng.normal(0.0, 0.018, size=28)]), be_c * zt2 + rng.normal(0.0, 0.014, size=28), 0.095, is_int=True, ivar=fc[0])
    zd_sp = np.linspace(0.55, 2.85, 6)
    _add(dom_d, fd, np.column_stack([zd_sp, rng.uniform(-0.5, 0.5, size=6)]), be_c * zd_sp + rng.normal(0.0, 0.008, size=6), 0.095)

    extra_dom_specs: dict[str, tuple[tuple[str, ...], tuple[float, float, float]]] = {}
    s_final_a = s_gen_a
    if deep_coupled:
        # Add 4 more real executing domains (`de, df, dg, dh`) + 3rd shared peer + shared-ancestor recalibration!
        dom_e = f"{opx}_de"
        fe = fa
        xe_mid = x_hi * 0.85 + 0.12
        _add(dom_e, fe, xe_mid[:10], _eval_h(xe_mid[:10], perm_a, 1.0 if variant == 2 else c_quad_init) + rng.normal(0.0, 0.008, size=10), 0.115)

        for e_idx in range(3):
            dm_x = f"{opx}_dx{e_idx}"
            fx = (pools[4 + e_idx][0], pools[4 + e_idx][1])
            lpx = (round(float(rng.uniform(0.1, 0.6)), 4), round(float(rng.uniform(1.1, 2.0)), 4), round(float(rng.uniform(-0.6, 0.6)), 4))
            extra_dom_specs[dm_x] = (fx, lpx)
            for _ in range(3):
                xx = rng.uniform(0.2, 2.8, size=(20, 2))
                yx = lpx[0] + lpx[1] * xx[:, 0] + lpx[2] * xx[:, 1] + rng.normal(0.0, 0.012, size=20)
                _add(dm_x, fx, xx, yx, 0.085)
            xx_n = rng.uniform(0.2, 2.8, size=(20, 2))
            wn_x = rng.normal(0.0, 0.090, size=20)
            wn_x -= float(np.mean(wn_x))
            _add(dm_x, fx, xx_n, lpx[0] + lpx[1] * xx_n[:, 0] + lpx[2] * xx_n[:, 1] + wn_x, 0.075, is_noise=True)

        if variant == 0:
            x_cal = np.column_stack([rng.uniform(1.45, 1.90, size=26), rng.uniform(1.40, 1.85, size=26), rng.uniform(0.88, 1.05, size=26)])
            s_final_a = _add(dom_a, fa, x_cal, _eval_h(x_cal, perm_a, c_quad_true) + rng.normal(0.0, 0.010, size=26), 0.145)
        elif variant == 1:
            x_cal = np.column_stack([rng.uniform(1.25, 1.55, size=26), rng.uniform(1.22, 1.50, size=26), rng.uniform(1.18, 1.45, size=26), rng.uniform(0.88, 1.05, size=26)])
            s_final_a = _add(dom_a, fa, x_cal, _eval_h(x_cal, perm_a, c_quad_true) + rng.normal(0.0, 0.010, size=26), 0.145)

    cq_eval = 1.0 if variant == 2 else (c_quad_true if deep_coupled else c_quad_init)
    if variant == 0:
        xp_a = np.column_stack([np.linspace(1.3, 2.4, 20), np.linspace(1.2, 2.3, 20), np.full(20, 0.95)])
        xp_b = np.column_stack([np.full(20, 0.95), np.linspace(1.2, 2.2, 20), np.linspace(1.1, 2.1, 20)])
    elif variant == 1:
        xp_a = np.column_stack([np.linspace(1.1, 1.7, 20), np.linspace(1.1, 1.6, 20), np.full(20, 1.25), np.full(20, 0.95)])
        xp_b = np.column_stack([np.full(20, 0.95), np.linspace(1.0, 1.6, 20), np.linspace(1.0, 1.5, 20), np.full(20, 1.20)])
    else:
        xp_a = np.column_stack([np.linspace(1.5, 2.9, 20), np.linspace(1.4, 2.7, 20)])
        xp_b = np.column_stack([np.linspace(1.4, 2.8, 20), np.linspace(1.3, 2.6, 20)])

    zp_pr = np.linspace(0.55, 3.05, 20)
    xp_pr = np.linspace(3.05, 0.55, 20)
    y_int_pr = np.array(
        [
            be_c * _confounded_posterior_z(float(x), float(z), al_c, 0.006, 0.018, True, fc[0], fc[0], fc[1], z_bounds=(z_lo, z_hi))
            for x, z in zip(xp_pr, zp_pr)
        ],
        dtype=float,
    )

    probes = [
        _make_probe(
            probe_id=f"{wid}_pr_da_ood",
            probe_kind="transition_ood",
            domain=dom_a,
            feature_names=fa,
            x_arr=xp_a,
            y_arr=_eval_h(xp_a, perm_a, cq_eval),
            tolerance=0.155,
            active_after_step=s_final_a,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_db_transfer",
            probe_kind="cross_domain_transfer",
            domain=dom_b,
            feature_names=fb,
            x_arr=xp_b,
            y_arr=_eval_h(xp_b, perm_b, cq_eval),
            tolerance=0.165,
            active_after_step=max(s_uni_b, s_final_a),
        ),
        _make_probe(
            probe_id=f"{wid}_pr_dc_int",
            probe_kind="interventional_ood",
            domain=dom_c,
            feature_names=fc,
            x_arr=np.column_stack([xp_pr, zp_pr]),
            y_arr=y_int_pr,
            tolerance=0.115,
            is_interventional=True,
            intervened_var=fc[0],
            active_after_step=s_reg_c,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_da_lim",
            probe_kind="limiting_case",
            domain=dom_a,
            feature_names=fa,
            x_arr=x_lo[:20],
            y_arr=_eval_h(x_lo[:20], perm_a, cq_eval),
            tolerance=0.085,
            active_after_step=s_final_a,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        arr = np.asarray(rows, dtype=float)
        for r_i, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain in {dom_a, f"{opx}_de"}:
                yc = float(_eval_h(arr[[r_i]], perm_a, cq_eval)[0])
            elif domain == dom_b:
                yc = float(_eval_h(arr[[r_i]], perm_b, cq_eval)[0])
            elif domain == dom_c:
                ze = _confounded_posterior_z(fm[fc[0]], fm[fc[1]], al_c, 0.006, 0.018, is_int, ivar, fc[0], fc[1], z_bounds=(z_lo, z_hi))
                yc = be_c * ze
            elif domain == dom_d:
                yc = be_c * fm[fd[0]]
            elif domain in extra_dom_specs:
                fx_s, lpx_s = extra_dom_specs[domain]
                yc = lpx_s[0] + lpx_s[1] * fm[fx_s[0]] + lpx_s[2] * fm[fx_s[1]]
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(float(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.010)), 8))
        return out

    n_doms = 8 if deep_coupled else 4
    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"M12 N=24 {tier} structural_and_mechanism_holdout world #{idx} (variant={variant}, {n_doms} executing domains, 0 fake nodes).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "suite_split": "M12.2_confirmation_n24",
            "stratum": f"structural_and_mechanism_holdout_{tier}",
            "family_split": "structural_and_mechanism_holdout",
            "scale_tier": tier,
            "holdout_kind": "structural_and_mechanism_holdout",
            "holdout_variant": variant,
            "n_executing_domains": n_doms,
            "fake_unexecuted_nodes": 0,
            "systematic_steps": systematic_steps,
            "noise_only_steps": noise_steps,
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def build_m12_confirmation_n24_suite(base_seed: int = 20261224) -> list[HiddenWorldEpisode]:
    """Build the frozen `N = 24` (`2 x 2 = 4 strata x 6 worlds`) M12.2 confirmation suite (`0` fake nodes).

    Strata (`6` independent worlds each = `24` total):
      1. `same_family_medium`: known training generator families, new seeds/parameters (`3–4` domains).
      2. `same_family_deep_coupled`: known families in deep `8`-domain coupled topologies (`20+` steps).
      3. `structural_and_mechanism_holdout_medium`: held-out basis/mechanism combinations (`4` domains).
      4. `structural_and_mechanism_holdout_deep_coupled`: held-out combinations in deep `8`-domain topologies.
    """
    worlds: list[HiddenWorldEpisode] = []

    # Stratum 1: 6 same-family medium worlds
    raw_med = build_blind_multiworld_suite(n_worlds=6, base_seed=base_seed)
    for idx, ep in enumerate(raw_med):
        worlds.append(
            _retag_episode_namespace(
                ep,
                new_world_id=f"m12_conf24_s1_med_same_{idx:02d}",
                obs_prefix=f"c24s1w{idx:02d}",
                extra_metadata={
                    "suite_split": "M12.2_confirmation_n24",
                    "stratum": "same_family_medium",
                    "family_split": "same_family_new_parameters",
                    "scale_tier": "medium",
                    "holdout_kind": "parameter_and_seed_holdout",
                    "fake_unexecuted_nodes": 0,
                },
            )
        )

    # Stratum 2: 6 same-family deep coupled 8-domain worlds
    for idx in range(6):
        w_seed = int(base_seed + 100_003 + idx * 7919)
        worlds.append(_build_same_family_deep_coupled_world(idx, w_seed))

    # Stratum 3: 6 structural_and_mechanism_holdout medium worlds
    for idx in range(6):
        w_seed = int(base_seed + 200_003 + idx * 7919)
        worlds.append(_build_holdout_structure_world(idx, w_seed, deep_coupled=False))

    # Stratum 4: 6 structural_and_mechanism_holdout deep coupled 8-domain worlds
    for idx in range(6):
        w_seed = int(base_seed + 300_003 + idx * 7919)
        worlds.append(_build_holdout_structure_world(idx, w_seed, deep_coupled=True))

    assert len(worlds) == 24
    return worlds


__all__ = [
    "CounterfactualDecisionSnapshot",
    "LearnedRevisionPolicy",
    "POLICY_OPERATOR_FAMILIES",
    "PUBLIC_BASE_FEATURE_NAMES",
    "PolicyGuidedRevisionEngine",
    "STATIC_HEURISTIC_FAMILY_ORDER",
    "build_m12_confirmation_n24_suite",
    "collect_policy_training_dataset",
    "compute_file_bytes_sha256",
    "evaluate_logged_support_transition_consistency",
    "evaluate_policy_offline_via_replay",
    "extract_policy_state_features",
    "generate_proposals_for_family",
    "retag_world_split_id",
]
