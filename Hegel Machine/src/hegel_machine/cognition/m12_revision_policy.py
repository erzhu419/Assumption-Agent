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
    evaluate_theory_on_world,
)
from .m11_contracts import (
    EvaluationProbe,
    M11StepReport,
    RevisionBlanketResult,
    UNIFIED_NLL_MDL_MODE,
    WorldObservation,
    canonical_json_hash,
)
from .m11_dialectical_engine import (
    CandidateProposal,
    DialecticalRevisionEngine,
    eligible_revision_families,
    has_structural_competition_signal,
)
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
    _deserialize_rng_state_json,
    _serialize_rng_state_json,
    build_single_action_replay_config,
    configure_single_action_engine,
    compute_decision_state_digest,
    compute_evidence_prefix_digest,
    execute_single_action_counterfactual,
    extract_dynamic_decision_context,
    extract_engine_replay_config,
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

LEGACY_V2_CONFLICT_CAUSES: tuple[str, ...] = (
    "noise_only",
    "parametric_shift",
    "localized_regime_exception",
    "shared_ancestor_failure",
    "interventional_causal_refutation",
    "cross_domain_unification_opportunity",
    "multi_branch_generalization_opportunity",
)

PUBLIC_BASE_FEATURE_NAMES: tuple[str, ...] = (
    *[f"conflict_is_{c}" for c in LEGACY_V2_CONFLICT_CAUSES],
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

U1_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "conflict_is_wormhole_morphism_mismatch",
    "target_sample_saturation_ratio",
    "has_cross_domain_donor_candidate",
    "estimated_blanket_reverify_ratio",
    "has_active_wormholes",
    "unresolved_obligation_ratio",
)

U1_POLICY_FEATURE_NAMES: tuple[str, ...] = (
    *PUBLIC_BASE_FEATURE_NAMES,
    *U1_EXTRA_FEATURE_NAMES,
)


def _compute_public_feature_map(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult,
) -> dict[str, float]:
    """Compute strictly public, zero-leakage named state, saturation, wormhole, & blanket features."""
    feat_map: dict[str, float] = {
        f"conflict_is_{c}": (1.0 if diagnosis.conflict_kind == c else 0.0)
        for c in LEGACY_V2_CONFLICT_CAUSES
    }
    feat_map["conflict_is_wormhole_morphism_mismatch"] = (
        1.0 if diagnosis.conflict_kind == "wormhole_morphism_mismatch" else 0.0
    )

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
    has_donor = 1.0 if donor_cnt > 0 else 0.0

    unresolved_cnt = sum(
        1 for obl in theory.obligations.values() if obl.epistemic_status in {"unresolved", "refuted"}
    )
    unresolved_scaled = min(10.0, float(unresolved_cnt)) / 5.0

    n_obls = max(1, len(theory.obligations))
    n_validated_obls = sum(1 for obl in theory.obligations.values() if obl.ever_validated)
    n_reverify = len(blanket.obligations_to_reverify)
    reverify_frac = min(1.0, float(n_reverify) / float(n_obls))
    exp_global = 1.0 if blanket.expanded_to_global else 0.0

    affected_obls_log = math.log1p(float(n_reverify))
    dep_closure_log = math.log1p(float(len(blanket.b_verify_nodes)))
    total_backlog_log = math.log1p(float(len(theory.obligations)))
    k_lin_proxy = float(len(obs.feature_names) + 1)
    param_dim_scaled = min(10.0, k_lin_proxy) / 5.0
    est_verify_rows = n_rows + sum(
        len(theory.obligations[eid].observation.x_rows)
        for eid in blanket.obligations_to_reverify
        if eid in theory.obligations
    )
    est_verify_rows_log = math.log1p(float(est_verify_rows))

    # Stage U1 (`U1.4`) zero-leakage public state features:
    hist_dom_rows = sum(
        len(obl.observation.x_rows)
        for eid, obl in theory.obligations.items()
        if eid != obs.evidence_id and obl.domain == obs.domain and obl.ever_validated
    )
    n_target_total_rows = max(1, n_rows + hist_dom_rows)
    target_saturation_ratio = min(2.0, k_lin_proxy / float(n_target_total_rows))
    est_blanket_reverify_ratio = min(1.0, float(n_reverify) / float(max(1, n_validated_obls + 1)))

    wormholes_dict = getattr(theory, "wormholes", None)
    has_wh_objects = bool(
        isinstance(wormholes_dict, dict)
        and any(getattr(w, "epistemic_status", "validated") != "revoked" for w in wormholes_dict.values())
    )
    has_peer_links = any(bool(nd.wormhole_peer_ids) for nd in theory.active_nodes())
    has_active_wormholes = 1.0 if (has_wh_objects or has_peer_links) else 0.0
    unresolved_ratio = min(1.0, float(unresolved_cnt) / float(n_obls)) if len(theory.obligations) > 0 else 0.0

    feat_map.update(
        {
            "has_active_explanation_path": has_path,
            "log_rmse_to_tol_ratio": log_ratio,
            "is_interventional": is_int,
            "log_rows_per_feature": log_density,
            "is_sparse_batch": is_sparse,
            "active_domain_nodes_scaled": dom_active_scaled,
            "active_scoped_branches_scaled": scoped_scaled,
            "has_shared_ancestor_in_path": has_shared_anc,
            "cross_domain_donor_nodes_scaled": donor_scaled,
            "unresolved_backlog_scaled": unresolved_scaled,
            "blanket_reverify_fraction": reverify_frac,
            "blanket_expanded_global": exp_global,
            "affected_obligations_log": affected_obls_log,
            "dependency_closure_size_log": dep_closure_log,
            "total_obligations_backlog_log": total_backlog_log,
            "candidate_param_dim_scaled": param_dim_scaled,
            "estimated_verify_rows_log": est_verify_rows_log,
            "target_sample_saturation_ratio": target_saturation_ratio,
            "has_cross_domain_donor_candidate": has_donor,
            "estimated_blanket_reverify_ratio": est_blanket_reverify_ratio,
            "has_active_wormholes": has_active_wormholes,
            "unresolved_obligation_ratio": unresolved_ratio,
        }
    )
    return feat_map


def extract_policy_state_features(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult,
    *,
    feature_names: tuple[str, ...] = PUBLIC_BASE_FEATURE_NAMES,
) -> np.ndarray:
    """Extract strictly public, zero-leakage state & cost vector gated by `feature_names` (`24`-D v2 default)."""
    feat_map = _compute_public_feature_map(theory, obs, diagnosis, blanket)
    return np.asarray([float(feat_map.get(name, 0.0)) for name in feature_names], dtype=float)


def _expand_contextual_design(
    phi_norm: np.ndarray,
    feature_names: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Expand standardized features `phi` (`N, D`) with structural & cost regime interactions + bias."""
    single = phi_norm.ndim == 1
    arr = phi_norm.reshape(1, -1) if single else phi_norm
    n = arr.shape[0]

    if feature_names is None or tuple(feature_names) == PUBLIC_BASE_FEATURE_NAMES:
        # Exact legacy v2 design (`74`-D) for 100% backward weight compatibility!
        conflicts = arr[:, :7]
        key_indices = [idx for idx in (7, 9, 11, 12, 14, 15, 19) if idx < arr.shape[1]]
        key_struct = arr[:, key_indices]
        interactions = [conflicts * key_struct[:, [k]] for k in range(key_struct.shape[1])]
        psi = np.hstack([arr, *interactions, np.ones((n, 1), dtype=float)])
        return psi[0] if single else psi

    name_to_idx = {name: i for i, name in enumerate(feature_names) if i < arr.shape[1]}
    conflict_indices = [i for i, name in enumerate(feature_names) if name.startswith("conflict_is_") and i < arr.shape[1]]
    if not conflict_indices:
        conflict_indices = list(range(min(7, arr.shape[1])))
    conflicts = arr[:, conflict_indices]

    key_names = (
        "has_active_explanation_path",
        "is_interventional",
        "is_sparse_batch",
        "active_domain_nodes_scaled",
        "has_shared_ancestor_in_path",
        "has_cross_domain_donor_candidate",
        "affected_obligations_log",
        "target_sample_saturation_ratio",
        "estimated_blanket_reverify_ratio",
        "has_active_wormholes",
    )
    key_indices = [name_to_idx[kn] for kn in key_names if kn in name_to_idx]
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


def _fit_l2_quasi_poisson_irls(
    psi: np.ndarray,
    y_nonneg: np.ndarray,
    *,
    l2_reg: float = 1.0,
    max_iter: int = 30,
) -> np.ndarray:
    """Fit nonnegative Quasi-Poisson IRLS (`mu = exp(psi @ w)`) over ALL attempts including `V = 0` (`P1-04`).

    Minimizes strictly convex Bregman loss `sum_i (exp(eta_i) - y_i * eta_i) + 0.5 * l2_reg * ||w[:-1]||_2^2`
    with an UNPENALIZED intercept `w[-1]` (`reg_mat[-1, -1] = 0.0`). First-order optimality guarantees
    exact arithmetic mean conservation `(1/N) * sum_i exp(psi_i @ w) == mean(y_nonneg)` (e.g., `50xV9 + 50xV0 -> 4.5`
    to machine precision, zero `exp(E[log1p(V)]) - 1` Jensen distortion, and strict nonnegativity everywhere).
    """
    n, d = psi.shape
    if n == 0:
        return np.zeros(d, dtype=float)
    y_clean = np.maximum(0.0, np.asarray(y_nonneg, dtype=float))
    mean_y = float(np.mean(y_clean))
    w = np.zeros(d, dtype=float)
    if mean_y <= 1e-12:
        w[-1] = -25.0
        return w

    w[-1] = math.log(mean_y)
    reg_mat = l2_reg * np.eye(d, dtype=float)
    reg_mat[-1, -1] = 0.0  # unpenalized intercept preserves exact unconditional arithmetic mean!

    def _obj(w_vec: np.ndarray) -> float:
        eta_v = np.clip(psi @ w_vec, -25.0, 12.0)
        mu_v = np.exp(eta_v)
        return float(np.sum(mu_v - y_clean * eta_v) + 0.5 * float(w_vec[:-1] @ (l2_reg * w_vec[:-1])))

    curr_loss = _obj(w)
    for _ in range(max_iter):
        eta = np.clip(psi @ w, -25.0, 12.0)
        mu = np.exp(eta)
        grad = psi.T @ (mu - y_clean) + reg_mat @ w
        if float(np.max(np.abs(grad))) < 1e-9:
            break
        w_diag = np.maximum(mu, 1e-6)
        hess = (psi.T * w_diag[None, :]) @ psi + reg_mat + 1e-9 * np.eye(d, dtype=float)
        raw_step = np.linalg.solve(hess, grad)
        # Backtracking line search ensures monotone Bregman descent
        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            cand_w = w - alpha * raw_step
            cand_w[-1] = float(np.clip(cand_w[-1], -25.0, 12.0))
            cand_loss = _obj(cand_w)
            if cand_loss <= curr_loss + 1e-12:
                w = cand_w
                curr_loss = cand_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.max(np.abs(alpha * raw_step))) < 1e-8:
            break
    return w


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
    u1_state_features: list[float] = field(default_factory=list)
    world_id: str = ""


def _invoke_invent_operator_if_available(
    engine: DialecticalRevisionEngine,
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    initial_rmse: float,
) -> list[CandidateProposal]:
    fn = getattr(engine, "_propose_invent_operator", None)
    if not callable(fn):
        return []
    try:
        return list(fn(theory, obs, diagnosis, initial_rmse))
    except TypeError:
        try:
            return list(fn(theory, obs, initial_rmse))
        except TypeError:
            return list(fn(theory, obs))


def generate_proposals_for_family(
    engine: DialecticalRevisionEngine,
    family: str,
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    initial_rmse: float,
    pre_blanket: RevisionBlanketResult | None = None,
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
        out = list(engine._propose_generalize(theory, obs, initial_rmse))
        if getattr(engine, "concept_evolution_enabled", False) and "InventOperator" in engine.allowed_actions:
            out.extend(_invoke_invent_operator_if_available(engine, theory, obs, diagnosis, initial_rmse))
        if (
            getattr(engine, "concept_evolution_enabled", False)
            and getattr(engine, "retrospective_relifting_enabled", False)
            and hasattr(engine, "_propose_retrospective_relifting")
        ):
            b_use = pre_blanket or DynamicRevisionBlanket.discover_blanket(
                theory, obs, explanation_path=diagnosis.explanation_path, diagnosis=diagnosis
            )
            out.extend(engine._propose_retrospective_relifting(theory, obs, b_use, out, initial_rmse))
        return out
    if family == "InventOperator":
        out = _invoke_invent_operator_if_available(engine, theory, obs, diagnosis, initial_rmse)
        if (
            getattr(engine, "concept_evolution_enabled", False)
            and getattr(engine, "retrospective_relifting_enabled", False)
            and hasattr(engine, "_propose_retrospective_relifting")
        ):
            b_use = pre_blanket or DynamicRevisionBlanket.discover_blanket(
                theory, obs, explanation_path=diagnosis.explanation_path, diagnosis=diagnosis
            )
            out.extend(engine._propose_retrospective_relifting(theory, obs, b_use, out, initial_rmse))
        return out
    if family == "Reground":
        return engine._propose_reground(theory, obs, initial_rmse)
    if family == "Unify":
        out = list(engine._propose_unify(theory, obs, initial_rmse))
        if (
            getattr(engine, "concept_evolution_enabled", False)
            and getattr(engine, "retrospective_relifting_enabled", False)
            and hasattr(engine, "_propose_retrospective_relifting")
        ):
            b_use = pre_blanket or DynamicRevisionBlanket.discover_blanket(
                theory, obs, explanation_path=diagnosis.explanation_path, diagnosis=diagnosis
            )
            out.extend(engine._propose_retrospective_relifting(theory, obs, b_use, out, initial_rmse))
        return out
    if family == "Collapse":
        return engine._propose_collapse(theory, obs, initial_rmse)
    if family == "Merge":
        return engine._propose_merge_and_rewire(theory, obs, diagnosis.explanation_path)
    raise ValueError(f"Unknown operator family {family!r}")


def _prepare_post_intake_decision_view(
    engine: DialecticalRevisionEngine,
    theory: GlobalTheoryState,
    obs: WorldObservation,
) -> tuple[str, GlobalTheoryState, WorldObservation, Any, ConflictDiagnosis, RevisionBlanketResult]:
    """Construct unified post-intake `DecisionView` (`G6` / `P1-03`) matching `hegel_step` 30/30 bit-for-bit.

    Preserves true pre-intake `pre_transition_theory_sha256` separately while computing `initial_obligation`,
    `diagnosis`, and `blanket` on a post-intake clone (`append_observation(obs)` applied once, zero mutation
    to `theory` or `theory.verification_receipts`).
    """
    pre_sha = theory.theory_sha256()
    if hasattr(engine, "prepare_revision_context"):
        # Clone first with isolated receipt store so dataset inspection adds zero phantom receipts to `theory`
        work_base = theory.clone()
        work_base.verification_receipts = type(theory.verification_receipts)()
        ctx = engine.prepare_revision_context(work_base, obs)
        if isinstance(ctx, dict):
            post_th = ctx["post_intake_theory"]
            init_obl = ctx["initial_obligation"]
            diag = ctx["diagnosis"]
            blanket = ctx["blanket"]
            pre_sha = str(ctx.get("pre_transition_theory_sha256", pre_sha))
        else:
            post_th = getattr(ctx, "post_intake_theory")
            init_obl = getattr(ctx, "initial_obligation")
            diag = getattr(ctx, "diagnosis")
            blanket = getattr(ctx, "blanket")
            pre_sha = str(getattr(ctx, "pre_transition_theory_sha256", pre_sha))
        obs_bound = post_th.obligations[obs.evidence_id].observation if obs.evidence_id in post_th.obligations else obs
        return pre_sha, post_th, obs_bound, init_obl, diag, blanket

    post_th = theory.clone()
    post_th.verification_receipts = type(theory.verification_receipts)()
    obs_bound = post_th.append_observation(obs).observation
    init_obl = post_th.explain_obligation(obs_bound, update_ledger=False, step_index=obs_bound.step_index)
    diag = ContradictionEngine.diagnose(post_th, obs_bound, prediction=init_obl.prediction_result)
    blanket = DynamicRevisionBlanket.discover_blanket(
        post_th,
        obs_bound,
        explanation_path=diag.explanation_path,
        diagnosis=diag,
    )
    return pre_sha, post_th, obs_bound, init_obl, diag, blanket


def collect_policy_training_dataset(
    train_worlds: list[Any],
    *,
    jsonl_path: str | Path | None = None,
    max_snapshots_per_world: int = 24,
    verifier_version: str = DEFAULT_VERIFIER_VERSION,
    engine_kwargs: dict[str, Any] | None = None,
) -> tuple[list[CounterfactualDecisionSnapshot], list[RevisionTrajectoryStep], ExactCounterfactualReplayKernel]:
    """Collect conflict-free M12.0–M12.1 branching trajectories & post-intake `DecisionView` snapshots (`G6`)."""
    t_collect0 = time.perf_counter()
    recorder = TrajectoryRecorder(
        jsonl_path=jsonl_path,
        verifier_version=verifier_version,
        store_post_snapshots=True,
    )
    snapshots: list[CounterfactualDecisionSnapshot] = []
    extra_eng_kwargs = dict(engine_kwargs or {})

    total_collect_explain_calls = 0
    total_collect_cand_evals = 0
    total_collect_active_queries = 0
    total_collect_active_rows = 0

    for world_idx, world in enumerate(train_worlds):
        w_id = str(getattr(world, "world_id", f"train_world_{world_idx:02d}"))
        observations: list[WorldObservation] = (
            list(world.observations) if hasattr(world, "observations") else list(world)
        )
        oracle = getattr(world, "active_query_oracle", None)
        theory = GlobalTheoryState()
        primary_engine = DialecticalRevisionEngine(
            arm="FullHegel",
            active_query_oracle=oracle,
            **extra_eng_kwargs,
        )
        snap_count = 0

        for obs in observations:
            pre_clone = theory.clone()
            pre_dyn_ctx = extract_dynamic_decision_context(primary_engine, pre_clone)
            pre_dec_dig = compute_decision_state_digest(
                pre_clone,
                obs,
                extra_decision_context=pre_dyn_ctx,
            )
            pref_dig = compute_evidence_prefix_digest(pre_clone, obs)

            # Build unified post-intake `DecisionView` (`G6` / `P1-03`): matches online `_guided_collect_all_proposals`!
            pre_sha, post_intake_th, obs_bound, init_obl, diag, post_blanket = _prepare_post_intake_decision_view(
                primary_engine,
                pre_clone,
                obs,
            )
            total_collect_explain_calls += sum(
                1 for e in post_intake_th.verification_receipts.events if e["kind"] == "explain_obligation"
            )
            init_rmse = init_obl.residual_rmse if init_obl.execution_status == "VALID_IN_SCOPE" else float("inf")

            is_contradiction = (
                (not math.isfinite(init_rmse) or init_rmse > obs_bound.tolerance)
                and not (diag.conflict_kind == "noise_only" and bool(diag.explanation_path))
            )

            # Advance primary exhaustive trajectory (`config_digest` binds full action space -> zero key collision!)
            ev_prim_start = len(theory.verification_receipts.events)
            pre_prim_aq_rows = int(theory.active_query_rows_used()) if hasattr(theory, "active_query_rows_used") else 0
            prim_rep = recorder.run_step(primary_engine, theory, obs, is_counterfactual_branch=False)
            prim_events = theory.verification_receipts.events[ev_prim_start:]
            total_collect_explain_calls += sum(1 for e in prim_events if e["kind"] == "explain_obligation")
            total_collect_cand_evals += sum(1 for e in prim_events if e["kind"] == "candidate_eval")
            total_collect_active_queries += int(getattr(prim_rep, "queries_used", prim_rep.active_queries_issued))
            post_prim_aq_rows = int(theory.active_query_rows_used()) if hasattr(theory, "active_query_rows_used") else 0
            total_collect_active_rows += max(
                0,
                post_prim_aq_rows - pre_prim_aq_rows,
                sum(int((e.get("details") or {}).get("compared_rows", e.get("compared_rows", 0))) for e in prim_events if e["kind"] == "active_query"),
            )

            if is_contradiction and snap_count < max_snapshots_per_world:
                snap_count += 1
                phi_vec = extract_policy_state_features(
                    post_intake_th,
                    obs_bound,
                    diag,
                    post_blanket,
                    feature_names=PUBLIC_BASE_FEATURE_NAMES,
                )
                u1_phi_vec = extract_policy_state_features(
                    post_intake_th,
                    obs_bound,
                    diag,
                    post_blanket,
                    feature_names=U1_POLICY_FEATURE_NAMES,
                )

                outcomes: dict[str, dict[str, Any]] = {}
                for fam in POLICY_OPERATOR_FAMILIES:
                    # 1. Measure TRUE incremental family cost (`V_incremental >= 0`, excluding shared step-entry overhead!)
                    inc_th = post_intake_th.clone()
                    inc_th.verification_receipts = type(post_intake_th.verification_receipts)()
                    cf_eng = DialecticalRevisionEngine(
                        arm="FullHegel",
                        active_query_oracle=oracle,
                        **extra_eng_kwargs,
                    )
                    if hasattr(cf_eng, "active_queries_used") and pre_dyn_ctx:
                        cf_eng.active_queries_used = int(pre_dyn_ctx.get("active_queries_used", 0))
                    fam_props = generate_proposals_for_family(cf_eng, fam, inc_th, obs_bound, diag, init_rmse)
                    gen_ver_calls = sum(
                        1 for e in inc_th.verification_receipts.events if e["kind"] == "explain_obligation"
                    )
                    if not fam_props:
                        total_collect_explain_calls += int(gen_ver_calls)
                        outcomes[fam] = {
                            "emitted": False,
                            "gate_passed": False,
                            "objective_score": None,
                            "new_loss": None,
                            "mdl_bits": None,
                            "verifier_calls": 0,
                            "attempt_verifier_calls": int(gen_ver_calls),
                            "incremental_verifier_calls": int(gen_ver_calls),
                            "candidate_eval_calls": 0,
                            "rejected_work_calls": 0,
                        }
                        continue

                    # Evaluate incremental family proposals with online intra-family stopping semantics
                    ev_eval_start = len(inc_th.verification_receipts.events)
                    evaluated_inc: list[CandidateProposal] = []
                    for p_cand in fam_props:
                        ev_p = cf_eng.evaluate_candidate(inc_th, obs_bound, p_cand, diagnosis=diag)
                        evaluated_inc.append(ev_p)
                        if ev_p.gate_passed and ev_p.new_loss <= 0.85 and ev_p.history_loss <= 0.85:
                            break
                    eval_events = inc_th.verification_receipts.events[ev_eval_start:]
                    inc_eval_ver = sum(1 for e in eval_events if e["kind"] == "explain_obligation")
                    inc_cand_calls = sum(1 for e in eval_events if e["kind"] == "candidate_eval")
                    inc_rej_calls = sum(1 for e in eval_events if e["kind"] == "rejected_candidate_work")
                    incremental_total_v = int(gen_ver_calls + inc_eval_ver)
                    total_collect_explain_calls += incremental_total_v
                    total_collect_cand_evals += int(inc_cand_calls)

                    if fam != "LocalExpr":
                        # Also record exact single-action counterfactual step in `recorder` (`K_new` binds `allowed_actions=[fam]`)
                        br_th = pre_clone.clone()
                        br_th.verification_receipts = deepcopy(pre_clone.verification_receipts)
                        ev_br_start = len(br_th.verification_receipts.events)
                        br_eng = configure_single_action_engine(
                            DialecticalRevisionEngine(
                                arm="FullHegel",
                                active_query_oracle=oracle,
                                **extra_eng_kwargs,
                            ),
                            fam,
                        )
                        if hasattr(br_eng, "active_queries_used") and pre_dyn_ctx:
                            br_eng.active_queries_used = int(pre_dyn_ctx.get("active_queries_used", 0))
                        pre_br_aq_rows = int(br_th.active_query_rows_used()) if hasattr(br_th, "active_query_rows_used") else 0
                        br_rep = recorder.run_step(
                            br_eng,
                            br_th,
                            obs,
                            action_key_override=fam,
                            is_counterfactual_branch=True,
                        )
                        br_events = br_th.verification_receipts.events[ev_br_start:]
                        total_collect_explain_calls += sum(1 for e in br_events if e["kind"] == "explain_obligation")
                        total_collect_cand_evals += sum(1 for e in br_events if e["kind"] == "candidate_eval")
                        total_collect_active_queries += int(getattr(br_rep, "queries_used", br_rep.active_queries_issued))
                        post_br_aq_rows = int(br_th.active_query_rows_used()) if hasattr(br_th, "active_query_rows_used") else 0
                        total_collect_active_rows += max(
                            0,
                            post_br_aq_rows - pre_br_aq_rows,
                            sum(int((e.get("details") or {}).get("compared_rows", e.get("compared_rows", 0))) for e in br_events if e["kind"] == "active_query"),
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
                                "attempt_verifier_calls": ver_calls,
                                "incremental_verifier_calls": incremental_total_v,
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
                                "attempt_verifier_calls": ver_calls,
                                "incremental_verifier_calls": incremental_total_v,
                                "candidate_eval_calls": cand_calls,
                                "rejected_work_calls": rej_calls,
                            }
                    else:
                        valid_fam = [p for p in evaluated_inc if p.gate_passed]
                        if valid_fam:
                            best_p = min(valid_fam, key=cf_eng._winner_key)
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": True,
                                "objective_score": float(best_p.objective_score),
                                "new_loss": float(best_p.new_loss),
                                "mdl_bits": float(best_p.mdl_bits),
                                "verifier_calls": int(inc_eval_ver),
                                "attempt_verifier_calls": incremental_total_v,
                                "incremental_verifier_calls": incremental_total_v,
                                "candidate_eval_calls": int(inc_cand_calls),
                                "rejected_work_calls": int(inc_rej_calls),
                            }
                        else:
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": False,
                                "objective_score": None,
                                "new_loss": None,
                                "mdl_bits": None,
                                "verifier_calls": int(inc_eval_ver),
                                "attempt_verifier_calls": incremental_total_v,
                                "incremental_verifier_calls": incremental_total_v,
                                "candidate_eval_calls": int(inc_cand_calls),
                                "rejected_work_calls": int(inc_rej_calls),
                            }

                snapshots.append(
                    CounterfactualDecisionSnapshot(
                        pre_theory_sha256=pre_sha,
                        pre_decision_state_digest=pre_dec_dig,
                        evidence_prefix_digest=pref_dig,
                        incoming_evidence_id=obs.evidence_id,
                        state_features=[float(v) for v in phi_vec],
                        family_outcomes=outcomes,
                        u1_state_features=[float(v) for v in u1_phi_vec],
                        world_id=w_id,
                    )
                )

    collect_wall_ms = (time.perf_counter() - t_collect0) * 1000.0
    kernel = ExactCounterfactualReplayKernel(steps=recorder.steps, verifier_version=verifier_version)
    kernel.collection_cost_ledger = {  # type: ignore[attr-defined]
        "train_worlds": len(train_worlds),
        "snapshots_collected": len(snapshots),
        "recorded_transitions": kernel.recorded_transition_count(),
        "explain_obligation_calls": int(total_collect_explain_calls),
        "candidate_eval_calls": int(total_collect_cand_evals),
        "active_query_calls": int(total_collect_active_queries),
        "active_query_rows": int(total_collect_active_rows),
        "wall_clock_ms": round(float(collect_wall_ms), 3),
    }
    return snapshots, recorder.steps, kernel


# ============================================================================
# 2. Learned Contextual Cost-Aware Revision Policy (`LearnedRevisionPolicy`)
# ============================================================================


POLICY_OBJECTIVE_MODES: frozenset[str] = frozenset({"legacy_log_cost", "cost_normalized_roi"})
LEGACY_POLICY_SCHEMA_V2: str = "m12_2_learned_revision_policy_v2_r3"
U1_POLICY_SCHEMA_V3: str = "m12_u1_cost_normalized_policy_v3"
COST_HEAD_LEGACY_LOG1P: str = "legacy_ridge_log1p"
COST_HEAD_QUASI_POISSON_INC: str = "unconditional_quasi_poisson_arithmetic_mean"
U1_CV_BETA_GRID: tuple[float, ...] = (0.75, 1.0, 1.25)
U1_CV_MARGIN_GRID: tuple[float, ...] = (0.0, 0.03, 0.06)


def _predict_expected_v_from_weights(
    wc: np.ndarray,
    psi: np.ndarray,
    *,
    cost_head_mode: str,
) -> tuple[float, float]:
    """Return `(expected_v, raw_eta_or_clog)` from `wc @ psi` according to `cost_head_mode`."""
    if cost_head_mode == COST_HEAD_QUASI_POISSON_INC:
        eta = float(np.clip(float(np.dot(wc, psi)), -25.0, 9.5))
        expected_v = 0.0 if eta <= -20.0 else float(math.exp(eta))
        return max(0.0, expected_v), eta
    c_log_hat = float(np.clip(float(np.dot(wc, psi)), 0.0, 8.0))
    return max(0.0, math.exp(c_log_hat) - 1.0), c_log_hat


def _fit_heads_on_design(
    snapshots: list[CounterfactualDecisionSnapshot],
    psi_mat: np.ndarray,
    j_mins: np.ndarray,
    *,
    l2_reg: float,
    cost_penalty_alpha: float,
    policy_objective_mode: str,
) -> tuple[
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, list[float]],
    dict[str, float],
    dict[str, float],
]:
    n_snaps, d_psi = psi_mat.shape
    pass_weights: dict[str, list[float]] = {}
    adv_weights: dict[str, list[float]] = {}
    cost_weights: dict[str, list[float]] = {}
    pass_priors: dict[str, float] = {}
    util_cost_priors: dict[str, float] = {}

    u_temp = 3.2 if policy_objective_mode == "cost_normalized_roi" else 2.5

    for fam in POLICY_OPERATOR_FAMILIES:
        y_pass = np.asarray(
            [1.0 if s.family_outcomes.get(fam, {}).get("gate_passed", False) else 0.0 for s in snapshots],
            dtype=float,
        )
        y_emitted = np.asarray(
            [1.0 if s.family_outcomes.get(fam, {}).get("emitted", False) else 0.0 for s in snapshots],
            dtype=float,
        )
        if policy_objective_mode == "cost_normalized_roi":
            raw_v_arr = np.asarray(
                [
                    max(
                        0.0,
                        float(
                            s.family_outcomes.get(fam, {}).get(
                                "incremental_verifier_calls",
                                s.family_outcomes.get(fam, {}).get(
                                    "attempt_verifier_calls",
                                    s.family_outcomes.get(fam, {}).get("verifier_calls", 0),
                                ),
                            )
                        ),
                    )
                    for s in snapshots
                ],
                dtype=float,
            )
            y_log_cost = np.log1p(raw_v_arr)
        else:
            raw_v_arr = np.asarray(
                [max(0.0, float(s.family_outcomes.get(fam, {}).get("verifier_calls", 0))) for s in snapshots],
                dtype=float,
            )
            y_log_cost = np.log1p(raw_v_arr)

        prior_p = float(np.mean(y_pass))
        pass_priors[fam] = round(prior_p, 6)

        def _u1_epistemic_gain(out_f: dict[str, Any], j_min_val: float, fam_name: str) -> float:
            j_gap = max(0.0, float(out_f["objective_score"]) - j_min_val)
            n_loss = float(out_f.get("new_loss") if out_f.get("new_loss") is not None else 0.5)
            fit_gain = max(0.20, 1.0 - 0.25 * min(1.0, n_loss))
            mdl_gain = math.exp(-3.2 * j_gap)
            base_u = fit_gain * mdl_gain
            # Penalize piecewise `Specialize` when a non-fragmenting mechanism also passes at lower J
            if fam_name == "Specialize" and j_gap > 0.03:
                return 0.30 * base_u
            return base_u

        fam_static_vals: list[float] = []
        for i, s in enumerate(snapshots):
            out_f = s.family_outcomes.get(fam, {})
            if out_f.get("gate_passed") and out_f.get("objective_score") is not None and math.isfinite(j_mins[i]):
                if policy_objective_mode == "cost_normalized_roi":
                    u_val = _u1_epistemic_gain(out_f, float(j_mins[i]), fam)
                    fam_static_vals.append(u_val / ((float(raw_v_arr[i]) + 0.5) ** 0.85))
                else:
                    u_val = math.exp(-u_temp * max(0.0, float(out_f["objective_score"]) - j_mins[i]))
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
                    (
                        _u1_epistemic_gain(s.family_outcomes[fam], float(j_mins[i]), fam)
                        if policy_objective_mode == "cost_normalized_roi"
                        else math.exp(-u_temp * max(0.0, float(s.family_outcomes[fam]["objective_score"]) - j_mins[i]))
                    )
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
                    (
                        _u1_epistemic_gain(snapshots[i].family_outcomes[fam], float(j_mins[i]), fam)
                        if policy_objective_mode == "cost_normalized_roi"
                        else math.exp(-u_temp * max(0.0, float(snapshots[i].family_outcomes[fam]["objective_score"]) - j_mins[i]))
                    )
                    for i in np.flatnonzero(pass_mask)
                ],
                dtype=float,
            )
            w_a = _fit_l2_ridge(psi_mat[pass_mask], y_opt_sub, l2_reg=l2_reg)

        if policy_objective_mode == "cost_normalized_roi":
            # `P1-04`: Include ALL zero-cost attempts (`V = 0`) and fit Quasi-Poisson arithmetic mean `E[V_inc | s, a]`!
            w_c = _fit_l2_quasi_poisson_irls(psi_mat, raw_v_arr, l2_reg=l2_reg)
        else:
            emit_mask = y_emitted > 0.5
            if np.any(emit_mask):
                w_c = _fit_l2_ridge(psi_mat[emit_mask], y_log_cost[emit_mask], l2_reg=l2_reg)
            else:
                w_c = np.zeros(d_psi, dtype=float)

        pass_weights[fam] = [float(v) for v in w_p]
        adv_weights[fam] = [float(v) for v in w_a]
        cost_weights[fam] = [float(v) for v in w_c]

    return pass_weights, adv_weights, cost_weights, pass_priors, util_cost_priors


def _simulate_snapshot_guided_step(
    snap: CounterfactualDecisionSnapshot,
    ranked_families: list[str],
    *,
    j_min: float,
    fam_components: dict[str, dict[str, float]] | None,
    selective_stop_loss: bool,
    selective_stop_margin: float,
    cost_eps: float,
    early_accept_new_loss: float = 0.85,
    guided_family_budget: int = 2,
) -> tuple[float, float]:
    """Evaluate incremental verifier calls (`0` duplicated step-entry overhead!) on synthetic snapshot-only inputs."""
    total_v = 0.0
    non_empty = 0
    best_j: float | None = None
    best_loss: float = float("inf")
    best_fam: str = ""

    for idx, fam in enumerate(ranked_families):
        out = snap.family_outcomes.get(fam, {})
        inc_v = float(
            out.get(
                "incremental_verifier_calls",
                out.get("attempt_verifier_calls", out.get("verifier_calls", 0)),
            )
        )
        total_v += inc_v
        if not out.get("emitted", False):
            continue
        non_empty += 1
        if out.get("gate_passed", False) and out.get("objective_score") is not None:
            j_val = float(out["objective_score"])
            n_loss = float(out.get("new_loss") if out.get("new_loss") is not None else 0.5)
            if best_j is None or j_val < best_j:
                best_j = j_val
                best_loss = n_loss
                best_fam = fam

        if best_j is not None and best_loss <= early_accept_new_loss and non_empty <= guided_family_budget:
            if not selective_stop_loss or fam_components is None:
                break
            next_fams = [nf for nf in ranked_families[idx + 1 :] if nf in POLICY_OPERATOR_FAMILIES]
            if not next_fams:
                break
            nf = next_fams[0]
            comp = fam_components[nf]
            j_gap_curr = max(0.0, best_j - j_min) if math.isfinite(j_min) else 0.0
            fit_curr = max(0.20, 1.0 - 0.25 * min(1.0, best_loss))
            u_curr = fit_curr * math.exp(-3.2 * j_gap_curr)
            if best_fam == "Specialize" and j_gap_curr > 0.03:
                u_curr *= 0.30
            marg_roi = max(0.0, comp["p_pass"] * comp["delta_u"] - u_curr) / (comp["expected_v"] + cost_eps)
            if marg_roi <= selective_stop_margin:
                break

        if non_empty >= guided_family_budget and best_j is not None:
            break

    if best_j is None or not math.isfinite(j_min):
        return total_v, 0.0
    j_gap = max(0.0, best_j - j_min)
    fit_g = max(0.20, 1.0 - 0.25 * min(1.0, best_loss))
    mdl_g = math.exp(-3.2 * j_gap)
    u_sim = fit_g * mdl_g
    if best_fam == "Specialize" and j_gap > 0.03:
        u_sim *= 0.30
    return total_v, u_sim


def _run_cv_guided_world_rollout(
    world: Any,
    *,
    mode: str,
    learned_policy: "LearnedRevisionPolicy | None",
    selective_stop_loss: bool | None,
    random_seed: int = 40401,
    engine_kwargs: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Execute one real `PolicyGuidedRevisionEngine` rollout on `world` for train-only fold validation (`G6`)."""
    th = GlobalTheoryState()
    oracle = getattr(world, "active_query_oracle", None)
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=True,
        active_query_oracle=oracle,
        **(engine_kwargs or {}),
    )
    guided = PolicyGuidedRevisionEngine(
        eng,
        mode=mode,
        learned_policy=learned_policy,
        guided_family_budget=2,
        selective_stop_loss=selective_stop_loss,
        max_candidate_evals_per_step=24,
        random_seed=random_seed,
    )
    reports: list[M11StepReport] = []
    step_theories: dict[int, GlobalTheoryState] = {}
    for obs in world.observations:
        rep = guided.hegel_step(th, obs)
        reports.append(rep)
        step_theories[obs.step_index] = th.clone()

    ev = evaluate_theory_on_world(
        th,
        world,
        reports,
        step_theories=step_theories,
        require_activation_snapshots=True,
    )
    rc = th.verification_receipts.counts()
    aq_calls = (
        eng.effective_active_queries_used(th)
        if hasattr(eng, "effective_active_queries_used")
        else sum(int(getattr(r, "queries_used", r.active_queries_issued)) for r in reports)
    )
    aq_rows = (
        eng.effective_active_query_rows_used(th)
        if hasattr(eng, "effective_active_query_rows_used")
        else sum(int((e.get("details") or {}).get("compared_rows", e.get("compared_rows", 0))) for e in th.verification_receipts.events if e["kind"] == "active_query")
    )
    return {
        "v_calls": float(rc.get("explain_obligation", 0)),
        "cand_evals": float(rc.get("candidate_eval", 0)),
        "aq_calls": float(aq_calls),
        "aq_rows": float(aq_rows),
        "ood_pass": float(ev["novel_prediction_pass_rate"]),
        "retention": float(ev["historical_explanation_retention"]),
    }


def _calibrate_u1_roi_hyperparameters(
    snapshots: list[CounterfactualDecisionSnapshot],
    raw_phi_mat: np.ndarray,
    j_mins: np.ndarray,
    *,
    feature_names: tuple[str, ...],
    l2_reg: float,
    cost_penalty_alpha: float,
    cost_eps: float = 0.5,
    train_worlds: list[Any] | None = None,
    cv_engine_kwargs: dict[str, Any] | None = None,
    cv_quality_max_drop: float = 0.025,
) -> tuple[float, float, bool, dict[str, Any]]:
    """Calibrate `(beta, selective_stop_margin, stop_enabled)` via 5-fold train-only real guided rollouts (`G6`)."""
    t_cv0 = time.perf_counter()
    n_snaps = len(snapshots)
    if n_snaps < 4:
        return (
            1.0,
            0.03,
            True,
            {
                "cv_evaluation_mode": "small_sample_default",
                "cv_folds": 0,
                "selected_beta": 1.0,
                "selected_stop_margin": 0.03,
                "selected_selective_stop_loss": True,
                "cv_explain_obligation_calls": 0,
                "cv_candidate_eval_calls": 0,
                "cv_active_query_calls": 0,
                "cv_active_query_rows": 0,
                "cv_wall_clock_ms": 0.0,
            },
        )

    world_by_id: dict[str, Any] = {}
    if train_worlds:
        for idx_w, w in enumerate(train_worlds):
            wid = str(getattr(w, "world_id", f"train_world_{idx_w:02d}"))
            if hasattr(w, "observations") and hasattr(w, "heldout_probes"):
                world_by_id[wid] = w

    distinct_worlds = list(dict.fromkeys(s.world_id for s in snapshots if s.world_id))
    rollout_worlds = [wid for wid in distinct_worlds if wid in world_by_id]

    # Pre-specified small grid (`G6`): `beta in (0.75, 1.0, 1.25)` x `margin in (0.0, 0.03, 0.06)` + no-stop control!
    candidate_grid: list[tuple[float, float, bool]] = [
        *((float(b), float(m), True) for b in U1_CV_BETA_GRID for m in U1_CV_MARGIN_GRID),
        (1.0, 0.0, False),
    ]

    # Path A (Primary): 100% Real `PolicyGuidedRevisionEngine` Rollouts on Disjoint Validation-Fold Worlds!
    if len(rollout_worlds) >= 2:
        n_folds = min(5, len(rollout_worlds))
        world_buckets = [rollout_worlds[k::n_folds] for k in range(n_folds)]
        real_folds: list[tuple[np.ndarray, list[str]]] = []
        for bucket in world_buckets:
            bset = set(bucket)
            tr_idx = np.asarray([i for i, s in enumerate(snapshots) if s.world_id not in bset], dtype=int)
            if bucket and tr_idx.size > 0:
                real_folds.append((tr_idx, list(bucket)))

        if real_folds:
            cv_explain_calls = 0
            cv_cand_evals = 0
            cv_aq_calls = 0
            cv_aq_rows = 0

            # Precompute fold-validation Random_Order_Budgeted baselines (`3`-seed world mean on train folds)
            rand_baseline: dict[str, dict[str, float]] = {}
            for _, val_wids in real_folds:
                for wid in val_wids:
                    w_obj = world_by_id[wid]
                    r_runs = [
                        _run_cv_guided_world_rollout(
                            w_obj,
                            mode="random",
                            learned_policy=None,
                            selective_stop_loss=False,
                            random_seed=rs,
                            engine_kwargs=cv_engine_kwargs,
                        )
                        for rs in (40401, 40402, 40403)
                    ]
                    for rr in r_runs:
                        cv_explain_calls += int(rr["v_calls"])
                        cv_cand_evals += int(rr["cand_evals"])
                        cv_aq_calls += int(rr["aq_calls"])
                        cv_aq_rows += int(rr["aq_rows"])
                    rand_baseline[wid] = {
                        "v_calls": float(np.mean([r["v_calls"] for r in r_runs])),
                        "ood_pass": float(np.mean([r["ood_pass"] for r in r_runs])),
                    }

            # Fit fold head parameters strictly on `tr_idx` once per fold
            fold_fitted: list[tuple[list[str], list[float], list[float], dict[str, list[float]], dict[str, list[float]], dict[str, list[float]], tuple[str, ...]]] = []
            for tr_idx, val_wids in real_folds:
                tr_snaps = [snapshots[int(i)] for i in tr_idx]
                f_mean = np.mean(raw_phi_mat[tr_idx], axis=0)
                f_std = np.std(raw_phi_mat[tr_idx], axis=0)
                f_std_safe = np.where(f_std < 1e-6, 1.0, f_std)
                psi_tr = _expand_contextual_design(
                    (raw_phi_mat[tr_idx] - f_mean[None, :]) / f_std_safe[None, :],
                    feature_names,
                )
                pw, aw, cw, _, u_priors = _fit_heads_on_design(
                    tr_snaps,
                    psi_tr,
                    j_mins[tr_idx],
                    l2_reg=l2_reg,
                    cost_penalty_alpha=cost_penalty_alpha,
                    policy_objective_mode="cost_normalized_roi",
                )
                f_static = tuple(
                    sorted(
                        POLICY_OPERATOR_FAMILIES,
                        key=lambda f: (-u_priors[f], STATIC_HEURISTIC_FAMILY_ORDER.index(f)),
                    )
                )
                fold_fitted.append(
                    (
                        val_wids,
                        [float(v) for v in f_mean],
                        [float(v) for v in f_std_safe],
                        pw,
                        aw,
                        cw,
                        f_static,
                    )
                )

            grid_records: list[dict[str, Any]] = []
            for beta, stop_margin, stop_enabled in candidate_grid:
                rel_savs: list[float] = []
                oods: list[float] = []
                rets: list[float] = []
                for val_wids, fm_l, fs_l, pw_d, aw_d, cw_d, st_ord in fold_fitted:
                    fold_pol = LearnedRevisionPolicy(
                        operator_families=POLICY_OPERATOR_FAMILIES,
                        feature_names=feature_names,
                        feature_mean=fm_l,
                        feature_std=fs_l,
                        pass_weights=pw_d,
                        advantage_weights=aw_d,
                        cost_weights=cw_d,
                        train_only_static_order=st_ord,
                        cost_penalty_alpha=cost_penalty_alpha,
                        policy_objective_mode="cost_normalized_roi",
                        cost_head_mode=COST_HEAD_QUASI_POISSON_INC,
                        cost_exponent_beta=float(beta),
                        selective_stop_margin=float(stop_margin),
                        selective_stop_enabled_default=bool(stop_enabled),
                        cost_eps=cost_eps,
                    )
                    for wid in val_wids:
                        res = _run_cv_guided_world_rollout(
                            world_by_id[wid],
                            mode="learned",
                            learned_policy=fold_pol,
                            selective_stop_loss=bool(stop_enabled),
                            engine_kwargs=cv_engine_kwargs,
                        )
                        cv_explain_calls += int(res["v_calls"])
                        cv_cand_evals += int(res["cand_evals"])
                        cv_aq_calls += int(res["aq_calls"])
                        cv_aq_rows += int(res["aq_rows"])
                        rv = rand_baseline[wid]["v_calls"]
                        rel_savs.append((rv - res["v_calls"]) / max(1.0, rv))
                        oods.append(res["ood_pass"])
                        rets.append(res["retention"])

                grid_records.append(
                    {
                        "beta": float(beta),
                        "stop_margin": float(stop_margin),
                        "selective_stop_loss": bool(stop_enabled),
                        "cv_mean_delta_12": round(float(np.mean(rel_savs)), 6),
                        "cv_mean_ood_pass_rate": round(float(np.mean(oods)), 6),
                        "cv_mean_retention": round(float(np.mean(rets)), 6),
                    }
                )

            max_cv_ood = max(float(r["cv_mean_ood_pass_rate"]) for r in grid_records)
            rand_cv_ood = float(np.mean([b["ood_pass"] for b in rand_baseline.values()]))
            quality_floor = max(rand_cv_ood, max_cv_ood - float(cv_quality_max_drop))
            eligible = [
                r
                for r in grid_records
                if float(r["cv_mean_retention"]) >= 1.0 - 1e-9
                and float(r["cv_mean_ood_pass_rate"]) >= quality_floor - 1e-9
            ]
            if not eligible:
                eligible = [
                    r
                    for r in grid_records
                    if float(r["cv_mean_ood_pass_rate"]) >= max_cv_ood - float(cv_quality_max_drop) - 1e-9
                ]
            best_rec = max(
                eligible or grid_records,
                key=lambda r: (float(r["cv_mean_delta_12"]), float(r["cv_mean_ood_pass_rate"])),
            )
            cv_wall_ms = (time.perf_counter() - t_cv0) * 1000.0
            return (
                float(best_rec["beta"]),
                float(best_rec["stop_margin"]),
                bool(best_rec["selective_stop_loss"]),
                {
                    "cv_evaluation_mode": "real_guided_world_rollout",
                    "cv_folds": len(real_folds),
                    "grid_configs_evaluated": len(grid_records),
                    "random_cv_ood_pass_rate": round(rand_cv_ood, 6),
                    "max_cv_ood_pass_rate": round(max_cv_ood, 6),
                    "quality_floor_ood_pass_rate": round(quality_floor, 6),
                    "selected_beta": float(best_rec["beta"]),
                    "selected_stop_margin": float(best_rec["stop_margin"]),
                    "selected_selective_stop_loss": bool(best_rec["selective_stop_loss"]),
                    "selected_cv_mean_delta_12": float(best_rec["cv_mean_delta_12"]),
                    "selected_cv_mean_ood_pass_rate": float(best_rec["cv_mean_ood_pass_rate"]),
                    "cv_explain_obligation_calls": int(cv_explain_calls),
                    "cv_candidate_eval_calls": int(cv_cand_evals),
                    "cv_active_query_calls": int(cv_aq_calls),
                    "cv_active_query_rows": int(cv_aq_rows),
                    "cv_wall_clock_ms": round(float(cv_wall_ms), 3),
                },
            )

    # Path B (Fallback ONLY when synthetic snapshots are passed without `train_worlds` episode objects):
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    if len(distinct_worlds) >= 2:
        n_folds = min(5, len(distinct_worlds))
        world_buckets = [distinct_worlds[k::n_folds] for k in range(n_folds)]
        for bucket in world_buckets:
            bset = set(bucket)
            val_idx = np.asarray([i for i, s in enumerate(snapshots) if s.world_id in bset], dtype=int)
            tr_idx = np.asarray([i for i, s in enumerate(snapshots) if s.world_id not in bset], dtype=int)
            if val_idx.size > 0 and tr_idx.size > 0:
                folds.append((tr_idx, val_idx))
    if not folds:
        n_folds = min(4, n_snaps)
        all_idx = np.arange(n_snaps, dtype=int)
        for k in range(n_folds):
            val_idx = all_idx[k::n_folds]
            tr_idx = np.setdiff1d(all_idx, val_idx)
            if val_idx.size > 0 and tr_idx.size > 0:
                folds.append((tr_idx, val_idx))

    fold_models: list[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]] = []
    random_v_by_snap = np.zeros(n_snaps, dtype=float)
    for i, snap in enumerate(snapshots):
        rv_list: list[float] = []
        for rseed in (40401, 40402, 40403, 40404, 40405):
            rng = np.random.default_rng(rseed + 17 * i)
            perm = list(POLICY_OPERATOR_FAMILIES)
            rng.shuffle(perm)
            rv, _ = _simulate_snapshot_guided_step(
                snap,
                perm,
                j_min=float(j_mins[i]),
                fam_components=None,
                selective_stop_loss=False,
                selective_stop_margin=0.0,
                cost_eps=cost_eps,
                early_accept_new_loss=0.65,
            )
            rv_list.append(rv)
        random_v_by_snap[i] = float(np.mean(rv_list))

    for tr_idx, val_idx in folds:
        tr_snaps = [snapshots[int(i)] for i in tr_idx]
        f_mean = np.mean(raw_phi_mat[tr_idx], axis=0)
        f_std = np.std(raw_phi_mat[tr_idx], axis=0)
        f_std_safe = np.where(f_std < 1e-6, 1.0, f_std)
        psi_tr = _expand_contextual_design((raw_phi_mat[tr_idx] - f_mean[None, :]) / f_std_safe[None, :], feature_names)
        psi_val = _expand_contextual_design((raw_phi_mat[val_idx] - f_mean[None, :]) / f_std_safe[None, :], feature_names)
        pw, aw, cw, _, _ = _fit_heads_on_design(
            tr_snaps,
            psi_tr,
            j_mins[tr_idx],
            l2_reg=l2_reg,
            cost_penalty_alpha=cost_penalty_alpha,
            policy_objective_mode="cost_normalized_roi",
        )
        fold_models.append(
            (
                val_idx,
                psi_val,
                {k: np.asarray(v, dtype=float) for k, v in pw.items()},
                {k: np.asarray(v, dtype=float) for k, v in aw.items()},
                {k: np.asarray(v, dtype=float) for k, v in cw.items()},
            )
        )

    snap_grid_records: list[dict[str, Any]] = []
    snap_only_grid = [(float(b), float(m), True) for b in U1_CV_BETA_GRID for m in U1_CV_MARGIN_GRID]
    for beta, stop_margin, stop_enabled in snap_only_grid:
        rel_savings_all: list[float] = []
        utils_all: list[float] = []
        for val_idx, psi_val, pw_np, aw_np, cw_np in fold_models:
            for row_pos, snap_i in enumerate(val_idx):
                psi_row = psi_val[row_pos]
                comps: dict[str, dict[str, float]] = {}
                for fam in POLICY_OPERATOR_FAMILIES:
                    p_hat = float(_sigmoid(np.asarray(float(np.dot(pw_np[fam], psi_row)))).item())
                    u_hat = float(np.clip(float(np.dot(aw_np[fam], psi_row)), 0.05, 1.50))
                    e_v, _ = _predict_expected_v_from_weights(
                        cw_np[fam],
                        psi_row,
                        cost_head_mode=COST_HEAD_QUASI_POISSON_INC,
                    )
                    prio = (p_hat * u_hat) / ((e_v + cost_eps) ** beta)
                    comps[fam] = {
                        "p_pass": p_hat,
                        "delta_u": u_hat,
                        "expected_v": e_v,
                        "priority": prio,
                    }
                ranked = sorted(
                    POLICY_OPERATOR_FAMILIES,
                    key=lambda f: (-comps[f]["priority"], POLICY_OPERATOR_FAMILIES.index(f)),
                )
                lv, lu = _simulate_snapshot_guided_step(
                    snapshots[int(snap_i)],
                    ranked,
                    j_min=float(j_mins[int(snap_i)]),
                    fam_components=comps if stop_enabled else None,
                    selective_stop_loss=bool(stop_enabled),
                    selective_stop_margin=stop_margin,
                    cost_eps=cost_eps,
                    early_accept_new_loss=0.85 if stop_enabled else 0.65,
                )
                rv = random_v_by_snap[int(snap_i)]
                rel_savings_all.append((rv - lv) / max(1.0, rv))
                utils_all.append(lu)

        snap_grid_records.append(
            {
                "beta": float(beta),
                "stop_margin": float(stop_margin),
                "selective_stop_loss": bool(stop_enabled),
                "cv_mean_delta_12": round(float(np.mean(rel_savings_all)), 6),
                "cv_mean_utility": round(float(np.mean(utils_all)), 6),
            }
        )

    max_cv_util = max(float(r["cv_mean_utility"]) for r in snap_grid_records)
    eligible_s = [r for r in snap_grid_records if float(r["cv_mean_utility"]) >= max_cv_util - 0.03]
    best_s = max(eligible_s or snap_grid_records, key=lambda r: (float(r["cv_mean_delta_12"]), float(r["cv_mean_utility"])))
    cv_wall_ms = (time.perf_counter() - t_cv0) * 1000.0
    return (
        float(best_s["beta"]),
        float(best_s["stop_margin"]),
        bool(best_s["selective_stop_loss"]),
        {
            "cv_evaluation_mode": "snapshot_incremental_fallback",
            "cv_folds": len(folds),
            "grid_configs_evaluated": len(snap_grid_records),
            "max_cv_utility": round(float(max_cv_util), 6),
            "selected_beta": float(best_s["beta"]),
            "selected_stop_margin": float(best_s["stop_margin"]),
            "selected_selective_stop_loss": bool(best_s["selective_stop_loss"]),
            "selected_cv_mean_delta_12": float(best_s["cv_mean_delta_12"]),
            "selected_cv_mean_utility": float(best_s["cv_mean_utility"]),
            "cv_explain_obligation_calls": 0,
            "cv_candidate_eval_calls": 0,
            "cv_active_query_calls": 0,
            "cv_active_query_rows": 0,
            "cv_wall_clock_ms": round(float(cv_wall_ms), 3),
        },
    )


@dataclass
class LearnedRevisionPolicy:
    """Deterministic contextual ranking policy over `POLICY_OPERATOR_FAMILIES` (`v2` legacy & `v3` U1 ROI)."""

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
    policy_objective_mode: str = "legacy_log_cost"
    cost_head_mode: str = COST_HEAD_LEGACY_LOG1P
    cost_exponent_beta: float = 0.75
    selective_stop_margin: float = 0.03
    selective_stop_enabled_default: bool = True
    cost_eps: float = 0.5
    inner_cv_summary: dict[str, Any] = field(default_factory=dict)
    fit_cpu_ms: float = 0.0
    train_snapshot_count: int = 0
    training_seed_tag: str = ""
    weights_sha256: str = ""

    @property
    def canonical_weights_sha256(self) -> str:
        return self.weights_sha256

    @property
    def schema_version(self) -> str:
        return (
            U1_POLICY_SCHEMA_V3
            if self.policy_objective_mode == "cost_normalized_roi"
            else LEGACY_POLICY_SCHEMA_V2
        )

    def export_exact_weights_payload(self) -> dict[str, Any]:
        """Export full unrounded IEEE-754 parameter payload for `m12_replay_config_v4` (`G4`)."""
        return {
            "schema_version": self.schema_version,
            "policy_objective_mode": self.policy_objective_mode,
            "cost_head_mode": self.cost_head_mode,
            "operator_families": list(self.operator_families),
            "feature_names": list(self.feature_names),
            "train_only_static_order": list(self.train_only_static_order),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_std": [float(v) for v in self.feature_std],
            "pass_weights": {k: [float(v) for v in vals] for k, vals in sorted(self.pass_weights.items())},
            "advantage_weights": {k: [float(v) for v in vals] for k, vals in sorted(self.advantage_weights.items())},
            "cost_weights": {k: [float(v) for v in vals] for k, vals in sorted(self.cost_weights.items())},
        }

    def compute_weights_sha256(self) -> str:
        """Compute canonical rounded-parameter SHA-256 (`v2` legacy exact or `v3` U1 ROI)."""
        if self.policy_objective_mode == "legacy_log_cost":
            return canonical_json_hash(
                {
                    "schema_version": LEGACY_POLICY_SCHEMA_V2,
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

        return canonical_json_hash(
            {
                "schema_version": U1_POLICY_SCHEMA_V3,
                "policy_objective_mode": self.policy_objective_mode,
                "cost_head_mode": self.cost_head_mode,
                "operator_families": list(self.operator_families),
                "feature_names": list(self.feature_names),
                "train_only_static_order": list(self.train_only_static_order),
                "cost_exponent_beta": round(float(self.cost_exponent_beta), 8),
                "selective_stop_margin": round(float(self.selective_stop_margin), 8),
                "selective_stop_enabled_default": bool(self.selective_stop_enabled_default),
                "cost_eps": round(float(self.cost_eps), 8),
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
        policy_objective_mode: str = "legacy_log_cost",
        train_worlds: list[Any] | None = None,
        cv_engine_kwargs: dict[str, Any] | None = None,
        cv_quality_max_drop: float = 0.025,
    ) -> "LearnedRevisionPolicy":
        if not snapshots:
            raise ValueError("LearnedRevisionPolicy.fit requires non-empty CounterfactualDecisionSnapshots")
        if policy_objective_mode not in POLICY_OBJECTIVE_MODES:
            raise ValueError(f"Unsupported policy_objective_mode: {policy_objective_mode!r}")

        t_fit0 = time.process_time()
        use_u1_feats = (
            policy_objective_mode == "cost_normalized_roi"
            and all(len(s.u1_state_features) == len(U1_POLICY_FEATURE_NAMES) for s in snapshots)
        )
        chosen_feat_names = U1_POLICY_FEATURE_NAMES if use_u1_feats else PUBLIC_BASE_FEATURE_NAMES
        phi_mat = np.asarray(
            [s.u1_state_features if use_u1_feats else s.state_features for s in snapshots],
            dtype=float,
        )
        f_mean = np.mean(phi_mat, axis=0)
        f_std = np.std(phi_mat, axis=0)
        f_std_safe = np.where(f_std < 1e-6, 1.0, f_std)
        phi_norm = (phi_mat - f_mean[None, :]) / f_std_safe[None, :]
        psi_mat = _expand_contextual_design(phi_norm, chosen_feat_names)
        n_snaps = psi_mat.shape[0]

        j_mins = np.full(n_snaps, np.nan, dtype=float)
        for idx, snap in enumerate(snapshots):
            passing_js = [
                float(out["objective_score"])
                for out in snap.family_outcomes.values()
                if out.get("gate_passed") and out.get("objective_score") is not None
            ]
            if passing_js:
                j_mins[idx] = min(passing_js)

        pass_weights, adv_weights, cost_weights, pass_priors, util_cost_priors = _fit_heads_on_design(
            snapshots,
            psi_mat,
            j_mins,
            l2_reg=l2_reg,
            cost_penalty_alpha=cost_penalty_alpha,
            policy_objective_mode=policy_objective_mode,
        )

        train_static_order = tuple(
            sorted(
                POLICY_OPERATOR_FAMILIES,
                key=lambda f: (-util_cost_priors[f], STATIC_HEURISTIC_FAMILY_ORDER.index(f)),
            )
        )
        head_fit_cpu_ms = (time.process_time() - t_fit0) * 1000.0

        cal_beta = 0.75
        cal_margin = 0.03
        cal_stop_enabled = True
        cv_summary: dict[str, Any] = {}
        resolved_cost_head = (
            COST_HEAD_QUASI_POISSON_INC
            if policy_objective_mode == "cost_normalized_roi"
            else COST_HEAD_LEGACY_LOG1P
        )
        if policy_objective_mode == "cost_normalized_roi":
            cal_beta, cal_margin, cal_stop_enabled, cv_summary = _calibrate_u1_roi_hyperparameters(
                snapshots,
                phi_mat,
                j_mins,
                feature_names=chosen_feat_names,
                l2_reg=l2_reg,
                cost_penalty_alpha=cost_penalty_alpha,
                cost_eps=0.5,
                train_worlds=train_worlds,
                cv_engine_kwargs=cv_engine_kwargs,
                cv_quality_max_drop=cv_quality_max_drop,
            )

        policy = cls(
            operator_families=POLICY_OPERATOR_FAMILIES,
            feature_names=chosen_feat_names,
            feature_mean=[float(v) for v in f_mean],
            feature_std=[float(v) for v in f_std_safe],
            pass_weights=pass_weights,
            advantage_weights=adv_weights,
            cost_weights=cost_weights,
            empirical_pass_prior=pass_priors,
            empirical_utility_over_cost_prior=util_cost_priors,
            train_only_static_order=train_static_order,
            cost_penalty_alpha=float(cost_penalty_alpha),
            policy_objective_mode=policy_objective_mode,
            cost_head_mode=resolved_cost_head,
            cost_exponent_beta=float(cal_beta),
            selective_stop_margin=float(cal_margin),
            selective_stop_enabled_default=bool(cal_stop_enabled),
            cost_eps=0.5,
            inner_cv_summary=cv_summary,
            fit_cpu_ms=round(float(head_fit_cpu_ms), 4),
            train_snapshot_count=n_snaps,
            training_seed_tag=training_seed_tag,
        )
        policy.weights_sha256 = policy.compute_weights_sha256()
        return policy

    def predict_family_components(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> dict[str, dict[str, float]]:
        """Predict `(p_pass, delta_u, expected_v, priority)` per operator family using `self.feature_names`."""
        phi = extract_policy_state_features(
            theory,
            obs,
            diagnosis,
            blanket,
            feature_names=self.feature_names,
        )
        mean_arr = np.asarray(self.feature_mean, dtype=float)
        std_arr = np.asarray(self.feature_std, dtype=float)
        if phi.shape[0] != mean_arr.shape[0]:
            phi = phi[: mean_arr.shape[0]]
        phi_norm = (phi - mean_arr) / np.where(std_arr < 1e-6, 1.0, std_arr)
        psi = _expand_contextual_design(phi_norm, self.feature_names)

        comps: dict[str, dict[str, float]] = {}
        for fam in self.operator_families:
            wp = np.asarray(self.pass_weights[fam], dtype=float)
            wa = np.asarray(self.advantage_weights[fam], dtype=float)
            p_hat = float(_sigmoid(np.asarray(float(np.dot(wp, psi)))).item())
            r_hat = float(np.clip(float(np.dot(wa, psi)), 0.05, 1.50))
            if fam in self.cost_weights and len(self.cost_weights[fam]) == len(psi):
                wc = np.asarray(self.cost_weights[fam], dtype=float)
                expected_v, raw_cost_signal = _predict_expected_v_from_weights(
                    wc,
                    psi,
                    cost_head_mode=self.cost_head_mode,
                )
            else:
                expected_v, raw_cost_signal = 0.0, 0.0

            if self.policy_objective_mode == "cost_normalized_roi":
                prio = (p_hat * r_hat) / ((expected_v + float(self.cost_eps)) ** float(self.cost_exponent_beta))
                c_log_hat = math.log1p(expected_v)
            else:
                c_log_hat = raw_cost_signal
                prio = (p_hat * r_hat) / (1.0 + float(self.cost_penalty_alpha) * c_log_hat)

            comps[fam] = {
                "p_pass": p_hat,
                "delta_u": r_hat,
                "c_log_hat": c_log_hat,
                "expected_v": expected_v,
                "priority": prio,
            }
        return comps

    def score_families(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> dict[str, float]:
        comps = self.predict_family_components(theory, obs, diagnosis, blanket)
        return {fam: vals["priority"] for fam, vals in comps.items()}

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
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "policy_objective_mode": self.policy_objective_mode,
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
        if self.policy_objective_mode == "cost_normalized_roi":
            payload.update(
                {
                    "cost_head_mode": self.cost_head_mode,
                    "cost_exponent_beta": float(self.cost_exponent_beta),
                    "selective_stop_margin": float(self.selective_stop_margin),
                    "selective_stop_enabled_default": bool(self.selective_stop_enabled_default),
                    "cost_eps": float(self.cost_eps),
                    "fit_cpu_ms": float(self.fit_cpu_ms),
                    "inner_cv_summary": deepcopy(self.inner_cv_summary),
                }
            )
        return payload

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
        schema_ver = str(data.get("schema_version", LEGACY_POLICY_SCHEMA_V2))
        obj_mode = str(
            data.get(
                "policy_objective_mode",
                "cost_normalized_roi" if schema_ver == U1_POLICY_SCHEMA_V3 else "legacy_log_cost",
            )
        )
        default_cost_head = (
            COST_HEAD_QUASI_POISSON_INC
            if obj_mode == "cost_normalized_roi"
            else COST_HEAD_LEGACY_LOG1P
        )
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
            policy_objective_mode=obj_mode,
            cost_head_mode=str(data.get("cost_head_mode", default_cost_head)),
            cost_exponent_beta=float(data.get("cost_exponent_beta", 0.75)),
            selective_stop_margin=float(data.get("selective_stop_margin", 0.03)),
            selective_stop_enabled_default=bool(data.get("selective_stop_enabled_default", True)),
            cost_eps=float(data.get("cost_eps", 0.5)),
            inner_cv_summary=deepcopy(data.get("inner_cv_summary") or {}),
            fit_cpu_ms=float(data.get("fit_cpu_ms", 0.0)),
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
      - `mode="learned"`: contextual ranking via `LearnedRevisionPolicy` (with optional 0-LLM
        `selective_stop_loss` gate auto-enabled for `policy_objective_mode="cost_normalized_roi"`)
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
        early_accept_new_loss: float | None = None,
        selective_stop_loss: bool | None = None,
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

        auto_stop_loss = (
            mode == "learned"
            and learned_policy is not None
            and learned_policy.policy_objective_mode == "cost_normalized_roi"
            and bool(getattr(learned_policy, "selective_stop_enabled_default", True))
        )
        resolved_stop_loss = bool(auto_stop_loss if selective_stop_loss is None else selective_stop_loss)
        resolved_early_loss = (
            float(early_accept_new_loss)
            if early_accept_new_loss is not None
            else (0.85 if resolved_stop_loss else 0.65)
        )

        resolved_budget = int(top_k_families) if top_k_families is not None else int(guided_family_budget)
        self.engine = base_engine
        self.mode = mode
        self.learned_policy = learned_policy
        self.guided_family_budget = max(1, resolved_budget)
        self.top_k_families = self.guided_family_budget  # legacy attribute alias
        self.early_accept_new_loss = resolved_early_loss
        self.selective_stop_loss = resolved_stop_loss
        self.max_candidate_evals_per_step = max(2, int(max_candidate_evals_per_step))
        self.random_seed = int(random_seed)
        self._rng = np.random.default_rng(self.random_seed)
        self.static_family_order = (
            tuple(static_family_order)
            if static_family_order is not None
            else (
                learned_policy.train_only_static_order
                if learned_policy is not None
                else STATIC_HEURISTIC_FAMILY_ORDER
            )
        )
        setattr(self.engine, "_m12_policy_wrapper_ref", self)
        if mode == "learned" and learned_policy is not None:
            setattr(self.engine, "_m12_policy_objective_mode", learned_policy.policy_objective_mode)
            setattr(self.engine, "_m12_selective_stop_loss", self.selective_stop_loss)

        self._step_counter: int = 0
        self.policy_cpu_ms_total: float = 0.0
        self.fit_eval_cpu_ms_total: float = 0.0
        self.telemetry_log: list[dict[str, Any]] = []
        self._install_hooks()

    def export_replay_config(
        self,
        *,
        verifier_version: str = DEFAULT_VERIFIER_VERSION,
        extra_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Export complete `m12_replay_config_v4` binding unrounded policy weights & wrapper params (`G4`)."""
        pol = self.learned_policy
        pol_obj = (
            str(pol.policy_objective_mode)
            if (self.mode == "learned" and pol is not None)
            else "none"
        )
        pg_cfg = {
            "mode": self.mode,
            "guided_family_budget": int(self.guided_family_budget),
            "early_accept_new_loss": float(self.early_accept_new_loss),
            "max_candidate_evals_per_step": int(self.max_candidate_evals_per_step),
            "selective_stop_loss": bool(self.selective_stop_loss),
            "random_seed": int(self.random_seed),
            "static_family_order": list(self.static_family_order),
            "cost_exponent_beta": float(pol.cost_exponent_beta) if pol is not None else None,
            "selective_stop_margin": float(pol.selective_stop_margin) if pol is not None else None,
            "cost_eps": float(pol.cost_eps) if pol is not None else None,
            "cost_penalty_alpha": float(pol.cost_penalty_alpha) if pol is not None else None,
            "policy_weights_payload": pol.export_exact_weights_payload() if pol is not None else None,
        }
        # Avoid recursion when `extract_engine_replay_config` inspects `self.engine`
        prev_ref = getattr(self.engine, "_m12_policy_wrapper_ref", None)
        try:
            delattr(self.engine, "_m12_policy_wrapper_ref")
        except AttributeError:
            pass
        try:
            base_cfg = extract_engine_replay_config(
                self.engine,
                verifier_version=verifier_version,
                extra_config=extra_config,
            )
        finally:
            if prev_ref is not None:
                setattr(self.engine, "_m12_policy_wrapper_ref", prev_ref)

        from .m12_replay_kernel import REPLAY_CONFIG_SCHEMA_VERSION_V4, normalize_replay_execution_config

        merged_raw = {
            **base_cfg,
            "config_schema_version": REPLAY_CONFIG_SCHEMA_VERSION_V4,
            "policy_objective_mode": pol_obj,
            "policy_guided_enabled": True,
            "policy_guided_config": pg_cfg,
        }
        return normalize_replay_execution_config(merged_raw, default_verifier_version=verifier_version)

    def export_decision_context(self, theory: GlobalTheoryState | None = None) -> dict[str, Any]:
        """Export dynamic step counter, stateful RNG state, and active query balances (`G4`)."""
        base_ctx: dict[str, Any] = {}
        if hasattr(self.engine, "export_decision_context"):
            try:
                raw_b = (
                    self.engine.export_decision_context(theory)
                    if theory is not None
                    else self.engine.export_decision_context(GlobalTheoryState())
                )
                if isinstance(raw_b, dict):
                    base_ctx = raw_b
            except TypeError:
                raw_b = self.engine.export_decision_context()  # type: ignore[call-arg]
                if isinstance(raw_b, dict):
                    base_ctx = raw_b

        from .m12_replay_kernel import _ledger_usage_counts, normalize_dynamic_decision_context

        l_att, l_rows = _ledger_usage_counts(theory)
        q_used = max(int(getattr(self.engine, "active_queries_used", 0)), int(base_ctx.get("active_queries_used", 0)), l_att)
        r_used = max(
            int(getattr(self.engine, "active_query_rows_used", 0)),
            int(base_ctx.get("active_query_rows_used", 0)),
            l_rows,
        )
        eng_step = int(
            base_ctx.get("engine_step_counter", getattr(self.engine, "engine_step_counter", 0))
        )
        th_concept_dig = (
            str(theory.active_concept_index_digest())
            if (theory is not None and hasattr(theory, "active_concept_index_digest"))
            else ""
        )
        concept_dig = str(base_ctx.get("active_concept_index_digest", th_concept_dig) or th_concept_dig)
        return normalize_dynamic_decision_context(
            {
                "active_queries_used": q_used,
                "active_query_rows_used": r_used,
                "engine_step_counter": eng_step,
                "engine_rng_state": base_ctx.get(
                    "active_query_rng_state",
                    base_ctx.get("engine_rng_state", base_ctx.get("rng_state")),
                ),
                "policy_guided_active": True,
                "policy_step_counter": int(self._step_counter),
                "policy_rng_state": _serialize_rng_state_json(self._rng),
                "active_concept_index_digest": concept_dig,
            }
        )

    def restore_decision_context(self, post_context: dict[str, Any]) -> None:
        """Atomically restore `PolicyGuidedRevisionEngine` dynamic step counter & RNG state (`G4`)."""
        self._step_counter = int(post_context.get("policy_step_counter", 0))
        restored_rng = _deserialize_rng_state_json(post_context.get("policy_rng_state"))
        if restored_rng is not None:
            self._rng.bit_generator.state = restored_rng

    def budget_contract_summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "guided_family_budget": self.guided_family_budget,
            "early_accept_new_loss": self.early_accept_new_loss,
            "selective_stop_loss": self.selective_stop_loss,
            "fail_safe_fallback_enabled": True,
            "max_candidate_evals_per_step": self.max_candidate_evals_per_step,
            "budget_semantics": (
                f"guided_family_budget={self.guided_family_budget} non-empty operator families with "
                f"identical fail-safe fallback on gate failure and hard cap max_candidate_evals_per_step="
                f"{self.max_candidate_evals_per_step}"
            ),
        }

    def _rank_and_components_for_step(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> tuple[list[str], dict[str, dict[str, float]]]:
        t_p0 = time.process_time()
        try:
            if self.mode == "learned":
                assert self.learned_policy is not None
                comps = self.learned_policy.predict_family_components(theory, obs, diagnosis, blanket)
                ranked = sorted(
                    self.learned_policy.operator_families,
                    key=lambda fam: (-comps[fam]["priority"], self.learned_policy.operator_families.index(fam)),
                )
                return ranked, comps
            if self.mode == "static_train_prior":
                return list(self.static_family_order), {}
            if self.mode == "static_heuristic":
                return list(STATIC_HEURISTIC_FAMILY_ORDER), {}
            perm = list(POLICY_OPERATOR_FAMILIES)
            self._rng.shuffle(perm)
            return perm, {}
        finally:
            self.policy_cpu_ms_total += (time.process_time() - t_p0) * 1000.0

    def _rank_for_step(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> list[str]:
        ranked, _ = self._rank_and_components_for_step(theory, obs, diagnosis, blanket)
        return ranked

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
            eligible_fams = eligible_revision_families(self.engine, theory, obs, diagnosis, initial_rmse)
            eligible_set = set(eligible_fams)
            u24_guard_active = (
                getattr(self.engine, "epistemic_scoring_mode", "") == UNIFIED_NLL_MDL_MODE
                or bool(getattr(self.engine, "retrospective_relifting_enabled", False))
                or bool(getattr(self.engine, "concept_evolution_enabled", False))
            )

            proposals.extend(self.engine._propose_reuse_or_nochange(theory, obs, diagnosis, initial_rmse))
            if not self.selective_stop_loss and "Collapse" in eligible_set:
                proposals.extend(self.engine._propose_collapse(theory, obs, initial_rmse))

            # Match `DialecticalRevisionEngine._collect_all_proposals` via shared `eligible_revision_families` (`U24-G8`)
            if initial_rmse <= obs.tolerance and diagnosis.explanation_path:
                if self.selective_stop_loss and "Collapse" in eligible_set:
                    proposals.extend(self.engine._propose_collapse(theory, obs, initial_rmse))
                if self.engine.arm in {"WormholeDAG", "FullHegel"} and len(obs.x_rows) <= len(obs.feature_names) + 2:
                    sym_only = (
                        self.engine.arm == "FullHegel"
                        and getattr(self.engine, "epistemic_scoring_mode", "legacy_mdl") == "legacy_mdl"
                    )
                    proposals.extend(
                        self.engine._propose_unify(
                            theory,
                            obs,
                            initial_rmse,
                            symbolic_only=sym_only,
                        )
                    )
                elif (
                    getattr(self.engine, "concept_evolution_enabled", False)
                    and getattr(self.engine, "retrospective_relifting_enabled", False)
                    and ("Unify" in eligible_set or "Generalize" in eligible_set)
                ):
                    proposals.extend(self.engine._propose_concept_lift(theory, obs, initial_rmse, from_unify=True))
                    proposals.extend(
                        self.engine._propose_retrospective_relifting(theory, obs, pre_blanket, proposals, initial_rmse)
                    )
                self.fit_eval_cpu_ms_total += (time.process_time() - t_f0) * 1000.0
                return proposals

            if diagnosis.conflict_kind == "noise_only" and diagnosis.explanation_path:
                self.fit_eval_cpu_ms_total += (time.process_time() - t_f0) * 1000.0
                return proposals
            self.fit_eval_cpu_ms_total += (time.process_time() - t_f0) * 1000.0

            online_u1_features = [
                float(v)
                for v in extract_policy_state_features(
                    theory,
                    obs,
                    diagnosis,
                    pre_blanket,
                    feature_names=U1_POLICY_FEATURE_NAMES,
                )
            ]
            raw_ranked_families, fam_components = self._rank_and_components_for_step(
                theory,
                obs,
                diagnosis,
                pre_blanket,
            )
            ranked_families = [f for f in raw_ranked_families if f in eligible_set]
            non_empty_evaluated = 0
            step_cand_evals = 0
            any_gate_passed = False
            best_overall_passed: CandidateProposal | None = None
            visited_families: list[str] = []
            fallback_triggered = False
            hard_eval_cap_hit = False
            selective_stop_triggered = False
            had_prior_domain_nodes = len(theory.active_nodes(obs.domain)) >= 1

            for fam_idx, fam in enumerate(ranked_families):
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
                    pre_blanket=pre_blanket,
                )
                self.fit_eval_cpu_ms_total += (time.process_time() - t_gen0) * 1000.0
                if not fam_props:
                    continue

                visited_families.append(fam)
                non_empty_evaluated += 1
                fam_best_passed: CandidateProposal | None = None
                pending_aq_id = f"{obs.evidence_id}_active_query"
                has_pending_aq = pending_aq_id in theory.obligations
                aq_used_now = (
                    self.engine.effective_active_queries_used(theory)
                    if hasattr(self.engine, "effective_active_queries_used")
                    else int(getattr(self.engine, "active_queries_used", 0))
                )
                can_check_underdetermination = (
                    not has_pending_aq
                    and getattr(self.engine, "active_disambiguation_mode", "score_tie") == "predictive_underdetermination"
                    and getattr(self.engine, "active_query_oracle", None) is not None
                    and int(getattr(self.engine, "max_active_queries", 0)) > aq_used_now
                    and not had_prior_domain_nodes
                )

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
                    really_passed = bool(ev_p.gate_passed) and (
                        not has_pending_aq
                        or pending_aq_id not in ev_p.verification_results
                        or ev_p.verification_results[pending_aq_id].is_currently_validated
                    )
                    if really_passed:
                        any_gate_passed = True
                        if fam_best_passed is None or ev_p.objective_score < fam_best_passed.objective_score:
                            fam_best_passed = ev_p
                        if best_overall_passed is None or ev_p.objective_score < best_overall_passed.objective_score:
                            best_overall_passed = ev_p
                        eff_new_loss = float(ev_p.new_loss) + float(getattr(ev_p, "overfit_penalty", 0.0))
                        # In `predictive_underdetermination` on initial domain discovery, keep alternative
                        # collinear linear coordinates inside `LocalRefit` so active falsification can compare them.
                        if can_check_underdetermination and fam == "LocalRefit" and len(fam_props) <= 3:
                            continue
                        if self.selective_stop_loss:
                            if (
                                eff_new_loss <= self.early_accept_new_loss
                                and ev_p.history_loss <= self.early_accept_new_loss
                            ):
                                break
                        elif (
                            eff_new_loss <= self.early_accept_new_loss
                            and non_empty_evaluated <= self.guided_family_budget
                        ):
                            break

                best_eff_loss = (
                    float(best_overall_passed.new_loss) + float(getattr(best_overall_passed, "overfit_penalty", 0.0))
                    if best_overall_passed is not None
                    else float("inf")
                )
                fam_eff_loss = (
                    float(fam_best_passed.new_loss) + float(getattr(fam_best_passed, "overfit_penalty", 0.0))
                    if fam_best_passed is not None
                    else float("inf")
                )
                struct_comp_pending = u24_guard_active and has_structural_competition_signal(
                    self.engine,
                    theory,
                    obs,
                    diagnosis,
                    blanket=pre_blanket,
                    evaluated_proposals=proposals,
                    visited_families=visited_families,
                )
                allow_cross_family_stop = (
                    not struct_comp_pending
                    and not (
                        can_check_underdetermination
                        and len(proposals) < 2
                        and non_empty_evaluated < min(2, self.guided_family_budget)
                    )
                )

                if self.selective_stop_loss:
                    if (
                        allow_cross_family_stop
                        and best_overall_passed is not None
                        and best_eff_loss <= self.early_accept_new_loss
                        and best_overall_passed.history_loss <= self.early_accept_new_loss
                        and non_empty_evaluated <= self.guided_family_budget
                    ):
                        remaining = ranked_families[fam_idx + 1 :]
                        if not remaining or not fam_components or self.learned_policy is None:
                            selective_stop_triggered = True
                            break
                        next_fam = remaining[0]
                        comp_next = fam_components.get(next_fam)
                        if comp_next is None:
                            selective_stop_triggered = True
                            break
                        pre_mdl = (
                            theory.effective_graph_mdl_bits()
                            if getattr(self.engine, "epistemic_scoring_mode", "legacy_mdl") == "corroboration_aware"
                            and hasattr(theory, "effective_graph_mdl_bits")
                            else theory.total_mdl_bits()
                        )
                        cand_eff_mdl = float(getattr(best_overall_passed, "effective_mdl_bits", best_overall_passed.mdl_bits))
                        post_mdl = cand_eff_mdl if math.isfinite(cand_eff_mdl) else float(best_overall_passed.mdl_bits)
                        mdl_excess_j = float(self.engine.lambda_mdl) * max(0.0, post_mdl - pre_mdl)
                        added_nodes_existing_dom = had_prior_domain_nodes and (
                            len(best_overall_passed.candidate_theory.nodes) > len(theory.nodes)
                        )
                        fit_curr = max(0.20, 1.0 - 0.25 * min(1.0, best_eff_loss))
                        u_curr = fit_curr * math.exp(-3.2 * mdl_excess_j)
                        if added_nodes_existing_dom:
                            u_curr *= 0.30
                        marginal_roi_next = max(0.0, comp_next["p_pass"] * comp_next["delta_u"] - u_curr) / (
                            comp_next["expected_v"] + float(self.learned_policy.cost_eps)
                        )
                        if marginal_roi_next <= float(self.learned_policy.selective_stop_margin):
                            selective_stop_triggered = True
                            break
                elif (
                    allow_cross_family_stop
                    and fam_best_passed is not None
                    and fam_eff_loss <= self.early_accept_new_loss
                    and non_empty_evaluated <= self.guided_family_budget
                ):
                    break

                if non_empty_evaluated >= self.guided_family_budget and not struct_comp_pending:
                    if any_gate_passed:
                        break
                    fallback_triggered = True

            ext_raw = self.engine._propose_from_external_hook(theory, obs, diagnosis, pre_blanket, initial_rmse)
            if u24_guard_active:
                if (
                    getattr(self.engine, "concept_evolution_enabled", False)
                    and getattr(self.engine, "retrospective_relifting_enabled", False)
                    and ext_raw
                    and hasattr(self.engine, "_propose_retrospective_relifting")
                ):
                    ext_raw = [
                        *ext_raw,
                        *self.engine._propose_retrospective_relifting(theory, obs, pre_blanket, ext_raw, initial_rmse),
                    ]
                for ext_p in ext_raw:
                    if step_cand_evals >= self.max_candidate_evals_per_step:
                        hard_eval_cap_hit = True
                        break
                    t_ev_ext = time.process_time()
                    ev_ext = orig_eval(theory, obs, ext_p, diagnosis=diagnosis)
                    self.fit_eval_cpu_ms_total += (time.process_time() - t_ev_ext) * 1000.0
                    step_cand_evals += 1
                    memo_evaluated[id(ev_ext)] = ev_ext
                    proposals.append(ev_ext)
            else:
                proposals.extend(ext_raw)

            unvisited_struct = (
                sorted(({"Generalize", "Unify"} & eligible_set) - set(visited_families))
                if (u24_guard_active and hard_eval_cap_hit)
                else []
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
                    "selective_stop_loss": self.selective_stop_loss,
                    "selective_stop_triggered": selective_stop_triggered,
                    "fallback_triggered": fallback_triggered,
                    "hard_eval_cap_hit": hard_eval_cap_hit,
                    "unvisited_structural_families": unvisited_struct,
                    "decision_state_features_u1": online_u1_features,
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
            inspect_eng = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=oracle)
            _, post_view_th, obs_bound, init_obl, diag, blanket = _prepare_post_intake_decision_view(
                inspect_eng,
                th_offline,
                obs,
            )
            init_rmse = init_obl.residual_rmse if init_obl.execution_status == "VALID_IN_SCOPE" else float("inf")

            if init_rmse <= obs_bound.tolerance and diag.explanation_path:
                target_action = "Reuse"
            elif diag.conflict_kind == "noise_only" and diag.explanation_path:
                target_action = "NoChange"
            else:
                # Strictly public top-1 ranking on unified post-intake `DecisionView` — ZERO peeking!
                ranked = [f for f in policy.rank_families(post_view_th, obs_bound, diag, blanket) if f != "LocalExpr"]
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
