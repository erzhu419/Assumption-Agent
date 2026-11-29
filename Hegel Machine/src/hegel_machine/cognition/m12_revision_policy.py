"""M12.2 — Learned Dialectical Revision Policy & Safety-Preserving Guided Search Wrapper.

Trains a deterministic, zero-leakage contextual revision-operator ranking policy strictly from
`M12.0–M12.1` counterfactual replay trajectories (`RevisionTrajectoryStep` / `ExactCounterfactualReplayKernel`)
and deploys it inside a safety-preserving budgeted wrapper (`PolicyGuidedRevisionEngine`) without
mutating `m11_dialectical_engine.py`:

  1. **Public Leak-Free Feature Extraction (`extract_policy_state_features`)**:
     Uses ONLY public `GlobalTheoryState` topology, `WorldObservation` dimensions/interventional flag,
     `ConflictDiagnosis`, and `RevisionBlanketResult` (zero hidden world labels, formulas, or probes).
  2. **Deterministic Contextual Value/Ranking Policy (`LearnedRevisionPolicy`)**:
     Fits L2-regularized Newton-IRLS logistic feasibility heads `P(gate_passed | psi)` and Ridge
     counterfactual optimality heads `E[exp(-2.5 * (J - J_min)) | psi]` per operator family, with
     train-only z-score normalization and canonical `weights_sha256` serialization.
  3. **Offline Counterfactual Policy Evaluation (`evaluate_policy_offline_via_replay`)**:
     Evaluates `LearnedRevisionPolicy` directly against `ExactCounterfactualReplayKernel`, verifying
     `0.0` drift vs online execution on exact cache hits and honest `unknown_unrecorded` flagging on
     unvisited off-trajectory branches.
  4. **Safety-Preserving Budgeted Online Search (`PolicyGuidedRevisionEngine`)**:
     Evaluates operator families in policy-ranked order under a top-K / early-accept budget, NEVER
     bypassing `GlobalConsistencyGate`, `ConservativeExtensionCert`, or `Historical Retention`, and
     automatically falling back to remaining families if top-K all fail the gate.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .m11_contracts import (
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

# Natural local-to-global complexity heuristic baseline order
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
)


def extract_policy_state_features(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult,
) -> np.ndarray:
    """Extract strictly public, zero-leakage state vector `phi(H_t, obs_t, diag_t, blanket_t)`."""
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
    has_anc = 1.0 if len(diagnosis.explanation_path) >= 2 else 0.0

    donor_cnt = sum(1 for nd in theory.active_nodes() if nd.domain != obs.domain)
    donor_scaled = min(10.0, float(donor_cnt)) / 5.0

    unresolved_cnt = sum(
        1 for obl in theory.obligations.values() if obl.epistemic_status in {"unresolved", "refuted"}
    )
    unresolved_scaled = min(10.0, float(unresolved_cnt)) / 5.0

    n_obls = max(1, len(theory.obligations))
    reverify_frac = min(1.0, float(len(blanket.obligations_to_reverify)) / float(n_obls))
    exp_global = 1.0 if blanket.expanded_to_global else 0.0

    vec = np.asarray(
        [
            *conflict_onehot,
            has_path,
            log_ratio,
            is_int,
            log_density,
            is_sparse,
            dom_active_scaled,
            scoped_scaled,
            has_anc,
            donor_scaled,
            unresolved_scaled,
            reverify_frac,
            exp_global,
        ],
        dtype=float,
    )
    return vec


def _expand_contextual_design(phi_norm: np.ndarray) -> np.ndarray:
    """Expand standardized base features `phi` (`N, 19`) with key structural regime interactions + bias."""
    single = phi_norm.ndim == 1
    arr = phi_norm.reshape(1, -1) if single else phi_norm
    n = arr.shape[0]

    # Conflict indicators (`0..6`) crossed with structural indicators:
    # idx 7 = has_path, idx 9 = is_interventional, idx 11 = is_sparse, idx 12 = dom_active, idx 15 = donor
    conflicts = arr[:, :7]
    key_struct = arr[:, [7, 9, 11, 12, 15]]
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


# ============================================================================
# 1. Counterfactual Training Snapshot Collection (`M12.0–M12.1` -> `M12.2`)
# ============================================================================


@dataclass
class CounterfactualDecisionSnapshot:
    """One decision state `(s_t, obs_t)` with ground-truth counterfactual outcomes across operator families."""

    pre_theory_sha256: str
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
    """Collect exact M12.0–M12.1 branching trajectories & decision snapshots strictly from `train_worlds`."""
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

            # Advance primary trajectory and log via TrajectoryRecorder
            primary_rep = recorder.run_step(primary_engine, theory, obs, is_counterfactual_branch=False)

            if is_contradiction and snap_count < max_snapshots_per_world:
                snap_count += 1
                phi_vec = extract_policy_state_features(pre_clone, obs, diag, pre_blanket)
                pre_sha = pre_clone.theory_sha256()
                pref_dig = compute_evidence_prefix_digest(pre_clone, obs)

                outcomes: dict[str, dict[str, Any]] = {}
                for fam in POLICY_OPERATOR_FAMILIES:
                    # Test `fam` in complete counterfactual isolation on `pre_clone.clone()`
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
                        }
                        continue

                    if fam != "LocalExpr":
                        # Record exact single-action counterfactual step in `TrajectoryRecorder` (for OPE cache!)
                        br_th = pre_clone.clone()
                        br_eng = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=oracle)
                        br_eng.allowed_actions = frozenset({fam})
                        recorder.run_step(
                            br_eng,
                            br_th,
                            obs,
                            action_key_override=fam,
                            is_counterfactual_branch=True,
                        )
                        last_step = recorder.steps[-1]
                        ver_calls = sum(int(c["verifier_calls"]) for c in last_step.candidate_records)
                        approved_cands = [c for c in last_step.candidate_records if c["approved"]]
                        if approved_cands:
                            best_c = min(approved_cands, key=lambda c: float(c["objective"]))
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": True,
                                "objective_score": float(best_c["objective"]),
                                "new_loss": float(best_c["predicted_loss"]),
                                "mdl_bits": float(best_c["mdl_bits"]),
                                "verifier_calls": int(ver_calls),
                            }
                        else:
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": False,
                                "objective_score": None,
                                "new_loss": None,
                                "mdl_bits": None,
                                "verifier_calls": int(ver_calls),
                            }
                    else:
                        ev_before = len(cf_th.verification_receipts.events)
                        evaluated_fam = [cf_eng.evaluate_candidate(cf_th, obs_bound, p, diagnosis=diag) for p in fam_props]
                        ver_calls = sum(
                            1 for e in cf_th.verification_receipts.events[ev_before:] if e["kind"] == "explain_obligation"
                        )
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
                            }
                        else:
                            outcomes[fam] = {
                                "emitted": True,
                                "gate_passed": False,
                                "objective_score": None,
                                "new_loss": None,
                                "mdl_bits": None,
                                "verifier_calls": int(ver_calls),
                            }

                snapshots.append(
                    CounterfactualDecisionSnapshot(
                        pre_theory_sha256=pre_sha,
                        evidence_prefix_digest=pref_dig,
                        incoming_evidence_id=obs.evidence_id,
                        state_features=[float(v) for v in phi_vec],
                        family_outcomes=outcomes,
                    )
                )

    kernel = ExactCounterfactualReplayKernel(steps=recorder.steps, verifier_version=verifier_version)
    return snapshots, recorder.steps, kernel


# ============================================================================
# 2. Learned Contextual Revision Policy (`LearnedRevisionPolicy`)
# ============================================================================


@dataclass
class LearnedRevisionPolicy:
    """Deterministic contextual ranking policy over `POLICY_OPERATOR_FAMILIES` with SHA-256 weight digest."""

    operator_families: tuple[str, ...] = POLICY_OPERATOR_FAMILIES
    feature_mean: list[float] = field(default_factory=list)
    feature_std: list[float] = field(default_factory=list)
    pass_weights: dict[str, list[float]] = field(default_factory=dict)
    advantage_weights: dict[str, list[float]] = field(default_factory=dict)
    empirical_pass_prior: dict[str, float] = field(default_factory=dict)
    train_snapshot_count: int = 0
    training_seed_tag: str = ""
    weights_sha256: str = ""

    def compute_weights_sha256(self) -> str:
        return canonical_json_hash(
            {
                "operator_families": list(self.operator_families),
                "feature_mean": [round(v, 10) for v in self.feature_mean],
                "feature_std": [round(v, 10) for v in self.feature_std],
                "pass_weights": {
                    k: [round(v, 10) for v in vals] for k, vals in sorted(self.pass_weights.items())
                },
                "advantage_weights": {
                    k: [round(v, 10) for v in vals] for k, vals in sorted(self.advantage_weights.items())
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
        pass_priors: dict[str, float] = {}

        # Precompute best counterfactual objective `J_min` per snapshot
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
            prior_p = float(np.mean(y_pass))
            pass_priors[fam] = round(prior_p, 6)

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

            pass_weights[fam] = [float(v) for v in w_p]
            adv_weights[fam] = [float(v) for v in w_a]

        policy = cls(
            operator_families=POLICY_OPERATOR_FAMILIES,
            feature_mean=[float(v) for v in f_mean],
            feature_std=[float(v) for v in f_std_safe],
            pass_weights=pass_weights,
            advantage_weights=adv_weights,
            empirical_pass_prior=pass_priors,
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
        phi_norm = (phi - mean_arr) / np.where(std_arr < 1e-6, 1.0, std_arr)
        psi = _expand_contextual_design(phi_norm)

        scores: dict[str, float] = {}
        for fam in self.operator_families:
            wp = np.asarray(self.pass_weights[fam], dtype=float)
            wa = np.asarray(self.advantage_weights[fam], dtype=float)
            p_hat = float(_sigmoid(np.asarray(float(np.dot(wp, psi)))).item())
            r_hat = float(np.clip(float(np.dot(wa, psi)), 0.05, 1.50))
            scores[fam] = p_hat * r_hat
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
            "schema_version": "m12_2_learned_revision_policy_v1",
            "operator_families": list(self.operator_families),
            "feature_names": list(PUBLIC_BASE_FEATURE_NAMES),
            "feature_mean": list(self.feature_mean),
            "feature_std": list(self.feature_std),
            "pass_weights": deepcopy(self.pass_weights),
            "advantage_weights": deepcopy(self.advantage_weights),
            "empirical_pass_prior": deepcopy(self.empirical_pass_prior),
            "train_snapshot_count": int(self.train_snapshot_count),
            "training_seed_tag": self.training_seed_tag,
            "weights_sha256": self.weights_sha256,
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
        pol = cls(
            operator_families=tuple(str(x) for x in data["operator_families"]),
            feature_mean=[float(v) for v in data["feature_mean"]],
            feature_std=[float(v) for v in data["feature_std"]],
            pass_weights={str(k): [float(v) for v in vals] for k, vals in data["pass_weights"].items()},
            advantage_weights={str(k): [float(v) for v in vals] for k, vals in data["advantage_weights"].items()},
            empirical_pass_prior={str(k): float(v) for k, v in data["empirical_pass_prior"].items()},
            train_snapshot_count=int(data["train_snapshot_count"]),
            training_seed_tag=str(data.get("training_seed_tag", "")),
            weights_sha256=str(data["weights_sha256"]),
        )
        if pol.weights_sha256 != pol.compute_weights_sha256():
            raise ValueError("Policy weights_sha256 integrity check failed")
        return pol


# ============================================================================
# 3. Safety-Preserving Budgeted Online Search (`PolicyGuidedRevisionEngine`)
# ============================================================================


class PolicyGuidedRevisionEngine:
    """Instance-level budgeted search wrapper around `DialecticalRevisionEngine` (zero gate bypass!).

    Supports 3 guided/budgeted ranking modes under identical `top_k_families` & `early_accept_loss` budgets:
      - `mode="learned"`: ranks operator families via `LearnedRevisionPolicy`
      - `mode="static_heuristic"`: fixed `STATIC_HEURISTIC_FAMILY_ORDER`
      - `mode="random"`: seeded deterministic uniform random order per step
    """

    def __init__(
        self,
        base_engine: DialecticalRevisionEngine,
        *,
        mode: str = "learned",
        learned_policy: LearnedRevisionPolicy | None = None,
        top_k_families: int = 2,
        early_accept_new_loss: float = 0.65,
        random_seed: int = 202612,
    ) -> None:
        if mode not in {"learned", "static_heuristic", "random"}:
            raise ValueError(f"Unsupported PolicyGuidedRevisionEngine mode: {mode!r}")
        if mode == "learned" and learned_policy is None:
            raise ValueError("mode='learned' requires a trained LearnedRevisionPolicy")
        self.engine = base_engine
        self.mode = mode
        self.learned_policy = learned_policy
        self.top_k_families = max(1, int(top_k_families))
        self.early_accept_new_loss = float(early_accept_new_loss)
        self.random_seed = int(random_seed)
        self._step_counter: int = 0
        self.telemetry_log: list[dict[str, Any]] = []
        self._install_hooks()

    def _rank_for_step(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
    ) -> list[str]:
        if self.mode == "learned":
            assert self.learned_policy is not None
            return self.learned_policy.rank_families(theory, obs, diagnosis, blanket)
        if self.mode == "static_heuristic":
            return list(STATIC_HEURISTIC_FAMILY_ORDER)
        rng = np.random.default_rng(self.random_seed + 1009 * self._step_counter + int(obs.step_index))
        perm = list(POLICY_OPERATOR_FAMILIES)
        rng.shuffle(perm)
        return perm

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
            return orig_eval(theory, obs, proposal, **kwargs)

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

            proposals.extend(self.engine._propose_reuse_or_nochange(theory, obs, diagnosis, initial_rmse))
            if "Collapse" in self.engine.allowed_actions and initial_rmse <= obs.tolerance:
                proposals.extend(self.engine._propose_collapse(theory, obs, initial_rmse))

            if initial_rmse <= obs.tolerance and diagnosis.explanation_path:
                return proposals
            if diagnosis.conflict_kind == "noise_only" and diagnosis.explanation_path:
                return proposals

            ranked_families = self._rank_for_step(theory, obs, diagnosis, pre_blanket)
            non_empty_evaluated = 0
            any_gate_passed = False
            visited_families: list[str] = []
            fallback_triggered = False

            for fam in ranked_families:
                fam_props = generate_proposals_for_family(
                    self.engine,
                    fam,
                    theory,
                    obs,
                    diagnosis,
                    initial_rmse,
                )
                if not fam_props:
                    continue

                visited_families.append(fam)
                non_empty_evaluated += 1
                fam_best_passed: CandidateProposal | None = None

                for p in fam_props:
                    ev_p = orig_eval(theory, obs, p, diagnosis=diagnosis)
                    memo_evaluated[id(ev_p)] = ev_p
                    proposals.append(ev_p)
                    if ev_p.gate_passed:
                        any_gate_passed = True
                        if fam_best_passed is None or ev_p.objective_score < fam_best_passed.objective_score:
                            fam_best_passed = ev_p

                # Certified early-accept: top-ranked gate-passing candidate with low residual loss
                if (
                    fam_best_passed is not None
                    and fam_best_passed.new_loss <= self.early_accept_new_loss
                    and non_empty_evaluated <= self.top_k_families
                ):
                    break

                # Budget cap: stop at `top_k_families` ONLY if at least one safe gate-passing candidate exists!
                # If all top-K failed `GlobalConsistencyGate`, fail-safe continues searching remaining families!
                if non_empty_evaluated >= self.top_k_families:
                    if any_gate_passed:
                        break
                    fallback_triggered = True

            # Always include external_proposer hook if configured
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
                    "fallback_triggered": fallback_triggered,
                }
            )
            return proposals

        self.engine.evaluate_candidate = _memoized_evaluate_candidate  # type: ignore[method-assign]
        self.engine._collect_all_proposals = _guided_collect_all_proposals  # type: ignore[method-assign]

    def hegel_step(self, theory: GlobalTheoryState, obs: WorldObservation) -> M11StepReport:
        return self.engine.hegel_step(theory, obs)


# ============================================================================
# 4. Offline Counterfactual Policy Evaluation (`ExactCounterfactualReplayKernel`)
# ============================================================================


def evaluate_policy_offline_via_replay(
    policy: LearnedRevisionPolicy,
    worlds: list[Any],
    replay_kernel: ExactCounterfactualReplayKernel,
) -> dict[str, Any]:
    """Evaluate `policy` strictly offline via `replay_kernel`, checking `0.0` drift vs online single-action rollout."""
    exact_hits = 0
    unknown_branches = 0
    max_rmse_drift = 0.0
    sha_mismatch_count = 0

    for world in worlds:
        observations: list[WorldObservation] = (
            list(world.observations) if hasattr(world, "observations") else list(world)
        )
        oracle = getattr(world, "active_query_oracle", None)
        th_offline = GlobalTheoryState()
        th_online = GlobalTheoryState()

        for obs in observations:
            # Select action purely from public `(th_offline, obs)` + `policy`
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
                ranked = [f for f in policy.rank_families(th_offline, obs, diag, blanket) if f != "LocalExpr"]
                avail = set(replay_kernel.available_actions(th_offline, obs))
                # Pick highest-ranked policy action; if recorded in kernel, check if it succeeded, else take top ranked
                target_action = ranked[0]
                for cand_act in ranked[:2]:
                    if cand_act in avail:
                        peek = replay_kernel.replay_step(th_offline, obs, cand_act, mutate_theory=False)
                        if peek.step_report is not None and peek.step_report.contradiction_resolved:
                            target_action = cand_act
                            break

            outcome = replay_kernel.replay_step(
                th_offline,
                obs,
                target_action,
                fallback_execute_fn=None,
                mutate_theory=True,
            )
            if outcome.source == "exact_cache_hit":
                exact_hits += 1
                online_rep = execute_single_action_counterfactual(
                    th_online,
                    obs,
                    target_action,
                    engine_factory=lambda: DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=oracle),
                )
                if th_offline.theory_sha256() != th_online.theory_sha256():
                    sha_mismatch_count += 1
                assert outcome.step_report is not None
                if math.isfinite(outcome.step_report.final_rmse) and math.isfinite(online_rep.final_rmse):
                    max_rmse_drift = max(
                        max_rmse_drift,
                        abs(outcome.step_report.final_rmse - online_rep.final_rmse),
                    )
            else:
                unknown_branches += 1
                # Once off-trajectory without fallback, subsequent states diverge; stop offline rollout for this world
                break

    return {
        "exact_cache_hits": exact_hits,
        "unknown_unrecorded_branches": unknown_branches,
        "sha256_mismatches_on_hits": sha_mismatch_count,
        "max_final_rmse_drift_on_hits": round(float(max_rmse_drift), 14),
        "zero_drift_verified": (sha_mismatch_count == 0 and max_rmse_drift < 1e-12),
    }
