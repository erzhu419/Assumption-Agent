"""Living Dependency Tree Engine & Dynamic Revision Blanket for Hegel Machine U5 (`u5_tree_engine.py`).

Implements `U5_FROZEN_SPEC_v2` (`U5_Tree_WithPrior`, `U5_Tree_NoPrior`, and `RigidTopDown_Tree`):
  - Explicit living theory graph: `TheoryNode` (`parent_node_ids`, `child_node_ids`,
    `limiting_case_of`, `scope_guard`), `ConceptNode` (`dependent_domain_ids`,
    `limiting_case_of`), `WormholeEdge` (`source_domain -> target_domain` gauge morphisms),
    isolated `PriorHeritageRegistry`, and `DynamicRevisionBlanket`.
  - Uses 100% IDENTICAL `u5_coding_and_eb` prefix codec, exact Huber CDF bin likelihood,
    Laplace Empirical-Bayes `rho_C`, `u5_robust_fit`, decode-based quantized execution
    `theta_tilde`, `u5_shared_proposer`, and `U5ResourceLedger` as `AdaptiveFlatEngine`.
  - Genuine tree-level mechanisms under matched budgets:
    1. Execution-Closure Noninterference Audit (Prop 3) before/after every edit;
    2. Selective Blanket Retroactive Propagation to dependent wormhole-linked siblings;
    3. Limiting-Case Preservation via `limiting_case_of` genealogy pointers;
    4. Internal holdout / post-freeze scoped assessment (`R2-P1-03`, zero probe access);
    5. Strict separation of 4-shot utility vs certified closure (`n_target >= max(k_free + 2, 4)`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import Any

import numpy as np

from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation

from .u5_benchmark_worlds import U5PublicProbeInput
from .u5_adaptive_flat import (
    _MAX_FLAT_ARCHIVE_LEN,
    _retire_falsified_priors,
    assessment_evidence_ids,
    authorize_prior_candidate,
    branch_prior_key,
    budget_fallback,
    candidate_evals_available,
    closure_authorized,
    donor_has_authority,
    donor_provenance_ids,
    domain_wire_index,
    donor_relations_for_domain,
    observation_provenance_ids,
    predict_active_wire,
    prior_branch_can_predict,
    prior_branch_has_authority,
    prior_trial_candidate_eligible,
    record_zero_work_reuse,
    resolve_shared_residual,
    score_wire_candidate,
    wire_domain_prediction,
    check_regional_coherence_equivariant,
    compute_exact_model_bits,
    create_isolated_prior_registry,
    estimate_conditional_robust_source_prec_sqrt,
    evaluate_candidate_robust_train_error,
    precision_metadata,
    quantize_decoded_params,
    registry_retired_templates_for_domain,
    registry_revoke_relation,
    registry_revoked_relations,
    robust_residual_scale,
    run_eb_rho_selection,
    run_eb_candidate_precision,
)
from .u5_prior_quarantine import PriorHeritageRegistry, PriorInstanceKey
from .u5_manifest import (
    DEFAULT_U5_BUDGET,
    GRAMMAR_MAX_EXPANDED_PARAMS,
    NOISE_SCALE_TO_TOL_RATIO,
    PARAM_DEFAULT_BOX,
    PriorHeritagePackage,
    REGIONAL_MIN_POINTS,
    RHO_GRID,
    U5BudgetConfig,
    U5ResourceLedger,
)
from .u5_shared_proposer import (
    CandidateProposalIR,
    ProposerResult,
    ast_to_expression,
    build_canonical_active_model_ir,
    combine_additive_terms,
    deterministic_assessment_split,
    evaluate_grammar_ast,
    evaluate_scope_guard_clauses,
    expand_macro_ast,
    fit_and_score_proposal_candidate,
    make_binary,
    make_macro_call,
    make_param,
    make_unary,
    make_var,
    normalize_prior_package,
    propose,
    quantize_guard_threshold,
    rank_domain_features_equivariant,
    substitute_ast_vars,
    validate_public_prefix_zero_leakage,
)


def coerce_to_world_observation(obs_or_batch: Any, step_index: int) -> WorldObservation:
    """Convert either `WorldObservation` or `U5PublicDomainBatch` into a validated `WorldObservation`."""
    if isinstance(obs_or_batch, WorldObservation):
        return obs_or_batch
    if hasattr(obs_or_batch, "domain_id") and hasattr(obs_or_batch, "x_mat") and hasattr(obs_or_batch, "y_obs"):
        ev_ids = tuple(getattr(obs_or_batch, "evidence_ids", ()))
        x_arr = np.asarray(obs_or_batch.x_mat, dtype=float)
        y_arr = np.asarray(obs_or_batch.y_obs, dtype=float).reshape(-1)
        ev_id = (
            str(ev_ids[0])
            if (ev_ids and len(ev_ids) == len(y_arr) and len(set(ev_ids)) == len(ev_ids))
            else f"ev_{obs_or_batch.domain_id}_{step_index}"
        )
        return WorldObservation(
            evidence_id=ev_id,
            step_index=int(step_index),
            domain=str(obs_or_batch.domain_id),
            feature_names=tuple(str(f) for f in obs_or_batch.feature_names),
            x_rows=tuple(tuple(round(float(v), 8) for v in row) for row in x_arr),
            y_values=tuple(round(float(v), 8) for v in y_arr),
            tolerance=float(obs_or_batch.tolerance),
            noise_std_hint=None,
            observable_context={"row_evidence_ids": list(ev_ids)} if ev_ids else {},
        )
    raise TypeError(f"Unsupported observation/batch type: {type(obs_or_batch)!r}")


# =====================================================================
# 1. Explicit Living Theory Graph Structures
# =====================================================================
@dataclass
class TheoryNode:
    """Domain-level or scoped-branch theory node in `U5TreeEngine`."""

    node_id: str
    domain: str
    feature_names: tuple[str, ...]
    version: int
    status: str  # 'active' | 'limiting_case' | 'superseded'
    parent_node_ids: tuple[str, ...]
    child_node_ids: list[str]
    limiting_case_of: str | None
    scope_guard: tuple[dict[str, Any], ...]
    concept_id: str | None
    template_id: str | None
    relation_id: str | None
    wormhole_id: str | None
    role_map: dict[str, str]
    fragment_ast: tuple[Any, ...]
    expanded_ast: tuple[Any, ...]
    local_residual_ast: tuple[Any, ...] | None
    expression: str
    expanded_expression: str
    local_param_names: tuple[str, ...]
    expanded_param_names: tuple[str, ...]
    params: dict[str, float]
    param_bounds: dict[str, tuple[float, float]]
    rho_value: float | None = None
    precision_kind: str | None = None
    precision_valid: bool = False
    precision_fallback_reason: str | None = None
    posterior_prec_sqrt: np.ndarray | None = None
    eb_laplace_valid: bool | None = None
    eb_fallback_reason: str | None = None
    certified_closure: bool = False
    template_version: int | None = None
    k_free: int = 0
    source_provenance_ids: frozenset[str] = frozenset()
    prior_receipt_sha256: str | None = None
    prior_execution_sha256: str | None = None
    permission_state: str | None = None
    target_authority: bool | None = None
    donor_prior_key: PriorInstanceKey | None = None
    donor_receipt_sha256: str | None = None
    donor_provenance_ids: frozenset[str] = frozenset()

    def to_branch_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "version": int(self.version),
            "feature_names": self.feature_names,
            "role_map": dict(self.role_map),
            "fragment_ast": self.fragment_ast,
            "expanded_ast": self.expanded_ast,
            "local_residual_ast": self.local_residual_ast,
            "expression": self.expression,
            "expanded_expression": self.expanded_expression,
            "shared_id": self.concept_id,
            "template_id": self.template_id,
            "template_version": self.template_version,
            "k_free": self.k_free,
            "source_provenance_ids": self.source_provenance_ids,
            "prior_receipt_sha256": self.prior_receipt_sha256,
            "prior_execution_sha256": self.prior_execution_sha256,
            "permission_state": self.permission_state,
            "target_authority": self.target_authority,
            "certified_closure": self.certified_closure,
            "donor_prior_key": self.donor_prior_key,
            "donor_receipt_sha256": self.donor_receipt_sha256,
            "donor_provenance_ids": self.donor_provenance_ids,
            "relation_id": self.relation_id,
            "local_param_names": self.local_param_names,
            "expanded_param_names": self.expanded_param_names,
            "params": dict(self.params),
            "param_bounds": dict(self.param_bounds),
            "rho_value": self.rho_value,
            "precision_kind": self.precision_kind,
            "precision_valid": self.precision_valid,
            "precision_fallback_reason": self.precision_fallback_reason,
            "posterior_prec_sqrt": self.posterior_prec_sqrt,
            "eb_laplace_valid": self.eb_laplace_valid,
            "eb_fallback_reason": self.eb_fallback_reason,
            "scope_guard": self.scope_guard,
        }


@dataclass
class ConceptNode:
    """Shared structural concept contract with explicit dependent-domain & limiting-case links."""

    concept_id: str
    version: int
    status: str  # 'active' | 'limiting_case' | 'deprecated'
    limiting_case_of: str | None
    template_id: str | None
    input_roles: tuple[str, ...]
    body_ast: tuple[Any, ...]
    expression: str
    param_names: tuple[str, ...]
    params: dict[str, float]
    param_bounds: dict[str, tuple[float, float]]
    prior_mean: dict[str, float]
    prior_precision_sqrt: np.ndarray | None
    provenance_evidence_ids: set[str]
    anchor_domain: str
    dependent_domain_ids: set[str] = field(default_factory=set)
    scope_guard: tuple[dict[str, Any], ...] = ()
    mint_seq: int = 0
    template_version: int | None = None
    prior_key: PriorInstanceKey | None = None
    prior_receipt_sha256: str | None = None
    verified_non_prior: bool = False  # Compatibility marker for a transferable training-fit non-prior.
    permission_state: str | None = None
    precision_kind: str | None = None
    precision_valid: bool = False
    precision_fallback_reason: str | None = None

    def to_shared_def_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "version": int(self.version),
            "status": self.status,
            "limiting_case_of": self.limiting_case_of,
            "template_id": self.template_id,
            "template_version": self.template_version,
            "input_roles": self.input_roles,
            "body_ast": self.body_ast,
            "expression": self.expression,
            "param_names": self.param_names,
            "params": dict(self.params),
            "param_bounds": dict(self.param_bounds),
            "prior_mean": dict(self.prior_mean),
            "prior_precision_sqrt": self.prior_precision_sqrt,
            "precision_kind": self.precision_kind,
            "precision_valid": self.precision_valid,
            "precision_fallback_reason": self.precision_fallback_reason,
            "prior_key": self.prior_key,
            "prior_receipt_sha256": self.prior_receipt_sha256,
            "verified_non_prior": self.verified_non_prior,
            "permission_state": self.permission_state,
            "anchor_domain": self.anchor_domain,
            "provenance_evidence_ids": set(self.provenance_evidence_ids),
            "mint_seq": int(self.mint_seq),
        }


@dataclass
class WormholeEdge:
    """Explicit cross-domain dependency & gauge morphism link."""

    wormhole_id: str
    source_domain: str
    target_domain: str
    concept_id: str
    relation_id: str | None
    morphism_kind: str
    role_map: dict[str, str]
    gauge_params: dict[str, float]
    status: str = "validated"  # 'candidate' | 'validated' | 'trial_link' | 'stale_requires_reverify' | 'revoked'
    version: int = 1


class DynamicRevisionBlanket:
    """Computes dependency blankets & audits complete Execution-Closure Noninterference (Prop 3)."""

    @staticmethod
    def compute_blanket(
        edited_domain: str,
        edited_concept_id: str | None,
        concepts: Mapping[str, ConceptNode],
        wormholes: Mapping[str, WormholeEdge],
        active_domains: Sequence[str],
    ) -> tuple[set[str], set[str]]:
        blanket: set[str] = {str(edited_domain)}
        if edited_concept_id is not None and edited_concept_id in concepts:
            c_node = concepts[edited_concept_id]
            for dep_dom in c_node.dependent_domain_ids:
                if dep_dom == edited_domain:
                    continue
                has_active_link = any(
                    wh.source_domain == edited_domain and wh.target_domain == dep_dom
                    and wh.concept_id == edited_concept_id
                    and wh.status in ("validated", "trial_link")
                    for wh in wormholes.values()
                )
                if has_active_link:
                    blanket.add(str(dep_dom))
        protected = {str(d) for d in active_domains if str(d) not in blanket}
        return blanket, protected

    @staticmethod
    def execution_closure_digest(
        engine: "U5TreeEngine", domain: str, *, ledger: U5ResourceLedger | None = None,
    ) -> str:
        """Hash complete deterministic execution closure `E(H, domain)` (Prop 3)."""
        dom = str(domain)
        node_ids = list(engine.active_domain_node_ids.get(dom, ()))
        nodes_payload: list[dict[str, Any]] = []
        concept_payload: list[dict[str, Any]] = []
        seen_concepts: set[str] = set()
        for nid in node_ids:
            tn = engine.theory_nodes[nid]
            nodes_payload.append(
                {
                    "node_id": tn.node_id,
                    "version": int(tn.version),
                    "status": tn.status,
                    "scope_guard": [dict(g) for g in tn.scope_guard],
                    "concept_id": tn.concept_id,
                    "wormhole_id": tn.wormhole_id,
                    "role_map": dict(sorted(tn.role_map.items())),
                    "expanded_ast": tn.expanded_ast,
                    "params": {k: float(tn.params[k]) for k in sorted(tn.params.keys())},
                    "rho_value": tn.rho_value,
                    "certified_closure": bool(tn.certified_closure),
                    "permission_state": tn.permission_state,
                    "target_authority": tn.target_authority,
                    "prior_execution_sha256": tn.prior_execution_sha256,
                    "prior_receipt_sha256": tn.prior_receipt_sha256,
                    "donor_prior_key": tn.donor_prior_key,
                    "donor_receipt_sha256": tn.donor_receipt_sha256,
                }
            )
            if tn.concept_id and tn.concept_id in engine.concepts and tn.concept_id not in seen_concepts:
                seen_concepts.add(tn.concept_id)
                cn = engine.concepts[tn.concept_id]
                concept_payload.append(
                    {
                        "concept_id": cn.concept_id,
                        "version": int(cn.version),
                        "body_ast": cn.body_ast,
                        "params": {k: float(cn.params[k]) for k in sorted(cn.params.keys())},
                    }
                )
        wh_payload = [
            {
                "wormhole_id": wh.wormhole_id,
                "concept_id": wh.concept_id,
                "status": wh.status,
                "version": int(wh.version),
                "role_map": dict(sorted(wh.role_map.items())),
                "gauge_params": {k: float(wh.gauge_params[k]) for k in sorted(wh.gauge_params.keys())},
            }
            for wh in sorted(engine.wormholes.values(), key=lambda w: w.wormhole_id)
            if wh.target_domain == dom and wh.status in ("validated", "trial_link")
        ]

        # Include exact IEEE-754 prediction values on retained inputs of this protected domain
        pred_hex: list[str] = []
        dom_obs = engine.domain_observations.get(dom, ())
        if dom_obs and node_ids:
            fnames = engine.theory_nodes[node_ids[0]].feature_names
            x_blocks = [np.asarray(o.x_rows, dtype=float) for o in dom_obs if o.feature_names == fnames and len(o.x_rows) > 0]
            if x_blocks:
                x_all = np.vstack(x_blocks)
                if ledger is not None:
                    ledger.auxiliary_eval_count += 1
                det = engine.predict_domain_detailed(dom, fnames, x_all)
                if det["status"] == "valid" and det["predictions"] is not None:
                    pred_hex = [float(v).hex() for v in np.asarray(det["predictions"], dtype=float)]

        closure_obj = {
            "domain": dom,
            "abstained": dom in engine.abstained_domains,
            "routing_path": nodes_payload,
            "bound_concepts": concept_payload,
            "active_wormholes": wh_payload,
            "retained_predictions_ieee754": pred_hex,
        }
        raw = json.dumps(closure_obj, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# =====================================================================
# 2. U5 Living Dependency Tree Engine (`U5_Tree_*` & `RigidTopDown_Tree`)
# =====================================================================
class U5TreeEngine:
    """Bounded-resource living dependency tree engine with quarantined prior provenance."""

    def __init__(
        self,
        *,
        arm: str = "U5_Tree_WithPrior",
        prior_pkg: PriorHeritagePackage | None = None,
        budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
        eval_mode: str = "mode_b_online_search",
        oracle: Any = None,
    ) -> None:
        if arm not in {"U5_Tree_WithPrior", "U5_Tree_NoPrior", "RigidTopDown_Tree"}:
            raise ValueError(f"Unsupported U5TreeEngine arm: {arm!r}")
        self.arm: str = str(arm)
        self.is_rigid_topdown: bool = arm == "RigidTopDown_Tree"
        # Empty-prior normalization guarantees U5_Tree_WithPrior(empty) == U5_Tree_NoPrior bit-for-bit!
        self.effective_prior_pkg: PriorHeritagePackage | None = (
            None if arm == "U5_Tree_NoPrior" else normalize_prior_package(prior_pkg)
        )
        self.budget: U5BudgetConfig = budget
        self.eval_mode: str = str(eval_mode)
        self.oracle: Any = oracle

        # Explicit living theory graph (strictly separated from isolated PriorHeritageRegistry!)
        self.theory_nodes: dict[str, TheoryNode] = {}
        self.active_domain_node_ids: dict[str, list[str]] = {}
        self.concepts: dict[str, ConceptNode] = {}
        self.wormholes: dict[str, WormholeEdge] = {}
        self.blanket = DynamicRevisionBlanket()
        self.prior_registry: PriorHeritageRegistry = create_isolated_prior_registry(self.effective_prior_pkg)

        # Matched evidence retention & domain-order equivariant counters
        self.public_history: list[WorldObservation] = []
        self.train_history: list[WorldObservation] = []
        self.domain_observations: dict[str, list[WorldObservation]] = {}
        self.domain_train_observations: dict[str, list[WorldObservation]] = {}
        self.domain_first_seen_order: dict[str, int] = {}
        self.verified_template_domains: set[tuple[str, int, str]] = set()
        self.abstained_domains: set[str] = set()
        self.archived_domain_snapshots: list[dict[str, Any]] = []

        self._node_seq: int = 0
        self._concept_seq: int = 0
        self._wormhole_seq: int = 0
        self.version: int = 0

        # Noninterference & diagnostic counters
        self.noninterference_audit_count: int = 0
        self.sibling_b_noninterference_violations: int = 0
        self.retroactive_propagations: list[dict[str, Any]] = []
        self.trial_propagations: list[dict[str, Any]] = []
        self.scoped_branch_creations: int = 0

        self.ledger: U5ResourceLedger = U5ResourceLedger()
        self.event_ledgers: list[U5ResourceLedger] = []

    def active_nodes(self) -> tuple[TheoryNode, ...]:
        """Return active `TheoryNode`s ONLY (quarantined priors NEVER appear here!)."""
        out: list[TheoryNode] = []
        for dom in sorted(self.active_domain_node_ids.keys()):
            for nid in self.active_domain_node_ids[dom]:
                tn = self.theory_nodes[nid]
                if tn.status == "active":
                    out.append(tn)
        return tuple(out)

    def active_concept_index(self) -> dict[str, ConceptNode]:
        """Return active `ConceptNode`s ONLY (quarantined priors NEVER appear here!)."""
        return {cid: cn for cid, cn in self.concepts.items() if cn.status == "active"}

    def limiting_case_concepts(self) -> dict[str, ConceptNode]:
        """Return preserved superseded `ConceptNode`s (`status == 'limiting_case'`)."""
        return {cid: cn for cid, cn in self.concepts.items() if cn.status == "limiting_case"}

    def active_domains(self) -> tuple[str, ...]:
        return tuple(sorted(d for d, nids in self.active_domain_node_ids.items() if nids))

    def _active_domain_roots_dict(self) -> dict[str, dict[str, Any]]:
        roots: dict[str, dict[str, Any]] = {}
        for dom, nids in self.active_domain_node_ids.items():
            if not nids:
                continue
            branches = [self.theory_nodes[nid].to_branch_dict() for nid in nids]
            roots[dom] = {
                "domain": dom,
                "feature_names": branches[0]["feature_names"],
                "branches": branches,
            }
        return roots

    def _all_grounded_concepts_dict(self) -> dict[str, dict[str, Any]]:
        return {cid: cn.to_shared_def_dict() for cid, cn in self.concepts.items()}

    def to_canonical_model_ir(self) -> dict[str, Any]:
        return build_canonical_active_model_ir(
            self._all_grounded_concepts_dict(),
            self._active_domain_roots_dict(),
            domain_order_map=self.domain_first_seen_order,
            prior_pkg=self.effective_prior_pkg,
        )

    def current_code_length_bits(self) -> float:
        return compute_exact_model_bits(self.to_canonical_model_ir(), self.effective_prior_pkg)

    def state_digest(self) -> str:
        det_ledger = {k: v for k, v in self.ledger.to_dict().items() if k not in {"cpu_ms", "wall_ms_total"}}
        payload = {
            "canonical_ir": self.to_canonical_model_ir(),
            "n_concepts": len(self.concepts),
            "n_wormholes": len(self.wormholes),
            "archived_count": len(self.archived_domain_snapshots),
            "abstained_domains": sorted(self.abstained_domains),
            "version": int(self.version),
            "ledger": det_ledger,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def predict_domain_detailed(
        self,
        domain: str,
        feature_names: Sequence[str],
        x_rows: Any,
    ) -> dict[str, Any]:
        """Execute decoded quantized predictor `theta_tilde` along domain's active `TheoryNode` path."""
        dom = str(domain)
        if dom in self.abstained_domains:
            return {
                "status": "abstained",
                "predictions": None,
                "certified_closure": False,
                "error_message": "ABSTAINED",
            }
        nids = self.active_domain_node_ids.get(dom)
        if not nids:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        f_names = tuple(str(f) for f in feature_names)
        root_node = self.theory_nodes[nids[0]]
        if root_node.feature_names != f_names:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        branches = [self.theory_nodes[nid].to_branch_dict() for nid in nids]
        target_ids = observation_provenance_ids(self.domain_observations.get(dom, ()))
        if not all(prior_branch_can_predict(self.prior_registry, branch, dom, target_ids) for branch in branches):
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        cert = all(self.theory_nodes[nid].certified_closure for nid in nids) and all(
            prior_branch_has_authority(self.prior_registry, branch, dom, closure=True) for branch in branches
        )
        return predict_active_wire(
            self.to_canonical_model_ir(), self.effective_prior_pkg, self.domain_first_seen_order.get(dom, 0),
            f_names, x_rows, cert,
        )

    def predict_probe(self, probe: EvaluationProbe) -> dict[str, Any]:
        return self.predict_domain_detailed(probe.domain, probe.feature_names, probe.x_rows)

    def predict_public_probe(self, probe: U5PublicProbeInput) -> dict[str, Any]:
        if not isinstance(probe, U5PublicProbeInput) or hasattr(probe, "y_clean"):
            raise TypeError("Probe prediction requires a U5PublicProbeInput")
        fnames = ("x0", "x1", "x2")
        nids = self.active_domain_node_ids.get(str(probe.domain_id))
        if nids:
            fnames = self.theory_nodes[nids[0]].feature_names
        return self.predict_domain_detailed(probe.domain_id, fnames, probe.x_probe)

    def _ordered_concepts(self, *, include_limiting: bool = True) -> list[ConceptNode]:
        allowed = {"active", "limiting_case"} if include_limiting else {"active"}
        items = [cn for cn in self.concepts.values() if cn.status in allowed]
        # Active concepts first (newest/upgraded first), then limiting_case ancestors (newest first)
        items.sort(key=lambda c: (0 if c.status == "active" else 1, -int(c.mint_seq), c.concept_id))
        return items

    def _archive_active_domain_snapshot(self, dom: str) -> None:
        nids = list(self.active_domain_node_ids.get(dom, ()))
        if not nids:
            return
        branches = [deepcopy(self.theory_nodes[nid].to_branch_dict()) for nid in nids]
        self.archived_domain_snapshots = [
            *self.archived_domain_snapshots,
            {
                "domain": dom,
                "feature_names": branches[0]["feature_names"],
                "branches": branches,
                "node_ids": nids,
            },
        ][-_MAX_FLAT_ARCHIVE_LEN:]

    def _try_historical_domain_reuse(
        self, dom: str, fnames: tuple[str, ...], x_batch: np.ndarray, y_batch: np.ndarray,
        tolerance: float, ledger: U5ResourceLedger,
        *,
        x_support: np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        """Validate a previously authorized historical domain snapshot strictly on arriving training rows."""
        if self.is_rigid_topdown or not len(y_batch):
            return None
        for snapshot in reversed(self.archived_domain_snapshots):
            if ledger.verify_count >= self.budget.max_verifies_per_event or not candidate_evals_available(ledger, self.budget):
                break
            if snapshot.get("domain") != dom or tuple(snapshot["feature_names"]) != fnames:
                continue
            branches = deepcopy(snapshot["branches"])
            if not all(prior_branch_has_authority(self.prior_registry, branch, dom) for branch in branches):
                continue
            ledger.retrieval_count += 1
            ledger.verify_count += 1
            y_pred = self._candidate_prediction(dom, branches, x_batch, ledger=ledger)
            rmse = float(np.sqrt(np.mean((y_pred - y_batch) ** 2)))
            if not math.isfinite(rmse) or rmse > tolerance:
                continue
            if check_regional_coherence_equivariant(x_batch, y_batch, y_batch - y_pred, fnames, tolerance).get("triggered"):
                continue
            support_x = x_batch if x_support is None else x_support
            certified = closure_authorized(
                self.prior_registry, dom, branches,
                self._candidate_model_ir(dom, branches), self.effective_prior_pkg,
                domain_wire_index(dom, self.domain_first_seen_order),
                support_x, established_non_prior=True, ledger=ledger,
            )
            inc_nids = list(self.active_domain_node_ids.get(dom, ()))
            if inc_nids:
                self._archive_active_domain_snapshot(dom)
                for old_nid in inc_nids:
                    self.theory_nodes[old_nid].status = "superseded"
            next_version = (self.theory_nodes[inc_nids[0]].version + 1) if inc_nids else 1
            new_dom_nids: list[str] = []
            parent_ids = tuple(inc_nids[-1:]) if inc_nids else ()
            for br_idx, br in enumerate(branches):
                nid = f"tn_{self._node_seq:03d}"
                self._node_seq += 1
                tn_restored = TheoryNode(
                    node_id=nid,
                    domain=dom,
                    feature_names=fnames,
                    version=next_version,
                    status="active",
                    parent_node_ids=(tuple(new_dom_nids[-1:]) if br_idx > 0 else parent_ids),
                    child_node_ids=[],
                    limiting_case_of=None,
                    scope_guard=tuple(br.get("scope_guard") or ()),
                    concept_id=br.get("shared_id"),
                    template_id=br.get("template_id"),
                    template_version=br.get("template_version"),
                    k_free=int(br.get("k_free", 0)),
                    source_provenance_ids=frozenset(br.get("source_provenance_ids") or ()),
                    prior_receipt_sha256=br.get("prior_receipt_sha256"),
                    prior_execution_sha256=br.get("prior_execution_sha256"),
                    permission_state=br.get("permission_state"),
                    target_authority=br.get("target_authority"),
                    donor_prior_key=br.get("donor_prior_key"),
                    donor_receipt_sha256=br.get("donor_receipt_sha256"),
                    donor_provenance_ids=frozenset(br.get("donor_provenance_ids") or ()),
                    relation_id=br.get("relation_id"),
                    wormhole_id=None,
                    role_map=dict(br.get("role_map") or {}),
                    fragment_ast=br["fragment_ast"],
                    expanded_ast=br["expanded_ast"],
                    local_residual_ast=br.get("local_residual_ast"),
                    expression=str(br.get("expression", "")),
                    expanded_expression=str(br.get("expanded_expression", "")),
                    local_param_names=tuple(br.get("local_param_names") or ()),
                    expanded_param_names=tuple(br.get("expanded_param_names") or ()),
                    params=dict(br["params"]),
                    param_bounds=dict(br.get("param_bounds") or {}),
                    rho_value=br.get("rho_value"),
                    precision_kind=br.get("precision_kind"),
                    precision_valid=br.get("precision_valid", False),
                    precision_fallback_reason=br.get("precision_fallback_reason"),
                    posterior_prec_sqrt=br.get("posterior_prec_sqrt"),
                    eb_laplace_valid=br.get("eb_laplace_valid"),
                    eb_fallback_reason=br.get("eb_fallback_reason"),
                    certified_closure=certified,
                )
                if br_idx > 0 and new_dom_nids:
                    self.theory_nodes[new_dom_nids[-1]].child_node_ids.append(nid)
                self.theory_nodes[nid] = tn_restored
                new_dom_nids.append(nid)
            self.active_domain_node_ids[dom] = new_dom_nids
            self.version += 1
            record_zero_work_reuse(ledger)
            return {
                "domain": dom, "action": "archived_reemergence_reuse", "rmse": rmse,
                "certified_closure": certified,
            }
        return None

    def _candidate_model_ir(
        self, dom: str, branches: list[dict[str, Any]], concept_override: ConceptNode | None = None,
    ) -> dict[str, Any]:
        temp_shared = self._all_grounded_concepts_dict()
        if concept_override is not None:
            temp_shared[concept_override.concept_id] = concept_override.to_shared_def_dict()
        temp_domains = self._active_domain_roots_dict()
        temp_domains[dom] = {"domain": dom, "feature_names": branches[0]["feature_names"], "branches": branches}
        return build_canonical_active_model_ir(
            temp_shared, temp_domains,
            domain_order_map={**self.domain_first_seen_order, dom: domain_wire_index(dom, self.domain_first_seen_order)},
            prior_pkg=self.effective_prior_pkg,
        )

    def _candidate_prediction(
        self, dom: str, branches: list[dict[str, Any]], x_mat: np.ndarray, concept_override=None, *,
        ledger: U5ResourceLedger, for_residuals: bool = False,
    ) -> np.ndarray:
        if for_residuals:
            ledger.auxiliary_eval_count += 1
        else:
            ledger.candidate_eval_count += 1
        return wire_domain_prediction(
            self._candidate_model_ir(dom, branches, concept_override), self.effective_prior_pkg,
            domain_wire_index(dom, self.domain_first_seen_order), x_mat,
        )

    def _score_candidate_full_mdl(
        self, dom: str, branches: list[dict[str, Any]], x_train: np.ndarray, y_train: np.ndarray, s_o: float,
        ledger: U5ResourceLedger, *, concept_override: ConceptNode | None = None,
    ) -> tuple[float, float, float, float]:
        if not candidate_evals_available(ledger, self.budget):
            return (math.inf,) * 4
        ledger.candidate_eval_count += 1
        return score_wire_candidate(
            self._candidate_model_ir(dom, branches, concept_override), self.effective_prior_pkg,
            domain_wire_index(dom, self.domain_first_seen_order), x_train, y_train, s_o,
        )

    def _build_neutral_proposer_state(self, domain: str, target_ids: frozenset[str] = frozenset()) -> dict[str, Any]:
        active = {}
        for cid, concept in sorted(self.concepts.items()):
            if concept.status != "active" or not donor_has_authority(
                self.prior_registry, concept.template_id, concept.prior_key, concept.verified_non_prior,
                concept.prior_receipt_sha256, template_version=concept.template_version,
            ):
                continue
            overlaps = bool(
                donor_provenance_ids(
                    self.prior_registry, concept.prior_key,
                    concept.provenance_evidence_ids, concept.prior_receipt_sha256,
                ) & target_ids
            )
            if overlaps and concept.anchor_domain != domain:
                continue
            active[cid] = {
                "input_roles": list(concept.input_roles), "body_ast": concept.body_ast,
                "expression": concept.expression, "param_names": list(concept.param_names),
                "params": dict(concept.params), "param_bounds": {k: list(v) for k, v in concept.param_bounds.items()},
                "template_id": concept.template_id, "template_version": concept.template_version,
                "mint_seq": int(concept.mint_seq),
                "structure_only": overlaps,
            }
        return {
            "active_shared_models": active,
            "retired_template_keys": [] if self.is_rigid_topdown else list(
                registry_retired_templates_for_domain(self.prior_registry, domain)
            ),
            "discredited_template_keys": [] if self.is_rigid_topdown else list(
                self.prior_registry.discredited_template_keys()
            ),
            "revoked_relation_ids": [] if self.is_rigid_topdown else list(registry_revoked_relations(self.prior_registry)),
        }

    def _try_concept_and_limiting_transfer(
        self,
        dom: str,
        fnames: tuple[str, ...],
        x_train: np.ndarray,
        y_train: np.ndarray,
        tol: float,
        s_o: float,
        target_ev_ids: frozenset[str],
        ev_ledger: U5ResourceLedger,
        *,
        exhaustion_flag: list[bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Instantiate active `ConceptNode`s AND `limiting_case` genealogy ancestors via wormhole morphisms."""
        n_rows = int(y_train.shape[0])
        n_cols = len(fnames)
        ranked_cols = rank_domain_features_equivariant(x_train, y_train, fnames)
        results: list[dict[str, Any]] = []

        rel_for_dom = donor_relations_for_domain(self.prior_registry, dom, include_revoked=self.is_rigid_topdown)

        # Traverse active concepts first (newest/upgraded first), then `limiting_case_of` ancestors (Event 11!)
        ordered_c = self._ordered_concepts(include_limiting=True)
        for cn in ordered_c:
            if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget, 2):
                break
            if not donor_has_authority(
                self.prior_registry, cn.template_id, cn.prior_key, cn.verified_non_prior,
                cn.prior_receipt_sha256, template_version=cn.template_version,
            ):
                continue
            source_ids = donor_provenance_ids(
                self.prior_registry, cn.prior_key,
                cn.provenance_evidence_ids, cn.prior_receipt_sha256,
            )
            if source_ids & target_ev_ids:
                continue
            if cn.status == "limiting_case":
                ev_ledger.retrieval_count += 1
            c_roles = cn.input_roles
            if len(c_roles) > n_cols and n_cols > 1:
                continue
            rmap = {c_roles[i]: ranked_cols[min(i, n_cols - 1)][1] for i in range(len(c_roles))}
            sh_pnames = cn.param_names
            sh_pvals = dict(cn.params)
            sh_bounds = dict(cn.param_bounds)
            s_defs = {cn.concept_id: (c_roles, cn.body_ast)}
            call_args = [
                make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var(c_roles[0])))
                if i == 0
                else make_var(c_roles[i])
                for i in range(len(c_roles))
            ]
            wrap_slot = make_binary(
                "add",
                make_binary("mul", make_param("loc_a"), make_macro_call(cn.concept_id, *call_args)),
                make_param("loc_c"),
            )
            dom_frag = substitute_ast_vars(wrap_slot, {slot: make_var(fn) for slot, fn in rmap.items()})
            exp_ast = expand_macro_ast(dom_frag, s_defs)
            matched_rel_id = rel_for_dom.get(str(cn.template_id or ""))

            gauge_modes: list[tuple[str, tuple[str, ...], dict[str, float], str]] = [
                ("wormhole_2dof", ("loc_a", "loc_c"), {"loc_s": 1.0}, "limiting_reduction" if cn.status == "limiting_case" else "affine_gauge"),
                ("wormhole_3dof", ("loc_s", "loc_a", "loc_c"), {}, "limiting_reduction" if cn.status == "limiting_case" else "affine_gauge"),
            ]
            if cn.status == "active" and cn.limiting_case_of is not None and "k_g" in sh_pnames:
                # Exact physical limiting-case reduction (`k_g = 0`) reuses the active upgraded concept via 1 wire override.
                gauge_modes.append(("limiting_kg0_2dof", ("loc_a", "loc_c"), {"k_g": 0.0, "loc_s": 1.0}, "limiting_reduction"))
                gauge_modes.append(("limiting_kg0_3dof", ("loc_s", "loc_a", "loc_c"), {"k_g": 0.0}, "limiting_reduction"))

            for gauge_mode, loc_free, frz_extra, morph_name in gauge_modes:
                if gauge_mode.endswith("3dof") and n_rows < 4:
                    continue
                if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget, 2):
                    break
                cand_w = CandidateProposalIR(
                    candidate_id=f"tree_{gauge_mode}_{cn.concept_id}",
                    proposal_source="shared_concept",
                    domain=dom,
                    feature_names=fnames,
                    role_map=rmap,
                    fragment_ast=dom_frag,
                    expanded_ast=exp_ast,
                    expression=ast_to_expression(dom_frag),
                    expanded_expression=ast_to_expression(exp_ast),
                    shared_id=cn.concept_id,
                    template_id=cn.template_id,
                    template_version=cn.template_version,
                    relation_id=matched_rel_id,
                    shared_param_names=sh_pnames,
                    new_param_names=loc_free,
                    expanded_param_names=(*sh_pnames, "loc_s", "loc_a", "loc_c"),
                    param_bounds={**sh_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                    param_init={**sh_pvals, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0, **frz_extra},
                    frozen_params={**sh_pvals, **frz_extra},
                    additive_term_count=2,
                    max_term_depth=3,
                )
                fitted_w = fit_and_score_proposal_candidate(
                    cand_w,
                    x_train,
                    y_train,
                    tol,
                    budget=self.budget,
                    ledger=ev_ledger,
                    is_refit=True,
                    exhaustion_flag=exhaustion_flag,
                )
                if fitted_w is not None:
                    br_w = {
                        "feature_names": fnames,
                        "role_map": rmap,
                        "fragment_ast": dom_frag,
                        "expanded_ast": exp_ast,
                        "local_residual_ast": None,
                        "expression": fitted_w.expression,
                        "expanded_expression": fitted_w.expanded_expression,
                        "shared_id": cn.concept_id,
                        "template_id": cn.template_id,
                        "template_version": cn.template_version,
                        "source_provenance_ids": source_ids,
                        "donor_provenance_ids": source_ids,
                        "donor_prior_key": cn.prior_key,
                        "donor_receipt_sha256": cn.prior_receipt_sha256,
                        "posterior_mean": tuple(cn.prior_mean[p] for p in sh_pnames),
                        "posterior_prec_sqrt": cn.prior_precision_sqrt,
                        "precision_kind": cn.precision_kind,
                        "precision_valid": cn.precision_valid,
                        "precision_fallback_reason": cn.precision_fallback_reason,
                        "relation_id": matched_rel_id,
                        "local_param_names": loc_free,
                        "expanded_param_names": fitted_w.expanded_param_names,
                        "params": fitted_w.fitted_params,
                        "param_bounds": fitted_w.param_bounds,
                        "rho_value": 1.0,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b, rmse = self._score_candidate_full_mdl(dom, [br_w], x_train, y_train, s_o, ev_ledger)
                    results.append(
                        {
                            "branches": [br_w],
                            "rmse": rmse,
                            "total_bits": j_tot,
                            "model_bits": m_b,
                            "data_bits": d_b,
                            "used_symbolic_search": False,
                            "k_free": len(loc_free),
                            "concept_override": None,
                            "supersedes_concept_id": None,
                            "wormhole_concept_id": cn.concept_id,
                            "wormhole_morphism": morph_name,
                        }
                    )

            # Empirical-Bayes shrinkage rho_C over RHO_GRID when grounded source precision exists
            if (
                cn.status == "active"
                and cn.prior_precision_sqrt is not None
                and n_rows >= 6
                and candidate_evals_available(ev_ledger, self.budget)
                and ev_ledger.solve_count + len(RHO_GRID) <= self.budget.max_solves_per_event
                and len(sh_pnames) + 2 <= GRAMMAR_MAX_EXPANDED_PARAMS
            ):
                eb_pnames = (*sh_pnames, "loc_a", "loc_c")
                eb_bounds = {**sh_bounds, "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)}
                eb_init = {**sh_pvals, "loc_a": 1.0, "loc_c": 0.0}
                d_tot = len(eb_pnames)
                d_sh = len(sh_pnames)
                p_mean_full = {**{p: float(cn.prior_mean[p]) for p in sh_pnames}, "loc_a": 1.0, "loc_c": 0.0}
                r_full = np.zeros((d_tot, d_tot), dtype=float)
                r_full[:d_sh, :d_sh] = np.asarray(cn.prior_precision_sqrt, dtype=float)

                def _eb_eval(x_in: np.ndarray, p_map: Mapping[str, float]) -> np.ndarray:
                    env_in = {fn: x_in[:, idx] for idx, fn in enumerate(fnames)}
                    return evaluate_grammar_ast(exp_ast, env_in, {**p_map, "loc_s": 1.0}, n_rows=int(x_in.shape[0]))

                rho_sel, q_eb_params, eb_reason, r_eb, eb_fields = run_eb_candidate_precision(
                    run_eb_rho_selection,
                    eval_fn=_eb_eval,
                    x_mat=x_train,
                    y_vec=y_train,
                    s_o=s_o,
                    param_names=eb_pnames,
                    bounds=eb_bounds,
                    init_params=eb_init,
                    prior_mean=p_mean_full,
                    prior_prec_sqrt=r_full,
                    source_provenance_ids=source_ids,
                    target_evidence_ids=target_ev_ids,
                    ledger=ev_ledger,
                    budget=self.budget,
                )
                if not q_eb_params:
                    if exhaustion_flag is not None and isinstance(eb_reason, str) and "budget" in eb_reason:
                        exhaustion_flag.append(True)
                    continue
                q_eb_full = {
                    **q_eb_params,
                    "loc_s": quantize_decoded_params({"loc_s": 1.0}, {"loc_s": (0.35, 2.5)})["loc_s"],
                }
                br_eb = {
                    "feature_names": fnames,
                    "role_map": rmap,
                    "fragment_ast": dom_frag,
                    "expanded_ast": exp_ast,
                    "local_residual_ast": None,
                    "expression": ast_to_expression(dom_frag),
                    "expanded_expression": ast_to_expression(exp_ast),
                    "shared_id": None,
                    "template_id": cn.template_id,
                    "template_version": cn.template_version,
                    "source_provenance_ids": source_ids,
                    "donor_provenance_ids": source_ids,
                    "donor_prior_key": cn.prior_key,
                    "donor_receipt_sha256": cn.prior_receipt_sha256,
                    "donor_concept_id": cn.concept_id if cn.prior_key is not None else None,
                    "posterior_mean": tuple(q_eb_full[p] for p in eb_pnames),
                    "posterior_prec_sqrt": r_eb,
                    **eb_fields,
                    "relation_id": matched_rel_id,
                    "local_param_names": eb_pnames,
                    "expanded_param_names": (*eb_pnames, "loc_s"),
                    "params": q_eb_full,
                    "param_bounds": {**eb_bounds, "loc_s": (0.35, 2.5)},
                    "rho_value": rho_sel,
                    "scope_guard": (),
                }
                j_tot, m_b, d_b, rmse_eb = self._score_candidate_full_mdl(dom, [br_eb], x_train, y_train, s_o, ev_ledger)
                results.append(
                    {
                        "branches": [br_eb],
                        "rmse": rmse_eb,
                        "total_bits": j_tot,
                        "model_bits": m_b,
                        "data_bits": d_b,
                        "used_symbolic_search": False,
                        "k_free": len(eb_pnames),
                        "concept_override": None,
                        "supersedes_concept_id": None,
                        "wormhole_concept_id": None,
                        "wormhole_morphism": "eb_partial_pool",
                    }
                )
        return results

    def _try_scoped_child_carving(
        self,
        dom: str,
        incumbent_branches: list[dict[str, Any]],
        fnames: tuple[str, ...],
        x_train: np.ndarray,
        y_train: np.ndarray,
        residuals: np.ndarray,
        tol: float,
        s_o: float,
        ev_ledger: U5ResourceLedger,
        train_ev_ids: frozenset[str],
    ) -> dict[str, Any] | None:
        """Carve a scoped child `TheoryNode` on regional residual anomalies (`Event 5` / `Event 10`)."""
        if self.is_rigid_topdown:
            return None
        coh = check_regional_coherence_equivariant(x_train, y_train, residuals, fnames, tol)
        if not coh.get("triggered") or ev_ledger.solve_count >= self.budget.max_solves_per_event:
            return None

        col_idx = int(coh["col_idx"])
        op_str = str(coh["op"])
        q_thr = quantize_guard_threshold(float(coh["threshold"]))
        guard_clause = ({"field": fnames[col_idx], "op": op_str, "value": q_thr},)
        mask = evaluate_scope_guard_clauses(guard_clause, fnames, x_train)
        if int(np.sum(mask)) < REGIONAL_MIN_POINTS or int(np.sum(~mask)) < 4:
            return None
        comp_rmse = float(np.sqrt(np.mean(residuals[~mask] ** 2)))
        if comp_rmse > 1.35 * tol:
            return None

        x_sub = x_train[mask]
        y_sub = y_train[mask]
        sub_obs = WorldObservation(
            evidence_id=f"{dom}_child_scope",
            step_index=len(self.public_history),
            domain=dom,
            feature_names=fnames,
            x_rows=tuple(tuple(float(v) for v in r) for r in x_sub),
            y_values=tuple(float(v) for v in y_sub),
            tolerance=tol,
        )
        prop_sub = propose(
            public_prefix=[sub_obs],
            neutral_state=self._build_neutral_proposer_state(dom, train_ev_ids),
            prior_ir=self.effective_prior_pkg,
            budget=self.budget,
            ledger=ev_ledger,
        )
        sub_exhausted = bool(prop_sub.budget_exhausted or prop_sub.truncated_by_budget)
        sub_truncated = bool(prop_sub.truncated_by_budget)
        sub_unvisited = int(prop_sub.unvisited_skeleton_count)
        if not prop_sub.candidates:
            if sub_exhausted:
                return {
                    "budget_exhausted": True,
                    "truncated_by_budget": sub_truncated,
                    "unvisited_skeleton_count": sub_unvisited,
                }
            return None
        best_sub = prop_sub.candidates[0]
        shared_id, local_residual = resolve_shared_residual(best_sub, best_sub.shared_id)
        if not candidate_evals_available(ev_ledger, self.budget, 2):
            return {
                "budget_exhausted": True,
                "truncated_by_budget": True,
                "unvisited_skeleton_count": sub_unvisited,
            }
        child_br = {
            "feature_names": fnames,
            "role_map": best_sub.role_map,
            "fragment_ast": best_sub.fragment_ast,
            "expanded_ast": best_sub.expanded_ast,
            "local_residual_ast": local_residual,
            "expression": best_sub.expression,
            "expanded_expression": best_sub.expanded_expression,
            "shared_id": shared_id,
            "template_id": best_sub.template_id,
            "template_version": best_sub.template_version,
            "relation_id": best_sub.relation_id,
            "k_free": best_sub.total_fitted_dof,
            "local_param_names": best_sub.new_param_names,
            "expanded_param_names": best_sub.expanded_param_names,
            "params": best_sub.fitted_params,
            "param_bounds": best_sub.param_bounds,
            "rho_value": None,
            "scope_guard": guard_clause,
        }
        combined_branches = [*incumbent_branches, child_br]
        j_base, _, _, _ = self._score_candidate_full_mdl(dom, incumbent_branches, x_train, y_train, s_o, ev_ledger)
        j_split, m_sp, d_sp, full_rmse = self._score_candidate_full_mdl(dom, combined_branches, x_train, y_train, s_o, ev_ledger)
        if j_split < j_base:
            return {
                "branches": combined_branches,
                "rmse": full_rmse,
                "total_bits": j_split,
                "model_bits": m_sp,
                "data_bits": d_sp,
                "used_symbolic_search": True,
                "k_free": len(best_sub.new_param_names),
                "concept_override": None,
                "supersedes_concept_id": None,
                "wormhole_concept_id": None,
                "wormhole_morphism": "scoped_child_branch",
                "carved_scoped_child": True,
                "sub_budget_exhausted": sub_exhausted,
                "sub_search_truncated": sub_truncated,
                "sub_unvisited_skeleton_count": sub_unvisited,
            }
        if sub_exhausted:
            return {
                "budget_exhausted": True,
                "truncated_by_budget": sub_truncated,
                "unvisited_skeleton_count": sub_unvisited,
            }
        return None

    def _materialize_proposer_candidate(
        self,
        dom: str,
        cand: CandidateProposalIR,
        x_train: np.ndarray,
        y_train: np.ndarray,
        s_o: float,
        train_ev_ids: frozenset[str],
        ev_ledger: U5ResourceLedger,
        incumbent_concept_id: str | None,
    ) -> dict[str, Any]:
        """Materialize a fitted `CandidateProposalIR` into a `ConceptNode` + `TheoryNode` branch spec."""
        use_cid: str | None = cand.shared_id if (cand.shared_id in self.concepts) else None
        donor = self.concepts.get(cand.shared_id)
        source_ids = (
            donor_provenance_ids(
                self.prior_registry, donor.prior_key,
                donor.provenance_evidence_ids, donor.prior_receipt_sha256,
            )
            if donor is not None else frozenset()
        )
        cross_domain_donor = bool(donor is not None and donor.anchor_domain != dom)
        if cross_domain_donor and (
            source_ids & train_ev_ids
            or not donor_has_authority(
                self.prior_registry, donor.template_id, donor.prior_key, donor.verified_non_prior,
                donor.prior_receipt_sha256, template_version=donor.template_version,
            )
            or (donor.template_id is not None and cand.template_id is None)
        ):
            return {
                "branches": [{"feature_names": cand.feature_names, "params": {}, "expanded_ast": cand.expanded_ast}],
                "rmse": math.inf,
                "total_bits": math.inf,
                "model_bits": math.inf,
                "data_bits": math.inf,
                "used_symbolic_search": (cand.proposal_source == "grammar_fresh"),
                "k_free": cand.total_fitted_dof,
                "concept_override": None,
                "supersedes_concept_id": None,
                "wormhole_concept_id": None,
                "wormhole_morphism": "rejected_overlap",
            }
        params_q = dict(cand.fitted_params)
        bounds_q = dict(cand.param_bounds)
        supersedes_cid: str | None = None

        # Determine if this candidate mints a grounded ConceptNode (or sublates `incumbent_concept_id`!)
        if (
            cand.proposed_concept_ast is not None
            and len(x_train) >= 10
            and len(cand.proposed_concept_params) > 0
            and (use_cid is None or cand.proposed_concept_id is not None)
        ):
            c_roles = cand.proposed_concept_roles
            c_pnames = cand.proposed_concept_params
            c_ast = cand.proposed_concept_ast
            mint_id = f"c_shared_{self._concept_seq:02d}"
            c_params: dict[str, float] = {}
            c_bounds: dict[str, tuple[float, float]] = {}
            loc_a_val = float(params_q.get("loc_a", params_q.get("p0", 1.0)))
            if abs(loc_a_val) < 1e-4:
                loc_a_val = 1.0
            loc_c_val = float(params_q.get("loc_c", params_q.get(cand.expanded_param_names[-1], 0.0)))

            can_factor = True
            if all(cp in params_q for cp in c_pnames):
                for cp in c_pnames:
                    c_params[cp] = float(params_q[cp])
                    c_bounds[cp] = bounds_q.get(cp, PARAM_DEFAULT_BOX)
                if "loc_a" not in params_q:
                    loc_a_val = 1.0
                if "loc_c" not in params_q:
                    loc_c_val = 0.0
            elif c_pnames == ("k_b", "k_m") and all(p in params_q for p in ("p0", "p1", "p2", "p3")):
                c_bounds = {"k_b": (0.10, 6.0), "k_m": (-8.0, 8.0)}
                c_params = quantize_decoded_params(
                    {"k_b": params_q["p1"], "k_m": params_q["p2"] / loc_a_val},
                    c_bounds,
                )
                loc_c_val = float(params_q["p3"])
            elif c_pnames == ("k_b", "k_g", "k_nh", "k_m") and all(
                p in params_q for p in ("p0", "p1", "p2", "p3", "p4", "p5")
            ):
                c_bounds = {"k_b": (0.10, 6.0), "k_g": (-8.0, 8.0), "k_nh": (-4.5, -0.5), "k_m": (-8.0, 8.0)}
                c_params = quantize_decoded_params(
                    {
                        "k_b": params_q["p1"],
                        "k_g": params_q["p2"] / loc_a_val,
                        "k_nh": params_q["p3"],
                        "k_m": params_q["p4"] / loc_a_val,
                    },
                    c_bounds,
                )
                loc_c_val = float(params_q["p5"])
            else:
                can_factor = False

            if can_factor:
                loc_q = quantize_decoded_params(
                    {"loc_s": float(params_q.get("loc_s", 1.0)), "loc_a": loc_a_val, "loc_c": loc_c_val},
                    {"loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                )
                call_args = [
                    make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var(c_roles[0])))
                    if i == 0
                    else make_var(c_roles[i])
                    for i in range(len(c_roles))
                ]
                wrap_slot = make_binary(
                    "add",
                    make_binary("mul", make_param("loc_a"), make_macro_call(mint_id, *call_args)),
                    make_param("loc_c"),
                )
                dom_frag_m = substitute_ast_vars(wrap_slot, {slot: make_var(fn) for slot, fn in cand.role_map.items()})
                exp_ast_m = expand_macro_ast(dom_frag_m, {mint_id: (c_roles, c_ast)})
                merged_m = {**c_params, **loc_q}
                def _c_eval(x_in: np.ndarray, p_c: Mapping[str, float]) -> np.ndarray:
                    env_c = {fn: x_in[:, idx] for idx, fn in enumerate(cand.feature_names)}
                    return evaluate_grammar_ast(exp_ast_m, env_c, {**p_c, **loc_q}, n_rows=int(x_in.shape[0]))

                r_c, c_diag = estimate_conditional_robust_source_prec_sqrt(
                    _c_eval, x_train, y_train, c_params, c_pnames, c_bounds, s_o, ledger=ev_ledger,
                )
                c_fields = precision_metadata("conditional_robust_posterior", r_c, c_diag)
                # Link `limiting_case_of` when sublating an existing anchor concept on this domain!
                if incumbent_concept_id and incumbent_concept_id in self.concepts:
                    old_cn = self.concepts[incumbent_concept_id]
                    if old_cn.anchor_domain == dom:
                        supersedes_cid = incumbent_concept_id
                elif cand.shared_id and cand.shared_id in self.concepts:
                    old_cn = self.concepts[cand.shared_id]
                    if old_cn.anchor_domain == dom:
                        supersedes_cid = cand.shared_id

                new_cn = ConceptNode(
                    concept_id=mint_id,
                    version=1,
                    status="active",
                    limiting_case_of=supersedes_cid,
                    template_id=cand.template_id,
                    template_version=cand.template_version,
                    input_roles=c_roles,
                    body_ast=c_ast,
                    expression=ast_to_expression(c_ast),
                    param_names=c_pnames,
                    params=c_params,
                    param_bounds=c_bounds,
                    prior_mean=dict(c_params),
                    prior_precision_sqrt=r_c,
                    **c_fields,
                    provenance_evidence_ids=set(source_ids | train_ev_ids),
                    anchor_domain=dom,
                    dependent_domain_ids={dom},
                    mint_seq=max(
                        self._concept_seq,
                        max((int(c.mint_seq) for c in self.concepts.values()), default=-1) + 1,
                    ),
                )
                mint_pnames = ("loc_s", "loc_a", "loc_c")
                br_m = {
                    "feature_names": cand.feature_names,
                    "role_map": cand.role_map,
                    "fragment_ast": dom_frag_m,
                    "expanded_ast": exp_ast_m,
                    "local_residual_ast": None,
                    "expression": ast_to_expression(dom_frag_m),
                    "expanded_expression": ast_to_expression(exp_ast_m),
                    "shared_id": mint_id,
                    "template_id": cand.template_id,
                    "template_version": cand.template_version,
                    "source_provenance_ids": source_ids,
                    "donor_provenance_ids": source_ids if cross_domain_donor else frozenset(),
                    "donor_prior_key": donor.prior_key if cross_domain_donor else None,
                    "donor_receipt_sha256": donor.prior_receipt_sha256 if cross_domain_donor else None,
                    "donor_concept_id": donor.concept_id if cross_domain_donor and donor.prior_key is not None else None,
                    "posterior_mean": tuple(c_params[p] for p in c_pnames),
                    "posterior_prec_sqrt": r_c,
                    **c_fields,
                    "relation_id": cand.relation_id,
                    "local_param_names": mint_pnames,
                    "expanded_param_names": (*c_pnames, *mint_pnames),
                    "params": merged_m,
                    "param_bounds": {**c_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                    "rho_value": None,
                    "scope_guard": cand.scope_guard,
                }
                j_tot, m_b, d_b, rmse_m = self._score_candidate_full_mdl(
                    dom, [br_m], x_train, y_train, s_o, ev_ledger, concept_override=new_cn
                )
                if rmse_m <= cand.train_rmse * 1.05 + 1e-4:
                    return {
                        "branches": [br_m],
                        "rmse": rmse_m,
                        "total_bits": j_tot,
                        "model_bits": m_b,
                        "data_bits": d_b,
                        "used_symbolic_search": (cand.proposal_source == "grammar_fresh"),
                        "k_free": cand.total_fitted_dof,
                        "concept_override": new_cn,
                        "supersedes_concept_id": supersedes_cid,
                        "wormhole_concept_id": mint_id,
                        "wormhole_morphism": "anchor_grounding",
                    }

        # Local residual extension over an existing shared concept (e.g. Event 5 on A_exc) -> does NOT mutate ConceptNode!
        use_cid, local_residual = resolve_shared_residual(cand, use_cid)
        br = {
            "feature_names": cand.feature_names,
            "role_map": cand.role_map,
            "fragment_ast": cand.fragment_ast,
            "expanded_ast": cand.expanded_ast,
            "local_residual_ast": local_residual,
            "expression": cand.expression,
            "expanded_expression": cand.expanded_expression,
            "shared_id": use_cid,
            "template_id": cand.template_id,
            "template_version": cand.template_version,
            "source_provenance_ids": source_ids,
            "donor_provenance_ids": source_ids if cross_domain_donor else frozenset(),
            "donor_prior_key": donor.prior_key if cross_domain_donor else None,
            "donor_receipt_sha256": donor.prior_receipt_sha256 if cross_domain_donor else None,
            "donor_concept_id": donor.concept_id if cross_domain_donor and donor.prior_key is not None else None,
            "relation_id": cand.relation_id,
            "local_param_names": cand.new_param_names,
            "expanded_param_names": cand.expanded_param_names,
            "params": params_q,
            "param_bounds": bounds_q,
            "rho_value": None,
            "scope_guard": cand.scope_guard,
        }
        j_tot, m_b, d_b, rmse = self._score_candidate_full_mdl(dom, [br], x_train, y_train, s_o, ev_ledger)
        return {
            "branches": [br],
            "rmse": rmse,
            "total_bits": j_tot,
            "model_bits": m_b,
            "data_bits": d_b,
            "used_symbolic_search": (cand.proposal_source == "grammar_fresh"),
            "k_free": cand.total_fitted_dof,
            "concept_override": None,
            "supersedes_concept_id": None,
            "wormhole_concept_id": use_cid,
            "wormhole_morphism": "local_extension",
        }

    def _propagate_sublated_concept_across_blanket(
        self,
        source_domain: str,
        old_concept: ConceptNode,
        new_concept: ConceptNode,
        blanket_domains: set[str],
        ev_ledger: U5ResourceLedger,
        *,
        old_source_branch: Mapping[str, Any] | None = None,
        new_source_branch: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Selective Blanket Retroactive Propagation (`Event 4 -> Event 2 sibling`).

        Only linked siblings participate. Trial-link updates preserve prediction-only
        permission and are recorded separately from validated propagation.
        """
        propagated: list[dict[str, Any]] = []
        if not donor_has_authority(
            self.prior_registry, new_concept.template_id, new_concept.prior_key,
            new_concept.verified_non_prior, new_concept.prior_receipt_sha256,
            template_version=new_concept.template_version,
        ):
            return propagated
        old_source = old_source_branch or {}
        new_source = new_source_branch or {}
        old_params = old_source.get("params", {})
        new_params = new_source.get("params", {})
        old_source_roles = {feature: role for role, feature in old_source.get("role_map", {}).items()}
        target_siblings = sorted(
            (d for d in blanket_domains if d != source_domain),
            key=lambda d: (self.domain_first_seen_order.get(d, 0), d),
        )
        for sib_dom in target_siblings:
            sib_nids = self.active_domain_node_ids.get(sib_dom, [])
            if len(sib_nids) != 1:
                continue
            sib_node = self.theory_nodes[sib_nids[0]]
            # An EB branch has a dependency edge but executes its own parameter vector.
            if sib_node.concept_id not in (None, old_concept.concept_id):
                continue

            wh_match = self.wormholes.get(sib_node.wormhole_id) if sib_node.wormhole_id else None
            if (
                wh_match is None or wh_match.source_domain != source_domain or wh_match.target_domain != sib_dom
                or wh_match.concept_id != old_concept.concept_id
                or wh_match.status not in ("validated", "trial_link")
            ):
                continue
            trial_link = wh_match.status == "trial_link"
            if (not trial_link or new_concept.template_id is None) and ev_ledger.verify_count >= self.budget.max_verifies_per_event:
                continue

            sib_obs_list = [o for o in self.domain_train_observations.get(sib_dom, ()) if o.feature_names == sib_node.feature_names]
            if not sib_obs_list:
                continue
            x_sib = np.vstack([np.asarray(o.x_rows, dtype=float) for o in sib_obs_list])
            y_sib = np.concatenate([np.asarray(o.y_values, dtype=float) for o in sib_obs_list])
            tol_sib = float(sib_obs_list[-1].tolerance)
            n_sib = int(y_sib.shape[0])
            sibling_guard = sib_node.scope_guard
            sibling_public = self.domain_observations.get(sib_dom, ())
            sibling_ids = observation_provenance_ids((*sib_obs_list, *sibling_public))
            source_ids = donor_provenance_ids(
                self.prior_registry, new_concept.prior_key,
                new_concept.provenance_evidence_ids, new_concept.prior_receipt_sha256,
            )
            if source_ids & sibling_ids:
                continue
            assessment_min = max(self.budget.assessment_min_batch_rows, DEFAULT_U5_BUDGET.assessment_min_batch_rows)
            assessment = []
            if new_concept.template_id is not None:
                for observation in sibling_public:
                    if observation.feature_names != sib_node.feature_names:
                        continue
                    train, x, y = deterministic_assessment_split(
                        observation, min_batch_rows=assessment_min, holdout_frac=self.budget.assessment_holdout_frac,
                    )
                    if len(y):
                        ids = assessment_evidence_ids(
                            observation, train, min_batch_rows=assessment_min,
                            holdout_frac=self.budget.assessment_holdout_frac,
                        )
                        assessment.append((x, y, ids))
                if (trial_link and assessment) or (not trial_link and not assessment):
                    continue  # Validated edges need assessment; trial links stay prediction-only.
            assessed_x = np.vstack([x for x, _, _ in assessment]) if assessment else x_sib[:0]
            assessed_y = np.concatenate([y for _, y, _ in assessment]) if assessment else y_sib[:0]
            assessment_ids = tuple(rid for _, _, ids in assessment for rid in ids)
            support_x = np.vstack((x_sib, assessed_x))
            c_roles = new_concept.input_roles
            role_pairs = zip(c_roles, old_concept.input_roles)
            new_rmap_sib = {}
            for new_role, old_role in role_pairs:
                new_feature = new_source.get("role_map", {}).get(new_role)
                corresponding_old_role = old_source_roles.get(new_feature, old_role)
                new_rmap_sib[new_role] = wh_match.role_map.get(corresponding_old_role)
            if len(new_rmap_sib) != len(c_roles) or any(field not in sib_node.feature_names for field in new_rmap_sib.values()):
                continue
            call_args = [
                make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var(c_roles[0])))
                if i == 0
                else make_var(c_roles[i])
                for i in range(len(c_roles))
            ]
            wrap_slot = make_binary(
                "add",
                make_binary("mul", make_param("loc_a"), make_macro_call(new_concept.concept_id, *call_args)),
                make_param("loc_c"),
            )
            dom_frag_sib = substitute_ast_vars(wrap_slot, {slot: make_var(fn) for slot, fn in new_rmap_sib.items()})
            exp_ast_sib = expand_macro_ast(dom_frag_sib, {new_concept.concept_id: (c_roles, new_concept.body_ast)})

            prev_s = float(wh_match.gauge_params.get("loc_s", sib_node.params.get("loc_s", 1.0)))
            prev_a = float(wh_match.gauge_params.get("loc_a", sib_node.params.get("loc_a", 1.0)))
            prev_c = float(wh_match.gauge_params.get("loc_c", sib_node.params.get("loc_c", 0.0)))

            # Compose the previously validated sibling map with the source's gauge change.
            source_s = float(old_params.get("loc_s", 1.0))
            source_a = float(old_params.get("loc_a", 1.0))
            if source_s <= 0.0 or abs(source_a) < 1e-8:
                continue
            mapped_s = prev_s * float(new_params.get("loc_s", 1.0)) / source_s
            mapped_a = prev_a * float(new_params.get("loc_a", 1.0)) / source_a
            mapped_c = prev_c + (prev_a / source_a) * (
                float(new_params.get("loc_c", 0.0)) - float(old_params.get("loc_c", 0.0))
            )
            fitted_sib: CandidateProposalIR | None = None
            best_branch: dict[str, Any] | None = None
            best_rmse = math.inf
            for sib_mode, loc_free_sib, frz_extra_sib in (
                ("align2", ("loc_a", "loc_c"), {"loc_s": mapped_s}),
                ("align3", ("loc_s", "loc_a", "loc_c"), {}),
            ):
                if sib_mode == "align3" and (n_sib < 4 or (n_sib < 6 and fitted_sib is not None and best_rmse <= 0.5 * tol_sib)):
                    break
                if sib_mode == "align2" and not 0.35 <= mapped_s <= 2.5:
                    continue
                if trial_link and new_concept.template_id is not None and n_sib < len(loc_free_sib) + 2:
                    continue
                if (
                    ev_ledger.solve_count >= self.budget.max_solves_per_event
                    or ev_ledger.refit_count >= self.budget.max_refits_per_event
                    or not candidate_evals_available(ev_ledger, self.budget, 2)
                ):
                    break
                cand_sib = CandidateProposalIR(
                    candidate_id=f"blanket_{sib_mode}_{sib_dom}_{new_concept.concept_id}",
                    proposal_source="shared_concept",
                    domain=sib_dom,
                    feature_names=sib_node.feature_names,
                    role_map=new_rmap_sib,
                    fragment_ast=dom_frag_sib,
                    expanded_ast=exp_ast_sib,
                    expression=ast_to_expression(dom_frag_sib),
                    expanded_expression=ast_to_expression(exp_ast_sib),
                    shared_id=new_concept.concept_id,
                    template_id=new_concept.template_id,
                    template_version=new_concept.template_version,
                    relation_id=sib_node.relation_id,
                    shared_param_names=new_concept.param_names,
                    new_param_names=loc_free_sib,
                    expanded_param_names=(*new_concept.param_names, "loc_s", "loc_a", "loc_c"),
                    param_bounds={
                        **new_concept.param_bounds,
                        "loc_s": (0.35, 2.5),
                        "loc_a": (-15.0, 15.0),
                        "loc_c": (-10.0, 10.0),
                    },
                    param_init={**new_concept.params, "loc_s": mapped_s, "loc_a": mapped_a, "loc_c": mapped_c},
                    frozen_params={**new_concept.params, **frz_extra_sib},
                    additive_term_count=2,
                    max_term_depth=3,
                )
                cand_fit = fit_and_score_proposal_candidate(
                    cand_sib,
                    x_sib,
                    y_sib,
                    tol_sib,
                    budget=self.budget,
                    ledger=ev_ledger,
                    is_refit=True,
                )
                if cand_fit is None:
                    continue
                branch = {
                    "feature_names": cand_fit.feature_names, "role_map": cand_fit.role_map,
                    "fragment_ast": cand_fit.fragment_ast, "expanded_ast": cand_fit.expanded_ast,
                    "shared_id": new_concept.concept_id, "template_id": new_concept.template_id,
                    "template_version": new_concept.template_version, "scope_guard": sibling_guard,
                    "expanded_param_names": cand_fit.expanded_param_names, "params": cand_fit.fitted_params,
                    "param_bounds": cand_fit.param_bounds, "rho_value": 1.0,
                    "k_free": len(loc_free_sib), "source_provenance_ids": source_ids,
                    "donor_provenance_ids": source_ids,
                    "donor_prior_key": new_concept.prior_key,
                    "donor_receipt_sha256": new_concept.prior_receipt_sha256,
                    "posterior_mean": tuple(new_concept.prior_mean[p] for p in new_concept.param_names),
                    "posterior_prec_sqrt": new_concept.prior_precision_sqrt,
                    "precision_kind": new_concept.precision_kind,
                    "precision_valid": new_concept.precision_valid,
                    "precision_fallback_reason": new_concept.precision_fallback_reason,
                }
                s_o_sib = max(NOISE_SCALE_TO_TOL_RATIO * max(tol_sib, 1e-6), 1e-6)
                _, _, _, sibling_rmse = self._score_candidate_full_mdl(
                    sib_dom, [branch], x_sib, y_sib, s_o_sib, ev_ledger,
                )
                if sibling_rmse < best_rmse:
                    fitted_sib, best_branch, best_rmse = cand_fit, branch, sibling_rmse

            sib_rob_err = best_rmse
            if fitted_sib is not None and best_branch is not None and n_sib >= 4:
                y_sib_p = self._candidate_prediction(
                    sib_dom, [best_branch], x_sib, ledger=ev_ledger, for_residuals=True,
                )
                if np.all(np.isfinite(y_sib_p)):
                    sib_rob_err = robust_residual_scale(y_sib - y_sib_p)

            abundant_sib_ok = True
            if fitted_sib is not None and sib_rob_err <= 1.25 * tol_sib and n_sib >= 10:
                y_old_sib = self._candidate_prediction(
                    sib_dom, [sib_node.to_branch_dict()], x_sib, ledger=ev_ledger, for_residuals=True,
                )
                old_sib_rob = robust_residual_scale(y_sib - y_old_sib) if np.all(np.isfinite(y_old_sib)) else float("inf")
                abundant_sib_ok = bool(
                    sib_rob_err <= old_sib_rob - 0.05 * tol_sib
                    or (old_sib_rob <= 0.5 * tol_sib and sib_rob_err <= old_sib_rob + 1e-6)
                )

            if fitted_sib is not None and sib_rob_err <= 1.25 * tol_sib and abundant_sib_ok:
                best_ir = self._candidate_model_ir(sib_dom, [best_branch])
                wire_idx = domain_wire_index(sib_dom, self.domain_first_seen_order)
                if best_branch["template_id"]:
                    if not authorize_prior_candidate(
                        self.prior_registry, sib_dom, [best_branch], best_ir, self.effective_prior_pkg, wire_idx,
                        assessed_x, assessed_y, support_x, assessment_ids,
                        sibling_ids, tol_sib, ev_ledger, self.budget, best_branch["k_free"],
                        allow_trial=trial_link,
                    ):
                        continue
                else:
                    ev_ledger.verify_count += 1
                    best_branch.update(permission_state="learned_non_prior", target_authority=True)
                certified = bool(
                    not trial_link and best_rmse <= tol_sib and closure_authorized(
                        self.prior_registry, sib_dom, [best_branch], best_ir, self.effective_prior_pkg,
                        wire_idx, support_x, established_non_prior=False,
                        k_free=best_branch["k_free"], ledger=ev_ledger,
                    )
                )
                self._archive_active_domain_snapshot(sib_dom)
                sib_node.status = "limiting_case"
                new_nid = f"tn_{self._node_seq:03d}"
                self._node_seq += 1
                upgraded_node = TheoryNode(
                    node_id=new_nid,
                    domain=sib_dom,
                    feature_names=sib_node.feature_names,
                    version=sib_node.version + 1,
                    status="active",
                    parent_node_ids=(sib_node.node_id,),
                    child_node_ids=[],
                    limiting_case_of=sib_node.node_id,
                    scope_guard=sibling_guard,
                    concept_id=new_concept.concept_id,
                    template_id=new_concept.template_id,
                    template_version=new_concept.template_version,
                    prior_receipt_sha256=best_branch.get("prior_receipt_sha256"),
                    prior_execution_sha256=best_branch.get("prior_execution_sha256"),
                    permission_state=best_branch["permission_state"],
                    target_authority=best_branch["target_authority"],
                    donor_prior_key=best_branch["donor_prior_key"],
                    donor_receipt_sha256=best_branch["donor_receipt_sha256"],
                    donor_provenance_ids=source_ids,
                    source_provenance_ids=source_ids | sibling_ids,
                    k_free=best_branch["k_free"],
                    relation_id=sib_node.relation_id,
                    wormhole_id=wh_match.wormhole_id,
                    role_map=dict(new_rmap_sib),
                    fragment_ast=dom_frag_sib,
                    expanded_ast=exp_ast_sib,
                    local_residual_ast=None,
                    expression=fitted_sib.expression,
                    expanded_expression=fitted_sib.expanded_expression,
                    local_param_names=fitted_sib.new_param_names,
                    expanded_param_names=fitted_sib.expanded_param_names,
                    params=dict(fitted_sib.fitted_params),
                    param_bounds=dict(fitted_sib.param_bounds),
                    rho_value=1.0,
                    certified_closure=certified,
                    precision_kind=best_branch["precision_kind"],
                    precision_valid=best_branch["precision_valid"],
                    precision_fallback_reason=best_branch["precision_fallback_reason"],
                    posterior_prec_sqrt=best_branch["posterior_prec_sqrt"],
                )
                sib_node.child_node_ids.append(new_nid)
                self.theory_nodes[new_nid] = upgraded_node
                self.active_domain_node_ids[sib_dom] = [new_nid]
                self.abstained_domains.discard(sib_dom)
                wh_match.concept_id = new_concept.concept_id
                wh_match.role_map = dict(new_rmap_sib)
                wh_match.gauge_params = {
                    "loc_s": float(fitted_sib.fitted_params.get("loc_s", 1.0)),
                    "loc_a": float(fitted_sib.fitted_params.get("loc_a", 1.0)),
                    "loc_c": float(fitted_sib.fitted_params.get("loc_c", 0.0)),
                }
                wh_match.version += 1
                new_concept.dependent_domain_ids.add(sib_dom)
                rec_prop = {
                    "source_domain": source_domain,
                    "target_sibling_domain": sib_dom,
                    "old_concept_id": old_concept.concept_id,
                    "new_concept_id": new_concept.concept_id,
                    "sibling_low_field_rmse": best_rmse,
                    "certified_closure": certified,
                }
                if trial_link:
                    self.trial_propagations.append(rec_prop)
                else:
                    self.retroactive_propagations.append(rec_prop)
                    propagated.append(rec_prop)
        return propagated

    def _apply_step_deployment_state(self, dom: str, out: dict[str, Any]) -> dict[str, Any]:
        """Synchronize per-domain abstention readout state with the returned step action."""
        key = str(dom)
        if out.get("action") == "abstain":
            self.abstained_domains.add(key)
        else:
            self.abstained_domains.discard(key)
        return out

    def _step_single_observation(
        self,
        obs: WorldObservation,
        ev_ledger: U5ResourceLedger,
        *,
        common_bank: ProposerResult | None = None,
    ) -> dict[str, Any]:
        out = self._step_single_observation_impl(obs, ev_ledger, common_bank=common_bank)
        return self._apply_step_deployment_state(obs.domain, out)

    def _step_single_observation_impl(
        self,
        obs: WorldObservation,
        ev_ledger: U5ResourceLedger,
        *,
        common_bank: ProposerResult | None = None,
    ) -> dict[str, Any]:
        validate_public_prefix_zero_leakage([obs], None, self.effective_prior_pkg)
        if self.oracle is not None and hasattr(self.oracle, "reveal_observation"):
            self.oracle.reveal_observation(obs)

        dom = obs.domain
        fnames = obs.feature_names
        tol = float(obs.tolerance)
        s_o = max(NOISE_SCALE_TO_TOL_RATIO * max(tol, 1e-6), 1e-6)
        assessment_min = max(self.budget.assessment_min_batch_rows, DEFAULT_U5_BUDGET.assessment_min_batch_rows)
        train_obs, assess_x, assess_y = deterministic_assessment_split(
            obs, min_batch_rows=assessment_min,
            holdout_frac=self.budget.assessment_holdout_frac,
        )
        x_batch = np.asarray(train_obs.x_rows, dtype=float)
        y_batch = np.asarray(train_obs.y_values, dtype=float)
        evidence_ids = assessment_evidence_ids(
            obs, train_obs,
            min_batch_rows=assessment_min,
            holdout_frac=self.budget.assessment_holdout_frac,
        )

        if dom not in self.domain_first_seen_order:
            self.domain_first_seen_order[dom] = len(self.domain_first_seen_order)

        inc_nids = list(self.active_domain_node_ids.get(dom, ()))
        inc_branches = [self.theory_nodes[nid].to_branch_dict() for nid in inc_nids]
        inc_concept_id = self.theory_nodes[inc_nids[0]].concept_id if len(inc_nids) == 1 else None

        # Snapshot pre-edit Execution Closures on ALL other active domains (Prop 3 Noninterference!)
        pre_closures_all_other = {
            other_d: self.blanket.execution_closure_digest(self, other_d, ledger=ev_ledger)
            for other_d in self.active_domains()
            if other_d != dom
        }

        has_incumbent = bool(
            inc_branches and tuple(inc_branches[0]["feature_names"]) == fnames
            and all(prior_branch_has_authority(self.prior_registry, branch, dom) for branch in inc_branches)
        )

        self.public_history.append(obs)
        self.domain_observations.setdefault(dom, []).append(obs)
        previous_dom_observations = self.domain_observations[dom][:-1]
        self.train_history.append(train_obs)
        self.domain_train_observations.setdefault(dom, []).append(train_obs)

        if not candidate_evals_available(ev_ledger, self.budget):
            return budget_fallback(
                dom, ev_ledger, has_incumbent,
                invoked_proposer=(common_bank is not None),
                exhausted=True,
                search_truncated=(
                    bool(common_bank.truncated_by_budget) or bool(common_bank.candidates)
                    if common_bank is not None else True
                ),
                unvisited_skeleton_count=int(common_bank.unvisited_skeleton_count) if common_bank is not None else 0,
            )
        if has_incumbent and len(y_batch) and common_bank is None:
            ev_ledger.candidate_eval_count += 1
            pred_inc = self.predict_domain_detailed(dom, fnames, x_batch)
            if pred_inc["status"] == "valid":
                residuals = y_batch - pred_inc["predictions"]
                inc_rmse = float(np.sqrt(np.mean(residuals ** 2)))
                coherence = check_regional_coherence_equivariant(x_batch, y_batch, residuals, fnames, tol)
                has_untested_rel = bool(
                    self.effective_prior_pkg is not None
                    and len(y_batch) >= 12
                    and any(
                        rel.target_domain_hint == dom
                        and not self.prior_registry.is_relation_revoked(rel.relation_id)
                        and str(inc_branches[-1].get("template_id") or "") not in {
                            rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])
                        }
                        for rel in self.effective_prior_pkg.relations
                    )
                )
                if inc_rmse <= 0.85 * tol and not coherence.get("triggered") and not has_untested_rel:
                    certified = closure_authorized(
                        self.prior_registry, dom, inc_branches,
                        self.to_canonical_model_ir(), self.effective_prior_pkg,
                        self.domain_first_seen_order.get(dom, 0),
                        np.vstack((x_batch, assess_x)),
                        established_non_prior=True, ledger=ev_ledger,
                    )
                    for nid in inc_nids:
                        self.theory_nodes[nid].certified_closure = certified
                    record_zero_work_reuse(ev_ledger)
                    return {"domain": dom, "action": "cache_reuse", "rmse": inc_rmse, "certified_closure": certified}
        if common_bank is None:
            archived = self._try_historical_domain_reuse(
                dom, fnames, x_batch, y_batch, tol, ev_ledger,
                x_support=np.vstack((x_batch, assess_x)),
            )
            if archived is not None:
                return archived

        dom_train_list = [o for o in self.domain_train_observations[dom] if o.feature_names == fnames]
        x_train = np.vstack([np.asarray(o.x_rows, dtype=float) for o in dom_train_list])
        y_train = np.concatenate([np.asarray(o.y_values, dtype=float) for o in dom_train_list])
        row_ev_ids: set[str] = set()
        for o in dom_train_list:
            row_ev_ids.add(o.evidence_id)
            for rid in (o.observable_context.get("row_evidence_ids") or ()):
                row_ev_ids.add(str(rid))
        train_ev_ids = frozenset(row_ev_ids)
        all_dom_ev_ids: set[str] = set(train_ev_ids)
        all_dom_ev_ids.add(obs.evidence_id)
        for rid in evidence_ids:
            all_dom_ev_ids.add(str(rid))
        for o in self.domain_observations[dom]:
            all_dom_ev_ids.add(o.evidence_id)
            for rid in (o.observable_context.get("row_evidence_ids") or ()):
                all_dom_ev_ids.add(str(rid))
        target_ev_ids = frozenset(all_dom_ev_ids)
        target_x = np.vstack((x_train, assess_x))

        scored_pool: list[dict[str, Any]] = []
        solve_capped: list[bool] = []
        inc_residuals_tr: np.ndarray | None = None
        rmse_inc_tr: float = float("inf")

        # Retain a valid incumbent as the only eligible exhaustion fallback.
        if has_incumbent and candidate_evals_available(ev_ledger, self.budget):
            j_inc, m_inc, d_inc, rmse_inc_tr = self._score_candidate_full_mdl(dom, inc_branches, x_train, y_train, s_o, ev_ledger)
            if math.isfinite(j_inc):
                inc_residuals_tr = y_train - self._candidate_prediction(
                    dom, inc_branches, x_train, ledger=ev_ledger, for_residuals=True,
                )
                scored_pool.append(
                    {
                        "branches": inc_branches,
                        "concept_override": None,
                        "supersedes_concept_id": None,
                        "wormhole_concept_id": inc_concept_id,
                        "wormhole_morphism": "incumbent_keep",
                        "rmse": rmse_inc_tr,
                        "total_bits": j_inc,
                        "model_bits": m_inc,
                        "data_bits": d_inc,
                        "used_symbolic_search": False,
                        "k_free": max(int(branch.get("k_free", 0)) for branch in inc_branches),
                        "is_incumbent": True,
                    }
                )

        # 3. Concept & Limiting-Case Genealogy Transfer + EB Shrinkage
        transfer_cands = self._try_concept_and_limiting_transfer(
            dom, fnames, x_train, y_train, tol, s_o, target_ev_ids, ev_ledger,
            exhaustion_flag=solve_capped,
        )
        scored_pool.extend(transfer_cands)

        can_assess_prior = len(assess_y) >= 2 and ev_ledger.verify_count < self.budget.max_verifies_per_event
        best_transfer_rmse = min(
            (c["rmse"] for c in scored_pool if can_assess_prior or all(
                prior_branch_has_authority(self.prior_registry, branch, dom)
                or (len(assess_y) < 2 and prior_trial_candidate_eligible(
                    self.prior_registry, branch, dom, target_ev_ids, len(target_x), int(c["k_free"]),
                ))
                for branch in c["branches"]
            )),
            default=math.inf,
        )

        # 4. Shared Proposer (Mode A common bank or Mode B online search)
        invoked_proposer = False
        proposer_exhausted = False
        proposer_truncated = False
        proposer_unvisited = 0
        prop_candidates: Sequence[CandidateProposalIR] = ()
        if common_bank is not None:
            invoked_proposer = True
            if common_bank.budget_exhausted or common_bank.truncated_by_budget:
                proposer_exhausted = True
                proposer_truncated = bool(common_bank.truncated_by_budget)
                proposer_unvisited = int(common_bank.unvisited_skeleton_count)
                if not common_bank.candidates or not candidate_evals_available(ev_ledger, self.budget):
                    if common_bank.candidates and not candidate_evals_available(ev_ledger, self.budget):
                        proposer_truncated = True
                    return budget_fallback(
                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
                        exhausted=True, search_truncated=proposer_truncated,
                        unvisited_skeleton_count=proposer_unvisited,
                    )
            prop_candidates = common_bank.candidates
        elif best_transfer_rmse > 0.72 * tol:
            if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget):
                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, exhausted=True, search_truncated=True)
            invoked_proposer = True
            prop_res = propose(
                public_prefix=self.train_history,
                neutral_state=self._build_neutral_proposer_state(dom, target_ev_ids),
                prior_ir=self.effective_prior_pkg,
                budget=self.budget,
                ledger=ev_ledger,
            )
            if prop_res.budget_exhausted or prop_res.truncated_by_budget:
                proposer_exhausted = True
                proposer_truncated = bool(prop_res.truncated_by_budget)
                proposer_unvisited = int(prop_res.unvisited_skeleton_count)
                if not prop_res.candidates or not candidate_evals_available(ev_ledger, self.budget):
                    if prop_res.candidates and not candidate_evals_available(ev_ledger, self.budget):
                        proposer_truncated = True
                    return budget_fallback(
                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
                        exhausted=True, search_truncated=proposer_truncated,
                        unvisited_skeleton_count=proposer_unvisited,
                    )
            prop_candidates = prop_res.candidates

        for pc in prop_candidates:
            if not candidate_evals_available(ev_ledger, self.budget):
                proposer_exhausted = True
                proposer_truncated = True
                if scored_pool:
                    break
                return budget_fallback(
                    dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=invoked_proposer,
                    exhausted=True, search_truncated=True, unvisited_skeleton_count=proposer_unvisited,
                )
            if self.is_rigid_topdown and self.effective_prior_pkg is not None and pc.proposal_source != "prior_template":
                has_prior_pc = any(p.proposal_source == "prior_template" for p in prop_candidates)
                if has_prior_pc:
                    continue
            mat_c = self._materialize_proposer_candidate(
                dom, pc, x_train, y_train, s_o, target_ev_ids, ev_ledger, inc_concept_id
            )
            scored_pool.append(mat_c)

        # 4b. Scoped Child Carving when unified 1-branch models still leave a regional anomaly (`Event 5` / `Event 10`)
        best_unified_rmse = min((c["rmse"] for c in scored_pool), default=float("inf"))
        if (
            best_unified_rmse > 0.85 * tol and ev_ledger.solve_count < self.budget.max_solves_per_event
            and candidate_evals_available(ev_ledger, self.budget, 3)
        ):
            base_for_split: list[dict[str, Any]] | None = None
            res_for_split: np.ndarray | None = None
            if inc_branches and inc_residuals_tr is not None:
                base_for_split = inc_branches
                res_for_split = inc_residuals_tr
            elif transfer_cands:
                best_tc = min(transfer_cands, key=lambda c: c["total_bits"])
                base_for_split = best_tc["branches"]
                y_tc = self._candidate_prediction(dom, base_for_split, x_train, ledger=ev_ledger, for_residuals=True)
                res_for_split = y_train - y_tc
            if base_for_split is not None and res_for_split is not None:
                child_cand = self._try_scoped_child_carving(
                    dom, base_for_split, fnames, x_train, y_train, res_for_split, tol, s_o, ev_ledger, target_ev_ids
                )
                if child_cand is not None:
                    if child_cand.get("budget_exhausted"):
                        proposer_exhausted = True
                        if child_cand.get("truncated_by_budget"):
                            proposer_truncated = True
                        proposer_unvisited += int(child_cand.get("unvisited_skeleton_count", 0))
                        if not scored_pool:
                            return budget_fallback(
                                dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
                                exhausted=True, search_truncated=proposer_truncated,
                                unvisited_skeleton_count=proposer_unvisited,
                            )
                    else:
                        if child_cand.get("sub_budget_exhausted"):
                            proposer_exhausted = True
                        if child_cand.get("sub_search_truncated"):
                            proposer_truncated = True
                        proposer_unvisited += int(child_cand.get("sub_unvisited_skeleton_count", 0))
                        scored_pool.append(child_cand)

        # Optional Active Query Disambiguation on scarce underdetermined episodes
        used_active_query = False
        if (
            len(y_train) <= 4
            and self.oracle is not None
            and len(scored_pool) >= 2
            and ev_ledger.solve_count + 2 <= self.budget.max_solves_per_event
            and candidate_evals_available(ev_ledger, self.budget, 2 + len(scored_pool))
        ):
            rem_calls = (
                self.oracle.remaining_calls
                if hasattr(self.oracle, "remaining_calls")
                else (self.budget.max_active_queries_per_lineage - self.ledger.active_query_calls - ev_ledger.active_query_calls)
            )
            rem_rows = (
                self.oracle.remaining_rows
                if hasattr(self.oracle, "remaining_rows")
                else (self.budget.max_active_query_rows_per_lineage - self.ledger.active_query_rows - ev_ledger.active_query_rows)
            )
            if rem_calls >= 1 and rem_rows >= 2:
                top2 = sorted(scored_pool, key=lambda c: c["total_bits"])[:2]
                if top2[0]["rmse"] <= tol and top2[1]["rmse"] <= tol:
                    try:
                        n_q = min(2, int(self.budget.max_points_per_query_call), int(rem_rows))
                        x_min = np.min(x_train, axis=0)
                        x_max = np.max(x_train, axis=0)
                        cand_q = np.vstack([x_min + alpha * (x_max - x_min) for alpha in (0.10, 0.35, 0.65, 0.90, 1.05)])
                        p0_q, p1_q = (
                            self._candidate_prediction(dom, item["branches"], cand_q, item["concept_override"], ledger=ev_ledger)
                            for item in top2
                        )
                        diffs_q = np.abs(p0_q - p1_q)
                        diffs_q = np.where(np.isfinite(diffs_q), diffs_q, 0.0)
                        top_q_idx = sorted(range(len(diffs_q)), key=lambda idx_q: (-float(diffs_q[idx_q]), idx_q))[:n_q]
                        q_mat = cand_q[top_q_idx]
                        needs_scale_support = any(
                            int(item.get("k_free", 0)) > len(y_train) - 2
                            and item["branches"][-1].get("shared_id") is not None
                            and abs(float((item["branches"][-1].get("params") or {}).get("loc_s", 1.0)) - 1.0) > 0.05
                            for item in top2
                        )
                        if float(np.max(diffs_q)) > 1.5 * tol or needs_scale_support:
                            q_ids: tuple[str, ...] = ()
                            if hasattr(self.oracle, "query"):
                                pre_c = self.ledger.active_query_calls
                                y_q_arr, q_ids = self.oracle.query(dom, q_mat)
                                # Avoid double-counting if oracle shares self.ledger directly
                                if self.ledger.active_query_calls == pre_c:
                                    ev_ledger.active_query_calls += 1
                                    ev_ledger.active_query_rows += n_q
                                y_q = [float(v) for v in y_q_arr]
                            else:
                                q_rows_t = [tuple(float(v) for v in r) for r in q_mat]
                                y_q = self.oracle(dom, fnames, q_rows_t, False, None)
                                ev_ledger.active_query_calls += 1
                                ev_ledger.active_query_rows += n_q
                            used_active_query = True
                            q_obs = WorldObservation(
                                evidence_id=f"{obs.evidence_id}_aq",
                                step_index=obs.step_index,
                                domain=dom,
                                feature_names=fnames,
                                x_rows=tuple(tuple(float(v) for v in r) for r in q_mat),
                                y_values=tuple(float(v) for v in y_q),
                                tolerance=tol,
                                observable_context={"row_evidence_ids": list(q_ids)} if q_ids else {},
                            )
                            self.domain_observations[dom].append(q_obs)
                            self.domain_train_observations[dom].append(q_obs)
                            x_train = np.vstack([x_train, q_mat])
                            y_train = np.concatenate([y_train, np.asarray(y_q, dtype=float)])
                            target_x = np.vstack((target_x, q_mat))
                            train_ev_ids |= observation_provenance_ids((q_obs,))
                            target_ev_ids |= observation_provenance_ids((q_obs,))
                            for item in scored_pool:
                                j_new, m_new, d_new, rmse_new = self._score_candidate_full_mdl(
                                    dom, item["branches"], x_train, y_train, s_o, ev_ledger, concept_override=item["concept_override"]
                                )
                                item["total_bits"], item["model_bits"], item["data_bits"], item["rmse"] = j_new, m_new, d_new, rmse_new
                    except Exception:  # noqa: BLE001
                        pass

        # Assess a frozen prior candidate strictly from its decoded wire representation before installing it.
        winner = None
        dom_idx = domain_wire_index(dom, self.domain_first_seen_order)
        for candidate in sorted(scored_pool, key=lambda c: (round(c["total_bits"], 6), round(c["rmse"], 8))):
            if not math.isfinite(candidate["total_bits"]):
                continue
            branches = candidate["branches"]
            cand_ir = self._candidate_model_ir(dom, candidate["branches"], candidate["concept_override"])
            if authorize_prior_candidate(
                self.prior_registry, dom, branches,
                cand_ir, self.effective_prior_pkg, dom_idx,
                assess_x, assess_y, target_x, evidence_ids, target_ev_ids, tol, ev_ledger,
                self.budget, int(candidate["k_free"]),
            ):
                winner = candidate
                break
        if winner is None:
            return budget_fallback(
                dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer, used_active_query,
                exhausted=(
                    bool(proposer_exhausted)
                    or bool(proposer_truncated)
                    or bool(solve_capped)
                    or ev_ledger.solve_count >= self.budget.max_solves_per_event
                    or not candidate_evals_available(ev_ledger, self.budget)
                ),
                search_truncated=bool(proposer_truncated),
                unvisited_skeleton_count=proposer_unvisited,
            )

        top_leaf = branches[-1]
        win_tmpl = top_leaf.get("template_id")
        for branch in branches:
            if (
                (key := branch_prior_key(branch, dom, fnames)) is not None
                and prior_branch_has_authority(self.prior_registry, branch, dom)
            ):
                self.verified_template_domains.add((key.template_id, key.version, dom))
        established = bool(winner.get("is_incumbent"))
        win_ir = self._candidate_model_ir(dom, winner["branches"], winner["concept_override"])
        certified_closure = bool(
            not winner["used_symbolic_search"] and not invoked_proposer
            and winner["rmse"] <= tol and closure_authorized(
                self.prior_registry, dom, branches,
                win_ir, self.effective_prior_pkg, dom_idx,
                target_x, established_non_prior=established, k_free=int(winner["k_free"]), ledger=ev_ledger,
            )
        )
        if established:
            for nid in inc_nids:
                self.theory_nodes[nid].certified_closure = certified_closure

        if winner.get("carved_scoped_child"):
            self.scoped_branch_creations += 1

        # Determine exact DynamicRevisionBlanket for this winning edit
        superseded_cid: str | None = winner.get("supersedes_concept_id")
        active_links = {
            node.wormhole_id: self.wormholes[node.wormhole_id]
            for node in self.active_nodes() if node.wormhole_id in self.wormholes
        }
        blanket_domains, protected_domains = self.blanket.compute_blanket(
            dom, superseded_cid, self.concepts, active_links, self.active_domains()
        )

        winner_rob_err = winner["rmse"]
        if len(y_train) >= 12:
            y_win_tr = self._candidate_prediction(
                dom, winner["branches"], x_train, winner["concept_override"], ledger=ev_ledger, for_residuals=True,
            )
            if np.all(np.isfinite(y_win_tr)):
                winner_rob_err = robust_residual_scale(y_train - y_win_tr)

        # Commit ConceptNode update & preserve superseded ancestor as `limiting_case` (Event 4 -> Event 11!)
        old_cn_for_prop: ConceptNode | None = None
        new_cn_for_prop: ConceptNode | None = None
        if winner["concept_override"] is not None:
            new_cn: ConceptNode = winner["concept_override"]
            if superseded_cid and superseded_cid in self.concepts and not self.is_rigid_topdown:
                old_cn = self.concepts[superseded_cid]
                old_cn.status = "limiting_case"
                old_cn_for_prop = old_cn
                new_cn_for_prop = new_cn
            new_cn.prior_key = branch_prior_key(top_leaf, dom, fnames)
            new_cn.prior_receipt_sha256 = top_leaf.get("prior_receipt_sha256")
            new_cn.permission_state = top_leaf["permission_state"]
            if new_cn.prior_key is not None:
                new_cn.provenance_evidence_ids.update(
                    self.prior_registry.get_instance(new_cn.prior_key).source_provenance_ids
                )
            new_cn.verified_non_prior = new_cn.prior_key is None and winner_rob_err <= tol
            self.concepts[new_cn.concept_id] = new_cn
            self._concept_seq = max(self._concept_seq, int(new_cn.mint_seq)) + 1

        # Mark old domain TheoryNodes superseded / limiting_case & create new active TheoryNodes
        if not winner.get("is_incumbent"):
            if inc_nids:
                self._archive_active_domain_snapshot(dom)
            for old_nid in inc_nids:
                self.theory_nodes[old_nid].status = "limiting_case" if superseded_cid else "superseded"

            new_dom_nids: list[str] = []
            parent_ids = tuple(inc_nids[-1:]) if inc_nids else ()
            for br_idx, br in enumerate(winner["branches"]):
                nid = f"tn_{self._node_seq:03d}"
                self._node_seq += 1
                wh_id: str | None = None
                w_cid = br.get("shared_id")
                cn_ref = self.concepts.get(w_cid)
                if cn_ref is not None:
                    cn_ref.dependent_domain_ids.add(dom)
                # The dependency can be real even if EB or a local revision has its own executable shape.
                linked_concept = (
                    cn_ref if cn_ref is not None and cn_ref.anchor_domain != dom
                    else self.concepts.get(br.get("donor_concept_id"))
                )
                if linked_concept is not None and linked_concept.anchor_domain != dom:
                    linked_concept.dependent_domain_ids.add(dom)
                    wh_id = f"wh_{self._wormhole_seq:03d}"
                    self._wormhole_seq += 1
                    self.wormholes[wh_id] = WormholeEdge(
                        wormhole_id=wh_id,
                        source_domain=linked_concept.anchor_domain,
                        target_domain=dom,
                        concept_id=linked_concept.concept_id,
                        relation_id=br.get("relation_id"),
                        morphism_kind=str(winner.get("wormhole_morphism") or "affine_gauge"),
                        role_map=dict(br["role_map"]),
                        gauge_params={
                            "loc_s": float(br["params"].get("loc_s", 1.0)),
                            "loc_a": float(br["params"].get("loc_a", 1.0)),
                            "loc_c": float(br["params"].get("loc_c", 0.0)),
                        },
                        status=(
                            "trial_link"
                            if br["permission_state"] == "trial_grounded"
                            else ("validated" if winner_rob_err <= 1.25 * tol else "candidate")
                        ),
                    )

                tn_new = TheoryNode(
                    node_id=nid,
                    domain=dom,
                    feature_names=fnames,
                    version=(self.theory_nodes[inc_nids[0]].version + 1 if inc_nids else 1),
                    status="active",
                    parent_node_ids=(tuple(new_dom_nids[-1:]) if br_idx > 0 else parent_ids),
                    child_node_ids=[],
                    limiting_case_of=(inc_nids[0] if (inc_nids and superseded_cid and br_idx == 0) else None),
                    scope_guard=tuple(br.get("scope_guard") or ()),
                    concept_id=w_cid,
                    template_id=br.get("template_id"),
                    template_version=br.get("template_version"),
                    k_free=int(br.get("k_free", winner["k_free"])),
                    source_provenance_ids=train_ev_ids | frozenset(br.get("source_provenance_ids") or ()),
                    prior_receipt_sha256=br.get("prior_receipt_sha256"),
                    prior_execution_sha256=br.get("prior_execution_sha256"),
                    permission_state=br.get("permission_state"),
                    target_authority=br.get("target_authority"),
                    donor_prior_key=br.get("donor_prior_key"),
                    donor_receipt_sha256=br.get("donor_receipt_sha256"),
                    donor_provenance_ids=frozenset(br.get("donor_provenance_ids") or ()),
                    relation_id=br.get("relation_id"),
                    wormhole_id=wh_id,
                    role_map=dict(br["role_map"]),
                    fragment_ast=br["fragment_ast"],
                    expanded_ast=br["expanded_ast"],
                    local_residual_ast=br.get("local_residual_ast"),
                    expression=str(br["expression"]),
                    expanded_expression=str(br["expanded_expression"]),
                    local_param_names=tuple(br.get("local_param_names") or ()),
                    expanded_param_names=tuple(br.get("expanded_param_names") or ()),
                    params=dict(br["params"]),
                    param_bounds=dict(br["param_bounds"]),
                    rho_value=br.get("rho_value"),
                    precision_kind=br.get("precision_kind"),
                    precision_valid=br.get("precision_valid", False),
                    precision_fallback_reason=br.get("precision_fallback_reason"),
                    posterior_prec_sqrt=br.get("posterior_prec_sqrt"),
                    eb_laplace_valid=br.get("eb_laplace_valid"),
                    eb_fallback_reason=br.get("eb_fallback_reason"),
                    certified_closure=certified_closure,
                )
                if br_idx > 0 and new_dom_nids:
                    self.theory_nodes[new_dom_nids[-1]].child_node_ids.append(nid)
                self.theory_nodes[nid] = tn_new
                new_dom_nids.append(nid)
            self.active_domain_node_ids[dom] = new_dom_nids
            self.version += 1

        # 6. Selective Blanket Retroactive Propagation (`Event 4 -> Event 2 sibling`)
        propagated_siblings: list[dict[str, Any]] = []
        trial_propagations_before = len(self.trial_propagations)
        if old_cn_for_prop is not None and new_cn_for_prop is not None and not self.is_rigid_topdown:
            propagated_siblings = self._propagate_sublated_concept_across_blanket(
                dom, old_cn_for_prop, new_cn_for_prop, blanket_domains, ev_ledger,
                old_source_branch=inc_branches[-1] if inc_branches else None, new_source_branch=top_leaf,
            )

        # 7. Execution-Closure Noninterference Audit (Prop 3) on ALL Protected Sibling Domains!
        for prot_d in sorted(protected_domains):
            if prot_d in pre_closures_all_other:
                self.noninterference_audit_count += 1
                post_dig = self.blanket.execution_closure_digest(self, prot_d, ledger=ev_ledger)
                if post_dig != pre_closures_all_other[prot_d]:
                    self.sibling_b_noninterference_violations += 1
                    raise AssertionError(
                        f"Execution-closure noninterference violated on protected domain {prot_d!r}!"
                    )

        # Falsification of false relations & garbage priors on abundant domain data (preserving valid limiting priors!)
        # All compared predictors (winner, incumbent, proposed priors, transfers) use aligned `(x_train, y_train)`
        # under the exact same `robust_residual_scale` statistic so identical predictors can never falsify each other.
        if (
            self.effective_prior_pkg is not None
            and (not self.is_rigid_topdown)
            and len(y_train) >= 12
            and winner_rob_err <= 1.25 * tol
        ):
            inc_rob_err_cache: float | None = None
            pc_rob_err_cache: dict[str, float] = {}
            tc_rob_err_cache: dict[int, float] = {}
            # Check relation records explicitly targeting `dom`
            for rel in self.effective_prior_pkg.relations:
                if rel.target_domain_hint != dom or self.prior_registry.is_relation_revoked(rel.relation_id):
                    continue
                rel_tids = {rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])}
                if str(win_tmpl or "") not in rel_tids:
                    fail_cut = max(0.65 * tol, winner_rob_err + 0.35 * tol)
                    inc_used_rel = False
                    if inc_branches and (
                        inc_branches[-1].get("relation_id") == rel.relation_id
                        or inc_branches[-1].get("template_id") in rel_tids
                    ):
                        if inc_rob_err_cache is None:
                            y_inc_tr = self._candidate_prediction(dom, inc_branches, x_train, None, ledger=ev_ledger, for_residuals=True)
                            inc_rob_err_cache = robust_residual_scale(y_train - y_inc_tr) if np.all(np.isfinite(y_inc_tr)) else float("inf")
                        inc_used_rel = inc_rob_err_cache > fail_cut

                    prop_rel_failed = False
                    for pc in prop_candidates:
                        if pc.template_id not in rel_tids:
                            continue
                        if pc.candidate_id not in pc_rob_err_cache:
                            pc_rob_err_cache[pc.candidate_id] = evaluate_candidate_robust_train_error(
                                x_train, y_train, pc.feature_names, pc.expanded_ast, pc.fitted_params, ledger=ev_ledger,
                            )
                        if pc_rob_err_cache[pc.candidate_id] > fail_cut:
                            prop_rel_failed = True
                            break

                    transfer_rel_failed = False
                    if not (inc_used_rel or prop_rel_failed):
                        for tc_idx, tc in enumerate(transfer_cands):
                            if tc["branches"][-1].get("template_id") not in rel_tids:
                                continue
                            if tc_idx not in tc_rob_err_cache:
                                y_tc_tr = self._candidate_prediction(
                                    dom, tc["branches"], x_train, tc["concept_override"], ledger=ev_ledger, for_residuals=True,
                                )
                                tc_rob_err_cache[tc_idx] = (
                                    robust_residual_scale(y_train - y_tc_tr) if np.all(np.isfinite(y_tc_tr)) else float("inf")
                                )
                            if tc_rob_err_cache[tc_idx] > fail_cut:
                                transfer_rel_failed = True
                                break

                    if inc_used_rel or prop_rel_failed or transfer_rel_failed:
                        registry_revoke_relation(
                            self.prior_registry,
                            rel.relation_id,
                            train_ev_ids,
                            reason="falsified_candidate_analogy_on_abundant_batch",
                        )
                        for wh in self.wormholes.values():
                            if wh.relation_id == rel.relation_id and wh.target_domain == dom:
                                wh.status = "revoked"

            _retire_falsified_priors(
                self.prior_registry, prop_candidates, self.verified_template_domains,
                previous_dom_observations, obs, x_batch, train_ev_ids, "falsified_on_initial_domain_support",
                y_batch=y_batch, ledger=ev_ledger,
            )

        if not invoked_proposer:
            ev_ledger.no_external_proposal_events += 1
        if not winner["used_symbolic_search"]:
            ev_ledger.no_symbolic_search_events += 1
        if ev_ledger.solve_count == 0:
            ev_ledger.no_numerical_refit_events += 1
        if not used_active_query:
            ev_ledger.no_active_query_events += 1

        return {
            "domain": dom,
            "action": "incumbent_keep" if established else "updated",
            "rmse": winner["rmse"],
            "total_bits": winner["total_bits"],
            "certified_closure": certified_closure,
            "budget_exhausted": bool(proposer_exhausted or proposer_truncated),
            "search_truncated_by_budget": bool(proposer_truncated),
            "unvisited_skeleton_count": int(proposer_unvisited),
            "retroactive_propagations": propagated_siblings,
            "trial_propagations": self.trial_propagations[trial_propagations_before:],
        }

    def step(
        self,
        obs_or_batch: Any,
        *,
        common_bank: ProposerResult | None = None,
        common_bank_ledger: U5ResourceLedger | None = None,
    ) -> dict[str, Any]:
        """Process one public observation or batch and record per-event budget invariants."""
        start = time.perf_counter()
        obs = coerce_to_world_observation(obs_or_batch, len(self.public_history))
        ev_ledger = U5ResourceLedger()
        if common_bank_ledger is not None:
            ev_ledger.merge_from(common_bank_ledger)
        out = self._step_single_observation(obs, ev_ledger, common_bank=common_bank)
        ev_ledger.assert_invariants(self.budget, per_event=True)
        ev_ledger.wall_ms_total += (time.perf_counter() - start) * 1000.0
        self.event_ledgers.append(ev_ledger)
        self.ledger.merge_from(ev_ledger)
        return {**out, "ledger": ev_ledger.to_dict()}

    def process_event(
        self,
        event: Any,
        *,
        common_banks_by_batch: Sequence[ProposerResult] | None = None,
        common_bank_ledger: U5ResourceLedger | None = None,
    ) -> dict[str, Any]:
        """Process a complete `U5PublicEvent` (1 or more batches) sharing one per-event `U5ResourceLedger`."""
        start = time.perf_counter()
        ev_ledger = U5ResourceLedger()
        if common_bank_ledger is not None:
            ev_ledger.merge_from(common_bank_ledger)
        batch_outputs: list[dict[str, Any]] = []
        for b_idx, batch in enumerate(event.batches):
            obs = coerce_to_world_observation(batch, len(self.public_history))
            cb = common_banks_by_batch[b_idx] if common_banks_by_batch is not None else None
            b_out = self._step_single_observation(obs, ev_ledger, common_bank=cb)
            batch_outputs.append(b_out)
        ev_ledger.assert_invariants(self.budget, per_event=True)
        ev_ledger.wall_ms_total += (time.perf_counter() - start) * 1000.0
        self.event_ledgers.append(ev_ledger)
        self.ledger.merge_from(ev_ledger)
        return {
            "event_idx": int(event.event_idx),
            "batches": batch_outputs,
            "ledger": ev_ledger.to_dict(),
        }
