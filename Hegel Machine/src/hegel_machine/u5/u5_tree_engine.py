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
from typing import Any

import numpy as np

from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation

from .u5_adaptive_flat import (
    _clauses_to_quarantine_guards,
    check_regional_coherence_equivariant,
    compute_exact_data_nll_bits,
    compute_exact_model_bits,
    create_isolated_prior_registry,
    estimate_source_precision_sqrt,
    quantize_decoded_params,
    registry_record_promotion,
    registry_record_retirement,
    registry_record_trial,
    registry_record_unsupported,
    registry_retired_templates_for_domain,
    registry_revoke_relation,
    registry_revoked_relations,
    run_eb_rho_selection,
)
from .u5_prior_quarantine import PriorHeritageRegistry, compute_scope_guard_digest
from .u5_manifest import (
    CERTIFIED_CLOSURE_MIN_BASE,
    DEFAULT_U5_BUDGET,
    GRAMMAR_MAX_EXPANDED_PARAMS,
    NOISE_SCALE_TO_TOL_RATIO,
    PARAM_DEFAULT_BOX,
    PriorHeritagePackage,
    REGIONAL_MIN_POINTS,
    RHO_GRID,
    RHO_GRID_CODE_BITS,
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
        ev_id = str(ev_ids[0]) if ev_ids else f"ev_{obs_or_batch.domain_id}_{step_index}"
        x_arr = np.asarray(obs_or_batch.x_mat, dtype=float)
        y_arr = np.asarray(obs_or_batch.y_obs, dtype=float).reshape(-1)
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
    certified_closure: bool = False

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
            "relation_id": self.relation_id,
            "local_param_names": self.local_param_names,
            "expanded_param_names": self.expanded_param_names,
            "params": dict(self.params),
            "param_bounds": dict(self.param_bounds),
            "rho_value": self.rho_value,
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

    def to_shared_def_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "version": int(self.version),
            "status": self.status,
            "limiting_case_of": self.limiting_case_of,
            "template_id": self.template_id,
            "input_roles": self.input_roles,
            "body_ast": self.body_ast,
            "expression": self.expression,
            "param_names": self.param_names,
            "params": dict(self.params),
            "param_bounds": dict(self.param_bounds),
            "prior_mean": dict(self.prior_mean),
            "prior_precision_sqrt": self.prior_precision_sqrt,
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
    status: str = "validated"  # 'candidate' | 'validated' | 'stale_requires_reverify' | 'revoked'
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
                has_valid_wh = any(
                    wh.target_domain == dep_dom
                    and wh.concept_id == edited_concept_id
                    and wh.status == "validated"
                    for wh in wormholes.values()
                )
                if has_valid_wh:
                    blanket.add(str(dep_dom))
        protected = {str(d) for d in active_domains if str(d) not in blanket}
        return blanket, protected

    @staticmethod
    def execution_closure_digest(engine: "U5TreeEngine", domain: str) -> str:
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
            if wh.target_domain == dom and wh.status == "validated"
        ]

        # Include exact IEEE-754 prediction values on retained inputs of this protected domain
        pred_hex: list[str] = []
        dom_obs = engine.domain_observations.get(dom, ())
        if dom_obs and node_ids:
            fnames = engine.theory_nodes[node_ids[0]].feature_names
            x_blocks = [np.asarray(o.x_rows, dtype=float) for o in dom_obs if o.feature_names == fnames and len(o.x_rows) > 0]
            if x_blocks:
                x_all = np.vstack(x_blocks)
                det = engine.predict_domain_detailed(dom, fnames, x_all)
                if det["status"] == "valid" and det["predictions"] is not None:
                    pred_hex = [float(v).hex() for v in np.asarray(det["predictions"], dtype=float)]

        closure_obj = {
            "domain": dom,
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
        self.verified_template_domains: set[tuple[str, str]] = set()

        self._node_seq: int = 0
        self._concept_seq: int = 0
        self._wormhole_seq: int = 0
        self.version: int = 0

        # Noninterference & diagnostic counters
        self.noninterference_audit_count: int = 0
        self.sibling_b_noninterference_violations: int = 0
        self.retroactive_propagations: list[dict[str, Any]] = []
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
        det_ledger = {k: v for k, v in self.ledger.to_dict().items() if k != "cpu_ms"}
        payload = {
            "canonical_ir": self.to_canonical_model_ir(),
            "n_concepts": len(self.concepts),
            "n_wormholes": len(self.wormholes),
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
        nids = self.active_domain_node_ids.get(dom)
        if not nids:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        f_names = tuple(str(f) for f in feature_names)
        root_node = self.theory_nodes[nids[0]]
        if root_node.feature_names != f_names:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        try:
            x_mat = np.asarray(x_rows, dtype=float)
            if x_mat.ndim == 1:
                x_mat = x_mat.reshape(-1, len(f_names))
            if x_mat.ndim != 2 or x_mat.shape[1] != len(f_names) or (x_mat.size > 0 and not np.all(np.isfinite(x_mat))):
                return {
                    "status": "engine_contract_error",
                    "predictions": None,
                    "certified_closure": False,
                    "error_message": "Invalid input coordinate matrix",
                }
            n_rows = int(x_mat.shape[0])
            cert = all(self.theory_nodes[nid].certified_closure for nid in nids)
            if n_rows == 0:
                return {
                    "status": "valid",
                    "predictions": np.empty(0, dtype=float),
                    "certified_closure": cert,
                    "error_message": "",
                }
            y_pred = np.full(n_rows, np.nan, dtype=float)
            assigned = np.zeros(n_rows, dtype=bool)
            for nid in reversed(nids):
                rem = np.flatnonzero(~assigned)
                if rem.size == 0:
                    break
                tn = self.theory_nodes[nid]
                mask = evaluate_scope_guard_clauses(tn.scope_guard, f_names, x_mat[rem], tn.role_map)
                hit_rows = rem[mask]
                if hit_rows.size > 0:
                    f_env = {fname: x_mat[hit_rows, idx] for idx, fname in enumerate(f_names)}
                    vals = evaluate_grammar_ast(tn.expanded_ast, f_env, tn.params, n_rows=int(hit_rows.size))
                    y_pred[hit_rows] = vals
                    assigned[hit_rows] = True
            if not assigned.all():
                return {
                    "status": "abstained",
                    "predictions": None,
                    "certified_closure": False,
                    "error_message": "OUT_OF_SCOPE",
                }
            if not np.all(np.isfinite(y_pred)):
                return {
                    "status": "engine_contract_error",
                    "predictions": None,
                    "certified_closure": False,
                    "error_message": "Non-finite prediction",
                }
            return {
                "status": "valid",
                "predictions": y_pred,
                "certified_closure": cert,
                "error_message": "",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "engine_contract_error",
                "predictions": None,
                "certified_closure": False,
                "error_message": str(exc),
            }

    def predict_probe(self, probe: EvaluationProbe) -> dict[str, Any]:
        return self.predict_domain_detailed(probe.domain, probe.feature_names, probe.x_rows)

    def predict_sealed_probe(self, probe: Any) -> dict[str, Any]:
        fnames = ("x0", "x1", "x2")
        nids = self.active_domain_node_ids.get(str(probe.domain_id))
        if nids:
            fnames = self.theory_nodes[nids[0]].feature_names
        return self.predict_domain_detailed(probe.domain_id, fnames, probe.x_probe)

    def _ordered_concepts(self, *, include_limiting: bool = True) -> list[ConceptNode]:
        allowed = {"active", "limiting_case"} if include_limiting else {"active"}
        items = [cn for cn in self.concepts.values() if cn.status in allowed]
        # Active concepts first, then limiting_case ancestors via genealogy order
        items.sort(key=lambda c: (0 if c.status == "active" else 1, int(c.mint_seq), c.concept_id))
        return items

    def _score_candidate_full_mdl(
        self,
        dom: str,
        branches: list[dict[str, Any]],
        x_train: np.ndarray,
        y_train: np.ndarray,
        s_o: float,
        *,
        concept_override: ConceptNode | None = None,
        extra_rho_bits: int = 0,
    ) -> tuple[float, float, float]:
        temp_shared = self._all_grounded_concepts_dict()
        if concept_override is not None:
            temp_shared[concept_override.concept_id] = concept_override.to_shared_def_dict()
        temp_domains = self._active_domain_roots_dict()
        temp_domains[dom] = {
            "domain": dom,
            "feature_names": branches[0]["feature_names"],
            "branches": branches,
        }
        c_ir = build_canonical_active_model_ir(
            temp_shared,
            temp_domains,
            domain_order_map=self.domain_first_seen_order,
            prior_pkg=self.effective_prior_pkg,
        )
        m_bits = compute_exact_model_bits(c_ir, self.effective_prior_pkg) + float(extra_rho_bits)

        f_names = branches[0]["feature_names"]
        n_rows = int(x_train.shape[0])
        y_pred = np.zeros(n_rows, dtype=float)
        assigned = np.zeros(n_rows, dtype=bool)
        for br in reversed(branches):
            rem = np.flatnonzero(~assigned)
            if rem.size == 0:
                break
            mask = evaluate_scope_guard_clauses(br.get("scope_guard"), f_names, x_train[rem], br.get("role_map"))
            hit = rem[mask]
            if hit.size > 0:
                f_env = {fname: x_train[hit, idx] for idx, fname in enumerate(f_names)}
                y_pred[hit] = evaluate_grammar_ast(br["expanded_ast"], f_env, br["params"], n_rows=int(hit.size))
                assigned[hit] = True
        if not assigned.all() or not np.all(np.isfinite(y_pred)):
            return float("inf"), float("inf"), float("inf")
        d_bits = compute_exact_data_nll_bits(y_train, y_pred, s_o)
        return m_bits + d_bits, m_bits, d_bits

    def _build_neutral_proposer_state(self, domain: str) -> dict[str, Any]:
        return {
            "active_shared_models": {
                cid: {
                    "input_roles": list(cn.input_roles),
                    "body_ast": cn.body_ast,
                    "expression": cn.expression,
                    "param_names": list(cn.param_names),
                    "params": dict(cn.params),
                    "param_bounds": {k: list(v) for k, v in cn.param_bounds.items()},
                }
                for cid, cn in sorted(self.concepts.items())
                if cn.status == "active"
            },
            "retired_template_ids": (
                []
                if self.is_rigid_topdown
                else list(registry_retired_templates_for_domain(self.prior_registry, domain))
            ),
            "revoked_relation_ids": (
                [] if self.is_rigid_topdown else list(registry_revoked_relations(self.prior_registry))
            ),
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
    ) -> list[dict[str, Any]]:
        """Instantiate active `ConceptNode`s AND `limiting_case` genealogy ancestors via wormhole morphisms."""
        n_rows = int(y_train.shape[0])
        n_cols = len(fnames)
        ranked_cols = rank_domain_features_equivariant(x_train, y_train, fnames)
        results: list[dict[str, Any]] = []

        # Map any candidate PriorRelationIR targeting `dom`
        rel_for_dom: dict[str, str] = {}
        if self.effective_prior_pkg is not None:
            for rel in self.effective_prior_pkg.relations:
                if (not self.is_rigid_topdown) and self.prior_registry.is_relation_revoked(rel.relation_id):
                    continue
                if rel.target_domain_hint == dom:
                    rel_for_dom[rel.source_template_id] = rel.relation_id
                    if rel.target_template_id:
                        rel_for_dom[rel.target_template_id] = rel.relation_id

        # Traverse active concepts first, then `limiting_case_of` ancestors directly (Event 11!)
        ordered_c = self._ordered_concepts(include_limiting=True)
        for cn in ordered_c:
            if ev_ledger.solve_count >= self.budget.max_solves_per_event:
                break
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

            for gauge_mode, loc_free, frz_extra in (
                ("wormhole_2dof", ("loc_a", "loc_c"), {"loc_s": 1.0}),
                ("wormhole_3dof", ("loc_s", "loc_a", "loc_c"), {}),
            ):
                if gauge_mode == "wormhole_3dof" and n_rows < 4:
                    continue
                if ev_ledger.solve_count >= self.budget.max_solves_per_event:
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
                    relation_id=matched_rel_id,
                    shared_param_names=sh_pnames,
                    new_param_names=loc_free,
                    expanded_param_names=(*sh_pnames, "loc_s", "loc_a", "loc_c"),
                    param_bounds={**sh_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                    param_init={**sh_pvals, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0},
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
                        "relation_id": matched_rel_id,
                        "local_param_names": loc_free,
                        "expanded_param_names": fitted_w.expanded_param_names,
                        "params": fitted_w.fitted_params,
                        "param_bounds": fitted_w.param_bounds,
                        "rho_value": 1.0,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b = self._score_candidate_full_mdl(dom, [br_w], x_train, y_train, s_o)
                    results.append(
                        {
                            "branches": [br_w],
                            "rmse": fitted_w.train_rmse,
                            "total_bits": j_tot,
                            "model_bits": m_b,
                            "data_bits": d_b,
                            "used_symbolic_search": False,
                            "k_free": len(loc_free),
                            "concept_override": None,
                            "supersedes_concept_id": None,
                            "wormhole_concept_id": cn.concept_id,
                            "wormhole_morphism": ("limiting_reduction" if cn.status == "limiting_case" else "affine_gauge"),
                        }
                    )

            # Empirical-Bayes shrinkage rho_C over RHO_GRID when grounded source precision exists
            if (
                cn.status == "active"
                and cn.prior_precision_sqrt is not None
                and n_rows >= 6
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

                rho_sel, q_eb_params, _ = run_eb_rho_selection(
                    eval_fn=_eb_eval,
                    x_mat=x_train,
                    y_vec=y_train,
                    s_o=s_o,
                    param_names=eb_pnames,
                    bounds=eb_bounds,
                    init_params=eb_init,
                    prior_mean=p_mean_full,
                    prior_prec_sqrt=r_full,
                    source_provenance_ids=frozenset(cn.provenance_evidence_ids),
                    target_evidence_ids=target_ev_ids,
                    ledger=ev_ledger,
                    budget=self.budget,
                )
                q_eb_full = {
                    **q_eb_params,
                    "loc_s": quantize_decoded_params({"loc_s": 1.0}, {"loc_s": (0.35, 2.5)})["loc_s"],
                }
                ev_ledger.candidate_eval_count += 1
                f_env_tr = {fn: x_train[:, idx] for idx, fn in enumerate(fnames)}
                y_eb = evaluate_grammar_ast(exp_ast, f_env_tr, q_eb_full, n_rows=n_rows)
                if np.all(np.isfinite(y_eb)):
                    rmse_eb = float(np.sqrt(np.mean((y_eb - y_train) ** 2)))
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
                        "relation_id": matched_rel_id,
                        "local_param_names": eb_pnames,
                        "expanded_param_names": (*eb_pnames, "loc_s"),
                        "params": q_eb_full,
                        "param_bounds": {**eb_bounds, "loc_s": (0.35, 2.5)},
                        "rho_value": rho_sel,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b = self._score_candidate_full_mdl(
                        dom, [br_eb], x_train, y_train, s_o, extra_rho_bits=RHO_GRID_CODE_BITS
                    )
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
            neutral_state=self._build_neutral_proposer_state(dom),
            prior_ir=self.effective_prior_pkg,
            budget=self.budget,
            ledger=ev_ledger,
        )
        if not prop_sub.candidates:
            return None
        best_sub = prop_sub.candidates[0]
        child_br = {
            "feature_names": fnames,
            "role_map": best_sub.role_map,
            "fragment_ast": best_sub.fragment_ast,
            "expanded_ast": best_sub.expanded_ast,
            "local_residual_ast": None,
            "expression": best_sub.expression,
            "expanded_expression": best_sub.expanded_expression,
            "shared_id": best_sub.shared_id if best_sub.shared_id in self.concepts else None,
            "template_id": best_sub.template_id,
            "relation_id": best_sub.relation_id,
            "local_param_names": best_sub.new_param_names,
            "expanded_param_names": best_sub.expanded_param_names,
            "params": best_sub.fitted_params,
            "param_bounds": best_sub.param_bounds,
            "rho_value": None,
            "scope_guard": guard_clause,
        }
        combined_branches = [*incumbent_branches, child_br]
        j_base, _, _ = self._score_candidate_full_mdl(dom, incumbent_branches, x_train, y_train, s_o)
        j_split, m_sp, d_sp = self._score_candidate_full_mdl(dom, combined_branches, x_train, y_train, s_o)
        if j_split < j_base:
            full_sq_err = float(np.sum(residuals[~mask] ** 2)) + float((best_sub.train_rmse ** 2) * int(np.sum(mask)))
            full_rmse = float(np.sqrt(full_sq_err / max(1, len(y_train))))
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
        incumbent_concept_id: str | None,
    ) -> dict[str, Any]:
        """Materialize a fitted `CandidateProposalIR` into a `ConceptNode` + `TheoryNode` branch spec."""
        use_cid: str | None = cand.shared_id if (cand.shared_id in self.concepts) else None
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
                    {"loc_s": 1.0, "loc_a": loc_a_val, "loc_c": loc_c_val},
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
                f_env = {fn: x_train[:, idx] for idx, fn in enumerate(cand.feature_names)}
                merged_m = {**c_params, **loc_q}
                y_m = evaluate_grammar_ast(exp_ast_m, f_env, merged_m, n_rows=len(y_train))
                if np.all(np.isfinite(y_m)):
                    rmse_m = float(np.sqrt(np.mean((y_m - y_train) ** 2)))
                    if rmse_m <= cand.train_rmse * 1.05 + 1e-4:
                        def _c_eval(x_in: np.ndarray, p_c: Mapping[str, float]) -> np.ndarray:
                            env_c = {fn: x_in[:, idx] for idx, fn in enumerate(cand.feature_names)}
                            return evaluate_grammar_ast(exp_ast_m, env_c, {**p_c, **loc_q}, n_rows=int(x_in.shape[0]))

                        r_c = estimate_source_precision_sqrt(_c_eval, x_train, c_params, c_pnames, s_o)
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
                            input_roles=c_roles,
                            body_ast=c_ast,
                            expression=ast_to_expression(c_ast),
                            param_names=c_pnames,
                            params=c_params,
                            param_bounds=c_bounds,
                            prior_mean=dict(c_params),
                            prior_precision_sqrt=r_c,
                            provenance_evidence_ids=set(train_ev_ids),
                            anchor_domain=dom,
                            dependent_domain_ids={dom},
                            mint_seq=self._concept_seq,
                        )
                        loc_pnames = ("loc_s", "loc_a", "loc_c")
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
                            "relation_id": cand.relation_id,
                            "local_param_names": loc_pnames,
                            "expanded_param_names": (*c_pnames, *loc_pnames),
                            "params": merged_m,
                            "param_bounds": {**c_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                            "rho_value": None,
                            "scope_guard": cand.scope_guard,
                        }
                        j_tot, m_b, d_b = self._score_candidate_full_mdl(
                            dom, [br_m], x_train, y_train, s_o, concept_override=new_cn
                        )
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
        br = {
            "feature_names": cand.feature_names,
            "role_map": cand.role_map,
            "fragment_ast": cand.fragment_ast,
            "expanded_ast": cand.expanded_ast,
            "local_residual_ast": None,
            "expression": cand.expression,
            "expanded_expression": cand.expanded_expression,
            "shared_id": None if cand.proposal_source == "residual_extension" else use_cid,
            "template_id": cand.template_id,
            "relation_id": cand.relation_id,
            "local_param_names": cand.new_param_names,
            "expanded_param_names": cand.expanded_param_names,
            "params": params_q,
            "param_bounds": bounds_q,
            "rho_value": None,
            "scope_guard": cand.scope_guard,
        }
        j_tot, m_b, d_b = self._score_candidate_full_mdl(dom, [br], x_train, y_train, s_o)
        return {
            "branches": [br],
            "rmse": cand.train_rmse,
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
    ) -> list[dict[str, Any]]:
        """Selective Blanket Retroactive Propagation (`Event 4 -> Event 2 sibling`).

        Upgrades dependent sibling domains linked via validated `WormholeEdge`s to `old_concept`
        inside `ev_ledger` (`B_verify` & `B_solve`), preserving all protected siblings untouched!
        """
        propagated: list[dict[str, Any]] = []
        target_siblings = sorted(
            (d for d in blanket_domains if d != source_domain),
            key=lambda d: (self.domain_first_seen_order.get(d, 0), d),
        )
        for sib_dom in target_siblings:
            if ev_ledger.verify_count >= self.budget.max_verifies_per_event:
                break
            sib_nids = self.active_domain_node_ids.get(sib_dom, [])
            if len(sib_nids) != 1:
                continue
            sib_node = self.theory_nodes[sib_nids[0]]
            if sib_node.concept_id != old_concept.concept_id:
                continue

            # Locate active WormholeEdge linking source -> sib_dom
            wh_match: WormholeEdge | None = None
            for wh in self.wormholes.values():
                if wh.target_domain == sib_dom and wh.concept_id == old_concept.concept_id and wh.status == "validated":
                    wh_match = wh
                    break
            if wh_match is None:
                continue

            sib_obs_list = [o for o in self.domain_train_observations.get(sib_dom, ()) if o.feature_names == sib_node.feature_names]
            if not sib_obs_list:
                continue
            x_sib = np.vstack([np.asarray(o.x_rows, dtype=float) for o in sib_obs_list])
            y_sib = np.concatenate([np.asarray(o.y_values, dtype=float) for o in sib_obs_list])
            tol_sib = float(sib_obs_list[-1].tolerance)
            n_sib = int(y_sib.shape[0])

            c_roles = new_concept.input_roles
            sib_ranked = rank_domain_features_equivariant(x_sib, y_sib, sib_node.feature_names)
            new_rmap_sib = {
                c_roles[i]: sib_ranked[min(i, len(sib_ranked) - 1)][1]
                for i in range(len(c_roles))
            }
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

            # Preserve wormhole horizontal scale `loc_s = prev_s` first (2-DOF convex affine gauge alignment),
            # falling back to 3-DOF refit only if 2-DOF exceeds tolerance!
            fitted_sib: CandidateProposalIR | None = None
            for sib_mode, loc_free_sib, frz_extra_sib in (
                ("align2", ("loc_a", "loc_c"), {"loc_s": prev_s}),
                ("align3", ("loc_s", "loc_a", "loc_c"), {}),
            ):
                if sib_mode == "align3" and (n_sib < 4 or (fitted_sib is not None and fitted_sib.train_rmse <= tol_sib)):
                    break
                if (
                    ev_ledger.solve_count >= self.budget.max_solves_per_event
                    or ev_ledger.refit_count >= self.budget.max_refits_per_event
                    or ev_ledger.candidate_eval_count >= self.budget.max_candidate_evals_per_event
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
                    param_init={**new_concept.params, "loc_s": prev_s, "loc_a": prev_a, "loc_c": prev_c},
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
                if cand_fit is not None and (fitted_sib is None or cand_fit.train_rmse < fitted_sib.train_rmse):
                    fitted_sib = cand_fit

            ev_ledger.verify_count += 1
            if fitted_sib is not None and fitted_sib.train_rmse <= 1.25 * tol_sib:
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
                    scope_guard=sib_node.scope_guard,
                    concept_id=new_concept.concept_id,
                    template_id=new_concept.template_id,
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
                    certified_closure=sib_node.certified_closure,
                )
                sib_node.child_node_ids.append(new_nid)
                self.theory_nodes[new_nid] = upgraded_node
                self.active_domain_node_ids[sib_dom] = [new_nid]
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
                    "sibling_low_field_rmse": fitted_sib.train_rmse,
                }
                self.retroactive_propagations.append(rec_prop)
                propagated.append(rec_prop)
        return propagated

    def _step_single_observation(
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
        x_batch = np.asarray(obs.x_rows, dtype=float)
        y_batch = np.asarray(obs.y_values, dtype=float)

        if dom not in self.domain_first_seen_order:
            self.domain_first_seen_order[dom] = len(self.domain_first_seen_order)

        inc_nids = list(self.active_domain_node_ids.get(dom, ()))
        inc_branches = [self.theory_nodes[nid].to_branch_dict() for nid in inc_nids]
        inc_concept_id = self.theory_nodes[inc_nids[0]].concept_id if len(inc_nids) == 1 else None

        # Snapshot pre-edit Execution Closures on ALL other active domains (Prop 3 Noninterference!)
        _, initial_protected = self.blanket.compute_blanket(
            dom, inc_concept_id, self.concepts, self.wormholes, self.active_domains()
        )
        pre_closures_all_other = {
            other_d: self.blanket.execution_closure_digest(self, other_d)
            for other_d in self.active_domains()
            if other_d != dom
        }

        # 1. Post-freeze assessment & return-episode cache check BEFORE mutating predictor!
        if inc_branches and inc_branches[0]["feature_names"] == fnames and len(y_batch) > 0:
            ev_ledger.candidate_eval_count += 1
            pred_inc = self.predict_domain_detailed(dom, fnames, x_batch)
            if pred_inc["status"] == "valid" and pred_inc["predictions"] is not None:
                y_inc = np.asarray(pred_inc["predictions"], dtype=float)
                inc_rmse = float(np.sqrt(np.mean((y_inc - y_batch) ** 2)))
                inc_residuals = y_batch - y_inc
                top_inc = inc_branches[-1]
                if top_inc.get("template_id") and ev_ledger.verify_count < self.budget.max_verifies_per_event:
                    ev_ledger.verify_count += 1
                    g_dig = compute_scope_guard_digest(
                        _clauses_to_quarantine_guards(top_inc.get("scope_guard"), fnames)
                    )
                    if inc_rmse <= 1.25 * tol:
                        registry_record_promotion(
                            self.prior_registry,
                            template_id=str(top_inc["template_id"]),
                            guard_digest=g_dig,
                            domain=dom,
                            evidence_ids=(obs.evidence_id,),
                            frozen_params=top_inc.get("params") or {},
                            assessed_n=len(y_batch),
                            assessment_rmse=inc_rmse,
                            tolerance=tol,
                        )
                        self.verified_template_domains.add((str(top_inc["template_id"]), dom))
                coh_batch = check_regional_coherence_equivariant(x_batch, y_batch, inc_residuals, fnames, tol)
                has_coh = bool(coh_batch.get("triggered"))
                if inc_rmse <= 0.85 * tol and not has_coh and common_bank is None:
                    self.public_history.append(obs)
                    self.domain_observations.setdefault(dom, []).append(obs)
                    train_part, _, _ = deterministic_assessment_split(
                        obs,
                        min_batch_rows=self.budget.assessment_min_batch_rows,
                        holdout_frac=self.budget.assessment_holdout_frac,
                    )
                    self.train_history.append(train_part)
                    self.domain_train_observations.setdefault(dom, []).append(train_part)
                    ev_ledger.no_external_proposal_events += 1
                    ev_ledger.no_symbolic_search_events += 1
                    ev_ledger.no_numerical_refit_events += 1
                    ev_ledger.no_active_query_events += 1
                    return {"domain": dom, "action": "cache_reuse", "rmse": inc_rmse}

        # 2. Internal Train / Assessment Split (R2-P1-03: assessment strictly quarantined from fitting!)
        train_obs, assess_x, assess_y = deterministic_assessment_split(
            obs,
            min_batch_rows=self.budget.assessment_min_batch_rows,
            holdout_frac=self.budget.assessment_holdout_frac,
        )
        self.public_history.append(obs)
        self.domain_observations.setdefault(dom, []).append(obs)
        self.train_history.append(train_obs)
        self.domain_train_observations.setdefault(dom, []).append(train_obs)

        dom_train_list = [o for o in self.domain_train_observations[dom] if o.feature_names == fnames]
        x_train = np.vstack([np.asarray(o.x_rows, dtype=float) for o in dom_train_list])
        y_train = np.concatenate([np.asarray(o.y_values, dtype=float) for o in dom_train_list])
        row_ev_ids: set[str] = set()
        for o in dom_train_list:
            row_ev_ids.add(o.evidence_id)
            for rid in (o.observable_context.get("row_evidence_ids") or ()):
                row_ev_ids.add(str(rid))
        train_ev_ids = frozenset(row_ev_ids)
        n_total_dom = sum(len(o.y_values) for o in self.domain_observations[dom] if o.feature_names == fnames)

        scored_pool: list[dict[str, Any]] = []
        inc_residuals_tr: np.ndarray | None = None
        rmse_inc_tr: float = float("inf")

        # Retain incumbent score as fallback anchor
        if inc_branches and inc_branches[0]["feature_names"] == fnames:
            j_inc, m_inc, d_inc = self._score_candidate_full_mdl(dom, inc_branches, x_train, y_train, s_o)
            pred_tr = self.predict_domain_detailed(dom, fnames, x_train)
            if pred_tr["status"] == "valid" and pred_tr["predictions"] is not None:
                y_tr_inc = np.asarray(pred_tr["predictions"], dtype=float)
                inc_residuals_tr = y_train - y_tr_inc
                rmse_inc_tr = float(np.sqrt(np.mean(inc_residuals_tr ** 2)))
                scored_pool.append(
                    {
                        "branches": inc_branches,
                        "rmse": rmse_inc_tr,
                        "total_bits": j_inc,
                        "model_bits": m_inc,
                        "data_bits": d_inc,
                        "used_symbolic_search": False,
                        "k_free": 0,
                        "concept_override": None,
                        "supersedes_concept_id": None,
                        "wormhole_concept_id": inc_concept_id,
                        "wormhole_morphism": "incumbent_keep",
                        "is_incumbent": True,
                    }
                )

        # 3. Concept & Limiting-Case Genealogy Transfer + EB Shrinkage
        transfer_cands = self._try_concept_and_limiting_transfer(
            dom, fnames, x_train, y_train, tol, s_o, train_ev_ids, ev_ledger
        )
        scored_pool.extend(transfer_cands)

        best_transfer_rmse = min((c["rmse"] for c in scored_pool), default=float("inf"))

        # 4. Shared Proposer (Mode A common bank or Mode B online search)
        invoked_proposer = False
        prop_candidates: Sequence[CandidateProposalIR] = ()
        if common_bank is not None:
            invoked_proposer = True
            prop_candidates = common_bank.candidates
        elif best_transfer_rmse > 0.72 * tol and ev_ledger.solve_count < self.budget.max_solves_per_event:
            invoked_proposer = True
            prop_res = propose(
                public_prefix=self.train_history,
                neutral_state=self._build_neutral_proposer_state(dom),
                prior_ir=self.effective_prior_pkg,
                budget=self.budget,
                ledger=ev_ledger,
            )
            prop_candidates = prop_res.candidates

        for pc in prop_candidates:
            if self.is_rigid_topdown and self.effective_prior_pkg is not None and pc.proposal_source != "prior_template":
                has_prior_pc = any(p.proposal_source == "prior_template" for p in prop_candidates)
                if has_prior_pc:
                    continue
            mat_c = self._materialize_proposer_candidate(
                dom, pc, x_train, y_train, s_o, train_ev_ids, inc_concept_id
            )
            scored_pool.append(mat_c)

        # 4b. Scoped Child Carving when unified 1-branch models still leave a regional anomaly (`Event 5` / `Event 10`)
        best_unified_rmse = min((c["rmse"] for c in scored_pool), default=float("inf"))
        if best_unified_rmse > 0.85 * tol and ev_ledger.solve_count < self.budget.max_solves_per_event:
            base_for_split: list[dict[str, Any]] | None = None
            res_for_split: np.ndarray | None = None
            if inc_branches and inc_residuals_tr is not None:
                base_for_split = inc_branches
                res_for_split = inc_residuals_tr
            elif transfer_cands:
                best_tc = min(transfer_cands, key=lambda c: c["total_bits"])
                base_for_split = best_tc["branches"]
                br_tc = base_for_split[-1]
                f_env_tc = {fn: x_train[:, idx] for idx, fn in enumerate(fnames)}
                y_tc = evaluate_grammar_ast(br_tc["expanded_ast"], f_env_tc, br_tc["params"], n_rows=len(y_train))
                res_for_split = y_train - y_tc
            if base_for_split is not None and res_for_split is not None:
                child_cand = self._try_scoped_child_carving(
                    dom, base_for_split, fnames, x_train, y_train, res_for_split, tol, s_o, ev_ledger
                )
                if child_cand is not None:
                    scored_pool.append(child_cand)

        # Optional Active Query Disambiguation on scarce underdetermined episodes
        used_active_query = False
        if (
            len(y_train) <= 4
            and self.oracle is not None
            and len(scored_pool) >= 2
            and ev_ledger.solve_count + 2 <= self.budget.max_solves_per_event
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
                        q_mat = np.vstack([x_min + (0.35 + 0.30 * qi) * (x_max - x_min) for qi in range(n_q)])
                        f_env_q = {fn: q_mat[:, idx] for idx, fn in enumerate(fnames)}
                        b0 = top2[0]["branches"][-1]
                        b1 = top2[1]["branches"][-1]
                        p0_q = evaluate_grammar_ast(b0["expanded_ast"], f_env_q, b0["params"], n_rows=n_q)
                        p1_q = evaluate_grammar_ast(b1["expanded_ast"], f_env_q, b1["params"], n_rows=n_q)
                        if float(np.max(np.abs(p0_q - p1_q))) > 1.5 * tol:
                            if hasattr(self.oracle, "query"):
                                pre_c = self.ledger.active_query_calls
                                pre_r = self.ledger.active_query_rows
                                y_q_arr, _ = self.oracle.query(dom, q_mat)
                                # Avoid double-counting if oracle shares self.ledger directly
                                if self.ledger.active_query_calls == pre_c:
                                    ev_ledger.active_query_calls += 1
                                    ev_ledger.active_query_rows += n_q
                                _ = pre_r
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
                            )
                            self.domain_observations[dom].append(q_obs)
                            self.domain_train_observations[dom].append(q_obs)
                            x_train = np.vstack([x_train, q_mat])
                            y_train = np.concatenate([y_train, np.asarray(y_q, dtype=float)])
                            n_total_dom += n_q
                            for item in scored_pool:
                                j_new, m_new, d_new = self._score_candidate_full_mdl(
                                    dom, item["branches"], x_train, y_train, s_o, concept_override=item["concept_override"]
                                )
                                item["total_bits"], item["model_bits"], item["data_bits"] = j_new, m_new, d_new
                    except Exception:  # noqa: BLE001
                        pass

        # 5. Select Winner Under Exact Prefix MDL + Exhaustion Fallback
        valid_pool = [c for c in scored_pool if math.isfinite(c["total_bits"])]
        if not valid_pool:
            if not invoked_proposer:
                ev_ledger.no_external_proposal_events += 1
                ev_ledger.no_symbolic_search_events += 1
            if not used_active_query:
                ev_ledger.no_active_query_events += 1
            return {"domain": dom, "action": "abstain", "rmse": None}

        valid_pool.sort(key=lambda c: (round(c["total_bits"], 6), round(c["rmse"], 8)))
        winner = valid_pool[0]

        if winner.get("carved_scoped_child"):
            self.scoped_branch_creations += 1

        # Determine exact DynamicRevisionBlanket for this winning edit
        superseded_cid: str | None = winner.get("supersedes_concept_id")
        blanket_domains, protected_domains = self.blanket.compute_blanket(
            dom, superseded_cid, self.concepts, self.wormholes, self.active_domains()
        )
        _ = initial_protected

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
            self.concepts[new_cn.concept_id] = new_cn
            self._concept_seq += 1

        # Mark old domain TheoryNodes superseded / limiting_case & create new active TheoryNodes
        k_free = int(winner["k_free"])
        certified_closure = bool(
            (not winner["used_symbolic_search"])
            and (not invoked_proposer)
            and n_total_dom >= max(k_free + 2, CERTIFIED_CLOSURE_MIN_BASE)
            and winner["rmse"] <= tol
        )
        if not winner.get("is_incumbent"):
            for old_nid in inc_nids:
                self.theory_nodes[old_nid].status = "limiting_case" if superseded_cid else "superseded"

            new_dom_nids: list[str] = []
            parent_ids = tuple(inc_nids[-1:]) if inc_nids else ()
            for br_idx, br in enumerate(winner["branches"]):
                nid = f"tn_{self._node_seq:03d}"
                self._node_seq += 1
                wh_id: str | None = None
                w_cid = br.get("shared_id")
                if w_cid and w_cid in self.concepts:
                    cn_ref = self.concepts[w_cid]
                    cn_ref.dependent_domain_ids.add(dom)
                    if cn_ref.anchor_domain != dom:
                        wh_id = f"wh_{self._wormhole_seq:03d}"
                        self._wormhole_seq += 1
                        self.wormholes[wh_id] = WormholeEdge(
                            wormhole_id=wh_id,
                            source_domain=cn_ref.anchor_domain,
                            target_domain=dom,
                            concept_id=w_cid,
                            relation_id=br.get("relation_id"),
                            morphism_kind=str(winner.get("wormhole_morphism") or "affine_gauge"),
                            role_map=dict(br["role_map"]),
                            gauge_params={
                                "loc_s": float(br["params"].get("loc_s", 1.0)),
                                "loc_a": float(br["params"].get("loc_a", 1.0)),
                                "loc_c": float(br["params"].get("loc_c", 0.0)),
                            },
                            status="validated",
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
        if old_cn_for_prop is not None and new_cn_for_prop is not None and not self.is_rigid_topdown:
            propagated_siblings = self._propagate_sublated_concept_across_blanket(
                dom, old_cn_for_prop, new_cn_for_prop, blanket_domains, ev_ledger
            )

        # 7. Execution-Closure Noninterference Audit (Prop 3) on ALL Protected Sibling Domains!
        for prot_d in sorted(protected_domains):
            if prot_d in pre_closures_all_other:
                self.noninterference_audit_count += 1
                post_dig = self.blanket.execution_closure_digest(self, prot_d)
                if post_dig != pre_closures_all_other[prot_d]:
                    self.sibling_b_noninterference_violations += 1
                    raise AssertionError(
                        f"Execution-closure noninterference violated on protected domain {prot_d!r}!"
                    )

        # 8. Post-Freeze Holdout Assessment & Isolated PriorHeritageRegistry Updates (P0-06 & R2-P1-03)
        top_leaf = winner["branches"][-1]
        win_tmpl = top_leaf.get("template_id")
        win_g_dig = compute_scope_guard_digest(
            _clauses_to_quarantine_guards(top_leaf.get("scope_guard"), fnames)
        )
        if win_tmpl:
            cn_win = self.concepts.get(str(top_leaf.get("shared_id") or ""))
            p_mean_seq = (
                [float(cn_win.prior_mean[p]) for p in cn_win.param_names]
                if (cn_win and cn_win.prior_mean)
                else None
            )
            p_prec_mat = cn_win.prior_precision_sqrt if cn_win else None
            registry_record_trial(
                self.prior_registry,
                template_id=str(win_tmpl),
                guard_digest=win_g_dig,
                domain=dom,
                frozen_params=top_leaf.get("params") or {},
                provenance_ids=train_ev_ids,
                posterior_mean=p_mean_seq,
                posterior_prec_sqrt=p_prec_mat,
                rho_value=float(top_leaf.get("rho_value") or 0.0),
            )
            if assess_x.shape[0] >= 2 and ev_ledger.verify_count < self.budget.max_verifies_per_event:
                ev_ledger.verify_count += 1
                pred_ass = self.predict_domain_detailed(dom, fnames, assess_x)
                if pred_ass["status"] == "valid" and pred_ass["predictions"] is not None:
                    ass_rmse = float(np.sqrt(np.mean((np.asarray(pred_ass["predictions"], dtype=float) - assess_y) ** 2)))
                    if ass_rmse <= 1.35 * tol:
                        registry_record_promotion(
                            self.prior_registry,
                            template_id=str(win_tmpl),
                            guard_digest=win_g_dig,
                            domain=dom,
                            evidence_ids=(obs.evidence_id,),
                            frozen_params=top_leaf.get("params") or {},
                            assessed_n=int(assess_x.shape[0]),
                            assessment_rmse=ass_rmse,
                            tolerance=tol,
                            rho_value=float(top_leaf.get("rho_value") or 0.0),
                        )
                        self.verified_template_domains.add((str(win_tmpl), dom))
                    elif ass_rmse <= 2.2 * tol:
                        registry_record_unsupported(
                            self.prior_registry,
                            template_id=str(win_tmpl),
                            guard_digest=win_g_dig,
                            domain=dom,
                            reason="indistinguishable_on_holdout",
                        )
            elif n_total_dom < self.budget.assessment_min_batch_rows:
                registry_record_unsupported(
                    self.prior_registry,
                    template_id=str(win_tmpl),
                    guard_digest=win_g_dig,
                    domain=dom,
                    reason="scarce_sample_below_assessment_floor",
                )

        # Falsification of false relations & garbage priors on abundant domain data (preserving valid limiting priors!)
        if (
            self.effective_prior_pkg is not None
            and (not self.is_rigid_topdown)
            and len(y_train) >= 12
            and winner["rmse"] <= 1.25 * tol
        ):
            # Check relation records explicitly targeting `dom`
            for rel in self.effective_prior_pkg.relations:
                if rel.target_domain_hint != dom or self.prior_registry.is_relation_revoked(rel.relation_id):
                    continue
                rel_tids = {rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])}
                if str(win_tmpl or "") not in rel_tids:
                    fail_cut = max(1.45 * tol, winner["rmse"] + 0.45 * tol)
                    inc_used_rel = bool(
                        inc_branches
                        and (
                            inc_branches[-1].get("relation_id") == rel.relation_id
                            or inc_branches[-1].get("template_id") in rel_tids
                        )
                        and rmse_inc_tr > fail_cut
                    )
                    rel_failed = (
                        inc_used_rel
                        or any((pc.template_id in rel_tids and pc.train_rmse > fail_cut) for pc in prop_candidates)
                        or any(
                            (tc["branches"][-1].get("template_id") in rel_tids and tc["rmse"] > fail_cut)
                            for tc in transfer_cands
                        )
                    )
                    if rel_failed:
                        registry_revoke_relation(
                            self.prior_registry,
                            rel.relation_id,
                            train_ev_ids,
                            reason="falsified_candidate_analogy_on_abundant_batch",
                        )
                        for wh in self.wormholes.values():
                            if wh.relation_id == rel.relation_id and wh.target_domain == dom:
                                wh.status = "revoked"

            # Retire genuinely falsified unverified templates on `(guard_digest, dom)` — NEVER retiring
            # a classical limiting template that was ALREADY verified on low-field `(tmpl, dom)`!
            for pc in prop_candidates:
                if pc.proposal_source == "prior_template" and pc.template_id and pc.train_rmse > 2.5 * tol:
                    if (pc.template_id, dom) in self.verified_template_domains:
                        # High-field breakdown of a verified low-field prior: sublate/scope-restrict, do NOT destroy!
                        high_u_guard = [{"feature_idx": 0, "op": ">", "threshold": float(np.median(x_train[:, 0]))}]
                        high_dig = compute_scope_guard_digest(high_u_guard)
                        registry_record_retirement(
                            self.prior_registry,
                            template_id=pc.template_id,
                            guard_digest=high_dig,
                            domain=dom,
                            evidence_ids=train_ev_ids,
                            params=pc.fitted_params,
                            reason="high_field_scope_exceeded_low_field_preserved",
                        )
                    elif not pc.relation_id:
                        pc_g_dig = compute_scope_guard_digest(
                            _clauses_to_quarantine_guards(pc.scope_guard, fnames)
                        )
                        registry_record_retirement(
                            self.prior_registry,
                            template_id=pc.template_id,
                            guard_digest=pc_g_dig,
                            domain=dom,
                            evidence_ids=train_ev_ids,
                            params=pc.fitted_params,
                            reason="falsified_on_initial_domain_support",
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
            "action": "updated",
            "rmse": winner["rmse"],
            "total_bits": winner["total_bits"],
            "certified_closure": certified_closure,
            "retroactive_propagations": propagated_siblings,
        }

    def step(
        self,
        obs_or_batch: Any,
        *,
        common_bank: ProposerResult | None = None,
        common_bank_ledger: U5ResourceLedger | None = None,
    ) -> dict[str, Any]:
        """Process one public observation or batch and record per-event budget invariants."""
        obs = coerce_to_world_observation(obs_or_batch, len(self.public_history))
        ev_ledger = U5ResourceLedger()
        if common_bank_ledger is not None:
            ev_ledger.merge_from(common_bank_ledger)
        out = self._step_single_observation(obs, ev_ledger, common_bank=common_bank)
        ev_ledger.assert_invariants(self.budget, per_event=True)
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
        self.event_ledgers.append(ev_ledger)
        self.ledger.merge_from(ev_ledger)
        return {
            "event_idx": int(event.event_idx),
            "batches": batch_outputs,
            "ledger": ev_ledger.to_dict(),
        }
