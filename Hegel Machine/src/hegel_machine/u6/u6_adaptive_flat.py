"""Ordinary AdaptiveFlat engines (NoPrior / WithPrior — full 36/144/256/256 main budget)
and 5th capability-matched arm AdaptiveFlat_WithPrior_MatchedRevision for U6
(`U6_FROZEN_SPEC_v5`, Appendix B.4, B.5, B.7).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .u6_coding_and_eb import (
    BranchState,
    CodingDictionary,
    ConceptSnapshotEntry,
    ModelState,
    OrbitMember,
    ast_structure_digest,
    decoded_params_digest,
    fit_template_surrogate_and_decode,
    huber_loss_bits,
    predict_decoded_model,
    robust_residual_scale,
    wire_roundtrip,
)
from .u6_manifest import (
    CATALOG_BY_ID,
    U6_MAX_ACTIVE_QUERIES_PER_LINEAGE,
    U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE,
    U6_MAX_AUXILIARY_EVALS_PER_EVENT,
    U6_MAX_CANDIDATE_EVALS_PER_EVENT,
    U6_MAX_SCREEN_EVALS_PER_EVENT,
    U6_MAX_SOLVES_PER_EVENT,
    U6_PHASE1_ACTIVE_REFIT_CAP,
    U6_PHASE1_SOLVE_CAP,
    U6_PHASE1_TIER1_CAP,
    U6_PHASE2_PRIOR_SOLVE_CAP,
    U6_RETRO_MAX_TARGETS,
    U6_RETRO_RESERVE_AUX_EVALS,
    U6_RETRO_RESERVE_CAND_EVALS,
    U6_RETRO_RESERVE_SOLVES,
    U6_TOL,
    check_public_domain_guard,
)
from .u6_prior_quarantine import (
    AssessmentReceipt,
    DomainEvidenceStore,
    PriorPackage,
    PriorQuarantineRegistry,
    PublicPriorPackage,
    RevocationRecord,
)
from .u6_shared_proposer import (
    CandidateProposal,
    EventBudgetTracker,
    ProposalOutcome,
    build_single_orbit,
    canonical_asc_roles,
    propose_for_domain,
)


@dataclass
class DeployedDomainModel:
    domain_id: str
    model: ModelState
    wire_bits: str
    l_pf_bits: int
    wire_sha256: str
    permission_state: str          # 'verified_non_prior', 'assessed_prior_receipt', 'cold_trial_prediction', 'trial_link'
    certified_closure: bool
    can_be_donor: bool
    can_be_incumbent_fallback: bool
    latest_train_rob_err: float
    domain_epoch_id: int
    routing_digest: str
    dependency_digests: Tuple[str, ...]
    concept_id: Optional[str] = None
    active_receipt: Optional[AssessmentReceipt] = None


@dataclass
class EventStepTelemetry:
    event_idx: int
    event_id: str
    domain_id: str
    solves_used: int
    candidate_evals_used: int
    screen_evals_used: int
    auxiliary_evals_used: int
    surrogate_fg_evals_used: int
    phase1_solves_used: int
    active_refit_solves_used: int
    tier1_solves_used: int
    prior_solves_used: int
    phase3_solves_used: int
    retro_solves_used: int
    retro_cand_evals_used: int
    retro_aux_evals_used: int
    retro_targets_checked: int
    retro_targets_updated: int
    active_queries_made: int
    active_query_rows_added: int
    support_shifted: bool
    winner_status: str
    winner_source_kind: str
    winner_type_id: int
    winner_l_pf_bits: int
    winner_wire_bits: str
    winner_wire_sha256: str
    certified_closure: bool
    receipt_issued: bool
    receipt_certified: bool
    revocation_events: List[Dict[str, object]]
    truncated_by_budget: bool


def _symmetric_active_query_points(X_tr: np.ndarray) -> np.ndarray:
    """Generate 4 strictly S_4-equivariant, domain-renaming-invariant exploratory query points
    from the public TRAIN bounding box."""
    lo = np.min(X_tr, axis=0)
    hi = np.max(X_tr, axis=0)
    weights = (0.50, 0.25, 0.75, 0.85)
    pts = np.vstack([(1.0 - w) * lo + w * hi for w in weights])
    return pts.astype(np.float64)


class AdaptiveFlatEngine:
    """Ordinary AdaptiveFlat engine (supports NoPrior, WithPrior, and MatchedRevision modes).

    - Ordinary Flat (`matched_revision=False`): full common 36 / 144 / 256 / 256 budget
      directly accessible in main Phases 1–3 on EVERY event.
    - MatchedRevision (`matched_revision=True`): retains full unstructured flat archive of
      historical validated concepts + performs unstructured flat retroactive recheck on up to
      `max_retro_targets=4` uncertified/scarce domains using bounded `4 / 16 / 32` reservation
      on abundant events where >= 1 eligible target exists (strictly after FRESH_ASSESS).
    """

    def __init__(
        self,
        arm_name: str,
        use_prior: bool,
        prior_package: Optional[PublicPriorPackage | PriorPackage] = None,
        matched_revision: bool = False,
    ) -> None:
        self.arm_name = arm_name
        self.use_prior = bool(use_prior)
        self.matched_revision = bool(matched_revision)
        if self.use_prior and prior_package is not None:
            pub_pkg = prior_package.to_public() if isinstance(prior_package, PriorPackage) else prior_package
        else:
            pub_pkg = PublicPriorPackage("empty")
        self.prior_registry = PriorQuarantineRegistry(pub_pkg)
        self.domain_stores: Dict[str, DomainEvidenceStore] = {}
        self.deployed: Dict[str, DeployedDomainModel] = {}
        self._domain_creation_counter: int = 0
        self._concept_mint_counter: int = 0
        # Flat archive of validated concepts (in ordinary Flat, keyed by domain_id so new domain
        # concept replaces old; in MatchedRevision, retains ALL historical validated concepts!)
        self.concepts: Dict[str, ConceptSnapshotEntry] = {}
        self.concept_role_hints: Dict[str, Tuple[int, ...]] = {}
        self.domain_latest_concept_id: Dict[str, str] = {}
        self.active_queries_used: int = 0
        self.active_query_rows_used: int = 0
        self.contract_errors: List[str] = []
        self.event_telemetry: List[EventStepTelemetry] = []
        self.distinct_receipts_issued: int = 0

    def _get_or_create_store(self, domain_id: str) -> DomainEvidenceStore:
        if domain_id not in self.domain_stores:
            store = DomainEvidenceStore(domain_id=domain_id, creation_seq=self._domain_creation_counter)
            self._domain_creation_counter += 1
            self.domain_stores[domain_id] = store
        return self.domain_stores[domain_id]

    def _build_dictionary(self) -> CodingDictionary:
        priors = self.prior_registry.prior_snapshot_entries if not self.prior_registry.package.is_empty else ()
        return CodingDictionary.build(
            active_concepts=list(self.concepts.values()),
            prior_templates=priors,
        )

    def _routing_digest(self, domain_id: str, concept_id: Optional[str]) -> str:
        arch = "flat_matched" if self.matched_revision else "flat"
        return hashlib.sha256(f"{arch}|{domain_id}|{concept_id}".encode("utf-8")).hexdigest()

    def _eligible_retro_targets(self, exclude_domain_id: str) -> List[str]:
        """Unstructured flat pool of previously observed scarce-only uncertified domains,
        ranked identically by (-round(latest_train_rob_err, 6), -last_seen_event_idx, creation_seq)."""
        if not self.matched_revision:
            return []
        ranked: List[Tuple[Tuple[float, int, int], str]] = []
        for dom_id, store in self.domain_stores.items():
            if dom_id == exclude_domain_id:
                continue
            # Unconditional noninterference guard: NEVER touch domains that received abundant batches
            # (e.g. protected B1) or already hold certified closure!
            if store.has_ever_received_abundant:
                continue
            dep = self.deployed.get(dom_id)
            if dep is not None and dep.certified_closure:
                continue
            err = dep.latest_train_rob_err if dep is not None else math.inf
            key = (-round(float(err), 6), -store.last_seen_event_idx, store.creation_seq)
            ranked.append((key, dom_id))
        ranked.sort(key=lambda item: item[0])
        return [dom_id for _, dom_id in ranked[:U6_RETRO_MAX_TARGETS]]

    def _mint_concept(self, domain_id: str, model: ModelState) -> str:
        """Mint a verified donor concept into the flat archive."""
        br = model.primary_branch
        if model.has_unresolved_orbit:
            raise RuntimeError("Unresolved orbit cannot be minted as donor concept")
        self._concept_mint_counter += 1
        c_id = f"flat_c_{self._concept_mint_counter:04d}"
        entry = ConceptSnapshotEntry(
            concept_id=c_id,
            mint_seq=self._concept_mint_counter,
            type_id=br.type_id,
            quantized_params=br.params,
        )
        if not self.matched_revision:
            # Ordinary Flat overwrites the domain's previous concept in the flat archive
            old_cid = self.domain_latest_concept_id.get(domain_id)
            if old_cid is not None and old_cid in self.concepts:
                del self.concepts[old_cid]
                self.concept_role_hints.pop(old_cid, None)
                # Other domains can still be running a decoded trial from this donor.
                for dom_id, dep in self.deployed.items():
                    if dom_id == domain_id or (old_cid != dep.concept_id and old_cid not in dep.dependency_digests):
                        continue
                    store = self.domain_stores[dom_id]
                    store.increment_epoch(reset_train_window=False)
                    self.deployed[dom_id] = replace(
                        dep,
                        domain_epoch_id=store.domain_epoch_id,
                        concept_id=None if dep.concept_id == old_cid else dep.concept_id,
                        dependency_digests=tuple(cid for cid in dep.dependency_digests if cid != old_cid),
                        routing_digest=self._routing_digest(dom_id, self.domain_latest_concept_id.get(dom_id)),
                    )
        # MatchedRevision retains ALL historical validated concepts!
        self.concepts[c_id] = entry
        self.concept_role_hints[c_id] = br.orbit[0].roles
        self.domain_latest_concept_id[domain_id] = c_id
        return c_id

    def _run_retroactive_flat_recheck(
        self,
        new_concept_id: str,
        target_domains: List[str],
        budget: EventBudgetTracker,
    ) -> Tuple[int, int]:
        """Unstructured flat retroactive re-check inside reserved 4/16/32 sub-budget."""
        concept = self.concepts[new_concept_id]
        role_hint = self.concept_role_hints[new_concept_id]
        dictionary = self._build_dictionary()
        c_idx = dictionary.active_index(new_concept_id)
        checked = 0
        updated = 0

        for dom_id in target_domains:
            store = self.domain_stores[dom_id]
            if store.has_ever_received_abundant:
                continue  # Unconditional protected-abundant noninterference guard!
            dep = self.deployed.get(dom_id)
            if dep is not None and dep.certified_closure:
                continue  # Strict noninterference guard on certified domains
            X_t, y_t, _ = store.get_train_arrays()
            if X_t.shape[0] == 0:
                continue
            if not check_public_domain_guard(concept.type_id, role_hint, X_t):
                continue
            if not budget.charge_aux_eval(1, is_retro=True):
                break
            checked += 1

            # 1. Try frozen concept transfer (0 solves, +1 retro candidate eval)
            best_fit = None
            best_rob = math.inf
            asc_r = canonical_asc_roles(concept.type_id, role_hint)
            if budget.can_charge_retro_cand(1, U6_RETRO_RESERVE_CAND_EVALS):
                br_f = BranchState(
                    source_tag="01",
                    type_id=concept.type_id,
                    orbit=(OrbitMember(roles=asc_r, swap_bit=0),),
                    params=concept.quantized_params,
                    guard_clauses=(),
                    ref_index=c_idx,
                    refit_flag=False,
                )
                m_f, bits_f, l_pf_f, sha_f = wire_roundtrip(ModelState(branches=(br_f,)), dictionary)
                budget.charge_cand_eval(1, is_retro=True)
                pred_f = predict_decoded_model(m_f, X_t)
                if np.all(np.isfinite(pred_f)):
                    rob_f = robust_residual_scale(y_t - pred_f)
                    best_rob = rob_f
                    best_fit = (m_f, bits_f, l_pf_f, sha_f, rob_f)

            # 2. If frozen error > 0.35*tol and retro solve budget allows, refit concept structure (0 screen evals!)
            spec = CATALOG_BY_ID[concept.type_id]
            if best_rob > 0.35 * U6_TOL and budget.can_run_retro_solve(
                spec.n_restarts, U6_RETRO_RESERVE_SOLVES, U6_RETRO_RESERVE_CAND_EVALS
            ):
                orb = build_single_orbit(concept.type_id, asc_r, X_t)
                if orb is not None:
                    fit_r = fit_template_surrogate_and_decode(
                        type_id=orb.type_id,
                        semantic_roles=orb.semantic_roles,
                        orbit_members=orb.orbit_members,
                        is_semantic_reversed_singleton=orb.is_reversed_singleton,
                        source_tag="01",
                        ref_index=c_idx,
                        dictionary=dictionary,
                        X_tr=X_t,
                        y_tr=y_t,
                    )
                    budget.charge_solve(fit_r.surrogate_fg_evals, fit_r.candidate_evals_charged, is_retro=True)
                    if fit_r.status in ("OK", "OPT_TRUNCATED") and fit_r.model is not None:
                        if fit_r.train_rob_err < best_rob:
                            best_rob = fit_r.train_rob_err
                            best_fit = (fit_r.model, fit_r.wire_bits, fit_r.l_pf_bits, fit_r.wire_sha256, fit_r.train_rob_err)

            if best_fit is None:
                continue

            cur_err = dep.latest_train_rob_err if dep is not None else math.inf
            # Accept retroactive trial_link iff strict robust residual improvement >= 0.05 * tol
            if best_fit[4] + 0.05 * U6_TOL < cur_err:
                store.increment_epoch(reset_train_window=False)
                m_new, bits_new, l_pf_new, sha_new, rob_new = best_fit
                self.deployed[dom_id] = DeployedDomainModel(
                    domain_id=dom_id,
                    model=m_new,
                    wire_bits=bits_new,
                    l_pf_bits=l_pf_new,
                    wire_sha256=sha_new,
                    permission_state="trial_link",
                    certified_closure=False,
                    can_be_donor=False,
                    can_be_incumbent_fallback=False,
                    latest_train_rob_err=rob_new,
                    domain_epoch_id=store.domain_epoch_id,
                    routing_digest=self._routing_digest(dom_id, new_concept_id),
                    dependency_digests=(new_concept_id,),
                    concept_id=new_concept_id,
                    active_receipt=None,
                )
                updated += 1
        return checked, updated

    def observe_event(
        self,
        event_idx: int,
        event_id: str,
        domain_id: str,
        raw_rows: Sequence[Tuple[str, Tuple[float, float, float, float], float]],
        allow_active_queries: bool,
        query_callback: Optional[Callable[[str, np.ndarray, int], Sequence[Tuple[str, Tuple[float, float, float, float], float]]]] = None,
    ) -> EventStepTelemetry:
        """Process one event in strict Appendix B.4 execution order:
        (i) TRAIN-only split & support-shift check -> (ii) Main Phases 1-3 ->
        (iii) Winner selection -> (iv) Single-use FRESH_ASSESS revocation & certification ->
        (v) Retroactive flat revision (MatchedRevision only) within reserved sub-budget.
        """
        store = self._get_or_create_store(domain_id)
        _, new_assess, support_shifted = store.ingest_batch(raw_rows, event_idx=event_idx, is_active_query=False)
        is_abundant = len(new_assess) > 0

        # If support shifted, immediately clear certified_closure on deployed model
        if support_shifted and domain_id in self.deployed:
            old_dep = self.deployed[domain_id]
            self.deployed[domain_id] = DeployedDomainModel(
                **{**old_dep.__dict__, "certified_closure": False, "domain_epoch_id": store.domain_epoch_id, "active_receipt": None}
            )

        # Fair budget allocation (Appendix B.4):
        # Ordinary Flat: FULL 36 / 144 on EVERY event!
        # MatchedRevision: reserve 4 / 16 / 32 ONLY on abundant events with >= 1 eligible retro target.
        retro_targets = self._eligible_retro_targets(exclude_domain_id=domain_id) if (is_abundant and self.matched_revision) else []
        if retro_targets:
            main_solve_cap = U6_MAX_SOLVES_PER_EVENT - U6_RETRO_RESERVE_SOLVES
            main_cand_cap = U6_MAX_CANDIDATE_EVALS_PER_EVENT - U6_RETRO_RESERVE_CAND_EVALS
            main_aux_cap = U6_MAX_AUXILIARY_EVALS_PER_EVENT - U6_RETRO_RESERVE_AUX_EVALS
            retro_aux_cap = U6_RETRO_RESERVE_AUX_EVALS
        else:
            main_solve_cap = U6_MAX_SOLVES_PER_EVENT
            main_cand_cap = U6_MAX_CANDIDATE_EVALS_PER_EVENT
            main_aux_cap = U6_MAX_AUXILIARY_EVALS_PER_EVENT
            retro_aux_cap = 0

        budget = EventBudgetTracker(
            main_solve_cap=main_solve_cap,
            main_cand_eval_cap=main_cand_cap,
            main_aux_eval_cap=main_aux_cap,
            retro_aux_eval_cap=retro_aux_cap,
        )
        X_tr, y_tr, _ = store.get_train_arrays()
        dictionary = self._build_dictionary()

        # (ii)-(iii) Main Phases 1-3 & Winner Selection (strictly TRAIN-only!)
        outcome = propose_for_domain(
            domain_id=domain_id,
            domain_epoch_id=store.domain_epoch_id,
            X_tr=X_tr,
            y_tr=y_tr,
            dictionary=dictionary,
            prior_registry=self.prior_registry if not self.prior_registry.package.is_empty else None,
            budget=budget,
            active_concept_role_hints=self.concept_role_hints,
        )

        # Optional symmetric active query on scarce events (strictly gated by allow_active_queries!)
        queries_made = 0
        query_rows_added = 0
        if (
            allow_active_queries
            and not is_abundant
            and query_callback is not None
            and outcome.winner.fit_result.train_rob_err > 0.45 * U6_TOL
            and self.active_queries_used < U6_MAX_ACTIVE_QUERIES_PER_LINEAGE
            and self.active_query_rows_used + 4 <= U6_MAX_ACTIVE_QUERY_ROWS_PER_LINEAGE
            and budget.solves_used + 2 <= main_solve_cap
            and budget.cand_evals_used + 4 <= main_cand_cap
        ):
            X_q = _symmetric_active_query_points(X_tr)
            q_rows = query_callback(domain_id, X_q, self.active_queries_used + 1)
            store.ingest_batch(q_rows, event_idx=event_idx, is_active_query=True)
            self.active_queries_used += 1
            self.active_query_rows_used += len(q_rows)
            queries_made = 1
            query_rows_added = len(q_rows)
            X_tr, y_tr, _ = store.get_train_arrays()
            cont_outcome = propose_for_domain(
                domain_id=domain_id,
                domain_epoch_id=store.domain_epoch_id,
                X_tr=X_tr,
                y_tr=y_tr,
                dictionary=dictionary,
                prior_registry=self.prior_registry if not self.prior_registry.package.is_empty else None,
                budget=budget,
                active_concept_role_hints=self.concept_role_hints,
            )
            # If every continuation fit failed or exhausted budget without producing a valid new
            # candidate, retain the already-scored, already-paid pre-query winner honestly!
            if cont_outcome.winner.fit_result.status in ("OK", "OPT_TRUNCATED"):
                outcome = cont_outcome

        winner = outcome.winner
        win_model = winner.fit_result.model
        assert win_model is not None

        # Determine if predictor actually changed relative to existing deployed model
        prev_dep = self.deployed.get(domain_id)
        predictor_changed = (
            prev_dep is None
            or ast_structure_digest(prev_dep.model) != ast_structure_digest(win_model)
            or decoded_params_digest(prev_dep.model) != decoded_params_digest(win_model)
        )
        # Bind the deployment planned from TRAIN before any revocation or certification.
        authority_eligible = (
            is_abundant
            and not win_model.has_unresolved_orbit
            and winner.fit_result.status in ("OK", "OPT_TRUNCATED")
        )
        prev_route_cid = self.domain_latest_concept_id.get(domain_id)
        can_reuse_existing_concept = (
            authority_eligible and prev_dep is not None and not predictor_changed and not support_shifted
            and prev_route_cid is not None and prev_route_cid in self.concepts
        )
        if can_reuse_existing_concept:
            # A failed or scarce deployment can leave an older concept on the live route.
            routed_receipt = prev_dep.active_receipt or next(
                (r for r in reversed(store.receipt_history) if r.certified), None
            )
            can_reuse_existing_concept = routed_receipt is not None and routed_receipt.matches_deployment(
                win_model, self._routing_digest(domain_id, prev_route_cid), (prev_route_cid,), store.domain_epoch_id
            )
        if can_reuse_existing_concept:
            planned_cid = prev_route_cid
        elif authority_eligible:
            planned_cid = f"flat_c_{self._concept_mint_counter + 1:04d}"
        else:
            planned_cid = winner.concept_id
        route_cid = planned_cid if is_abundant else prev_route_cid
        r_digest = self._routing_digest(domain_id, route_cid)
        dep_digests = (planned_cid,) if planned_cid else ()
        route_or_dep_would_change = (
            prev_dep is not None
            and (r_digest != prev_dep.routing_digest or dep_digests != prev_dep.dependency_digests)
        )
        epoch_advanced_pre_assess = bool(support_shifted)
        if prev_dep is not None and not support_shifted and (
            predictor_changed or (prev_dep.certified_closure and route_or_dep_would_change)
        ):
            store.increment_epoch(reset_train_window=False)
            epoch_advanced_pre_assess = True
        inc_epoch_on_commit = bool(
            authority_eligible and route_or_dep_would_change and not epoch_advanced_pre_assess
        )

        # Permission & authority assignment BEFORE FRESH_ASSESS
        if not is_abundant:
            if winner.source_kind == "prior_template":
                perm_state = "cold_trial_prediction"
            else:
                perm_state = "trial_link"
            cert_closure = False
            can_donor = False
            can_incumbent = False
            receipt_issued = False
            receipt_certified = False
            active_receipt = None
            rev_events: List[Dict[str, object]] = []
            minted_cid = winner.concept_id
        else:
            # (iv) Assign monotone attempt_m STRICTLY BEFORE inspecting ANY FRESH_ASSESS outcome!
            store.reserve_next_attempt_m()
            X_val, y_val, val_uids = store.consume_fresh_assess_once(event_idx)
            rev_events = []

            # Revocation corroboration on already-fitted active relations
            if self.use_prior and not self.prior_registry.package.is_empty:
                for rel_id, rel_prop in outcome.tested_relations.items():
                    rel_spec = self.prior_registry.relations_by_id[rel_id]
                    if not self.prior_registry.is_relation_publicly_applicable(
                        rel_spec,
                        domain_id,
                        store.domain_epoch_id,
                        target_template_version=rel_prop.prior_template_version,
                    ):
                        rec = self.prior_registry.mark_unassessed(
                            rel_spec, event_idx, "relation_scope_expired_at_epoch", rel_prop.fit_result.status
                        )
                    elif not budget.charge_aux_eval(1):
                        rec = self.prior_registry.mark_unassessed(rel_spec, event_idx, "aux_eval_cap_reached")
                    else:
                        rec = self.prior_registry.evaluate_relation_revocation(
                            relation=rel_spec,
                            event_idx=event_idx,
                            fit_status=rel_prop.fit_result.status,
                            rel_model=rel_prop.fit_result.model,
                            rel_l_pf=rel_prop.fit_result.l_pf_bits,
                            winner_model=win_model,
                            winner_l_pf=winner.fit_result.l_pf_bits,
                            X_tr=X_tr,
                            y_tr=y_tr,
                            X_val=X_val,
                            y_val=y_val,
                            domain_epoch_id=store.domain_epoch_id,
                            target_template_version=rel_prop.prior_template_version,
                        )
                    rev_events.append(rec.__dict__.copy())
                for rel_spec in outcome.untested_relations:
                    rec = self.prior_registry.mark_unassessed(rel_spec, event_idx, "budget_or_guard_untested")
                    rev_events.append(rec.__dict__.copy())

            # Certification attempt on fixed winner W with its planned route.
            budget.charge_aux_eval(1)
            receipt, _ = store.attempt_certification(
                model=win_model,
                X_val=X_val,
                y_val=y_val,
                val_uids=val_uids,
                routing_digest=r_digest,
                dependency_digests=dep_digests,
                authority_eligible=authority_eligible,
                increment_epoch_on_cert_commit=inc_epoch_on_commit,
            )
            self.distinct_receipts_issued += 1
            receipt_issued = True
            receipt_certified = receipt.certified
            cert_closure = receipt.certified
            active_receipt = receipt if receipt.certified else None

            if winner.source_kind == "prior_template":
                perm_state = "assessed_prior_receipt" if cert_closure else "cold_trial_prediction"
            else:
                perm_state = "verified_non_prior" if cert_closure else "trial_link"

            can_donor = bool(cert_closure and not win_model.has_unresolved_orbit)
            can_incumbent = bool(cert_closure and not win_model.has_unresolved_orbit)
            if can_donor:
                minted_cid = prev_route_cid if can_reuse_existing_concept else self._mint_concept(domain_id, win_model)
                assert minted_cid == planned_cid
            else:
                store.active_receipt = None
                minted_cid = winner.concept_id
                actual_cid = prev_route_cid if prev_route_cid in self.concepts else minted_cid
                r_digest = self._routing_digest(domain_id, actual_cid)
                dep_digests = (actual_cid,) if actual_cid is not None else ()

        self.deployed[domain_id] = DeployedDomainModel(
            domain_id=domain_id,
            model=win_model,
            wire_bits=winner.fit_result.wire_bits,
            l_pf_bits=winner.fit_result.l_pf_bits,
            wire_sha256=winner.fit_result.wire_sha256,
            permission_state=perm_state,
            certified_closure=cert_closure,
            can_be_donor=can_donor,
            can_be_incumbent_fallback=can_incumbent,
            latest_train_rob_err=winner.fit_result.train_rob_err,
            domain_epoch_id=store.domain_epoch_id,
            routing_digest=r_digest,
            dependency_digests=dep_digests,
            concept_id=minted_cid,
            active_receipt=active_receipt,
        )

        # (v) Retroactive flat revision (MatchedRevision ONLY, strictly AFTER FRESH_ASSESS)
        retro_checked = 0
        retro_updated = 0
        if self.matched_revision and is_abundant and can_donor and minted_cid is not None and retro_targets:
            retro_checked, retro_updated = self._run_retroactive_flat_recheck(minted_cid, retro_targets, budget)

        # Hard ceiling invariant verification
        if budget.solves_used > U6_MAX_SOLVES_PER_EVENT:
            self.contract_errors.append(f"E{event_idx}: solves_used={budget.solves_used} > {U6_MAX_SOLVES_PER_EVENT}")
        if budget.cand_evals_used > U6_MAX_CANDIDATE_EVALS_PER_EVENT:
            self.contract_errors.append(f"E{event_idx}: cand_evals={budget.cand_evals_used} > {U6_MAX_CANDIDATE_EVALS_PER_EVENT}")
        if budget.screen_evals_used > U6_MAX_SCREEN_EVALS_PER_EVENT:
            self.contract_errors.append(f"E{event_idx}: screen_evals={budget.screen_evals_used} > {U6_MAX_SCREEN_EVALS_PER_EVENT}")
        if budget.aux_evals_used > U6_MAX_AUXILIARY_EVALS_PER_EVENT:
            self.contract_errors.append(f"E{event_idx}: aux_evals={budget.aux_evals_used} > {U6_MAX_AUXILIARY_EVALS_PER_EVENT}")
        if budget.active_refit_solves_used > U6_PHASE1_ACTIVE_REFIT_CAP:
            self.contract_errors.append(
                f"E{event_idx}: active_refit_solves={budget.active_refit_solves_used} > {U6_PHASE1_ACTIVE_REFIT_CAP}"
            )
        if budget.tier1_solves_used > U6_PHASE1_TIER1_CAP:
            self.contract_errors.append(
                f"E{event_idx}: tier1_solves={budget.tier1_solves_used} > {U6_PHASE1_TIER1_CAP}"
            )
        if budget.phase1_solves_used > U6_PHASE1_SOLVE_CAP:
            self.contract_errors.append(
                f"E{event_idx}: phase1_solves={budget.phase1_solves_used} > {U6_PHASE1_SOLVE_CAP}"
            )
        if budget.prior_solves_used > U6_PHASE2_PRIOR_SOLVE_CAP:
            self.contract_errors.append(
                f"E{event_idx}: prior_solves={budget.prior_solves_used} > {U6_PHASE2_PRIOR_SOLVE_CAP}"
            )
        if not self.use_prior and budget.prior_solves_used > 0:
            self.contract_errors.append(
                f"E{event_idx}: prior_solves={budget.prior_solves_used} > 0 on NoPrior arm"
            )
        if budget.active_refit_solves_used + budget.tier1_solves_used != budget.phase1_solves_used:
            self.contract_errors.append(
                f"E{event_idx}: active_refit+tier1={budget.active_refit_solves_used + budget.tier1_solves_used} != phase1={budget.phase1_solves_used}"
            )
        accounted_solves = (
            budget.phase1_solves_used
            + budget.prior_solves_used
            + budget.phase3_solves_used
            + budget.retro_solves_used
        )
        if accounted_solves != budget.solves_used:
            self.contract_errors.append(
                f"E{event_idx}: accounted_solves={accounted_solves} != solves_used={budget.solves_used}"
            )

        tel = EventStepTelemetry(
            event_idx=event_idx,
            event_id=event_id,
            domain_id=domain_id,
            solves_used=budget.solves_used,
            candidate_evals_used=budget.cand_evals_used,
            screen_evals_used=budget.screen_evals_used,
            auxiliary_evals_used=budget.aux_evals_used,
            surrogate_fg_evals_used=budget.surrogate_fg_evals_used,
            phase1_solves_used=budget.phase1_solves_used,
            active_refit_solves_used=budget.active_refit_solves_used,
            tier1_solves_used=budget.tier1_solves_used,
            prior_solves_used=budget.prior_solves_used,
            phase3_solves_used=budget.phase3_solves_used,
            retro_solves_used=budget.retro_solves_used,
            retro_cand_evals_used=budget.retro_cand_evals_used,
            retro_aux_evals_used=budget.retro_aux_evals_used,
            retro_targets_checked=retro_checked,
            retro_targets_updated=retro_updated,
            active_queries_made=queries_made,
            active_query_rows_added=query_rows_added,
            support_shifted=support_shifted,
            winner_status=winner.fit_result.status,
            winner_source_kind=winner.source_kind,
            winner_type_id=winner.type_id,
            winner_l_pf_bits=winner.fit_result.l_pf_bits,
            winner_wire_bits=winner.fit_result.wire_bits,
            winner_wire_sha256=winner.fit_result.wire_sha256,
            certified_closure=cert_closure,
            receipt_issued=receipt_issued,
            receipt_certified=receipt_certified,
            revocation_events=rev_events,
            truncated_by_budget=budget.truncated_by_budget,
        )
        self.event_telemetry.append(tel)
        return tel

    def predict_domain(self, domain_id: str, X: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Return (wire-decoded predictions, active_certified_closure) for domain_id.
        Recomputes LIVE routing & dependency digests from current engine state."""
        dep = self.deployed.get(domain_id)
        if dep is None:
            return np.zeros(X.shape[0], dtype=np.float64), False
        store = self.domain_stores[domain_id]
        live_cid = self.domain_latest_concept_id.get(domain_id)
        live_r_digest = self._routing_digest(domain_id, live_cid)
        live_dep_digests = (live_cid,) if live_cid else ()
        is_cert = bool(
            dep.certified_closure
            and dep.active_receipt is not None
            and live_cid is not None and live_cid in self.concepts
            and store.active_receipt is dep.active_receipt
            and dep.active_receipt.matches_deployment(
                dep.model, live_r_digest, live_dep_digests, store.domain_epoch_id
            )
        )
        preds = predict_decoded_model(dep.model, X)
        return preds, is_cert
