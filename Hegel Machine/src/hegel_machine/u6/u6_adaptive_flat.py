"""Ordinary AdaptiveFlat engines (NoPrior / WithPrior — full 36/160/360/256 main budget)
and strong source-aware capability-matched flat comparators
(`AdaptiveFlat_NoPrior_MatchedRevision`, `AdaptiveFlat_WithPrior_MatchedRevision`)
for U6 (`U6_FROZEN_SPEC_v6`, §0.3, §2.2–§2.4, §3.1).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .u6_coding_and_eb import (
    CodingDictionary,
    ConceptSnapshotEntry,
    ModelState,
    ast_structure_digest,
    decode_bits,
    decoded_params_digest,
    predict_decoded_model,
)
from .u6_manifest import (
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
    U6_RETRO_MAX_SCREEN_DOMAINS,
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
    compute_train_support_box,
)
from .u6_shared_proposer import (
    EventBudgetTracker,
    RetroEvalOutcome,
    canonical_asc_roles,
    compute_source_target_compat_rob,
    evaluate_and_select_retro_mdl,
    finite_baseline_cur_err,
    preferred_concepts_by_envelope,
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
    # V6 §2.3 recoverable snapshot provenance & cached TRAIN residuals
    encoding_snapshot_digest: str = ""
    branch_ref_identities: Tuple[Optional[str], ...] = ()
    train_residuals: Optional[Tuple[float, ...]] = None
    train_uids_sha256: str = ""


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
    main_aux_evals_used: int = 0
    winner_encoding_snapshot_digest: str = ""


def _symmetric_active_query_points(X_tr: np.ndarray) -> np.ndarray:
    """Generate 4 strictly S_4-equivariant, domain-renaming-invariant exploratory query points
    from the public TRAIN bounding box."""
    lo = np.min(X_tr, axis=0)
    hi = np.max(X_tr, axis=0)
    weights = (0.50, 0.25, 0.75, 0.85)
    pts = np.vstack([(1.0 - w) * lo + w * hi for w in weights])
    return pts.astype(np.float64)


def collect_open_retro_targets(
    domain_stores: Dict[str, DomainEvidenceStore],
    deployed: Dict[str, DeployedDomainModel],
    source_domain_id: str,
) -> Set[str]:
    """Shared open-target eligibility filter U_open (V6 §2.4):
    previously observed scarce-only, uncertified domains with >= 1 TRAIN row."""
    out: Set[str] = set()
    for dom_id, store in domain_stores.items():
        if dom_id == source_domain_id:
            continue
        if store.has_ever_received_abundant:
            continue
        dep = deployed.get(dom_id)
        if dep is not None and dep.certified_closure:
            continue
        X_t, _, _ = store.get_train_arrays()
        if X_t.shape[0] >= 1:
            out.add(dom_id)
    return out


def run_source_aware_pool(
    candidates: Set[str],
    source_domain_id: str,
    donor_concept: ConceptSnapshotEntry,
    donor_role_hint: Tuple[int, ...],
    dictionary: CodingDictionary,
    domain_stores: Dict[str, DomainEvidenceStore],
    deployed: Dict[str, DeployedDomainModel],
    meta_linked_all: Set[str],
    budget: EventBudgetTracker,
    on_accept_commit: Callable[[str, DomainEvidenceStore, RetroEvalOutcome], None],
) -> Tuple[int, int]:
    """Exact shared Stage-A / Stage-B source-aware retrieval routine (V6 §2.4).

    Executed identically by:
    - AdaptiveFlat_*_MatchedRevision on U_open,
    - U6_Tree_*_GraphDisabled_Diag on U_open (with exact bit-for-bit parity!),
    - U6_Tree_* Phase II on U_open \\ T_1.
    """
    if not candidates:
        return 0, 0
    c_idx = dictionary.active_index(donor_concept.concept_id)
    meta_linked = meta_linked_all & candidates

    stage_a_ordered: List[Tuple[Tuple[int, float, int, int], str, float]] = []
    for dom_id in candidates:
        store = domain_stores.get(dom_id)
        if store is None or dom_id == source_domain_id or store.has_ever_received_abundant:
            continue
        dep = deployed.get(dom_id)
        if dep is not None and dep.certified_closure:
            continue
        X_t, y_t, _ = store.get_train_arrays()
        if X_t.shape[0] == 0:
            continue
        cur_err_val = finite_baseline_cur_err(dep.latest_train_rob_err if dep is not None else None, y_t)
        key = (-int(dom_id in meta_linked), -round(cur_err_val, 6), -store.last_seen_event_idx, store.creation_seq)
        stage_a_ordered.append((key, dom_id, cur_err_val))
    stage_a_ordered.sort(key=lambda item: item[0])

    # Stage A: Tolerance-normalized compatibility screen (0 solves, 0 cand_evals, +1 retro_aux_eval)
    screened: List[Tuple[Tuple[int, float, float, int, int], str]] = []
    asc_r = canonical_asc_roles(donor_concept.type_id, donor_role_hint)
    for _, dom_id, cur_err_val in stage_a_ordered:
        if len(screened) >= U6_RETRO_MAX_SCREEN_DOMAINS:
            break
        if budget.remaining_retro_aux() <= max(1, min(len(screened) + 1, 4)):
            break
        store = domain_stores[dom_id]
        X_t, y_t, _ = store.get_train_arrays()
        if X_t.shape[0] == 0 or not check_public_domain_guard(donor_concept.type_id, asc_r, X_t):
            continue
        if not budget.charge_aux_eval(1, is_retro=True):
            break
        rob_scr = compute_source_target_compat_rob(donor_concept.type_id, donor_role_hint, X_t, y_t)
        rel_gain = ((cur_err_val - rob_scr) / max(cur_err_val, U6_TOL)) if math.isfinite(rob_scr) else -1e9
        rank_key = (
            -int(dom_id in meta_linked),
            -round(rel_gain, 6),
            -round(cur_err_val, 6),
            -store.last_seen_event_idx,
            store.creation_seq,
        )
        screened.append((rank_key, dom_id))

    screened.sort(key=lambda item: item[0])

    # Stage B: Ranked revision execution under exact E2 charge-before-work aligned Huber MDL
    checked = 0
    updated = 0
    for _, dom_id in screened:
        if not budget.can_charge_retro_aux(1) or not budget.can_charge_retro_cand(1, U6_RETRO_RESERVE_CAND_EVALS):
            budget.truncated_by_budget = True
            break
        store = domain_stores[dom_id]
        if store.has_ever_received_abundant:
            continue
        dep = deployed.get(dom_id)
        if dep is not None and dep.certified_closure:
            continue
        X_t, y_t, _ = store.get_train_arrays()
        if X_t.shape[0] == 0:
            continue
        cur_uids_sha = store.current_train_uids_sha256()
        res = evaluate_and_select_retro_mdl(
            concept=donor_concept,
            concept_idx=c_idx,
            origin_role_hint=donor_role_hint,
            dictionary=dictionary,
            X_t=X_t,
            y_t=y_t,
            cur_uids_sha=cur_uids_sha,
            dep_model=dep.model if dep is not None else None,
            dep_branch_ref_identities=dep.branch_ref_identities if dep is not None else None,
            dep_train_residuals=dep.train_residuals if dep is not None else None,
            dep_train_uids_sha256=dep.train_uids_sha256 if dep is not None else None,
            budget=budget,
        )
        if res.aux_exhausted:
            break
        if not res.admitted:
            continue
        checked += 1
        if res.updated:
            on_accept_commit(dom_id, store, res)
            updated += 1
    return checked, updated


class AdaptiveFlatEngine:
    """Ordinary AdaptiveFlat engine (supports NoPrior, WithPrior, and MatchedRevision modes).

    - Ordinary Flat (`matched_revision=False`): full common 36 / 160 / 360 / 256 budget
      directly accessible in main Phases 1–3 on EVERY event; retains immutable snapshot
      archive `dictionary_snapshots` so all historical wire_bits remain decodable.
    - MatchedRevision (`matched_revision=True`, both NoPrior & WithPrior): retains full
      unstructured non-destructive flat archive + TRAIN envelope cache (NO sublates DAG)
      and runs the exact shared Stage-A/B source-aware flat retriever inside the reserved
      `4 / 24 / 32` sub-budget on abundant events with >= 1 open target.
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
        self.concept_origin_envelopes: Dict[str, Tuple[Tuple[float, float], ...]] = {}
        self.domain_latest_concept_id: Dict[str, str] = {}
        # Immutable recoverable dictionary snapshot archive across ALL arms (V6 §2.3)
        self.dictionary_snapshots: Dict[str, CodingDictionary] = {}
        self.active_queries_used: int = 0
        self.active_query_rows_used: int = 0
        self.contract_errors: List[str] = []
        self.event_telemetry: List[EventStepTelemetry] = []
        self.distinct_receipts_issued: int = 0

    def ingest_prior_release(
        self,
        delta: PublicPriorPackage | PriorPackage,
        current_event_idx: Optional[int] = None,
    ) -> None:
        """Append event-indexed public prior delta (V6 §3.1). Strict NO-OP on NoPrior arms!
        Uses the unforgeable engine observation count `clock = len(self.event_telemetry)` as
        upper bound so neither omitted indices, spoofed future `current_event_idx=25`, nor
        out-of-order first observations can unlock future prior releases early!"""
        if not self.use_prior:
            return
        clock = len(self.event_telemetry)
        if current_event_idx is None:
            eff_idx = clock
        else:
            if not isinstance(current_event_idx, int) or isinstance(current_event_idx, bool) or current_event_idx < 0:
                raise ValueError(f"Invalid current_event_idx={current_event_idx!r}")
            if current_event_idx > clock:
                raise ValueError(
                    f"Future prior release clock {current_event_idx} exceeds observed event count {clock}!"
                )
            eff_idx = current_event_idx
        self.prior_registry.ingest_release(delta, current_event_idx=eff_idx)

    def _get_or_create_store(self, domain_id: str) -> DomainEvidenceStore:
        if domain_id not in self.domain_stores:
            store = DomainEvidenceStore(domain_id=domain_id, creation_seq=self._domain_creation_counter)
            self._domain_creation_counter += 1
            self.domain_stores[domain_id] = store
        return self.domain_stores[domain_id]

    def _build_dictionary(self, current_event_idx: Optional[int] = None) -> CodingDictionary:
        priors = (
            self.prior_registry.prior_snapshot_entries_for_event(current_event_idx)
            if (self.use_prior and not self.prior_registry.package.is_empty)
            else ()
        )
        dictionary = CodingDictionary.build(
            active_concepts=list(self.concepts.values()),
            prior_templates=priors,
        )
        self.dictionary_snapshots.setdefault(dictionary.snapshot_digest(), dictionary)
        return dictionary

    def decode_deployed_wire(self, domain_id: str) -> ModelState:
        """Verify historical wire decodability from immutable dictionary_snapshots (V6 §2.3)."""
        dep = self.deployed[domain_id]
        snap = self.dictionary_snapshots[dep.encoding_snapshot_digest]
        return decode_bits(dep.wire_bits, snap)

    def _routing_digest(self, domain_id: str, concept_id: Optional[str]) -> str:
        arch = "flat_matched" if self.matched_revision else "flat"
        return hashlib.sha256(f"{arch}|{domain_id}|{concept_id}".encode("utf-8")).hexdigest()

    def _active_prior_domain_links(
        self,
        source_domain_id: str,
        current_event_idx: Optional[int] = None,
    ) -> Set[str]:
        if not self.use_prior or self.prior_registry.package.is_empty:
            return set()
        return self.prior_registry.active_domain_links(source_domain_id, current_event_idx=current_event_idx)

    def _preferred_concepts_for_domain(self, domain_id: str, X_tr: np.ndarray) -> Optional[List[str]]:
        """Symmetric TRAIN-envelope ordering for MatchedRevision (V6 §2.2 E3); None for ordinary Flat."""
        if not self.matched_revision or not self.concepts:
            return None
        items = [
            (cid, entry.mint_seq, self.concept_origin_envelopes[cid])
            for cid, entry in self.concepts.items()
            if cid in self.concept_origin_envelopes
        ]
        return preferred_concepts_by_envelope(items, X_tr)

    def _mint_concept(self, domain_id: str, store: DomainEvidenceStore, model: ModelState) -> str:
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
            # (historical wire_bits remain decodable via self.dictionary_snapshots!)
            old_cid = self.domain_latest_concept_id.get(domain_id)
            if old_cid is not None and old_cid in self.concepts:
                del self.concepts[old_cid]
                self.concept_role_hints.pop(old_cid, None)
                self.concept_origin_envelopes.pop(old_cid, None)
                # Other domains can still be running a decoded trial from this donor.
                for dom_id, dep in self.deployed.items():
                    if dom_id == domain_id or (old_cid != dep.concept_id and old_cid not in dep.dependency_digests):
                        continue
                    d_store = self.domain_stores[dom_id]
                    d_store.increment_epoch(reset_train_window=False)
                    self.deployed[dom_id] = replace(
                        dep,
                        domain_epoch_id=d_store.domain_epoch_id,
                        concept_id=None if dep.concept_id == old_cid else dep.concept_id,
                        dependency_digests=tuple(cid for cid in dep.dependency_digests if cid != old_cid),
                        routing_digest=self._routing_digest(dom_id, self.domain_latest_concept_id.get(dom_id)),
                    )
        else:
            X_tr, _, _ = store.get_train_arrays()
            self.concept_origin_envelopes[c_id] = compute_train_support_box(X_tr)
        # MatchedRevision retains ALL historical validated concepts!
        self.concepts[c_id] = entry
        self.concept_role_hints[c_id] = br.orbit[0].roles
        self.domain_latest_concept_id[domain_id] = c_id
        return c_id

    def _run_retroactive_flat_recheck(
        self,
        source_domain_id: str,
        new_concept_id: str,
        u_open: Set[str],
        budget: EventBudgetTracker,
        current_event_idx: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Strong source-aware flat retroactive retrieval inside reserved 4/24/32 sub-budget (V6 §2.4)."""
        concept = self.concepts[new_concept_id]
        role_hint = self.concept_role_hints[new_concept_id]
        dictionary = self._build_dictionary(current_event_idx=current_event_idx)
        meta_linked_all = self._active_prior_domain_links(source_domain_id, current_event_idx=current_event_idx)

        def _commit(dom_id: str, store: DomainEvidenceStore, res: RetroEvalOutcome) -> None:
            assert res.model is not None
            store.increment_epoch(reset_train_window=False)
            self.deployed[dom_id] = DeployedDomainModel(
                domain_id=dom_id,
                model=res.model,
                wire_bits=res.wire_bits,
                l_pf_bits=res.l_pf_bits,
                wire_sha256=res.wire_sha256,
                permission_state="trial_link",
                certified_closure=False,
                can_be_donor=False,
                can_be_incumbent_fallback=False,
                latest_train_rob_err=res.train_rob_err,
                domain_epoch_id=store.domain_epoch_id,
                routing_digest=self._routing_digest(dom_id, new_concept_id),
                dependency_digests=(new_concept_id,),
                concept_id=new_concept_id,
                active_receipt=None,
                encoding_snapshot_digest=res.encoding_snapshot_digest,
                branch_ref_identities=res.branch_ref_identities,
                train_residuals=res.train_residuals,
                train_uids_sha256=store.current_train_uids_sha256(),
            )

        return run_source_aware_pool(
            candidates=u_open,
            source_domain_id=source_domain_id,
            donor_concept=concept,
            donor_role_hint=role_hint,
            dictionary=dictionary,
            domain_stores=self.domain_stores,
            deployed=self.deployed,
            meta_linked_all=meta_linked_all,
            budget=budget,
            on_accept_commit=_commit,
        )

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

        # If support shifted, immediately clear certified_closure and cached TRAIN residuals
        if support_shifted and domain_id in self.deployed:
            old_dep = self.deployed[domain_id]
            self.deployed[domain_id] = replace(
                old_dep,
                certified_closure=False,
                domain_epoch_id=store.domain_epoch_id,
                active_receipt=None,
                train_residuals=None,
                train_uids_sha256="",
            )

        # Fair budget allocation (V6 §2.3–§2.4):
        # Ordinary Flat: FULL 36 / 160 / 360 / 256 on EVERY event!
        # MatchedRevision: reserve 4 / 24 / 32 iff is_abundant and len(U_open) > 0.
        u_open_pre = (
            collect_open_retro_targets(self.domain_stores, self.deployed, domain_id)
            if (is_abundant and self.matched_revision)
            else set()
        )
        has_retro = bool(is_abundant and self.matched_revision and len(u_open_pre) > 0)
        if has_retro:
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
        winner_uids_sha = store.current_train_uids_sha256()
        dictionary = self._build_dictionary(current_event_idx=event_idx)
        dict_snap_digest = dictionary.snapshot_digest()
        pref_cids = self._preferred_concepts_for_domain(domain_id, X_tr)

        # (ii)-(iii) Main Phases 1-3 & Winner Selection (strictly TRAIN-only!)
        outcome = propose_for_domain(
            domain_id=domain_id,
            domain_epoch_id=store.domain_epoch_id,
            X_tr=X_tr,
            y_tr=y_tr,
            dictionary=dictionary,
            prior_registry=self.prior_registry if (self.use_prior and not self.prior_registry.package.is_empty) else None,
            budget=budget,
            active_concept_role_hints=self.concept_role_hints,
            preferred_concept_ids=pref_cids,
            current_event_idx=event_idx,
            train_uids_sha256=winner_uids_sha,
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
            cont_uids_sha = store.current_train_uids_sha256()
            cont_pref_cids = self._preferred_concepts_for_domain(domain_id, X_tr)
            cont_outcome = propose_for_domain(
                domain_id=domain_id,
                domain_epoch_id=store.domain_epoch_id,
                X_tr=X_tr,
                y_tr=y_tr,
                dictionary=dictionary,
                prior_registry=self.prior_registry if (self.use_prior and not self.prior_registry.package.is_empty) else None,
                budget=budget,
                active_concept_role_hints=self.concept_role_hints,
                preferred_concept_ids=cont_pref_cids,
                current_event_idx=event_idx,
                train_uids_sha256=cont_uids_sha,
            )
            # If every continuation fit failed or exhausted budget without producing a valid new
            # candidate, retain the already-scored, already-paid pre-query winner honestly!
            if cont_outcome.winner.fit_result.status in ("OK", "OPT_TRUNCATED"):
                outcome = cont_outcome
                winner_uids_sha = cont_uids_sha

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
        if prev_dep is not None and not support_shifted and predictor_changed:
            store.increment_epoch(reset_train_window=False)
            epoch_advanced_pre_assess = True
        inc_epoch_on_commit = bool(
            authority_eligible and route_or_dep_would_change and not epoch_advanced_pre_assess
        )

        # Permission & authority assignment BEFORE FRESH_ASSESS
        if not is_abundant:
            store.active_receipt = None
            if (
                prev_dep is not None
                and not support_shifted
                and not epoch_advanced_pre_assess
                and prev_dep.certified_closure
                and route_or_dep_would_change
            ):
                store.increment_epoch(reset_train_window=False)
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
                        current_event_idx=event_idx,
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

            # Certification attempt on fixed winner W with its planned route (strictly charge-before-work!).
            if not budget.can_charge_main_aux(1):
                budget.truncated_by_budget = True
                store.discard_pending_assess_without_cert()
                store.active_receipt = None
                receipt_issued = False
                receipt_certified = False
                cert_closure = False
                active_receipt = None
                perm_state = "cold_trial_prediction" if winner.source_kind == "prior_template" else "trial_link"
                can_donor = False
                can_incumbent = False
                minted_cid = winner.concept_id
                actual_cid = prev_route_cid if prev_route_cid in self.concepts else minted_cid
                r_digest = self._routing_digest(domain_id, actual_cid)
                dep_digests = (actual_cid,) if actual_cid is not None else ()
            else:
                charged_cert = budget.charge_aux_eval(1, is_retro=False)
                assert charged_cert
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
                    minted_cid = prev_route_cid if can_reuse_existing_concept else self._mint_concept(domain_id, store, win_model)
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
            encoding_snapshot_digest=dict_snap_digest,
            branch_ref_identities=dictionary.resolve_model_ref_identities(win_model),
            train_residuals=winner.fit_result.train_residuals,
            train_uids_sha256=winner_uids_sha,
        )

        # (v) Retroactive flat revision (MatchedRevision ONLY, strictly AFTER FRESH_ASSESS;
        # fires identically whether minted_cid was newly minted OR reused!)
        retro_checked = 0
        retro_updated = 0
        if self.matched_revision and is_abundant and can_donor and minted_cid is not None and has_retro:
            u_open_post = collect_open_retro_targets(self.domain_stores, self.deployed, domain_id)
            if u_open_post:
                retro_checked, retro_updated = self._run_retroactive_flat_recheck(
                    domain_id, minted_cid, u_open_post, budget, current_event_idx=event_idx
                )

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
            main_aux_evals_used=budget.main_aux_evals_used,
            winner_encoding_snapshot_digest=dict_snap_digest,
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
