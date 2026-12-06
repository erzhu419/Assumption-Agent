"""Hegel Machine U6 Living-Tree Engine (`U6_Tree_NoPrior`, `U6_Tree_WithPrior`, and
dev-only `U6_Tree_*_GraphDisabled_Diag`): non-destructive Aufhebung derivation DAG,
preserved ancestor provenance, atomically metered blanket-scoped 2-phase retroactive
revision, recoverable snapshot archive, and immediate epoch/certificate invalidation
(`U6_FROZEN_SPEC_v6`, §0.3, §2.2–§2.4, §3.1).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .u6_adaptive_flat import (
    DeployedDomainModel,
    EventStepTelemetry,
    _symmetric_active_query_points,
    collect_open_retro_targets,
    run_source_aware_pool,
)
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
    evaluate_and_select_retro_mdl,
    finite_baseline_cur_err,
    preferred_concepts_by_envelope,
    propose_for_domain,
)


@dataclass
class TreeConceptNode:
    concept_id: str
    mint_seq: int
    type_id: int
    quantized_params: Tuple[float, ...]
    role_hint: Tuple[int, ...]
    origin_domain_id: str
    origin_epoch_id: int
    # Descriptive empirical covariate envelope from origin TRAIN rows ONLY (no auto authority!)
    origin_train_envelope: Tuple[Tuple[float, float], ...]
    origin_receipt: AssessmentReceipt
    sublates: Tuple[str, ...] = ()  # Directed acyclic derivation pointers: C_high -> C_low


class U6TreeEngine:
    """Non-destructive Aufhebung tree engine with acyclic derivation DAG, preserved ancestor
    concepts in I_active, blanket-scoped retroactive revision, and exact epoch invalidation."""

    def __init__(
        self,
        arm_name: str,
        use_prior: bool,
        prior_package: Optional[PublicPriorPackage | PriorPackage] = None,
        graph_disabled: bool = False,
    ) -> None:
        self.arm_name = arm_name
        self.use_prior = bool(use_prior)
        self.graph_disabled = bool(graph_disabled)
        if self.use_prior and prior_package is not None:
            pub_pkg = prior_package.to_public() if isinstance(prior_package, PriorPackage) else prior_package
        else:
            pub_pkg = PublicPriorPackage("empty")
        self.prior_registry = PriorQuarantineRegistry(pub_pkg)
        self.domain_stores: Dict[str, DomainEvidenceStore] = {}
        self.deployed: Dict[str, DeployedDomainModel] = {}
        self._domain_creation_counter: int = 0
        self._concept_mint_counter: int = 0

        # Non-destructive concept pool (ALL certified concepts including sublated ancestors stay active!)
        self.nodes: Dict[str, TreeConceptNode] = {}
        # Directed derivation DAG edges: child_cid -> set of parent/sublated ancestor cids
        self.sublates_edges: Dict[str, Set[str]] = {}
        # Predictive routing table (explicitly separated from derivation DAG!): domain_id -> concept_id
        self.routing_table: Dict[str, str] = {}
        # Blanket membership: concept_id -> set of linked domain_ids (blanket neighbors)
        self.concept_blanket_domains: Dict[str, Set[str]] = {}
        # Immutable recoverable dictionary snapshot archive (V6 §2.3)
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

    def _active_prior_domain_links(
        self,
        source_domain_id: str,
        current_event_idx: Optional[int] = None,
    ) -> Set[str]:
        """Dynamic per-relation active prior links (V6 §2.4): empty on NoPrior arms."""
        if not self.use_prior or self.prior_registry.package.is_empty:
            return set()
        return self.prior_registry.active_domain_links(source_domain_id, current_event_idx=current_event_idx)

    def _get_or_create_store(self, domain_id: str) -> DomainEvidenceStore:
        if domain_id not in self.domain_stores:
            store = DomainEvidenceStore(domain_id=domain_id, creation_seq=self._domain_creation_counter)
            self._domain_creation_counter += 1
            self.domain_stores[domain_id] = store
        return self.domain_stores[domain_id]

    def _build_dictionary(self, current_event_idx: Optional[int] = None) -> CodingDictionary:
        act = [
            ConceptSnapshotEntry(
                concept_id=n.concept_id,
                mint_seq=n.mint_seq,
                type_id=n.type_id,
                quantized_params=n.quantized_params,
            )
            for n in self.nodes.values()
        ]
        priors = (
            self.prior_registry.prior_snapshot_entries_for_event(current_event_idx)
            if (self.use_prior and not self.prior_registry.package.is_empty)
            else ()
        )
        dictionary = CodingDictionary.build(active_concepts=act, prior_templates=priors)
        self.dictionary_snapshots.setdefault(dictionary.snapshot_digest(), dictionary)
        return dictionary

    def decode_deployed_wire(self, domain_id: str) -> ModelState:
        """Verify historical wire decodability from immutable dictionary_snapshots (V6 §2.3)."""
        dep = self.deployed[domain_id]
        snap = self.dictionary_snapshots[dep.encoding_snapshot_digest]
        return decode_bits(dep.wire_bits, snap)

    def _ancestors(self, concept_id: str) -> Set[str]:
        """Full transitive closure Anc(concept_id) in sublates_edges."""
        visited: Set[str] = set()
        stack: List[str] = list(self.sublates_edges.get(concept_id, ()))
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            for nxt in self.sublates_edges.get(u, ()):
                if nxt not in visited:
                    stack.append(nxt)
        return visited

    def _concept_role_hints(self) -> Dict[str, Tuple[int, ...]]:
        return {cid: n.role_hint for cid, n in self.nodes.items()}

    def _routing_digest_with_sublates(
        self, domain_id: str, concept_id: Optional[str], sublates: Tuple[str, ...]
    ) -> str:
        return hashlib.sha256(f"tree|{domain_id}|{concept_id}|{tuple(sorted(sublates))}".encode("utf-8")).hexdigest()

    def _routing_digest(self, domain_id: str, concept_id: Optional[str]) -> str:
        sub = tuple(sorted(self.sublates_edges.get(concept_id, set()))) if concept_id else ()
        return self._routing_digest_with_sublates(domain_id, concept_id, sub)

    def is_dag_acyclic(self) -> bool:
        """Verify strict acyclicity of the sublates derivation DAG via 3-color DFS."""
        color: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

        def dfs(u: str) -> bool:
            color[u] = 1
            for v in self.sublates_edges.get(u, ()):
                c = color.get(v, 0)
                if c == 1:
                    return False
                if c == 0 and not dfs(v):
                    return False
            color[u] = 2
            return True

        for node_id in self.nodes:
            if color.get(node_id, 0) == 0:
                if not dfs(node_id):
                    return False
        return True

    def _mint_concept_non_destructive(
        self,
        domain_id: str,
        store: DomainEvidenceStore,
        model: ModelState,
        receipt: AssessmentReceipt,
        sublated_ancestor_cid: Optional[str],
        budget: EventBudgetTracker,
    ) -> Optional[str]:
        """Mint new certified concept node while PRESERVING sublated ancestor in I_active.

        V6 §2.4 Atomic Metering: checks budget.charge_aux_eval(1) FIRST before mutating
        DAG edges or copying inherited ancestor blanket!
        """
        if model.has_unresolved_orbit:
            raise RuntimeError("Unresolved orbit cannot be minted as tree concept")
        if not budget.charge_aux_eval(1, is_retro=False):
            return None
        br = model.primary_branch
        self._concept_mint_counter += 1
        c_id = f"tree_c_{self._concept_mint_counter:04d}"
        X_tr, _, _ = store.get_train_arrays()
        env = compute_train_support_box(X_tr)
        sublates_tup = (sublated_ancestor_cid,) if (sublated_ancestor_cid and sublated_ancestor_cid in self.nodes) else ()

        node = TreeConceptNode(
            concept_id=c_id,
            mint_seq=self._concept_mint_counter,
            type_id=br.type_id,
            quantized_params=br.params,
            role_hint=br.orbit[0].roles,
            origin_domain_id=domain_id,
            origin_epoch_id=store.domain_epoch_id,
            origin_train_envelope=env,
            origin_receipt=receipt,
            sublates=sublates_tup,
        )
        # Non-destructive: NEVER delete sublated_ancestor_cid from self.nodes!
        self.nodes[c_id] = node
        self.sublates_edges[c_id] = set(sublates_tup)
        if not self.is_dag_acyclic():
            del self.nodes[c_id]
            del self.sublates_edges[c_id]
            raise RuntimeError(f"Cycle detected in sublates DAG when minting {c_id} -> {sublates_tup}")

        # Update predictive routing table (separate from derivation DAG)
        self.routing_table[domain_id] = c_id
        # Blanket inheritance: new concept inherits origin domain + sublated ancestor's blanket
        blanket = {domain_id}
        if sublated_ancestor_cid and sublated_ancestor_cid in self.concept_blanket_domains:
            blanket |= self.concept_blanket_domains[sublated_ancestor_cid]
        self.concept_blanket_domains[c_id] = blanket
        return c_id

    def _run_retroactive_two_phase(
        self,
        source_domain_id: str,
        new_concept_id: str,
        u_open: Set[str],
        budget: EventBudgetTracker,
        current_event_idx: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Atomically metered 2-phase Aufhebung blanket + shared Stage-A/B retroactive revision
        (V6 §2.4). When graph_disabled=True (dev-only GraphDisabled_Diag), skips Phase-I lookup
        (0 charge) and accepted-retro blanket write (0 charge), matching MatchedRevision bit-for-bit!
        """
        if not u_open:
            return 0, 0
        node = self.nodes[new_concept_id]
        donor_concept = ConceptSnapshotEntry(
            concept_id=node.concept_id,
            mint_seq=node.mint_seq,
            type_id=node.type_id,
            quantized_params=node.quantized_params,
        )
        dictionary = self._build_dictionary(current_event_idx=current_event_idx)
        c_idx = dictionary.active_index(new_concept_id)
        meta_linked_all = self._active_prior_domain_links(source_domain_id, current_event_idx=current_event_idx)

        def _commit_retro(dom_id: str, store: DomainEvidenceStore, res: RetroEvalOutcome) -> None:
            assert res.model is not None
            store.increment_epoch(reset_train_window=False)
            self.routing_table[dom_id] = new_concept_id
            # V6 §2.4 Atomic accepted-retro blanket write metering (0-charge no-op when graph_disabled!)
            if not self.graph_disabled:
                if budget.charge_aux_eval(1, is_retro=True):
                    self.concept_blanket_domains.setdefault(new_concept_id, set()).add(dom_id)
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

        # Dev-only GraphDisabled_Diag: 0 lookup charge + 0 blanket write charge -> shared pool on U_open
        if self.graph_disabled:
            return run_source_aware_pool(
                candidates=u_open,
                source_domain_id=source_domain_id,
                donor_concept=donor_concept,
                donor_role_hint=node.role_hint,
                dictionary=dictionary,
                domain_stores=self.domain_stores,
                deployed=self.deployed,
                meta_linked_all=meta_linked_all,
                budget=budget,
                on_accept_commit=_commit_retro,
            )

        # Phase I: Tier-1 Aufhebung derivation DAG blanket traversal (+1 retro_aux_eval up front)
        if not budget.charge_aux_eval(1, is_retro=True):
            return 0, 0
        anc_set = {new_concept_id} | self._ancestors(new_concept_id)
        t1_raw: Set[str] = set()
        for cid in anc_set:
            t1_raw |= self.concept_blanket_domains.get(cid, set())
        t1_doms = t1_raw & u_open

        asc_r = canonical_asc_roles(node.type_id, node.role_hint)
        t1_ordered: List[Tuple[Tuple[float, int, int], str]] = []
        for dom_id in t1_doms:
            store = self.domain_stores[dom_id]
            if store.has_ever_received_abundant:
                continue
            dep = self.deployed.get(dom_id)
            if dep is not None and dep.certified_closure:
                continue
            X_t, y_t, _ = store.get_train_arrays()
            if X_t.shape[0] == 0 or not check_public_domain_guard(node.type_id, asc_r, X_t):
                continue
            cur_err_val = finite_baseline_cur_err(dep.latest_train_rob_err if dep is not None else None, y_t)
            t1_ordered.append(((-round(cur_err_val, 6), -store.last_seen_event_idx, store.creation_seq), dom_id))
        t1_ordered.sort(key=lambda item: item[0])

        checked = 0
        updated = 0
        for _, dom_id in t1_ordered:
            if not budget.can_charge_retro_aux(1) or not budget.can_charge_retro_cand(1, U6_RETRO_RESERVE_CAND_EVALS):
                budget.truncated_by_budget = True
                break
            store = self.domain_stores[dom_id]
            dep = self.deployed.get(dom_id)
            X_t, y_t, _ = store.get_train_arrays()
            cur_uids_sha = store.current_train_uids_sha256()
            res = evaluate_and_select_retro_mdl(
                concept=donor_concept,
                concept_idx=c_idx,
                origin_role_hint=node.role_hint,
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
                _commit_retro(dom_id, store, res)
                updated += 1

        # Phase II: Remainder T_rest = U_open \ T_1 via shared Stage-A/B source-aware pool
        t_rest = u_open - t1_doms
        if (
            t_rest
            and budget.retro_aux_evals_used + 2 <= U6_RETRO_RESERVE_AUX_EVALS
            and budget.can_charge_retro_aux(2)
            and budget.can_charge_retro_cand(1, U6_RETRO_RESERVE_CAND_EVALS)
        ):
            c2, u2 = run_source_aware_pool(
                candidates=t_rest,
                source_domain_id=source_domain_id,
                donor_concept=donor_concept,
                donor_role_hint=node.role_hint,
                dictionary=dictionary,
                domain_stores=self.domain_stores,
                deployed=self.deployed,
                meta_linked_all=meta_linked_all,
                budget=budget,
                on_accept_commit=_commit_retro,
            )
            checked += c2
            updated += u2
        return checked, updated

    def _preferred_concepts_for_domain(self, domain_id: str, X_tr: np.ndarray) -> List[str]:
        """Exact S_4-permutation-invariant envelope proximity via math.fsum(sorted(axis_gaps))
        (V6 §2.2 E3; identical to MatchedRevision)."""
        if not self.nodes:
            return []
        items = [(cid, node.mint_seq, node.origin_train_envelope) for cid, node in self.nodes.items()]
        return preferred_concepts_by_envelope(items, X_tr)

    def observe_event(
        self,
        event_idx: int,
        event_id: str,
        domain_id: str,
        raw_rows: Sequence[Tuple[str, Tuple[float, float, float, float], float]],
        allow_active_queries: bool,
        query_callback: Optional[Callable[[str, np.ndarray, int], Sequence[Tuple[str, Tuple[float, float, float, float], float]]]] = None,
    ) -> EventStepTelemetry:
        store = self._get_or_create_store(domain_id)
        _, new_assess, support_shifted = store.ingest_batch(raw_rows, event_idx=event_idx, is_active_query=False)
        is_abundant = len(new_assess) > 0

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

        # Identical reservation policy (V6 §2.4): reserve 4/24/32 iff is_abundant and len(U_open) > 0
        u_open_pre = collect_open_retro_targets(self.domain_stores, self.deployed, domain_id) if is_abundant else set()
        has_retro = bool(is_abundant and len(u_open_pre) > 0)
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

        outcome = propose_for_domain(
            domain_id=domain_id,
            domain_epoch_id=store.domain_epoch_id,
            X_tr=X_tr,
            y_tr=y_tr,
            dictionary=dictionary,
            prior_registry=self.prior_registry if (self.use_prior and not self.prior_registry.package.is_empty) else None,
            budget=budget,
            active_concept_role_hints=self._concept_role_hints(),
            preferred_concept_ids=pref_cids,
            current_event_idx=event_idx,
            train_uids_sha256=winner_uids_sha,
        )

        # Optional symmetric active query on scarce events (strictly gated by allow_active_queries)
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
                active_concept_role_hints=self._concept_role_hints(),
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
        prev_route_cid = self.routing_table.get(domain_id)
        routed_node = self.nodes.get(prev_route_cid) if prev_route_cid is not None else None
        # A retroactive route can belong to another domain. A failed shift can also
        # leave a route in place after its origin epoch has ended.
        can_reuse_existing_concept = (
            authority_eligible
            and prev_dep is not None
            and not predictor_changed
            and not support_shifted
            and routed_node is not None
            and routed_node.origin_domain_id == domain_id
            and routed_node.origin_receipt.matches_deployment(
                win_model,
                self._routing_digest(domain_id, prev_route_cid),
                (routed_node.concept_id,),
                store.domain_epoch_id,
            )
        )
        sublated_anc = None
        if authority_eligible and not can_reuse_existing_concept:
            planned_cid = f"tree_c_{self._concept_mint_counter + 1:04d}"
            if routed_node is not None and (
                routed_node.origin_domain_id == domain_id or support_shifted or predictor_changed
            ):
                sublated_anc = prev_route_cid
            planned_sub = (sublated_anc,) if sublated_anc is not None else ()
            planned_r_digest = self._routing_digest_with_sublates(domain_id, planned_cid, planned_sub)
        else:
            planned_cid = prev_route_cid if can_reuse_existing_concept else winner.concept_id
            planned_r_digest = self._routing_digest(domain_id, planned_cid)
        planned_dep_digests = (planned_cid,) if planned_cid else ()
        route_or_dep_would_change = (
            prev_dep is not None
            and (planned_r_digest != prev_dep.routing_digest or planned_dep_digests != prev_dep.dependency_digests)
        )
        epoch_advanced_pre_assess = bool(support_shifted)
        if prev_dep is not None and not support_shifted and predictor_changed:
            store.increment_epoch(reset_train_window=False)
            epoch_advanced_pre_assess = True
        inc_epoch_on_commit = bool(
            authority_eligible and route_or_dep_would_change and not epoch_advanced_pre_assess
        )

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
            perm_state = "cold_trial_prediction" if winner.source_kind == "prior_template" else "trial_link"
            cert_closure = False
            can_donor = False
            can_incumbent = False
            receipt_issued = False
            receipt_certified = False
            active_receipt = None
            rev_events: List[Dict[str, object]] = []
            minted_cid = winner.concept_id
            # V6 §2.4 Atomic main-event blanket insertion (unresolved orbits & mismatched roles excluded!)
            if minted_cid is not None and minted_cid in self.nodes:
                node_ref = self.nodes[minted_cid]
                br_w = win_model.primary_branch
                if (
                    not win_model.has_unresolved_orbit
                    and br_w.type_id == node_ref.type_id
                    and canonical_asc_roles(br_w.type_id, br_w.orbit[0].roles)
                    == canonical_asc_roles(node_ref.type_id, node_ref.role_hint)
                    and domain_id not in self.concept_blanket_domains.get(minted_cid, set())
                ):
                    if budget.charge_aux_eval(1, is_retro=False):
                        self.concept_blanket_domains.setdefault(minted_cid, set()).add(domain_id)
        else:
            # (iv) Assign monotone attempt_m STRICTLY BEFORE inspecting ANY FRESH_ASSESS outcome!
            store.reserve_next_attempt_m()
            X_val, y_val, val_uids = store.consume_fresh_assess_once(event_idx)
            rev_events = []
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

            # Atomic charge-before-work check: certifying a new concept requires BOTH
            # +1 main aux for certification AND +1 main aux for _mint_concept_non_destructive
            # so a certified receipt or commit-epoch bump can NEVER be issued for an uncommitted route!
            need_mint = bool(authority_eligible and not can_reuse_existing_concept)
            needed_cert_aux = 2 if need_mint else 1
            if not budget.can_charge_main_aux(needed_cert_aux):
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
            else:
                charged_cert = budget.charge_aux_eval(1, is_retro=False)
                assert charged_cert
                receipt, _ = store.attempt_certification(
                    model=win_model,
                    X_val=X_val,
                    y_val=y_val,
                    val_uids=val_uids,
                    routing_digest=planned_r_digest,
                    dependency_digests=planned_dep_digests,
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

                if not receipt.certified:
                    store.active_receipt = None
                    minted_cid = winner.concept_id
                elif can_reuse_existing_concept:
                    assert routed_node is not None
                    minted_cid = routed_node.concept_id
                    routed_node.origin_receipt = receipt
                else:
                    # Non-destructive Aufhebung: guaranteed aux availability checked atomically above!
                    minted_cid_opt = self._mint_concept_non_destructive(
                        domain_id=domain_id,
                        store=store,
                        model=win_model,
                        receipt=receipt,
                        sublated_ancestor_cid=sublated_anc,
                        budget=budget,
                    )
                    if minted_cid_opt is None:
                        raise RuntimeError("Unexpected aux exhaustion after atomic cert+mint pre-check")
                    minted_cid = minted_cid_opt
                    assert minted_cid == planned_cid

            # V6 §2.4 Atomic blanket cleanup upon certifying on an unrelated concept
            if cert_closure and minted_cid is not None and minted_cid in self.nodes:
                anc_set = self._ancestors(minted_cid)
                for old_cid in sorted(self.concept_blanket_domains.keys()):
                    if old_cid == minted_cid or old_cid in anc_set:
                        continue
                    if domain_id in self.concept_blanket_domains[old_cid]:
                        if budget.charge_aux_eval(1, is_retro=False):
                            self.concept_blanket_domains[old_cid].discard(domain_id)
                        else:
                            break

        deployed_route_cid = minted_cid
        if is_abundant and not cert_closure and routed_node is not None:
            deployed_route_cid = prev_route_cid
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
            routing_digest=self._routing_digest(domain_id, deployed_route_cid),
            dependency_digests=(deployed_route_cid,) if deployed_route_cid else (),
            concept_id=minted_cid,
            active_receipt=active_receipt,
            encoding_snapshot_digest=dict_snap_digest,
            branch_ref_identities=dictionary.resolve_model_ref_identities(win_model),
            train_residuals=winner.fit_result.train_residuals,
            train_uids_sha256=winner_uids_sha,
        )

        # (v) Two-phase retroactive revision strictly AFTER FRESH_ASSESS
        # (identical trigger whether minted_cid was newly minted OR reused!)
        retro_checked = 0
        retro_updated = 0
        if is_abundant and can_donor and minted_cid is not None and has_retro:
            u_open_post = collect_open_retro_targets(self.domain_stores, self.deployed, domain_id)
            if u_open_post:
                retro_checked, retro_updated = self._run_retroactive_two_phase(
                    domain_id, minted_cid, u_open_post, budget, current_event_idx=event_idx
                )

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
        if not self.is_dag_acyclic():
            self.contract_errors.append(f"E{event_idx}: sublates DAG acyclicity violated")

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
        Recomputes LIVE routing & sublation digests from current routing_table and sublates DAG."""
        dep = self.deployed.get(domain_id)
        if dep is None:
            return np.zeros(X.shape[0], dtype=np.float64), False
        store = self.domain_stores[domain_id]
        live_cid = self.routing_table.get(domain_id)
        live_r_digest = self._routing_digest(domain_id, live_cid)
        live_dep_digests = (live_cid,) if live_cid else ()
        is_cert = bool(
            dep.certified_closure
            and dep.active_receipt is not None
            and live_cid is not None and live_cid in self.nodes
            and self.nodes[live_cid].origin_receipt is dep.active_receipt
            and all(cid in self.nodes for cid in self.sublates_edges.get(live_cid, ()))
            and store.active_receipt is dep.active_receipt
            and dep.active_receipt.matches_deployment(
                dep.model, live_r_digest, live_dep_digests, store.domain_epoch_id
            )
        )
        preds = predict_decoded_model(dep.model, X)
        return preds, is_cert
