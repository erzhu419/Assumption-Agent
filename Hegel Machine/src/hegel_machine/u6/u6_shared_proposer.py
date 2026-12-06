"""Closed 179-primitive shared proposer, exact float64 orbit grouping, closed-form ridge
screening, 3-phase deterministic scheduler, and shared E2 aligned-MDL retroactive
evaluator for U6 (`U6_FROZEN_SPEC_v6`, §2.2–§2.4 & Appendix B.3–B.4).
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .u6_coding_and_eb import (
    BranchState,
    CodingDictionary,
    ConceptSnapshotEntry,
    FitResult,
    ModelState,
    OrbitMember,
    adaptive_scale_sigma_w,
    encode_bits,
    fit_template_surrogate_and_decode,
    huber_loss_bits,
    predict_decoded_model,
    robust_residual_scale,
    wire_roundtrip,
)
from .u6_manifest import (
    CATALOG_BY_ID,
    U6_MAX_AUXILIARY_EVALS_PER_EVENT,
    U6_MAX_CANDIDATE_EVALS_PER_EVENT,
    U6_MAX_SCREEN_EVALS_PER_EVENT,
    U6_MAX_SOLVES_PER_EVENT,
    U6_PHASE1_ACTIVE_REFIT_CAP,
    U6_PHASE1_ACTIVE_REFIT_SCREEN_TOP_K,
    U6_PHASE1_SOLVE_CAP,
    U6_PHASE1_TIER1_CAP,
    U6_PHASE2_PRIOR_SOLVE_CAP,
    U6_RETRO_MDL_IMPROVE_BITS,
    U6_RETRO_RESERVE_CAND_EVALS,
    U6_RETRO_RESERVE_SOLVES,
    U6_RIDGE_LAMBDA0,
    U6_TOL,
    check_public_domain_guard,
    enumerate_all_179_primitives,
    norm_zero,
    screening_basis_matrix,
)
from .u6_prior_quarantine import (
    PriorQuarantineRegistry,
    PublicPriorRelationSpec,
    PublicPriorTemplateSpec,
)


@dataclass
class EventBudgetTracker:
    """Strictly enforces all per-event compute ceilings across all 5 channels."""
    main_solve_cap: int
    main_cand_eval_cap: int
    main_aux_eval_cap: int = U6_MAX_AUXILIARY_EVALS_PER_EVENT
    retro_aux_eval_cap: int = 0
    total_solve_cap: int = U6_MAX_SOLVES_PER_EVENT
    total_cand_eval_cap: int = U6_MAX_CANDIDATE_EVALS_PER_EVENT
    screen_eval_cap: int = U6_MAX_SCREEN_EVALS_PER_EVENT
    aux_eval_cap: int = U6_MAX_AUXILIARY_EVALS_PER_EVENT
    phase1_active_refit_cap: int = U6_PHASE1_ACTIVE_REFIT_CAP
    phase1_tier1_cap: int = U6_PHASE1_TIER1_CAP
    phase1_solve_cap: int = U6_PHASE1_SOLVE_CAP
    phase2_prior_solve_cap: int = U6_PHASE2_PRIOR_SOLVE_CAP

    solves_used: int = 0
    cand_evals_used: int = 0
    screen_evals_used: int = 0
    aux_evals_used: int = 0
    main_aux_evals_used: int = 0
    surrogate_fg_evals_used: int = 0
    phase1_solves_used: int = 0
    active_refit_solves_used: int = 0
    tier1_solves_used: int = 0
    prior_solves_used: int = 0
    phase3_solves_used: int = 0
    retro_solves_used: int = 0
    retro_cand_evals_used: int = 0
    retro_aux_evals_used: int = 0
    truncated_by_budget: bool = False

    def can_run_main_solve(self, n_restarts: int) -> bool:
        need_cand = 2 * n_restarts
        return (
            self.solves_used + 1 <= self.main_solve_cap
            and self.solves_used + 1 <= self.total_solve_cap
            and self.cand_evals_used + need_cand <= self.main_cand_eval_cap
            and self.cand_evals_used + need_cand <= self.total_cand_eval_cap
        )

    def can_run_retro_solve(self, n_restarts: int, retro_solve_cap: int, retro_cand_cap: int) -> bool:
        need_cand = 2 * n_restarts
        return (
            self.retro_solves_used + 1 <= retro_solve_cap
            and self.solves_used + 1 <= self.total_solve_cap
            and self.retro_cand_evals_used + need_cand <= retro_cand_cap
            and self.cand_evals_used + need_cand <= self.total_cand_eval_cap
        )

    def can_charge_retro_cand(self, n: int, retro_cand_cap: int) -> bool:
        return (
            self.retro_cand_evals_used + n <= retro_cand_cap
            and self.cand_evals_used + n <= self.total_cand_eval_cap
        )

    def can_charge_main_aux(self, n: int = 1) -> bool:
        return (
            self.main_aux_evals_used + n <= self.main_aux_eval_cap
            and self.aux_evals_used + n <= self.aux_eval_cap
        )

    def can_charge_retro_aux(self, n: int = 1) -> bool:
        return (
            self.retro_aux_evals_used + n <= self.retro_aux_eval_cap
            and self.aux_evals_used + n <= self.aux_eval_cap
        )

    def remaining_retro_aux(self) -> int:
        return max(
            0,
            min(
                self.retro_aux_eval_cap - self.retro_aux_evals_used,
                self.aux_eval_cap - self.aux_evals_used,
            ),
        )

    def charge_screen(self, n: int = 1) -> bool:
        if self.screen_evals_used + n > self.screen_eval_cap:
            self.truncated_by_budget = True
            return False
        self.screen_evals_used += n
        return True

    def charge_cand_eval(self, n: int = 1, is_retro: bool = False) -> None:
        self.cand_evals_used += n
        if is_retro:
            self.retro_cand_evals_used += n

    def charge_aux_eval(self, n: int = 1, is_retro: bool = False) -> bool:
        if self.aux_evals_used + n > self.aux_eval_cap:
            self.truncated_by_budget = True
            return False
        if is_retro:
            if self.retro_aux_evals_used + n > self.retro_aux_eval_cap:
                self.truncated_by_budget = True
                return False
            self.retro_aux_evals_used += n
        else:
            if self.main_aux_evals_used + n > self.main_aux_eval_cap:
                self.truncated_by_budget = True
                return False
            self.main_aux_evals_used += n
        self.aux_evals_used += n
        return True

    def charge_solve(
        self,
        fg_evals: int,
        cand_evals: int,
        is_retro: bool = False,
        phase_kind: str = "other",
    ) -> None:
        if not is_retro and phase_kind not in ("active_refit", "tier1", "prior", "phase3"):
            raise ValueError(f"Unattributed main solve phase_kind={phase_kind!r}")
        self.solves_used += 1
        self.surrogate_fg_evals_used += fg_evals
        self.cand_evals_used += cand_evals
        if is_retro:
            self.retro_solves_used += 1
            self.retro_cand_evals_used += cand_evals
        elif phase_kind == "active_refit":
            self.phase1_solves_used += 1
            self.active_refit_solves_used += 1
        elif phase_kind == "tier1":
            self.phase1_solves_used += 1
            self.tier1_solves_used += 1
        elif phase_kind == "prior":
            self.prior_solves_used += 1
        elif phase_kind == "phase3":
            self.phase3_solves_used += 1


# === Exact IEEE-754 Float64 Column Fingerprints & Literal Byte Equality (Appendix B.3) ===
def compute_exact_column_identities(X_tr: np.ndarray) -> Tuple[Tuple[str, ...], Tuple[bytes, ...]]:
    """Compute canonical exact IEEE-754 big-endian byte vector and SHA-256 per column.

    Assumes X_tr rows are already ordered canonically by SHA-256(row_uid).
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    n_cols = X_tr.shape[1] if X_tr.ndim == 2 else 4
    sigs: List[str] = []
    raws: List[bytes] = []
    for j in range(n_cols):
        buf = bytearray()
        for r in range(X_tr.shape[0]):
            buf.extend(struct.pack(">d", norm_zero(float(X_tr[r, j]))))
        b = bytes(buf)
        raws.append(b)
        sigs.append(hashlib.sha256(b).hexdigest())
    return tuple(sigs), tuple(raws)


def _col_key(j: int, sigs: Tuple[str, ...], raws: Tuple[bytes, ...]) -> Tuple[str, bytes]:
    return (sigs[j], raws[j])


def _canonical_semantic_roles_and_orbit_key(
    type_id: int,
    asc_roles: Tuple[int, ...],
    sigs: Tuple[str, ...],
    raws: Tuple[bytes, ...],
) -> Tuple[Tuple[int, ...], Tuple[object, ...], List[Tuple[Tuple[int, ...], int]], bool]:
    """Map canonical ascending primitive (type_id, asc_roles) to:
    - semantic_roles: data-canonical semantic column order for fitting & screening,
    - eq_key: exact literal-byte equivalence key (independent of column index!),
    - local_members: [(asc_roles, swap_bit), ...] (2 entries if symmetric pair has identical columns!),
    - is_reversed_singleton: True if semantic order is reversed relative to asc_roles.
    """
    spec = CATALOG_BY_ID[type_id]
    arity = spec.arity
    if arity == "0":
        return (), (type_id, ()), [((), 0)], False
    if arity == "1":
        i = asc_roles[0]
        return (i,), (type_id, (_col_key(i, sigs, raws),)), [((i,), 0)], False
    if arity == "2o":
        i, j = asc_roles
        return (i, j), (type_id, (_col_key(i, sigs, raws), _col_key(j, sigs, raws))), [((i, j), 0)], False
    if arity == "2u":
        i, j = asc_roles  # i < j
        ki = _col_key(i, sigs, raws)
        kj = _col_key(j, sigs, raws)
        if ki == kj:
            # Literal byte-identical columns inside symmetric pair:
            # Appendix B.3 mandates BOTH orientations (swap_bit=0 and swap_bit=1) for ALL 2u types!
            return (i, j), (type_id, (ki, kj)), [((i, j), 0), ((i, j), 1)], False
        if ki < kj:
            return (i, j), (type_id, (ki, kj)), [((i, j), 0)], False
        # kj < ki -> semantic order is (j, i), reversed relative to ascending (i, j)!
        return (j, i), (type_id, (kj, ki)), [((i, j), 1)], True
    if arity == "3a":
        anchor, j, k = asc_roles  # j < k
        ka = _col_key(anchor, sigs, raws)
        kj = _col_key(j, sigs, raws)
        kk = _col_key(k, sigs, raws)
        if kj == kk:
            # Appendix B.3 mandates BOTH orientations (swap_bit=0 and swap_bit=1) for ALL 3a types!
            return (anchor, j, k), (type_id, ka, (kj, kk)), [((anchor, j, k), 0), ((anchor, j, k), 1)], False
        if kj < kk:
            return (anchor, j, k), (type_id, ka, (kj, kk)), [((anchor, j, k), 0)], False
        return (anchor, k, j), (type_id, ka, (kk, kj)), [((anchor, j, k), 1)], True
    raise ValueError(f"Unknown arity {arity}")


@dataclass(frozen=True)
class OrbitSpec:
    type_id: int
    tier: int
    semantic_roles: Tuple[int, ...]        # Representative fitted in data-canonical semantic order
    orbit_members: Tuple[OrbitMember, ...]  # Sorted distinct wire OrbitMembers (len==1 or >=2)
    is_reversed_singleton: bool
    canonical_sig_tuple: Tuple[str, ...]   # Pure hash tuple for deterministic tie-break
    screen_score: float


def _compute_s_screen(type_id: int, semantic_roles: Tuple[int, ...], X_tr: np.ndarray, y_tr: np.ndarray) -> float:
    """Exact closed-form ridge projection screening score s_screen(H; X_tr, y_tr) (Appendix B.3)."""
    spec = CATALOG_BY_ID[type_id]
    Phi, _ = screening_basis_matrix(type_id, semantic_roles, X_tr)
    if not np.all(np.isfinite(Phi)):
        return -1e12
    d = Phi.shape[1]
    G = Phi.T @ Phi + U6_RIDGE_LAMBDA0 * np.eye(d, dtype=np.float64)
    c = Phi.T @ y_tr
    try:
        beta = np.linalg.solve(G, c)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(G, c, rcond=None)[0]
    pred = Phi @ beta
    if not np.all(np.isfinite(pred)):
        return -1e12
    rob = robust_residual_scale(y_tr - pred)
    return float(-rob - 0.002 * spec.k_free)


def build_screened_orbits(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    budget: EventBudgetTracker,
) -> Tuple[List[OrbitSpec], Dict[Tuple[int, Tuple[int, ...]], OrbitSpec]]:
    """Screen all legal members of the closed 179-primitive catalog and group exact
    float64-indistinguishable skeletons into symmetry orbits.

    V6 §2.2 (E3): Groups legal primitives into data-canonical orbits FIRST and orders
    orbits by (type_id, canonical_sig_tuple) BEFORE enforcing screen_eval_cap in
    whole-orbit atomic units, guaranteeing exact S_4 equivariance even under low caps.
    """
    sigs, raws = compute_exact_column_identities(X_tr)
    pre_grouped: Dict[Tuple[object, ...], Dict[str, object]] = {}

    for type_id, asc_roles in enumerate_all_179_primitives():
        if not check_public_domain_guard(type_id, asc_roles, X_tr):
            continue
        sem_roles, eq_key, local_members, is_rev = _canonical_semantic_roles_and_orbit_key(
            type_id, asc_roles, sigs, raws
        )
        if eq_key not in pre_grouped:
            spec = CATALOG_BY_ID[type_id]
            if spec.arity == "0":
                sig_tup: Tuple[str, ...] = ()
            elif spec.arity == "1":
                sig_tup = (sigs[sem_roles[0]],)
            elif spec.arity in ("2u", "2o"):
                sig_tup = (sigs[sem_roles[0]], sigs[sem_roles[1]])
            else:
                sig_tup = (sigs[sem_roles[0]], sigs[sem_roles[1]], sigs[sem_roles[2]])
            pre_grouped[eq_key] = {
                "type_id": type_id,
                "tier": spec.tier,
                "semantic_roles": sem_roles,
                "is_rev": is_rev,
                "sig_tup": sig_tup,
                "members": list(local_members),
                "prims": [(type_id, asc_roles)],
            }
        else:
            pre_grouped[eq_key]["members"].extend(local_members)
            pre_grouped[eq_key]["prims"].append((type_id, asc_roles))

    # Order orbits strictly by data-canonical (type_id, canonical_sig_tuple) independent of column indices
    ordered_groups = sorted(
        pre_grouped.items(),
        key=lambda kv: (kv[1]["type_id"], kv[1]["sig_tup"], kv[0]),
    )

    orbits: List[OrbitSpec] = []
    prim_to_orbit: Dict[Tuple[int, Tuple[int, ...]], OrbitSpec] = {}
    for _, rec in ordered_groups:
        prims: List[Tuple[int, Tuple[int, ...]]] = rec["prims"]  # type: ignore[assignment]
        # Enforce screen_eval_cap strictly in whole-orbit atomic units!
        if not budget.charge_screen(len(prims)):
            break
        type_id = int(rec["type_id"])  # type: ignore[arg-type]
        sem_roles = rec["semantic_roles"]  # type: ignore[assignment]
        score = _compute_s_screen(type_id, sem_roles, X_tr, y_tr)
        raw_mems = sorted(set(rec["members"]))  # type: ignore[arg-type]
        spec = CATALOG_BY_ID[type_id]
        if len(raw_mems) == 1:
            mems = (OrbitMember(roles=raw_mems[0][0], swap_bit=0),)
            is_rev = bool(rec["is_rev"])
        else:
            mems = tuple(
                OrbitMember(roles=r, swap_bit=(sb if spec.arity in ("2u", "3a") else 0))
                for r, sb in raw_mems
            )
            is_rev = False
        orb = OrbitSpec(
            type_id=type_id,
            tier=int(rec["tier"]),  # type: ignore[arg-type]
            semantic_roles=sem_roles,
            orbit_members=mems,
            is_reversed_singleton=is_rev,
            canonical_sig_tuple=rec["sig_tup"],  # type: ignore[arg-type]
            screen_score=score,
        )
        orbits.append(orb)
        for p_key in prims:
            prim_to_orbit[p_key] = orb

    orbits.sort(key=lambda o: (-round(o.screen_score, 12), o.type_id, o.canonical_sig_tuple))
    return orbits, prim_to_orbit


def build_single_orbit(
    type_id: int,
    asc_roles: Tuple[int, ...],
    X_tr: np.ndarray,
) -> Optional[OrbitSpec]:
    """Construct the exact symmetry orbit for ONE specific primitive (type_id, asc_roles)
    using 0 screen_evals (for bounded retroactive concept refits)."""
    if not check_public_domain_guard(type_id, asc_roles, X_tr):
        return None
    sigs, raws = compute_exact_column_identities(X_tr)
    target_sem, target_eq, _, target_is_rev = _canonical_semantic_roles_and_orbit_key(
        type_id, asc_roles, sigs, raws
    )
    members_raw: List[Tuple[Tuple[int, ...], int]] = []
    for t_id, r_asc in enumerate_all_179_primitives():
        if t_id != type_id:
            continue
        if not check_public_domain_guard(t_id, r_asc, X_tr):
            continue
        _, eq_k, loc_m, _ = _canonical_semantic_roles_and_orbit_key(t_id, r_asc, sigs, raws)
        if eq_k == target_eq:
            members_raw.extend(loc_m)
    raw_mems = sorted(set(members_raw))
    if not raw_mems:
        return None
    spec = CATALOG_BY_ID[type_id]
    if len(raw_mems) == 1:
        mems = (OrbitMember(roles=raw_mems[0][0], swap_bit=0),)
        is_rev = bool(target_is_rev)
    else:
        mems = tuple(OrbitMember(roles=r, swap_bit=(sb if spec.arity in ("2u", "3a") else 0)) for r, sb in raw_mems)
        is_rev = False
    if spec.arity == "0":
        sig_tup: Tuple[str, ...] = ()
    elif spec.arity == "1":
        sig_tup = (sigs[target_sem[0]],)
    elif spec.arity in ("2u", "2o"):
        sig_tup = (sigs[target_sem[0]], sigs[target_sem[1]])
    else:
        sig_tup = (sigs[target_sem[0]], sigs[target_sem[1]], sigs[target_sem[2]])
    return OrbitSpec(
        type_id=type_id,
        tier=spec.tier,
        semantic_roles=target_sem,
        orbit_members=mems,
        is_reversed_singleton=is_rev,
        canonical_sig_tuple=sig_tup,
        screen_score=0.0,
    )


def canonical_asc_roles(type_id: int, role_hint: Sequence[int]) -> Tuple[int, ...]:
    """Convert any valid role hint to canonical ascending wire roles."""
    spec = CATALOG_BY_ID[type_id]
    r = tuple(int(v) for v in role_hint)
    if spec.arity == "0":
        return ()
    if spec.arity == "1":
        return (r[0],)
    if spec.arity == "2u":
        return (min(r[0], r[1]), max(r[0], r[1]))
    if spec.arity == "2o":
        return (r[0], r[1])
    if spec.arity == "3a":
        a, b, c = r[0], r[1], r[2]
        return (a, min(b, c), max(b, c))
    raise ValueError(f"Unknown arity {spec.arity}")


@dataclass(frozen=True)
class CandidateProposal:
    fit_result: FitResult
    source_kind: str  # 'fresh', 'active_frozen', 'active_refit', 'prior_template'
    type_id: int
    canonical_sig_tuple: Tuple[str, ...]
    concept_id: Optional[str] = None
    prior_template_id: Optional[str] = None
    prior_template_version: Optional[str] = None
    relation_ids: Tuple[str, ...] = ()


@dataclass
class ProposalOutcome:
    winner: CandidateProposal
    winner_mdl_score: float
    sigma_ref: float
    all_candidates: List[CandidateProposal]
    tested_relations: Dict[str, CandidateProposal]  # relation_id -> fitted proposal (OK / OPT_TRUNCATED / OPT_FAILED)
    untested_relations: List[PublicPriorRelationSpec]
    budget: EventBudgetTracker


def _is_frozen_transfer_equivariant(
    concept: ConceptSnapshotEntry,
    target_asc_roles: Tuple[int, ...],
    origin_asc_roles: Optional[Tuple[int, ...]],
) -> bool:
    """Frozen transfer (refit_flag=0) omits swap_bit on singletons, so for asymmetric 2u/3a
    parameter vectors (S_t(theta) != theta) it is S_4-equivariant iff applied to the exact
    same unordered role pair as the minted origin concept."""
    spec = CATALOG_BY_ID[concept.type_id]
    if spec.arity not in ("2u", "3a"):
        return True
    if spec.apply_swap(concept.quantized_params) == concept.quantized_params:
        return True
    return origin_asc_roles is not None and target_asc_roles == origin_asc_roles


def _evaluate_frozen_concept_transfer(
    concept: ConceptSnapshotEntry,
    concept_idx: int,
    orb: OrbitSpec,
    dictionary: CodingDictionary,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    budget: EventBudgetTracker,
    origin_asc_roles: Optional[Tuple[int, ...]] = None,
    is_retro: bool = False,
    train_uids_sha256: str = "",
) -> Optional[CandidateProposal]:
    """Zero-solve evaluation of an active verified concept with frozen parameters (refit_flag=0)."""
    if len(orb.orbit_members) != 1:
        return None  # Active concepts are singletons only
    target_roles = orb.orbit_members[0].roles
    if not _is_frozen_transfer_equivariant(concept, target_roles, origin_asc_roles):
        return None
    if not check_public_domain_guard(concept.type_id, target_roles, X_tr):
        return None
    if is_retro:
        if not budget.can_charge_retro_cand(1, U6_RETRO_RESERVE_CAND_EVALS):
            budget.truncated_by_budget = True
            return None
    else:
        if (
            budget.cand_evals_used + 1 > budget.main_cand_eval_cap
            or budget.cand_evals_used + 1 > budget.total_cand_eval_cap
        ):
            budget.truncated_by_budget = True
            return None
    br = BranchState(
        source_tag="01",
        type_id=concept.type_id,
        orbit=orb.orbit_members,
        params=concept.quantized_params,
        guard_clauses=(),
        ref_index=concept_idx,
        refit_flag=False,
    )
    m_dec, bits, l_pf, sha = wire_roundtrip(ModelState(branches=(br,)), dictionary)
    budget.charge_cand_eval(1, is_retro=is_retro)
    pred = predict_decoded_model(m_dec, X_tr)
    if not np.all(np.isfinite(pred)):
        return None
    res_vec = y_tr - pred
    rob = robust_residual_scale(res_vec)
    fit = FitResult(
        status="OK",
        model=m_dec,
        wire_bits=bits,
        l_pf_bits=l_pf,
        wire_sha256=sha,
        decoded_j_fit=huber_loss_bits(res_vec, scale=U6_TOL),
        train_rob_err=rob,
        surrogate_fg_evals=0,
        candidate_evals_charged=1,
        train_residuals=tuple(float(v) for v in res_vec),
        train_uids_sha256=train_uids_sha256,
    )
    return CandidateProposal(
        fit_result=fit,
        source_kind="active_frozen",
        type_id=concept.type_id,
        canonical_sig_tuple=orb.canonical_sig_tuple,
        concept_id=concept.concept_id,
    )


def _select_mdl_winner(
    candidates: Sequence[CandidateProposal],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
) -> Tuple[CandidateProposal, float, float]:
    """Select winner strictly by wire-decoded aligned Huber MDL score on D_tr."""
    valid = [c for c in candidates if c.fit_result.status in ("OK", "OPT_TRUNCATED") and c.fit_result.model is not None]
    if not valid:
        raise RuntimeError("No valid candidate survived optimization")
    best_rob = min(c.fit_result.train_rob_err for c in valid)
    sigma_ref = max(best_rob, 0.15 * U6_TOL)

    n_rows = int(y_tr.shape[0])
    scored: List[Tuple[Tuple[float, float, int, int, Tuple[str, ...], str], float, CandidateProposal]] = []
    for cand in valid:
        if cand.fit_result.train_residuals is not None and len(cand.fit_result.train_residuals) == n_rows:
            res_vec = np.asarray(cand.fit_result.train_residuals, dtype=np.float64)
        else:
            pred = predict_decoded_model(cand.fit_result.model, X_tr)
            res_vec = y_tr - pred
        mdl = huber_loss_bits(res_vec, scale=sigma_ref) + float(cand.fit_result.l_pf_bits)
        tie_key = (
            round(mdl, 12),
            round(cand.fit_result.train_rob_err, 12),
            cand.fit_result.l_pf_bits,
            cand.type_id,
            cand.canonical_sig_tuple,
            cand.source_kind,
        )
        scored.append((tie_key, mdl, cand))
    scored.sort(key=lambda item: item[0])
    _, best_mdl, best_cand = scored[0]
    return best_cand, best_mdl, sigma_ref


def propose_for_domain(
    domain_id: str,
    domain_epoch_id: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    dictionary: CodingDictionary,
    prior_registry: Optional[PriorQuarantineRegistry],
    budget: EventBudgetTracker,
    active_concept_role_hints: Optional[Dict[str, Tuple[int, ...]]] = None,
    preferred_concept_ids: Optional[Sequence[str]] = None,
    current_event_idx: Optional[int] = None,
    train_uids_sha256: str = "",
) -> ProposalOutcome:
    """Execute the exact 3-phase deterministic scheduler (Appendix B.4) strictly inside
    the closed 179-primitive catalog."""
    orbits, prim_to_orbit = build_screened_orbits(X_tr, y_tr, budget)
    candidates: List[CandidateProposal] = []
    fitted_orbit_keys: Set[Tuple[int, Tuple[OrbitMember, ...]]] = set()

    # Identify active untested relations targeting (domain_id, domain_epoch_id),
    # keyed strictly by (tgt_template_id, registered_scope) so multi-version scopes stay isolated!
    target_relations: List[PublicPriorRelationSpec] = []
    if prior_registry is not None and not prior_registry.package.is_empty:
        target_relations = prior_registry.untested_relations_for_domain(
            domain_id, domain_epoch_id, current_event_idx=current_event_idx
        )
    rel_by_tgt_scope: Dict[Tuple[str, str], List[PublicPriorRelationSpec]] = {}
    for rel in target_relations:
        rel_by_tgt_scope.setdefault((rel.tgt_template_id, rel.registered_scope), []).append(rel)

    tested_relations: Dict[str, CandidateProposal] = {}

    def _has_untested_rel() -> bool:
        return any(r.relation_id not in tested_relations for r in target_relations)

    def _best_verified_non_prior_rob() -> float:
        vals = [
            c.fit_result.train_rob_err
            for c in candidates
            if c.source_kind != "prior_template" and c.fit_result.status in ("OK", "OPT_TRUNCATED")
        ]
        return min(vals) if vals else math.inf

    def _best_overall_rob() -> float:
        vals = [c.fit_result.train_rob_err for c in candidates if c.fit_result.status in ("OK", "OPT_TRUNCATED")]
        return min(vals) if vals else math.inf

    # === PHASE 1: Active verified shared_concept transfers (up to 4 solves) + Tier-1 (up to 10 solves) ===
    # Event-level phase counters live on `budget` so quotas persist across active-query continuations!
    # Best baseline public screening score for the frozen Phase-2 stopping rule (Appendix B.4).
    best_baseline_screen_score = max((o.screen_score for o in orbits if o.tier == 1), default=-math.inf)

    # 1a. Active concept frozen & refit transfers (V6 §2.2 E3)
    orbit_rank_map: Dict[Tuple[int, Tuple[OrbitMember, ...]], int] = {
        (o.type_id, o.orbit_members): idx for idx, o in enumerate(orbits)
    }
    concept_order: List[Tuple[int, ConceptSnapshotEntry]] = list(enumerate(dictionary.active_concepts))
    if preferred_concept_ids:
        pref_rank = {cid: idx for idx, cid in enumerate(preferred_concept_ids)}
        concept_order.sort(key=lambda pair: (pref_rank.get(pair[1].concept_id, len(pref_rank)), pair[1].mint_seq))

    for c_idx, concept in concept_order:
        # Find best screened orbit matching this concept's type_id (or hinted role first if available)
        matching_orbs = [o for o in orbits if o.type_id == concept.type_id]
        if not matching_orbs:
            continue
        chosen_orb = matching_orbs[0]
        origin_asc: Optional[Tuple[int, ...]] = None
        tried_frozen_orbs: Set[Tuple[int, Tuple[OrbitMember, ...]]] = set()
        if active_concept_role_hints and concept.concept_id in active_concept_role_hints:
            origin_asc = canonical_asc_roles(concept.type_id, active_concept_role_hints[concept.concept_id])
            hinted_orb = prim_to_orbit.get((concept.type_id, origin_asc))
            if hinted_orb is not None:
                frozen = _evaluate_frozen_concept_transfer(
                    concept, c_idx, hinted_orb, dictionary, X_tr, y_tr, budget,
                    origin_asc_roles=origin_asc, train_uids_sha256=train_uids_sha256,
                )
                if frozen is not None:
                    candidates.append(frozen)
                    tried_frozen_orbs.add((hinted_orb.type_id, hinted_orb.orbit_members))
                    best_baseline_screen_score = max(best_baseline_screen_score, hinted_orb.screen_score)
        # Also try frozen transfer on best-screened matching orbit if distinct and S_4-equivariant
        if (chosen_orb.type_id, chosen_orb.orbit_members) not in tried_frozen_orbs:
            frozen_best = _evaluate_frozen_concept_transfer(
                concept, c_idx, chosen_orb, dictionary, X_tr, y_tr, budget,
                origin_asc_roles=origin_asc, train_uids_sha256=train_uids_sha256,
            )
            if frozen_best is not None:
                candidates.append(frozen_best)
                best_baseline_screen_score = max(best_baseline_screen_score, chosen_orb.screen_score)

        # V6 §2.2 (E3): Active refit gated strictly by orbit_rank(chosen_orb) < 36,
        # capped at 4 active transfer solves across the event, with failed-fit deduplication!
        okey = (chosen_orb.type_id, chosen_orb.orbit_members)
        orb_rank = orbit_rank_map.get(okey, len(orbits))
        if (
            orb_rank < U6_PHASE1_ACTIVE_REFIT_SCREEN_TOP_K
            and budget.active_refit_solves_used < budget.phase1_active_refit_cap
            and budget.phase1_solves_used < budget.phase1_solve_cap
            and okey not in fitted_orbit_keys
        ):
            spec = CATALOG_BY_ID[chosen_orb.type_id]
            if budget.can_run_main_solve(spec.n_restarts):
                fit = fit_template_surrogate_and_decode(
                    type_id=chosen_orb.type_id,
                    semantic_roles=chosen_orb.semantic_roles,
                    orbit_members=chosen_orb.orbit_members,
                    is_semantic_reversed_singleton=chosen_orb.is_reversed_singleton,
                    source_tag="01",
                    ref_index=c_idx,
                    dictionary=dictionary,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    train_uids_sha256=train_uids_sha256,
                )
                budget.charge_solve(fit.surrogate_fg_evals, fit.candidate_evals_charged, phase_kind="active_refit")
                fitted_orbit_keys.add(okey)
                best_baseline_screen_score = max(best_baseline_screen_score, chosen_orb.screen_score)
                candidates.append(
                    CandidateProposal(
                        fit_result=fit,
                        source_kind="active_refit",
                        type_id=chosen_orb.type_id,
                        canonical_sig_tuple=chosen_orb.canonical_sig_tuple,
                        concept_id=concept.concept_id,
                    )
                )
            else:
                budget.truncated_by_budget = True

    # 1b. Top-screened Tier-1 orbits (up to 10 solves, total Phase 1 <= 14 across the entire event)
    for orb in orbits:
        if orb.tier != 1:
            continue
        if (
            budget.tier1_solves_used >= budget.phase1_tier1_cap
            or budget.phase1_solves_used >= budget.phase1_solve_cap
        ):
            break
        if _best_verified_non_prior_rob() <= 0.30 * U6_TOL and not _has_untested_rel():
            break
        okey = (orb.type_id, orb.orbit_members)
        if okey in fitted_orbit_keys:
            continue
        spec = CATALOG_BY_ID[orb.type_id]
        if not budget.can_run_main_solve(spec.n_restarts):
            budget.truncated_by_budget = True
            break
        fit = fit_template_surrogate_and_decode(
            type_id=orb.type_id,
            semantic_roles=orb.semantic_roles,
            orbit_members=orb.orbit_members,
            is_semantic_reversed_singleton=orb.is_reversed_singleton,
            source_tag="00",
            ref_index=None,
            dictionary=dictionary,
            X_tr=X_tr,
            y_tr=y_tr,
            train_uids_sha256=train_uids_sha256,
        )
        budget.charge_solve(fit.surrogate_fg_evals, fit.candidate_evals_charged, phase_kind="tier1")
        fitted_orbit_keys.add(okey)
        best_baseline_screen_score = max(best_baseline_screen_score, orb.screen_score)
        candidates.append(
            CandidateProposal(
                fit_result=fit,
                source_kind="fresh",
                type_id=orb.type_id,
                canonical_sig_tuple=orb.canonical_sig_tuple,
            )
        )

    # === PHASE 2: Public-Screened Interleaved Prior Probes (WithPrior ONLY, capped at B_prior <= 6 per event) ===
    if prior_registry is not None and not prior_registry.package.is_empty:
        # First resolve the guard-eligible orbit for each applicable template (order-independent).
        resolved_templates: List[Tuple[PublicPriorTemplateSpec, OrbitSpec]] = []
        for tmpl in prior_registry.package.templates:
            if not prior_registry.is_template_publicly_applicable(
                tmpl, domain_id, domain_epoch_id, current_event_idx=current_event_idx
            ):
                continue
            scope_rels = rel_by_tgt_scope.get((tmpl.template_id, tmpl.registered_scope), [])
            asc_r = canonical_asc_roles(tmpl.type_id, tmpl.role_hint)
            orb = prim_to_orbit.get((tmpl.type_id, asc_r))
            if orb is None:
                if scope_rels:
                    # Registered relation binding failed public domain guard or screen cap:
                    # NEVER substitute a different role binding; leave relation UNASSESSED!
                    continue
                same_type = [o for o in orbits if o.type_id == tmpl.type_id]
                if not same_type:
                    continue
                orb = same_type[0]
            resolved_templates.append((tmpl, orb))

        # Bind each active target relation to AT MOST ONE canonical template version (best-screened
        # within (tgt_template_id, registered_scope)), preventing duplicate versions in the same
        # scope from overwriting a completed relation test or starving other active target edges!
        rel_owner: Dict[str, Tuple[str, str]] = {}
        for rel in target_relations:
            matching = [
                (tmpl, orb)
                for tmpl, orb in resolved_templates
                if tmpl.template_id == rel.tgt_template_id and tmpl.registered_scope == rel.registered_scope
            ]
            if not matching:
                continue
            matching.sort(
                key=lambda pair: (
                    -round(pair[1].screen_score, 12),
                    pair[1].type_id,
                    pair[1].canonical_sig_tuple,
                    pair[0].template_id,
                    pair[0].template_version,
                )
            )
            best_tmpl = matching[0][0]
            rel_owner[rel.relation_id] = (best_tmpl.template_id, best_tmpl.template_version)

        owned_rels_by_tmpl: Dict[Tuple[str, str], List[PublicPriorRelationSpec]] = {}
        for rel in target_relations:
            owner_key = rel_owner.get(rel.relation_id)
            if owner_key is not None:
                owned_rels_by_tmpl.setdefault(owner_key, []).append(rel)

        prior_tasks: List[Tuple[Tuple[int, float, int, Tuple[str, ...], str, str], PublicPriorTemplateSpec, OrbitSpec, List[PublicPriorRelationSpec]]] = []
        for tmpl, orb in resolved_templates:
            rels_here = owned_rels_by_tmpl.get((tmpl.template_id, tmpl.template_version), [])
            is_rel_target = 0 if rels_here else 1
            rank_key = (
                is_rel_target,
                -round(orb.screen_score, 12),
                orb.type_id,
                orb.canonical_sig_tuple,
                tmpl.template_id,
                tmpl.template_version,
            )
            prior_tasks.append((rank_key, tmpl, orb, rels_here))

        prior_tasks.sort(key=lambda item: item[0])

        for _, tmpl, orb, rels_here in prior_tasks:
            if budget.prior_solves_used >= budget.phase2_prior_solve_cap:
                break
            pending_rels = [r for r in rels_here if r.relation_id not in tested_relations]
            # Frozen Phase-2 early-exit (Appendix B.4): exit ONLY once ALL active target relations
            # for domain d are tested (consistent with outcome.untested_relations) and remaining
            # priors score below the best baseline s_screen!
            if (
                not pending_rels
                and not _has_untested_rel()
                and round(orb.screen_score, 12) < round(best_baseline_screen_score, 12)
            ):
                break
            spec = CATALOG_BY_ID[orb.type_id]
            if not budget.can_run_main_solve(spec.n_restarts):
                budget.truncated_by_budget = True
                break
            pri_idx = dictionary.prior_index(tmpl.template_id, tmpl.template_version)
            fit = fit_template_surrogate_and_decode(
                type_id=orb.type_id,
                semantic_roles=orb.semantic_roles,
                orbit_members=orb.orbit_members,
                is_semantic_reversed_singleton=orb.is_reversed_singleton,
                source_tag="10",
                ref_index=pri_idx,
                dictionary=dictionary,
                X_tr=X_tr,
                y_tr=y_tr,
                train_uids_sha256=train_uids_sha256,
            )
            budget.charge_solve(fit.surrogate_fg_evals, fit.candidate_evals_charged, phase_kind="prior")
            okey = (orb.type_id, orb.orbit_members)
            fitted_orbit_keys.add(okey)
            prop = CandidateProposal(
                fit_result=fit,
                source_kind="prior_template",
                type_id=orb.type_id,
                canonical_sig_tuple=orb.canonical_sig_tuple,
                prior_template_id=tmpl.template_id,
                prior_template_version=tmpl.template_version,
                relation_ids=tuple(r.relation_id for r in pending_rels),
            )
            candidates.append(prop)
            for rel in pending_rels:
                tested_relations[rel.relation_id] = prop

    # === PHASE 3: Closed Tier-2 & Tier-3 Primitive Search (remaining main solves up to 36 or 32) ===
    for orb in orbits:
        if orb.tier == 1:
            continue
        if _best_verified_non_prior_rob() <= 0.28 * U6_TOL and not _has_untested_rel():
            break
        if _best_overall_rob() <= 0.28 * U6_TOL and not _has_untested_rel():
            # Even if best is a prior template, verify at least 1 fresh Tier-2/3 match if abundant?
            # Wait: on abundant events, if a prior template wins cleanly, it holds assessed_prior_receipt;
            # on scarce cold-start, early-exit saves compute cleanly!
            break
        okey = (orb.type_id, orb.orbit_members)
        if okey in fitted_orbit_keys:
            continue
        spec = CATALOG_BY_ID[orb.type_id]
        if not budget.can_run_main_solve(spec.n_restarts):
            budget.truncated_by_budget = True
            break
        fit = fit_template_surrogate_and_decode(
            type_id=orb.type_id,
            semantic_roles=orb.semantic_roles,
            orbit_members=orb.orbit_members,
            is_semantic_reversed_singleton=orb.is_reversed_singleton,
            source_tag="00",
            ref_index=None,
            dictionary=dictionary,
            X_tr=X_tr,
            y_tr=y_tr,
            train_uids_sha256=train_uids_sha256,
        )
        budget.charge_solve(fit.surrogate_fg_evals, fit.candidate_evals_charged, phase_kind="phase3")
        fitted_orbit_keys.add(okey)
        candidates.append(
            CandidateProposal(
                fit_result=fit,
                source_kind="fresh",
                type_id=orb.type_id,
                canonical_sig_tuple=orb.canonical_sig_tuple,
            )
        )

    # Guarantee a valid fallback if every screened fit failed, STRICTLY honoring
    # Tier-1/Phase-1 quotas, candidate-eval budget, and honest optimizer status!
    if not any(c.fit_result.status in ("OK", "OPT_TRUNCATED") for c in candidates):
        const_orb = next((o for o in orbits if o.type_id == 0), None)
        if (
            const_orb is not None
            and budget.tier1_solves_used < budget.phase1_tier1_cap
            and budget.phase1_solves_used < budget.phase1_solve_cap
            and budget.can_run_main_solve(1)
        ):
            fit = fit_template_surrogate_and_decode(
                type_id=0, semantic_roles=(), orbit_members=(OrbitMember((), 0),),
                is_semantic_reversed_singleton=False, source_tag="00", ref_index=None,
                dictionary=dictionary, X_tr=X_tr, y_tr=y_tr,
                train_uids_sha256=train_uids_sha256,
            )
            budget.charge_solve(fit.surrogate_fg_evals, fit.candidate_evals_charged, phase_kind="tier1")
            candidates.append(CandidateProposal(fit, "fresh", 0, ()))

    has_valid = any(c.fit_result.status in ("OK", "OPT_TRUNCATED") and c.fit_result.model is not None for c in candidates)
    if has_valid:
        winner, winner_mdl, sigma_ref = _select_mdl_winner(candidates, X_tr, y_tr)
    else:
        # Budget or Tier-1 cap exhausted with zero surviving fits: return a data-independent,
        # zero-evaluation, un-fitted wire-decoded null constant with honest status='OPT_FAILED'
        # (NEVER reads y_tr, NEVER scores a candidate after budget exhaustion, NEVER fakes OPT_TRUNCATED!).
        br_null = BranchState("00", 0, (OrbitMember((), 0),), (0.0,), (), None, True)
        m_null, bits_null, l_pf_null, sha_null = wire_roundtrip(ModelState(branches=(br_null,)), dictionary)
        fit_null = FitResult(
            status="OPT_FAILED",
            model=m_null,
            wire_bits=bits_null,
            l_pf_bits=l_pf_null,
            wire_sha256=sha_null,
            decoded_j_fit=math.inf,
            train_rob_err=math.inf,
            surrogate_fg_evals=0,
            candidate_evals_charged=0,
            train_uids_sha256=train_uids_sha256,
        )
        winner = CandidateProposal(fit_null, "fresh", 0, ())
        winner_mdl = math.inf
        sigma_ref = 0.15 * U6_TOL

    untested = [r for r in target_relations if r.relation_id not in tested_relations]
    return ProposalOutcome(
        winner=winner,
        winner_mdl_score=winner_mdl,
        sigma_ref=sigma_ref,
        all_candidates=candidates,
        tested_relations=tested_relations,
        untested_relations=untested,
        budget=budget,
    )


# === Shared V6 Helpers: Envelope Ordering, Stage-A Compat Screen, & E2 Aligned Huber MDL ===
def preferred_concepts_by_envelope(
    concepts_iter: Sequence[Tuple[str, int, Tuple[Tuple[float, float], ...]]],
    X_tr: np.ndarray,
) -> List[str]:
    """Symmetric S_4-permutation-invariant Phase-1a concept ordering via math.fsum(sorted(axis_gaps))
    (V6 §2.2 E3, shared identically by U6_Tree_* and AdaptiveFlat_*_MatchedRevision)."""
    if not concepts_iter:
        return []
    if X_tr.shape[0] == 0:
        return [cid for cid, _, _ in sorted(concepts_iter, key=lambda x: x[1])]
    box_lo = np.min(X_tr, axis=0)
    box_hi = np.max(X_tr, axis=0)
    scored: List[Tuple[float, int, str]] = []
    for cid, mint_seq, envelope in concepts_iter:
        axis_gaps: List[float] = []
        for j, (elo, ehi) in enumerate(envelope):
            if float(box_hi[j]) < elo:
                axis_gaps.append(elo - float(box_hi[j]))
            elif float(box_lo[j]) > ehi:
                axis_gaps.append(float(box_lo[j]) - ehi)
            else:
                axis_gaps.append(0.0)
        gap = math.fsum(sorted(axis_gaps))
        scored.append((round(gap, 6), mint_seq, cid))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [cid for _, _, cid in scored]


def finite_baseline_cur_err(dep_latest_rob: Optional[float], y_t: np.ndarray) -> float:
    """Finite baseline error helper cur_err(d) (V6 §2.4): falls back to robust median-centered
    scale when no finite incumbent error exists (zero inf/NaN!)."""
    if dep_latest_rob is not None and math.isfinite(float(dep_latest_rob)):
        return float(dep_latest_rob)
    if y_t.size == 0:
        return 0.0
    med = float(np.median(y_t))
    val = robust_residual_scale(y_t - med)
    return float(val) if math.isfinite(val) else 0.0


def compute_source_target_compat_rob(
    type_id: int,
    role_hint: Tuple[int, ...],
    X_t: np.ndarray,
    y_t: np.ndarray,
) -> float:
    """Exact S_4-equivariant data-canonical closed-form ridge residual rob_screen(C_new; X_t, y_t)
    for Stage-A source-aware compatibility screening (V6 §2.4)."""
    asc_r = canonical_asc_roles(type_id, role_hint)
    if not check_public_domain_guard(type_id, asc_r, X_t):
        return math.inf
    sigs, raws = compute_exact_column_identities(X_t)
    sem_roles, _, _, _ = _canonical_semantic_roles_and_orbit_key(type_id, asc_r, sigs, raws)
    Phi, _ = screening_basis_matrix(type_id, sem_roles, X_t)
    if not np.all(np.isfinite(Phi)):
        return math.inf
    d = Phi.shape[1]
    G = Phi.T @ Phi + U6_RIDGE_LAMBDA0 * np.eye(d, dtype=np.float64)
    c = Phi.T @ y_t
    try:
        beta = np.linalg.solve(G, c)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(G, c, rcond=None)[0]
    pred = Phi @ beta
    if not np.all(np.isfinite(pred)):
        return math.inf
    rob = robust_residual_scale(y_t - pred)
    return float(rob) if math.isfinite(rob) else math.inf


@dataclass(frozen=True)
class RetroEvalOutcome:
    admitted: bool
    updated: bool
    budget_blocked: bool = False
    aux_exhausted: bool = False
    model: Optional[ModelState] = None
    wire_bits: str = ""
    l_pf_bits: int = 0
    wire_sha256: str = ""
    train_rob_err: float = math.inf
    train_residuals: Optional[Tuple[float, ...]] = None
    branch_ref_identities: Tuple[Optional[str], ...] = ()
    encoding_snapshot_digest: str = ""


def evaluate_and_select_retro_mdl(
    concept: ConceptSnapshotEntry,
    concept_idx: int,
    origin_role_hint: Tuple[int, ...],
    dictionary: CodingDictionary,
    X_t: np.ndarray,
    y_t: np.ndarray,
    cur_uids_sha: str,
    dep_model: Optional[ModelState],
    dep_branch_ref_identities: Optional[Tuple[Optional[str], ...]],
    dep_train_residuals: Optional[Tuple[float, ...]],
    dep_train_uids_sha256: Optional[str],
    budget: EventBudgetTracker,
    retro_solve_cap: int = U6_RETRO_RESERVE_SOLVES,
    retro_cand_cap: int = U6_RETRO_RESERVE_CAND_EVALS,
    mdl_improve_bits: float = U6_RETRO_MDL_IMPROVE_BITS,
) -> RetroEvalOutcome:
    """Shared E2 symmetric aligned Huber MDL retroactive target evaluator (V6 §2.3).

    Enforces:
    - Exact charge-before-work admission guard (returns admitted=False with 0 charges if neither
      frozen nor refit fits remaining budget so caller can skip to next target);
    - Prefix-monotone ref_index identity verification & exact wire round-trip under I_t;
    - Absent-incumbent handling (dep_model is None -> inc_cost=0, accept best valid transfer);
    - Cached TRAIN residual reuse (0 extra cand_eval when train_uids_sha256 matches);
    - Empty-transfer-pool deterministic no-update;
    - Common adaptive scale sigma_t & two-step aligned Huber MDL selection + replacement rule.
    """
    asc_r = canonical_asc_roles(concept.type_id, origin_role_hint)
    if X_t.shape[0] == 0 or not check_public_domain_guard(concept.type_id, asc_r, X_t):
        return RetroEvalOutcome(admitted=False, updated=False, budget_blocked=False)

    dep_exists = dep_model is not None
    can_reuse_inc_res = (
        dep_exists
        and dep_train_uids_sha256 == cur_uids_sha
        and dep_train_residuals is not None
        and len(dep_train_residuals) == int(y_t.shape[0])
    )
    inc_cost = 0 if (not dep_exists or can_reuse_inc_res) else 1
    frozen_ok = _is_frozen_transfer_equivariant(concept, asc_r, asc_r) and check_public_domain_guard(
        concept.type_id, asc_r, X_t
    )
    spec = CATALOG_BY_ID[concept.type_id]
    can_try_frozen = frozen_ok and budget.can_charge_retro_cand(inc_cost + 1, retro_cand_cap)
    can_try_refit = (
        budget.can_run_retro_solve(spec.n_restarts, retro_solve_cap, retro_cand_cap)
        and budget.can_charge_retro_cand(inc_cost + 2 * spec.n_restarts, retro_cand_cap)
    )

    if not budget.can_charge_retro_aux(1):
        budget.truncated_by_budget = True
        return RetroEvalOutcome(admitted=False, updated=False, budget_blocked=True, aux_exhausted=True)
    if not (can_try_frozen or can_try_refit):
        budget.truncated_by_budget = True
        return RetroEvalOutcome(admitted=False, updated=False, budget_blocked=True, aux_exhausted=False)

    # 1. Charge +1 retro_aux_eval for admitted attempt
    if not budget.charge_aux_eval(1, is_retro=True):
        return RetroEvalOutcome(admitted=False, updated=False, budget_blocked=True, aux_exhausted=True)

    # 2. Verify & evaluate incumbent under I_t (if present)
    r_inc: Optional[np.ndarray] = None
    l_pf_inc_t: int = 0
    if dep_exists:
        assert dep_model is not None
        if dep_branch_ref_identities is not None:
            dictionary.verify_model_ref_identities(dep_model, dep_branch_ref_identities)
        m_inc_dec, _, l_pf_inc_t, _ = wire_roundtrip(dep_model, dictionary)
        if m_inc_dec != dep_model:
            raise RuntimeError("E2 incumbent wire round-trip mismatch under snapshot I_t")
        if can_reuse_inc_res:
            assert dep_train_residuals is not None
            arr = np.asarray(dep_train_residuals, dtype=np.float64)
            if np.all(np.isfinite(arr)):
                r_inc = arr
        else:
            budget.charge_cand_eval(1, is_retro=True)
            pred_inc = predict_decoded_model(m_inc_dec, X_t)
            if np.all(np.isfinite(pred_inc)):
                r_inc = y_t - pred_inc

    # Candidate tuple: (model, wire_bits, l_pf_bits, wire_sha256, rob, res_vec, is_refit_flag)
    t_valid: List[Tuple[ModelState, str, int, str, float, np.ndarray, int]] = []
    frozen_rob: Optional[float] = None

    # 3. Try frozen transfer (0 solves, +1 retro_cand_eval)
    if can_try_frozen:
        br_f = BranchState(
            source_tag="01",
            type_id=concept.type_id,
            orbit=(OrbitMember(roles=asc_r, swap_bit=0),),
            params=concept.quantized_params,
            guard_clauses=(),
            ref_index=concept_idx,
            refit_flag=False,
        )
        m_f, bits_f, l_pf_f, sha_f = wire_roundtrip(ModelState(branches=(br_f,)), dictionary)
        budget.charge_cand_eval(1, is_retro=True)
        pred_f = predict_decoded_model(m_f, X_t)
        if np.all(np.isfinite(pred_f)):
            res_f = y_t - pred_f
            rob_f = robust_residual_scale(res_f)
            if math.isfinite(rob_f):
                frozen_rob = rob_f
                t_valid.append((m_f, bits_f, l_pf_f, sha_f, rob_f, res_f, 0))

    # 4. Try concept refit if frozen absent or > 0.35 * tol
    need_refit = (frozen_rob is None) or (frozen_rob > 0.35 * U6_TOL)
    if need_refit:
        if budget.can_run_retro_solve(spec.n_restarts, retro_solve_cap, retro_cand_cap):
            orb = build_single_orbit(concept.type_id, asc_r, X_t)
            if orb is not None:
                fit_r = fit_template_surrogate_and_decode(
                    type_id=orb.type_id,
                    semantic_roles=orb.semantic_roles,
                    orbit_members=orb.orbit_members,
                    is_semantic_reversed_singleton=orb.is_reversed_singleton,
                    source_tag="01",
                    ref_index=concept_idx,
                    dictionary=dictionary,
                    X_tr=X_t,
                    y_tr=y_t,
                    train_uids_sha256=cur_uids_sha,
                )
                budget.charge_solve(fit_r.surrogate_fg_evals, fit_r.candidate_evals_charged, is_retro=True)
                if (
                    fit_r.status in ("OK", "OPT_TRUNCATED")
                    and fit_r.model is not None
                    and fit_r.train_residuals is not None
                ):
                    res_r = np.asarray(fit_r.train_residuals, dtype=np.float64)
                    if np.all(np.isfinite(res_r)) and math.isfinite(fit_r.train_rob_err):
                        t_valid.append(
                            (
                                fit_r.model,
                                fit_r.wire_bits,
                                fit_r.l_pf_bits,
                                fit_r.wire_sha256,
                                fit_r.train_rob_err,
                                res_r,
                                1,
                            )
                        )
        else:
            budget.truncated_by_budget = True

    # 5. Empty transfer pool -> deterministic no-update
    if not t_valid:
        return RetroEvalOutcome(admitted=True, updated=False)

    # 6. Common adaptive scale sigma_t & aligned Huber MDL
    min_rob = min(c[4] for c in t_valid)
    rob_inc: Optional[float] = None
    if dep_exists and r_inc is not None:
        rob_inc = robust_residual_scale(r_inc)
        min_rob = min(min_rob, rob_inc)
    sigma_t = max(min_rob, 0.15 * U6_TOL)

    # Step A: select best transfer candidate strictly by J_t
    scored_t: List[Tuple[Tuple[float, float, int, int], float, Tuple[ModelState, str, int, str, float, np.ndarray, int]]] = []
    for cand in t_valid:
        j_t = huber_loss_bits(cand[5], scale=sigma_t) + float(cand[2])
        tie = (round(j_t, 12), round(cand[4], 12), cand[2], cand[6])
        scored_t.append((tie, j_t, cand))
    scored_t.sort(key=lambda item: item[0])
    _, best_j_t, best = scored_t[0]

    # Step B: incumbent replacement rule
    if not dep_exists or r_inc is None or rob_inc is None:
        accept = True
    else:
        j_inc = huber_loss_bits(r_inc, scale=sigma_t) + float(l_pf_inc_t)
        res_guard = max(rob_inc + 0.25 * U6_TOL, 0.45 * U6_TOL)
        accept = (best_j_t <= j_inc - mdl_improve_bits) and (best[4] <= res_guard)

    if not accept:
        return RetroEvalOutcome(admitted=True, updated=False)

    return RetroEvalOutcome(
        admitted=True,
        updated=True,
        model=best[0],
        wire_bits=best[1],
        l_pf_bits=best[2],
        wire_sha256=best[3],
        train_rob_err=best[4],
        train_residuals=tuple(float(v) for v in best[5]),
        branch_ref_identities=dictionary.resolve_model_ref_identities(best[0]),
        encoding_snapshot_digest=dictionary.snapshot_digest(),
    )
