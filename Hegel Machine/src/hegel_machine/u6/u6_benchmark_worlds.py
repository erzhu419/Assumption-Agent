"""Track-A (14-event compositional) and Track-B (12-event textbook physics correspondence)
benchmark world generators and Rigorously Certified Two-Stage False-Prior Constructor for U6
(`U6_FROZEN_SPEC_v5`, Appendix C.1–C.3).
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .u6_interval_cert import CertResult, certify_stage1, get_stage2_uniform_cert
from .u6_manifest import (
    CATALOG_BY_ID,
    FALSE_STAGE1_LINEAR_TYPES,
    FALSE_STAGE2_UNIVERSAL_12_TYPES,
    TRACK_A_COUPLED_TYPE_IDS,
    TRACK_A_EVENTS,
    TRACK_A_GEN_SPECS,
    TRACK_B_EVENTS,
    TRACK_B_GEN_SPECS,
    TRACK_B_IDS,
    U6_CALIB_TIER1_SEEDS,
    U6_TOL,
    EventSpec,
    MechanismGenSpec,
    coupled_low_params,
    eval_primitive,
)
from .u6_prior_quarantine import PriorPackage, PriorRelationSpec, PriorTemplateSpec


@dataclass(frozen=True)
class DomainTruthSpec:
    domain_id: str
    high_type_id: int
    high_roles_perm: Tuple[int, ...]         # permuted public covariate indices
    high_params: Tuple[float, ...]
    high_box: Tuple[Tuple[float, float], ...]
    high_box_str: Tuple[Tuple[str, str], ...]
    unused_box: Tuple[float, float]          # (-1.5, 1.5) Track A; (0.1, 1.5) Track B
    # Limiting low-field specification (populated for H_A domains A1, A_lim)
    coupled_id: Optional[str] = None
    low_type_id: Optional[int] = None
    low_roles_perm: Optional[Tuple[int, ...]] = None
    low_params: Optional[Tuple[float, ...]] = None
    low_box: Optional[Tuple[Tuple[float, float], ...]] = None
    low_box_str: Optional[Tuple[Tuple[str, str], ...]] = None
    # Pre-permutation active & inactive coordinate lists (for equivariant Stage-2 role binding)
    pre_perm_active: Tuple[int, ...] = ()
    pre_perm_inactive: Tuple[int, ...] = ()
    cov_perm: Tuple[int, int, int, int] = (0, 1, 2, 3)

    def sample_covariates(self, rng: np.random.Generator, n: int, support_regime: str) -> np.ndarray:
        """Sample n covariate rows uniformly inside active box + unused_box, permuted by cov_perm."""
        X_pre = np.empty((n, 4), dtype=np.float64)
        active_box = self.low_box if (support_regime == "low" and self.low_box is not None) else self.high_box
        for idx, (lo, hi) in enumerate(active_box):
            X_pre[:, idx] = rng.uniform(lo, hi, size=n)
        u_lo, u_hi = self.unused_box
        for idx in range(len(active_box), 4):
            X_pre[:, idx] = rng.uniform(u_lo, u_hi, size=n)
        # Apply lineage S_4 permutation: public column cov_perm[pre_idx] = X_pre[:, pre_idx]
        X_pub = np.empty((n, 4), dtype=np.float64)
        for pre_idx, pub_idx in enumerate(self.cov_perm):
            X_pub[:, pub_idx] = X_pre[:, pre_idx]
        return X_pub

    def eval_true_clean(self, X_pub: np.ndarray) -> np.ndarray:
        """Ground truth ALWAYS evaluates the unified full law f_high(x; theta)!"""
        return eval_primitive(self.high_type_id, self.high_roles_perm, self.high_params, X_pub)

    def eval_limiting_low(self, X_pub: np.ndarray) -> np.ndarray:
        if self.low_type_id is None or self.low_roles_perm is None or self.low_params is None:
            raise ValueError(f"Domain {self.domain_id} has no limiting low law")
        return eval_primitive(self.low_type_id, self.low_roles_perm, self.low_params, X_pub)


@dataclass(frozen=True)
class ProbeBundle:
    domain_id: str
    support_regime: str
    X_probe: np.ndarray   # (64, 4)
    y_clean: np.ndarray   # (64,)


@dataclass(frozen=True)
class EventInstance:
    event_idx: int
    spec: EventSpec
    rows: Tuple[Tuple[str, Tuple[float, float, float, float], float], ...]  # (row_uid, x, y_obs)
    probes: Tuple[ProbeBundle, ...]


@dataclass(frozen=True)
class LineageWorld:
    track: str  # 'track_a' or 'track_b'
    seed: int
    regime: str  # 'P1'..'P4' (Track A) or 'P1'..'P3' (Track B)
    cov_perm: Tuple[int, int, int, int]
    domains: Dict[str, DomainTruthSpec]
    events: Tuple[EventInstance, ...]
    prior_package: PriorPackage
    world_digest: str

    def query_oracle(
        self,
        domain_id: str,
        X_query: np.ndarray,
        query_seed_offset: int,
    ) -> Tuple[Tuple[str, Tuple[float, float, float, float], float], ...]:
        """Generate noisy passive-matched active-query observations on domain_id."""
        dom = self.domains[domain_id]
        rng = np.random.default_rng(self.seed + 900001 + query_seed_offset)
        y_clean = dom.eval_true_clean(X_query)
        noise = rng.normal(0.0, 0.2 * U6_TOL, size=len(y_clean))
        y_obs = y_clean + noise
        if self.regime == "P4":
            z = rng.random(size=len(y_clean)) < 0.12
            signs = rng.choice([-1.0, 1.0], size=len(y_clean))
            mags = rng.uniform(4.0 * U6_TOL, 8.0 * U6_TOL, size=len(y_clean))
            y_obs = y_obs + np.where(z, signs * mags, 0.0)
        rows = []
        for i in range(len(y_obs)):
            uid = _make_row_uid(self.seed, 9000 + query_seed_offset, i)
            rows.append((uid, tuple(float(v) for v in X_query[i]), float(y_obs[i])))
        return tuple(rows)


def _make_row_uid(seed: int, event_tag: int, row_idx: int) -> str:
    """Opaque 64-bit hex row_uid strictly independent of domain_id and covariate permutation."""
    raw = f"u6_row|{seed}|{event_tag}|{row_idx}".encode("ascii")
    return hashlib.sha256(raw).hexdigest()[:16]


def _sample_mech_params(rng: np.random.Generator, spec: MechanismGenSpec) -> Tuple[float, ...]:
    vals: List[float] = []
    for idx, (lo, hi) in enumerate(spec.param_ranges):
        v = float(rng.uniform(lo, hi))
        if idx in spec.signed_param_indices:
            v *= float(rng.choice([-1.0, 1.0]))
        vals.append(v)
    return tuple(vals)


def _select_certified_false_template(
    target_dom: DomainTruthSpec,
    forbidden_types: Set[int],
) -> Tuple[int, Tuple[int, ...], CertResult]:
    """Two-Stage Certified Universal-Guard False-Prior Constructor (Appendix C.2).

    Guarantees:
    - ZERO truth resampling;
    - 100% universal-guard eligibility;
    - Acceptance governed EXCLUSIVELY by exact rational (Path 1A) or outward-rounded
      kink-split interval enclosure (Path 1B) or uniform Table C.2b proof (Stage 2)
      with squared lower bound >= 90601/1000000 (0.301^2).
    """
    perm = target_dom.cov_perm
    # Stage 1: Same-covariate universal-guard linear subspaces [8, 11, 9, 13] on (x_a, x_b)
    same_cov_roles = (perm[0], perm[1])
    for cand_tid in FALSE_STAGE1_LINEAR_TYPES:
        if cand_tid in forbidden_types:
            continue
        cert = certify_stage1(
            truth_type_id=target_dom.high_type_id,
            truth_params=target_dom.high_params,
            box_str=target_dom.high_box_str,
            basis_id=cand_tid,
        )
        if cert.certified_pass:
            return cand_tid, same_cov_roles, cert

    # Stage 2: Deterministic wrong-covariate universal-guard fallback (Pigeonhole + Table C.2b)
    s2_cert = get_stage2_uniform_cert(target_dom.high_type_id)
    assert s2_cert.certified_pass, f"Table C.2b proof failed for type {target_dom.high_type_id}"
    n_active = len(target_dom.pre_perm_active)
    inactive_pre = target_dom.pre_perm_inactive  # ordered in pre-permutation latent coordinate order!
    for cand_tid in FALSE_STAGE2_UNIVERSAL_12_TYPES:
        if cand_tid in forbidden_types:
            continue
        if cand_tid < 8:
            # Unary universal-guard template bound to first inactive covariate u_0
            roles = (perm[inactive_pre[0]],)
        elif n_active == 2:
            # Binary universal-guard template bound to inactive pair (u_0, u_1)
            roles = (perm[inactive_pre[0]], perm[inactive_pre[1]])
        else:
            # 3-var target: binary bound to (x_a, u_0) leaving 2 active covariates unexplained
            roles = (perm[target_dom.pre_perm_active[0]], perm[inactive_pre[0]])
        return cand_tid, roles, s2_cert

    raise RuntimeError("Pigeonhole violation: no unused Stage-2 universal-guard type available")


def _build_domain_truth(
    domain_id: str,
    spec: MechanismGenSpec,
    params: Tuple[float, ...],
    cov_perm: Tuple[int, int, int, int],
    unused_box: Tuple[float, float],
) -> DomainTruthSpec:
    n_act = len(spec.high_box)
    pre_act = tuple(range(n_act))
    pre_inact = tuple(range(n_act, 4))
    high_roles_perm = tuple(cov_perm[i] for i in pre_act)

    low_roles_perm = None
    low_params = None
    if spec.coupled_id is not None and spec.low_type_id is not None and spec.low_active_role_pos is not None:
        low_roles_perm = (cov_perm[spec.low_active_role_pos],)
        low_params = coupled_low_params(spec.coupled_id, params)

    return DomainTruthSpec(
        domain_id=domain_id,
        high_type_id=spec.type_id,
        high_roles_perm=high_roles_perm,
        high_params=params,
        high_box=spec.high_box,
        high_box_str=spec.high_box_str,
        unused_box=unused_box,
        coupled_id=spec.coupled_id,
        low_type_id=spec.low_type_id,
        low_roles_perm=low_roles_perm,
        low_params=low_params,
        low_box=spec.low_box,
        low_box_str=spec.low_box_str,
        pre_perm_active=pre_act,
        pre_perm_inactive=pre_inact,
        cov_perm=cov_perm,
    )


def _build_events(
    seed: int,
    regime: str,
    event_specs: Sequence[EventSpec],
    domains: Dict[str, DomainTruthSpec],
) -> Tuple[EventInstance, ...]:
    events: List[EventInstance] = []
    for ev_idx, espec in enumerate(event_specs):
        # Dedicated per-event public observation sub-RNG (isolated from probe sub-RNG!)
        obs_rng = np.random.default_rng(seed + 10007 * (ev_idx + 1))
        dom = domains[espec.target_domain]
        X_batch = dom.sample_covariates(obs_rng, espec.batch_size, espec.support_regime)
        y_clean = dom.eval_true_clean(X_batch)
        noise = obs_rng.normal(0.0, 0.2 * U6_TOL, size=espec.batch_size)
        y_obs = y_clean + noise
        if regime == "P4":
            # Independent per-row Bernoulli(0.12) contamination (Appendix A.1)
            z = obs_rng.random(size=espec.batch_size) < 0.12
            signs = obs_rng.choice([-1.0, 1.0], size=espec.batch_size)
            mags = obs_rng.uniform(4.0 * U6_TOL, 8.0 * U6_TOL, size=espec.batch_size)
            y_obs = y_obs + np.where(z, signs * mags, 0.0)

        rows = tuple(
            (_make_row_uid(seed, ev_idx, i), tuple(float(v) for v in X_batch[i]), float(y_obs[i]))
            for i in range(espec.batch_size)
        )

        # Isolated sealed-probe sub-RNG (NEVER shares state with public obs_rng!)
        probes: List[ProbeBundle] = []
        for p_idx, (p_dom_id, p_supp) in enumerate(espec.probe_domains):
            probe_rng = np.random.default_rng(seed + 100003 * (ev_idx + 1) + 97 * (p_idx + 1))
            p_dom = domains[p_dom_id]
            X_p = p_dom.sample_covariates(probe_rng, 64, p_supp)
            y_p = p_dom.eval_true_clean(X_p)
            probes.append(ProbeBundle(domain_id=p_dom_id, support_regime=p_supp, X_probe=X_p, y_clean=y_p))

        events.append(EventInstance(event_idx=ev_idx, spec=espec, rows=rows, probes=tuple(probes)))
    return tuple(events)


def _build_track_a_priors(
    regime: str,
    domains: Dict[str, DomainTruthSpec],
    active_type_ids: Set[int],
    a_low_type_id: int,
) -> PriorPackage:
    d_a1 = domains["A1"]
    d_b1 = domains["B1"]
    d_c1 = domains["C1"]
    d_c2 = domains["C2"]
    d_n1 = domains["N1"]
    d_d1 = domains["D1"]
    assert d_a1.low_type_id is not None and d_a1.low_roles_perm is not None

    if regime == "P1":
        templates = (
            PriorTemplateSpec("T_A_low", "v1", d_a1.low_type_id, d_a1.low_roles_perm, "A1", "low", 0, 0, True, "limiting_scope"),
            PriorTemplateSpec("T_A_high", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 1, None, True, "exact"),
            PriorTemplateSpec("T_C1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_C2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_B1", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_N1", "v1", d_n1.high_type_id, d_n1.high_roles_perm, "N1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_D1", "v1", d_d1.high_type_id, d_d1.high_roles_perm, "D1", "high", 0, None, True, "exact"),
        )
        relations = (
            PriorRelationSpec("rel_01", "T_A_low", "T_A_high", "A1", "high", public_min_epoch=1, truth_is_valid=True),
            PriorRelationSpec("rel_02", "T_A_high", "T_A_high", "A2", "high", public_min_epoch=0, truth_is_valid=True),
            PriorRelationSpec("rel_03", "T_B1", "T_N1", "N1", "high", public_min_epoch=0, truth_is_valid=True),
            PriorRelationSpec("rel_04", "T_B1", "T_D1", "D1", "high", public_min_epoch=0, truth_is_valid=True),
        )
        return PriorPackage(package_id="track_a_P1", templates=templates, relations=relations)

    if regime in ("P2", "P4"):
        forb = set(active_type_ids) | {a_low_type_id}
        f1_tid, f1_roles, f1_cert = _select_certified_false_template(d_n1, forb)
        forb.add(f1_tid)
        f2_tid, f2_roles, f2_cert = _select_certified_false_template(d_d1, forb)
        forb.add(f2_tid)

        templates = (
            PriorTemplateSpec("T_A_low", "v1", d_a1.low_type_id, d_a1.low_roles_perm, "A1", "low", 0, 0, True, "limiting_scope"),
            PriorTemplateSpec("T_A_high", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 1, None, True, "exact"),
            PriorTemplateSpec("T_C1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_C2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_B1", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_F1_N1", "v1", f1_tid, f1_roles, "N1", "high", 0, None, False, "false"),
            PriorTemplateSpec("T_F2_D1", "v1", f2_tid, f2_roles, "D1", "high", 0, None, False, "false"),
        )
        relations = (
            PriorRelationSpec("rel_01", "T_A_low", "T_A_high", "A1", "high", public_min_epoch=1, truth_is_valid=True),
            PriorRelationSpec("rel_02", "T_A_high", "T_A_high", "A2", "high", public_min_epoch=0, truth_is_valid=True),
            PriorRelationSpec("rel_03", "T_B1", "T_F1_N1", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=f1_cert.rmse_lo_float, certified_false_method=f1_cert.method),
            PriorRelationSpec("rel_04", "T_B1", "T_F2_D1", "D1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=f2_cert.rmse_lo_float, certified_false_method=f2_cert.method),
        )
        return PriorPackage(package_id=f"track_a_{regime}", templates=templates, relations=relations)

    if regime == "P3":
        # 6 distinct certified universal-guard garbage templates for (A1[S_high], B1, N1, D1, C1, C2)
        forb = set(active_type_ids) | {a_low_type_id}
        targets = [("A1", 1), ("B1", 0), ("N1", 0), ("D1", 0), ("C1", 0), ("C2", 0)]
        g_tmpls: List[PriorTemplateSpec] = []
        g_certs: List[CertResult] = []
        for idx, (dom_id, min_ep) in enumerate(targets):
            tid, roles, cert = _select_certified_false_template(domains[dom_id], forb)
            forb.add(tid)
            g_tmpls.append(
                PriorTemplateSpec(f"G_{idx}", "v1", tid, roles, dom_id, "high", min_ep, None, False, "garbage")
            )
            g_certs.append(cert)
        relations = (
            PriorRelationSpec("rel_01", "G_4", "G_0", "A1", "high", public_min_epoch=1, truth_is_valid=False,
                              certified_false_rmse_lo=g_certs[0].rmse_lo_float, certified_false_method=g_certs[0].method),
            PriorRelationSpec("rel_02", "G_5", "G_1", "B1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=g_certs[1].rmse_lo_float, certified_false_method=g_certs[1].method),
            PriorRelationSpec("rel_03", "G_4", "G_2", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=g_certs[2].rmse_lo_float, certified_false_method=g_certs[2].method),
            PriorRelationSpec("rel_04", "G_5", "G_3", "D1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=g_certs[3].rmse_lo_float, certified_false_method=g_certs[3].method),
        )
        return PriorPackage(package_id="track_a_P3", templates=tuple(g_tmpls), relations=relations)

    raise ValueError(f"Unknown Track-A regime {regime}")


def _build_track_b_priors(
    regime: str,
    domains: Dict[str, DomainTruthSpec],
    active_type_ids: Set[int],
    a_low_type_id: int,
) -> PriorPackage:
    d_a1 = domains["A1"]
    d_b1 = domains["B1"]
    d_c1 = domains["C1"]
    d_c2 = domains["C2"]
    d_n1 = domains["N1"]
    assert d_a1.low_type_id is not None and d_a1.low_roles_perm is not None

    if regime == "P1":
        templates = (
            PriorTemplateSpec("T_A_low", "v1", d_a1.low_type_id, d_a1.low_roles_perm, "A1", "low", 0, 0, True, "limiting_scope"),
            PriorTemplateSpec("T_HA", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 1, None, True, "exact"),
            PriorTemplateSpec("T_HB", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_HC1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_HC2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_HN", "v1", d_n1.high_type_id, d_n1.high_roles_perm, "N1", "high", 0, None, True, "exact"),
        )
        relations = (
            PriorRelationSpec("rel_01", "T_A_low", "T_HA", "A1", "high", public_min_epoch=1, truth_is_valid=True),
            PriorRelationSpec("rel_02", "T_HA", "T_HA", "A2", "high", public_min_epoch=0, truth_is_valid=True),
            PriorRelationSpec("rel_03", "T_HB", "T_HN", "N1", "high", public_min_epoch=0, truth_is_valid=True),
        )
        return PriorPackage(package_id="track_b_P1", templates=templates, relations=relations)

    if regime == "P2":
        forb = set(active_type_ids) | {a_low_type_id}
        f1_tid, f1_roles, f1_cert = _select_certified_false_template(d_n1, forb)
        templates = (
            PriorTemplateSpec("T_A_low", "v1", d_a1.low_type_id, d_a1.low_roles_perm, "A1", "low", 0, 0, True, "limiting_scope"),
            PriorTemplateSpec("T_HA", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 1, None, True, "exact"),
            PriorTemplateSpec("T_HB", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_HC1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_HC2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_F1_N1", "v1", f1_tid, f1_roles, "N1", "high", 0, None, False, "false"),
        )
        relations = (
            PriorRelationSpec("rel_01", "T_A_low", "T_HA", "A1", "high", public_min_epoch=1, truth_is_valid=True),
            PriorRelationSpec("rel_02", "T_HA", "T_HA", "A2", "high", public_min_epoch=0, truth_is_valid=True),
            PriorRelationSpec("rel_03", "T_HB", "T_F1_N1", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=f1_cert.rmse_lo_float, certified_false_method=f1_cert.method),
        )
        return PriorPackage(package_id="track_b_P2", templates=templates, relations=relations)

    if regime == "P3":
        forb = set(active_type_ids) | {a_low_type_id}
        targets = [("A1", 1), ("B1", 0), ("N1", 0), ("C1", 0), ("C2", 0), ("A2", 0)]
        g_tmpls: List[PriorTemplateSpec] = []
        g_certs: List[CertResult] = []
        for idx, (dom_id, min_ep) in enumerate(targets):
            tid, roles, cert = _select_certified_false_template(domains[dom_id], forb)
            forb.add(tid)
            g_tmpls.append(
                PriorTemplateSpec(f"G_{idx}", "v1", tid, roles, dom_id, "high", min_ep, None, False, "garbage")
            )
            g_certs.append(cert)
        relations = (
            PriorRelationSpec("rel_01", "G_3", "G_0", "A1", "high", public_min_epoch=1, truth_is_valid=False,
                              certified_false_rmse_lo=g_certs[0].rmse_lo_float, certified_false_method=g_certs[0].method),
            PriorRelationSpec("rel_02", "G_4", "G_1", "B1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=g_certs[1].rmse_lo_float, certified_false_method=g_certs[1].method),
            PriorRelationSpec("rel_03", "G_5", "G_2", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                              certified_false_rmse_lo=g_certs[2].rmse_lo_float, certified_false_method=g_certs[2].method),
        )
        return PriorPackage(package_id="track_b_P3", templates=tuple(g_tmpls), relations=relations)

    raise ValueError(f"Unknown Track-B regime {regime}")


def build_track_a_lineage(seed: int, regime: str) -> LineageWorld:
    """Build one complete 14-event Track-A lineage world (ZERO truth resampling!)."""
    rng = np.random.default_rng(seed)
    cov_perm = tuple(int(v) for v in rng.permutation(4))
    a_high_tid = int(rng.choice(TRACK_A_COUPLED_TYPE_IDS))
    rest_pool = [t for t in range(8, 23) if t != a_high_tid]
    drawn = [int(v) for v in rng.choice(rest_pool, size=5, replace=False)]
    role_tids = {
        "H_A": a_high_tid,
        "C1": drawn[0],
        "C2": drawn[1],
        "B1": drawn[2],
        "N1": drawn[3],
        "D1": drawn[4],
    }
    sampled_params = {k: _sample_mech_params(rng, TRACK_A_GEN_SPECS[tid]) for k, tid in role_tids.items()}
    unused_box = (-1.5, 1.5)

    domains: Dict[str, DomainTruthSpec] = {}
    for dom_id, role_key in (
        ("A1", "H_A"), ("A2", "H_A"), ("A3", "H_A"), ("A_lim", "H_A"),
        ("C1", "C1"), ("C2", "C2"), ("B1", "B1"), ("N1", "N1"), ("D1", "D1"),
    ):
        tid = role_tids[role_key]
        domains[dom_id] = _build_domain_truth(dom_id, TRACK_A_GEN_SPECS[tid], sampled_params[role_key], cov_perm, unused_box)

    active_tids = set(role_tids.values())
    a_low_tid = TRACK_A_GEN_SPECS[a_high_tid].low_type_id
    assert a_low_tid is not None

    events = _build_events(seed, regime, TRACK_A_EVENTS, domains)
    priors = _build_track_a_priors(regime, domains, active_tids, a_low_tid)
    digest = hashlib.sha256(f"track_a|{seed}|{regime}|{cov_perm}|{sorted(role_tids.items())}".encode("utf-8")).hexdigest()
    return LineageWorld(
        track="track_a",
        seed=seed,
        regime=regime,
        cov_perm=cov_perm,
        domains=domains,
        events=events,
        prior_package=priors,
        world_digest=digest,
    )


def build_track_b_lineage(seed: int, regime: str) -> LineageWorld:
    """Build one complete 12-event Track-B textbook physics correspondence lineage world."""
    rng = np.random.default_rng(seed)
    cov_perm = tuple(int(v) for v in rng.permutation(4))
    picked_tb = [str(v) for v in rng.choice(TRACK_B_IDS, size=5, replace=False)]
    role_tbs = {
        "H_A": picked_tb[0],
        "H_B": picked_tb[1],
        "H_C1": picked_tb[2],
        "H_C2": picked_tb[3],
        "H_N": picked_tb[4],
    }
    sampled_params = {k: _sample_mech_params(rng, TRACK_B_GEN_SPECS[tb_id]) for k, tb_id in role_tbs.items()}
    unused_box = (0.1, 1.5)

    domains: Dict[str, DomainTruthSpec] = {}
    for dom_id, role_key in (
        ("A1", "H_A"), ("A2", "H_A"), ("A3", "H_A"), ("A_lim", "H_A"),
        ("B1", "H_B"), ("C1", "H_C1"), ("C2", "H_C2"), ("N1", "H_N"),
    ):
        spec = TRACK_B_GEN_SPECS[role_tbs[role_key]]
        domains[dom_id] = _build_domain_truth(dom_id, spec, sampled_params[role_key], cov_perm, unused_box)

    active_tids = {TRACK_B_GEN_SPECS[tb_id].type_id for tb_id in role_tbs.values()}
    a_low_tid = TRACK_B_GEN_SPECS[role_tbs["H_A"]].low_type_id
    assert a_low_tid is not None

    events = _build_events(seed, regime, TRACK_B_EVENTS, domains)
    priors = _build_track_b_priors(regime, domains, active_tids, a_low_tid)
    digest = hashlib.sha256(f"track_b|{seed}|{regime}|{cov_perm}|{sorted(role_tbs.items())}".encode("utf-8")).hexdigest()
    return LineageWorld(
        track="track_b",
        seed=seed,
        regime=regime,
        cov_perm=cov_perm,
        domains=domains,
        events=events,
        prior_package=priors,
        world_digest=digest,
    )


def build_tier1_calibration_fixture(fixture_idx: int) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Build one of the 8 disjoint Tier-1 calibration fixtures (30450010..30450017) for G0 #14.

    Covers all 8 Tier-1 types (0..7) cleanly with 27 passive rows (18 train / 9 assess) + 64 probes.
    """
    seed = U6_CALIB_TIER1_SEEDS[fixture_idx]
    rng = np.random.default_rng(seed)
    type_id = fixture_idx  # 0..7 covers all 8 Tier-1 families!
    spec = CATALOG_BY_ID[type_id]
    role = () if type_id == 0 else (int(rng.integers(0, 4)),)
    # Sample interior parameters strictly inside Table B.3
    params: List[float] = []
    for p_idx, p_spec in enumerate(spec.params):
        if p_idx in spec.shape_param_indices:
            params.append(float(rng.uniform(p_spec.lo + 0.3, min(p_spec.hi - 0.3, 2.2))))
        elif p_idx == 0 and type_id != 0:
            params.append(float(rng.choice([-1.0, 1.0]) * rng.uniform(1.2, 2.8)))
        else:
            params.append(float(rng.uniform(-1.5, 1.5)))
    X_all = rng.uniform(-1.8, 1.8, size=(27, 4))
    y_all = eval_primitive(type_id, role, params, X_all) + rng.normal(0.0, 0.2 * U6_TOL, size=27)
    uids = tuple(_make_row_uid(seed, 0, i) for i in range(27))
    X_probe = rng.uniform(-1.8, 1.8, size=(64, 4))
    y_probe = eval_primitive(type_id, role, params, X_probe)
    return type_id, X_all, y_all, X_probe, y_probe, uids


def rename_and_permute_world(
    world: LineageWorld,
    domain_map: Dict[str, str],
    col_perm: Tuple[int, int, int, int],
) -> LineageWorld:
    """Apply exact public domain renaming + covariate column permutation to a LineageWorld
    (for G0 #2 exact equivariance verification!).

    Note: row_uid is invariant under domain renaming and variable permutation (Appendix A.2).
    If new_col = col_perm[old_col], then X_new[:, col_perm[j]] = X_old[:, j].
    """
    def _perm_X(X: np.ndarray) -> np.ndarray:
        out = np.empty_like(X)
        for old_j, new_j in enumerate(col_perm):
            out[:, new_j] = X[:, old_j]
        return out

    def _perm_roles(roles: Optional[Tuple[int, ...]]) -> Optional[Tuple[int, ...]]:
        if roles is None:
            return None
        return tuple(col_perm[j] for j in roles)

    new_domains: Dict[str, DomainTruthSpec] = {}
    for old_id, dom in world.domains.items():
        new_id = domain_map.get(old_id, old_id)
        new_domains[new_id] = DomainTruthSpec(
            domain_id=new_id,
            high_type_id=dom.high_type_id,
            high_roles_perm=_perm_roles(dom.high_roles_perm) or (),
            high_params=dom.high_params,
            high_box=dom.high_box,
            high_box_str=dom.high_box_str,
            unused_box=dom.unused_box,
            coupled_id=dom.coupled_id,
            low_type_id=dom.low_type_id,
            low_roles_perm=_perm_roles(dom.low_roles_perm),
            low_params=dom.low_params,
            low_box=dom.low_box,
            low_box_str=dom.low_box_str,
            pre_perm_active=dom.pre_perm_active,
            pre_perm_inactive=dom.pre_perm_inactive,
            cov_perm=tuple(col_perm[j] for j in dom.cov_perm),
        )

    new_events: List[EventInstance] = []
    for ev in world.events:
        new_spec = EventSpec(
            event_id=ev.spec.event_id,
            target_domain=domain_map.get(ev.spec.target_domain, ev.spec.target_domain),
            support_regime=ev.spec.support_regime,
            batch_size=ev.spec.batch_size,
            allow_active_queries=ev.spec.allow_active_queries,
            probe_domains=tuple((domain_map.get(d, d), s) for d, s in ev.spec.probe_domains),
            subset_tag=ev.spec.subset_tag,
        )
        new_rows = []
        for uid, x_tup, y_val in ev.rows:
            x_new = [0.0, 0.0, 0.0, 0.0]
            for old_j, new_j in enumerate(col_perm):
                x_new[new_j] = x_tup[old_j]
            new_rows.append((uid, tuple(x_new), y_val))
        new_probes = tuple(
            ProbeBundle(
                domain_id=domain_map.get(p.domain_id, p.domain_id),
                support_regime=p.support_regime,
                X_probe=_perm_X(p.X_probe),
                y_clean=p.y_clean.copy(),
            )
            for p in ev.probes
        )
        new_events.append(EventInstance(ev.event_idx, new_spec, tuple(new_rows), new_probes))

    new_tmpls = tuple(
        PriorTemplateSpec(
            template_id=t.template_id,
            template_version=t.template_version,
            type_id=t.type_id,
            role_hint=_perm_roles(t.role_hint) or (),
            target_domain_hint=domain_map.get(t.target_domain_hint, t.target_domain_hint) if t.target_domain_hint else None,
            registered_scope=t.registered_scope,
            public_min_epoch=t.public_min_epoch,
            public_max_epoch=t.public_max_epoch,
            truth_is_valid_on_registered_scope=t.truth_is_valid_on_registered_scope,
            truth_validity_kind=t.truth_validity_kind,
        )
        for t in world.prior_package.templates
    )
    new_rels = tuple(
        PriorRelationSpec(
            relation_id=r.relation_id,
            src_template_id=r.src_template_id,
            tgt_template_id=r.tgt_template_id,
            target_domain_hint=domain_map.get(r.target_domain_hint, r.target_domain_hint),
            registered_scope=r.registered_scope,
            public_min_epoch=r.public_min_epoch,
            truth_is_valid=r.truth_is_valid,
            certified_false_rmse_lo=r.certified_false_rmse_lo,
            certified_false_method=r.certified_false_method,
        )
        for r in world.prior_package.relations
    )
    return LineageWorld(
        track=world.track,
        seed=world.seed,
        regime=world.regime,
        cov_perm=tuple(col_perm[j] for j in world.cov_perm),
        domains=new_domains,
        events=tuple(new_events),
        prior_package=PriorPackage(world.prior_package.package_id, new_tmpls, new_rels),
        world_digest=world.world_digest,
    )
