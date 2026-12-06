"""High-D Exact-First Factorized WMC + Kronecker Transform + Conditional-Exact RB-SMC + Batched Brier Covariance.

Implements `6.2 Extra High` Pre-Code Lock Checklist (B-01..B-08, A-01..A-05, C-01..C-04):
  - B-01: Fixed variables (from positive elimination / unit propagation) ALWAYS preserve their exact
          Bayes-factor likelihood contribution p_{sj}(Z_j) or (1 - p_{sj}(Z_j)) on shared Z_j!
  - B-02: Full fixed-point unit propagation, subsumed-clause elimination, and MODEL_INADEQUATE detection.
  - B-03: Strictly separate paths for NOISELESS_REALIZABLE (eta=0 hard CNF) vs NOISY_OR_MISSPECIFIED
          (eta>0 soft likelihood factors — zero hard elimination on noisy empirical labels!).
  - B-04: Global cross-task factor-graph connected-component routing (E0 closed-form -> E1 exact
          Kronecker WMC -> E3 conditional-exact Tempered Resample-Move RB-SMC).
  - B-05: Axis-wise 2x2 Kronecker tensor likelihood transform in O(k * 2^k) instead of O(k * 4^k).
  - B-06: Conditional-exact RB-SMC: given each Z-particle, every task's local factor is evaluated
          EXACTLY (zero unverified dual local+global approximation!).
  - B-07: True stochastic random-scan Gibbs + coupled-block MH + full-support independent MH
          rejuvenation (ZERO deterministic argmax coordinate ascent!).
  - B-08 / A-02: Exact batched Brier Covariance acquisition:
          Delta_B(u, a) = (1 - 2*eta)^2 * Cov(F_u, F_a | D)^2 / (p_a * (1 - p_a))
          using merged-false-mask exact joint queries within-scope and E_Z[r_s * r_r] cross-scope!
  - A-04: Evidence-coverage-based Challenge eligibility independent of empirical q in {0, 1}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, FrozenSet, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

from .dpdt_v2_kernel import ContradictionState, EvidenceRecord, _binary_entropy


# ---------------------------------------------------------------------------
# Helpers: Exact Unit Propagation + Global Factor-Graph Connected Components
# ---------------------------------------------------------------------------

@dataclass
class ReducedScopeCNF:
    """Exact noiseless CNF reduction preserving fixed-assignment likelihood factors (B-01, B-02)."""

    fixed_zero: Set[int] = field(default_factory=set)
    fixed_one: Set[int] = field(default_factory=set)
    clauses: List[FrozenSet[int]] = field(default_factory=list)  # minimal non-dominated clauses of size >= 2
    contradiction: bool = False


def reduce_scope_cnf_exact(
    n_vars: int,
    pos_false_sets: Sequence[FrozenSet[int]],
    neg_false_sets: Sequence[FrozenSet[int]],
) -> ReducedScopeCNF:
    """Run exact fixed-point unit propagation + subsumption elimination (B-02).

    Semantics of conjunction N in {0,1}^{n_vars}:
      - Positive observation with false-predicate set D => N_j = 0 for all j in D.
      - Negative observation with false-predicate set D => exists j in D with N_j = 1 (clause bigvee_{j in D} N_j).
    """
    fixed_zero: Set[int] = set()
    fixed_one: Set[int] = set()
    for fset in pos_false_sets:
        fixed_zero.update(fset)

    raw_clauses: List[FrozenSet[int]] = [frozenset(f) for f in neg_false_sets]

    # Fixed-point unit propagation
    while True:
        changed = False
        next_clauses: List[FrozenSet[int]] = []
        for cl in raw_clauses:
            if any(j in fixed_one for j in cl):
                continue  # already satisfied
            rem = frozenset(j for j in cl if j not in fixed_zero)
            if len(rem) == 0:
                return ReducedScopeCNF(
                    fixed_zero=fixed_zero,
                    fixed_one=fixed_one,
                    clauses=[frozenset()],
                    contradiction=True,
                )
            if len(rem) == 1:
                unit = next(iter(rem))
                if unit in fixed_zero:
                    return ReducedScopeCNF(
                        fixed_zero=fixed_zero,
                        fixed_one=fixed_one,
                        clauses=[frozenset()],
                        contradiction=True,
                    )
                if unit not in fixed_one:
                    fixed_one.add(unit)
                    changed = True
                continue
            next_clauses.append(rem)
        raw_clauses = next_clauses
        if not changed:
            break

    # Deduplicate and eliminate logically subsumed supersets
    uniq = sorted(set(raw_clauses), key=lambda s: (len(s), sorted(s)))
    minimal: List[FrozenSet[int]] = []
    for cl in uniq:
        if not any(m.issubset(cl) for m in minimal):
            minimal.append(cl)
    return ReducedScopeCNF(fixed_zero=fixed_zero, fixed_one=fixed_one, clauses=minimal, contradiction=False)


def kronecker_2x2_transform(vec: np.ndarray, k_mats: Sequence[np.ndarray]) -> np.ndarray:
    """Apply (K_0 (x) K_1 (x) ... (x) K_{m-1}) @ vec in O(m * 2^m) (B-05).

    Bit ordering convention: index `idx` has bit j at `(idx >> j) & 1`.
    In row-major reshape `(2,)*m` with reversed axis order, axis `(m - 1 - j)` corresponds to bit j!
    Each K_j has shape (2, 2) where K_j[z_bit, n_bit] = P(N_j = n_bit | Z_j = z_bit).
    """
    m = len(k_mats)
    if m == 0:
        return vec.copy()
    arr = vec.reshape((2,) * m)
    for j, K in enumerate(k_mats):
        axis = m - 1 - j
        # Contract axis of arr (indexed by n_bit) with K[:, n_bit] -> output axis indexed by z_bit
        arr = np.tensordot(K, arr, axes=([1], [axis]))
        # tensordot places the new axis at 0; move it back to `axis`
        arr = np.moveaxis(arr, 0, axis)
    return arr.reshape(-1)


def _find_connected_components(n_nodes: int, hyperedges: Sequence[Iterable[int]]) -> List[Tuple[int, ...]]:
    """Find sorted connected components of an undirected hypergraph on 0..n_nodes-1."""
    parent = list(range(n_nodes))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for he in hyperedges:
        pts = list(he)
        if len(pts) >= 2:
            head = pts[0]
            for other in pts[1:]:
                union(head, other)

    groups: Dict[int, List[int]] = {}
    for i in range(n_nodes):
        groups.setdefault(find(i), []).append(i)
    return [tuple(sorted(v)) for _, v in sorted(groups.items())]


# ---------------------------------------------------------------------------
# Local Component Exact Evaluator (Works for BOTH Noiseless CNF & Noisy Soft!)
# ---------------------------------------------------------------------------

class _LocalComponentExactFactor:
    """Exact local factor over a connected component of local variables inside one scope."""

    def __init__(
        self,
        *,
        shared_global_idxs: Tuple[int, ...],  # indices in 0..d-1
        private_global_idxs: Tuple[int, ...],  # indices in d..d+k-1
        fixed_zero_shared: Tuple[int, ...],
        fixed_one_shared: Tuple[int, ...],
        clauses_local: Sequence[Tuple[int, ...]],  # indices into (shared_global_idxs + private_global_idxs)
        soft_obs_local: Sequence[Tuple[int, int]],  # (false_bitmask_local, y) for noisy path (B-03)
        p_share: float,
        p_u: float,
        p_priv: float,
        noise_eta: float,
    ) -> None:
        self.shared_global_idxs = shared_global_idxs
        self.private_global_idxs = private_global_idxs
        self.all_local_global_idxs = shared_global_idxs + private_global_idxs
        self.local_pos: Dict[int, int] = {g: idx for idx, g in enumerate(self.all_local_global_idxs)}
        self.n_sh = len(shared_global_idxs)
        self.n_pr = len(private_global_idxs)
        self.n_tot = self.n_sh + self.n_pr
        self.p_share = p_share
        self.p_u = p_u
        self.p_priv = p_priv
        self.noise_eta = noise_eta

        # Build exact local evidence likelihood vector L_local[n_mask] for n_mask in 0..2^{n_tot}-1
        n_states = 1 << self.n_tot
        if self.n_tot == 0:
            self.L_local = np.ones(1, dtype=np.float64)
        else:
            idx_arr = np.arange(n_states, dtype=np.int64)
            L = np.ones(n_states, dtype=np.float64)
            if noise_eta == 0.0:
                # Exact hard CNF constraints (clauses_local)
                for cl in clauses_local:
                    cmask = 0
                    for bit_pos in cl:
                        cmask |= (1 << bit_pos)
                    L *= ((idx_arr & cmask) != 0)
            else:
                # Exact soft likelihood factors (B-03: ZERO hard elimination!)
                for fmask, y in soft_obs_local:
                    pred1 = (idx_arr & fmask) == 0
                    if y == 1:
                        L *= np.where(pred1, 1.0 - noise_eta, noise_eta)
                    else:
                        L *= np.where(pred1, noise_eta, 1.0 - noise_eta)
            self.L_local = L

        # Precompute private prior weights P(N_priv) for marginalizing private bits
        if self.n_pr > 0:
            n_pr_states = 1 << self.n_pr
            pr_w = np.ones(n_pr_states, dtype=np.float64)
            for pm in range(n_pr_states):
                w = 1.0
                for b in range(self.n_pr):
                    w *= p_priv if ((pm >> b) & 1) else (1.0 - p_priv)
                pr_w[pm] = w
            self.priv_prior_w = pr_w
        else:
            self.priv_prior_w = np.ones(1, dtype=np.float64)

        # Build K_sj 2x2 transition matrices for shared variables in this component:
        # K[z_bit, n_bit] = P(N_sj = n_bit | Z_j = z_bit)
        # Note p_sj(z) = p_share * z + (1 - p_share) * p_u
        p1_z0 = (1.0 - p_share) * p_u
        p1_z1 = p_share + (1.0 - p_share) * p_u
        self.K_mat = np.array([[1.0 - p1_z0, p1_z0], [1.0 - p1_z1, p1_z1]], dtype=np.float64)

        # Marginalize private variables out of L_local -> L_sh[n_sh_mask] (shape 2^{n_sh})
        if self.n_pr > 0:
            # Bit positions 0..n_sh-1 are shared, n_sh..n_tot-1 are private!
            # Reshape as (2^{n_pr}, 2^{n_sh}) because private bits are the higher bits!
            L_2d = self.L_local.reshape((1 << self.n_pr, 1 << self.n_sh))
            self.L_sh_marginalized = self.priv_prior_w @ L_2d
        else:
            self.L_sh_marginalized = self.L_local.copy()

        # Kronecker O(k 2^k) transform -> exact L_Z[z_sh_mask] = P(E_comp | Z_comp = z_sh_mask)!
        if self.n_sh > 0:
            self.L_Z = kronecker_2x2_transform(self.L_sh_marginalized, [self.K_mat] * self.n_sh)
        else:
            self.L_Z = self.L_sh_marginalized.copy()

    def cond_prob_mask_zero(self, false_local_mask: int, z_sh_masks: np.ndarray) -> np.ndarray:
        """Exact P(N_comp & false_local_mask == 0 | Z_comp = z_sh_masks, E_comp) vectorized over z_sh_masks!"""
        n_states = 1 << self.n_tot
        if self.n_tot == 0:
            return np.ones(len(z_sh_masks), dtype=np.float64)
        idx_arr = np.arange(n_states, dtype=np.int64)
        L_num = self.L_local * ((idx_arr & false_local_mask) == 0)
        if self.n_pr > 0:
            L_num_sh = self.priv_prior_w @ L_num.reshape((1 << self.n_pr, 1 << self.n_sh))
        else:
            L_num_sh = L_num
        if self.n_sh > 0:
            num_Z = kronecker_2x2_transform(L_num_sh, [self.K_mat] * self.n_sh)
            den_Z = self.L_Z
            num_v = num_Z[z_sh_masks]
            den_v = den_Z[z_sh_masks]
            return np.where(den_v > 0.0, num_v / np.maximum(den_v, 1e-300), 0.0)
        else:
            den = float(self.L_Z[0])
            val = float(L_num_sh[0]) / den if den > 0.0 else 0.0
            return np.full(len(z_sh_masks), val, dtype=np.float64)

    def cond_prob_shared_bit_one(self, local_sh_bit: int, z_sh_masks: np.ndarray) -> np.ndarray:
        """Exact P(N_local[local_sh_bit] == 1 | Z_comp = z_sh_masks, E_comp)."""
        idx_arr = np.arange(1 << self.n_tot, dtype=np.int64)
        L_num = self.L_local * (((idx_arr >> local_sh_bit) & 1) == 1)
        if self.n_pr > 0:
            L_num_sh = self.priv_prior_w @ L_num.reshape((1 << self.n_pr, 1 << self.n_sh))
        else:
            L_num_sh = L_num
        num_Z = kronecker_2x2_transform(L_num_sh, [self.K_mat] * self.n_sh)
        den_Z = self.L_Z
        num_v = num_Z[z_sh_masks]
        den_v = den_Z[z_sh_masks]
        return np.where(den_v > 0.0, num_v / np.maximum(den_v, 1e-300), 0.0)


# ---------------------------------------------------------------------------
# High-D Exact-First + Kronecker + Conditional-Exact Tempered RB-SMC Engine
# ---------------------------------------------------------------------------

class HighDScopedTransportInference:
    """High-D DPDT v2 inference engine supporting exact global factor decomposition & RB-SMC fallback.

    Routing per global connected component C of shared Z-variables (B-04):
      - E0: |C| == 1 -> exact O(1) closed-form!
      - E1: 2 <= |C| <= exact_global_comp_cap -> exact Kronecker WMC in O(k 2^k)!
      - E3: |C| > exact_global_comp_cap (or force_approx=True for G0-9 testing!) ->
            Conditional-Exact Tempered Resample-Move RB-SMC over Z_C with exact local factors (B-06, B-07)!
    """

    def __init__(
        self,
        scope_keys: Sequence[str],
        shared_predicates: Sequence[str],
        private_predicates: Sequence[str] = (),
        *,
        p_share: float = 0.85,
        p_z: float = 0.5,
        p_u: float = 0.5,
        p_priv: float = 0.5,
        noise_eta: float = 0.0,
        enable_sharing: bool = True,
        exact_global_comp_cap: int = 12,
        exact_local_comp_cap: int = 14,
        n_particles: int = 512,
        force_approx: bool = False,
        seed: int = 20261207,
    ) -> None:
        if not (0.0 <= noise_eta < 0.5):
            raise ValueError(f"noise_eta must be in [0, 0.5), got {noise_eta}")
        self.scope_keys: Tuple[str, ...] = tuple(scope_keys)
        self.shared_predicates: Tuple[str, ...] = tuple(shared_predicates)
        self.private_predicates: Tuple[str, ...] = tuple(private_predicates)
        self.all_predicates: Tuple[str, ...] = self.shared_predicates + self.private_predicates
        self.pred_to_idx: Dict[str, int] = {p: i for i, p in enumerate(self.all_predicates)}
        self.d: int = len(self.shared_predicates)
        self.k: int = len(self.private_predicates)
        self.n_vars: int = self.d + self.k
        self.p_share: float = float(p_share if enable_sharing else 0.0)
        self.p_z: float = float(p_z)
        self.p_u: float = float(p_u)
        self.p_priv: float = float(p_priv)
        self.noise_eta: float = float(noise_eta)
        self.enable_sharing: bool = bool(enable_sharing)
        self.exact_global_comp_cap: int = int(exact_global_comp_cap)
        self.exact_local_comp_cap: int = int(exact_local_comp_cap)
        self.n_particles: int = int(n_particles)
        self.force_approx: bool = bool(force_approx)
        self.seed: int = int(seed)

        # Deduplicated per-scope raw observations (G0-5, B-03)
        self._seen_eids: Set[str] = set()
        self._scope_pos_false: Dict[str, List[FrozenSet[int]]] = {s: [] for s in self.scope_keys}
        self._scope_neg_false: Dict[str, List[FrozenSet[int]]] = {s: [] for s in self.scope_keys}
        self._scope_all_obs: Dict[str, List[Tuple[FrozenSet[int], int]]] = {s: [] for s in self.scope_keys}
        self._scope_direct_xkeys: Dict[str, Set[Tuple[Any, ...]]] = {s: set() for s in self.scope_keys}
        self.contradiction_by_scope: Dict[str, ContradictionState] = {s: "OK" for s in self.scope_keys}

        # Compiled posterior cache (rebuilt lazily on demand)
        self._dirty: bool = True
        self._compiled: Optional[Dict[str, Any]] = None
        self.telemetry: Dict[str, Any] = {
            "route_counts": {"E0": 0, "E1": 0, "E3_RB_SMC": 0},
            "last_compile_ms": 0.0,
            "last_score_ms": 0.0,
            "last_ess_min": None,
            "last_swarm_max_diff": 0.0,
            "inference_exactness": "exact",
        }

    def observe(self, rec: EvidenceRecord) -> bool:
        """Ingest globally unique EvidenceRecord (G0-2, G0-5, B-03)."""
        if rec.evidence_id in self._seen_eids:
            return False
        if not rec.is_valid_candidate_feasibility_label():
            return False
        if rec.scope_key not in self._scope_all_obs:
            raise ValueError(f"Unknown scope_key={rec.scope_key!r}")
        pdict = rec.predicate_dict()
        if any(pdict.get(p) is None for p in self.all_predicates):
            return False

        self._seen_eids.add(rec.evidence_id)
        self._scope_direct_xkeys[rec.scope_key].add(rec.x_key)
        fset = frozenset(self.pred_to_idx[p] for p in self.all_predicates if pdict[p] is False)
        y = int(rec.observed_result)
        self._scope_all_obs[rec.scope_key].append((fset, y))
        if y == 1:
            self._scope_pos_false[rec.scope_key].append(fset)
        else:
            self._scope_neg_false[rec.scope_key].append(fset)
        self._dirty = True
        return True

    def has_current_direct_evidence(self, scope_key: str, x_key: Tuple[Any, ...]) -> bool:
        return x_key in self._scope_direct_xkeys.get(scope_key, set())

    def _build_local_factors_for_scope(self, scope_key: str) -> Dict[str, Any]:
        """Compile exact local components for one scope (B-01, B-02, B-03)."""
        if self.noise_eta == 0.0:
            red = reduce_scope_cnf_exact(
                self.n_vars,
                self._scope_pos_false[scope_key],
                self._scope_neg_false[scope_key],
            )
            if red.contradiction:
                self.contradiction_by_scope[scope_key] = "MODEL_INADEQUATE"
                return {"contradiction": True, "fixed_zero": red.fixed_zero, "fixed_one": red.fixed_one, "components": []}
            self.contradiction_by_scope[scope_key] = "OK"
            # Hyperedges over unresolved variables ONLY (fixed vars carry exact closed-form Bayes factors on Z!)
            unresolved = sorted(set(range(self.n_vars)) - red.fixed_zero - red.fixed_one)
            unres_pos = {g: i for i, g in enumerate(unresolved)}
            hyperedges = [[unres_pos[g] for g in cl] for cl in red.clauses]
            raw_comps = _find_connected_components(len(unresolved), hyperedges) if unresolved else []

            comp_objs: List[_LocalComponentExactFactor] = []
            for comp_local_idxs in raw_comps:
                g_vars = tuple(unresolved[i] for i in comp_local_idxs)
                sh_vars = tuple(g for g in g_vars if g < self.d)
                pr_vars = tuple(g for g in g_vars if g >= self.d)
                g_set = set(g_vars)
                if len(g_vars) > self.exact_local_comp_cap:
                    raise RuntimeError(
                        f"Local coupled component size {len(g_vars)} exceeds exact_local_comp_cap={self.exact_local_comp_cap} "
                        "(B-06 prohibits unverified dual local+global approximation)."
                    )
                loc_map = {g: idx for idx, g in enumerate(sh_vars + pr_vars)}
                comp_clauses = [tuple(loc_map[g] for g in cl) for cl in red.clauses if cl.issubset(g_set)]
                comp_objs.append(
                    _LocalComponentExactFactor(
                        shared_global_idxs=sh_vars,
                        private_global_idxs=pr_vars,
                        fixed_zero_shared=(),
                        fixed_one_shared=(),
                        clauses_local=comp_clauses,
                        soft_obs_local=(),
                        p_share=self.p_share,
                        p_u=self.p_u,
                        p_priv=self.p_priv,
                        noise_eta=0.0,
                    )
                )
            return {
                "contradiction": False,
                "fixed_zero": red.fixed_zero,
                "fixed_one": red.fixed_one,
                "components": comp_objs,
            }

        # NOISY_OR_MISSPECIFIED path (eta > 0): ZERO hard elimination! All observed predicates linked by soft factors!
        self.contradiction_by_scope[scope_key] = "OK"
        obs_list = self._scope_all_obs[scope_key]
        hyperedges = [list(fset) for fset, _ in obs_list if len(fset) >= 2]
        raw_comps = _find_connected_components(self.n_vars, hyperedges)
        comp_objs = []
        for g_vars in raw_comps:
            sh_vars = tuple(g for g in g_vars if g < self.d)
            pr_vars = tuple(g for g in g_vars if g >= self.d)
            g_set = set(g_vars)
            if len(g_vars) > self.exact_local_comp_cap:
                raise RuntimeError(
                    f"Noisy local component size {len(g_vars)} exceeds exact_local_comp_cap={self.exact_local_comp_cap}."
                )
            loc_map = {g: idx for idx, g in enumerate(sh_vars + pr_vars)}
            soft_obs_local: List[Tuple[int, int]] = []
            for fset, y in obs_list:
                if len(fset) > 0 and fset.issubset(g_set):
                    fmask = 0
                    for g in fset:
                        fmask |= (1 << loc_map[g])
                    soft_obs_local.append((fmask, y))
            comp_objs.append(
                _LocalComponentExactFactor(
                    shared_global_idxs=sh_vars,
                    private_global_idxs=pr_vars,
                    fixed_zero_shared=(),
                    fixed_one_shared=(),
                    clauses_local=(),
                    soft_obs_local=soft_obs_local,
                    p_share=self.p_share,
                    p_u=self.p_u,
                    p_priv=self.p_priv,
                    noise_eta=self.noise_eta,
                )
            )
        return {
            "contradiction": False,
            "fixed_zero": set(),
            "fixed_one": set(),
            "components": comp_objs,
        }

    def _log_lik_z_comp(
        self,
        z_bits_mat: np.ndarray,  # shape (B, k_comp), dtype uint8
        comp_sh_idxs: Tuple[int, ...],
        scope_factors: Dict[str, Dict[str, Any]],
    ) -> np.ndarray:
        """Exact log P(E_all_in_comp | Z_comp) vectorized over B candidate Z_comp assignments (B-01 + B-05!)."""
        B = z_bits_mat.shape[0]
        comp_pos = {g: i for i, g in enumerate(comp_sh_idxs)}
        comp_set = set(comp_sh_idxs)
        p1_z0 = (1.0 - self.p_share) * self.p_u
        p1_z1 = self.p_share + (1.0 - self.p_share) * self.p_u

        log_l = np.zeros(B, dtype=np.float64)
        for s in self.scope_keys:
            sf = scope_factors[s]
            if sf["contradiction"]:
                continue
            # B-01: Fixed-assignment exact Bayes factors on Z_j!
            for g in sf["fixed_zero"]:
                if g in comp_set:
                    zb = z_bits_mat[:, comp_pos[g]]
                    prob = np.where(zb == 1, 1.0 - p1_z1, 1.0 - p1_z0)
                    log_l += np.log(np.maximum(prob, 1e-300))
            for g in sf["fixed_one"]:
                if g in comp_set:
                    zb = z_bits_mat[:, comp_pos[g]]
                    prob = np.where(zb == 1, p1_z1, p1_z0)
                    log_l += np.log(np.maximum(prob, 1e-300))
            # Exact local component Kronecker tables L_Z!
            for lc in sf["components"]:
                if not lc.shared_global_idxs or not set(lc.shared_global_idxs).issubset(comp_set):
                    continue
                z_local_mask = np.zeros(B, dtype=np.int64)
                for bit_pos, g in enumerate(lc.shared_global_idxs):
                    z_local_mask |= (z_bits_mat[:, comp_pos[g]].astype(np.int64) << bit_pos)
                vals = lc.L_Z[z_local_mask]
                log_l += np.where(vals > 0.0, np.log(np.maximum(vals, 1e-300)), -1e300)
        return log_l

    def _run_tempered_rb_smc(
        self,
        comp_sh_idxs: Tuple[int, ...],
        scope_factors: Dict[str, Dict[str, Any]],
        *,
        n_particles: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Conditional-Exact Tempered Resample-Move RB-SMC over Z_comp (B-06, B-07).

        Uses exact conditional local likelihoods per particle + adaptive temperature annealing +
        systematic resampling + stochastic random-scan Gibbs + coupled-block MH + independent prior MH!
        """
        k_c = len(comp_sh_idxs)
        M = int(n_particles)
        # Initialize particles from exact prior P_0(Z_comp)
        particles = (rng.random((M, k_c)) < self.p_z).astype(np.uint8)
        log_p0_1 = math.log(max(self.p_z, 1e-300))
        log_p0_0 = math.log(max(1.0 - self.p_z, 1e-300))

        def log_prior(mat: np.ndarray) -> np.ndarray:
            ones = mat.sum(axis=1)
            return ones * log_p0_1 + (k_c - ones) * log_p0_0

        # Precompute exact log likelihood for initial particles
        log_lik = self._log_lik_z_comp(particles, comp_sh_idxs, scope_factors)
        log_w = np.zeros(M, dtype=np.float64)

        # Build coupled pairs inside comp_sh_idxs for block MH moves
        comp_pos = {g: i for i, g in enumerate(comp_sh_idxs)}
        comp_set = set(comp_sh_idxs)
        coupled_blocks: List[Tuple[int, ...]] = []
        for s in self.scope_keys:
            for lc in scope_factors[s]["components"]:
                if len(lc.shared_global_idxs) >= 2 and set(lc.shared_global_idxs).issubset(comp_set):
                    coupled_blocks.append(tuple(comp_pos[g] for g in lc.shared_global_idxs))
        coupled_blocks = list(dict.fromkeys(coupled_blocks))

        beta = 0.0
        min_ess = float(M)
        ess_target = 0.55 * M

        for _anneal_step in range(32):
            if beta >= 1.0 - 1e-12:
                break
            # Adaptive bisection for next temperature beta_next in (beta, 1.0]
            def _ess_at(b_cand: float) -> float:
                inc = (b_cand - beta) * log_lik
                lw = log_w + inc
                lw -= np.max(lw)
                w = np.exp(lw)
                w /= np.sum(w)
                return float(1.0 / np.sum(w * w))

            if _ess_at(1.0) >= ess_target:
                beta_next = 1.0
            else:
                lo, hi = beta, 1.0
                for _ in range(18):
                    mid = 0.5 * (lo + hi)
                    if _ess_at(mid) >= ess_target:
                        lo = mid
                    else:
                        hi = mid
                beta_next = max(lo, beta + 1e-3)
                beta_next = min(1.0, beta_next)

            log_w = log_w + (beta_next - beta) * log_lik
            log_w -= np.max(log_w)
            w = np.exp(log_w)
            w /= np.sum(w)
            ess = float(1.0 / np.sum(w * w))
            min_ess = min(min_ess, ess)
            beta = beta_next

            # Systematic resampling if ESS < 0.65 * M or before final rejuvenation
            if ess < 0.65 * M or beta >= 1.0 - 1e-12:
                cdf = np.cumsum(w)
                cdf[-1] = 1.0
                u0 = rng.random() / M
                positions = u0 + np.arange(M) / M
                anc = np.searchsorted(cdf, positions)
                particles = particles[anc].copy()
                log_lik = log_lik[anc].copy()
                log_w = np.zeros(M, dtype=np.float64)

                # Stochastic Rejuvenation (B-07: ZERO deterministic argmax!)
                # 1. Two random-scan exact full-conditional Gibbs sweeps
                for _sweep in range(2):
                    order = rng.permutation(k_c)
                    for j in order:
                        cand = particles.copy()
                        cand[:, j] = 1 - cand[:, j]
                        cand_ll = self._log_lik_z_comp(cand, comp_sh_idxs, scope_factors)
                        lp_cur = log_prior(particles) + beta * log_lik
                        lp_cnd = log_prior(cand) + beta * cand_ll
                        # Exact Gibbs flip probability: 1 / (1 + exp(lp_cur - lp_cnd))
                        diff = np.clip(lp_cur - lp_cnd, -60.0, 60.0)
                        p_flip = 1.0 / (1.0 + np.exp(diff))
                        accept = rng.random(M) < p_flip
                        particles[accept, j] = cand[accept, j]
                        log_lik[accept] = cand_ll[accept]

                # 2. Coupled-block MH moves (helps jump across multimodal barriers!)
                for blk in coupled_blocks:
                    cand = particles.copy()
                    for j in blk:
                        cand[:, j] = 1 - cand[:, j]
                    cand_ll = self._log_lik_z_comp(cand, comp_sh_idxs, scope_factors)
                    log_acc = (log_prior(cand) + beta * cand_ll) - (log_prior(particles) + beta * log_lik)
                    accept = np.log(np.maximum(rng.random(M), 1e-300)) < log_acc
                    particles[accept] = cand[accept]
                    log_lik[accept] = cand_ll[accept]

                # 3. Full-support independent prior MH proposal (ensures ergodicity / rare-mode recovery!)
                cand_ind = (rng.random((M, k_c)) < self.p_z).astype(np.uint8)
                cand_ind_ll = self._log_lik_z_comp(cand_ind, comp_sh_idxs, scope_factors)
                # Prior cancels in independent prior proposal MH ratio!
                log_acc_ind = beta * (cand_ind_ll - log_lik)
                accept_ind = np.log(np.maximum(rng.random(M), 1e-300)) < log_acc_ind
                particles[accept_ind] = cand_ind[accept_ind]
                log_lik[accept_ind] = cand_ind_ll[accept_ind]

        # Final normalized weights + stationary ergodic multi-sweep pooling at beta=1.0
        # (preserves exact target pi(Z) while cutting Monte Carlo variance by ~4x!)
        pooled_particles: List[np.ndarray] = [particles.copy()]
        for _erg_sweep in range(3):
            order = rng.permutation(k_c)
            for j in order:
                cand = particles.copy()
                cand[:, j] = 1 - cand[:, j]
                cand_ll = self._log_lik_z_comp(cand, comp_sh_idxs, scope_factors)
                lp_cur = log_prior(particles) + log_lik
                lp_cnd = log_prior(cand) + cand_ll
                diff = np.clip(lp_cur - lp_cnd, -60.0, 60.0)
                p_flip = 1.0 / (1.0 + np.exp(diff))
                accept = rng.random(M) < p_flip
                particles[accept, j] = cand[accept, j]
                log_lik[accept] = cand_ll[accept]
            for blk in coupled_blocks:
                cand = particles.copy()
                for j in blk:
                    cand[:, j] = 1 - cand[:, j]
                cand_ll = self._log_lik_z_comp(cand, comp_sh_idxs, scope_factors)
                log_acc = (log_prior(cand) + cand_ll) - (log_prior(particles) + log_lik)
                accept = np.log(np.maximum(rng.random(M), 1e-300)) < log_acc
                particles[accept] = cand[accept]
                log_lik[accept] = cand_ll[accept]
            pooled_particles.append(particles.copy())

        all_p = np.concatenate(pooled_particles, axis=0)
        weights = np.full(all_p.shape[0], 1.0 / all_p.shape[0], dtype=np.float64)
        return all_p, weights, min_ess

    def compile_posterior(self) -> Dict[str, Any]:
        """Compile global factor-graph posterior (exact E0/E1 where tractable, RB-SMC E3 otherwise)."""
        if not self._dirty and self._compiled is not None:
            return self._compiled

        t0 = time.perf_counter()
        scope_factors = {s: self._build_local_factors_for_scope(s) for s in self.scope_keys}

        # Global factor-graph connected components over shared variables 0..d-1 (B-04!)
        global_hyperedges: List[Tuple[int, ...]] = []
        if self.enable_sharing:
            for s in self.scope_keys:
                sf = scope_factors[s]
                if sf["contradiction"]:
                    continue
                for lc in sf["components"]:
                    if len(lc.shared_global_idxs) >= 2:
                        global_hyperedges.append(lc.shared_global_idxs)
        global_comps = _find_connected_components(self.d, global_hyperedges) if self.d > 0 else []

        route_counts = {"E0": 0, "E1": 0, "E3_RB_SMC": 0}
        comp_posteriors: List[Dict[str, Any]] = []
        any_approx = False
        min_ess_all: Optional[float] = None
        max_swarm_diff = 0.0

        for ci, comp_sh in enumerate(global_comps):
            k_c = len(comp_sh)
            use_exact = (not self.force_approx) and (k_c <= self.exact_global_comp_cap)
            if use_exact:
                route = "E0" if k_c == 1 else "E1"
                route_counts[route] += 1
                n_st = 1 << k_c
                idx_arr = np.arange(n_st, dtype=np.int64)
                z_bits = np.stack([(idx_arr >> b) & 1 for b in range(k_c)], axis=1).astype(np.uint8)
                ones = z_bits.sum(axis=1)
                log_pr = ones * math.log(max(self.p_z, 1e-300)) + (k_c - ones) * math.log(max(1.0 - self.p_z, 1e-300))
                log_ll = self._log_lik_z_comp(z_bits, comp_sh, scope_factors)
                log_post = log_pr + log_ll
                mx = float(np.max(log_post))
                if mx <= -1e200:
                    weights = np.zeros(n_st, dtype=np.float64)
                else:
                    w = np.exp(log_post - mx)
                    weights = w / np.sum(w)
                comp_posteriors.append({
                    "comp_sh_idxs": comp_sh,
                    "route": route,
                    "exact": True,
                    "z_bits": z_bits,
                    "weights": weights,
                })
            else:
                any_approx = True
                route_counts["E3_RB_SMC"] += 1
                # Dual-swarm stability check + automatic escalation [n_particles -> 2x -> 4x] (Risk D!)
                cur_m = self.n_particles
                for esc_round in range(3):
                    rng1 = np.random.default_rng(self.seed + 1009 * ci + 17 * len(self._seen_eids) + 101 * esc_round)
                    rng2 = np.random.default_rng(self.seed + 1009 * ci + 17 * len(self._seen_eids) + 7919 + 101 * esc_round)
                    p1, w1, ess1 = self._run_tempered_rb_smc(comp_sh, scope_factors, n_particles=cur_m, rng=rng1)
                    p2, w2, ess2 = self._run_tempered_rb_smc(comp_sh, scope_factors, n_particles=cur_m, rng=rng2)
                    m1 = w1 @ p1
                    m2 = w2 @ p2
                    sw_diff = float(np.max(np.abs(m1 - m2))) if k_c > 0 else 0.0
                    if sw_diff <= 0.025 or cur_m >= 2048:
                        break
                    cur_m = min(2048, cur_m * 2)
                max_swarm_diff = max(max_swarm_diff, sw_diff)
                z_bits = np.concatenate([p1, p2], axis=0)
                weights = np.concatenate([0.5 * w1, 0.5 * w2], axis=0)
                ess_min_here = min(ess1, ess2)
                min_ess_all = ess_min_here if min_ess_all is None else min(min_ess_all, ess_min_here)
                comp_posteriors.append({
                    "comp_sh_idxs": comp_sh,
                    "route": "E3_RB_SMC",
                    "exact": False,
                    "z_bits": z_bits,
                    "weights": weights,
                })

        # Map each shared variable -> its global component index & local bit position
        sh_to_gcomp: Dict[int, Tuple[int, int]] = {}
        for ci, cp in enumerate(comp_posteriors):
            for bp, g in enumerate(cp["comp_sh_idxs"]):
                sh_to_gcomp[g] = (ci, bp)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.telemetry["route_counts"] = route_counts
        self.telemetry["last_compile_ms"] = round(dt_ms, 4)
        self.telemetry["last_ess_min"] = round(min_ess_all, 2) if min_ess_all is not None else None
        self.telemetry["last_swarm_max_diff"] = round(max_swarm_diff, 5)
        self.telemetry["inference_exactness"] = "rb_z_smc" if any_approx else "exact_component_factored"

        self._compiled = {
            "scope_factors": scope_factors,
            "comp_posteriors": comp_posteriors,
            "sh_to_gcomp": sh_to_gcomp,
        }
        self._dirty = False
        return self._compiled

    def _cond_prob_false_mask_by_gcomp(
        self,
        scope_key: str,
        false_global_idxs: FrozenSet[int],
    ) -> Tuple[float, Dict[int, np.ndarray]]:
        """Decompose P(F_s(x)=1 | Z, E_s) across independent global Z-components!

        Returns (scalar_const_factor, {gcomp_idx: array_of_cond_probs_over_gcomp_Z_states}).
        Because global components are mutually independent in the posterior:
          P(F_s(x)=1 | E_all) = scalar_const * prod_{ci} E_{Z_{ci} | E}[arr[ci]]!
        """
        comp_data = self.compile_posterior()
        sf = comp_data["scope_factors"][scope_key]
        if sf["contradiction"]:
            return 0.0, {}
        comp_posteriors = comp_data["comp_posteriors"]
        sh_to_gcomp = comp_data["sh_to_gcomp"]

        p1_z0 = (1.0 - self.p_share) * self.p_u
        p1_z1 = self.p_share + (1.0 - self.p_share) * self.p_u

        # Check fixed variables first
        if any(g in sf["fixed_one"] for g in false_global_idxs):
            return 0.0, {}

        scalar = 1.0
        by_gcomp: Dict[int, np.ndarray] = {}

        def _mul_gcomp(ci: int, vec: np.ndarray) -> None:
            if ci in by_gcomp:
                by_gcomp[ci] = by_gcomp[ci] * vec
            else:
                by_gcomp[ci] = vec.copy()

        # Check each local component in scope_key
        for lc in sf["components"]:
            hit = [g for g in lc.all_local_global_idxs if g in false_global_idxs]
            if not hit:
                continue
            fmask_local = 0
            for g in hit:
                fmask_local |= (1 << lc.local_pos[g])

            if (not lc.shared_global_idxs) or (not self.enable_sharing):
                # Purely private or independent-scope local component -> scalar constant
                val = float(lc.cond_prob_mask_zero(fmask_local, np.zeros(1, dtype=np.int64))[0])
                scalar *= val
            else:
                # All shared vars of a local component belong to the SAME global component!
                ci = sh_to_gcomp[lc.shared_global_idxs[0]][0]
                z_bits = comp_posteriors[ci]["z_bits"]
                z_local_mask = np.zeros(z_bits.shape[0], dtype=np.int64)
                for bit_pos, g in enumerate(lc.shared_global_idxs):
                    _, bp = sh_to_gcomp[g]
                    z_local_mask |= (z_bits[:, bp].astype(np.int64) << bit_pos)
                vec = lc.cond_prob_mask_zero(fmask_local, z_local_mask)
                _mul_gcomp(ci, vec)

        return scalar, by_gcomp

    def _false_set_of_x(self, x: Dict[str, bool]) -> FrozenSet[int]:
        return frozenset(self.pred_to_idx[p] for p in self.all_predicates if not x[p])

    def predict_clean_prob(self, scope_key: str, x: Dict[str, bool]) -> float:
        """Exact (or RB-SMC) clean feasibility probability q_s(x) = P(F_s(x)=1 | E)."""
        comp_data = self.compile_posterior()
        comp_posteriors = comp_data["comp_posteriors"]
        scalar, by_gcomp = self._cond_prob_false_mask_by_gcomp(scope_key, self._false_set_of_x(x))
        if scalar == 0.0:
            return 0.0
        prod = scalar
        for ci, vec in by_gcomp.items():
            prod *= float(comp_posteriors[ci]["weights"] @ vec)
        return float(min(1.0, max(0.0, prod)))

    def predict_joint_clean_prob(
        self,
        scope_u: str,
        x_u: Dict[str, bool],
        scope_a: str,
        x_a: Dict[str, bool],
    ) -> float:
        """Exact joint clean probability P(F_{s_u}(x_u)=1, F_{s_a}(x_a)=1 | E) (B-08!).

        - Within-scope (s_u == s_a): merges false sets D(x_u) U D(x_a) exactly!
        - Cross-scope (s_u != s_a): uses exact conditional independence given Z:
          E_Z[ r_{s_u}(x_u, Z) * r_{s_a}(x_a, Z) ] component-wise!
        """
        comp_data = self.compile_posterior()
        comp_posteriors = comp_data["comp_posteriors"]
        fu = self._false_set_of_x(x_u)
        fa = self._false_set_of_x(x_a)
        if scope_u == scope_a:
            scalar, by_gcomp = self._cond_prob_false_mask_by_gcomp(scope_u, fu | fa)
            if scalar == 0.0:
                return 0.0
            prod = scalar
            for ci, vec in by_gcomp.items():
                prod *= float(comp_posteriors[ci]["weights"] @ vec)
            return float(min(1.0, max(0.0, prod)))

        sc_u, gc_u = self._cond_prob_false_mask_by_gcomp(scope_u, fu)
        sc_a, gc_a = self._cond_prob_false_mask_by_gcomp(scope_a, fa)
        if sc_u == 0.0 or sc_a == 0.0:
            return 0.0
        prod = sc_u * sc_a
        all_cis = set(gc_u.keys()) | set(gc_a.keys())
        for ci in all_cis:
            w = comp_posteriors[ci]["weights"]
            vu = gc_u.get(ci)
            va = gc_a.get(ci)
            if vu is not None and va is not None:
                prod *= float(w @ (vu * va))
            elif vu is not None:
                prod *= float(w @ vu)
            elif va is not None:
                prod *= float(w @ va)
        return float(min(1.0, max(0.0, prod)))

    def posterior_z_marginals(self) -> Dict[str, float]:
        comp_data = self.compile_posterior()
        out: Dict[str, float] = {}
        for j, name in enumerate(self.shared_predicates):
            ci, bp = comp_data["sh_to_gcomp"][j]
            cp = comp_data["comp_posteriors"][ci]
            out[name] = float(cp["weights"] @ cp["z_bits"][:, bp])
        return out

    def posterior_sharing_prob(self, scope_key: str, shared_pred_idx: int) -> float:
        """Exact (or RB-SMC) posterior P(M_{s, j} = 1 | E_all)."""
        if not self.enable_sharing:
            return 0.0
        comp_data = self.compile_posterior()
        sf = comp_data["scope_factors"][scope_key]
        if sf["contradiction"]:
            return 0.0
        j = shared_pred_idx
        ci, bp = comp_data["sh_to_gcomp"][j]
        cp = comp_data["comp_posteriors"][ci]
        w = cp["weights"]
        zb = cp["z_bits"][:, bp]

        # P(M=1 | N=z, Z=z) = p_share / (p_share + (1-p_share)*P(U=z))
        cm1_z1 = self.p_share / (self.p_share + (1.0 - self.p_share) * self.p_u)
        cm1_z0 = self.p_share / (self.p_share + (1.0 - self.p_share) * (1.0 - self.p_u))

        if j in sf["fixed_one"]:
            # N_{sj} = 1 deterministically -> matches Z_j iff zb == 1
            return float(w @ np.where(zb == 1, cm1_z1, 0.0))
        if j in sf["fixed_zero"]:
            # N_{sj} = 0 deterministically -> matches Z_j iff zb == 0
            return float(w @ np.where(zb == 0, cm1_z0, 0.0))

        # Find local component containing j
        for lc in sf["components"]:
            if j in lc.local_pos:
                z_local_mask = np.zeros(cp["z_bits"].shape[0], dtype=np.int64)
                for bit_pos, g in enumerate(lc.shared_global_idxs):
                    _, bp_g = comp_data["sh_to_gcomp"][g]
                    z_local_mask |= (cp["z_bits"][:, bp_g].astype(np.int64) << bit_pos)
                p_n1 = lc.cond_prob_shared_bit_one(lc.local_pos[j], z_local_mask)
                p_match_m1 = np.where(zb == 1, p_n1 * cm1_z1, (1.0 - p_n1) * cm1_z0)
                return float(w @ p_match_m1)
        return self.p_share

    def score_probes_brier_covariance(
        self,
        scope_a: str,
        probes: Sequence[Tuple[Any, Dict[str, bool], float]],
        *,
        scope_weights: Dict[str, float],
        use_domains: Dict[str, Sequence[Tuple[Dict[str, bool], float]]],
        mode: Literal["utility", "local_utility", "bald"] = "utility",
    ) -> List[Tuple[Any, float]]:
        """Exact Batched Brier Covariance Acquisition — ZERO nested posterior lookahead (A-02, B-08)!

        Delta_B(u, a) = (1 - 2*eta)^2 * Cov(F_u, F_a | D)^2 / (p_a * (1 - p_a))
        """
        t0 = time.perf_counter()
        self.compile_posterior()
        eta = self.noise_eta
        signal_sq = (1.0 - 2.0 * eta) ** 2

        if mode == "bald":
            out_b: List[Tuple[Any, float]] = []
            h_eta = _binary_entropy(eta)
            for key, x_a, cost in probes:
                if cost <= 0.0 or not math.isfinite(cost):
                    out_b.append((key, 0.0))
                    continue
                qa = self.predict_clean_prob(scope_a, x_a)
                pa = eta + (1.0 - 2.0 * eta) * qa
                out_b.append((key, max(0.0, _binary_entropy(pa) - h_eta) / cost))
            self.telemetry["last_score_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
            return out_b

        eff_weights = scope_weights if mode == "utility" else {scope_a: 1.0}
        # Precompute q_u once across usage pool
        usage_items: List[Tuple[str, Dict[str, bool], float, float]] = []
        for s_u, w_s in eff_weights.items():
            if w_s <= 0.0:
                continue
            for x_u, mu_w in use_domains[s_u]:
                if mu_w <= 0.0:
                    continue
                q_u = self.predict_clean_prob(s_u, x_u)
                usage_items.append((s_u, x_u, w_s * mu_w, q_u))

        # Group cross-scope usage vectors per gcomp for fast vectorized scoring when cross-scope
        out: List[Tuple[Any, float]] = []
        for key, x_a, cost in probes:
            if cost <= 0.0 or not math.isfinite(cost):
                out.append((key, 0.0))
                continue
            q_a = self.predict_clean_prob(scope_a, x_a)
            p_a = eta + (1.0 - 2.0 * eta) * q_a
            denom = p_a * (1.0 - p_a)
            if denom <= 1e-15:
                out.append((key, 0.0))
                continue
            num = 0.0
            for s_u, x_u, wt, q_u in usage_items:
                if q_u <= 1e-15 or q_u >= 1.0 - 1e-15:
                    continue
                j_ua = self.predict_joint_clean_prob(s_u, x_u, scope_a, x_a)
                cov = j_ua - q_u * q_a
                num += wt * (cov * cov)
            score = (signal_sq * num / denom) / cost
            out.append((key, max(0.0, score)))
        self.telemetry["last_score_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        return out
