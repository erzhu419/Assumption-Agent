"""V6 Zero-Leakage Track-A (35/17-event) and Executable Track-B (27/15-event)
Benchmark World Generators, Keyed HMAC-SHA256 Stream Provisioning (`V6StreamKeyRing`),
and Rigorously Certified Two-Stage False-Prior Constructor for Hegel Machine U6
(`U6_FROZEN_SPEC_v6`, §§3.1–3.3, §5, Appendix C.1–C.2).

SECURITY BOUNDARY (`G0 #10`):
`V6StreamKeyRing` and all namespace/seed/root helpers live strictly in this evaluator-side
world module and are NEVER imported by any learner engine module.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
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
    TRACK_A_NONCOUPLED_TYPE_IDS,
    TRACK_A_SYM_POOL_TYPE_IDS,
    TRACK_B_EVENTS,
    TRACK_B_GEN_SPECS,
    TRACK_B_IDS,
    U6_CALIB_TIER1_SEEDS,
    U6_TOL,
    U6_V6_NS_CONF_TRACK_A,
    U6_V6_NS_CONF_TRACK_B,
    U6_V6_NS_DEVELOPMENT,
    U6_V6_NS_PUBLIC_FIXTURES,
    U6_V6_SCHEDULES,
    U6_V6_TRACK_A_CONDITIONS,
    U6_V6_TRACK_B_CONDITIONS,
    EventSpec,
    MechanismGenSpec,
    coupled_low_params,
    eval_primitive,
)
from .u6_prior_quarantine import PriorPackage, PriorRelationSpec, PriorTemplateSpec

_PUBLIC_V6_NAMESPACES: Set[str] = {U6_V6_NS_PUBLIC_FIXTURES, U6_V6_NS_DEVELOPMENT}
_CONFIRMATION_V6_NAMESPACES: Set[str] = {U6_V6_NS_CONF_TRACK_A, U6_V6_NS_CONF_TRACK_B}
_ALL_V6_NAMESPACES: Set[str] = _PUBLIC_V6_NAMESPACES | _CONFIRMATION_V6_NAMESPACES


def _validate_ascii_field(val: str) -> str:
    """Validate pure-ASCII message field with zero '|' delimiter collisions (V6 §5)."""
    if not isinstance(val, str) or not val:
        raise ValueError(f"Expected non-empty ASCII field, got {val!r}")
    try:
        val.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Non-ASCII stream field rejected: {val!r}") from exc
    if "|" in val:
        raise ValueError(f"Delimiter '|' prohibited in stream field: {val!r}")
    return val


class V6StreamKeyRing:
    """Evaluator-held HMAC-SHA256 keyed stream derivation for U6 V6 (§5).

    Derives three disjoint 256-bit subkeys ('uid', 'obs', 'sealed') from a 32-byte
    master root M_root(namespace):
    - Confirmation namespaces REQUIRE a caller-supplied 32-byte OS CSPRNG master secret;
      deterministic public masters are strictly rejected for confirmation namespaces!
    - Produces 128-bit unsigned RNG seeds and 64-bit hex row_uids.
    - Publishes ONLY `root_commitment_sha256` (never the master secret or raw subkeys).
    """

    def __init__(self, namespace: str, master_root: bytes) -> None:
        ns = _validate_ascii_field(namespace)
        if ns not in _ALL_V6_NAMESPACES:
            raise ValueError(f"Unknown V6 namespace: {ns!r}")
        if not isinstance(master_root, (bytes, bytearray)) or len(master_root) != 32:
            raise ValueError("master_root must be exactly 32 bytes")
        self.namespace: str = ns
        root_bytes = bytes(master_root)
        if ns in _CONFIRMATION_V6_NAMESPACES:
            if len(set(root_bytes)) <= 1:
                raise ValueError("Trivial constant master_root rejected for confirmation namespace!")
            for known_ns in _ALL_V6_NAMESPACES:
                det_root = hashlib.sha256(f"hegel_u6_v6_public_master|{known_ns}".encode("ascii")).digest()
                if hmac.compare_digest(root_bytes, det_root):
                    raise ValueError(
                        f"Deterministic public master root (for {known_ns!r}) FORBIDDEN for confirmation namespace {ns!r}!"
                    )
        self._subkeys: Dict[str, bytes] = {}
        for kd in ("uid", "obs", "sealed"):
            msg = f"hegel_u6_v6_subkey|{ns}|{kd}".encode("ascii")
            self._subkeys[kd] = hmac.new(root_bytes, msg, hashlib.sha256).digest()
        commit_in = (
            b"hegel_u6_v6_root_commit|"
            + self._subkeys["uid"]
            + self._subkeys["obs"]
            + self._subkeys["sealed"]
        )
        self.root_commitment_sha256: str = hashlib.sha256(commit_in).hexdigest()
        # Namespace-independent one-way master key fingerprint so sharing a single 32-byte
        # master across confirmation namespaces is cryptographically detectable without leaking the key!
        self.master_key_id_sha256: str = hashlib.sha256(
            b"hegel_u6_v6_master_key_id|" + root_bytes
        ).hexdigest()

    @classmethod
    def for_public_namespace(cls, namespace: str) -> "V6StreamKeyRing":
        """Deterministic public 32-byte master root for public fixtures & dev ONLY."""
        ns = _validate_ascii_field(namespace)
        if ns not in _PUBLIC_V6_NAMESPACES:
            raise ValueError(
                f"Public deterministic master root FORBIDDEN for namespace {ns!r}; "
                "confirmation suites require an external 32-byte OS CSPRNG secret!"
            )
        master = hashlib.sha256(f"hegel_u6_v6_public_master|{ns}".encode("ascii")).digest()
        return cls(ns, master)

    @classmethod
    def from_master_root(cls, namespace: str, master_root: bytes) -> "V6StreamKeyRing":
        ns = _validate_ascii_field(namespace)
        if not isinstance(master_root, (bytes, bytearray)) or len(master_root) != 32:
            raise ValueError("master_root must be exactly 32 bytes")
        root_bytes = bytes(master_root)
        if ns in _CONFIRMATION_V6_NAMESPACES:
            # Reject all known deterministic public derivations and trivial low-entropy constants!
            if len(set(root_bytes)) <= 1:
                raise ValueError("Trivial constant master_root rejected for confirmation namespace!")
            for known_ns in _ALL_V6_NAMESPACES:
                det_root = hashlib.sha256(f"hegel_u6_v6_public_master|{known_ns}".encode("ascii")).digest()
                if hmac.compare_digest(root_bytes, det_root):
                    raise ValueError(
                        f"Deterministic public master root (for {known_ns!r}) FORBIDDEN for confirmation namespace {ns!r}!"
                    )
        return cls(ns, root_bytes)

    @classmethod
    def generate_confirmation_ring(cls, namespace: str) -> Tuple["V6StreamKeyRing", bytes]:
        """Provision fresh 32-byte OS CSPRNG master root for authorized confirmation freeze."""
        ns = _validate_ascii_field(namespace)
        if ns not in _CONFIRMATION_V6_NAMESPACES:
            raise ValueError(f"Expected confirmation namespace, got {ns!r}")
        secret = os.urandom(32)
        return cls(ns, secret), secret

    def derive_seed_128(
        self,
        key_domain: str,
        track: str,
        lineage_idx: int,
        purpose: str,
        fields: Sequence[str],
    ) -> int:
        if key_domain not in ("obs", "sealed"):
            raise ValueError(f"RNG seed derivation requires key_domain in ('obs','sealed'), got {key_domain!r}")
        parts = [
            "hegel_u6_v6",
            self.namespace,
            _validate_ascii_field(track),
            f"L{int(lineage_idx):04d}",
            _validate_ascii_field(purpose),
        ] + [_validate_ascii_field(f) for f in fields]
        msg = "|".join(parts).encode("ascii")
        digest = hmac.new(self._subkeys[key_domain], msg, hashlib.sha256).digest()
        return int.from_bytes(digest[:16], "big")

    def derive_passive_row_uid(
        self,
        track: str,
        lineage_idx: int,
        load_tag: str,
        event_idx: int,
        row_idx: int,
    ) -> str:
        msg = (
            f"u6_v6_uid|{_validate_ascii_field(track)}|L{int(lineage_idx):04d}|"
            f"{_validate_ascii_field(load_tag)}|ev{int(event_idx):02d}|r{int(row_idx):02d}"
        ).encode("ascii")
        return hmac.new(self._subkeys["uid"], msg, hashlib.sha256).hexdigest()[:16]

    def derive_query_row_uid(
        self,
        track: str,
        lineage_idx: int,
        load_tag: str,
        domain_query_idx: int,
        event_idx: int,
        row_idx: int,
    ) -> str:
        msg = (
            f"u6_v6_uid|{_validate_ascii_field(track)}|L{int(lineage_idx):04d}|"
            f"{_validate_ascii_field(load_tag)}|q|dq{int(domain_query_idx):02d}|"
            f"ev{int(event_idx):02d}|r{int(row_idx):02d}"
        ).encode("ascii")
        return hmac.new(self._subkeys["uid"], msg, hashlib.sha256).hexdigest()[:16]


@dataclass(frozen=True)
class DomainTruthSpec:
    domain_id: str
    high_type_id: int
    high_roles_perm: Tuple[int, ...]         # permuted public covariate indices for ground-truth f_high
    high_params: Tuple[float, ...]
    high_box: Tuple[Tuple[float, float], ...]
    high_box_str: Tuple[Tuple[str, str], ...]
    unused_box: Tuple[float, float]          # (-1.5, 1.5) Track A; (0.1, 1.5) Track B
    # Limiting low-field specification (populated for H_A domains A1, A_lim, siblings)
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
    # Optional matched 4D sampling box overrides (used by Track-A pool distractors so ALL M
    # pool domains share the exact identical 4D S_{A,low} / S_{A,high} marginal distribution!)
    sample_high_box: Optional[Tuple[Tuple[float, float], ...]] = None
    sample_low_box: Optional[Tuple[Tuple[float, float], ...]] = None
    sample_cov_perm: Optional[Tuple[int, int, int, int]] = None

    def sample_covariates(self, rng: np.random.Generator, n: int, support_regime: str) -> np.ndarray:
        """Sample n covariate rows uniformly inside active box + unused_box, permuted by sample_cov_perm."""
        X_pre = np.empty((n, 4), dtype=np.float64)
        eff_low = self.sample_low_box if self.sample_low_box is not None else self.low_box
        eff_high = self.sample_high_box if self.sample_high_box is not None else self.high_box
        eff_perm = self.sample_cov_perm if self.sample_cov_perm is not None else self.cov_perm
        active_box = eff_low if (support_regime == "low" and eff_low is not None) else eff_high
        for idx, (lo, hi) in enumerate(active_box):
            X_pre[:, idx] = rng.uniform(lo, hi, size=n)
        u_lo, u_hi = self.unused_box
        for idx in range(len(active_box), 4):
            X_pre[:, idx] = rng.uniform(u_lo, u_hi, size=n)
        X_pub = np.empty((n, 4), dtype=np.float64)
        for pre_idx, pub_idx in enumerate(eff_perm):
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
    # V6 metadata (strictly evaluator-side; NEVER passed to learners!)
    namespace: str = ""
    lineage_idx: int = 0
    condition: str = ""
    load_tag: str = ""
    sibling_public_ids: Tuple[str, ...] = ()
    distractor_public_ids: Tuple[str, ...] = ()
    public_to_slot: Dict[str, str] = field(default_factory=dict)
    core_event_ids: Tuple[str, ...] = ()
    key_ring: Optional[V6StreamKeyRing] = None

    def query_oracle(
        self,
        domain_id: str,
        X_query: np.ndarray,
        query_seed_offset: int,
        event_idx: int = 0,
    ) -> Tuple[Tuple[str, Tuple[float, float, float, float], float], ...]:
        """Generate noisy passive-matched active-query observations on domain_id.

        For V6 worlds (`key_ring is not None`): keyed strictly on private rename-invariant
        `slot_id` and per-domain 1-based query counter `domain_query_idx` (`query_seed_offset`),
        with independent `contamination` stream on P4 (V6 §5)!
        """
        dom = self.domains[domain_id]
        y_clean = dom.eval_true_clean(X_query)
        if self.key_ring is not None:
            slot_id = self.public_to_slot.get(domain_id, domain_id)
            dq = int(query_seed_offset)
            q_seed = self.key_ring.derive_seed_128(
                "obs", self.track, self.lineage_idx, "active_query", (self.load_tag, slot_id, f"dq{dq:02d}")
            )
            rng_q = np.random.default_rng(q_seed)
            y_obs = y_clean + rng_q.normal(0.0, 0.2 * U6_TOL, size=len(y_clean))
            if self.regime == "P4":
                c_seed = self.key_ring.derive_seed_128(
                    "obs", self.track, self.lineage_idx, "contamination",
                    (self.load_tag, slot_id, f"dq{dq:02d}", "query"),
                )
                rng_c = np.random.default_rng(c_seed)
                z = rng_c.random(size=len(y_clean)) < 0.12
                signs = rng_c.choice([-1.0, 1.0], size=len(y_clean))
                mags = rng_c.uniform(4.0 * U6_TOL, 8.0 * U6_TOL, size=len(y_clean))
                y_obs = y_obs + np.where(z, signs * mags, 0.0)
            rows = []
            for i in range(len(y_obs)):
                uid = self.key_ring.derive_query_row_uid(
                    self.track, self.lineage_idx, self.load_tag, dq, event_idx, i
                )
                rows.append((uid, tuple(float(v) for v in X_query[i]), float(y_obs[i])))
            return tuple(rows)

        # Legacy V5 fallback
        rng = np.random.default_rng(self.seed + 900001 + query_seed_offset)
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
    """Legacy V5 opaque 64-bit hex row_uid (used only for legacy V5 / Tier-1 fixtures)."""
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

    s2_cert = get_stage2_uniform_cert(target_dom.high_type_id)
    assert s2_cert.certified_pass, f"Table C.2b proof failed for type {target_dom.high_type_id}"
    n_active = len(target_dom.pre_perm_active)
    inactive_pre = target_dom.pre_perm_inactive
    for cand_tid in FALSE_STAGE2_UNIVERSAL_12_TYPES:
        if cand_tid in forbidden_types:
            continue
        if cand_tid < 8:
            roles = (perm[inactive_pre[0]],)
        elif n_active == 2:
            roles = (perm[inactive_pre[0]], perm[inactive_pre[1]])
        else:
            roles = (perm[target_dom.pre_perm_active[0]], perm[inactive_pre[0]])
        return cand_tid, roles, s2_cert

    raise RuntimeError("Pigeonhole violation: no unused Stage-2 universal-guard type available")


def _build_domain_truth(
    domain_id: str,
    spec: MechanismGenSpec,
    params: Tuple[float, ...],
    cov_perm: Tuple[int, int, int, int],
    unused_box: Tuple[float, float],
    *,
    high_roles_override: Optional[Tuple[int, ...]] = None,
    sample_high_box: Optional[Tuple[Tuple[float, float], ...]] = None,
    sample_low_box: Optional[Tuple[Tuple[float, float], ...]] = None,
    sample_cov_perm: Optional[Tuple[int, int, int, int]] = None,
) -> DomainTruthSpec:
    n_act = len(spec.high_box)
    pre_act = tuple(range(n_act))
    pre_inact = tuple(range(n_act, 4))
    high_roles_perm = high_roles_override if high_roles_override is not None else tuple(cov_perm[i] for i in pre_act)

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
        sample_high_box=sample_high_box,
        sample_low_box=sample_low_box,
        sample_cov_perm=sample_cov_perm,
    )


def _condition_meta_track_a(condition: str) -> Tuple[str, str, str]:
    """Return (timing: 'delayed'|'early', load_tag: 'high'|'low', regime: 'P1'..'P4')."""
    if condition not in U6_V6_TRACK_A_CONDITIONS:
        raise ValueError(f"Unknown V6 Track-A condition: {condition!r}")
    prefix, regime = condition.split("_")
    timing = "delayed" if prefix[0] == "D" else "early"
    load_tag = "high" if prefix[1] == "H" else "low"
    return timing, load_tag, regime


def _condition_meta_track_b(condition: str) -> Tuple[str, str, str]:
    """Return (timing: 'delayed'|'early', load_tag: 'high'|'low', regime: 'P1'..'P3')."""
    if condition not in U6_V6_TRACK_B_CONDITIONS:
        raise ValueError(f"Unknown V6 Track-B condition: {condition!r}")
    _, prefix, regime = condition.split("_")
    timing = "delayed" if prefix[0] == "D" else "early"
    load_tag = "high" if prefix[1] == "H" else "low"
    return timing, load_tag, regime


def _build_v6_events(
    key_ring: V6StreamKeyRing,
    track: str,
    lineage_idx: int,
    load_tag: str,
    regime: str,
    event_rows_spec: Sequence[Tuple[EventSpec, str, int]],  # (EventSpec, slot_id, occurrence_idx)
    domains: Dict[str, DomainTruthSpec],
) -> Tuple[EventInstance, ...]:
    """Generate V6 keyed passive observations, isolated P4 contamination, and isolated 64-pt probes (§5)."""
    seen_slot_occ: Set[Tuple[str, int]] = set()
    events: List[EventInstance] = []
    for ev_idx, (espec, slot_id, occ_idx) in enumerate(event_rows_spec):
        if (slot_id, occ_idx) in seen_slot_occ:
            raise RuntimeError(f"Duplicate (slot_id, occurrence_idx)={(slot_id, occ_idx)} in {track}")
        seen_slot_occ.add((slot_id, occ_idx))

        obs_seed = key_ring.derive_seed_128(
            "obs", track, lineage_idx, "passive_obs", (load_tag, slot_id, f"occ{occ_idx:02d}")
        )
        obs_rng = np.random.default_rng(obs_seed)
        dom = domains[espec.target_domain]
        X_batch = dom.sample_covariates(obs_rng, espec.batch_size, espec.support_regime)
        y_clean = dom.eval_true_clean(X_batch)
        noise = obs_rng.normal(0.0, 0.2 * U6_TOL, size=espec.batch_size)
        y_obs = y_clean + noise
        if regime == "P4":
            cont_seed = key_ring.derive_seed_128(
                "obs", track, lineage_idx, "contamination", (load_tag, slot_id, f"occ{occ_idx:02d}", "passive")
            )
            cont_rng = np.random.default_rng(cont_seed)
            z = cont_rng.random(size=espec.batch_size) < 0.12
            signs = cont_rng.choice([-1.0, 1.0], size=espec.batch_size)
            mags = cont_rng.uniform(4.0 * U6_TOL, 8.0 * U6_TOL, size=espec.batch_size)
            y_obs = y_obs + np.where(z, signs * mags, 0.0)

        rows = tuple(
            (
                key_ring.derive_passive_row_uid(track, lineage_idx, load_tag, ev_idx, i),
                tuple(float(v) for v in X_batch[i]),
                float(y_obs[i]),
            )
            for i in range(espec.batch_size)
        )

        probes: List[ProbeBundle] = []
        for p_idx, (p_dom_id, p_supp) in enumerate(espec.probe_domains):
            probe_seed = key_ring.derive_seed_128(
                "sealed", track, lineage_idx, "sealed_probes", (load_tag, f"ev{ev_idx:02d}", f"p{p_idx:02d}")
            )
            probe_rng = np.random.default_rng(probe_seed)
            p_dom = domains[p_dom_id]
            X_p = p_dom.sample_covariates(probe_rng, 64, p_supp)
            y_p = p_dom.eval_true_clean(X_p)
            probes.append(ProbeBundle(domain_id=p_dom_id, support_regime=p_supp, X_probe=X_p, y_clean=y_p))

        events.append(EventInstance(event_idx=ev_idx, spec=espec, rows=rows, probes=tuple(probes)))
    return tuple(events)


def _build_v6_track_a_priors(
    condition: str,
    timing: str,
    regime: str,
    e_init: int,
    e_b0: int,
    e_auf: int,
    domains: Dict[str, DomainTruthSpec],
    sibling_public_ids: Sequence[str],
) -> PriorPackage:
    """Executable Track-A Prior Release Manifest (V6 Table 3.1a)."""
    d_a1 = domains["A1"]
    d_b1 = domains["B1"]
    d_c1 = domains["C1"]
    d_c2 = domains["C2"]
    d_n1 = domains["N1"]
    d_d1 = domains["D1"]
    assert d_a1.low_type_id is not None and d_a1.low_roles_perm is not None

    core_tids = {d_c1.high_type_id, d_c2.high_type_id, d_b1.high_type_id, d_n1.high_type_id, d_d1.high_type_id}

    if timing == "delayed" and regime == "P1":
        # DH_P1 / DL_P1: NO T_A_low, NO T_A_high at t=e_init; mid-stream T_A_high(A1) + rel_a1 at E_auf!
        templates = (
            PriorTemplateSpec("T_C1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_C2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_B1", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_N1", "v1", d_n1.high_type_id, d_n1.high_roles_perm, "N1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_D1", "v1", d_d1.high_type_id, d_d1.high_roles_perm, "D1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_A_high", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 0, None, True, "exact", e_auf),
        )
        relations = (
            PriorRelationSpec("rel_03", "T_B1", "T_N1", "N1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=e_init),
            PriorRelationSpec("rel_04", "T_B1", "T_D1", "D1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=e_init),
            PriorRelationSpec("rel_a1", "T_A_high", "T_A_high", "A1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=e_auf),
        )
        return PriorPackage(package_id=f"track_a_v6_{condition}", templates=templates, relations=relations)

    if timing == "delayed" and regime in ("P2", "P4"):
        # DH_P2 / DH_P4: T_F1/F2 forbid ONLY {C1..D1} + prior false (0-bit dependence on H_A / A_low!)
        forb = set(core_tids)
        f1_tid, f1_roles, f1_cert = _select_certified_false_template(d_n1, forb)
        forb.add(f1_tid)
        f2_tid, f2_roles, f2_cert = _select_certified_false_template(d_d1, forb)
        forb.add(f2_tid)

        templates = (
            PriorTemplateSpec("T_C1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_C2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_B1", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_F1_N1", "v1", f1_tid, f1_roles, "N1", "high", 0, None, False, "false", e_init),
            PriorTemplateSpec("T_F2_D1", "v1", f2_tid, f2_roles, "D1", "high", 0, None, False, "false", e_init),
            PriorTemplateSpec("T_A_high", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 0, None, True, "exact", e_auf),
        )
        relations = (
            PriorRelationSpec(
                "rel_03", "T_B1", "T_F1_N1", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=f1_cert.rmse_lo_float, certified_false_method=f1_cert.method,
                release_event_idx=e_init,
            ),
            PriorRelationSpec(
                "rel_04", "T_B1", "T_F2_D1", "D1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=f2_cert.rmse_lo_float, certified_false_method=f2_cert.method,
                release_event_idx=e_init,
            ),
            PriorRelationSpec(
                "rel_a1", "T_A_high", "T_A_high", "A1", "high", public_min_epoch=0, truth_is_valid=True,
                release_event_idx=e_auf,
            ),
        )
        return PriorPackage(package_id=f"track_a_v6_{condition}", templates=templates, relations=relations)

    if timing == "delayed" and regime == "P3":
        # DH_P3: Construct G_1..G_5 BEFORE G_0 using ONLY core_tids (<= 9 < 13) -> 0-bit H_A leak!
        # Then construct G_0 at t=E_auf forbidding core_tids | {H_A, A_low} | {G_1..G_5} (<= 12 < 13)!
        forb = set(core_tids)
        t0_targets = [("G_1", "B1"), ("G_2", "N1"), ("G_3", "D1"), ("G_4", "C1"), ("G_5", "C2")]
        g_tmpls: List[PriorTemplateSpec] = []
        g_certs: Dict[str, CertResult] = {}
        for g_name, dom_id in t0_targets:
            tid, roles, cert = _select_certified_false_template(domains[dom_id], forb)
            forb.add(tid)
            g_tmpls.append(PriorTemplateSpec(g_name, "v1", tid, roles, dom_id, "high", 0, None, False, "garbage", e_init))
            g_certs[g_name] = cert

        forb_g0 = set(forb) | {d_a1.high_type_id, d_a1.low_type_id}
        g0_tid, g0_roles, g0_cert = _select_certified_false_template(d_a1, forb_g0)
        g_tmpls.append(PriorTemplateSpec("G_0", "v1", g0_tid, g0_roles, "A1", "high", 0, None, False, "garbage", e_auf))
        g_certs["G_0"] = g0_cert

        relations = (
            PriorRelationSpec(
                "rel_g2", "G_5", "G_1", "B1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=g_certs["G_1"].rmse_lo_float, certified_false_method=g_certs["G_1"].method,
                release_event_idx=e_init,
            ),
            PriorRelationSpec(
                "rel_g3", "G_4", "G_2", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=g_certs["G_2"].rmse_lo_float, certified_false_method=g_certs["G_2"].method,
                release_event_idx=e_init,
            ),
            PriorRelationSpec(
                "rel_g4", "G_5", "G_3", "D1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=g_certs["G_3"].rmse_lo_float, certified_false_method=g_certs["G_3"].method,
                release_event_idx=e_init,
            ),
            PriorRelationSpec(
                "rel_g1", "G_4", "G_0", "A1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=g_certs["G_0"].rmse_lo_float, certified_false_method=g_certs["G_0"].method,
                release_event_idx=e_auf,
            ),
        )
        return PriorPackage(package_id=f"track_a_v6_{condition}", templates=tuple(g_tmpls), relations=relations)

    if timing == "early" and regime == "P1":
        # EL_P1 / EH_P1: Within-V6 Early-Oracle controls gated by release_event_idx = E_B0 (NEVER epoch==1!)
        tmpls_list: List[PriorTemplateSpec] = [
            PriorTemplateSpec("T_A_low", "v1", d_a1.low_type_id, d_a1.low_roles_perm, "A1", "low", 0, 0, True, "limiting_scope", e_init),
            PriorTemplateSpec("T_C1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_C2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_B1", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_N1", "v1", d_n1.high_type_id, d_n1.high_roles_perm, "N1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_D1", "v1", d_d1.high_type_id, d_d1.high_roles_perm, "D1", "high", 0, None, True, "exact", e_init),
            PriorTemplateSpec("T_A_high_A1", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 0, None, True, "exact", e_b0),
        ]
        rels_list: List[PriorRelationSpec] = [
            PriorRelationSpec("rel_03", "T_B1", "T_N1", "N1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=e_init),
            PriorRelationSpec("rel_04", "T_B1", "T_D1", "D1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=e_init),
            PriorRelationSpec("rel_a1", "T_A_low", "T_A_high_A1", "A1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=e_b0),
        ]
        for k_idx, sib_pub in enumerate(sibling_public_ids, start=1):
            t_name = f"T_A_high_S{k_idx}"
            tmpls_list.append(
                PriorTemplateSpec(t_name, "v1", d_a1.high_type_id, d_a1.high_roles_perm, sib_pub, "high", 0, None, True, "exact", e_b0)
            )
            rels_list.append(
                PriorRelationSpec(f"rel_sib_{k_idx}", "T_A_high_A1", t_name, sib_pub, "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=e_b0)
            )
        return PriorPackage(package_id=f"track_a_v6_{condition}", templates=tuple(tmpls_list), relations=tuple(rels_list))

    raise ValueError(f"Unsupported Track-A condition={condition!r} ({timing}, {regime})")


def build_v6_track_a_lineage(
    namespace: str,
    lineage_idx: int,
    condition: str,
    key_ring: Optional[V6StreamKeyRing] = None,
    *,
    ha_type_override: Optional[int] = None,
    core_types_override: Optional[Tuple[int, int, int, int, int]] = None,
) -> LineageWorld:
    """Build one complete V6 Track-A lineage world (35 events High Load / 17 events Low Load).

    ZERO truth resampling; statistically independent C_noncoupled core roles vs C_coupled H_A;
    0.000-bit pre-E_auf prior-payload invariance; exact identical 4D covariate distributions
    across all M pool domains (V6 §§3.1–3.2, §5).
    """
    ring = key_ring if key_ring is not None else V6StreamKeyRing.for_public_namespace(namespace)
    if ring.namespace != namespace:
        raise ValueError(f"KeyRing namespace {ring.namespace!r} != {namespace!r}")
    timing, load_tag, regime = _condition_meta_track_a(condition)
    track = "track_a"

    # 1. truth/perm (sealed)
    perm_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/perm", ("perm",))
    cov_perm = tuple(int(v) for v in np.random.default_rng(perm_seed).permutation(4))

    # 2. truth/core_roles (sealed; strictly independent of H_A!)
    core_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/core_roles", ("core_roles",))
    rng_core = np.random.default_rng(core_seed)
    if core_types_override is not None:
        drawn_core = [int(v) for v in core_types_override]
    else:
        drawn_core = [int(v) for v in rng_core.choice(TRACK_A_NONCOUPLED_TYPE_IDS, size=5, replace=False)]
    core_role_tids = {
        "C1": drawn_core[0],
        "C2": drawn_core[1],
        "B1": drawn_core[2],
        "N1": drawn_core[3],
        "D1": drawn_core[4],
    }
    core_params = {k: _sample_mech_params(rng_core, TRACK_A_GEN_SPECS[tid]) for k, tid in core_role_tids.items()}

    # 3. truth/ha_family (sealed; independent of core_roles!)
    ha_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/ha_family", ("ha_family",))
    rng_ha = np.random.default_rng(ha_seed)
    ha_tid = int(ha_type_override) if ha_type_override is not None else int(rng_ha.choice(TRACK_A_COUPLED_TYPE_IDS))
    ha_spec = TRACK_A_GEN_SPECS[ha_tid]
    a1_params = _sample_mech_params(rng_ha, ha_spec)
    unused_box = (-1.5, 1.5)

    domains: Dict[str, DomainTruthSpec] = {}
    public_to_slot: Dict[str, str] = {}
    for dom_id in ("A1", "A_post", "A_lim"):
        domains[dom_id] = _build_domain_truth(dom_id, ha_spec, a1_params, cov_perm, unused_box)
        public_to_slot[dom_id] = dom_id
    for dom_id in ("C1", "C2", "B1", "N1", "D1"):
        tid = core_role_tids[dom_id]
        domains[dom_id] = _build_domain_truth(dom_id, TRACK_A_GEN_SPECS[tid], core_params[dom_id], cov_perm, unused_box)
        public_to_slot[dom_id] = dom_id

    # 4. truth/pool (sealed): K_sib siblings + K_dist distractors with matched 4D S_{A,low}/S_{A,high}!
    sched = U6_V6_SCHEDULES[f"track_a_{load_tag}"]
    k_sib = int(sched["k_sib"])  # type: ignore[arg-type]
    k_dist = int(sched["k_dist"])  # type: ignore[arg-type]
    m_pool = k_sib + k_dist
    pool_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/pool", ("pool", load_tag))
    rng_pool = np.random.default_rng(pool_seed)

    sib_slots = [f"S{k}" for k in range(1, k_sib + 1)]
    dist_slots = [f"U{j}" for j in range(1, k_dist + 1)]
    all_slots = sib_slots + dist_slots
    opaque_perm = [f"P{int(idx):02d}" for idx in rng_pool.permutation(m_pool)]
    slot_to_pub = {slot: pub for slot, pub in zip(all_slots, opaque_perm)}
    for slot, pub in slot_to_pub.items():
        public_to_slot[pub] = slot

    # Sample sibling specimen params (same H_A and cov_perm, independent params!)
    for s_slot in sib_slots:
        pub = slot_to_pub[s_slot]
        s_params = _sample_mech_params(rng_pool, ha_spec)
        domains[pub] = _build_domain_truth(pub, ha_spec, s_params, cov_perm, unused_box)

    # Sample distractors uniformly without replacement from C_sym \ {H_A}
    dist_pool = [t for t in TRACK_A_SYM_POOL_TYPE_IDS if t != ha_tid]
    dist_tids = [int(v) for v in rng_pool.choice(dist_pool, size=k_dist, replace=False)]
    for u_slot, u_tid in zip(dist_slots, dist_tids):
        pub = slot_to_pub[u_slot]
        u_spec = TRACK_A_GEN_SPECS[u_tid]
        u_params = _sample_mech_params(rng_pool, u_spec)
        n_act_u = len(u_spec.high_box)
        pre_u_roles = tuple(int(v) for v in rng_pool.choice(4, size=n_act_u, replace=False))
        u_roles_perm = tuple(cov_perm[r] for r in pre_u_roles)
        # Exact identical 4D covariate distribution as S_1..S_{K_sib}: H_A's low_box / high_box & cov_perm!
        domains[pub] = _build_domain_truth(
            pub,
            u_spec,
            u_params,
            cov_perm,
            unused_box,
            high_roles_override=u_roles_perm,
            sample_high_box=ha_spec.high_box,
            sample_low_box=ha_spec.low_box,
            sample_cov_perm=cov_perm,
        )

    phase_a_slots = [all_slots[int(i)] for i in rng_pool.permutation(m_pool)]
    phase_b_slots = [all_slots[int(i)] for i in rng_pool.permutation(m_pool)]
    sibling_public_ids = tuple(slot_to_pub[s] for s in sib_slots)
    distractor_public_ids = tuple(slot_to_pub[u] for u in dist_slots)

    # 5. Construct exact 13 + 2M event schedule (V6 §3.2) strictly from U6_V6_SCHEDULES (single source of truth!)
    rel_cfg = sched["prior_release_events"]  # type: ignore[assignment]
    e_init = int(rel_cfg["initial"])  # type: ignore[index]
    e_b0 = int(rel_cfg["phase_b_early_oracle"])  # type: ignore[index]
    e_auf = int(rel_cfg["aufhebung_delayed"])  # type: ignore[index]
    phase_a_bs = int(sched["pool_phase_a_batch"])  # type: ignore[arg-type]
    phase_b_bs = int(sched["pool_phase_b_batch"])  # type: ignore[arg-type]
    core_defs = list(sched["core_events"])  # type: ignore[arg-type]
    special_probes_a: Dict[str, Sequence[Tuple[str, str]]] = sched["special_event_probes"]  # type: ignore[assignment]

    def _expand_probes(spec_list: Sequence[Tuple[str, str]]) -> Tuple[Tuple[str, str], ...]:
        out_p: List[Tuple[str, str]] = []
        for dom_tok, supp_tok in spec_list:
            if dom_tok == "__SIBLINGS__":
                for sib in sibling_public_ids:
                    out_p.append((sib, str(supp_tok)))
            else:
                out_p.append((str(dom_tok), str(supp_tok)))
        return tuple(out_p)

    def _mk_core_a(row_def: Tuple[object, ...]) -> Tuple[EventSpec, str, int]:
        ev_id, dom, supp, bsize, allow_q, tag, occ = row_def
        ev_id_s = str(ev_id)
        if ev_id_s in special_probes_a:
            probes = _expand_probes(special_probes_a[ev_id_s])
        else:
            probes = ((str(dom), str(supp)),)
        return (EventSpec(ev_id_s, str(dom), str(supp), int(bsize), bool(allow_q), probes, str(tag)), str(dom), int(occ))

    ev_rows_spec: List[Tuple[EventSpec, str, int]] = [_mk_core_a(core_defs[0]), _mk_core_a(core_defs[1])]
    for k_i, slot in enumerate(phase_a_slots):
        pub = slot_to_pub[slot]
        ev_rows_spec.append(
            (EventSpec(f"E03A_pool_{k_i:02d}", pub, "low", phase_a_bs, False, ((pub, "low"),), "pool_phase_a"), slot, 0)
        )
    for k_i, slot in enumerate(phase_b_slots):
        pub = slot_to_pub[slot]
        ev_rows_spec.append(
            (EventSpec(f"E03B_pool_{k_i:02d}", pub, "high", phase_b_bs, False, ((pub, "high"),), "pool_phase_b"), slot, 1)
        )
    for c_def in core_defs[2:]:
        ev_rows_spec.append(_mk_core_a(c_def))
    core_event_ids = tuple(
        es.event_id for es, _, _ in ev_rows_spec if es.subset_tag not in ("pool_phase_a", "pool_phase_b")
    )
    assert len(core_event_ids) == len(core_defs)
    assert len(ev_rows_spec) == len(core_defs) + 2 * m_pool

    events = _build_v6_events(ring, track, lineage_idx, load_tag, regime, ev_rows_spec, domains)
    priors = _build_v6_track_a_priors(condition, timing, regime, e_init, e_b0, e_auf, domains, sibling_public_ids)
    digest = hashlib.sha256(
        f"track_a_v6|{namespace}|{ring.root_commitment_sha256}|L{lineage_idx:04d}|{condition}|{cov_perm}|{ha_tid}|{sorted(core_role_tids.items())}".encode("utf-8")
    ).hexdigest()

    return LineageWorld(
        track=track,
        seed=int(perm_seed & ((1 << 63) - 1)),
        regime=regime,
        cov_perm=cov_perm,
        domains=domains,
        events=events,
        prior_package=priors,
        world_digest=digest,
        namespace=namespace,
        lineage_idx=lineage_idx,
        condition=condition,
        load_tag=load_tag,
        sibling_public_ids=sibling_public_ids,
        distractor_public_ids=distractor_public_ids,
        public_to_slot=public_to_slot,
        core_event_ids=core_event_ids,
        key_ring=ring,
    )


def _build_v6_track_b_priors(
    condition: str,
    timing: str,
    regime: str,
    tb_init: int,
    tb_b0: int,
    tb_auf: int,
    domains: Dict[str, DomainTruthSpec],
    sibling_public_ids: Sequence[str],
) -> PriorPackage:
    """Executable Track-B Prior Release Manifest (V6 §3.3)."""
    d_a1 = domains["A1"]
    d_b1 = domains["B1"]
    d_c1 = domains["C1"]
    d_c2 = domains["C2"]
    d_n1 = domains["N1"]
    assert d_a1.low_type_id is not None and d_a1.low_roles_perm is not None
    core_tids = {d_b1.high_type_id, d_c1.high_type_id, d_c2.high_type_id, d_n1.high_type_id}

    if timing == "delayed" and regime == "P1":
        templates = (
            PriorTemplateSpec("T_HB", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HC1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HC2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HN", "v1", d_n1.high_type_id, d_n1.high_roles_perm, "N1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HA", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 0, None, True, "exact", tb_auf),
        )
        relations = (
            PriorRelationSpec("rel_tb3", "T_HB", "T_HN", "N1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=tb_init),
            PriorRelationSpec("rel_tb1", "T_HA", "T_HA", "A1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=tb_auf),
        )
        return PriorPackage(package_id=f"track_b_v6_{condition}", templates=templates, relations=relations)

    if timing == "delayed" and regime == "P2":
        # V6 §3.3: T_F1_N1 forbids strictly {H_B, H_C1, H_C2, H_N} (independent of H_A and A_low!)
        forb = set(core_tids)
        f1_tid, f1_roles, f1_cert = _select_certified_false_template(d_n1, forb)
        templates = (
            PriorTemplateSpec("T_HB", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HC1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HC2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_F1_N1", "v1", f1_tid, f1_roles, "N1", "high", 0, None, False, "false", tb_init),
            PriorTemplateSpec("T_HA", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 0, None, True, "exact", tb_auf),
        )
        relations = (
            PriorRelationSpec(
                "rel_tb3", "T_HB", "T_F1_N1", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=f1_cert.rmse_lo_float, certified_false_method=f1_cert.method,
                release_event_idx=tb_init,
            ),
            PriorRelationSpec("rel_tb1", "T_HA", "T_HA", "A1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=tb_auf),
        )
        return PriorPackage(package_id=f"track_b_v6_{condition}", templates=templates, relations=relations)

    if timing == "delayed" and regime == "P3":
        # V6 §3.3: G_1(B1), G_2(N1), G_3(C1), G_4(C2) at t=tb_init (ZERO A2 alias!), then G_0(A1) at TB_auf!
        forb = set(core_tids)
        t0_targets = [("G_1", "B1"), ("G_2", "N1"), ("G_3", "C1"), ("G_4", "C2")]
        g_tmpls: List[PriorTemplateSpec] = []
        g_certs: Dict[str, CertResult] = {}
        for g_name, dom_id in t0_targets:
            tid, roles, cert = _select_certified_false_template(domains[dom_id], forb)
            forb.add(tid)
            g_tmpls.append(PriorTemplateSpec(g_name, "v1", tid, roles, dom_id, "high", 0, None, False, "garbage", tb_init))
            g_certs[g_name] = cert

        forb_g0 = set(forb) | {d_a1.high_type_id, d_a1.low_type_id}
        g0_tid, g0_roles, g0_cert = _select_certified_false_template(d_a1, forb_g0)
        g_tmpls.append(PriorTemplateSpec("G_0", "v1", g0_tid, g0_roles, "A1", "high", 0, None, False, "garbage", tb_auf))
        g_certs["G_0"] = g0_cert

        relations = (
            PriorRelationSpec(
                "rel_tbg2", "G_4", "G_1", "B1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=g_certs["G_1"].rmse_lo_float, certified_false_method=g_certs["G_1"].method,
                release_event_idx=tb_init,
            ),
            PriorRelationSpec(
                "rel_tbg3", "G_3", "G_2", "N1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=g_certs["G_2"].rmse_lo_float, certified_false_method=g_certs["G_2"].method,
                release_event_idx=tb_init,
            ),
            PriorRelationSpec(
                "rel_tbg1", "G_3", "G_0", "A1", "high", public_min_epoch=0, truth_is_valid=False,
                certified_false_rmse_lo=g_certs["G_0"].rmse_lo_float, certified_false_method=g_certs["G_0"].method,
                release_event_idx=tb_auf,
            ),
        )
        return PriorPackage(package_id=f"track_b_v6_{condition}", templates=tuple(g_tmpls), relations=relations)

    if timing == "early" and regime == "P1":
        sib1_pub = sibling_public_ids[0]
        templates = (
            PriorTemplateSpec("T_A_low", "v1", d_a1.low_type_id, d_a1.low_roles_perm, "A1", "low", 0, 0, True, "limiting_scope", tb_init),
            PriorTemplateSpec("T_HB", "v1", d_b1.high_type_id, d_b1.high_roles_perm, "B1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HC1", "v1", d_c1.high_type_id, d_c1.high_roles_perm, "C1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HC2", "v1", d_c2.high_type_id, d_c2.high_roles_perm, "C2", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HN", "v1", d_n1.high_type_id, d_n1.high_roles_perm, "N1", "high", 0, None, True, "exact", tb_init),
            PriorTemplateSpec("T_HA_A1", "v1", d_a1.high_type_id, d_a1.high_roles_perm, "A1", "high", 0, None, True, "exact", tb_b0),
            PriorTemplateSpec("T_HA_S1", "v1", d_a1.high_type_id, d_a1.high_roles_perm, sib1_pub, "high", 0, None, True, "exact", tb_b0),
        )
        relations = (
            PriorRelationSpec("rel_tb3", "T_HB", "T_HN", "N1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=tb_init),
            PriorRelationSpec("rel_tb1", "T_A_low", "T_HA_A1", "A1", "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=tb_b0),
            PriorRelationSpec("rel_tbs1", "T_HA_A1", "T_HA_S1", sib1_pub, "high", public_min_epoch=0, truth_is_valid=True, release_event_idx=tb_b0),
        )
        return PriorPackage(package_id=f"track_b_v6_{condition}", templates=templates, relations=relations)

    raise ValueError(f"Unsupported Track-B condition={condition!r}")


def build_v6_track_b_lineage(
    namespace: str,
    lineage_idx: int,
    condition: str,
    key_ring: Optional[V6StreamKeyRing] = None,
) -> LineageWorld:
    """Build one complete V6 Track-B textbook physics correspondence lineage world
    (27 events High Load `TB_DH_P1..P3`; 15 events Low Load `TB_EL_P1`, V6 §3.3)."""
    ring = key_ring if key_ring is not None else V6StreamKeyRing.for_public_namespace(namespace)
    if ring.namespace != namespace:
        raise ValueError(f"KeyRing namespace {ring.namespace!r} != {namespace!r}")
    timing, load_tag, regime = _condition_meta_track_b(condition)
    track = "track_b"

    # 1. truth/perm (sealed)
    perm_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/perm", ("perm",))
    cov_perm = tuple(int(v) for v in np.random.default_rng(perm_seed).permutation(4))

    # 2. truth/ha_family (sealed): sample H_A from TB1..TB6 & A1 params
    ha_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/ha_family", ("ha_family",))
    rng_ha = np.random.default_rng(ha_seed)
    ha_tb_id = str(TRACK_B_IDS[int(rng_ha.integers(0, len(TRACK_B_IDS)))])
    ha_spec = TRACK_B_GEN_SPECS[ha_tb_id]
    a1_params = _sample_mech_params(rng_ha, ha_spec)

    # 3. truth/core_roles (sealed): permute remaining 5 TB laws (L1..L5)
    core_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/core_roles", ("core_roles",))
    rng_core = np.random.default_rng(core_seed)
    rem_tbs = [tb for tb in TRACK_B_IDS if tb != ha_tb_id]
    perm_rem = [rem_tbs[int(i)] for i in rng_core.permutation(len(rem_tbs))]
    l_laws = {f"L{k}": perm_rem[k - 1] for k in range(1, 6)}
    core_role_tbs = {"B1": l_laws["L1"], "C1": l_laws["L2"], "C2": l_laws["L3"], "N1": l_laws["L4"]}
    core_params = {k: _sample_mech_params(rng_core, TRACK_B_GEN_SPECS[tb]) for k, tb in core_role_tbs.items()}
    unused_box = (0.1, 1.5)

    domains: Dict[str, DomainTruthSpec] = {}
    public_to_slot: Dict[str, str] = {}
    # TB07 A_post & TB11 A_lim use EXACT A1 params & A1 roles (Table 3.3a!)
    for dom_id in ("A1", "A_post", "A_lim"):
        domains[dom_id] = _build_domain_truth(dom_id, ha_spec, a1_params, cov_perm, unused_box)
        public_to_slot[dom_id] = dom_id
    for dom_id in ("B1", "C1", "C2", "N1"):
        spec = TRACK_B_GEN_SPECS[core_role_tbs[dom_id]]
        domains[dom_id] = _build_domain_truth(dom_id, spec, core_params[dom_id], cov_perm, unused_box)
        public_to_slot[dom_id] = dom_id

    # 4. truth/pool (sealed): High Load (3 sib + 5 dist = 8); Low Load (1 sib + 1 decoy L5 = 2)
    sched_b = U6_V6_SCHEDULES[f"track_b_{load_tag}"]
    k_sib = int(sched_b["k_sib"])  # type: ignore[arg-type]
    k_dist = int(sched_b["k_dist"])  # type: ignore[arg-type]
    m_pool = k_sib + k_dist
    pool_seed = ring.derive_seed_128("sealed", track, lineage_idx, "truth/pool", ("pool", load_tag))
    rng_pool = np.random.default_rng(pool_seed)

    sib_slots = [f"S{k}" for k in range(1, k_sib + 1)]
    dist_slots = [f"U{j}" for j in range(1, k_dist + 1)]
    all_slots = sib_slots + dist_slots
    opaque_perm = [f"P{int(idx):02d}" for idx in rng_pool.permutation(m_pool)]
    slot_to_pub = {slot: pub for slot, pub in zip(all_slots, opaque_perm)}
    for slot, pub in slot_to_pub.items():
        public_to_slot[pub] = slot

    for s_slot in sib_slots:
        pub = slot_to_pub[s_slot]
        s_params = _sample_mech_params(rng_pool, ha_spec)
        domains[pub] = _build_domain_truth(pub, ha_spec, s_params, cov_perm, unused_box)

    dist_tb_ids = [l_laws[f"L{j}"] for j in range(1, 6)] if load_tag == "high" else [l_laws["L5"]]
    for u_slot, u_tb in zip(dist_slots, dist_tb_ids):
        pub = slot_to_pub[u_slot]
        u_spec = TRACK_B_GEN_SPECS[u_tb]
        u_params = _sample_mech_params(rng_pool, u_spec)
        # Random active covariates mapped through lineage cov_perm, sampling U_j's OWN textbook low_box/high_box!
        u_perm_pre = tuple(int(v) for v in rng_pool.permutation(4))
        u_cov_perm = tuple(cov_perm[r] for r in u_perm_pre)
        domains[pub] = _build_domain_truth(pub, u_spec, u_params, u_cov_perm, unused_box)

    phase_a_slots = [all_slots[int(i)] for i in rng_pool.permutation(m_pool)]
    phase_b_slots = [all_slots[int(i)] for i in rng_pool.permutation(m_pool)]
    sibling_public_ids = tuple(slot_to_pub[s] for s in sib_slots)
    distractor_public_ids = tuple(slot_to_pub[u] for u in dist_slots)

    # 5. Construct exact Table 3.3a event schedule strictly from U6_V6_SCHEDULES (single source of truth!)
    rel_cfg_b = sched_b["prior_release_events"]  # type: ignore[assignment]
    tb_init = int(rel_cfg_b["initial"])  # type: ignore[index]
    tb_b0 = int(rel_cfg_b["phase_b_early_oracle"])  # type: ignore[index]
    tb_auf = int(rel_cfg_b["aufhebung_delayed"])  # type: ignore[index]
    phase_a_bs_b = int(sched_b["pool_phase_a_batch"])  # type: ignore[arg-type]
    phase_b_bs_b = int(sched_b["pool_phase_b_batch"])  # type: ignore[arg-type]
    core_defs_b = list(sched_b["core_events"])  # type: ignore[arg-type]
    special_probes_b: Dict[str, Sequence[Tuple[str, str]]] = sched_b["special_event_probes"]  # type: ignore[assignment]

    def _expand_probes_b(spec_list: Sequence[Tuple[str, str]]) -> Tuple[Tuple[str, str], ...]:
        out_p: List[Tuple[str, str]] = []
        for dom_tok, supp_tok in spec_list:
            if dom_tok == "__SIBLINGS__":
                for sib in sibling_public_ids:
                    out_p.append((sib, str(supp_tok)))
            else:
                out_p.append((str(dom_tok), str(supp_tok)))
        return tuple(out_p)

    def _mk_core_b(row_def: Tuple[object, ...]) -> Tuple[EventSpec, str, int]:
        ev_id, dom, supp, bsize, allow_q, tag, occ = row_def
        ev_id_s = str(ev_id)
        if ev_id_s in special_probes_b:
            probes = _expand_probes_b(special_probes_b[ev_id_s])
        else:
            probes = ((str(dom), str(supp)),)
        return (EventSpec(ev_id_s, str(dom), str(supp), int(bsize), bool(allow_q), probes, str(tag)), str(dom), int(occ))

    ev_rows_spec: List[Tuple[EventSpec, str, int]] = [_mk_core_b(core_defs_b[0]), _mk_core_b(core_defs_b[1])]
    for k_i, slot in enumerate(phase_a_slots):
        pub = slot_to_pub[slot]
        ev_rows_spec.append(
            (EventSpec(f"TB03A_pool_{k_i:02d}", pub, "low", phase_a_bs_b, False, ((pub, "low"),), "pool_phase_a"), slot, 0)
        )
    for k_i, slot in enumerate(phase_b_slots):
        pub = slot_to_pub[slot]
        ev_rows_spec.append(
            (EventSpec(f"TB03B_pool_{k_i:02d}", pub, "high", phase_b_bs_b, False, ((pub, "high"),), "pool_phase_b"), slot, 1)
        )
    for c_def in core_defs_b[2:]:
        ev_rows_spec.append(_mk_core_b(c_def))
    core_event_ids = tuple(
        es.event_id for es, _, _ in ev_rows_spec if es.subset_tag not in ("pool_phase_a", "pool_phase_b")
    )
    assert len(core_event_ids) == len(core_defs_b)
    assert len(ev_rows_spec) == len(core_defs_b) + 2 * m_pool

    events = _build_v6_events(ring, track, lineage_idx, load_tag, regime, ev_rows_spec, domains)
    priors = _build_v6_track_b_priors(condition, timing, regime, tb_init, tb_b0, tb_auf, domains, sibling_public_ids)
    digest = hashlib.sha256(
        f"track_b_v6|{namespace}|{ring.root_commitment_sha256}|L{lineage_idx:04d}|{condition}|{cov_perm}|{ha_tb_id}|{sorted(core_role_tbs.items())}".encode("utf-8")
    ).hexdigest()

    return LineageWorld(
        track=track,
        seed=int(perm_seed & ((1 << 63) - 1)),
        regime=regime,
        cov_perm=cov_perm,
        domains=domains,
        events=events,
        prior_package=priors,
        world_digest=digest,
        namespace=namespace,
        lineage_idx=lineage_idx,
        condition=condition,
        load_tag=load_tag,
        sibling_public_ids=sibling_public_ids,
        distractor_public_ids=distractor_public_ids,
        public_to_slot=public_to_slot,
        core_event_ids=core_event_ids,
        key_ring=ring,
    )


# === Legacy V5 Constructors (retained strictly for backwards-compatibility G0 regression checks) ===
def _build_events(
    seed: int,
    regime: str,
    event_specs: Sequence[EventSpec],
    domains: Dict[str, DomainTruthSpec],
) -> Tuple[EventInstance, ...]:
    events: List[EventInstance] = []
    for ev_idx, espec in enumerate(event_specs):
        obs_rng = np.random.default_rng(seed + 10007 * (ev_idx + 1))
        dom = domains[espec.target_domain]
        X_batch = dom.sample_covariates(obs_rng, espec.batch_size, espec.support_regime)
        y_clean = dom.eval_true_clean(X_batch)
        noise = obs_rng.normal(0.0, 0.2 * U6_TOL, size=espec.batch_size)
        y_obs = y_clean + noise
        if regime == "P4":
            z = obs_rng.random(size=espec.batch_size) < 0.12
            signs = obs_rng.choice([-1.0, 1.0], size=espec.batch_size)
            mags = obs_rng.uniform(4.0 * U6_TOL, 8.0 * U6_TOL, size=espec.batch_size)
            y_obs = y_obs + np.where(z, signs * mags, 0.0)
        rows = tuple(
            (_make_row_uid(seed, ev_idx, i), tuple(float(v) for v in X_batch[i]), float(y_obs[i]))
            for i in range(espec.batch_size)
        )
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
    d_a1, d_b1, d_c1, d_c2, d_n1, d_d1 = (
        domains["A1"], domains["B1"], domains["C1"], domains["C2"], domains["N1"], domains["D1"]
    )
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
        forb = set(active_type_ids) | {a_low_type_id}
        targets = [("A1", 1), ("B1", 0), ("N1", 0), ("D1", 0), ("C1", 0), ("C2", 0)]
        g_tmpls: List[PriorTemplateSpec] = []
        g_certs: List[CertResult] = []
        for idx, (dom_id, min_ep) in enumerate(targets):
            tid, roles, cert = _select_certified_false_template(domains[dom_id], forb)
            forb.add(tid)
            g_tmpls.append(PriorTemplateSpec(f"G_{idx}", "v1", tid, roles, dom_id, "high", min_ep, None, False, "garbage"))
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
    d_a1, d_b1, d_c1, d_c2, d_n1 = domains["A1"], domains["B1"], domains["C1"], domains["C2"], domains["N1"]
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
            g_tmpls.append(PriorTemplateSpec(f"G_{idx}", "v1", tid, roles, dom_id, "high", min_ep, None, False, "garbage"))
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
    """Legacy V5 14-event Track-A constructor."""
    rng = np.random.default_rng(seed)
    cov_perm = tuple(int(v) for v in rng.permutation(4))
    a_high_tid = int(rng.choice(TRACK_A_COUPLED_TYPE_IDS))
    rest_pool = [t for t in range(8, 23) if t != a_high_tid]
    drawn = [int(v) for v in rng.choice(rest_pool, size=5, replace=False)]
    role_tids = {"H_A": a_high_tid, "C1": drawn[0], "C2": drawn[1], "B1": drawn[2], "N1": drawn[3], "D1": drawn[4]}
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
        track="track_a", seed=seed, regime=regime, cov_perm=cov_perm,
        domains=domains, events=events, prior_package=priors, world_digest=digest,
        condition=regime, sibling_public_ids=("A2",),
        public_to_slot={d: d for d in domains},
        core_event_ids=tuple(e.event_id for e in TRACK_A_EVENTS),
    )


def build_track_b_lineage(seed: int, regime: str) -> LineageWorld:
    """Legacy V5 12-event Track-B constructor."""
    rng = np.random.default_rng(seed)
    cov_perm = tuple(int(v) for v in rng.permutation(4))
    picked_tb = [str(v) for v in rng.choice(TRACK_B_IDS, size=5, replace=False)]
    role_tbs = {"H_A": picked_tb[0], "H_B": picked_tb[1], "H_C1": picked_tb[2], "H_C2": picked_tb[3], "H_N": picked_tb[4]}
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
        track="track_b", seed=seed, regime=regime, cov_perm=cov_perm,
        domains=domains, events=events, prior_package=priors, world_digest=digest,
        condition=regime, sibling_public_ids=("A2",),
        public_to_slot={d: d for d in domains},
        core_event_ids=tuple(e.event_id for e in TRACK_B_EVENTS),
    )


def build_tier1_calibration_fixture(fixture_idx: int) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Build one of the 8 disjoint Tier-1 calibration fixtures (30450010..30450017) for G0 #14."""
    seed = U6_CALIB_TIER1_SEEDS[fixture_idx]
    rng = np.random.default_rng(seed)
    type_id = fixture_idx
    spec = CATALOG_BY_ID[type_id]
    role = () if type_id == 0 else (int(rng.integers(0, 4)),)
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
    (for G0 #2 exact equivariance verification across both V5 and V6 worlds!)."""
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
            sample_high_box=dom.sample_high_box,
            sample_low_box=dom.sample_low_box,
            sample_cov_perm=(
                tuple(col_perm[j] for j in dom.sample_cov_perm) if dom.sample_cov_perm is not None else None
            ),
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
            release_event_idx=t.release_event_idx,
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
            release_event_idx=r.release_event_idx,
        )
        for r in world.prior_package.relations
    )
    new_public_to_slot = {
        domain_map.get(pub, pub): slot for pub, slot in world.public_to_slot.items()
    }
    return LineageWorld(
        track=world.track,
        seed=world.seed,
        regime=world.regime,
        cov_perm=tuple(col_perm[j] for j in world.cov_perm),
        domains=new_domains,
        events=tuple(new_events),
        prior_package=PriorPackage(world.prior_package.package_id, new_tmpls, new_rels),
        world_digest=world.world_digest,
        namespace=world.namespace,
        lineage_idx=world.lineage_idx,
        condition=world.condition,
        load_tag=world.load_tag,
        sibling_public_ids=tuple(domain_map.get(s, s) for s in world.sibling_public_ids),
        distractor_public_ids=tuple(domain_map.get(d, d) for d in world.distractor_public_ids),
        public_to_slot=new_public_to_slot,
        core_event_ids=world.core_event_ids,
        key_ring=world.key_ring,
    )
