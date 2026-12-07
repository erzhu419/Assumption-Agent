"""Gate 2 G2-0: Read-Only Native Representability Preflight & Trusted C0 Bridge for `internal prog`.

STRICT ISOLATION GUARANTEE:
  - Imports frozen Paper-1 `certified_task_families.py`, `certified_refutation_screen.py`,
    and `dpdt_v2_native_prog_stage3.py` strictly READ-ONLY (ZERO modifications to Paper-1 files!).
  - Keeps semantic abstraction projections `phi_u` strictly separate from statistical sharing masks
    and linear/Bernoulli feature blocks.
  - Enforces the trusted native C0 authority boundary: ALDD may request certificate reuse, but
    NEVER holds the authority signing key and NEVER mints hard-pruning certificates from positive
    examples, statistical Bayes Factors, empirical win rates, or DAG reachability.

What G2-0 establishes (before authorizing any G2-1 native confirmation run):
  1. Executable semantic maps `P1..P6` over all 384 native `internal prog` actions
     (`96 ProgramTemplate` x `4 PROG_OPS`), verifying:
       - Exact projection morphism composition: `phi_u(s, a) == pi_{v->u}(phi_v(s, a))`
       - Sound concretization inclusion: `Gamma_v(z_v) <= Gamma_u(pi_{v->u}(z_v))`
  2. Trusted native C0 bridge (`NativeProgC0AuthorityAdapter`) wrapping frozen Paper-1
     `build_prog_screener()` with immutable declarative `CanonicalPredicate` + HMAC-SHA256
     verified proof tokens + recursive transitive dependency & contract-version revocation.
  3. Three concrete, end-to-end native semantic witnesses over real `ProgContractBatch` contracts:
       - Witness 1 (`partial_transfer_lift_dock_descend`): real positive witness refutes `P2`
         (`effects == PURE`), triggers semantic LIFT projection stripping `P2`, preserves old
         branch `S_A` and its scoped C0 `effect_violation` certificate, descends into `S_B`,
         and reuses paid evidence on revisit.
       - Witness 2 (`novel_composition`): unseen target `S_D` (`effectful & non-monotone`) has
         0% exact `P2..P5` overlap with prior scopes `{S_A, S_B, S_C}`, yet both its stripped
         `P5 (non-monotone)` factor (from `S_B`) and `P2 (effectful)` factor (from `S_C`) were
         witnessed separately.
       - Witness 3 (`scope_conflict_and_version_revocation`): non-liftability of `effect_violation`
         across incompatible scopes (0 false prunings on `S_B`, 100% retention on `S_A`), plus
         sound coverage promotion of a shared-scope C0 certificate (`parity_odd_violation`)
         followed by live `prog_gthr9 -> prog_gthr11` contract-version revocation transitively
         invalidating the promoted LCA certificate.
  4. Corpus-wide quantitative representability diagnostic on unmodified `T1, T2, T4, T6` streams:
       - Catalog OOD lift coverage (`R4_UnseenCompOOD`: `0/26` exact vs lifted `P3+P4` coverage)
       - Stream revisit recurrence & novel `P2 x P5` composition rates
       - Per-`(world_id, obs_id)` abstract collision rate `eps_collision(phi_u)` after C0 screening
         (read-only diagnostic ONLY — never exposed to any test-time selector!).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import hmac
import json
import secrets
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .aldd_v2_kernel import (
    ALDDGraph,
    CanonicalPredicate,
    EvidenceLedger,
    EvidenceRecord,
    ProofCarryingAuthStore,
    ProofCertificate,
    SoundnessViolationError,
    _frozen_proof_ids,
)
from .certified_refutation_screen import CHECKER_SEMANTIC_VERSION, RefutationVerdict
from .certified_task_families import (
    EFFECT_PURE,
    EFFECT_READ,
    PROG_ACTIONS,
    PROG_BY_ID,
    PROG_CATALOG,
    PROG_OPS,
    CertifiedAction,
    ProgContractBatch,
    ProgTheoryState,
    ProgramTemplate,
    _prog_batch_content_digest,
    _prog_ob_content_digest,
    _prog_overwritten_obligations,
    build_prog_screener,
    prog_evaluate_gate,
    prog_extract_public_context,
    prog_is_eligible,
)
from .dpdt_v2_native_prog_stage3 import generate_stage3_native_prog_stream


# ===========================================================================
# 1. Six Executable Native Semantic Abstraction Groups (P1..P6)
# ===========================================================================

PROG_SEMANTIC_GROUP_NAMES: Tuple[str, ...] = (
    "P1_scope_guard",
    "P2_effects",
    "P3_sign_interval",
    "P4_parity",
    "P5_monotonicity",
    "P6_syntax_complexity",
)
ALL_PROG_GROUPS: FrozenSet[int] = frozenset(range(len(PROG_SEMANTIC_GROUP_NAMES)))


def _bound_band(val: Optional[int]) -> str:
    if val is None:
        return "unbounded"
    if val < 0:
        return "neg_bound"
    if val == 0:
        return "zero_bound"
    return "pos_bound"


def _interval_contains_obs(
    tmpl: ProgramTemplate,
    batch: ProgContractBatch,
    ctx: Dict[str, Any],
    action: CertifiedAction,
) -> Optional[bool]:
    """Pure static abstract-interval containment check (NEVER executes `tmpl.eval_int`)."""
    io_cases = (
        tuple((x, y) for x, y in batch.contract_io if abs(x) >= batch.guard_threshold)
        if action.operator == "ScopeGuardSplit"
        else batch.contract_io
    )
    if not io_cases:
        return None
    xs = [x for x, _ in io_cases]
    ys = [y for _, y in io_cases]
    x_lo, x_hi = min(xs), max(xs)
    if x_hi <= x_lo:
        return None
    img_lo, img_hi = tmpl.abstract_interval(x_lo, x_hi)
    return bool(min(ys) >= img_lo and max(ys) <= img_hi)


def extract_prog_semantic_components(
    state: ProgTheoryState,
    batch: ProgContractBatch,
    action: CertifiedAction,
    *,
    ctx: Optional[Dict[str, Any]] = None,
) -> Dict[int, Tuple[Any, ...]]:
    """Executable semantic maps `phi_g(s, b, a) -> Z_g` for groups 0..5 (`P1..P6`).

    Strictly public: uses ONLY `ProgTheoryState` public modules/obligations, public
    `batch.contract_io` / `allowed_effects` / `guard_threshold`, and static AST properties
    of `ProgramTemplate`. Zero holdout/probe/oracle access and zero concrete `eval_int`!
    """
    c = prog_extract_public_context(state, batch) if ctx is None else ctx
    tmpl = PROG_BY_ID[action.template_id]
    eligible = prog_is_eligible(state, batch, action)

    p1_scope_guard = (
        action.operator,
        bool(eligible),
        bool(c["has_existing"]),
        bool(c["has_siblings"]),
        bool(c["low_ok_high_bad"]),
        bool(c["is_scarce"]),
        int(batch.guard_threshold),
    )
    p2_effects = (
        tuple(sorted(tmpl.effects)),
        bool(tmpl.effects <= batch.allowed_effects),
    )
    p3_sign_interval = (
        bool(tmpl.always_nonneg),
        _bound_band(tmpl.global_min),
        _bound_band(tmpl.global_max),
        _interval_contains_obs(tmpl, batch, c, action),
        bool(c["has_neg_y"] and tmpl.always_nonneg),
    )
    p4_parity = (
        bool(tmpl.always_even),
        bool(tmpl.always_odd),
        bool((not c["all_even_y"]) and tmpl.always_even),
        bool((not c["all_odd_y"]) and tmpl.always_odd),
    )
    p5_monotonicity = (
        bool(tmpl.monotone_nondec),
        bool(tmpl.monotone_noninc),
        bool(c["nondec_viol"] and tmpl.monotone_nondec),
        bool(c["noninc_viol"] and tmpl.monotone_noninc),
    )
    p6_syntax_complexity = (
        tmpl.stage1,
        tmpl.stage2,
        int(tmpl.complexity_k),
    )
    return {
        0: p1_scope_guard,
        1: p2_effects,
        2: p3_sign_interval,
        3: p4_parity,
        4: p5_monotonicity,
        5: p6_syntax_complexity,
    }


def extract_static_template_semantic_components(
    action: CertifiedAction,
) -> Dict[int, Tuple[Any, ...]]:
    """Context-independent static template signature across P1..P6 (for cross-task transfer)."""
    tmpl = PROG_BY_ID[action.template_id]
    return {
        0: (action.operator,),
        1: (tuple(sorted(tmpl.effects)),),
        2: (bool(tmpl.always_nonneg), _bound_band(tmpl.global_min), _bound_band(tmpl.global_max)),
        3: (bool(tmpl.always_even), bool(tmpl.always_odd)),
        4: (bool(tmpl.monotone_nondec), bool(tmpl.monotone_noninc)),
        5: (tmpl.stage1, tmpl.stage2, int(tmpl.complexity_k)),
    }


@dataclass(frozen=True)
class ProgSemanticProjection:
    """Explicit semantic abstraction object `(Omega_u, phi_u)` decoupled from statistical masks."""

    group_mask: FrozenSet[int]

    def __post_init__(self) -> None:
        for g in self.group_mask:
            if g not in ALL_PROG_GROUPS:
                raise ValueError(f"Invalid prog semantic group index {g}")

    def phi(
        self,
        state: ProgTheoryState,
        batch: ProgContractBatch,
        action: CertifiedAction,
        *,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Tuple[int, Tuple[Any, ...]], ...]:
        comps = extract_prog_semantic_components(state, batch, action, ctx=ctx)
        return tuple((g, comps[g]) for g in sorted(self.group_mask))

    def phi_static(self, action: CertifiedAction) -> Tuple[Tuple[int, Tuple[Any, ...]], ...]:
        comps = extract_static_template_semantic_components(action)
        return tuple((g, comps[g]) for g in sorted(self.group_mask))

    def project_value(
        self,
        z_v: Tuple[Tuple[int, Tuple[Any, ...]], ...],
        target_coarse: "ProgSemanticProjection",
    ) -> Tuple[Tuple[int, Tuple[Any, ...]], ...]:
        """Explicit projection morphism `pi_{v->u} : Z_v -> Z_u` for `u <= v`."""
        if not (target_coarse.group_mask <= self.group_mask):
            raise ValueError(
                f"Coarsening requires target mask {sorted(target_coarse.group_mask)} <= "
                f"source mask {sorted(self.group_mask)}"
            )
        by_g = dict(z_v)
        return tuple((g, by_g[g]) for g in sorted(target_coarse.group_mask))

    def concretize(
        self,
        z_u: Tuple[Tuple[int, Tuple[Any, ...]], ...],
        state: ProgTheoryState,
        batch: ProgContractBatch,
        universe: Sequence[CertifiedAction] = PROG_ACTIONS,
        *,
        ctx: Optional[Dict[str, Any]] = None,
    ) -> FrozenSet[CertifiedAction]:
        """Exact concretization `Gamma_u(z_u) = {a in universe : phi_u(s, b, a) == z_u}`."""
        c = prog_extract_public_context(state, batch) if ctx is None else ctx
        return frozenset(a for a in universe if self.phi(state, batch, a, ctx=c) == z_u)


def verify_projection_and_concretization_soundness(
    state: ProgTheoryState,
    batch: ProgContractBatch,
    fine_mask: FrozenSet[int],
    coarse_mask: FrozenSet[int],
    universe: Sequence[CertifiedAction] = PROG_ACTIONS,
) -> Dict[str, Any]:
    """Exhaustively verify `phi_u == pi_{v->u} o phi_v` and `Gamma_v(z_v) <= Gamma_u(pi(z_v))`."""
    fine = ProgSemanticProjection(fine_mask)
    coarse = ProgSemanticProjection(coarse_mask)
    ctx = prog_extract_public_context(state, batch)

    fine_map: Dict[Tuple[Tuple[int, Tuple[Any, ...]], ...], Set[CertifiedAction]] = {}
    coarse_map: Dict[Tuple[Tuple[int, Tuple[Any, ...]], ...], Set[CertifiedAction]] = {}
    morphism_violations = 0
    for act in universe:
        zv = fine.phi(state, batch, act, ctx=ctx)
        zu = coarse.phi(state, batch, act, ctx=ctx)
        pi_zv = fine.project_value(zv, coarse)
        if pi_zv != zu:
            morphism_violations += 1
        fine_map.setdefault(zv, set()).add(act)
        coarse_map.setdefault(zu, set()).add(act)

    concretization_violations = 0
    for zv, gamma_v in fine_map.items():
        zu = fine.project_value(zv, coarse)
        gamma_u = coarse_map.get(zu, set())
        if not (gamma_v <= gamma_u):
            concretization_violations += 1

    return {
        "universe_size": len(universe),
        "fine_mask": sorted(fine_mask),
        "coarse_mask": sorted(coarse_mask),
        "n_fine_classes": len(fine_map),
        "n_coarse_classes": len(coarse_map),
        "morphism_violations": morphism_violations,
        "concretization_violations": concretization_violations,
        "sound": (morphism_violations == 0 and concretization_violations == 0),
    }


# ===========================================================================
# 2. Grouped Statistical Features (Strictly Separate From Semantic Projection)
# ===========================================================================

PROG_STAT_GROUP_DIMS: Tuple[int, ...] = (25, 6, 5, 4, 4, 21)  # total = 65 dims matching P1..P6


def prog_grouped_statistical_features(
    state: ProgTheoryState,
    batch: ProgContractBatch,
    action: CertifiedAction,
    *,
    ctx: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """6-group statistical feature vector aligned by coordinate block to P1..P6 (65 dims total).

    Separate mathematical object from `ProgSemanticProjection`: used ONLY by soft Bernoulli /
    logistic predictive heads (NEVER authorizes hard pruning!).
    """
    c = prog_extract_public_context(state, batch) if ctx is None else ctx
    tmpl = PROG_BY_ID[action.template_id]

    # Group 0: P1 scope/guard (25 dims)
    g0: List[float] = [1.0]
    for op in PROG_OPS:
        g0.append(1.0 if action.operator == op else 0.0)
    flags = (
        bool(c["low_ok_high_bad"]),
        bool(c["has_existing"]),
        bool(c["has_siblings"]),
        bool(c["is_scarce"]),
        bool(c["dom_obs_count"] >= 1),
    )
    for op in PROG_OPS:
        is_op = action.operator == op
        for fl in flags:
            g0.append(1.0 if (is_op and fl) else 0.0)

    # Group 1: P2 effects (6 dims)
    g1: List[float] = [
        1.0 if ("READ_CACHE" in tmpl.effects) else 0.0,
        1.0 if ("WRITE_LOG" in tmpl.effects) else 0.0,
        1.0 if ("MUTATE_STATE" in tmpl.effects) else 0.0,
        1.0 if ((not c["allow_read"]) and ("READ_CACHE" in tmpl.effects)) else 0.0,
        1.0 if ((not c["allow_log"]) and ("WRITE_LOG" in tmpl.effects)) else 0.0,
        1.0 if ((not c["allow_mut"]) and ("MUTATE_STATE" in tmpl.effects)) else 0.0,
    ]

    # Group 2: P3 sign/interval (5 dims)
    iv_ok = _interval_contains_obs(tmpl, batch, c, action)
    g2: List[float] = [
        1.0 if tmpl.always_nonneg else 0.0,
        1.0 if (tmpl.global_min is not None) else 0.0,
        1.0 if (tmpl.global_max is not None) else 0.0,
        1.0 if (c["has_neg_y"] and tmpl.always_nonneg) else 0.0,
        1.0 if (iv_ok is False) else 0.0,
    ]

    # Group 3: P4 parity (4 dims)
    g3: List[float] = [
        1.0 if tmpl.always_even else 0.0,
        1.0 if tmpl.always_odd else 0.0,
        1.0 if ((not c["all_even_y"]) and tmpl.always_even) else 0.0,
        1.0 if ((not c["all_odd_y"]) and tmpl.always_odd) else 0.0,
    ]

    # Group 4: P5 monotonicity (4 dims)
    g4: List[float] = [
        1.0 if tmpl.monotone_nondec else 0.0,
        1.0 if tmpl.monotone_noninc else 0.0,
        1.0 if (c["nondec_viol"] and tmpl.monotone_nondec) else 0.0,
        1.0 if (c["noninc_viol"] and tmpl.monotone_noninc) else 0.0,
    ]

    # Group 5: P6 syntax/complexity (21 dims)
    g5: List[float] = []
    for s1 in ("id", "neg", "abs", "sq", "dbl", "tri", "inc", "dec", "clip4", "clip6", "relu", "nrelu"):
        g5.append(1.0 if tmpl.stage1 == s1 else 0.0)
    for s2 in ("pure_id", "pure_dbl", "pure_inc", "pure_dec", "read_clip6", "read_shift2", "log_abs", "mut_shift3"):
        g5.append(1.0 if tmpl.stage2 == s2 else 0.0)
    g5.append(float(tmpl.complexity_k) / 4.0)

    out = np.asarray(g0 + g1 + g2 + g3 + g4 + g5, dtype=np.float64)
    assert out.shape == (sum(PROG_STAT_GROUP_DIMS),)
    return out


# ===========================================================================
# 3. Trusted Native Paper-1 C0 Authority Bridge (Declarative + Signed Tokens)
# ===========================================================================

def _proof_context(state: ProgTheoryState, batch: ProgContractBatch) -> Tuple[str, str, str]:
    """Bind all public inputs used by the two frozen Paper-1 proof providers."""
    obligations = [
        (op, sorted((ob.obs_id, _prog_ob_content_digest(ob)) for ob in
                    _prog_overwritten_obligations(state, batch.domain_id, batch.ancestor_group, op)))
        for op in ("GlobalRefactor", "LocalPatch")
    ]
    bundle = hashlib.sha256(json.dumps(obligations, separators=(",", ":")).encode()).hexdigest()
    return batch.contract_version, _prog_batch_content_digest(batch), bundle


def _check_catalog_action(action: CertifiedAction) -> None:
    if type(action) is not CertifiedAction or type(action.operator) is not str or type(action.template_id) is not str:
        raise TypeError("Native proofs require plain catalog actions.")
    if action.operator not in PROG_OPS or action.template_id not in PROG_BY_ID:
        raise ValueError("Unknown native catalog action.")


def make_immutable_scope_id(branch_id: str, state: ProgTheoryState, batch: ProgContractBatch) -> str:
    _, batch_digest, obligation_digest = _proof_context(state, batch)
    return f"{branch_id}@{batch_digest[:10]}_{obligation_digest[:10]}"


class _NativeProgAuthStore(ProofCarryingAuthStore):
    """Enforce the live-context check even for direct queries to the native store."""

    def __init__(self, secret: str, contexts: Dict[str, Tuple[str, str, str]]) -> None:
        super().__init__(require_canonical_predicate=True, require_verified_token=True, trusted_proof_token=secret)
        self._contexts = contexts

    def _verifier_payload(self, cert: ProofCertificate) -> bytes:
        # Two independently provisioned authorities may share an explicit key.
        # Authenticate each scope's context even when a signed certificate is imported.
        if not cert.scope_ids <= self._contexts.keys():
            raise PermissionError("Certificate scope lacks an immutable proof context.")
        contexts = [(sid, self._contexts[sid]) for sid in sorted(cert.scope_ids)]
        return cert.verifier_payload() + json.dumps(contexts, separators=(",", ":")).encode()

    def is_hard_refuted(
        self, scope_id: str, contract_version: str, candidate: str, *,
        state: ProgTheoryState, batch: ProgContractBatch, candidate_cert_ids: Optional[Iterable[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        if any(type(value) is not str for value in (scope_id, contract_version, candidate)):
            raise TypeError("Proof scope, contract version and action digest must be plain strings.")
        if contract_version != batch.contract_version or self._contexts.get(scope_id) != _proof_context(state, batch):
            return False, None
        return super().is_hard_refuted(scope_id, contract_version, candidate, candidate_cert_ids=candidate_cert_ids)

    def verify_positive_soundness(
        self, scope_id: str, contract_version: str, candidate: str, *, state: ProgTheoryState, batch: ProgContractBatch,
    ) -> None:
        refuted, cid = self.is_hard_refuted(scope_id, contract_version, candidate, state=state, batch=batch)
        if refuted:
            raise SoundnessViolationError(f"Verified positive refuted in scope={scope_id!r} by cert_id={cid!r}")


class NativeProgC0AuthorityAdapter:
    """Trusted native C0 proof authority wrapping frozen Paper-1 `build_prog_screener()`.

    Architectural invariant:
      - `ProofCarryingAuthStore` is created with `require_canonical_predicate=True` and
        `require_verified_token=True` using an encapsulated authority secret.
      - ONLY verified Paper-1 C0 refutations (`verdict.is_refuted` AND independent
        `provider.verify_proof(...) == True`) receive signed declarative certificates.
      - Positive observations, statistical BF, empirical pass rates, and DAG edges can
        NEVER register or authorize hard pruning.
      - Contract-version revocation (`revoke_contract_version`) and base-certificate
        revocation (`revoke_certificate`) transitively invalidate all derived promotions.
    """

    make_immutable_scope_id = staticmethod(make_immutable_scope_id)

    def __init__(self, *, authority_secret: Optional[str] = None) -> None:
        self._secret = secrets.token_hex(32) if authority_secret is None else authority_secret
        if type(self._secret) is not str or not self._secret:
            raise ValueError("Authority secret must be a nonempty string.")
        self._scope_contexts: Dict[str, Tuple[str, str, str]] = {}
        self.screener = build_prog_screener()
        self.auth_store = _NativeProgAuthStore(self._secret, self._scope_contexts)
        self._cert_seq: int = 0
        self.verify_proof_checks: int = 0

    def _sign_cert(self, cert_unsigned: ProofCertificate) -> ProofCertificate:
        payload = self.auth_store._verifier_payload(cert_unsigned)
        token = hmac.digest(self._secret.encode(), payload, "sha256").hex()
        return replace(cert_unsigned, trusted_proof_token=token)

    def _verify_verdict_with_paper1_providers(
        self,
        state: ProgTheoryState,
        batch: ProgContractBatch,
        action: CertifiedAction,
        verdict: RefutationVerdict,
    ) -> bool:
        if not verdict.is_refuted:
            return False
        for prov in self.screener.providers:
            self.verify_proof_checks += 1
            if prov.verify_proof(state, batch, action, verdict):
                return True
        return False

    def screen_and_certify_scope(
        self,
        scope_id: str,
        state: ProgTheoryState,
        batch: ProgContractBatch,
        candidates: Sequence[CertifiedAction] = PROG_ACTIONS,
        *,
        shared_rule_family_binding: bool = True,
    ) -> Tuple[Dict[CertifiedAction, RefutationVerdict], List[ProofCertificate]]:
        """Run frozen Paper-1 C0 screener and issue signed declarative certificates per rule family.

        Groups verified refutations by `(proof_kind, operator, template_property_key)` when
        `shared_rule_family_binding=True` so genuinely identical sound properties across scopes
        (e.g., `parity_odd_violation` refuting the exact same `always_odd` templates) carry the
        SAME immutable `CanonicalPredicate` and are eligible for sound `promote_by_coverage`,
        while scope-specific rules (e.g., `effect_violation` under `allow=PURE` vs `allow=READ`)
        remain strictly confined to their verified scope!
        """
        if type(scope_id) is not str:
            raise TypeError("Proof scope IDs must be plain strings.")
        candidates = tuple(candidates)
        for action in candidates:
            _check_catalog_action(action)
        ctx_sig = _proof_context(state, batch)
        if self._scope_contexts.setdefault(scope_id, ctx_sig) != ctx_sig:
            raise ValueError("Cannot rebind immutable proof scope_id to a different (contract_version, batch_digest, obligation_digest) context")
        _, batch_dig, ob_bundle_dig = ctx_sig
        verdicts = self.screener.screen_candidates(
            state,
            batch,
            candidates,
            digest_fn=lambda a: a.digest,
            contract_version=batch.contract_version,
        )

        by_rule: Dict[str, Set[str]] = {}
        for act in candidates:
            v = verdicts[act]
            if not v.is_refuted:
                continue
            if not self._verify_verdict_with_paper1_providers(state, batch, act, v):
                continue
            rule_key = (
                f"prog_c0:{v.proof_kind}:{act.operator}"
                if shared_rule_family_binding
                else f"prog_c0:{scope_id}:{v.proof_kind}:{act.operator}"
            )
            by_rule.setdefault(rule_key, set()).add(act.digest)

        issued: List[ProofCertificate] = []
        for rule_key, refuted_digests in sorted(by_rule.items()):
            self._cert_seq += 1
            pred = CanonicalPredicate(
                operator="in_set",
                params=(frozenset(refuted_digests),),
                checker_version="c0_v1",
                contract_digest="",  # bound via proof_provenance & contract_version so identical rules across scopes match!
                schema_version="1.0",
            )
            cert_id = f"c0_{scope_id}_{self._cert_seq}_{rule_key.replace(':', '_')}"
            # If the same rule_id was previously bound to a different refuted set (scope-dependent
            # set of refuted candidates, e.g. interval bounds or different allowed_effects), qualify
            # the rule_id by its exact canonical predicate digest so distinct rules never collide!
            exact_rule_id = f"{rule_key}#{pred.canonical_digest()[:12]}"
            unsigned = ProofCertificate(
                cert_id=cert_id,
                rule_id=exact_rule_id,
                scope_ids=frozenset({scope_id}),
                contract_version=batch.contract_version,
                rule_fn=None,
                proof_provenance=(
                    f"paper1_c0_verified|checker={CHECKER_SEMANTIC_VERSION}|batch={batch_dig}|"
                    f"obs={ob_bundle_dig}|cver={batch.contract_version}|n_refuted={len(refuted_digests)}"
                ),
                canonical_predicate_hash=pred.canonical_digest(),
                checker_version="c0_v1",
                dependency_cert_ids=frozenset(),
                predicate=pred,
            )
            signed = self._sign_cert(unsigned)
            self.auth_store.register(signed)
            issued.append(signed)
        return verdicts, issued

    def is_hard_refuted(
        self,
        scope_id: str,
        contract_version: str,
        action: CertifiedAction,
        *,
        state: ProgTheoryState,
        batch: ProgContractBatch,
        candidate_cert_ids: Optional[Iterable[str]] = None,
    ) -> Tuple[bool, Optional[str]]:
        _check_catalog_action(action)
        return self.auth_store.is_hard_refuted(
            scope_id,
            contract_version,
            action.digest,
            state=state,
            batch=batch,
            candidate_cert_ids=candidate_cert_ids,
        )

    def promote_by_coverage_signed(
        self,
        *,
        new_cert_id: str,
        rule_id: str,
        parent_scope_ids: FrozenSet[str],
        contract_version: str,
        source_cert_ids: Sequence[str],
        proof_provenance: str,
    ) -> ProofCertificate:
        """Promote an identical verified predicate to a parent scope with signed HMAC dependency chain."""
        clean_parent_scopes = _frozen_proof_ids(parent_scope_ids)
        dependencies = _frozen_proof_ids(source_cert_ids)
        src_certs: List[ProofCertificate] = []
        covered: Set[str] = set()
        for cid in sorted(dependencies):
            if cid not in self.auth_store._certs:
                raise KeyError(f"Unknown source cert_id={cid!r}")
            c = self.auth_store._certs[cid]
            if not self.auth_store.is_valid_cert(c, contract_version):
                raise PermissionError(f"Cannot promote using invalid/revoked source cert_id={cid!r}")
            if c.rule_id != rule_id:
                raise ValueError(f"Source cert {cid!r} has rule_id={c.rule_id!r}, expected {rule_id!r}")
            src_certs.append(c)
            covered.update(c.scope_ids)
        if not src_certs:
            raise ValueError("Promotion requires at least one verified source certificate.")
        if not clean_parent_scopes <= covered:
            raise PermissionError(
                f"Coverage promotion failed: missing proof coverage for scopes {sorted(clean_parent_scopes - covered)}"
            )
        ref = src_certs[0]
        unsigned = ProofCertificate(
            cert_id=new_cert_id,
            rule_id=rule_id,
            scope_ids=clean_parent_scopes,
            contract_version=contract_version,
            rule_fn=None,
            proof_provenance=proof_provenance,
            canonical_predicate_hash=ref.canonical_predicate_hash,
            checker_version=ref.checker_version,
            dependency_cert_ids=dependencies,
            predicate=ref.predicate,
        )
        signed = self._sign_cert(unsigned)
        self.auth_store.register(signed)
        return signed


# ===========================================================================
# 4. Three Concrete End-to-End Native Semantic Witnesses
# ===========================================================================

def _make_batch(
    obs_id: str,
    step_index: int,
    domain_id: str,
    ancestor_group: str,
    tid: str,
    xs_c: Sequence[int],
    xs_h: Sequence[int],
    allowed_effects: FrozenSet[str],
    guard_threshold: int = 9,
    contract_version: Optional[str] = None,
) -> ProgContractBatch:
    tmpl = PROG_BY_ID[tid]
    return ProgContractBatch(
        obs_id=obs_id,
        step_index=step_index,
        domain_id=domain_id,
        ancestor_group=ancestor_group,
        contract_io=tuple((x, tmpl.eval_int(x)) for x in xs_c),
        holdout_io=tuple((x, tmpl.eval_int(x)) for x in xs_h),
        allowed_effects=frozenset(allowed_effects),
        guard_threshold=guard_threshold,
        is_scarce=False,
        is_high_field_shift=False,
        contract_version=contract_version or f"prog_gthr{guard_threshold}",
    )


def build_witness_1_partial_transfer_lift_dock_descend() -> Dict[str, Any]:
    """Witness 1: Real native positive witness refutes P2 (PURE), triggers LIFT, preserves S_A proof, reuses on revisit."""
    st = ProgTheoryState()
    xs_c = (-6, -3, 0, 2, 5)
    xs_h = (-5, -1, 3, 6)
    xs_revisit_c = (-7, -2, 1, 4, 6)
    xs_revisit_h = (-4, 0, 2, 7)
    paid_queries: Counter = Counter()

    def observe_positive(batch: ProgContractBatch, action: CertifiedAction) -> None:
        paid_queries[batch.obs_id] += 1
        result = prog_evaluate_gate(st, batch, action)
        assert result.gate_passed, f"Paid witness {batch.obs_id} must pass its native gate"

    # Origin scope S_A: pure even monotone (`dbl__pure_id`, allow=PURE)
    batch_a = _make_batch("w1_sa", 0, "G0_modA", "G0", "dbl__pure_id", xs_c, xs_h, EFFECT_PURE)
    act_a = CertifiedAction("LocalPatch", "dbl__pure_id")
    observe_positive(batch_a, act_a)

    # New scope S_B: effectful even monotone (`dbl__read_shift2`, allow=READ_CACHE)
    batch_b = _make_batch("w1_sb", 1, "G0_modB", "G0", "dbl__read_shift2", xs_c, xs_h, EFFECT_READ)
    act_b = CertifiedAction("LocalPatch", "dbl__read_shift2")
    observe_positive(batch_b, act_b)

    # Revisit scope S_B_revisit: fresh I/O batch from S_B's branch
    batch_b_rev = _make_batch("w1_sb_rev", 2, "G0_modB_rev", "G0", "dbl__read_shift2", xs_revisit_c, xs_revisit_h, EFFECT_READ)

    # Trusted native C0 screening on S_A and S_B
    c0 = NativeProgC0AuthorityAdapter()
    scope_a = make_immutable_scope_id("S_A", st, batch_a)
    scope_b = make_immutable_scope_id("S_B", st, batch_b)
    verdicts_a, certs_a = c0.screen_and_certify_scope(scope_a, st, batch_a)
    _, certs_b = c0.screen_and_certify_scope(scope_b, st, batch_b)

    # Verify act_b was C0-refuted in S_A (effect_violation), yet FEASIBLE & UNREFUTED in S_B!
    a_refutes_b, ref_cid_a = c0.is_hard_refuted(scope_a, batch_a.contract_version, act_b, state=st, batch=batch_a)
    b_refutes_b, _ = c0.is_hard_refuted(scope_b, batch_b.contract_version, act_b, state=st, batch=batch_b)
    assert verdicts_a[act_b].is_refuted and verdicts_a[act_b].proof_kind == "effect_violation"
    assert a_refutes_b and not b_refutes_b

    # Semantic LIFT: S_B positive refutes P2 (effects == PURE); project P1..P5 -> {P1, P3, P4, P5}
    fine_proj = ProgSemanticProjection(frozenset({0, 1, 2, 3, 4}))
    lca_proj = ProgSemanticProjection(frozenset({0, 2, 3, 4}))  # stripped group 1 (P2_effects)!

    za_static = fine_proj.phi_static(act_a)
    zb_static = fine_proj.phi_static(act_b)
    lca_from_a = fine_proj.project_value(za_static, lca_proj)
    lca_from_b = fine_proj.project_value(zb_static, lca_proj)
    assert za_static != zb_static, "Full P1..P5 signatures of S_A and S_B must differ"
    assert lca_from_a == lca_from_b, "Lifted LCA projection must unify S_A and S_B after stripping P2!"

    # Verify morphism & concretization soundness exhaustively over ALL 384 actions on BOTH batches!
    sound_a = verify_projection_and_concretization_soundness(st, batch_a, fine_proj.group_mask, lca_proj.group_mask)
    sound_b = verify_projection_and_concretization_soundness(st, batch_b, fine_proj.group_mask, lca_proj.group_mask)
    assert sound_a["sound"] and sound_b["sound"]

    # Record paid evidence in immutable EvidenceLedger (0 double-counting, revisit reuses S_B evidence!)
    ledger = EvidenceLedger()
    xa = prog_grouped_statistical_features(st, batch_a, act_a)
    xb = prog_grouped_statistical_features(st, batch_b, act_b)
    eid_a = ledger.add(EvidenceRecord("ev_w1_sa", "S_A", scope_a, batch_a.contract_version, xa, r=0, y=1.0, sigma2=0.25))
    eid_b = ledger.add(EvidenceRecord("ev_w1_sb", "S_B", scope_b, batch_b.contract_version, xb, r=0, y=1.0, sigma2=0.25))
    assert len(ledger.deduplicated_unrefuted([eid_a, eid_b])) == 2
    graph = ALDDGraph(PROG_STAT_GROUP_DIMS, ledger=ledger, auth_store=c0.auth_store)
    origin = graph.add_specialized_node(scope_id="S_A", sharing_mask=fine_proj.group_mask, evidence_ids=[eid_a])
    origin.cert_ids.update(c.cert_id for c in certs_a)
    lca, pivot = graph.lift_strip_and_split(
        source_node_id=origin.node_id, stripped_groups=frozenset({1}),
        new_scope_id="S_B", new_evidence_ids=[eid_b],
    )
    pivot.cert_ids.update(c.cert_id for c in certs_b)
    assert lca.sharing_mask == lca_proj.group_mask

    # Dock a fresh public contract using the signatures stored with the two paid actions.
    paid_examples = {origin.node_id: (batch_a, act_a), pivot.node_id: (batch_b, act_b)}
    routed = []
    for child_id in lca.children:
        previous_batch, action = paid_examples[child_id]
        if (previous_batch.allowed_effects == batch_b_rev.allowed_effects
                and fine_proj.phi(st, previous_batch, action) == fine_proj.phi(st, batch_b_rev, action)):
            routed.append(graph.nodes[child_id])
    assert len(routed) == 1 and routed[0] is pivot
    leaf = routed[0]
    assert leaf.parents == {lca.node_id}
    parent = graph.nodes[next(iter(leaf.parents))]
    assert lca_proj.phi(st, batch_b_rev, paid_examples[leaf.node_id][1]) == lca_proj.phi(st, batch_a, act_a)
    leaf_ids = [r.evidence_id for r in ledger.deduplicated_unrefuted(leaf.evidence_ids)]
    parent_ids = [r.evidence_id for r in ledger.deduplicated_unrefuted(parent.evidence_ids)]
    reused = [r.evidence_id for r in ledger.deduplicated_unrefuted(leaf_ids + parent_ids)]
    assert leaf_ids == [eid_b] and parent_ids == reused == [eid_a, eid_b] and len(ledger) == 2

    sa_retains_barrier_after_lift, _ = c0.is_hard_refuted(
        scope_a, batch_a.contract_version, act_b, state=st, batch=batch_a, candidate_cert_ids=origin.cert_ids,
    )
    assert sa_retains_barrier_after_lift

    # Bidirectional feasibility envelope verification on LCA(A, B)
    env_lca = lca.envelope
    env_lca.observe_positive_witness()  # act_b feasible in S_B -> f_high=1 (cannot be globally refuted!)
    assert env_lca.f_high == 1 and env_lca.f_low == 0

    return {
        "witness_name": "W1_PartialTransfer_LiftDockDescend",
        "origin_action": act_a.digest,
        "pivot_action": act_b.digest,
        "stripped_group": PROG_SEMANTIC_GROUP_NAMES[1],
        "retained_groups": [PROG_SEMANTIC_GROUP_NAMES[g] for g in sorted(lca_proj.group_mask)],
        "origin_c0_refuted_pivot_kind": verdicts_a[act_b].proof_kind,
        "origin_c0_cert_id": ref_cid_a,
        "pivot_false_pruned_in_sb": b_refutes_b,
        "origin_barrier_retained_after_lift": sa_retains_barrier_after_lift,
        "lca_unifies_origin_and_pivot": (lca_from_a == lca_from_b),
        "morphism_and_concretization_sound_sa": sound_a,
        "morphism_and_concretization_sound_sb": sound_b,
        "paid_evidence_ids": [eid_a, eid_b],
        "revisit_route_scopes": [leaf.scope_id, parent.scope_id],
        "revisit_gate_queries": paid_queries[batch_b_rev.obs_id],
        "revisit_leaf_evidence_ids": leaf_ids,
        "revisit_lca_evidence_ids": parent_ids,
        "revisit_unique_paid_evidence_ids": reused,
        "revisit_reuses_paid_sb_and_lca": leaf_ids == [eid_b] and reused == [eid_a, eid_b],
        "lca_envelope": [env_lca.f_low, env_lca.f_high],
        "passed": True,
    }


def build_witness_2_novel_composition() -> Dict[str, Any]:
    """Witness 2: A unique target combines the non-monotonicity of S_B with the effects of S_C."""
    st = ProgTheoryState()
    xs_c = (-6, -3, 0, 2, 5)
    xs_h = (-5, -1, 3, 6)

    specs = [
        ("S_A", "relu__pure_inc", EFFECT_PURE),
        ("S_B", "abs__pure_inc", EFFECT_PURE),
        ("S_C", "relu__read_shift2", EFFECT_READ),
        ("S_D", "abs__read_shift2", EFFECT_READ),
    ]
    acts = {}
    batches = {}
    for idx, (sid, tid, eff) in enumerate(specs):
        b = _make_batch(f"w2_{sid.lower()}", idx, f"G0_{sid}", "G0", tid, xs_c, xs_h, eff)
        act = CertifiedAction("LocalPatch", tid)
        if sid != "S_D":
            result = prog_evaluate_gate(st, b, act)
            assert result.gate_passed, f"{sid} ({tid}) must pass native prog_evaluate_gate"
        acts[sid] = act
        batches[sid] = b

    full_p1_p5 = ProgSemanticProjection(frozenset({0, 1, 2, 3, 4}))
    lca_nonmono = ProgSemanticProjection(frozenset({0, 2, 3, 4}))  # strips P2 (effects) -> matches S_B & S_D!
    lca_effect = ProgSemanticProjection(frozenset({0, 1, 2, 3}))   # strips P5 (mono) -> matches S_C & S_D!
    lca_core = ProgSemanticProjection(frozenset({0, 2, 3}))        # strips P2 & P5 -> matches ALL FOUR!

    prior_full = {full_p1_p5.phi_static(acts[k]) for k in ("S_A", "S_B", "S_C")}
    sd_full = full_p1_p5.phi_static(acts["S_D"])
    exact_match_in_prior = sd_full in prior_full
    assert not exact_match_in_prior, "S_D must have ZERO exact P1..P5 signature match in {S_A, S_B, S_C}!"

    matches_sb_on_nonmono_lca = (lca_nonmono.phi_static(acts["S_D"]) == lca_nonmono.phi_static(acts["S_B"]))
    matches_sc_on_effect_lca = (lca_effect.phi_static(acts["S_D"]) == lca_effect.phi_static(acts["S_C"]))
    matches_all_on_core_lca = len({lca_core.phi_static(acts[k]) for k in acts}) == 1
    assert matches_sb_on_nonmono_lca and matches_sc_on_effect_lca and matches_all_on_core_lca

    # Also verify on actual native batch S_D that P1..P5 -> P1,P3,P4,P5 and P1..P5 -> P1,P2,P3,P4 are sound!
    batch_d = batches["S_D"]
    feasible = [a for a in PROG_ACTIONS if prog_evaluate_gate(st, batch_d, a).gate_passed]
    assert len(PROG_ACTIONS) == 384 and feasible == [acts["S_D"]]
    prior_gate_results = {sid: acts[sid] in feasible for sid in ("S_A", "S_B", "S_C")}
    assert not any(prior_gate_results.values())
    s_nm = verify_projection_and_concretization_soundness(st, batch_d, full_p1_p5.group_mask, lca_nonmono.group_mask)
    s_ef = verify_projection_and_concretization_soundness(st, batch_d, full_p1_p5.group_mask, lca_effect.group_mask)
    assert s_nm["sound"] and s_ef["sound"]

    return {
        "witness_name": "W2_NovelComposition_MultiParentDAG",
        "actions": {k: v.digest for k, v in acts.items()},
        "target_gate_actions_checked": len(PROG_ACTIONS),
        "target_feasible_actions": [a.digest for a in feasible],
        "prior_actions_pass_target_gate": prior_gate_results,
        "sd_exact_match_in_prior_k7b": exact_match_in_prior,
        "sd_matches_sb_via_lca_strip_P2": matches_sb_on_nonmono_lca,
        "sd_matches_sc_via_lca_strip_P5": matches_sc_on_effect_lca,
        "all_four_share_core_lca_strip_P2_P5": matches_all_on_core_lca,
        "sound_strip_P2": s_nm,
        "sound_strip_P5": s_ef,
        "passed": True,
    }


def build_witness_3_scope_conflict_and_version_revocation() -> Dict[str, Any]:
    """Witness 3: Non-liftability of scope-local C0 cert + sound coverage promotion + transitive version revocation."""
    st = ProgTheoryState()
    xs_c = (-4, -2, 0, 2, 4)
    xs_h = (-6, -4, 4, 6)

    batch_a = _make_batch("w3_sa", 0, "G0_modA", "G0", "id__pure_id", xs_c, xs_h, EFFECT_PURE, guard_threshold=9)
    batch_b = _make_batch("w3_sb", 1, "G0_modB", "G0", "id__read_shift2", xs_c, xs_h, EFFECT_READ, guard_threshold=9)

    c0 = NativeProgC0AuthorityAdapter()
    scope_a = make_immutable_scope_id("S_A", st, batch_a)
    scope_b = make_immutable_scope_id("S_B", st, batch_b)
    _, certs_a = c0.screen_and_certify_scope(scope_a, st, batch_a)
    _, certs_b = c0.screen_and_certify_scope(scope_b, st, batch_b)

    # Part A: Scope conflict -> S_A's `effect_violation` cert CANNOT be promoted to {S_A, S_B}!
    eff_cert_a = next(c for c in certs_a if "effect_violation:LocalPatch" in c.rule_id)
    promotion_blocked_on_conflict = False
    try:
        c0.promote_by_coverage_signed(
            new_cert_id="c0_bad_promo_eff",
            rule_id=eff_cert_a.rule_id,
            parent_scope_ids=frozenset({scope_a, scope_b}),
            contract_version="prog_gthr9",
            source_cert_ids=[eff_cert_a.cert_id],
            proof_provenance="attempted_invalid_promotion",
        )
    except PermissionError:
        promotion_blocked_on_conflict = True
    assert promotion_blocked_on_conflict

    # Part B: Sound promotion -> BOTH S_A and S_B observe exclusively even outputs inside [-4, 6],
    # so BOTH produce the exact same verified `parity_odd_violation:LocalPatch` canonical predicate!
    odd_cert_a = next(c for c in certs_a if "parity_odd_violation:LocalPatch" in c.rule_id)
    odd_cert_b = next(c for c in certs_b if "parity_odd_violation:LocalPatch" in c.rule_id)
    assert odd_cert_a.rule_id == odd_cert_b.rule_id, "Identical parity_odd_violation rule must share canonical rule_id"

    promoted = c0.promote_by_coverage_signed(
        new_cert_id="c0_lca_ab_parity_odd",
        rule_id=odd_cert_a.rule_id,
        parent_scope_ids=frozenset({scope_a, scope_b}),
        contract_version="prog_gthr9",
        source_cert_ids=[odd_cert_a.cert_id, odd_cert_b.cert_id],
        proof_provenance="coverage_promoted_from_verified_SA_and_SB",
    )
    odd_act = CertifiedAction("LocalPatch", "dbl__pure_inc")  # always_odd == True!
    ref_b_before, cid_before = c0.is_hard_refuted(
        scope_b, "prog_gthr9", odd_act, state=st, batch=batch_b, candidate_cert_ids=[promoted.cert_id],
    )
    assert ref_b_before and cid_before == promoted.cert_id

    # Part C: Revoking base cert `odd_cert_b` IMMEDIATELY transitively invalidates `promoted`
    # while leaving `odd_cert_a` valid on `S_A`!
    c0.auth_store.revoke_certificate(odd_cert_b.cert_id)
    ref_b_after_base_revoke, _ = c0.is_hard_refuted(
        scope_b, "prog_gthr9", odd_act, state=st, batch=batch_b, candidate_cert_ids=[promoted.cert_id],
    )
    ref_a_still_valid, _ = c0.is_hard_refuted(
        scope_a, "prog_gthr9", odd_act, state=st, batch=batch_a, candidate_cert_ids=[odd_cert_a.cert_id],
    )
    assert (not ref_b_after_base_revoke) and ref_a_still_valid

    # Part D: Live contract-version drift `prog_gthr9 -> prog_gthr11` (T6) revokes ALL v9 certs!
    c0.auth_store.revoke_contract_version("prog_gthr9")
    ref_a_v9_after_drift, _ = c0.is_hard_refuted(scope_a, "prog_gthr9", odd_act, state=st, batch=batch_a)
    drifted = replace(batch_a, guard_threshold=11, contract_version="prog_gthr11")
    ref_a_v11_after_drift, _ = c0.is_hard_refuted(scope_a, "prog_gthr11", odd_act, state=st, batch=drifted)
    assert (not ref_a_v9_after_drift) and (not ref_a_v11_after_drift)

    # Part E: Verify ALDD/untrusted caller CANNOT register unsigned or arbitrary-callable cert!
    untrusted_rejected = False
    try:
        c0.auth_store.register(
            ProofCertificate(
                cert_id="forged_unsigned",
                rule_id="forged_rule",
                scope_ids=frozenset({"S_B"}),
                contract_version="prog_gthr11",
                rule_fn=None,
                proof_provenance="bf_heuristic",
                predicate=CanonicalPredicate(operator="eq", params=(odd_act.digest,), checker_version="c0_v1"),
                trusted_proof_token="00" * 32,
            )
        )
    except PermissionError:
        untrusted_rejected = True
    assert untrusted_rejected

    return {
        "witness_name": "W3_ScopeConflict_Promotion_And_TransitiveRevocation",
        "scope_conflict_promotion_blocked": promotion_blocked_on_conflict,
        "shared_parity_rule_id": odd_cert_a.rule_id,
        "promoted_cert_id": promoted.cert_id,
        "promoted_valid_before_revoke": ref_b_before,
        "promoted_invalidated_by_base_cert_revoke": (not ref_b_after_base_revoke),
        "origin_cert_preserved_after_sibling_revoke": ref_a_still_valid,
        "all_certs_invalidated_after_gthr9_to_gthr11_drift": (not ref_a_v9_after_drift and not ref_a_v11_after_drift),
        "forged_token_rejected": untrusted_rejected,
        "passed": True,
    }


# ===========================================================================
# 5. Full Read-Only G2-0 Representability Preflight Runner
# ===========================================================================

def _compute_collision_stats(bucket_counts: Counter) -> Dict[str, Any]:
    by_z: Dict[Any, List[int]] = {}
    for (z, y), cnt in bucket_counts.items():
        by_z.setdefault(z, [0, 0])[int(y)] += int(cnt)
    num = sum(min(v[0], v[1]) for v in by_z.values())
    den = sum(v[0] + v[1] for v in by_z.values())
    pos_tot = sum(v[1] for v in by_z.values())
    pos_mixed = sum(v[1] for v in by_z.values() if v[0] > 0 and v[1] > 0)
    return {
        "eps_collision": round(float(num / den), 6) if den else 0.0,
        "total_eval_pairs": int(den),
        "positives_total": int(pos_tot),
        "positives_in_mixed_bucket": int(pos_mixed),
        "positives_mixed_bucket_rate": round(pos_mixed / max(1, pos_tot), 6),
    }


def run_g2_0_native_prog_preflight(
    *,
    dev_block_seeds: Sequence[int] = (100, 101),
    n_off: int = 6,
    n_on: int = 6,
) -> Dict[str, Any]:
    """Execute complete read-only Gate 2 G2-0 representability preflight on unmodified `internal prog`."""
    # 1. Static catalog R4_UnseenCompOOD structural lift analysis
    r4_off = [p for p in PROG_CATALOG if p.effects == EFFECT_PURE and p.monotone_nondec]
    r4_on = [p for p in PROG_CATALOG if not (p.effects == EFFECT_PURE and p.monotone_nondec)]
    r4_on_pure_nonmono = [p for p in r4_on if p.effects == EFFECT_PURE and not p.monotone_nondec]
    r4_on_eff_mono = [p for p in r4_on if p.effects != EFFECT_PURE and p.monotone_nondec]
    r4_on_eff_nonmono = [p for p in r4_on if p.effects != EFFECT_PURE and not p.monotone_nondec]

    def _p2_p5_proj(p: ProgramTemplate, mask: FrozenSet[int]) -> Tuple[Tuple[int, Any], ...]:
        act = CertifiedAction("LocalPatch", p.template_id)
        return ProgSemanticProjection(mask).phi_static(act)

    catalog_lift: Dict[str, Any] = {}
    for label, mask in (
        ("exact_P2..P5", frozenset({1, 2, 3, 4})),
        ("strip_P5_keep_P2P3P4", frozenset({1, 2, 3})),
        ("strip_P2_keep_P3P4P5", frozenset({2, 3, 4})),
        ("strip_P2P5_keep_P3P4", frozenset({2, 3})),
    ):
        off_s = {_p2_p5_proj(p, mask) for p in r4_off}
        on_s = {_p2_p5_proj(p, mask) for p in r4_on}
        covered = sum(1 for p in r4_on if _p2_p5_proj(p, mask) in off_s)
        catalog_lift[label] = {
            "off_unique_sigs": len(off_s),
            "on_unique_sigs": len(on_s),
            "sig_overlap": len(off_s & on_s),
            "r4_on_templates_covered": covered,
            "r4_on_coverage_rate": round(covered / len(r4_on), 6),
        }

    # 2. Three concrete end-to-end native witnesses
    w1 = build_witness_1_partial_transfer_lift_dock_descend()
    w2 = build_witness_2_novel_composition()
    w3 = build_witness_3_scope_conflict_and_version_revocation()

    # 3. Read-only stream audit across unmodified T1, T2, T4, T6 (dev block seeds only!)
    screener = build_prog_screener()
    regimes = (
        "T1_NativeRelated",
        "T2_NativeContractPerturb",
        "T4_NativeCompOOD",
        "T6_NativeLiveDrift",
    )
    proj_specs = {
        "P1..P6": ProgSemanticProjection(frozenset({0, 1, 2, 3, 4, 5})),
        "P1..P5": ProgSemanticProjection(frozenset({0, 1, 2, 3, 4})),
        "P1+P2+P3+P4": ProgSemanticProjection(frozenset({0, 1, 2, 3})),
        "P1+P3+P4+P5": ProgSemanticProjection(frozenset({0, 2, 3, 4})),
        "P1+P3+P4": ProgSemanticProjection(frozenset({0, 2, 3})),
    }

    stream_reports: Dict[str, Any] = {}
    for reg in regimes:
        total_steps = 0
        total_unref = 0
        total_elig_unref = 0
        total_pos = 0
        exact_off_hit = 0
        revisit_on_sig_hit = 0
        revisit_on_tid_hit = 0
        full_sig_novel_marginals_seen_steps = 0
        strict_unseen_p2_p5_pair_any_steps = 0
        strict_unseen_p2_p5_pair_all_steps = 0
        morphism_checks_passed = 0
        morphism_checks_total = 0
        coll_buckets = {k: Counter() for k in proj_specs}

        for bseed in dev_block_seeds:
            off_ws, on_ws, _ = generate_stage3_native_prog_stream(int(bseed), reg, n_off=n_off, n_on=n_on)
            off_pos_sigs: Set[Any] = set()
            seen_p2_p5_pairs: Set[Tuple[Any, Any]] = set()
            for w in off_ws:
                st = ProgTheoryState()
                for b in w.batches:
                    verdicts = screener.screen_candidates(
                        st, b, PROG_ACTIONS, digest_fn=lambda a: a.digest, contract_version=b.contract_version
                    )
                    nxt = None
                    for act in PROG_ACTIONS:
                        if verdicts[act].is_refuted or not prog_is_eligible(st, b, act):
                            continue
                        r = prog_evaluate_gate(st, b, act)
                        if r.gate_passed:
                            if nxt is None:
                                nxt = r.proposed_state
                            off_pos_sigs.add(proj_specs["P1..P5"].phi_static(act))
                            comps = extract_static_template_semantic_components(act)
                            seen_p2_p5_pairs.add((comps[1], comps[4]))
                    if nxt is not None:
                        st = nxt

            seen_on_sigs: Set[Any] = set()
            seen_on_tids: Set[str] = set()
            seen_p2 = {p2 for p2, _ in seen_p2_p5_pairs}
            seen_p5 = {p5 for _, p5 in seen_p2_p5_pairs}

            for w_idx, w in enumerate(on_ws):
                st = ProgTheoryState()
                for b_idx, b in enumerate(w.batches):
                    ctx = prog_extract_public_context(st, b)
                    if w_idx == 0 and b_idx < 3:
                        # Exhaustive 384-action morphism & concretization check on live native snapshots
                        for coarse_m in (frozenset({0, 2, 3, 4}), frozenset({0, 1, 2, 3}), frozenset({0, 2, 3})):
                            chk = verify_projection_and_concretization_soundness(
                                st, b, frozenset({0, 1, 2, 3, 4, 5}), coarse_m
                            )
                            morphism_checks_total += 1
                            if chk["sound"]:
                                morphism_checks_passed += 1

                    verdicts = screener.screen_candidates(
                        st, b, PROG_ACTIONS, digest_fn=lambda a: a.digest, contract_version=b.contract_version
                    )
                    total_steps += 1
                    step_pos: List[CertifiedAction] = []
                    nxt = None
                    for act in PROG_ACTIONS:
                        if verdicts[act].is_refuted:
                            continue
                        total_unref += 1
                        if not prog_is_eligible(st, b, act):
                            continue
                        total_elig_unref += 1
                        r = prog_evaluate_gate(st, b, act)
                        y = 1 if r.gate_passed else 0
                        total_pos += y
                        if y == 1:
                            step_pos.append(act)
                            if nxt is None:
                                nxt = r.proposed_state
                        for pname, proj in proj_specs.items():
                            # Keyed strictly by (bseed, world_id, obs_id) to prevent cross-world key collisions!
                            z_key = (int(bseed), w.world_id, b.obs_id, proj.phi(st, b, act, ctx=ctx))
                            coll_buckets[pname][(z_key, y)] += 1

                    if step_pos:
                        sigs = [proj_specs["P1..P5"].phi_static(a) for a in step_pos]
                        tids = [a.template_id for a in step_pos]
                        if any(s in off_pos_sigs for s in sigs):
                            exact_off_hit += 1
                        if any(s in seen_on_sigs for s in sigs):
                            revisit_on_sig_hit += 1
                        if any(t in seen_on_tids for t in tids):
                            revisit_on_tid_hit += 1
                        pairs = {(components[1], components[4]) for components in map(dict, sigs)}
                        familiar_marginals = {p for p in pairs if p[0] in seen_p2 and p[1] in seen_p5}
                        if familiar_marginals and all(s not in off_pos_sigs and s not in seen_on_sigs for s in sigs):
                            full_sig_novel_marginals_seen_steps += 1
                        if familiar_marginals - seen_p2_p5_pairs:
                            strict_unseen_p2_p5_pair_any_steps += 1
                            if pairs.isdisjoint(seen_p2_p5_pairs):
                                strict_unseen_p2_p5_pair_all_steps += 1
                        seen_on_sigs.update(sigs)
                        seen_on_tids.update(tids)
                        seen_p2_p5_pairs.update(pairs)
                        seen_p2.update(p2 for p2, _ in pairs)
                        seen_p5.update(p5 for _, p5 in pairs)
                    if nxt is not None:
                        st = nxt

        stream_reports[reg] = {
            "trajectory": "oracle_opportunity_trajectory_only",
            "dev_block_seeds": list(dev_block_seeds),
            "total_online_steps": total_steps,
            "mean_unrefuted_per_step": round(total_unref / max(1, total_steps), 3),
            "mean_eligible_unrefuted_per_step": round(total_elig_unref / max(1, total_steps), 3),
            "mean_positives_per_step": round(total_pos / max(1, total_steps), 3),
            "exact_offline_sig_hit_steps": exact_off_hit,
            "exact_offline_sig_hit_rate": round(exact_off_hit / max(1, total_steps), 4),
            "online_revisit_sig_steps": revisit_on_sig_hit,
            "online_revisit_sig_rate": round(revisit_on_sig_hit / max(1, total_steps), 4),
            "online_revisit_tid_steps": revisit_on_tid_hit,
            "full_sig_novel_marginals_seen_steps": full_sig_novel_marginals_seen_steps,
            "full_sig_novel_marginals_seen_rate": round(full_sig_novel_marginals_seen_steps / max(1, total_steps), 6),
            "strict_unseen_p2_p5_pair_any_steps": strict_unseen_p2_p5_pair_any_steps,
            "strict_unseen_p2_p5_pair_any_rate": round(strict_unseen_p2_p5_pair_any_steps / max(1, total_steps), 6),
            "strict_unseen_p2_p5_pair_all_steps": strict_unseen_p2_p5_pair_all_steps,
            "strict_unseen_p2_p5_pair_all_rate": round(strict_unseen_p2_p5_pair_all_steps / max(1, total_steps), 6),
            "morphism_checks_passed": morphism_checks_passed,
            "morphism_checks_total": morphism_checks_total,
            "collision_diagnostics": {k: _compute_collision_stats(v) for k, v in coll_buckets.items()},
        }

    # 4. Pre-registered G2-1 protocol & go/no-go verdict
    g2_0_checks = {
        "G2_0a_trusted_c0_authority_and_zero_forged_pruning": bool(w3["forged_token_rejected"] and w3["passed"]),
        "G2_0b_morphism_and_concretization_100pct_sound": all(
            rep["morphism_checks_passed"] == rep["morphism_checks_total"] and rep["morphism_checks_total"] > 0
            for rep in stream_reports.values()
        ),
        "G2_0c_concrete_partial_transfer_lift_witness": bool(w1["passed"]),
        "G2_0d_concrete_novel_composition_witness": bool(w2["passed"] and not w2["sd_exact_match_in_prior_k7b"]),
        "G2_0e_concrete_scope_conflict_and_transitive_revocation": bool(w3["passed"]),
        "G2_0f_stream_novel_composition_and_revisit_nonzero": (
            stream_reports["T4_NativeCompOOD"]["strict_unseen_p2_p5_pair_any_steps"] > 0
            and stream_reports["T4_NativeCompOOD"]["online_revisit_sig_rate"] >= 0.50
            and stream_reports["T4_NativeCompOOD"]["collision_diagnostics"]["P1..P6"]["eps_collision"] == 0.0
        ),
    }

    return {
        "protocol": "ALDD_v2_2_Gate2_G2_0_NativeProg_ReadOnly_Representability_Preflight",
        "paper1_files_modified": 0,
        "catalog_summary": {
            "n_templates": len(PROG_CATALOG),
            "n_ops": len(PROG_OPS),
            "n_actions": len(PROG_ACTIONS),
            "r4_off_templates": len(r4_off),
            "r4_on_templates": len(r4_on),
            "r4_on_breakdown": {
                "pure_and_nonmono": len(r4_on_pure_nonmono),
                "effectful_and_mono": len(r4_on_eff_mono),
                "effectful_and_nonmono": len(r4_on_eff_nonmono),
            },
            "semantic_groups": list(PROG_SEMANTIC_GROUP_NAMES),
            "stat_group_dims": list(PROG_STAT_GROUP_DIMS),
            "catalog_r4_lift_coverage": catalog_lift,
        },
        "concrete_native_witnesses": {
            "witness_1_partial_transfer": w1,
            "witness_2_novel_composition": w2,
            "witness_3_scope_conflict_revocation": w3,
        },
        "stream_representability_audit": stream_reports,
        "g2_0_checks": g2_0_checks,
        "g2_0_verdict": "G2_0_REPRESENTABILITY_AND_AUTHORITY_CLEARED" if all(g2_0_checks.values()) else "NO_GO",
        "frozen_g2_1_preregistration_contract": {
            "primary_candidate": "ALDD_DAG_LCAComputeOnly",
            "multi_generation_evidence_contract": "local_adjacent_evidence_with_explicit_ancestor_dedup",
            "node_likelihood": "conditional_bernoulli_logistic_laplace_over_R0_with_exact_outer_birthtime_specialist_mixture",
            "hard_pruning_authority": "NativeProgC0AuthorityAdapter (frozen Paper-1 build_prog_screener + signed CanonicalPredicate)",
            "mandatory_arms": [
                "ALDD_DAG_LCAComputeOnly",
                "ALDD_DAG",
                "Frozen_SignedPrior_plus_C0",
                "M10_Dynamic_Global",
                "K7b_FlatConceptIndexedModelBank",
                "K7c_FlatCompositionalIntentBank",
                "K7d_MultiHeadSameIntentFlatBank",
                "PositiveIntentBank",
                "K2_IndependentFlatReplay_LCAComputeOnly",
                "NoLearn_C0_RandomOrder",
                "NoLearn_C0_OriginalOrder",
            ],
            "modes": ["Reset", "Continual"],
            "primary_estimands": [
                "Continual Solve@B & verify_calls vs K7c, K7b, M10, Frozen_SignedPrior_plus_C0",
                "Continual-vs-Reset DiD Delta_reuse = (J_ALDD^cont - J_ALDD^reset) - (J_C^cont - J_C^reset)",
                "Isolated end-to-end wall-clock & real billing (abstract_interp + proof_check + cand_exec + verifier + struct_maint; K2 shadow disabled during wall timing!)",
            ],
            "hard_exit_rule": (
                "If ALDD_DAG_LCAComputeOnly ~= K7c_FlatCompositionalIntentBank and ~= K2_IndependentFlatReplay "
                "with no >=20% real end-to-end cost reduction at -0.5 pp NI, close the independent dynamic-DAG "
                "structural claim without further tuning."
            ),
        },
    }
