"""Domain-General Proof-Checked Refutation Screening Contract for Hegel Machine (C0 / C3).

Implements the exact checkable-refutation contract:
    screen(state, contract, candidate) -> RefutationVerdict(
        status="REFUTED" | "UNKNOWN",
        proof_kind=...,
        witness=...,
        dependencies=...,
        scope_key=...,
        semantic_version=...,
        screen_cpu_us=...,
    )

Soundness invariant (C0):
    verify_refutation_proof(state, contract, candidate, verdict) == True
      ==>  for EVERY legal parameter / completion theta in Theta_a:
           V_{contract}(state, Exec(candidate, theta)) == 0.

Design guarantees:
  1. ZERO heuristic thresholds or non-parametric RBF LOO bounds in permanent exclusion.
  2. Unrefuted candidates are strictly labeled the *unrefuted set* U_t (UNKNOWN is preserved).
  3. Dynamic GlobalTheoryState dependency & version binding: cache keys bind
     (candidate_ast_digest, operator_semantics, scope_key, dependencies_digest, contract_version,
     checker_version), so ANY mutation of obligations, scopes, shared ancestors, or contracts
     automatically invalidates stale cached proofs (zero stale-proof reuse!).
  4. Full CPU microsecond cost accounting (C_cert and C_proof_check tracked separately!).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

CHECKER_SEMANTIC_VERSION: str = "hegel_certified_screen_v1.0"


@dataclass(frozen=True)
class RefutationVerdict:
    status: Literal["REFUTED", "UNKNOWN"]
    proof_kind: str
    witness: Dict[str, Any]
    dependencies: Tuple[str, ...]
    scope_key: str
    semantic_version: str
    screen_cpu_us: float = 0.0
    check_cpu_us: float = 0.0
    cache_hit: bool = False

    @property
    def is_refuted(self) -> bool:
        return self.status == "REFUTED"


class ProofProvider(Protocol):
    """Domain-agnostic proof provider plugged into CertifiedRefutationScreener."""

    provider_id: str

    def dependency_digest(self, state: Any, contract: Any, candidate: Any) -> Tuple[str, Tuple[str, ...]]:
        """Return (scope_key, dependency_tokens) capturing ALL premises/obligations/versions read."""
        ...

    def screen(self, state: Any, contract: Any, candidate: Any) -> RefutationVerdict:
        """Attempt to construct a checkable actual-contract refutation proof, else return UNKNOWN."""
        ...

    def verify_proof(self, state: Any, contract: Any, candidate: Any, verdict: RefutationVerdict) -> bool:
        """Independently verify `verdict.witness` against actual contract semantics."""
        ...


def _stable_digest(deps_tuple: Tuple[str, ...], contract_version: str, sem_ver: str) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(contract_version.encode("utf-8"))
    h.update(b"|")
    h.update(sem_ver.encode("utf-8"))
    for tok in deps_tuple:
        h.update(b"|")
        h.update(tok.encode("utf-8"))
    return h.hexdigest()


@dataclass
class ScreeningCostLedger:
    cert_cpu_us: float = 0.0
    proof_check_cpu_us: float = 0.0
    screen_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    refuted_count: int = 0
    verified_refutations: int = 0
    invalidated_lookups: int = 0
    contract_version_invalidations: int = 0


class CertifiedRefutationScreener:
    """Domain-general screener wrapping one or more sound ProofProviders with:
      - Dependency-versioned dynamic cache (invalidates automatically when state/contract mutates),
      - Mandatory independent proof verification on every newly constructed REFUTED verdict,
      - Exact microsecond cost billing (C_cert + C_proof_check),
      - Step-scoped `screen_candidates` that precomputes immutable batch/obligation summaries once per step
        (discarded immediately when the step call returns — zero stale state!).
    """

    def __init__(
        self,
        providers: Tuple[ProofProvider, ...],
        *,
        verify_every_refutation: bool = True,
        enable_cache: bool = True,
    ) -> None:
        self.providers = providers
        self.verify_every_refutation = verify_every_refutation
        self.enable_cache = enable_cache
        self._cache: Dict[str, RefutationVerdict] = {}
        # Track last (dep_digest, contract_version) per (candidate_key, scope_key) to measure dynamic & premise invalidations!
        self._last_dep_by_cand_scope: Dict[Tuple[str, str], Tuple[str, str]] = {}
        self.costs = ScreeningCostLedger()

    def clear_cache(self) -> None:
        self._cache.clear()
        self._last_dep_by_cand_scope.clear()

    def screen_candidates(
        self,
        state: Any,
        contract: Any,
        candidates: Sequence[Any],
        *,
        digest_fn: Callable[[Any], str],
        contract_version: str,
    ) -> Dict[Any, RefutationVerdict]:
        """Screen a batch of candidates against a single immutable (state, contract) snapshot.
        Precomputes provider step summaries ONCE for this snapshot, bills 100% of prep + screening +
        verification time accurately, and discards step summaries on exit."""
        tp0 = time.perf_counter()
        step_ctxs: List[Any] = []
        for prov in self.providers:
            prep = getattr(prov, "prepare_step", None)
            step_ctxs.append(prep(state, contract) if prep is not None else None)
        prep_us = (time.perf_counter() - tp0) * 1e6
        self.costs.cert_cpu_us += prep_us

        step_dep_cache: Dict[Tuple[str, Tuple[str, ...]], str] = {}
        out: Dict[Any, RefutationVerdict] = {}
        for cand in candidates:
            out[cand] = self._screen_one(
                state,
                contract,
                cand,
                candidate_digest=digest_fn(cand),
                contract_version=contract_version,
                step_ctxs=step_ctxs,
                step_dep_cache=step_dep_cache,
            )
        return out

    def screen_candidate(
        self,
        state: Any,
        contract: Any,
        candidate: Any,
        *,
        candidate_digest: str,
        contract_version: str,
    ) -> RefutationVerdict:
        """Run all providers in sequence; return first verified REFUTED verdict or UNKNOWN."""
        return self._screen_one(
            state,
            contract,
            candidate,
            candidate_digest=candidate_digest,
            contract_version=contract_version,
            step_ctxs=None,
            step_dep_cache=None,
        )

    def _screen_one(
        self,
        state: Any,
        contract: Any,
        candidate: Any,
        *,
        candidate_digest: str,
        contract_version: str,
        step_ctxs: Optional[List[Any]],
        step_dep_cache: Optional[Dict[Tuple[str, Tuple[str, ...]], str]],
    ) -> RefutationVerdict:
        t0 = time.perf_counter()
        self.costs.screen_calls += 1

        # Build composite dependency digest across ALL providers BEFORE cache lookup so ANY premise change
        # immediately misses the cache (zero stale proof reuse!).
        scope_keys: List[str] = []
        dep_tokens: List[str] = []
        for idx, prov in enumerate(self.providers):
            sctx = None if step_ctxs is None else step_ctxs[idx]
            if sctx is not None and hasattr(prov, "dependency_digest_fast"):
                sk, deps = prov.dependency_digest_fast(sctx, candidate)
            else:
                sk, deps = prov.dependency_digest(state, contract, candidate)
            scope_keys.append(f"{prov.provider_id}:{sk}")
            dep_tokens.extend(deps)
        composite_scope = "|".join(scope_keys)
        deps_tuple = tuple(dep_tokens)
        if step_dep_cache is not None:
            dk = (composite_scope, deps_tuple)
            dep_digest = step_dep_cache.get(dk)
            if dep_digest is None:
                dep_digest = _stable_digest(deps_tuple, contract_version, CHECKER_SEMANTIC_VERSION)
                step_dep_cache[dk] = dep_digest
        else:
            dep_digest = _stable_digest(deps_tuple, contract_version, CHECKER_SEMANTIC_VERSION)

        cand_scope_key = (candidate_digest, composite_scope)
        prev = self._last_dep_by_cand_scope.get(cand_scope_key)
        if prev is not None:
            prev_dep, prev_cver = prev
            if prev_dep != dep_digest:
                self.costs.invalidated_lookups += 1
            if prev_cver != contract_version:
                self.costs.contract_version_invalidations += 1
        self._last_dep_by_cand_scope[cand_scope_key] = (dep_digest, contract_version)

        cache_key = f"{candidate_digest}|{composite_scope}|{dep_digest}"
        if self.enable_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            dt_us = (time.perf_counter() - t0) * 1e6
            self.costs.cert_cpu_us += dt_us
            self.costs.cache_hits += 1
            if cached.is_refuted:
                self.costs.refuted_count += 1
            return RefutationVerdict(
                status=cached.status,
                proof_kind=cached.proof_kind,
                witness=deepcopy(cached.witness),
                dependencies=cached.dependencies,
                scope_key=cached.scope_key,
                semantic_version=cached.semantic_version,
                screen_cpu_us=dt_us,
                check_cpu_us=0.0,
                cache_hit=True,
            )

        self.costs.cache_misses += 1
        final_verdict: Optional[RefutationVerdict] = None
        total_check_us = 0.0

        for idx, prov in enumerate(self.providers):
            sctx = None if step_ctxs is None else step_ctxs[idx]
            if sctx is not None and hasattr(prov, "screen_fast"):
                v = prov.screen_fast(sctx, candidate)
            else:
                v = prov.screen(state, contract, candidate)
            if v.is_refuted:
                if self.verify_every_refutation:
                    tc0 = time.perf_counter()
                    ok = prov.verify_proof(state, contract, candidate, v)
                    check_us = (time.perf_counter() - tc0) * 1e6
                    total_check_us += check_us
                    self.costs.proof_check_cpu_us += check_us
                    if not ok:
                        # Soundness fail-safe: an unverified proof NEVER refutes!
                        continue
                    self.costs.verified_refutations += 1
                final_verdict = v
                break

        dt_us = (time.perf_counter() - t0) * 1e6
        cert_only_us = max(0.0, dt_us - total_check_us)
        self.costs.cert_cpu_us += cert_only_us

        if final_verdict is None:
            out = RefutationVerdict(
                status="UNKNOWN",
                proof_kind="none",
                witness={},
                dependencies=deps_tuple,
                scope_key=composite_scope,
                semantic_version=CHECKER_SEMANTIC_VERSION,
                screen_cpu_us=cert_only_us,
                check_cpu_us=total_check_us,
                cache_hit=False,
            )
        else:
            self.costs.refuted_count += 1
            out = RefutationVerdict(
                status="REFUTED",
                proof_kind=final_verdict.proof_kind,
                witness=final_verdict.witness,
                dependencies=deps_tuple,
                scope_key=composite_scope,
                semantic_version=CHECKER_SEMANTIC_VERSION,
                screen_cpu_us=cert_only_us,
                check_cpu_us=total_check_us,
                cache_hit=False,
            )

        if self.enable_cache:
            self._cache[cache_key] = RefutationVerdict(
                status=out.status,
                proof_kind=out.proof_kind,
                witness=deepcopy(out.witness),
                dependencies=out.dependencies,
                scope_key=out.scope_key,
                semantic_version=out.semantic_version,
                screen_cpu_us=out.screen_cpu_us,
                check_cpu_us=out.check_cpu_us,
                cache_hit=False,
            )
        return out
