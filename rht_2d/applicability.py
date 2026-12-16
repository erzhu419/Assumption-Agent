"""Public structural evidence for historical execution, independent of outcomes at decision time."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Real

from .arenas.base import public_fields


@dataclass(frozen=True)
class ReuseOffer:
    role: str
    identity: str
    impl_digest: str
    scope: tuple
    source_deploy: str
    evidence_mode: str
    conflict_or_refuted: bool = False
    admission_ok: bool = True


@dataclass(frozen=True)
class GateDecision:
    allow: bool
    g_i: int
    A_i: bool
    H_pos: bool
    C_i: bool
    D_i: bool
    reasons: tuple[str, ...]
    self_certifying_active: bool = False


def replica_certified_from_row(row: dict) -> bool:
    """Read only settled evidence, using the same rule for execution and replay."""
    proof = row.get("decision_proof") or {}
    loss = row.get("decision_loss") or {}
    return bool(proof.get("replica_predicted_utility") is not None and row["passed"]
                and loss.get("coverage_loss") == 0.0 and loss.get("selector_loss") == 0.0)


def active_refs_from_row(row: dict, scope: tuple) -> list[ReuseOffer]:
    """Recover the producing implementations before any later repair or cache replacement."""
    refs = []
    evidence = row.get("decision_evidence") or {}
    identity = evidence.get("predicate_id")
    if identity:
        for receipt in reversed(row.get("receipts", ())):
            if (receipt["kind"] == "predicate" and receipt["passed"]
                    and receipt["subject_id"] == identity):
                refs.append(ReuseOffer("method", identity, receipt["code_digest"], scope, scope[1], "active"))
                break
    law_id, digest = evidence.get("law_id"), evidence.get("solver_digest")
    if law_id and digest:
        refs.append(ReuseOffer("registered_law", law_id, digest, scope, scope[1], "active"))

    # Support follows the solver digest across cache aliases. Older traces
    # retain the winning implementation even when the cache ID is absent.
    trial = next((event for event in row.get("dispatch_events", ())
                  if event.get("committed") and event.get("source_slot") == "proposed_trial"), None)
    cache_id = trial and (trial.get("trial_cache_id") or row.get("trial_cache_id"))
    if cache_id:
        digest = digest or trial.get("digest")
    if digest:
        refs.append(ReuseOffer("trial_cache", cache_id or digest, digest, scope, scope[1], "active"))
    return refs


def _record_lists(log) -> tuple[dict, ...]:
    """Fold nested blocks into the first record list on each public field path."""
    def record_list(value):
        return isinstance(value, (list, tuple)) and all(isinstance(r, dict) for r in value)

    def summarize(rows, path):
        arities = set()
        tags = Counter()
        nested = False

        def visit(value):
            nonlocal nested
            if isinstance(value, dict):
                if any(record_list(v) for v in value.values()):
                    nested = True
                    tags.update(v for v in value.values() if isinstance(v, str))
                for child in value.values():
                    visit(child)
            elif isinstance(value, (list, tuple)):
                if value and all(not isinstance(v, (dict, list, tuple)) for v in value):
                    arities.add(len(value))
                else:
                    for child in value:
                        visit(child)

        visit(rows)
        return {
            "path": path, "leaf_arities": tuple(sorted(arities)),
            "container_tag_parity": tuple(sorted((tag, n % 2) for tag, n in tags.items())),
            "has_nesting": nested,
        }

    def roots(value, path):
        if record_list(value):
            yield summarize(value, path)
        elif isinstance(value, dict):
            for name, child in sorted(value.items(), key=lambda pair: str(pair[0])):
                yield from roots(child, (*path, str(name)))

    return tuple(roots(log, ()))


def public_structural_signature(public_view: dict, *, host_passive_coverage: bool,
                                control_eligible: bool) -> dict:
    """Read a fixed whitelist of public data and detach all summaries."""
    view = public_fields(public_view)
    actions = view["available_actions"]
    maps = {}
    for name, values in sorted(view["coarse_features"].items(), key=lambda pair: str(pair[0])):
        if not isinstance(values, dict) or not all(isinstance(v, Real) for v in values.values()):
            continue
        normalized = {k if type(k) is int else str(k): v for k, v in values.items()}
        keys = tuple(sorted(normalized, key=lambda k: (isinstance(k, str), k)))
        nonzero = tuple(k for k in keys if normalized[k] != 0)
        maps[str(name)] = {
            "keys": keys, "nonzero_keys": nonzero, "all_zero": not nonzero,
            "nonzero_fraction": Fraction(len(nonzero), max(1, len(keys))),
            "support_cardinality": len(nonzero),
            "action_indexed": bool(actions) and set(values) == set(actions),
        }
    return {
        "numeric_maps": maps, "record_lists": _record_lists(view["raw_passive_log"]),
        "action_count": len(actions), "action_budget": int(view["action_budget"]),
        "deploy_mode": str(view["context"].get("deploy_mode", "")),
        "host_passive_coverage": bool(host_passive_coverage),
        "control_eligible": bool(control_eligible),
    }


@dataclass
class _MapSupport:
    nonzero: set = field(default_factory=set)
    ever_nonzero: bool = False
    all_nonzero: bool = True

    def observe(self, summary: dict) -> None:
        if summary["action_indexed"]:
            self.ever_nonzero |= not summary["all_zero"]
            self.all_nonzero &= not summary["all_zero"]
        else:
            self.nonzero.update(summary["nonzero_keys"])

    def admits(self, summary: dict) -> bool:
        if not summary["action_indexed"]:
            return self.nonzero.issuperset(summary["nonzero_keys"])
        # Action symbols are exchangeable. Only the zero vector is special.
        if summary["all_zero"]:
            return not (self.ever_nonzero and self.all_nonzero)
        return self.ever_nonzero


@dataclass
class _LogSupport:
    arities: set[int] = field(default_factory=set)
    parities: set[tuple] = field(default_factory=set)
    nesting: set[bool] = field(default_factory=set)


@dataclass
class _Support:
    evidence_modes: set[str] = field(default_factory=set)
    action_budgets: set[int] = field(default_factory=set)
    control_eligible: set[bool] = field(default_factory=set)
    maps: dict[str, _MapSupport] = field(default_factory=dict)
    logs: dict[tuple, _LogSupport] = field(default_factory=dict)
    passive_success_count: int = 0
    active_certified_count: int = 0
    active_uncertified_seen: bool = False

    @property
    def is_self_certifying_active(self) -> bool:
        return self.active_certified_count > 0 and not self.active_uncertified_seen

    def shifts(self, sig: dict):
        if sig["action_budget"] not in self.action_budgets:
            yield "unseen_action_budget"
        for name, summary in sig["numeric_maps"].items():
            if self.maps.get(name, _MapSupport()).admits(summary):
                continue
            if not summary["action_indexed"]:
                yield f"unseen_nonzero_key:{name}"
            elif summary["all_zero"]:
                yield f"lost_nonzero_invariant:{name}"
            else:
                yield f"lost_zero_invariant:{name}"
        for record in sig["record_lists"]:
            path = record["path"]
            prior = self.logs.get(path, _LogSupport())
            if not prior.arities.issuperset(record["leaf_arities"]):
                yield f"unseen_arity:{path}"
            if record["container_tag_parity"] not in prior.parities:
                yield f"unseen_tag_parity:{path}"
            if record["has_nesting"] not in prior.nesting:
                yield f"unseen_depth_class:{path}"


class ApplicabilityLedger:
    """Positive support by role, implementation and deployment scope, across cache aliases."""

    def __init__(self) -> None:
        self._history: dict[tuple, _Support] = {}
        self._deploy_active_certified: dict[str, int] = {}
        self._deploy_active_uncertified: set[str] = set()
        self._revoked_self_cert: set[tuple] = set()

    @staticmethod
    def _key(offer: ReuseOffer, sig: dict) -> tuple:
        return offer.role, offer.impl_digest, offer.scope, sig["deploy_mode"]

    def is_deploy_self_certifying_active(self, deploy_mode: str) -> bool:
        return (self._deploy_active_certified.get(deploy_mode, 0) > 0
                and deploy_mode not in self._deploy_active_uncertified)

    def is_self_certifying_key(self, offer: ReuseOffer, signature: dict) -> bool:
        prior = self.support(offer, signature)
        return bool(prior and prior.is_self_certifying_active
                    and self._key(offer, signature) not in self._revoked_self_cert)

    def has_active_only_support(self, offer: ReuseOffer, signature: dict) -> bool:
        prior = self.support(offer, signature)
        return bool(prior and "active" in prior.evidence_modes
                    and prior.evidence_modes.isdisjoint(("passive", "sealed_passive")))

    def _record_active(self, support: _Support, deploy: str, replica_certified: bool | None) -> None:
        if replica_certified is True:
            support.active_certified_count += 1
            self._deploy_active_certified[deploy] = self._deploy_active_certified.get(deploy, 0) + 1
        elif replica_certified is False:
            support.active_uncertified_seen = True
            self._deploy_active_uncertified.add(deploy)

    def record(self, offer: ReuseOffer, signature: dict, *, passed: bool, abstained: bool) -> None:
        if passed and not abstained:
            self.record_success(offer, signature)

    def record_committed(self, assets: list[ReuseOffer], signature: dict, *, passed: bool,
                         abstained: bool, replica_certified: bool | None = None) -> None:
        if not passed or abstained:
            return
        active = any(a.role == "registered_law" and a.evidence_mode == "active" for a in assets)
        for asset in assets:
            self.record_success(asset, signature, replica_certified=replica_certified)
            # A complete public predicate can also have supplied the inputs
            # to the winning active solve. The converse grants no passive proof.
            if active and asset.role == "method" and asset.evidence_mode == "passive":
                support = self._history[self._key(asset, signature)]
                support.evidence_modes.add("active")
                self._record_active(support, signature["deploy_mode"], replica_certified)

    def record_success(self, offer: ReuseOffer, signature: dict, *,
                       replica_certified: bool | None = None) -> None:
        key = self._key(offer, signature)
        if key not in self._history:
            self._history[key] = _Support(active_uncertified_seen=key in self._revoked_self_cert)
        support = self._history[key]
        support.evidence_modes.add(offer.evidence_mode)
        if offer.evidence_mode in ("passive", "sealed_passive"):
            support.passive_success_count += 1
        if offer.evidence_mode == "active":
            self._record_active(support, signature["deploy_mode"], replica_certified)
        support.action_budgets.add(signature["action_budget"])
        support.control_eligible.add(signature["control_eligible"])
        for name, summary in signature["numeric_maps"].items():
            support.maps.setdefault(name, _MapSupport()).observe(summary)
        for record in signature["record_lists"]:
            log = support.logs.setdefault(record["path"], _LogSupport())
            log.arities.update(record["leaf_arities"])
            log.parities.add(record["container_tag_parity"])
            log.nesting.add(record["has_nesting"])

    def record_active_failure(self, assets: list[ReuseOffer], signature: dict, *,
                              bridge_consistent: bool | None, coverage_loss: float | None,
                              selector_loss: float | None) -> None:
        if bridge_consistent is False:
            return
        if not ((coverage_loss is not None and coverage_loss > 0)
                or (selector_loss is not None and selector_loss > 0)):
            return
        self._deploy_active_uncertified.add(signature["deploy_mode"])
        for asset in assets:
            # A failed first use must revoke future certification without creating positive support.
            key = self._key(asset, signature)
            self._revoked_self_cert.add(key)
            prior = self._history.get(key)
            if prior is not None:
                prior.active_uncertified_seen = True

    def support(self, offer: ReuseOffer, signature: dict) -> _Support | None:
        return self._history.get(self._key(offer, signature))


def evaluate_applicability_gate(offer: ReuseOffer, current_sig: dict, ledger: ApplicabilityLedger,
                                *, admission_ok: bool, conflict_or_refuted: bool,
                                two_regime: bool = False) -> GateDecision:
    """Evaluate the four pre-decision signals without updating execution history."""
    prior = ledger.support(offer, current_sig)
    target_free = {"passive", "sealed_passive"}
    compatible = target_free if offer.evidence_mode in target_free else {offer.evidence_mode}
    admitted, conflict = bool(admission_ok), bool(conflict_or_refuted)
    same_deploy = offer.source_deploy in ("", current_sig["deploy_mode"])
    positive = bool(prior and same_deploy and prior.evidence_modes.intersection(compatible))
    missing_support = "no_compatible_success"
    self_certifying = False
    if two_regime:
        if offer.role == "promoted_passive" and positive and prior.passive_success_count < 2:
            positive = False
            missing_support = "insufficient_passive_confirmations"
        if offer.evidence_mode == "active" and same_deploy:
            if offer.role == "diagonal":
                if offer.source_deploy == current_sig["deploy_mode"] and bool(offer.source_deploy):
                    self_certifying = ledger.is_deploy_self_certifying_active(current_sig["deploy_mode"])
                    positive = positive or self_certifying
            elif positive:
                self_certifying = ledger.is_self_certifying_key(offer, current_sig)
    shifts = tuple(dict.fromkeys(prior.shifts(current_sig))) if prior else ()
    shift_blocks = bool(shifts) and not self_certifying
    reasons = []
    if not admitted:
        reasons.append("admission_denied")
    if not positive:
        reasons.append(missing_support)
    if conflict:
        reasons.append("conflict_or_refuted")
    if shift_blocks:
        reasons.extend(shifts)
    allow = admitted and positive and not conflict and not shift_blocks
    return GateDecision(allow, int(allow), admitted, positive, conflict, bool(shifts),
                        tuple(reasons), self_certifying)
