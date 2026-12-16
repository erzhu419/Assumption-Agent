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

    @staticmethod
    def _key(offer: ReuseOffer, sig: dict) -> tuple:
        return offer.role, offer.impl_digest, offer.scope, sig["deploy_mode"]

    def record(self, offer: ReuseOffer, signature: dict, *, passed: bool, abstained: bool) -> None:
        if passed and not abstained:
            self.record_success(offer, signature)

    def record_committed(self, assets: list[ReuseOffer], signature: dict, *, passed: bool,
                         abstained: bool) -> None:
        if not passed or abstained:
            return
        active = any(a.role == "registered_law" and a.evidence_mode == "active" for a in assets)
        for asset in assets:
            self.record_success(asset, signature)
            # A complete public predicate can also have supplied the inputs
            # to the winning active solve. The converse grants no passive proof.
            if active and asset.role == "method" and asset.evidence_mode == "passive":
                self._history[self._key(asset, signature)].evidence_modes.add("active")

    def record_success(self, offer: ReuseOffer, signature: dict) -> None:
        support = self._history.setdefault(self._key(offer, signature), _Support())
        support.evidence_modes.add(offer.evidence_mode)
        support.action_budgets.add(signature["action_budget"])
        support.control_eligible.add(signature["control_eligible"])
        for name, summary in signature["numeric_maps"].items():
            support.maps.setdefault(name, _MapSupport()).observe(summary)
        for record in signature["record_lists"]:
            log = support.logs.setdefault(record["path"], _LogSupport())
            log.arities.update(record["leaf_arities"])
            log.parities.add(record["container_tag_parity"])
            log.nesting.add(record["has_nesting"])

    def support(self, offer: ReuseOffer, signature: dict) -> _Support | None:
        return self._history.get(self._key(offer, signature))


def evaluate_applicability_gate(offer: ReuseOffer, current_sig: dict, ledger: ApplicabilityLedger,
                                *, admission_ok: bool, conflict_or_refuted: bool) -> GateDecision:
    """Evaluate the four pre-decision signals without updating execution history."""
    prior = ledger.support(offer, current_sig)
    target_free = {"passive", "sealed_passive"}
    compatible = target_free if offer.evidence_mode in target_free else {offer.evidence_mode}
    admitted, conflict = bool(admission_ok), bool(conflict_or_refuted)
    positive = bool(prior and offer.source_deploy in ("", current_sig["deploy_mode"])
                    and prior.evidence_modes.intersection(compatible))
    shifts = tuple(dict.fromkeys(prior.shifts(current_sig))) if prior else ()
    reasons = []
    if not admitted:
        reasons.append("admission_denied")
    if not positive:
        reasons.append("no_compatible_success")
    if conflict:
        reasons.append("conflict_or_refuted")
    allow = admitted and positive and not conflict and not shifts
    return GateDecision(allow, int(allow), admitted, positive, conflict, bool(shifts), (*reasons, *shifts))
