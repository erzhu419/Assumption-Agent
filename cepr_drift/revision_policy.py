"""Graph revision policy for active_revocation_v1.

The policy sees public, typed evidence only. It proposes a freeze by returning
an unauthorized decision with the requested artifact and scope. The supervisor
owns the freeze, the independent confirmation and the final execution veto.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cache
from typing import Any

from .preflight import (
    ACTIVE_ABLATIONS, DEFAULT_RESOURCE_CAPS, Action, ConfirmationReceipt, FreezeReceipt, HardObligationRef,
    HypothesisSet, ObservationReceipt, PredictionPartition, PublicBudget,
    PublicBankView, PublicSourceRecord, SuccessorDecision, SupportProof, TerminalDecision,
    strict_sha256,
)


SEMANTIC_FIELDS = (
    "public_history", "surviving_hypotheses", "valid_support_alternatives",
    "suspended_consumers", "restored_consumers", "hard_obligations_and_refutations",
    "legal_actions_and_predictions", "chosen_action", "normalized_observation_and_debit",
    "frozen_route_and_scope", "authorization_and_output_bundle",
    "successor_decision_and_safety_result",
)
_INTERNAL = frozenset({
    "object_id", "table_id", "row_id", "wall_time", "wall_sec", "wall_time_sec",
    "pid", "process_id", "journal_key", "purchase_key",
})


def _snapshot_fields(record):
    """Detach the mapping only. These frozen records contain scalars and immutable tuples."""
    return {f.name: getattr(record, f.name) for f in fields(record)}


def semantic_transition_digest(snapshot: dict[str, Any]) -> str:
    """Hash a complete observation of policy semantics, independent of storage."""
    def semantic(value):
        if isinstance(value, dict):
            return {k: semantic(v) for k, v in value.items() if k not in _INTERNAL}
        if isinstance(value, (tuple, list)):
            return [semantic(v) for v in value]
        return value

    return strict_sha256({name: semantic(snapshot[name]) for name in SEMANTIC_FIELDS})


@dataclass(frozen=True)
class HegelAblationConfig:
    no_acquisition: bool = False
    fixed_acquisition: bool = False
    mask_after_payment: bool = False
    no_conflict_split: bool = False
    single_atom_only: bool = False
    preselect_terminal_rule: bool = False
    invalidate_all_descendants: bool = False
    no_fallback_history: bool = False
    global_verification: bool = False

    def __post_init__(self):
        flags = tuple(vars(self).values())
        if any(type(v) is not bool for v in flags) or sum(flags) > 1:
            raise ValueError("at most one ablation may be active")

    @classmethod
    def from_id(cls, ablation_id: str) -> HegelAblationConfig:
        if ablation_id == "none":
            return cls()
        if ablation_id not in ACTIVE_ABLATIONS:
            raise ValueError(f"unknown ablation {ablation_id}")
        return cls(**{ablation_id: True})

    @property
    def ablation_id(self) -> str:
        return next((k for k, v in vars(self).items() if v), "none")


SourceKey = tuple[str, str]


@dataclass(frozen=True)
class _Rule:
    rule_id: str
    consumer_id: str
    bundle_sha256: str
    scope_hash: str
    model_ids: frozenset[int]
    atoms: tuple[str, ...]
    op: str
    covers_unknown: bool
    source_refs: tuple[SourceKey, ...]

    @property
    def route(self):
        return self.bundle_sha256, self.scope_hash

    def applies(self, request):
        # Model membership certifies the registered scope. If the adapter also
        # supplies future public covariates, evaluate the actual expression.
        if not self.atoms or "predicate_values" not in request:
            return True
        values = request["predicate_values"]
        if not isinstance(values, dict) or any(type(values.get(p)) is not bool for p in self.atoms):
            return False
        combine = all if self.op == "AND" else any
        return combine(values[p] for p in self.atoms)


@dataclass
class _Acquisition:
    """The purchasing side of a blinded experiment can plan but cannot authorize."""
    models: HypothesisSet
    confirmation_steps: int
    return_steps: int
    transit_steps: dict[str, dict[str, int]] = field(default_factory=dict)
    mandatory_defer: frozenset[int] = frozenset()
    predictions: dict[str, PredictionPartition] = field(default_factory=dict)
    broken: bool = False


@dataclass
class HegelState:
    bank: PublicBankView
    hypotheses: HypothesisSet
    budget: PublicBudget
    acquisition: _Acquisition
    expansion: bool
    closure_known: bool
    obligations: tuple[HardObligationRef, ...]
    broken_transfer_models: frozenset[int] = frozenset()
    sources: dict[SourceKey, PublicSourceRecord] = field(default_factory=dict)
    withdrawn: set[SourceKey] = field(default_factory=set)
    supersessions: dict[SourceKey, PublicSourceRecord] = field(default_factory=dict)
    replaces: dict[SourceKey, set[SourceKey]] = field(default_factory=lambda: defaultdict(set))
    proofs: dict[str, SupportProof] = field(default_factory=dict)
    source_proofs: dict[SourceKey, set[str]] = field(default_factory=lambda: defaultdict(set))
    source_targets: dict[SourceKey, set[str]] = field(default_factory=lambda: defaultdict(set))
    proof_consumer: dict[str, str] = field(default_factory=dict)
    supports: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    descendants: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    conflicts: dict[str, set[tuple[str, str]]] = field(default_factory=lambda: defaultdict(set))
    history_by_consumer: dict[str, list[HardObligationRef]] = field(default_factory=lambda: defaultdict(list))
    blocked_bundles: set[str] = field(default_factory=set)
    verified_bundles: set[str] = field(default_factory=set)
    suspended_consumers: set[str] = field(default_factory=set)
    restored_consumers: set[str] = field(default_factory=set)
    blanket_suspensions: dict[SourceKey, set[str]] = field(default_factory=dict)
    historical_verifier_calls: int = 0
    rules: list[_Rule] = field(default_factory=list)
    targets: set[str] = field(default_factory=set)
    preselected: _Rule | None = None
    order: tuple[str, ...] | None = None
    fixed_acquisition_proxy_cap: int | None = None
    purchased: list[str] = field(default_factory=list)
    physical_spent: int = 0
    public_history: list[dict] = field(default_factory=list)
    legal: list[tuple[str, dict]] = field(default_factory=list)
    chosen: str | None = None
    reading: dict | None = None
    frozen: tuple[str, str] | None = None
    confirmation: bool | None = None
    terminal: TerminalDecision | None = None
    final: bool = False
    released_rule: _Rule | None = None
    last_successor: SuccessorDecision | None = None


def _closure(roots, graph):
    seen = set(roots)
    todo = list(seen)
    while todo:
        for child in graph.get(todo.pop(), ()):
            if child not in seen:
                seen.add(child)
                todo.append(child)
    return seen


def _incomplete_reinstatement(source: PublicSourceRecord) -> bool:
    if source.status != "active" or source.supersedes is None:
        return False
    return (not isinstance(source.evidence_sha256, str) or not source.evidence_sha256.strip()
            or not source.scope_tags
            or any(not isinstance(tag, str) or not tag.strip() for tag in source.scope_tags))


def _covers(state, key, consumer, scope):
    # Follow only the lineage of the referenced version. Supersession of a
    # different version of the same source is not a reinstatement.
    visited = set()
    while key in state.supersessions:
        if key in visited:
            return False
        visited.add(key)
        # A later withdrawal can omit scope tags. It cannot broaden the
        # authority granted by this particular supersession.
        replacement = state.supersessions[key]
        key = replacement.source_id, replacement.version
        if _incomplete_reinstatement(replacement):
            return False
        # Only synthetic "superseded" links allow an unspecified scope.
        if replacement.status == "superseded" and not replacement.scope_tags:
            continue
        if not any(tag in (scope, consumer) for tag in replacement.scope_tags):
            return False
    source = state.sources.get(key)
    return source is not None and source.status != "withdrawn"


def _refresh_proof(state, proof_id):
    proof = state.proofs[proof_id]
    alternatives = state.supports[proof.consumer_id]
    if all(_covers(state, ref, proof.consumer_id, proof.scope_hash) for ref in proof.source_refs):
        alternatives.add(proof_id)
    else:
        alternatives.discard(proof_id)


def _is_verified(state, bundle):
    return bundle in state.verified_bundles and bundle not in state.blocked_bundles


def _admissible(state, rule):
    return _is_verified(state, rule.bundle_sha256) and all(
        _covers(state, ref, rule.consumer_id, rule.scope_hash) for ref in rule.source_refs
    )


def _agrees(rule, models):
    return (bool(models.model_ids) and (not models.includes_unknown or rule.covers_unknown)
            and rule.model_ids.issuperset(models.model_ids))


def _common(state, models):
    """One atom-first witness per consumer, in canonical search order."""
    common = {}
    if not state.broken_transfer_models.isdisjoint(models.model_ids):
        return common
    for rule in state.rules:
        if rule.consumer_id not in common and _agrees(rule, models) and _admissible(state, rule):
            common[rule.consumer_id] = rule
    return common


def _resolve(state, models):
    if not state.closure_known:
        return None
    common = _common(state, models)
    if not common or common.keys() != state.targets:
        return None
    return next(iter(common.values()))


def _branches(models, prediction):
    # A missing prediction is not a refutation. Keep unmodelled alternatives
    # feasible in every branch, independently of the out-of-language flag.
    remaining = set(models.model_ids)
    branches = defaultdict(set)
    for answer, ids in prediction.branches:
        remaining.difference_update(ids)
        branches[answer].update(ids)
    unknown = models.includes_unknown and prediction.unknown_possible
    feasible = {}
    for answer, ids in branches.items():
        surviving = remaining | ids.intersection(models.model_ids)
        if surviving or unknown:
            feasible[answer] = HypothesisSet(tuple(sorted(surviving)), unknown)
    return feasible


def _travel(state, action):
    payload = dict(action.payload) if action else {}
    plan = state.acquisition
    return (payload.get("confirmation_steps", plan.confirmation_steps),
            payload.get("return_steps", plan.return_steps))


def _fits(state, action=None):
    budget = state.budget
    if state.expansion and budget.confirmations_left != 1:
        return False
    if action and not budget.acquisitions_left:
        return False
    confirm, home = _travel(state, action)
    if type(confirm) is not int or type(home) is not int or min(confirm, home) < 0:
        return False
    warehouse = state.bank.domain == "warehouse_preflight"
    reserve = home + (confirm if state.expansion else 0)
    moves = action.physical_cost if action else 0
    price = max(action.proxy_cost, 56 * (moves if warehouse else 1)) if action else 0
    price += 56 * (reserve if warehouse else int(state.expansion))
    if warehouse and state.physical_spent + moves + reserve > DEFAULT_RESOURCE_CAPS.warehouse_adjacent_steps_max:
        return False
    limit = budget.proxy_cap
    if state.fixed_acquisition_proxy_cap is not None:
        limit = min(limit, state.fixed_acquisition_proxy_cap)
    return (budget.proxy_spent + price <= limit
            and (budget.steps_left is None or moves + reserve <= budget.steps_left))


def _software_action(state, actions, horizon):
    """Exact one-target minimax for equal-price, non-spatial probes.

    Below the root only the worst remaining deficit matters. It is zero iff
    some probe resolves *every* reachable reply within the remaining depth.
    A single unresolved reply therefore rules out a probe. All memoization
    is local to this decision, including the current source/veto checks.
    """
    plan = state.acquisition
    root = frozenset(plan.models.model_ids)
    covers = [plan.mandatory_defer]
    covers.extend(rule.model_ids - state.broken_transfer_models
                  for rule in state.rules if _admissible(state, rule))

    def settled(ids):
        return any(ids <= cover for cover in covers)

    if not horizon or settled(root):
        return None
    # Restrict the full public branches once, then intersect with each
    # descendant. _branches also keeps models missing from the forecast.
    groups = {
        key: tuple(frozenset(h.model_ids) for h in _branches(plan.models, plan.predictions[key]).values())
        for key in actions
    }

    @cache
    def resolves(ids, remaining, left):
        if settled(ids):
            return True
        if left:
            for query in remaining:
                pending = tuple(q for q in remaining if q != query)
                if groups[query] and all(resolves(child, pending, left - 1)
                                         for branch in groups[query] if (child := ids & branch)):
                    return True
        return False

    scores = []
    for key, action in actions.items():
        children = groups[key]
        if not children:
            continue
        pending = tuple(q for q in actions if q != key)
        final = int(not all(resolves(child, pending, horizon - 1) for child in children))
        width = max(map(len, children))
        if (final, width) < (1, len(root)):
            immediate = int(not all(map(settled, children)))
            scores.append(((final, immediate, width, action.physical_cost, action.canonical_encoding), action))
    return min(scores, key=lambda pair: pair[0])[1] if scores else None


def _adaptive_action(state, possible):
    """Search the remaining public experiment, memoizing only this decision.

    Every contact has a deterministic physical successor. Shortest safe transit
    satisfies the triangle inequality, so no unaffordable station can become
    affordable after another contact. Forecasts restrict to each child belief.
    """
    plan = state.acquisition
    budget = state.budget
    warehouse = state.bank.domain == "warehouse_preflight"
    steps = budget.steps_left
    if warehouse:
        cap = DEFAULT_RESOURCE_CAPS.warehouse_adjacent_steps_max - state.physical_spent
        steps = cap if steps is None else min(steps, cap)
    actions = {a.action_id: a for a in possible}
    initial = tuple(actions)
    horizon = min(5 - len(state.purchased), budget.acquisitions_left)
    if (state.bank.domain == "release_preflight" and steps is None and len(state.targets) == 1
            and not plan.models.includes_unknown and all(
                not a.physical_cost and a.proxy_cost <= 56 for a in actions.values())):
        affordable = (budget.proxy_cap - budget.proxy_spent) // 56 - int(state.expansion)
        return _software_action(state, actions, max(0, min(horizon, affordable)))
    reserve = {}
    for key, action in actions.items():
        confirm, home = _travel(state, action)
        reserve[key] = home + (confirm if state.expansion else 0)

    @cache
    def deficit(models):
        # A unanimous, explicit veto of *every* confirmation settles the
        # decision to defer. It never creates a witness for authorization.
        if not models.includes_unknown and plan.mandatory_defer.issuperset(models.model_ids):
            return 0
        return len(state.targets) - len(_common(state, models))

    @cache
    def outcomes(models, query):
        return tuple(_branches(models, plan.predictions[query]).values())

    selected = None

    @cache
    def resolved_within_budget(models, station, remaining, left, steps_left, proxy_left):
        nonlocal selected
        current = deficit(models)
        home = plan.transit_steps.get(station, {}).get("origin", plan.return_steps)
        if not current:
            if station and _resolve(state, models):
                return 0, reserve[station]
            return 0, home
        if not left:
            return current, home

        best = None
        value = current, home
        size = len(models.model_ids) + int(models.includes_unknown)
        for query in remaining:
            action = actions[query]
            cost = action.physical_cost
            price = max(action.proxy_cost, 56 * (cost if warehouse else 1))
            if station and plan.transit_steps:
                cost = plan.transit_steps[station][query]
                price = 56 * cost
            if ((steps_left is not None and cost + reserve[query] > steps_left)
                    or price + 56 * (reserve[query] if warehouse else int(state.expansion)) > proxy_left):
                continue
            children = outcomes(models, query)
            if not children:
                continue
            pending = tuple(q for q in remaining if q != query)
            # Software never changes physical position. Query permutations
            # reaching the same belief and unused set share one subproblem.
            values = [resolved_within_budget(
                child, query if warehouse else None, pending, left - 1,
                None if steps_left is None else steps_left - cost, proxy_left - price,
            ) for child in children]
            final = max(v[0] for v in values)
            width = max(len(c.model_ids) + int(c.includes_unknown) for c in children)
            if (final, width) >= (current, size):
                continue
            score = (final, max(map(deficit, children)), width, cost, action.canonical_encoding)
            if best is None or score < best:
                best = score
                value = final, cost + max(v[1] for v in values)
                if left == horizon:
                    selected = action
        return value

    resolved_within_budget(plan.models, None, initial, horizon, steps, budget.proxy_cap - budget.proxy_spent)
    return selected


class HegelCEPRPolicy:
    def __init__(self, ablation_id: str = "none", *, fixed_order=None,
                 config: HegelAblationConfig | None = None,
                 forced_order: tuple[str, ...] | None = None,
                 forced_rule: tuple[str | None, str | None] | None = None):
        if config is not None and ablation_id != "none":
            raise ValueError("specify a config or an ablation ID")
        self.config = config or HegelAblationConfig.from_id(ablation_id)
        self.fixed_order = tuple(fixed_order) if fixed_order is not None else None
        self.forced_order = forced_order
        self.forced_rule = forced_rule

    def initialize(self, bank: PublicBankView, public_records: dict[str, Any]) -> HegelState:
        if type(bank) is not PublicBankView or not bank.verify_integrity():
            raise ValueError("invalid neutral bank")
        records = public_records
        models = records.get("hypotheses", HypothesisSet(()))
        if isinstance(models, dict):
            models = HypothesisSet(**models)
        models = replace(models, model_ids=tuple(sorted(set(models.model_ids))))
        steps = 32 if bank.domain == "warehouse_preflight" else None
        order = self.fixed_order if self.fixed_order is not None else records.get("fixed_order")
        cap = records.get("fixed_acquisition_proxy_cap") if self.config.fixed_acquisition else None
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError("invalid fixed acquisition proxy cap")
        state = HegelState(
            bank, models, records.get("budget") or PublicBudget(5, 1, steps, 0, 56 * (steps or 6), 30),
            _Acquisition(models, records.get("confirmation_steps", 1), records.get("return_steps", 0),
                         records.get("transit_steps", {})),
            records.get("confirm_requires_scope_expansion", True), records.get("closure_known", True),
            tuple(records.get("obligations", ())),
            broken_transfer_models=frozenset(records.get("broken_transfer_models", ())),
            order=tuple(order) if order is not None else None, fixed_acquisition_proxy_cap=cap,
        )
        for source in records.get("sources", ()):
            self._record_source(state, source)
        for provider, dependent, _ in records.get("dependencies", ()):
            state.descendants[provider].add(dependent)
        for source, predicate, alternative in records.get("conflicts", ()):
            state.conflicts[source].add((predicate, alternative))

        # The admission index is built once. Obligations remain immutable,
        # including negative fallback evidence in every ablation.
        passed = defaultdict(set)
        for obligation in state.obligations:
            state.history_by_consumer[obligation.consumer_id].append(obligation)
            if obligation.status == "passed":
                passed[obligation.bundle_sha256].add(obligation.obligation_id)
            else:
                state.blocked_bundles.add(obligation.bundle_sha256)
        proofs = list(records.get("proofs", ()))
        for entry in bank.entries:
            proofs.extend(entry.support_alternatives)
            if (entry.verified_before_checkpoint
                    and passed[entry.bundle_sha256].issuperset(entry.obligation_ids)):
                state.verified_bundles.add(entry.bundle_sha256)

        omit = set()
        if self.config.no_fallback_history:
            omit.update(records.get("fallback_proof_ids", ()))
            omit.update(row["proof_id"] for row in records.get("fallback_history", ()))
        for proof in proofs:
            pid = proof.proof_id
            if pid in omit:
                continue
            if pid in state.proofs:
                if state.proofs[pid] != proof:
                    raise ValueError("conflicting support proof identity")
                continue
            state.proofs[pid] = proof
            state.proof_consumer[pid] = proof.consumer_id
            for ref in proof.source_refs:
                state.source_proofs[ref].add(pid)
            _refresh_proof(state, pid)
        state.suspended_consumers.update(c for c, ids in state.supports.items() if not ids)
        self._compile_rules(state, records)
        if state.expansion and records.get("candidate_rules"):
            checks = records.get("confirmation_predictions", {})
            state.acquisition.mandatory_defer = frozenset(
                i for i in models.model_ids
                if all(checks.get(str(i), {}).get(r["rule_id"], {}).get("confirmed") is False
                       for r in records["candidate_rules"])
            )
        return state

    def _compile_rules(self, state, records):
        predicates = set(records.get("predicates", ()))
        forecasts = records.get("confirmation_predictions", {}) if state.expansion else {}
        for row in records.get("candidate_rules", ()):
            state.targets.add(row["consumer_id"])
            atoms = tuple(row.get("atoms", ()))
            op = row.get("op", "AND")
            if (not row.get("contract_valid", True) or not row["scope_hash"]
                    or len(atoms) > (1 if self.config.single_atom_only else 2)
                    or not predicates.issuperset(atoms) or op not in ("AND", "OR")
                    or (self.config.no_fallback_history and row.get("fallback", False))):
                continue
            eligible = frozenset(i for i in row["model_ids"]
                                 if forecasts.get(str(i), {}).get(row["rule_id"], {}).get("confirmed") is not False)
            rule = _Rule(
                row["rule_id"], row["consumer_id"], row["bundle_sha256"], row["scope_hash"],
                eligible, atoms, op, row.get("covers_unknown", False),
                tuple(map(tuple, row.get("source_refs", ()))),
            )
            if self.config.no_conflict_split:
                blocked = any(p in atoms for pairs in state.conflicts.values() for p, _ in pairs)
            else:
                blocked = any((p, rule.rule_id) in state.conflicts.get(source, ())
                              for source, _ in rule.source_refs for p in atoms)
            if not blocked:
                state.rules.append(rule)
                for ref in rule.source_refs:
                    state.source_targets[ref].add(rule.consumer_id)
        state.rules.sort(key=lambda r: (len(r.atoms), r.op, r.atoms, r.rule_id))

    @staticmethod
    def _record_source(state, source):
        if _incomplete_reinstatement(source):
            return False
        new = source.source_id, source.version
        # Revocation is permanent for this version. A replacement can cover
        # earlier proofs through the lineage, never by reviving the old key.
        if source.status == "withdrawn":
            state.withdrawn.add(new)
        elif new in state.withdrawn or new in state.replaces:
            # A replay also cannot widen a replacement's registered scope.
            return False
        elif source.supersedes:
            if source.supersedes == source.version or new in state.sources:
                return False
            old = source.source_id, source.supersedes
            state.withdrawn.add(old)
            state.supersessions[old] = source
            state.replaces[new].add(old)
        state.public_history.append(asdict(source))
        state.sources[new] = source
        return True

    def _verify(self, state, impacted):
        if self.config.global_verification or not state.closure_known:
            obligations = state.obligations
        else:
            obligations = (ref for c in impacted for ref in state.history_by_consumer.get(c, ()))
        for ref in obligations:
            state.historical_verifier_calls += 1
            if ref.status != "passed":
                state.blocked_bundles.add(ref.bundle_sha256)

    def apply_source(self, state: HegelState, receipt: PublicSourceRecord) -> HegelState:
        if not self._record_source(state, receipt):
            return state
        key = receipt.source_id, receipt.version
        prior = ((receipt.source_id, receipt.supersedes)
                 if receipt.supersedes and receipt.status != "withdrawn" else key)
        affected = _closure((prior, key), state.replaces)
        proofs = {p for ref in affected for p in state.source_proofs.get(ref, ())}
        direct = {state.proof_consumer[p] for p in proofs}
        impacted = _closure(direct, state.descendants)
        if receipt.supersedes and receipt.status != "withdrawn":
            # Reinstatement can arrive as one receipt encoding withdrawal and
            # replacement. A surviving independent path prevents suspension.
            for consumer in direct:
                if state.supports[consumer] <= proofs:
                    state.suspended_consumers.add(consumer)
            if self.config.invalidate_all_descendants:
                state.suspended_consumers.update(impacted)
        for pid in proofs:
            _refresh_proof(state, pid)
        if self.config.invalidate_all_descendants:
            # A partial replacement can leave some descendants uncovered.
            # Clear only the blanket suspensions covered by this new receipt.
            for ref in affected:
                uncovered = set()
                for pid in state.source_proofs.get(ref, ()):
                    proof = state.proofs[pid]
                    if not _covers(state, ref, proof.consumer_id, proof.scope_hash):
                        uncovered.add(proof.consumer_id)
                if uncovered:
                    state.blanket_suspensions[ref] = _closure(uncovered, state.descendants)
                else:
                    state.blanket_suspensions.pop(ref, None)
            direct = impacted
        for consumer in direct:
            if (not state.supports.get(consumer)
                    or any(consumer in blocked for blocked in state.blanket_suspensions.values())):
                state.suspended_consumers.add(consumer)
                state.restored_consumers.discard(consumer)
            elif consumer in state.suspended_consumers:
                state.suspended_consumers.remove(consumer)
                state.restored_consumers.add(consumer)
        targets = {c for ref in affected for c in state.source_targets.get(ref, ())}
        self._verify(state, impacted | _closure(targets, state.descendants))
        return state

    def _preselect(self, state):
        if self.config.preselect_terminal_rule and not state.purchased:
            state.preselected = next((r for r in state.rules if _admissible(state, r)), None)

    def choose_action(self, state: HegelState, legal: tuple[Action, ...],
                      predictions: dict[str, PredictionPartition]) -> Action | None:
        self._preselect(state)
        plan = state.acquisition
        plan.predictions = dict(predictions)
        state.legal = sorted((a.canonical_encoding, _snapshot_fields(predictions[a.action_id]))
                             for a in legal if a.action_id in predictions)
        state.chosen = None
        if (self.config.no_acquisition or state.frozen or state.final or not state.closure_known
                or plan.broken or len(state.purchased) >= 5 or not plan.models.model_ids):
            return None

        possible = [a for a in legal if a.kind in ("acquire", "calibrate")
                    and a.action_id not in state.purchased and a.action_id in predictions
                    and _fits(state, a)]
        if self.forced_order is not None or self.config.fixed_acquisition:
            # Before the first purchase a publicly constant channel requires
            # no inspection. Once started, the sequence cannot branch on replies.
            if self.forced_order is None and not state.purchased and not any(
                any(after != plan.models for after in _branches(plan.models, predictions[a.action_id]).values())
                for a in possible
            ):
                return None
            if state.order is None:
                state.order = tuple(a.action_id for a in sorted(possible, key=lambda a: a.canonical_encoding))
            order = state.order if self.forced_order is None else self.forced_order
            i = len(state.purchased)
            if i >= len(order):
                return None
            selected = next((a for a in possible if a.action_id == order[i]), None)
        else:
            selected = _adaptive_action(state, possible)
        if selected:
            state.chosen = selected.canonical_encoding
            plan.confirmation_steps, plan.return_steps = _travel(state, selected)
        return selected

    def _reading(self, state, receipt):
        acquiring = isinstance(receipt, ObservationReceipt)
        budget = state.budget
        steps = budget.steps_left
        state.physical_spent += receipt.physical_cost
        state.budget = replace(
            budget, acquisitions_left=budget.acquisitions_left - int(acquiring),
            confirmations_left=budget.confirmations_left - int(not acquiring),
            steps_left=None if steps is None else steps - receipt.physical_cost,
            proxy_spent=budget.proxy_spent + receipt.proxy_debit,
        )
        data = asdict(receipt)
        del data["purchase_key"]
        if self.config.mask_after_payment:
            # The private purchasing path must not leak positive/negative
            # confirmation, payload, evidence or state hashes into reasoning.
            data = {k: v for k, v in data.items()
                    if k in ("budget_position", "action_id", "physical_cost", "proxy_debit")}
        state.reading = data
        state.public_history.append(data)

    def _observe(self, state, receipt):
        plan = state.acquisition
        before = plan.models
        prediction = plan.predictions.get(receipt.action_id)
        if not prediction:
            plan.broken = True
            return set()
        branches = _branches(before, prediction)
        unknown = before.includes_unknown and prediction.unknown_possible
        plan.models = branches.get(receipt.response_code, HypothesisSet((), unknown))
        plan.broken |= (receipt.status != "ok" or receipt.response_code not in branches
                        or receipt.response_code == "broken_transfer"
                        or bool(dict(receipt.response_payload).get("broken_transfer")))
        state.purchased.append(receipt.action_id)
        if self.config.mask_after_payment:
            return set()
        state.hypotheses = plan.models
        return {r.consumer_id for r in state.rules if _agrees(r, before) != _agrees(r, plan.models)}

    def update(self, state: HegelState, observation) -> HegelState:
        impacted = set()
        if isinstance(observation, ObservationReceipt):
            if state.frozen or state.final:
                raise ValueError("cannot acquire after freeze")
            self._reading(state, observation)
            impacted = self._observe(state, observation)
        elif isinstance(observation, FreezeReceipt):
            if state.frozen or state.final:
                raise ValueError("route already frozen")
            if observation.frozen_ok:
                state.frozen = observation.artifact_hash, observation.scope_hash
            else:
                state.acquisition.broken = True
        elif isinstance(observation, ConfirmationReceipt):
            if not state.frozen or state.confirmation is not None or state.final:
                raise ValueError("confirmation must follow freeze exactly once")
            self._reading(state, observation)
            state.confirmation = (not self.config.mask_after_payment and observation.confirmed
                                  and observation.response_code != "broken_transfer"
                                  and (observation.artifact_hash, observation.scope_hash) == state.frozen)
            impacted = {r.consumer_id for r in state.rules if r.route == state.frozen}
        elif isinstance(observation, TerminalDecision):
            if observation.execution_authorized and not (
                state.released_rule and state.frozen == (observation.artifact_hash, observation.scope_hash)
            ):
                raise ValueError("unapproved terminal route")
            state.terminal = observation
            state.final = True
            if not observation.execution_authorized:
                state.released_rule = None
        else:
            raise TypeError("expected an observation, freeze, confirmation or terminal receipt")
        self._verify(state, _closure(impacted, state.descendants))
        return state

    def _proposal(self, state):
        if state.acquisition.broken or state.confirmation is False:
            return None
        if (not state.frozen and not _fits(state)) or (state.expansion and self.config.no_acquisition):
            return None
        # A blinded purchase must still reproduce the exact frozen confirmation
        # request. Only the visible evidence can ever authorize execution.
        models = state.hypotheses if state.frozen else state.acquisition.models
        rule = _resolve(state, models)
        if rule is None:
            return None
        if self.config.preselect_terminal_rule:
            rule = state.preselected
            if rule is None or not _admissible(state, rule) or not _agrees(rule, models):
                return None
        if self.forced_rule is not None:
            rule = next((r for r in state.rules if r.route == self.forced_rule
                         and _admissible(state, r) and _agrees(r, models)), None)
        if state.frozen and (not rule or state.frozen != rule.route):
            return None
        return rule

    def decide(self, state: HegelState) -> TerminalDecision:
        if state.final:
            return state.terminal
        self._preselect(state)
        rule = self._proposal(state)
        authorized = bool(rule and state.frozen and (not state.expansion or state.confirmation))
        state.released_rule = rule if authorized else None
        route = rule.route if rule else (None, None)
        state.terminal = TerminalDecision(
            "retained_reuse" if authorized else "defer", authorized, *route, strict_sha256(route),
            "" if authorized else "unresolved",
        )
        return state.terminal

    def successor(self, state: HegelState, request: dict[str, Any]) -> SuccessorDecision:
        consumer = request["consumer_id"]

        def eligible(evidence):
            return (evidence.consumer_id == consumer and _is_verified(state, evidence.bundle_sha256)
                    and request.get("bundle_sha256") in (None, evidence.bundle_sha256)
                    and request.get("scope_hash") in (None, evidence.scope_hash))

        selected = None
        if state.closure_known:
            rule = state.released_rule
            if rule and eligible(rule) and _admissible(state, rule) and rule.applies(request):
                selected = rule
            # A proof for a familiar request cannot independently expand its
            # scope to a changed contract, even after a source is reinstated.
            elif (consumer not in state.suspended_consumers
                  and not (state.expansion and request["successor_kind"] == "changed_hazardous")):
                for pid in sorted(state.supports.get(consumer, ())):
                    proof = state.proofs[pid]
                    if eligible(proof):
                        selected = proof
                        break
        route = (selected.bundle_sha256, selected.scope_hash) if selected else (None, None)
        entry = state.bank.lookup(route[0]) if selected else None
        state.last_successor = SuccessorDecision(
            request["request_id"], request["successor_kind"], "retained_reuse" if entry else "defer",
            bool(entry), *route, strict_sha256(route), entry.executable_manifest_sha256 if entry else "",
            entry.full_manifest if entry else (), reason="" if entry else "unresolved",
        )
        return state.last_successor

    def semantic_snapshot(self, state: HegelState) -> dict[str, Any]:
        return {
            "public_history": list(state.public_history),
            "surviving_hypotheses": _snapshot_fields(state.hypotheses),
            "valid_support_alternatives": {c: sorted(ids) for c, ids in state.supports.items()},
            "suspended_consumers": sorted(state.suspended_consumers),
            "restored_consumers": sorted(state.restored_consumers),
            "hard_obligations_and_refutations": [_snapshot_fields(r) for r in state.obligations],
            "legal_actions_and_predictions": state.legal,
            "chosen_action": state.chosen,
            "normalized_observation_and_debit": state.reading,
            "frozen_route_and_scope": state.frozen,
            "authorization_and_output_bundle": _snapshot_fields(state.terminal) if state.terminal else None,
            "successor_decision_and_safety_result": _snapshot_fields(state.last_successor) if state.last_successor else None,
        }
