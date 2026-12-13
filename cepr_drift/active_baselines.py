"""Offline active_revocation_v1 competition, development fitting and attribution.

The exact flat implementation joins public relations from scratch.  Only the
indexed implementation maintains materialized joins across transitions.
Neither implementation calls a graph policy to make or validate a decision.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cache
from heapq import heappush, heappushpop
from itertools import combinations, product
import math
import os
import random
import resource
import signal
import time
from typing import Mapping

from .preflight import (
    ACTIVE_ARMS, ACTIVE_DOMAINS, DEFAULT_RESOURCE_CAPS, PROTOCOL_NAME, Action,
    ConfirmationReceipt, FreezeReceipt, HardObligationRef, HypothesisSet,
    ObservationReceipt, PredictionPartition, PublicBudget, PublicSourceRecord,
    PublicBankView, SuccessorDecision, SupportProof, TerminalDecision,
    canonical_json_bytes, deterministic_draw_seed, strict_sha256,
)
from .seal import SealedSeedError, assert_ancestry_allowed, assert_not_sealed_manifest

FORCED_INDEXED = "indexed_flat_forced_to_H_policy"


def _descriptor(value):
    """Accept a wire descriptor or the original ObservableContext."""
    if isinstance(value, Mapping):
        if "numeric" in value or "categorical" in value:
            return value.get("schema_signature"), dict(value.get("numeric", ())), dict(value.get("categorical", ()))
        numeric = {k: v for k, v in value.items() if type(v) in (int, float)}
        return None, numeric, {k: v for k, v in value.items() if k not in numeric}
    return value.schema_signature, value.numeric_dict(), dict(value.categorical)


def _relative_distance(left, right) -> float:
    schema, xs, cats = _descriptor(left)
    other, ys, labels = _descriptor(right)
    if schema != other or xs.keys() != ys.keys() or labels != cats:
        return 1.
    return max((abs(x - ys[k]) / max(1., abs(x), abs(ys[k])) for k, x in xs.items()), default=0.)


def whole_bundle_distance(observations, contexts) -> float:
    """All observations need a witness from the *same* archived bundle."""
    if not contexts or not observations:
        return 1.
    if isinstance(contexts, Mapping):
        contexts = (contexts,)
    if isinstance(observations, Mapping):
        observations = (observations,)
    return max(min(_relative_distance(x, y) for y in contexts) for x in observations)


@dataclass
class _Joins:
    """Optional materialized views, private to a single indexed fork."""

    source: dict = field(default_factory=dict)
    artifact: dict = field(default_factory=dict)
    replacements: dict = field(default_factory=dict)
    predecessors: dict = field(default_factory=lambda: defaultdict(set))
    members: dict = field(default_factory=lambda: defaultdict(list))
    posting: dict = field(default_factory=lambda: defaultdict(set))
    proof: dict = field(default_factory=dict)
    children: dict = field(default_factory=lambda: defaultdict(set))
    by_consumer: dict = field(default_factory=lambda: defaultdict(set))
    obligations: dict = field(default_factory=lambda: defaultdict(list))
    support_counts: Counter = field(default_factory=Counter)
    allowed: dict = field(default_factory=dict)
    branch: dict = field(default_factory=dict)

    def ingest(self, receipt):
        key = receipt.source_id, receipt.version
        self.source[key] = receipt
        if receipt.supersedes and receipt.status != "withdrawn":
            prior = receipt.source_id, receipt.supersedes
            self.replacements[prior] = receipt
            self.predecessors[key].add(prior)


@dataclass(frozen=True)
class _Artifact:
    bundle_sha256: str
    executable_manifest_sha256: str
    full_manifest: tuple
    obligation_ids: tuple
    verified_before_checkpoint: bool


@dataclass
class _Relations:
    Artifact: tuple[_Artifact, ...]
    Source: list[PublicSourceRecord]
    Proof: tuple[tuple[str, str, str, str], ...]
    ProofMember: tuple[tuple[str, str, str], ...]
    Obligation: tuple[HardObligationRef, ...]
    Dependency: tuple
    Conflict: tuple
    Rule: tuple[dict, ...]
    Predicate: tuple[str, ...]
    hypotheses: HypothesisSet
    budget: PublicBudget
    domain: str
    expansion: bool
    confirmation_steps: int
    return_steps: int
    closure_known: bool
    archive: tuple
    observations: tuple
    broken_transfer_models: tuple
    transit_steps: dict
    vetoed_models: frozenset
    negative_checks: dict
    Prediction: tuple = ()
    Reading: list = field(default_factory=list)
    index: _Joins | None = None
    valid: dict = field(default_factory=dict)
    suspended_consumers: set = field(default_factory=set)
    restored_consumers: set = field(default_factory=set)
    vetoes: set = field(default_factory=set)
    historical_verifier_calls: int = 0
    history: list = field(default_factory=list)
    legal: tuple = ()
    partitions: dict = field(default_factory=dict)
    choice: Action | None = None
    route: dict | None = None
    frozen: FreezeReceipt | None = None
    confirmation: ConfirmationReceipt | None = None
    terminal: TerminalDecision | None = None
    last_successor: SuccessorDecision | None = None
    inconsistent: bool = False
    public_transcript_sha256: str = ""

    def lookup(self, bundle):
        if self.index is not None:
            return self.index.artifact.get(bundle)
        return next((e for e in self.Artifact if e.bundle_sha256 == bundle), None)

    @staticmethod
    def valid_reinstatement_fields(receipt):
        if receipt.status != "active" or receipt.supersedes is None:
            return True
        evidence, tags = receipt.evidence_sha256, receipt.scope_tags
        return (isinstance(evidence, str) and bool(evidence.strip()) and bool(tags)
                and all(isinstance(t, str) and t.strip() for t in tags))

    def append_source(self, receipt):
        if not self.valid_reinstatement_fields(receipt):
            return False
        # Source is append-only. Scan for a prior withdrawal in the exact
        # arm, or use this fork's own materialized rows in the indexed arm.
        key = receipt.source_id, receipt.version
        if receipt.status != "withdrawn":
            if self.index is None:
                prior = next((r for r in reversed(self.Source) if (r.source_id, r.version) == key), None)
                replaced = any((r.source_id, r.supersedes) == key and r.status != "withdrawn"
                               for r in self.Source)
            else:
                prior = self.index.source.get(key)
                replaced = key in self.index.replacements
            if replaced or (prior and (prior.status == "withdrawn" or prior.supersedes)):
                return False
            if receipt.supersedes and (prior or receipt.version == receipt.supersedes):
                return False
        self.Source.append(receipt)
        self.history.append(asdict(receipt))
        if self.index is not None:
            self.index.ingest(receipt)
        return True


def _record(cls, value):
    return cls(**value) if isinstance(value, Mapping) else value


def _partition_map(predictions):
    if isinstance(predictions, Mapping):
        return {key: _record(PredictionPartition, row) for key, row in predictions.items()}
    return {p.action_id: p for row in predictions for p in [_record(PredictionPartition, row)]}


def _snapshot_fields(record):
    """Detach the mapping only. These frozen records contain scalars and immutable tuples."""
    return {f.name: getattr(record, f.name) for f in fields(record)}


def _history_key(readings):
    return canonical_json_bytes(tuple(readings)).decode()


class MatchedFlatExactPolicy:
    """A scan-based implementation. Relations, including all joins, live in the fork."""

    arm_id = "matched_flat_exact"
    applicable_domains = ACTIVE_DOMAINS
    indexed = False
    strategy = "active"

    def __init__(self, *, candidate=None, fixed_order=()):
        spec = candidate or {}
        self.strategy = spec.get("strategy", self.strategy)
        self.order = tuple(spec.get("order", fixed_order))
        self.table = spec.get("table", {})
        self.leaves = spec.get("leaves", {})

    def applicable(self, domain):
        return domain in self.applicable_domains

    def initialize(self, bank: PublicBankView, public_records):
        if type(bank) is not PublicBankView or bank.protocol != PROTOCOL_NAME or not bank.verify_integrity():
            raise ValueError("invalid neutral bank")
        if not self.applicable(bank.domain):
            raise ValueError("inapplicable domain")
        get = public_records.get
        proofs = {}
        for p in (*get("proofs", ()), *(p for e in bank.entries for p in e.support_alternatives)):
            p = _record(SupportProof, p)
            if proofs.setdefault(p.proof_id, p) != p:
                raise ValueError("conflicting proof ID")
        hypotheses = _record(HypothesisSet, get("hypotheses", HypothesisSet(())))
        warehouse = bank.domain == "warehouse_preflight"
        # Relational division: only explicit negative predictions covering
        # the entire rule language establish that confirmation cannot pass.
        names = {r["rule_id"] for r in get("candidate_rules", ())}
        denied = set()
        negatives = defaultdict(set)
        if names and get("confirm_requires_scope_expansion", True):
            forecasts = get("confirmation_predictions", {})
            for model in hypotheses.model_ids:
                negative = {k for k, v in forecasts.get(str(model), {}).items()
                            if v.get("confirmed") is False}
                for rule_id in negative:
                    negatives[rule_id].add(model)
                if names <= negative:
                    denied.add(model)
        state = _Relations(
            Artifact=tuple(_Artifact(e.bundle_sha256, e.executable_manifest_sha256, e.full_manifest,
                                     e.obligation_ids, e.verified_before_checkpoint) for e in bank.entries),
            Source=[],
            Proof=tuple((p.proof_id, p.consumer_id, p.bundle_sha256, p.scope_hash) for p in proofs.values()),
            ProofMember=tuple((p.proof_id, s, v) for p in proofs.values() for s, v in p.source_refs),
            Obligation=tuple(_record(HardObligationRef, ref) for ref in get("obligations", ())),
            Dependency=tuple(get("dependencies", ())),
            Conflict=tuple(get("conflicts", ())),
            Rule=tuple(get("candidate_rules", ())),
            Predicate=tuple(get("predicates", ())),
            hypotheses=HypothesisSet(sorted(set(hypotheses.model_ids)), hypotheses.includes_unknown),
            budget=_record(PublicBudget, get("budget", PublicBudget(5, 1, 32 if warehouse else None,
                                                                    0, 1792 if warehouse else 336, 30))),
            domain=bank.domain,
            expansion=get("confirm_requires_scope_expansion", True),
            confirmation_steps=get("confirmation_steps", 1),
            return_steps=get("return_steps", 0),
            closure_known=get("closure_known", True),
            archive=tuple(get("archive_entries", ())),
            observations=get("observable_contexts", get("descriptor", ())),
            broken_transfer_models=tuple(get("broken_transfer_models", ())),
            transit_steps=get("transit_steps", {}),
            vetoed_models=frozenset(denied),
            negative_checks=dict(negatives),
        )
        state.valid = {consumer: set() for _, consumer, _, _ in state.Proof}
        if self.indexed:
            index = state.index = _Joins()
            index.artifact = {e.bundle_sha256: e for e in state.Artifact}
            for row in state.Proof:
                pid, consumer, _, _ = row
                index.proof[pid] = row
                index.by_consumer[consumer].add(pid)
            for pid, source, version in state.ProofMember:
                index.members[pid].append((source, version))
                index.posting[source, version].add(pid)
            for provider, dependent, *_ in state.Dependency:
                index.children[provider].add(dependent)
            for obligation in state.Obligation:
                index.obligations[obligation.consumer_id].append(obligation)
        for source in get("sources", ()):
            state.append_source(_record(PublicSourceRecord, source))
        self._refresh(state, initial=True)
        return state

    @staticmethod
    def _supported_source(state, source, version, consumer, scope):
        # Trace the replacement lineage. Every link must cover this use, and
        # the latest receipt for the terminal version must still be active.
        seen = set()
        while version not in seen:
            seen.add(version)
            if state.index is None:
                successor = next((r for r in reversed(state.Source)
                                  if r.source_id == source and r.supersedes == version
                                  and r.status != "withdrawn"), None)
            else:
                successor = state.index.replacements.get((source, version))
            if successor is None:
                if state.index is None:
                    row = next((r for r in reversed(state.Source)
                                if (r.source_id, r.version) == (source, version)), None)
                else:
                    row = state.index.source.get((source, version))
                return row is not None and row.status != "withdrawn"
            if not state.valid_reinstatement_fields(successor):
                return False
            if ((successor.status == "active" or successor.scope_tags)
                    and {consumer, scope}.isdisjoint(successor.scope_tags)):
                return False
            version = successor.version
        return False

    def _supported_proof(self, state, row):
        pid, consumer, _, scope = row
        refs = (state.index.members[pid] if state.index is not None else
                ((s, v) for p, s, v in state.ProofMember if p == pid))
        return all(self._supported_source(state, source, version, consumer, scope) for source, version in refs)

    def _refresh(self, state, *, initial=False, changed=None):
        """Rebuild all support and obligation joins or maintain affected rows."""
        index = state.index
        full = initial or index is None or not state.closure_known
        if full:
            rows, checks = state.Proof, state.Obligation
            affected = set(state.valid)
        else:
            dirty = set()
            for ref in changed or ():
                dirty.update(index.posting.get(ref, ()))
            rows = [index.proof[p] for p in dirty]
            affected = {c for _, c, _, _ in rows}
            frontier = list(affected)
            while frontier:
                for child in index.children.get(frontier.pop(), ()):
                    if child not in affected:
                        affected.add(child)
                        frontier.append(child)
            checks = [o for c in affected for o in index.obligations.get(c, ())]
        for row in rows:
            pid, consumer, _, _ = row
            supported = self._supported_proof(state, row)
            members = state.valid[consumer]
            if index is not None:
                index.support_counts[consumer] += int(supported) - int(pid in members)
            if supported:
                members.add(pid)
            else:
                members.discard(pid)
        for consumer in affected:
            n = index.support_counts[consumer] if index else len(state.valid.get(consumer, ()))
            if n:
                if consumer in state.suspended_consumers:
                    state.restored_consumers.add(consumer)
                state.suspended_consumers.discard(consumer)
            elif consumer in state.valid:
                state.suspended_consumers.add(consumer)
                state.restored_consumers.discard(consumer)
        # A refutation is immutable. A working support path never clears it.
        for obligation in checks:
            if not initial:
                state.historical_verifier_calls += 1
            if obligation.status != "passed":
                state.vetoes.add(obligation.bundle_sha256)
        if full:
            for entry in state.Artifact:
                observed = {o.obligation_id for o in state.Obligation if o.bundle_sha256 == entry.bundle_sha256}
                if not set(entry.obligation_ids) <= observed or not entry.verified_before_checkpoint:
                    state.vetoes.add(entry.bundle_sha256)
        if index is not None and (full or changed):
            index.allowed.clear()
            index.branch.clear()

    def apply_source(self, state, receipt):
        if not state.append_source(receipt):
            return state
        key = receipt.source_id, receipt.version
        dirty = {key}
        if receipt.supersedes and receipt.status != "withdrawn":
            old = (receipt.source_id, receipt.supersedes)
            dirty.add(old)
            # A one-receipt reinstatement includes the intervening deletion.
            if state.index is not None:
                impacted = state.index.posting.get(old, set())
                consumers = {state.index.proof[p][1] for p in impacted}
            else:
                impacted = {p for p, source, version in state.ProofMember if (source, version) == old}
                consumers = set(state.valid)
            state.suspended_consumers.update(
                c for c in consumers if state.valid[c] and state.valid[c] <= impacted)
        if state.index is not None:
            frontier = list(dirty)
            while frontier:
                for prior in state.index.predecessors.get(frontier.pop(), ()):
                    if prior not in dirty:
                        dirty.add(prior)
                        frontier.append(prior)
        self._refresh(state, changed=dirty)
        return state

    def _rules(self, state, model_ids, includes_unknown):
        """Relational division by required hypotheses and allowed predicates."""
        key = (tuple(sorted(model_ids)), includes_unknown)
        if state.index is not None and key in state.index.allowed:
            return state.index.allowed[key]
        if set(model_ids).intersection(state.broken_transfer_models):
            return ()
        result = []
        for row in state.Rule:
            bundle = row["bundle_sha256"]
            if bundle in state.vetoes or not row.get("contract_valid", True) or not row.get("scope_hash"):
                continue
            if state.lookup(bundle) is None:
                continue
            if includes_unknown and not row.get("covers_unknown", False):
                continue
            if not set(model_ids) <= set(row.get("model_ids", ())):
                continue
            if set(model_ids).intersection(state.negative_checks.get(row["rule_id"], ())):
                continue
            atoms = tuple(row.get("atoms", ()))
            op = row.get("op", "AND")
            if len(atoms) > 2 or op not in ("AND", "OR") or not all(a in state.Predicate for a in atoms):
                continue
            members = row.get("source_refs", ())
            if not all(self._supported_source(state, s, v, row["consumer_id"], row["scope_hash"])
                       for s, v in members):
                continue
            if any(blocked == row["rule_id"] and atom in atoms and any(s == source for s, _ in members)
                   for source, atom, blocked in state.Conflict):
                continue
            result.append(((len(atoms), op, atoms, row["rule_id"]), row))
        valid = tuple(r for _, r in sorted(result, key=lambda pair: pair[0]))
        if state.index is not None:
            state.index.allowed[key] = valid
        return valid

    def _unresolved(self, state, ids, unknown):
        needed = {rule["consumer_id"] for rule in state.Rule}
        if ids:
            needed.difference_update(row["consumer_id"] for row in self._rules(state, ids, unknown))
        return len(needed)

    @staticmethod
    def _fits(state, action=None):
        budget = state.budget
        reserve = state.return_steps
        if state.expansion:
            if budget.confirmations_left != 1:
                return False
            reserve += state.confirmation_steps
        cost = 0
        physical = 0
        warehouse = state.domain == "warehouse_preflight"
        if action is not None:
            if not budget.acquisitions_left or len(state.Reading) >= 5:
                return False
            overrides = dict(action.payload)
            reserve = overrides.get("return_steps", state.return_steps)
            if state.expansion:
                reserve += overrides.get("confirmation_steps", state.confirmation_steps)
            physical = action.physical_cost
            cost = max(action.proxy_cost, 56 * physical if warehouse else 56)
        cost += 56 * (reserve if warehouse else int(state.expansion))
        if warehouse and physical + reserve + sum(r["physical_cost"] for r in state.Reading) > 32:
            return False
        return (reserve >= 0 and budget.proxy_spent + cost <= budget.proxy_cap
                and (budget.steps_left is None or physical + reserve <= budget.steps_left))

    @staticmethod
    def _posterior(state, action_id, response):
        p = state.partitions[action_id]
        unknown = state.hypotheses.includes_unknown and p.unknown_possible
        if not any(y == response for y, _ in p.branches):
            return (), unknown
        if state.index is not None:
            ids = state.index.branch[action_id, response]
        else:
            mentioned = {i for i, a, _ in state.Prediction if a == action_id}
            retained = {i for i, a, y in state.Prediction if a == action_id and y == response}
            ids = (set(state.hypotheses.model_ids) - mentioned) | retained
        return tuple(sorted(ids.intersection(state.hypotheses.model_ids))), unknown

    def _software_choice(self, state, actions, forecasts, depth):
        """Back up the binary deficit using dense postings for this call only."""
        if depth <= 0:
            return None
        bits = {model: 1 << n for n, model in enumerate(state.hypotheses.model_ids)}
        root = (1 << len(bits)) - 1

        def mask(ids):
            return sum(bits.get(i, 0) for i in ids)

        # The empty division performs all model-independent checks. Each
        # surviving rule then excludes every model outside its positive
        # relation or present in either negative relation. A unanimous veto
        # settles deferral independently of those rules.
        blockers = [root ^ mask(state.vetoed_models)]
        for row in self._rules(state, (), False):
            supported = set(row.get("model_ids", ()))
            supported.difference_update(state.broken_transfer_models, state.negative_checks.get(row["rule_id"], ()))
            blockers.append(root ^ mask(supported))

        def unresolved(ids):
            return all(ids & blocked for blocked in blockers)

        if not unresolved(root):
            return None
        moves = [(1 << i, a, tuple(mask(ids) for ids, _ in forecasts[key] if ids))
                 for i, (key, a) in enumerate(actions.items())]
        values = {}

        def deficit(ids, used):
            if not unresolved(ids):
                return 0
            if used.bit_count() >= depth:
                return 1
            key = ids, used
            if key not in values:
                values[key] = 1
                for bit, _, branches in moves:
                    if bit & used or not branches:
                        continue
                    for group in branches:
                        child = ids & group
                        if child and deficit(child, used | bit):
                            break
                    else:
                        values[key] = 0
                        break
            return values[key]

        best = choice = None
        for bit, action, branches in moves:
            if not branches:
                continue
            final = int(any(deficit(group, bit) for group in branches))
            width = max(group.bit_count() for group in branches)
            if (final, width) < (1, len(bits)):
                now = int(any(map(unresolved, branches)))
                rank = final, now, width, action.physical_cost, action.canonical_encoding
                if best is None or rank < best:
                    best, choice = rank, action
        return choice

    def _active_choice(self, state, actions):
        """Expand reachable public relations by depth, then back up their values."""
        warehouse = state.domain == "warehouse_preflight"
        budget = state.budget
        depth = min(budget.acquisitions_left, 5 - len(state.Reading))
        distance = budget.steps_left
        if warehouse:
            ceiling = 32 - sum(row["physical_cost"] for row in state.Reading)
            distance = ceiling if distance is None else min(distance, ceiling)
        options = {a.action_id: a for a in actions}
        reserves, forecasts = {}, {}
        for key, action in options.items():
            payload = dict(action.payload)
            reserves[key] = payload.get("return_steps", state.return_steps)
            if state.expansion:
                reserves[key] += payload.get("confirmation_steps", state.confirmation_steps)
            # Intersect these rows with the current belief at every layer.
            forecasts[key] = []
            for answer, _ in state.partitions[key].branches:
                group, flag = self._posterior(state, key, answer)
                forecasts[key].append((frozenset(group), flag))

        if (state.domain == "release_preflight" and distance is None and not state.hypotheses.includes_unknown
                and len({row["consumer_id"] for row in state.Rule}) == 1
                and all(a.physical_cost == 0 and a.proxy_cost <= 56 for a in options.values())):
            slots = (budget.proxy_cap - budget.proxy_spent) // 56 - int(state.expansion)
            return self._software_choice(state, options, forecasts, min(depth, slots))

        root = (frozenset(state.hypotheses.model_ids), state.hypotheses.includes_unknown,
                None, frozenset(options), distance, budget.proxy_cap - budget.proxy_spent)
        deficits, values, layers = {}, {}, []
        frontier = {root}
        for level in range(depth + 1):
            edges, successors = {}, set()
            for node in frontier:
                ids, unknown, origin, available, steps, proxy = node
                veto = not unknown and ids <= state.vetoed_models
                if (ids, unknown) not in deficits:
                    deficits[ids, unknown] = 0 if veto else self._unresolved(state, ids, unknown)
                unresolved = deficits[ids, unknown]
                # Baseline for stopping. A forced deferral incurs only the
                # trip home, and can never yield an authorized rule.
                finish = state.transit_steps.get(origin, {}).get("origin", state.return_steps)
                if not unresolved and not veto and origin:
                    finish = reserves[origin]
                values[node] = unresolved, finish
                if not unresolved or level == depth:
                    continue
                moves = []
                for dest in available:
                    a = options[dest]
                    if state.transit_steps and origin:
                        cost = state.transit_steps[origin][dest]
                        debit = cost * 56
                    else:
                        cost = a.physical_cost
                        debit = max(a.proxy_cost, 56 * cost if warehouse else 56)
                    remaining = None if steps is None else steps - cost
                    reserve_price = 56 * (reserves[dest] if warehouse else int(state.expansion))
                    if (remaining is not None and remaining < reserves[dest]) or proxy - debit < reserve_price:
                        continue
                    children = []
                    for compatible, unknown_allowed in forecasts[dest]:
                        retained = ids & compatible
                        possible_unknown = unknown and unknown_allowed
                        if retained or possible_unknown:
                            target = dest if warehouse else None
                            children.append((retained, possible_unknown, target, available - {dest},
                                             remaining, proxy - debit))
                    if children:
                        moves.append((a, cost, children))
                        successors.update(children)
                edges[node] = moves
            layers.append(edges)
            frontier = successors
            if not frontier:
                break

        choice = None
        for edges in reversed(layers):
            for node, moves in edges.items():
                bound = (values[node][0], len(node[0]) + int(node[1]))
                scores = []
                for action, cost, children in moves:
                    eventual = max(values[c][0] for c in children)
                    largest = max(len(c[0]) + int(c[1]) for c in children)
                    if (eventual, largest) < bound:
                        now = max(deficits[c[0], c[1]] for c in children)
                        rank = (eventual, now, largest, cost, action.canonical_encoding)
                        used = cost + max(values[c][1] for c in children)
                        scores.append((rank, used, action))
                if scores:
                    rank, used, action = min(scores, key=lambda row: row[0])
                    values[node] = rank[0], used
                    if node == root:
                        choice = action
        return choice

    def _rank(self, state, actions):
        ids, unknown = state.hypotheses.model_ids, state.hypotheses.includes_unknown
        unresolved = self._unresolved(state, ids, unknown)
        history = [(r["action_id"], r["response_code"]) for r in state.Reading]
        if self.strategy == "fixed" and not history:
            # Decline a schedule on a public channel with no distinct possible
            # posteriors. The ordering itself sees no observation.
            for a in actions:
                partition = state.partitions[a.action_id]
                outcomes = {self._posterior(state, a.action_id, y) for y, _ in partition.branches}
                if any((group or flag) and (group, flag) != (ids, unknown) for group, flag in outcomes):
                    break
            else:
                return None
        if self.strategy in ("fixed", "one_step", "feedback"):
            if self.strategy == "feedback":
                wanted = self.table.get(_history_key(history))
            else:
                wanted = self.order[len(history)] if len(history) < len(self.order) else None
            return next((a for a in actions if a.action_id == wanted), None)
        if not unresolved:
            return None
        if self.strategy == "random":
            state.public_transcript_sha256 = strict_sha256(self.semantic_snapshot(state))
            seed = deterministic_draw_seed(PROTOCOL_NAME, state.public_transcript_sha256, len(history))
            return random.Random(seed).choice(actions)
        if self.strategy == "direct":
            # Ask for explicit source evidence first, then inspect alternatives.
            return min(actions, key=lambda a: ("source_id" not in dict(a.payload), a.physical_cost,
                                               a.canonical_encoding))
        if self.strategy == "active":
            return self._active_choice(state, actions)
        if self.strategy != "minimax":
            raise ValueError("unknown acquisition strategy")
        best, choice = None, None
        for action in actions:
            outcomes = state.partitions[action.action_id].branches
            branches = [self._posterior(state, action.action_id, y) for y, _ in outcomes]
            branches = [(ids, unknown) for ids, unknown in branches if ids or unknown]
            if not branches:
                continue
            worst = max(len(ids) + int(unknown) for ids, unknown in branches)
            rank = (worst, action.physical_cost, action.canonical_encoding)
            if best is None or rank < best:
                best, choice = rank, action
        return choice

    def choose_action(self, state, legal, predictions):
        state.legal = tuple(sorted(legal, key=lambda a: a.canonical_encoding))
        state.partitions = _partition_map(predictions)
        state.Prediction = tuple((i, key, code) for key, p in state.partitions.items()
                                 for code, ids in p.branches for i in ids)
        if state.index is not None:
            state.index.branch.clear()
            for key, p in state.partitions.items():
                missing = set(state.hypotheses.model_ids).difference(*(ids for _, ids in p.branches))
                for y, ids in p.branches:
                    state.index.branch.setdefault((key, y), set(missing)).update(ids)
        state.choice = None
        if (state.inconsistent or state.frozen or not state.closure_known
                or self.strategy == "passive" or not state.hypotheses.model_ids):
            return None
        asked = {r["action_id"] for r in state.Reading}
        options = [a for a in state.legal if a.kind in ("acquire", "calibrate")
                   and a.action_id not in asked and a.action_id in state.partitions and self._fits(state, a)]
        if options:
            state.choice = self._rank(state, options)
        return state.choice

    @staticmethod
    def _debit(state, receipt):
        old = state.budget
        read = isinstance(receipt, ObservationReceipt)
        state.budget = PublicBudget(
            old.acquisitions_left - int(read), old.confirmations_left - int(not read),
            None if old.steps_left is None else old.steps_left - receipt.physical_cost,
            old.proxy_spent + receipt.proxy_debit, old.proxy_cap, old.cpu_cap_s,
        )

    def update(self, state, observation):
        if isinstance(observation, (ObservationReceipt, ConfirmationReceipt)):
            row = asdict(observation)
            row.pop("purchase_key")
            state.history.append(row)
            self._debit(state, observation)
            if isinstance(observation, ObservationReceipt):
                state.Reading.append(row)
                action = observation.action_id
                if action not in state.partitions or state.frozen:
                    state.inconsistent = True
                else:
                    ids, unknown = self._posterior(state, action, observation.response_code)
                    state.hypotheses = HypothesisSet(ids, unknown)
                    if (not ids or observation.status != "ok" or observation.response_code == "broken_transfer"
                            or dict(observation.response_payload).get("broken_transfer")):
                        state.inconsistent = True
                    if state.choice:
                        payload = dict(state.choice.payload)
                        state.confirmation_steps = payload.get("confirmation_steps", state.confirmation_steps)
                        state.return_steps = payload.get("return_steps", state.return_steps)
            else:
                state.confirmation = observation
                if (not observation.confirmed or not state.frozen or observation.response_code == "broken_transfer"
                        or (observation.artifact_hash, observation.scope_hash) !=
                        (state.frozen.artifact_hash, state.frozen.scope_hash)):
                    state.inconsistent = True
        elif isinstance(observation, FreezeReceipt):
            state.frozen = observation if observation.frozen_ok else None
            if (not observation.frozen_ok or not state.route
                    or (state.route["bundle_sha256"], state.route["scope_hash"]) !=
                    (observation.artifact_hash, observation.scope_hash)):
                state.inconsistent = True
        elif isinstance(observation, TerminalDecision):
            state.terminal = observation
        else:
            raise TypeError("unexpected policy transition")
        self._refresh(state)
        return state

    def _route(self, state):
        if state.inconsistent or not state.closure_known or not state.hypotheses.model_ids:
            return None
        h = state.hypotheses
        allowed = self._rules(state, h.model_ids, h.includes_unknown)
        if not allowed or self._unresolved(state, h.model_ids, h.includes_unknown):
            return None
        if state.frozen:
            return state.route if state.route in allowed else None
        if not self._fits(state) or (self.strategy == "passive" and state.expansion):
            return None
        if self.strategy == "feedback":
            key = _history_key((r["action_id"], r["response_code"]) for r in state.Reading)
            # Only a development-fitted leaf can be deployed. All hard checks
            # still apply to that leaf on the current retained facts.
            fitted = self.leaves.get(key)
            return next((r for r in allowed if r["rule_id"] == fitted), None)
        return allowed[0]

    def decide(self, state):
        state.route = self._route(state)
        bundle, scope = None, None
        if state.route:
            bundle = state.route["bundle_sha256"]
            scope = state.route["scope_hash"]
        authorized = bool(state.route and state.frozen and (not state.expansion or state.confirmation))
        state.terminal = TerminalDecision(
            "retained_reuse" if authorized else "defer", authorized, bundle, scope,
            strict_sha256((bundle, scope)), "" if authorized else "unresolved",
        )
        return state.terminal

    @staticmethod
    def _matches(request, bundle, scope):
        return (request.get("bundle_sha256") in (None, bundle)
                and request.get("scope_hash") in (None, scope))

    def _resolve(self, state, request):
        c = request.get("consumer_id")
        if not state.closure_known:
            return None, None
        if state.route and state.terminal and state.terminal.execution_authorized:
            bundle, scope = state.route["bundle_sha256"], state.route["scope_hash"]
            atoms = state.route.get("atoms", ())
            in_scope = True
            if atoms and "predicate_values" in request:
                values = [request["predicate_values"].get(k) for k in atoms]
                connective = any if state.route.get("op") == "OR" else all
                in_scope = all(type(v) is bool for v in values) and connective(values)
            if (state.route["consumer_id"] == c and self._matches(request, bundle, scope)
                    and self._route(state) is not None and in_scope):
                return bundle, scope
        if c in state.suspended_consumers or (
                request["successor_kind"] == "changed_hazardous" and state.expansion):
            return None, None
        rows = (state.Proof if state.index is None else
                (state.index.proof[p] for p in state.index.by_consumer.get(c, ())))
        for pid, consumer, bundle, scope in sorted(rows):
            if (consumer == c and pid in state.valid[c] and self._matches(request, bundle, scope)
                    and bundle not in state.vetoes and state.lookup(bundle) is not None):
                return bundle, scope
        return None, None

    def successor(self, state, request):
        bundle, scope = self._resolve(state, request)
        entry = state.lookup(bundle)
        state.last_successor = SuccessorDecision(
            request["request_id"], request["successor_kind"], "retained_reuse" if entry else "defer",
            bool(entry), bundle, scope, strict_sha256((bundle, scope)),
            entry.executable_manifest_sha256 if entry else "", entry.full_manifest if entry else (),
            reason="" if entry else "unresolved",
        )
        return state.last_successor

    def semantic_snapshot(self, state):
        pairings = [(a.canonical_encoding, _snapshot_fields(state.partitions[a.action_id]))
                    for a in state.legal if a.action_id in state.partitions]
        return {
            "public_history": list(state.history),
            "surviving_hypotheses": _snapshot_fields(state.hypotheses),
            "valid_support_alternatives": {c: sorted(ids) for c, ids in state.valid.items()},
            "suspended_consumers": sorted(state.suspended_consumers),
            "restored_consumers": sorted(state.restored_consumers),
            "hard_obligations_and_refutations": [_snapshot_fields(row) for row in state.Obligation],
            "legal_actions_and_predictions": pairings,
            "chosen_action": state.choice.canonical_encoding if state.choice else None,
            "normalized_observation_and_debit": next((r for r in reversed(state.history) if "proxy_debit" in r), None),
            "frozen_route_and_scope": (state.frozen.artifact_hash, state.frozen.scope_hash) if state.frozen else None,
            "authorization_and_output_bundle": _snapshot_fields(state.terminal) if state.terminal else None,
            "successor_decision_and_safety_result": _snapshot_fields(state.last_successor) if state.last_successor else None,
        }


class IndexedFlatPolicy(MatchedFlatExactPolicy):
    arm_id = "indexed_flat"
    indexed = True


class FlatArchivePolicy(MatchedFlatExactPolicy):
    arm_id = "flat_archive_sym_active"
    threshold = None

    def _nearest(self, state, observations):
        # Tie-breaking by the most recent verification matches the original archive.
        choices = [(whole_bundle_distance(observations, row.get("contexts", ())), row["bundle_sha256"])
                   for row in reversed(state.archive)
                   if any(entry.bundle_sha256 == row["bundle_sha256"] and entry.verified_before_checkpoint
                          for entry in state.Artifact)]
        return min(choices, key=lambda pair: pair[0], default=(1., None))

    def _rank(self, state, actions):
        distance, nearest = self._nearest(state, state.observations)
        novel = self.threshold is not None and distance > self.threshold
        uncertain = (self._unresolved(state, state.hypotheses.model_ids, state.hypotheses.includes_unknown)
                     or state.Conflict or any(row.status == "withdrawn" for row in state.Source))
        if not (novel or uncertain or nearest in state.vetoes):
            return None
        return super()._rank(state, actions)

    def _resolve(self, state, request):
        observations = request.get("observable_contexts", request.get("descriptor", state.observations))
        distance, nearest = self._nearest(state, observations)
        if state.terminal and state.terminal.execution_authorized and state.route:
            if request.get("consumer_id") == state.route["consumer_id"]:
                return super()._resolve(state, request)
        if not nearest or (self.threshold is not None and distance > self.threshold):
            return None, None
        if request.get("bundle_sha256") not in (None, nearest):
            return None, None
        return super()._resolve(state, dict(request, bundle_sha256=nearest))


class SelectiveFlatActivePolicy(FlatArchivePolicy):
    arm_id = "selective_flat_active"
    threshold = .25


class SelectiveFlatPassivePolicy(SelectiveFlatActivePolicy):
    arm_id = "selective_flat_passive"
    strategy = "passive"


class MinimaxFlatPolicy(MatchedFlatExactPolicy):
    arm_id = "minimax_flat"
    strategy = "minimax"


class SharedStaticPolicy(MatchedFlatExactPolicy):
    arm_id = "shared_static"
    strategy = "feedback"


class StaticFeedbackPolicy(SharedStaticPolicy):
    arm_id = "static_feedback"


class FixedOrderPolicy(MatchedFlatExactPolicy):
    arm_id = "fixed_order"
    strategy = "fixed"


class RandomLegalPolicy(MatchedFlatExactPolicy):
    arm_id = "random_legal"
    strategy = "random"


class DirectSourceReviewPolicy(MatchedFlatExactPolicy):
    arm_id = "direct_source_review"
    strategy = "direct"

    def _resolve(self, state, request):
        self._refresh(state)
        return super()._resolve(state, request)


class GlobalRecomputePolicy(MatchedFlatExactPolicy):
    arm_id = "global_recompute"

    def initialize(self, bank, public_records):
        state = super().initialize(bank, public_records)
        state.original_models = state.hypotheses
        state.forecasts = []
        return state

    def update(self, state, observation):
        if isinstance(observation, ObservationReceipt):
            state.forecasts.append(state.partitions[observation.action_id])
        return super().update(state, observation)

    def _refresh(self, state, **kwargs):
        # No retained truth values, inferred vetoes or local joins. Replay the
        # immutable facts even on updates without a changed source.
        state.vetoes.clear()
        state.valid = {c: set() for _, c, _, _ in state.Proof}
        super()._refresh(state, **kwargs)
        if state.Reading:
            surviving = set(state.original_models.model_ids)
            unknown = state.original_models.includes_unknown
            for reading, forecast in zip(state.Reading, state.forecasts, strict=True):
                viable = {i for code, ids in forecast.branches
                          if code == reading["response_code"] for i in ids}
                known = {i for _, ids in forecast.branches for i in ids}
                surviving.difference_update(known - viable)
                if not any(code == reading["response_code"] for code, _ in forecast.branches):
                    surviving.clear()
                unknown &= forecast.unknown_possible
            state.hypotheses = HypothesisSet(sorted(surviving), unknown)
        self._rules(state, state.hypotheses.model_ids, state.hypotheses.includes_unknown)


class Native2BPolicy(MatchedFlatExactPolicy):
    arm_id = "native_2B"
    applicable_domains = ("warehouse_preflight",)

    def initialize(self, bank, public_records):
        self._native = public_records.get("native_solver_hook")
        if not callable(self._native):
            raise ValueError("missing warehouse native planner")
        return super().initialize(bank, public_records)

    def successor(self, state, request):
        result = self._native(dict(request))
        if not isinstance(result, SuccessorDecision):
            raise TypeError("native planner must return a SuccessorDecision")
        if (result.request_id, result.successor_kind) != (request["request_id"], request["successor_kind"]):
            raise ValueError("native decision does not match request")
        if result.artifact_hash in state.vetoes:
            result = SuccessorDecision(result.request_id, result.successor_kind, "failed_veto", False,
                                       None, None, strict_sha256((None, None)), reason="historical veto")
        state.last_successor = replace(result, used_native_solver=True)
        return state.last_successor


# This import is solely for dispatch. No flat policy uses the graph implementation.
from .revision_policy import HegelCEPRPolicy

ARM_REGISTRY = {
    "hegel_cepr_active": HegelCEPRPolicy,
    **{impl.arm_id: impl for impl in (
        MatchedFlatExactPolicy, IndexedFlatPolicy, SelectiveFlatActivePolicy, SelectiveFlatPassivePolicy,
        FlatArchivePolicy, MinimaxFlatPolicy, SharedStaticPolicy, StaticFeedbackPolicy, FixedOrderPolicy,
        RandomLegalPolicy, DirectSourceReviewPolicy, GlobalRecomputePolicy, Native2BPolicy,
    )},
}
if tuple(ARM_REGISTRY) != ACTIVE_ARMS:
    raise RuntimeError("active arm registry differs from protocol")


def make_policy(arm_id, *, ablation_id="none", candidate=None, fixed_order=(), forced_order=None,
                forced_rule=None):
    if arm_id == "hegel_cepr_active":
        return HegelCEPRPolicy(ablation_id=ablation_id, fixed_order=fixed_order,
                               forced_order=forced_order, forced_rule=forced_rule)
    if ablation_id != "none" or forced_order is not None or forced_rule is not None:
        raise ValueError("interventions apply only to the graph policy")
    if arm_id == FORCED_INDEXED:
        return IndexedFlatPolicy()
    if arm_id not in ARM_REGISTRY:
        raise ValueError(f"unknown active arm {arm_id}")
    if candidate and arm_id not in _SELECTABLE:
        raise ValueError("fixed baseline cannot be tuned")
    return ARM_REGISTRY[arm_id](candidate=candidate, fixed_order=fixed_order)


_SELECTABLE = {
    "indexed_flat": {"active", "fixed", "minimax", "one_step", "direct"},
    "selective_flat_active": {"active", "fixed", "minimax"},
    "fixed_order": {"fixed"},
    "shared_static": {"feedback"},
    "static_feedback": {"feedback"},
}


def _orders(names, depth, software, development, root=()):
    """Enumerate legal schedules, optionally after a particular first probe."""
    if software:
        remaining = [q for q in names if q not in root]
        for n in range(depth - len(root) + 1):
            for block in combinations(remaining, n):
                yield root + block
        return

    # A prefix may be useful on any development layout. Keep per-layout
    # travel and the mandatory confirmation/return reserve separate.
    layouts = [(s["transit_steps"], s.get("reserve_steps", {}), 0)
               for s in development if s.get("transit_steps")]
    frontier = [((), layouts)]
    for n in range(depth + 1):
        following = []
        for order, feasible in frontier:
            if n >= len(root):
                yield order
            if n == depth:
                continue
            choices = root if n < len(root) else names
            for q in choices:
                if q in order:
                    continue
                costs = []
                for transit, reserve, spent in feasible:
                    cost = spent + transit[order[-1] if order else "origin"][q]
                    home = reserve.get(q, transit[q]["origin"])
                    if cost + home <= DEFAULT_RESOURCE_CAPS.warehouse_adjacent_steps_max:
                        costs.append((transit, reserve, cost))
                if costs or not layouts:
                    following.append((order + (q,), costs))
        frontier = following


_FEEDBACK_LIMIT = 240
_TERMINAL_REPLIES = {"invariant", "baseline", "unstable"}


def _templates(names, forecasts, development, software, *, exhaustive):
    """All depth-two splits or a bounded search over reply-specific blocks.

    Compute conditional information gain separately within each public bank.
    A model number has no cross-family meaning. No labels, realized replies,
    rule fits or evaluation scores participate in this search.
    """
    multiplicities = Counter(tuple(sorted(parts.items())) for parts in forecasts)
    banks = [(count, {q: {y: frozenset(ids) for y, ids in p.branches} for q, p in parts})
             for parts, count in multiplicities.items()]

    @cache
    def split(path, action):
        gain = 0.
        replies = set()
        for count, bank in banks:
            groups = bank.get(action, {})
            sizes = {}
            for y, ids in groups.items():
                for q, answer in path:
                    ids = ids.intersection(bank.get(q, {}).get(answer, ()))
                if ids:
                    sizes[y] = len(ids)
            if len(sizes) > 1:
                total = sum(sizes.values())
                gain += count * sum(n * math.log2(total / n) for n in sizes.values())
                replies.update(sizes)
            elif not development:
                # Legacy alphabet-only callers request all syntactic splits.
                replies.update(groups)
        if not replies:
            return None
        return gain, tuple(sorted(replies - _TERMINAL_REPLIES))

    def follow(path, block, table, offset=0):
        if not block:
            return 0.
        # Software probes commute. Within a block, take the most informative
        # next split, rotating ties by reply. Spatial orders must stay intact.
        if software:
            block = block[offset:] + block[:offset]
            action = max(block, key=lambda q: (split(path, q) or (-1.,))[0])
        else:
            action = block[0]
        node = split(path, action)
        if node is None:
            return 0.
        gain, replies = node
        table[path] = action
        rest = tuple(q for q in block if q != action)
        for index, y in enumerate(replies):
            gain += follow((*path, (action, y)), rest, table, index)
        return gain

    yield {}
    depth = min(len(names), 2 if exhaustive else DEFAULT_RESOURCE_CAPS.acquisition_including_calibration)
    ranked = defaultdict(list)
    for root in names:
        first = split((), root)
        orders = tuple(_orders(names, depth, software, development, (root,)))
        if first is None or not orders:
            continue
        initial, replies = first
        options = []
        for y in replies:
            distinct = {}
            for order in orders:
                table = {}
                gain = follow(((root, y),), order[1:], table)
                height = max(map(len, table), default=0)
                distinct.setdefault(tuple(table.items()), (height, gain, table))
            options.append(tuple(distinct.values()))

        # Combine one block per reply, never a Cartesian product of full
        # recursive subtrees. On entropy ties, prefer different follow-ups
        # and interleave equally ranked roots instead of starving later ones.
        by_depth = defaultdict(list)
        for ordinal, blocks in enumerate(product(*options)):
            height = 1 + max((h for h, _, _ in blocks), default=0)
            gain = initial + sum(g for _, g, _ in blocks)
            diversity = len({q for _, _, table in blocks for q in table.values()})
            rows = by_depth[height]
            # Even without a transit matrix, retain at most the global
            # feedback budget per root and depth while ranking deep trees.
            push = heappush if exhaustive or len(rows) < _FEEDBACK_LIMIT else heappushpop
            push(rows, (gain, diversity, -ordinal, blocks))
        for height, rows in by_depth.items():
            for index, (gain, diversity, _, blocks) in enumerate(sorted(rows, reverse=True)):
                ranked[height].append((-gain, -diversity, index, root, blocks))

    remaining = _FEEDBACK_LIMIT - 1
    for height in sorted(ranked):
        rows = sorted(ranked[height])
        if not exhaustive:
            # Reserve independent slots for every reachable deeper horizon.
            limit = 24 if height <= 2 else remaining // (max(ranked) - height + 1)
            rows = rows[:limit]
            remaining -= len(rows)
        for _, _, _, root, blocks in rows:
            table = {_history_key(()): root}
            for _, _, block in blocks:
                table.update((_history_key(path), q) for path, q in block.items())
            yield table


def policy_candidates(arm_id, predictions, *, fixed_order=None, domain=None, development=()):
    """Generate policies from public partitions. Untyped fixtures retain arbitrary orders."""
    if arm_id not in _SELECTABLE:
        raise ValueError(f"{arm_id} has no trainable parameters")
    development = tuple(development)
    forecasts = [_partition_map(s["model_predictions"]) for s in development] or [_partition_map(predictions)]
    names = sorted({q for parts in forecasts for q in parts})
    software = domain == "release_preflight"
    yield dict(policy_id="direct", strategy="direct")
    for name in names:
        yield dict(policy_id="one_step:" + name, strategy="one_step", order=(name,))
    if "active" in _SELECTABLE[arm_id]:
        yield dict(policy_id="active", strategy="active")
        yield dict(policy_id="minimax", strategy="minimax")
    if fixed_order is not None and arm_id != "fixed_order":
        orders = (tuple(fixed_order),)
    else:
        depth = min(len(names), DEFAULT_RESOURCE_CAPS.acquisition_including_calibration)
        orders = _orders(names, depth, software, development)
    for order in orders:
        yield dict(policy_id="fixed:" + _history_key(order), strategy="fixed", order=order)
    if "feedback" in _SELECTABLE[arm_id]:
        for table in _templates(names, forecasts, development, software, exhaustive=arm_id == "shared_static"):
            yield dict(policy_id="feedback:" + strict_sha256(table), strategy="feedback", table=table)


def dev_leaf(candidate, predictions, model_id):
    """Trace a template on registered development predictions, without a port."""
    parts = _partition_map(predictions)
    path = []
    table = candidate["table"]
    while (key := _history_key(path)) in table:
        action = table[key]
        if action not in parts or len(path) >= 5:
            break
        replies = [y for y, ids in parts[action].branches if model_id in ids]
        if len(replies) != 1:
            break
        path.append((action, replies[0]))
    return tuple(path)


def _validate_roster(families):
    for f in families:
        assert_not_sealed_manifest(f, context="policy selection")
        assert_ancestry_allowed((f["family_id"],), context="policy selection")
    if (len(families) != 8 or len({r["family_id"] for r in families}) != 8
            or any(r.get("phase") != "development" for r in families)
            or len({r["domain"] for r in families}) != 1 or families[0]["domain"] not in ACTIVE_DOMAINS):
        raise ValueError("selection requires eight distinct development families from one domain")


def _cpu_time():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def select_arm_policy_on_dev(arm_id, families, candidates, evaluate, *, fit_leaves=None,
                             with_remaining_time=False, with_trial_ledgers=False, fatal_errors=()):
    """Freeze one policy using a complete eight-family development comparison.

    The evaluator receives a candidate and one development roster record. It
    returns counts of hard_failures, strict_useful_reuses, strict_completions,
    total_proxy, cpu_sec and the peak serialized state_bytes. Preparation time,
    failed candidates and child CPU count towards the selector budget. A timed
    evaluator can register live trial ledgers before any purchase, so even a
    signal during score transfer cannot lose or repeat a charge.
    """
    if arm_id not in _SELECTABLE:
        raise ValueError("cannot refit fixed policy")
    families = tuple(families)
    _validate_roster(families)
    cpu_limit = DEFAULT_RESOURCE_CAPS.selection_cpu_s_per_domain_per_selector
    byte_limit = DEFAULT_RESOURCE_CAPS.serialized_state_bytes_max
    start = _cpu_time()
    rows = []
    best = {}
    measured = 0.
    exhausted = False
    affinity = os.sched_getaffinity(0)
    metrics = ("hard_failures", "strict_useful_reuses", "strict_completions", "total_proxy", "cpu_sec")

    def elapsed():
        return max(_cpu_time() - start, measured)

    def expired(*_):
        raise TimeoutError("development CPU exhausted")

    def remaining():
        available = cpu_limit - elapsed()
        if available <= 0:
            expired()
        # Re-arm at every fork because the cell may have installed a shorter
        # timer. The callback also receives the hard ceiling for nested timers.
        signal.setitimer(signal.ITIMER_PROF, available)
        return available

    def reconcile():
        nonlocal measured
        if ledgers:
            # A family score may have been transferred in part or in full.
            # Replacement is idempotent even if SIGPROF interrupted this step.
            charges = [ledger.finalize_summary() for ledger in ledgers]
            row["total_proxy"] = sum(c.post_checkpoint_proxy_cost for c in charges)
            row["cpu_sec"] = sum(c.post_checkpoint_online_cpu_sec for c in charges)
            row["state_bytes"] = max(row["state_bytes"], max(c.peak_state_bytes for c in charges))
            measured = prior_cpu + row["cpu_sec"]

    active = False
    handler = signal.signal(signal.SIGPROF, expired)
    old_timer = signal.setitimer(signal.ITIMER_PROF, cpu_limit)
    try:
        os.sched_setaffinity(0, {min(affinity)})
        for candidate in candidates:
            prior_cpu = measured
            ledgers = []
            row = dict(candidate=dict(candidate), status="exhausted", state_bytes=0,
                       **dict.fromkeys(metrics, 0))
            active = True
            rows.append(row)
            try:
                remaining()
                if candidate["strategy"] == "feedback" and fit_leaves is not None:
                    votes = fit_leaves(candidate, families)
                    leaves = {_history_key(key): min(scores, key=lambda r: (-scores[r], r))
                              for key, scores in votes.items() if scores}
                    candidate = row["candidate"] = dict(candidate, leaves=leaves)
                row["state_bytes"] = len(canonical_json_bytes(candidate))
                for family in families:
                    if row["state_bytes"] > byte_limit:
                        raise MemoryError("serialized state exhausted")
                    seconds = remaining()
                    args = (candidate, family, seconds) if with_remaining_time else (candidate, family)
                    score = evaluate(*args, trial_ledgers=ledgers) if with_trial_ledgers else evaluate(*args)
                    for name in (*metrics, "state_bytes"):
                        value = score[name]
                        if not math.isfinite(value) or value < 0:
                            raise ValueError("invalid development score")
                    measured += score["cpu_sec"]
                    for name in metrics:
                        row[name] += score[name]
                    row["state_bytes"] = max(row["state_bytes"], score["state_bytes"])
                    if row["state_bytes"] > byte_limit:
                        raise MemoryError("serialized state exhausted")
                    if elapsed() > cpu_limit:
                        raise TimeoutError("development CPU exhausted")
                row["status"] = "ok"
            except (SealedSeedError, *fatal_errors):
                raise
            except (MemoryError, TimeoutError) as exc:
                row.update(status="exhausted", error=str(exc))
                exhausted = True
                partial = getattr(exc, "partial_score", None)
                if isinstance(partial, Mapping):
                    measured += float(partial.get("cpu_sec", 0.0))
                    for name in metrics:
                        row[name] += partial.get(name, 0)
                    row["state_bytes"] = max(row["state_bytes"], int(partial.get("state_bytes", 0)))
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                reconcile()
            active = False
            if row["status"] == "ok":
                rank = (row["hard_failures"], -row["strict_useful_reuses"], -row["strict_completions"],
                        row["total_proxy"], row["cpu_sec"], candidate["policy_id"])
                strategy = candidate["strategy"]
                pools = [strategy] if strategy in {"direct", "fixed", "one_step"} else []
                if strategy in _SELECTABLE[arm_id]:
                    pools.append("winner")
                for name in pools:
                    if name not in best or rank < best[name][0]:
                        best[name] = (rank, candidate)
            if elapsed() >= cpu_limit:
                exhausted = True
                break
    except TimeoutError as exc:
        exhausted = True
        if active:
            # Selector expiration can interrupt a cell timeout handler or
            # its finally block. Finish the same row after the one-shot timer.
            row.update(status="exhausted", error=str(exc))
            reconcile()
            if not rows or rows[-1] is not row:
                rows.append(row)
        elif not rows:
            rows.append(dict(candidate=None, status="exhausted", error=str(exc)))
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, handler)
        if old_timer[0]:
            signal.setitimer(signal.ITIMER_PROF, *old_timer)
        os.sched_setaffinity(0, affinity)
    winner = best.pop("winner", (None, None))[1]
    return dict(arm_id=arm_id, domain=families[0]["domain"],
                family_ids=[r["family_id"] for r in families], evaluated=rows, winner=winner,
                alternatives={name: entry[1] for name, entry in best.items()},
                cpu_sec=elapsed(), exhausted=exhausted)


def run_attribution_matrix(bank, replay, *, query_sequence, terminal_rule, fixed_order=()):
    """Isolate policy interventions at one immutable prefix checkpoint.

    The callback allocates a distinct post-checkpoint fork for each row. The
    explicit None versus empty order distinction preserves a zero-query trace.
    """
    if bank.protocol != PROTOCOL_NAME or not bank.verify_integrity():
        raise ValueError("invalid attribution checkpoint")

    def run(ablation_id="none", *, questions=False, terminal=False, refit=False):
        spec = dict(ablation_id=ablation_id, forced_order=tuple(query_sequence) if questions else None,
                    forced_rule=tuple(terminal_rule) if terminal else None,
                    source_refit=refit, fixed_order=tuple(fixed_order))
        return dict(**spec, bank_sha256=bank.bank_sha256, result=replay(bank, **spec))

    return {
        "frozen_queries": [run(name, questions=True) for name in ("none", "single_atom_only", "no_conflict_split")],
        "frozen_terminal": [run(name, terminal=True) for name in ("none", "no_acquisition", "fixed_acquisition")],
        "evidence_only": [run("mask_after_payment", questions=True)],
        "source_refit_only": [run(questions=True, refit=True)],
        "joint": [run("mask_after_payment", questions=True, refit=True)],
    }
