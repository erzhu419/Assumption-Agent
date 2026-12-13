"""Dual-layer guard (LogicalGuard g_v + SupportEnvelope S_v) and three-way routing classifier."""

from __future__ import annotations

from math import isfinite
from typing import Any, Mapping, Optional, Sequence

from cepr_drift.types import (
    GuardClause,
    HypothesisNode,
    LogicalGuard,
    ObservableContext,
    RoutingDecision,
    SupportEnvelope,
    SupportResult,
    VerifierVerdict,
)


def evaluate_clause(clause: GuardClause, ctx: ObservableContext) -> bool:
    """ deterministically evaluate an atomic GuardClause on an ObservableContext."""
    op = clause.op
    if op == "schema_hash_eq":
        return ctx.schema_signature == str(clause.value)
    if op == "has_key":
        return (clause.key in ctx.keys) == bool(clause.value)

    val = ctx.get_value(clause.key)
    if op == "==":
        return val is not None and str(val) == str(clause.value) if isinstance(val, str) or isinstance(clause.value, str) else val == clause.value
    if op == "!=":
        if val is None:
            return False
        if isinstance(val, str) or isinstance(clause.value, str):
            return str(val) != str(clause.value)
        return val != clause.value
    if op == "in":
        if val is None or not isinstance(clause.value, (tuple, list, frozenset, set)):
            return False
        allowed = {str(x) for x in clause.value}
        return str(val) in allowed
    if op == ">=":
        if not isinstance(val, (int, float)):
            return False
        return float(val) >= float(clause.value) - 1e-12
    if op == "<=":
        if not isinstance(val, (int, float)):
            return False
        return float(val) <= float(clause.value) + 1e-12
    raise ValueError(f"Unknown GuardClause op: {op!r}")


def evaluate_guard(guard: LogicalGuard, ctx: ObservableContext) -> bool:
    """Evaluate conjunctive LogicalGuard (<= 6 clauses) on a single ObservableContext."""
    return all(evaluate_clause(c, ctx) for c in guard.clauses)


def evaluate_guard_all(guard: LogicalGuard, contexts: Sequence[ObservableContext]) -> bool:
    """Return True iff guard holds on every ObservableContext in contexts."""
    if not contexts:
        return len(guard.clauses) == 0
    return all(evaluate_guard(guard, ctx) for ctx in contexts)


def _generate_candidate_clauses(
    positives: Sequence[ObservableContext],
    negatives: Sequence[ObservableContext],
) -> list[GuardClause]:
    """Generate atomic clauses holding on 100% of positives that reject >= 1 negative."""
    if not positives:
        return []

    candidates: list[GuardClause] = []

    # 1. Schema equality if uniform across positives
    pos_schemas = {c.schema_signature for c in positives}
    if len(pos_schemas) == 1:
        only_schema = next(iter(pos_schemas))
        candidates.append(GuardClause(key="__schema__", op="schema_hash_eq", value=only_schema))

    # 2. Key presence / absence uniform across positives
    all_keys = set()
    for c in positives:
        all_keys.update(c.keys)
    for c in negatives:
        all_keys.update(c.keys)

    for key in sorted(all_keys):
        pos_has = {key in c.keys for c in positives}
        if len(pos_has) == 1:
            candidates.append(GuardClause(key=key, op="has_key", value=next(iter(pos_has))))

    # 3. Categorical ==, in, !=
    cat_keys = sorted({k for c in positives for k, _ in c.categorical})
    for key in cat_keys:
        pos_vals = [c.categorical_dict().get(key) for c in positives]
        if any(v is None for v in pos_vals):
            continue
        uniq_pos = sorted({str(v) for v in pos_vals if v is not None})
        if len(uniq_pos) == 1:
            candidates.append(GuardClause(key=key, op="==", value=uniq_pos[0]))
        elif 2 <= len(uniq_pos) <= 4:
            candidates.append(GuardClause(key=key, op="in", value=tuple(uniq_pos)))

        neg_vals = sorted(
            {
                str(c.categorical_dict()[key])
                for c in negatives
                if key in c.categorical_dict() and str(c.categorical_dict()[key]) not in uniq_pos
            }
        )
        for nv in neg_vals:
            candidates.append(GuardClause(key=key, op="!=", value=nv))

    # 4. Numeric midpoint bounds (>= and <=) leaving generous margin for feasible twins
    num_keys = sorted({k for c in positives for k, _ in c.numeric})
    for key in num_keys:
        pos_nums = [c.numeric_dict().get(key) for c in positives]
        if any(v is None for v in pos_nums):
            continue
        p_floats = [float(v) for v in pos_nums if v is not None]
        min_pos = min(p_floats)
        max_pos = max(p_floats)

        neg_nums = [
            float(c.numeric_dict()[key])
            for c in negatives
            if key in c.numeric_dict()
        ]
        below_negs = [v for v in neg_nums if v < min_pos - 1e-9]
        if below_negs:
            # Midpoint threshold preserves safety margin around positives for feasible twins.
            thresh_lo = round(0.5 * (min_pos + max(below_negs)), 6)
            candidates.append(GuardClause(key=key, op=">=", value=thresh_lo))

        above_negs = [v for v in neg_nums if v > max_pos + 1e-9]
        if above_negs:
            thresh_hi = round(0.5 * (max_pos + min(above_negs)), 6)
            candidates.append(GuardClause(key=key, op="<=", value=thresh_hi))

    # Keep only clauses holding on 100% of positives and rejecting at least one negative
    valid: list[GuardClause] = []
    seen_digests: set[str] = set()
    for clause in candidates:
        if not all(evaluate_clause(clause, p) for p in positives):
            continue
        if negatives and all(evaluate_clause(clause, n) for n in negatives):
            continue
        sig = f"{clause.key}|{clause.op}|{clause.value!r}"
        if sig not in seen_digests:
            seen_digests.add(sig)
            valid.append(clause)
    return valid


def _clause_preference_rank(clause: GuardClause) -> tuple[int, str, str]:
    op_priority = {
        "==": 0,
        "schema_hash_eq": 1,
        "has_key": 2,
        "in": 3,
        ">=": 4,
        "<=": 4,
        "!=": 5,
    }
    return (op_priority.get(clause.op, 9), clause.key, repr(clause.value))


def induce_guard(
    positives: Sequence[ObservableContext],
    negatives: Sequence[ObservableContext],
    max_clauses: int = 6,
) -> LogicalGuard:
    """Induce a bounded conjunctive LogicalGuard (<= 6 clauses) via greedy + MRV cover."""
    cap = min(6, max(1, int(max_clauses)))
    if not positives or not negatives:
        return LogicalGuard(())

    candidates = _generate_candidate_clauses(positives, negatives)
    if not candidates:
        return LogicalGuard(())

    remaining_neg = list(negatives)
    chosen: list[GuardClause] = []

    while remaining_neg and len(chosen) < cap:
        best_clause: Optional[GuardClause] = None
        best_eliminated = 0
        best_rank: tuple[int, str, str] = (99, "", "")

        for clause in candidates:
            if clause in chosen:
                continue
            eliminated = sum(1 for n in remaining_neg if not evaluate_clause(clause, n))
            rank = _clause_preference_rank(clause)
            if eliminated > best_eliminated or (
                eliminated == best_eliminated and eliminated > 0 and rank < best_rank
            ):
                best_clause = clause
                best_eliminated = eliminated
                best_rank = rank

        if best_clause is None or best_eliminated == 0:
            break

        chosen.append(best_clause)
        remaining_neg = [n for n in remaining_neg if evaluate_clause(best_clause, n)]

    # Refine the greedy upper bound. Branch on the uncovered negative with
    # the fewest ways to reject it. Equivalent covers only need one clause.
    covers: dict[frozenset[int], GuardClause] = {}
    for clause in sorted(candidates, key=_clause_preference_rank):
        covered = frozenset(i for i, neg in enumerate(negatives) if not evaluate_clause(clause, neg))
        if covered:
            covers.setdefault(covered, clause)
    by_negative = [
        [covered for covered in covers if i in covered] for i in range(len(negatives))
    ]

    def search(uncovered: frozenset[int], slots: int) -> Optional[tuple[GuardClause, ...]]:
        if not uncovered:
            return ()
        if not slots:
            return None
        pivot = min(sorted(uncovered), key=lambda i: len(by_negative[i]))
        for covered in by_negative[pivot]:
            suffix = search(uncovered - covered, slots - 1)
            if suffix is not None:
                return (covers[covered],) + suffix
        return None

    bound = cap if remaining_neg else len(chosen) - 1
    for size in range(1, bound + 1):
        minimal = search(frozenset(range(len(negatives))), size)
        if minimal is not None:
            return LogicalGuard(minimal)
    return LogicalGuard(tuple(chosen[:cap]))


def _finite_margin(lo, hi, ratio, minimum):
    span = hi - lo
    scale = span if span > 1e-9 else 0.25 * max(abs(hi), abs(lo), 1.)
    margin = max(minimum, ratio * scale)
    return margin if isfinite(lo - margin) and isfinite(hi + margin) else 0.


def build_support_envelope(
    contexts: Sequence[ObservableContext],
    margin_ratio: float = 0.15,
    min_abs_margin: float = 1e-6,
) -> SupportEnvelope:
    """Construct an empirical SupportEnvelope S_v from observed positive contexts."""
    if not contexts:
        return SupportEnvelope()

    seen_schemas = frozenset(c.schema_signature for c in contexts)
    seen_keys = frozenset(k for c in contexts for k in c.keys)

    cat_map: dict[str, set[str]] = {}
    num_map: dict[str, list[float]] = {}

    for ctx in contexts:
        for k, v in ctx.categorical:
            cat_map.setdefault(k, set()).add(v)
        for k, v in ctx.numeric:
            num_map.setdefault(k, []).append(float(v))

    cat_tuples = tuple(
        sorted((k, tuple(sorted(vals))) for k, vals in cat_map.items())
    )

    num_tuples_list: list[tuple[str, float, float, float]] = []
    for k in sorted(num_map.keys()):
        vals = num_map[k]
        lo = min(vals)
        hi = max(vals)
        margin = _finite_margin(lo, hi, margin_ratio, min_abs_margin)
        num_tuples_list.append((k, lo, hi, margin))

    return SupportEnvelope(
        seen_schemas=seen_schemas,
        categorical_values=cat_tuples,
        numeric_bounds=tuple(num_tuples_list),
        seen_keys=seen_keys,
        sample_count=len(contexts),
    )


def extend_support_envelope(
    env: SupportEnvelope,
    new_contexts: Sequence[ObservableContext],
    margin_ratio: float = 0.15,
    min_abs_margin: float = 1e-6,
) -> SupportEnvelope:
    """Pure functional expansion of an empirical SupportEnvelope with newly verified contexts."""
    if not new_contexts:
        return env
    if env.sample_count == 0:
        return build_support_envelope(
            new_contexts, margin_ratio=margin_ratio, min_abs_margin=min_abs_margin
        )

    seen_schemas = set(env.seen_schemas) | {c.schema_signature for c in new_contexts}
    seen_keys = set(env.seen_keys) | {k for c in new_contexts for k in c.keys}

    cat_map: dict[str, set[str]] = {k: set(vals) for k, vals in env.categorical_values}
    for ctx in new_contexts:
        for k, v in ctx.categorical:
            cat_map.setdefault(k, set()).add(v)

    old_bounds = {k: (lo, hi) for k, lo, hi, _ in env.numeric_bounds}
    num_new: dict[str, list[float]] = {}
    for ctx in new_contexts:
        for k, v in ctx.numeric:
            num_new.setdefault(k, []).append(float(v))

    all_num_keys = sorted(set(old_bounds.keys()) | set(num_new.keys()))
    num_tuples: list[tuple[str, float, float, float]] = []
    for k in all_num_keys:
        candidates_lo: list[float] = []
        candidates_hi: list[float] = []
        if k in old_bounds:
            candidates_lo.append(old_bounds[k][0])
            candidates_hi.append(old_bounds[k][1])
        if k in num_new:
            candidates_lo.append(min(num_new[k]))
            candidates_hi.append(max(num_new[k]))
        lo = min(candidates_lo)
        hi = max(candidates_hi)
        margin = _finite_margin(lo, hi, margin_ratio, min_abs_margin)
        num_tuples.append((k, lo, hi, margin))

    return SupportEnvelope(
        seen_schemas=frozenset(seen_schemas),
        categorical_values=tuple(sorted((k, tuple(sorted(v))) for k, v in cat_map.items())),
        numeric_bounds=tuple(num_tuples),
        seen_keys=frozenset(seen_keys),
        sample_count=env.sample_count + len(new_contexts),
    )


def check_support(env: SupportEnvelope, ctx: ObservableContext) -> SupportResult:
    """Deterministically evaluate whether ctx lies inside empirical SupportEnvelope env."""
    if env.sample_count <= 0:
        return SupportResult(in_support=False, novelty_reasons=("empty_support",), distance=1.0)

    reasons: list[str] = []
    distance = 0.0

    if ctx.schema_signature not in env.seen_schemas:
        reasons.append(f"unseen_schema:{ctx.schema_signature}")
        distance += 1.0

    unexpected_keys = sorted(ctx.keys - env.seen_keys)
    if unexpected_keys:
        reasons.append(f"unseen_keys:{','.join(unexpected_keys)}")
        distance += 0.5 * len(unexpected_keys)

    cat_allowed = {k: set(vals) for k, vals in env.categorical_values}
    ctx_cat = ctx.categorical_dict()
    for k, val in sorted(ctx_cat.items()):
        if k not in cat_allowed:
            reasons.append(f"unseen_categorical_key:{k}")
            distance += 0.5
        elif val not in cat_allowed[k]:
            reasons.append(f"unseen_categorical:{k}={val}")
            distance += 1.0

    num_allowed = {k: (lo, hi, margin) for k, lo, hi, margin in env.numeric_bounds}
    ctx_num = ctx.numeric_dict()
    for k, val in sorted(ctx_num.items()):
        if not isfinite(val):
            reasons.append(f"nonfinite_numeric:{k}")
            distance += 1.
            continue
        if k not in num_allowed:
            reasons.append(f"unseen_numeric_key:{k}")
            distance += 0.5
            continue
        lo, hi, margin = num_allowed[k]
        denom = max(hi - lo + 2.0 * margin, 1.0)
        if val < lo - margin:
            gap = (lo - margin - val) / denom
            reasons.append(f"numeric_ood_low:{k}={val:.4g}<{lo - margin:.4g}")
            distance += max(0.1, gap)
        elif val > hi + margin:
            gap = (val - (hi + margin)) / denom
            reasons.append(f"numeric_ood_high:{k}={val:.4g}>{hi + margin:.4g}")
            distance += max(0.1, gap)

    return SupportResult(
        in_support=(len(reasons) == 0),
        novelty_reasons=tuple(reasons),
        distance=round(distance, 6),
    )


def check_support_all(
    env: SupportEnvelope,
    contexts: Sequence[ObservableContext],
) -> SupportResult:
    """Check whether every ObservableContext in contexts falls inside env."""
    if not contexts:
        return SupportResult(in_support=(env.sample_count > 0), novelty_reasons=(), distance=0.0)

    all_reasons: list[str] = []
    max_dist = 0.0
    for ctx in contexts:
        res = check_support(env, ctx)
        if not res.in_support:
            for r in res.novelty_reasons:
                if r not in all_reasons:
                    all_reasons.append(r)
            if res.distance > max_dist:
                max_dist = res.distance

    return SupportResult(
        in_support=(len(all_reasons) == 0),
        novelty_reasons=tuple(all_reasons),
        distance=max_dist,
    )


def observable_scope(ctx: ObservableContext) -> tuple:
    """Discrete coordinates of a witness, including which measurements were available."""
    return (ctx.schema_signature, ctx.categorical, ctx.keys, tuple(k for k, _ in ctx.numeric))


def check_witnessed_support(
    witnesses: Sequence[ObservableContext], contexts: Sequence[ObservableContext],
) -> bool:
    """Require a witnessed joint signature and numeric support conditional on it."""
    strata: dict[tuple, list[ObservableContext]] = {}
    for witness in witnesses:
        if all(isfinite(value) for _, value in witness.numeric):
            strata.setdefault(observable_scope(witness), []).append(witness)
    for ctx in contexts:
        group = strata.get(observable_scope(ctx))
        if not group or not all(isfinite(value) for _, value in ctx.numeric):
            return False
        envelope = build_support_envelope(group)
        if not check_support(envelope, ctx).in_support:
            return False
        # One-dimensional interpolation is supported. With jointly varying
        # measurements, demand a common local witness instead of multiplying
        # independently observed ranges into unwitnessed combinations.
        if sum(lo != hi for _, lo, hi, _ in envelope.numeric_bounds) > 1:
            if not any(check_support(build_support_envelope([row]), ctx).in_support for row in group):
                return False
    return bool(contexts)


def _node_dispatch_sort_key(node: HypothesisNode) -> tuple[int, int, int, int, int]:
    """Rank guard-matching nodes: specific scoped guards first, then priority, active status, recency."""
    clause_count = len(node.guard.clauses)
    has_clauses = 1 if clause_count > 0 else 0
    is_active = 1 if node.status == "active" else 0
    return (has_clauses, clause_count, node.priority, is_active, node.created_step)


def route_component_nodes(
    nodes: Sequence[HypothesisNode],
    contexts: Sequence[ObservableContext],
    enable_support_gate: bool = True,
) -> tuple[RoutingDecision, Optional[HypothesisNode], SupportResult]:
    """Three-way routing (IN_SUPPORT / OUT_OF_SUPPORT / REFUTED) for a single component."""
    live_nodes = [n for n in nodes if n.status != "revoked_poisoned"]
    if not live_nodes:
        return "REFUTED", None, SupportResult(in_support=False, novelty_reasons=("no_live_nodes",), distance=1.0)

    ranked = sorted(live_nodes, key=_node_dispatch_sort_key, reverse=True)
    guard_matched = [n for n in ranked if evaluate_guard_all(n.guard, contexts)]

    if not enable_support_gate:
        # Optimistic-scope ablation: any matching LogicalGuard is trusted without checking SupportEnvelope.
        if guard_matched:
            chosen = guard_matched[0]
            sup_res = check_support_all(chosen.support, contexts)
            return "IN_SUPPORT", chosen, sup_res
        return "REFUTED", ranked[0], SupportResult(in_support=False, novelty_reasons=("no_guard_match",), distance=1.0)

    # Full Dual-Layer Guard (g_v, S_v): require BOTH LogicalGuard and SupportEnvelope.
    best_guard_only_sup: Optional[SupportResult] = None
    for node in guard_matched:
        sup_res = check_support_all(node.support, contexts)
        if sup_res.in_support:
            return "IN_SUPPORT", node, sup_res
        if best_guard_only_sup is None or sup_res.distance < best_guard_only_sup.distance:
            best_guard_only_sup = sup_res

    # Check union support across all live nodes to distinguish OUT_OF_SUPPORT from in-domain REFUTED.
    union_env = SupportEnvelope()
    for node in live_nodes:
        if node.witness_contexts:
            union_env = extend_support_envelope(union_env, node.witness_contexts)
        elif node.support.sample_count > 0:
            # Merge directly if witness_contexts omitted
            union_sup_check = check_support_all(node.support, contexts)
            if union_sup_check.in_support:
                return "REFUTED", (guard_matched[0] if guard_matched else ranked[0]), union_sup_check

    if union_env.sample_count > 0:
        union_res = check_support_all(union_env, contexts)
        if not union_res.in_support:
            fallback_ref = guard_matched[0] if guard_matched else ranked[0]
            return "OUT_OF_SUPPORT", fallback_ref, union_res
        return "REFUTED", (guard_matched[0] if guard_matched else ranked[0]), union_res

    fallback_sup = best_guard_only_sup or SupportResult(
        in_support=False, novelty_reasons=("outside_all_node_supports",), distance=1.0
    )
    return "OUT_OF_SUPPORT", (guard_matched[0] if guard_matched else ranked[0]), fallback_sup


def classify_three_way_routing(
    nodes_by_component: Mapping[str, Sequence[HypothesisNode]],
    contexts: Sequence[ObservableContext],
    target_components: Optional[Sequence[str]] = None,
    enable_support_gate: bool = True,
    last_verdict: Optional[VerifierVerdict] = None,
) -> tuple[RoutingDecision, dict[str, HypothesisNode], dict[str, SupportResult]]:
    """Aggregate three-way routing across components."""
    # A coupled version is eligible only as the exact verified coalition.
    # If component-wise ranking splits it, eliminate that version as a unit
    # and rerank all affected members among complete alternatives.
    requested = set(nodes_by_component if target_components is None else target_components)
    eligible = {k: list(ns) for k, ns in nodes_by_component.items()}
    for ns in eligible.values():
        for n in ns:
            if requested.intersection(n.coupled_components):
                requested.update(n.coupled_components)
    while True:
        selected, details, decisions = {}, {}, []
        for key in sorted(requested):
            status, node, detail = route_component_nodes(eligible.get(key, ()), contexts,
                                                        enable_support_gate=enable_support_gate)
            decisions.append(status)
            details[key] = detail
            if node is not None:
                selected[key] = node
        split = {n.coupled_bundle_id for n in selected.values() if n.coupled_components and
                 (not n.coupled_bundle_id or any(
                     k not in selected or selected[k].coupled_bundle_id != n.coupled_bundle_id
                     or selected[k].coupled_components != n.coupled_components
                     for k in n.coupled_components))}
        if not split:
            break
        eligible = {k: [n for n in ns if not (n.coupled_components and n.coupled_bundle_id in split)]
                    for k, ns in eligible.items()}
    if last_verdict is not None and not last_verdict.passed:
        return "REFUTED", selected, details
    if "OUT_OF_SUPPORT" in decisions:
        return "OUT_OF_SUPPORT", selected, details
    if not decisions or "REFUTED" in decisions:
        return "REFUTED", selected, details
    return "IN_SUPPORT", selected, details
