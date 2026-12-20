"""Offline M3 v2 packing, sampling and frame checks on supplied configurations.

An optimizer selects unordered configurations within each (stratum, regime).
Only the subtype indicators participate in projection cuts. A separate checker
reconstructs the ordered slots and verifies each integer completion.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache, wraps
from graphlib import CycleError, TopologicalSorter
from heapq import nsmallest
from itertools import combinations, product
import json
from math import isfinite
import os
from time import monotonic
from types import MappingProxyType

from . import m14_lean_kernel as kernel
from . import m14_m3_sampler as sampler
from . import m14_m3_witness_grammar as _grammar
from .m14_contracts import LiveDispatchDisabledError
from .m14_m1_lean_runner import assert_zero_live_dispatch


LEAN_ENV = kernel.LEAN_ENV
EXCLUSION_TAXONOMY_V2 = sampler.EXCLUSION_TAXONOMY + (
    "EXC_SOLVER_TIMEOUT_UNKNOWN", "EXC_PREDECESSOR_CUT_UNREPRESENTABLE",
)
STRATA = sampler.STRATA
M3PRNG = sampler.M3PRNG
ExclusionError = sampler.ExclusionError
DEFAULT_SOLVE_TIMEOUT_SEC = 30.0
DEFAULT_PROJECTION_TIMEOUT_SEC = 300.0
DEFAULT_DRAW_TIMEOUT_SEC = 300.0
DEFAULT_REPLACEMENT_TIMEOUT_SEC = 300.0
MAX_WITNESS_EVAL_TUPLES = 1_000_000
_THIRD = ("3a", "3b")
_FOURTH = ("4a", "4b", "4c")
_REGIMES = ("primary", "1a", "1b", "2", *_THIRD, *_FOURTH)
_KAPPA = ("HD_HARDER", "HD_EASIER", "HD_TIED")
_checked = ContextVar("m3_v2_offline_scope", default=False)


def _offline():
    assert_zero_live_dispatch()
    if (os.environ.get("PYTHONDONTWRITEBYTECODE", "1") != "1"
            or os.environ.get("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "0") != "0"
            or os.environ.get("AUTHORIZED_LIVE_DISPATCHES", "0") != "0"):
        raise LiveDispatchDisabledError("M3 v2 requires offline mode and disabled bytecode writes")
    kernel._pins(LEAN_ENV)


def _entrypoint(fn):
    """Check pins on each entry, sharing that check across nested pair comparisons."""
    @wraps(fn)
    def checked(*args, **kwargs):
        if _checked.get():
            return fn(*args, **kwargs)
        _offline()
        token = _checked.set(True)
        try:
            return fn(*args, **kwargs)
        finally:
            _checked.reset(token)
    return checked


def _dependency_name(name):
    if type(name) is not str or not name.strip():
        raise ValueError("Expected a nonempty declaration name")
    return name


def _freeze_dependencies(edges):
    if (isinstance(edges, (str, bytes, bytearray, Mapping, Iterator))
            or not isinstance(edges, Collection)):
        raise ValueError("Reusable dependency collection required")
    return frozenset(map(_dependency_name, edges))


def _conflict_ancestry(config, ancestors_map):
    """External edges may add conflicts but cannot erase a certified path."""
    if ancestors_map is None:
        if "ancestors" not in config:
            raise ValueError("Missing validated ancestry")
        return config["ancestors"]
    if not isinstance(ancestors_map, Mapping):
        raise ValueError("Expected a mapping for ancestors_map")
    bound = config.get("ancestors", frozenset())
    if not ancestors_map:
        return bound
    return bound.union(*(_freeze_dependencies(ancestors_map[d])
                         for d in config["decls"] if d in ancestors_map))


@_entrypoint
def configs_conflict_v2(w1, w2, ancestors_map=None) -> bool:
    """Use both configurations' original, pre-projection ancestry."""
    a, b = w1["decls"], w2["decls"]
    anc_a = _conflict_ancestry(w1, ancestors_map)
    anc_b = _conflict_ancestry(w2, ancestors_map)
    return (not w1["footprint"].isdisjoint(w2["footprint"]) or not a.isdisjoint(b)
            or not w1["norm_stmts"].isdisjoint(w2["norm_stmts"])
            or not w1["proof_skeletons"].isdisjoint(w2["proof_skeletons"] - {None})
            or not b.isdisjoint(anc_a) or not a.isdisjoint(anc_b))


@_entrypoint
def diagnose_component_connectivity_descriptive(focals, ancestors_map):
    """Summarize the old focal graph without assigning selection keys or exclusions."""
    rows = tuple(focals)
    # Neutralizing the stratum label lets the frozen union-find return roots
    # even for mixed components. Use the original labels for the summary.
    roots = sampler.build_focal_conflict_graph(
        (dict(row, stratum_id="all") for row in rows), ancestors_map)
    strata = defaultdict(set)
    for row in rows:
        strata[roots[row["focal_key"]]].add(row["stratum_id"])
    sizes = Counter(roots.values())
    return dict(component_count=len(sizes), component_sizes=tuple(sorted(sizes.values(), reverse=True)),
                mixed_component_sizes=tuple(sorted(
                    (sizes[k] for k in sizes if len(strata[k]) > 1), reverse=True)))


class SolverStatus(str, Enum):
    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    TIMEOUT_UNKNOWN = "TIMEOUT_UNKNOWN"


class SolverTimeoutError(RuntimeError):
    code = "EXC_SOLVER_TIMEOUT_UNKNOWN"

    def __init__(self):
        super().__init__(self.code)


@dataclass(frozen=True)
class OptimalTriplesResult:
    status: SolverStatus
    min_imbalance: int | None = None
    optimal_triples: tuple = ()
    witnesses: dict = field(default_factory=dict)

    @property
    def exclusion_code(self):
        if self.status == SolverStatus.TIMEOUT_UNKNOWN:
            return SolverTimeoutError.code
        if self.status == SolverStatus.INFEASIBLE:
            return "EXC_REGIME_ALLOC_UNFILLED"
        return None


@dataclass(frozen=True)
class FeasibilityResult:
    status: SolverStatus
    feasible: bool
    witness: dict | None = None

    def __bool__(self):
        return self.feasible


@dataclass(frozen=True)
class _Quotas:
    strata: tuple
    primary: dict
    harder: dict
    easier: dict
    width: int
    total_m2: int
    m3_counts: dict
    m4_counts: dict


def _quotas(spec):
    """Synthetic overrides may shrink the compensating 1b/2 block from 3 to 0.

    Supply strata in order, seq_per_stratum in [3,6], total_m2, m3_counts,
    m4_counts and primary/min_harder/min_easier as scalars or by stratum.
    """
    if isinstance(spec, _Quotas):
        return spec
    spec = {} if spec is None else dict(spec)
    inferred = spec["primary"].keys() if isinstance(spec.get("primary"), Mapping) else STRATA
    strata = tuple(spec.pop("strata", sorted(inferred)))
    if not strata or strata != tuple(s for s in STRATA if s in strata):
        raise ValueError("Invalid strata")

    def counts(name, keys, default):
        values = spec.pop(name, default)
        if type(values) is int:
            values = dict.fromkeys(keys, values)
        if (not isinstance(values, Mapping) or set(values) - set(keys)
                or any(type(n) is not int or n < 0 for n in values.values())):
            raise ValueError(f"Invalid {name}")
        return {s: values.get(s, 0) for s in keys}

    n = spec.pop("seq_per_stratum", 6)
    total = spec.pop("total_m2", 16)
    p = counts("primary", strata, 24)
    h = counts("min_harder", strata, 6)
    e = counts("min_easier", strata, 6)
    third = counts("m3_counts", _THIRD, {"3a": 4, "3b": 4})
    fourth = counts("m4_counts", _FOURTH, {"4a": 4, "4b": 2, "4c": 2})
    if (spec or type(n) is not int or not 3 <= n <= 6
            or type(total) is not int or not 0 <= total <= len(strata) * (n - 3)
            or any(v > 24 for v in p.values())
            or sum(third.values()) != len(strata) or sum(fourth.values()) != len(strata)):
        raise ValueError("Invalid M3 v2 quotas")
    return _Quotas(strata, p, h, e, n - 3, total, third, fourth)


@_entrypoint
def m2_count_vectors_v2(strata_quotas=None):
    q = _quotas(strata_quotas)
    return tuple(v for v in product(range(q.width + 1), repeat=len(q.strata))
                 if sum(v) == q.total_m2)


@_entrypoint
def imbalance_B(m2_map):
    if any(type(k) is not int or not 0 <= k <= 3 for k in m2_map.values()):
        raise ValueError("Invalid Regime 2 count")
    return sum((k - 2) ** 2 for k in m2_map.values())


@_entrypoint
def slot_regime_requirements_v2(m2_map, m3_map, m4_map, strata_quotas=None):
    """Return slot -> (regime, ordinal) in canonical sequential-then-primary order."""
    q = _quotas(strata_quotas)
    if (any(set(m) != set(q.strata) for m in (m2_map, m3_map, m4_map))
            or any(type(k) is not int or not 0 <= k <= q.width for k in m2_map.values())
            or sum(m2_map.values()) != q.total_m2
            or Counter(m3_map.values()) != Counter(q.m3_counts)
            or Counter(m4_map.values()) != Counter(q.m4_counts)):
        raise ValueError("Invalid joint subtype maps")
    result = {}
    for s in q.strata:
        seq = [("1a", 1), *(("1b", j) for j in range(1, q.width - m2_map[s] + 1)),
               *(("2", j) for j in range(1, m2_map[s] + 1)), (m3_map[s], 1), (m4_map[s], 1)]
        for i, value in enumerate(seq, 1):
            result[f"{s}:seq:{i}"] = value
        for i in range(1, q.primary[s] + 1):
            result[f"{s}:prim:{i:02}"] = ("primary", i)
    return result


@_entrypoint
def seq_schedule_v2(prng, m2_map, m3_map, m4_map):
    """Freeze block, position and arm order on the six numeric slots in each stratum."""
    required = slot_regime_requirements_v2(m2_map, m3_map, m4_map)
    stream = "seq_schedule"
    blocks = sampler._blocks(prng, stream, [f"seq:{i}" for i in range(1, 7)], 1)
    schedule = []
    for block, slots in enumerate(blocks, 1):
        for slot in slots:
            tag, ordinal = required[slot]
            arms = ["G_11_demand_blind", "G_11_formal", "Static_Gross_Greedy"]
            if tag == "4a":
                arms.append("Recomputing_Marginal_Greedy")
            schedule.append(dict(slot_id=slot, gen=0, time_block=block,
                                 family_exec_index=len(schedule) + 1, regime_tag=tag, ordinal=ordinal,
                                 arm_order=[] if tag == "4c" else prng.shuffle(stream, sorted(arms))))
    return schedule


def _fits(slot, cfg, regime):
    return (cfg["stratum_id"] == slot.partition(":")[0] and cfg["regime_tag"] == regime
            and (regime != "primary" or cfg.get("kappa_regime") in _KAPPA))


def _collision(a, b, conflict_fn):
    return a["config_key"] == b["config_key"] or conflict_fn(a, b)


def _blocked(active, disqualified, conflict_fn):
    blocked = list(disqualified)
    for cfg in active.values():
        if any(_collision(cfg, prev, conflict_fn) for prev in blocked):
            return None
        blocked.append(cfg)
    return blocked


def _index_configuration(index, cfg):
    if not isinstance(cfg, Mapping) or "config_key" not in cfg:
        raise ValueError("Expected a configuration with config_key")
    try:
        previous = index.setdefault(cfg["config_key"], cfg)
    except TypeError as exc:
        raise ValueError("Invalid configuration key") from exc
    if previous != cfg:
        raise ValueError("Conflicting configuration copies share config_key")


def _unique(candidates):
    by_key = {}
    for cfg in candidates:
        _index_configuration(by_key, cfg)
    return tuple(by_key.values())


def _validate_exclusions(excluded, catalog_by_key, *, authoritative_catalog=None):
    """Check full historical rows, including bindings absent from the selection key."""
    index = catalog_by_key
    if authoritative_catalog is not None:
        index = dict(catalog_by_key)
        for cfg in _unique(authoritative_catalog):
            _index_configuration(index, cfg)
    for row in _unique(excluded):
        key = row["config_key"]
        if (authoritative_catalog is not None or key in index) and index.get(key) != row:
            raise ValueError("Invalid or stale historical exclusion")


class _SlotDomains(dict):
    """Reusable per-slot tuples shared by a draw, its solves and their checks."""

    @classmethod
    def materialize(cls, domains):
        if isinstance(domains, cls):
            return domains
        # Several slots can share one pool, including the same one-shot iterator.
        snapshot = dict(domains)
        pools = {}
        result = cls()
        result.by_key = {}
        for slot, cfgs in snapshot.items():
            if id(cfgs) not in pools:
                pool = {}
                for cfg in cfgs:
                    _index_configuration(result.by_key, cfg)
                    pool.setdefault(cfg["config_key"], cfg)
                pools[id(cfgs)] = tuple(pool.values())
            result[slot] = pools[id(cfgs)]
        return result


@_entrypoint
def verify_completion_v2(m2_map, m3_map, m4_map, witness, disqualified_exclusions,
                         conflict_fn, *, strata_quotas=None, active_assignments=None,
                         candidates_by_slot=None, authoritative_catalog=None) -> bool:
    """Independently check an ordered completion, including fixed and excluded roles."""
    q = _quotas(strata_quotas)
    required = slot_regime_requirements_v2(m2_map, m3_map, m4_map, q)
    active = active_assignments or {}
    excluded = tuple(disqualified_exclusions)
    try:
        domains = None if candidates_by_slot is None else _SlotDomains.materialize(candidates_by_slot)
        _validate_exclusions(excluded, {} if domains is None else domains.by_key,
                             authoritative_catalog=authoritative_catalog)
    except ValueError:
        return False
    if witness.keys() != required.keys() or any(witness.get(k) != v for k, v in active.items()):
        return False
    floors = Counter()
    for slot, cfg in witness.items():
        if (domains is not None and (slot in domains or slot not in active)
                and cfg not in domains.get(slot, ())):
            return False
        if not _fits(slot, cfg, required[slot][0]):
            return False
        if cfg["regime_tag"] == "primary":
            floors[cfg["stratum_id"], cfg["kappa_regime"]] += 1
    return (all(floors[s, "HD_HARDER"] >= q.harder[s] and floors[s, "HD_EASIER"] >= q.easier[s]
                for s in q.strata)
            and _blocked(witness, excluded, conflict_fn) is not None)


def _deadline(timeout_sec):
    if not isfinite(timeout_sec):
        raise ValueError("Nonfinite solver timeout")
    return monotonic() + timeout_sec


def _remaining(deadline, *, now=None):
    left = deadline - (monotonic() if now is None else now)
    if not isfinite(left) or left <= 0:
        raise SolverTimeoutError()
    return left


def _edges(rows, conflict_fn, deadline):
    for i, a in enumerate(rows):
        _remaining(deadline)
        for j in range(i):
            if _collision(a, rows[j], conflict_fn):
                yield i, j


def _run_cp(model, variables, deadline):
    from ortools.sat.python import cp_model

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = _remaining(deadline)
    status = solver.solve(model)
    _remaining(deadline)
    if status == cp_model.INFEASIBLE:
        return None
    if status != cp_model.OPTIMAL:
        # A feasible incumbent cannot certify the minimum or exhaustive projection.
        raise SolverTimeoutError()
    return {i for i, var in enumerate(variables) if solver.value(var)}


class _Highs:
    """Sparse binary MILP rows with closed integer bounds."""

    def __init__(self, size):
        self.cost = [0] * size
        self.rows, self.cols, self.data = [], [], []
        self.lower, self.upper = [], []

    def add(self, indices, lo, hi=None, *, extra=()):
        for j in indices:
            self.rows.append(len(self.lower))
            self.cols.append(j)
            self.data.append(1)
        for j, value in extra:
            self.rows.append(len(self.lower))
            self.cols.append(j)
            self.data.append(value)
        self.lower.append(lo)
        self.upper.append(lo if hi is None else hi)

    def solve(self, deadline):
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix

        matrix = csc_matrix((self.data, (self.rows, self.cols)),
                            shape=(len(self.lower), len(self.cost)), dtype=float)
        result = milp(self.cost, integrality=1, bounds=Bounds(0, 1),
                      constraints=LinearConstraint(matrix, self.lower, self.upper),
                      options={"mip_rel_gap": 0.0, "time_limit": _remaining(deadline)})
        _remaining(deadline)
        if result.status == 2:
            return None
        if result.status != 0 or result.x is None:
            raise SolverTimeoutError()
        # Check the rounded binary point against every row, including the no-goods.
        x = np.rint(result.x)
        lhs = matrix @ x
        if (not np.all(np.isin(x, [0, 1])) or not np.all(np.abs(x - result.x) <= 1e-6)
                or not np.all(lhs >= self.lower) or not np.all(lhs <= self.upper)
                or abs(result.fun - x @ self.cost) > 1e-6):
            raise SolverTimeoutError()
        return set(np.flatnonzero(x))


def _indicator_groups(q, active):
    """Restrict map indicators by the exact positions of committed slots."""
    groups = {}
    valid_slots = set()
    for s in q.strata:
        for i in range(1, q.primary[s] + 1):
            slot = f"{s}:prim:{i:02}"
            valid_slots.add(slot)
            if slot in active and not _fits(slot, active[slot], "primary"):
                return None
        seq = []
        for i in range(1, q.width + 4):
            slot = f"{s}:seq:{i}"
            valid_slots.add(slot)
            if slot in active:
                cfg = active[slot]
                if cfg["stratum_id"] != s or cfg["regime_tag"] not in _REGIMES:
                    return None
                seq.append(cfg["regime_tag"])
            else:
                seq.append(None)
        if seq[0] not in (None, "1a"):
            return None
        groups[s, 2] = tuple(k for k in range(q.width + 1) if all(
            tag is None or tag == ("1b" if j < q.width - k else "2")
            for j, tag in enumerate(seq[1:-2])))
        groups[s, 3] = tuple(tag for tag in _THIRD if seq[-2] in (None, tag))
        groups[s, 4] = tuple(tag for tag in _FOURTH if seq[-1] in (None, tag))
    if not all(groups.values()) or not active.keys() <= valid_slots:
        return None
    return groups


def _cp_projection(q, rows, active, groups, edges, deadline):
    """CP-SAT counts selected configurations directly, crediting committed slots."""
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x{i}") for i in range(len(rows))]
    z = {(s, t, k): model.new_bool_var(f"{s}_{t}_{k}")
         for (s, t), keys in groups.items() for k in keys}
    for (s, t), keys in groups.items():
        model.add_exactly_one(z[s, t, k] for k in keys)
    for i, j in edges:
        model.add(x[i] + x[j] <= 1)

    counts = defaultdict(list)

    def credit(cfg, var):
        s, tag = cfg["stratum_id"], cfg["regime_tag"]
        counts[s, tag].append(var)
        if tag == "primary":
            counts[s, cfg["kappa_regime"]].append(var)

    for cfg in active.values():
        credit(cfg, 1)
    for cfg, var in zip(rows, x, strict=True):
        credit(cfg, var)

    for s in q.strata:
        model.add(sum(counts[s, "primary"]) == q.primary[s])
        model.add(sum(counts[s, "HD_HARDER"]) >= q.harder[s])
        model.add(sum(counts[s, "HD_EASIER"]) >= q.easier[s])
        model.add(sum(counts[s, "1a"]) == 1)
        m2 = sum(k * z[s, 2, k] for k in groups[s, 2])
        model.add(sum(counts[s, "2"]) == m2)
        model.add(sum(counts[s, "1b"]) == q.width - m2)
        for t, tags in ((3, _THIRD), (4, _FOURTH)):
            for tag in tags:
                model.add(sum(counts[s, tag]) == z.get((s, t, tag), 0))
    model.add(sum(k * v for (_, t, k), v in z.items() if t == 2) == q.total_m2)
    for tag, total in (q.m3_counts | q.m4_counts).items():
        model.add(sum(v for (_, _, k), v in z.items() if k == tag) == total)

    cost = sum((k - 2) ** 2 * v for (_, t, k), v in z.items() if t == 2)
    model.minimize(cost)
    variables = [*x, *z.values()]
    locked = False
    while (chosen := _run_cp(model, variables, deadline)) is not None:
        selected = [key for i, key in enumerate(z, len(x)) if i in chosen]
        yield chosen, selected
        if not locked:
            model.add(cost == sum((k - 2) ** 2 for _, t, k in selected if t == 2))
            model.clear_objective()
            locked = True
        model.add(sum(z[key] for key in selected) <= len(selected) - 1)


def _highs_projection(q, rows, active, groups, edges, deadline):
    """Independent MILP using explicit columns, residual demands and global row sums."""
    z = {}
    for (s, t), keys in groups.items():
        for key in keys:
            z[s, t, key] = len(rows) + len(z)
    model = _Highs(len(rows) + len(z))
    for i, j in edges:
        model.add([i, j], 0, 1)
    for s in q.strata:
        local = {i: c for i, c in enumerate(rows) if c["stratum_id"] == s}
        fixed = [c for c in active.values() if c["stratum_id"] == s]
        credit = Counter(c["regime_tag"] for c in fixed)
        for t in (2, 3, 4):
            model.add([z[s, t, k] for k in groups[s, t]], 1)
        for tag in _REGIMES:
            columns = [i for i, c in local.items() if c["regime_tag"] == tag]
            target = {"primary": q.primary[s], "1a": 1}.get(tag, 0)
            extra = []
            if tag in ("1b", "2"):
                # Subtract the chosen indicator's entire local demand.
                extra = [(z[s, 2, k], -k if tag == "2" else k - q.width) for k in groups[s, 2]]
            elif tag in (*_THIRD, *_FOURTH):
                key = s, int(tag[0]), tag
                if key in z:
                    extra = [(z[key], -1)]
            model.add(columns, target - credit[tag], extra=extra)
        for kind, floor in (("HD_HARDER", q.harder[s]), ("HD_EASIER", q.easier[s])):
            need = floor - sum(c["regime_tag"] == "primary" and c["kappa_regime"] == kind
                               for c in fixed)
            model.add([i for i, c in local.items() if c["regime_tag"] == "primary"
                       and c["kappa_regime"] == kind], need, q.primary[s])

    for tag, total in {"2": q.total_m2, **q.m3_counts, **q.m4_counts}.items():
        model.add([i for i, c in enumerate(rows) if c["regime_tag"] == tag],
                  total - sum(c["regime_tag"] == tag for c in active.values()))
    objective = [(i, (k - 2) ** 2) for (_, t, k), i in z.items() if t == 2]
    for i, coeff in objective:
        model.cost[i] = coeff
    locked = False
    while (chosen := model.solve(deadline)) is not None:
        selected = [key for key, i in z.items() if i in chosen]
        yield chosen, selected
        if not locked:
            model.add([], sum(model.cost[i] for i in chosen), extra=objective)
            model.cost = [0] * len(model.cost)
            locked = True
        model.add([z[key] for key in selected], 0, len(selected) - 1)


def _optimize(project, candidates, conflict_fn, active_assignments, disqualified_exclusions,
              strata_quotas, timeout_sec, return_witnesses):
    deadline = _deadline(timeout_sec)
    q = _quotas(strata_quotas)
    active = dict(active_assignments or {})
    excluded = tuple(disqualified_exclusions)
    empty = OptimalTriplesResult(SolverStatus.INFEASIBLE)
    try:
        _remaining(deadline)
        catalog = _unique(candidates)
        by_key = {c["config_key"]: c for c in catalog}
        _validate_exclusions(excluded, by_key)
        _remaining(deadline)
        if any(by_key.get(cfg["config_key"]) != cfg for cfg in active.values()):
            return empty
        groups = _indicator_groups(q, active)
        blocked = _blocked(active, excluded, conflict_fn)
        _remaining(deadline)
        if groups is None or blocked is None:
            return empty
        rows = tuple(c for c in catalog
                     if c["stratum_id"] in q.strata and c["regime_tag"] in _REGIMES
                     and (c["regime_tag"] != "primary" or c.get("kappa_regime") in _KAPPA)
                     and not any(_collision(c, b, conflict_fn) for b in blocked))
        edges = _edges(rows, conflict_fn, deadline)
        seen, witnesses, best = set(), {}, None
        for chosen, selected in project(q, rows, active, groups, edges, deadline):
            by_group = {(s, t): k for s, t, k in selected}
            if len(selected) != len(groups) or by_group.keys() != groups.keys():
                raise RuntimeError("Invalid indicator solution")
            triple = tuple(tuple(by_group[s, t] for s in q.strata) for t in (2, 3, 4))
            maps = tuple(dict(zip(q.strata, values, strict=True)) for values in triple)
            cost = imbalance_B(maps[0])
            if triple in seen or best is not None and cost != best:
                raise RuntimeError("Invalid optimum projection")
            supplies = defaultdict(list)
            for i, c in enumerate(rows):
                if i in chosen:
                    supplies[c["stratum_id"], c["regime_tag"]].append(c)
            completion = dict(active)
            for slot, (tag, _) in slot_regime_requirements_v2(*maps, q).items():
                if slot not in completion:
                    completion[slot] = supplies[slot.partition(":")[0], tag].pop()
            if any(supplies.values()) or not verify_completion_v2(
                    *maps, completion, excluded, conflict_fn, strata_quotas=q, active_assignments=active):
                raise RuntimeError("Invalid solver completion")
            seen.add(triple)
            best = cost
            if return_witnesses:
                witnesses[triple] = completion
        _remaining(deadline)
        if not seen:
            return empty
        triples = tuple(sorted(seen))
        return OptimalTriplesResult(SolverStatus.OPTIMAL, best, triples,
                                    {k: witnesses[k] for k in triples} if return_witnesses else {})
    except SolverTimeoutError:
        # Incomplete enumeration cannot supply a draw, even after B* was proved.
        return OptimalTriplesResult(SolverStatus.TIMEOUT_UNKNOWN)


@_entrypoint
def solve_optimal_triples_cpsat(candidates, conflict_fn, active_assignments=None,
                                disqualified_exclusions=(), *, strata_quotas=None,
                                timeout_sec=DEFAULT_PROJECTION_TIMEOUT_SEC, return_witnesses=False):
    """Minimize B and enumerate the entire optimal support with deterministic CP-SAT."""
    return _optimize(_cp_projection, candidates, conflict_fn, active_assignments,
                     disqualified_exclusions, strata_quotas, timeout_sec, return_witnesses)


@_entrypoint
def solve_optimal_triples_highs(candidates, conflict_fn, active_assignments=None,
                                disqualified_exclusions=(), *, strata_quotas=None,
                                timeout_sec=DEFAULT_PROJECTION_TIMEOUT_SEC, return_witnesses=False):
    """Compute the same projection using an independent sparse binary MILP."""
    return _optimize(_highs_projection, candidates, conflict_fn, active_assignments,
                     disqualified_exclusions, strata_quotas, timeout_sec, return_witnesses)


@_entrypoint
def global_feasible_v2(m2_map, m3_map, m4_map, active_assignments, disqualified_exclusions,
                       pending_slots, candidates_by_slot, conflict_fn, *, solver="cpsat",
                       timeout_sec=DEFAULT_SOLVE_TIMEOUT_SEC, strata_quotas=None,
                       authoritative_catalog=None, _deadline_at: float | None = None):
    """Test a fixed map against actual per-slot domains and return a checked completion."""
    deadline = _deadline(timeout_sec) if _deadline_at is None else _deadline_at
    _remaining(deadline)
    if solver not in ("cpsat", "highs", "bruteforce"):
        raise ValueError("Unknown solver")
    q = _quotas(strata_quotas)
    maps = m2_map, m3_map, m4_map
    required = slot_regime_requirements_v2(*maps, q)
    pending = tuple(pending_slots)
    excluded = tuple(disqualified_exclusions)
    active = dict(active_assignments)
    catalog = _SlotDomains.materialize(candidates_by_slot)
    _validate_exclusions(excluded, catalog.by_key, authoritative_catalog=authoritative_catalog)
    blocked = _blocked(active, excluded, conflict_fn)
    _remaining(deadline)
    no = FeasibilityResult(SolverStatus.INFEASIBLE, False)
    if (blocked is None or len(active) + len(pending) != len(required)
            or set(active).union(pending) != required.keys()
            or any(not _fits(slot, cfg, required[slot][0])
                   or (slot in catalog and cfg not in catalog[slot]) for slot, cfg in active.items())):
        return no

    rows, slots, domains = [], [], {}
    for slot in pending:
        _remaining(deadline)
        start = len(rows)
        for cfg in catalog.get(slot, ()):
            if (_fits(slot, cfg, required[slot][0])
                    and not any(_collision(cfg, b, conflict_fn) for b in blocked)):
                rows.append(cfg)
                slots.append(slot)
        _remaining(deadline)
        if start == len(rows):
            return no
        domains[slot] = range(start, len(rows))

    def valid(assignment):
        verified = verify_completion_v2(*maps, assignment, excluded, conflict_fn,
                                        strata_quotas=q, active_assignments=active,
                                        candidates_by_slot=catalog)
        _remaining(deadline)
        return verified

    if not pending or solver == "bruteforce":
        for choice in product(*domains.values()):
            _remaining(deadline)
            completion = {**active, **{slots[i]: rows[i] for i in choice}}
            if valid(completion):
                return FeasibilityResult(SolverStatus.FEASIBLE, True, completion)
        return no

    floors = []
    for s in q.strata:
        for kind, minimum in (("HD_HARDER", q.harder[s]), ("HD_EASIER", q.easier[s])):
            def contributes(c):
                return (c["stratum_id"] == s and c["regime_tag"] == "primary"
                        and c["kappa_regime"] == kind)
            need = minimum - sum(map(contributes, active.values()))
            if need > 0:
                members = [i for i, c in enumerate(rows) if contributes(c)]
                if len(members) < need:
                    return no
                floors.append((members, need))

    edges = _edges(rows, conflict_fn, deadline)
    if solver == "cpsat":
        from ortools.sat.python import cp_model

        model = cp_model.CpModel()
        x = [model.new_bool_var(f"slot{i}") for i in range(len(rows))]
        for domain in domains.values():
            model.add_exactly_one(x[i] for i in domain)
        for i, j in edges:
            model.add(x[i] + x[j] <= 1)
        for members, minimum in floors:
            model.add(sum(x[i] for i in members) >= minimum)
        chosen = _run_cp(model, x, deadline)
    else:
        model = _Highs(len(rows))
        for domain in domains.values():
            model.add(domain, 1)
        for i, j in edges:
            model.add([i, j], 0, 1)
        for members, minimum in floors:
            model.add(members, minimum, len(rows))
        chosen = model.solve(deadline)
    if chosen is None:
        return no
    completion = {**active, **{slots[i]: rows[i] for i in sorted(chosen)}}
    if not valid(completion):
        raise RuntimeError("Invalid fixed-map solver completion")
    return FeasibilityResult(SolverStatus.FEASIBLE, True, completion)


@_entrypoint
def draw_joint_subtype_triple_v2(prng, optimal_triples):
    """Draw one map uniformly. ASCII tag order agrees with UTF-8 byte order."""
    if isinstance(optimal_triples, OptimalTriplesResult):
        if optimal_triples.status not in (SolverStatus.OPTIMAL, SolverStatus.INFEASIBLE):
            raise SolverTimeoutError()
        optimal_triples = optimal_triples.optimal_triples
    triples = sorted(set(optimal_triples))
    if not triples:
        raise ExclusionError("EXC_REGIME_ALLOC_UNFILLED")
    return triples[prng.unbiased_randbelow("joint_subtype_triple_v2", len(triples))]


@_entrypoint
def two_stage_draw_slot_v2(prng, stream_tag, slot_id, m2_map, m3_map, m4_map,
                           active_assignments, disqualified_exclusions, pending_slots,
                           candidates_by_slot, conflict_fn, *, solver="cpsat",
                           timeout_sec=DEFAULT_DRAW_TIMEOUT_SEC, strata_quotas=None,
                           authoritative_catalog=None, _deadline_at: float | None = None):
    """Commit one uniformly drawn completable focal and then a configuration of it."""
    deadline = _deadline(timeout_sec) if _deadline_at is None else _deadline_at
    _remaining(deadline)
    pending = tuple(pending_slots)
    maps = m2_map, m3_map, m4_map
    required = slot_regime_requirements_v2(*maps, strata_quotas)
    if (not pending or slot_id != pending[0] or slot_id in active_assignments
            or pending != tuple(s for s in required if s in pending)):
        raise ValueError("Expected pending slots in strict canonical order")
    excluded = tuple(disqualified_exclusions)
    if not excluded:
        req_slots = tuple(required)
        k = len(active_assignments)
        if set(active_assignments) != set(req_slots[:k]) or pending != req_slots[k:]:
            raise ValueError("Initial draw requires a contiguous canonical prefix")
    phase = "reserve_draw_v2" if excluded else "joint_draw_v2"
    if stream_tag != f"{phase}:{slot_id.partition(':')[0]}":
        raise ValueError("Invalid stream tag")
    catalog = _SlotDomains.materialize(candidates_by_slot)
    _validate_exclusions(excluded, catalog.by_key, authoritative_catalog=authoritative_catalog)
    options = defaultdict(dict)
    for cfg in catalog.get(slot_id, ()):
        trial = dict(active_assignments)
        trial[slot_id] = cfg
        now = monotonic()
        solve_deadline = min(deadline, now + DEFAULT_SOLVE_TIMEOUT_SEC)
        budget = _remaining(solve_deadline, now=now)
        if global_feasible_v2(*maps, trial, excluded, pending[1:], catalog, conflict_fn,
                              solver=solver, timeout_sec=budget, strata_quotas=strata_quotas,
                              _deadline_at=solve_deadline).feasible:
            options[cfg["focal_key"]][cfg["config_key"]] = cfg
    if not options:
        _remaining(deadline)
        raise ExclusionError("EXC_RESERVE_EXHAUSTED" if excluded else "EXC_REGIME_ALLOC_UNFILLED")
    _remaining(deadline)
    focal = sorted(options)[prng.unbiased_randbelow(stream_tag, len(options))]
    group = options[focal]
    chosen = group[sorted(group)[prng.unbiased_randbelow(stream_tag, len(group))]]
    _remaining(deadline)
    active_assignments[slot_id] = chosen
    return chosen


@_entrypoint
def replace_disqualified_slots_v2(prng, m2_map, m3_map, m4_map, active_assignments,
                                 disqualified_exclusions, newly_disqualified_slots,
                                 candidates_by_slot, conflict_fn, slot_metadata, *,
                                 solver="cpsat", timeout_sec=DEFAULT_REPLACEMENT_TIMEOUT_SEC,
                                 strata_quotas=None, authoritative_catalog=None):
    """Pre-freeze only. Block all losses before drawing the first replacement."""
    if type(disqualified_exclusions) is not list:
        raise ValueError("disqualified_exclusions must be an unbounded list")
    if type(active_assignments) is not dict or type(slot_metadata) is not dict:
        raise ValueError("Invalid reserve request: roster and metadata must be plain dictionaries")
    deadline = _deadline(timeout_sec)
    domains = _SlotDomains.materialize(candidates_by_slot)
    _validate_exclusions(disqualified_exclusions, domains.by_key, authoritative_catalog=authoritative_catalog)
    maps = m2_map, m3_map, m4_map
    q = _quotas(strata_quotas)
    required = slot_regime_requirements_v2(*maps, q)
    if (active_assignments.keys() != required.keys() or slot_metadata.keys() != required.keys()
            or not isinstance(newly_disqualified_slots, Mapping)
            or not newly_disqualified_slots.keys() <= required.keys()
            or any(type(code) is not str or code not in sampler.RESERVE_CODES
                   for code in newly_disqualified_slots.values())):
        raise ValueError("Invalid reserve request")
    for slot, (regime, ordinal) in required.items():
        meta = slot_metadata[slot]
        if (not isinstance(meta, Mapping) or meta.get("slot_id", slot) != slot
                or type(meta.get("gen")) is not int or meta["gen"] < 0
                or meta.get("ordinal", ordinal) != ordinal
                or meta.get("regime_tag", regime) != regime):
            raise ValueError("Invalid pre-replacement metadata")

    # Unlike a partial draw, every slot must have an authoritative pre-loss row.
    if not required.keys() <= domains.keys() or not verify_completion_v2(
            *maps, active_assignments, disqualified_exclusions, conflict_fn,
            strata_quotas=q, active_assignments=active_assignments, candidates_by_slot=domains):
        raise ValueError("Invalid or stale pre-loss roster")

    pending = [s for s in required if s in newly_disqualified_slots]
    old = {s: next(row for row in domains[s] if row == active_assignments[s]) for s in pending}
    # Losses stand even when there is no time left to start the first draw.
    complete_excluded = tuple(disqualified_exclusions) + tuple(old.values())
    disqualified_exclusions.extend(old.values())
    assert tuple(disqualified_exclusions) == complete_excluded
    staged_active = {s: row for s, row in active_assignments.items() if s not in old}
    staged_meta = dict(slot_metadata)
    log = []
    for index, slot in enumerate(pending):
        now = monotonic()
        draw_deadline = min(deadline, now + DEFAULT_DRAW_TIMEOUT_SEC)
        budget = _remaining(draw_deadline, now=now)
        try:
            chosen = two_stage_draw_slot_v2(
                prng, "reserve_draw_v2:" + slot.partition(":")[0], slot, *maps, staged_active,
                complete_excluded, pending[index:], domains, conflict_fn,
                solver=solver, timeout_sec=budget, strata_quotas=q, _deadline_at=draw_deadline)
        except ExclusionError:
            _remaining(deadline)
            raise
        meta = staged_meta[slot]
        staged_meta[slot] = {**meta, "gen": meta["gen"] + 1}
        log.append(dict(slot_id=slot, reason=newly_disqualified_slots[slot],
                        old_config_key=old[slot]["config_key"], new_config_key=chosen["config_key"],
                        gen=staged_meta[slot]["gen"]))
    _remaining(deadline)
    valid = verify_completion_v2(*maps, staged_active, complete_excluded, conflict_fn,
                                 strata_quotas=q, candidates_by_slot=domains)
    _remaining(deadline)
    if not valid:
        raise ValueError("Invalid post-replacement completion")
    for slot in pending:
        active_assignments[slot] = staged_active[slot]
        slot_metadata[slot] = staged_meta[slot]
    return log


# Candidate-frame certification and witness selection share the unchanged
# structural type tags and six-field selection keys with the signed protocol.
SYNTHETIC_ORIGIN = "SYNTHETIC_GATE_A_V2_FROM_34_PUBLIC_ONLY"
REAL_ORIGIN = "REAL_GATE_B_V2_EXTRACTED"
_FRAME_BASE = {
    "config_key", "fan_in", "fixture_origin", "kappa_regime",
    "regime_eligibility", "residual_menu_ambiguity_after_pub_cex",
}
_FRAME_KEYS = _FRAME_BASE | {"decls", "footprint", "norm_stmts", "proof_skeletons", "cut_digests"}


def _selection_fields(row):
    """Project only the unchanged §2.3 fields into the signed structural checker."""
    if type(row) is not dict or row.keys() != _FRAME_KEYS:
        raise ValueError("Missing or unexpected v2 frame fields")
    _, _, focals, _, _, _ = sampler._array(row["config_key"], 6)
    names = [f[2] for f in focals]
    # The caller has already checked every v2 origin. The old checker also
    # verifies membership of *every* owner against the frozen 34-module list.
    fields = {field: row[field] for field in _FRAME_BASE}
    fields["fixture_origin"] = sampler.SYNTHETIC if row["fixture_origin"] == SYNTHETIC_ORIGIN else sampler.REAL
    fields["norm_stmt_sha256"] = [row["norm_stmts"][n] for n in names]
    fields["proof_skeleton_sha256"] = [row["proof_skeletons"][n] for n in names]
    return fields


def _freeze_role_graph(graph, decls):
    """Snapshot all supplied rows, including known non-role intermediates."""
    if not decls <= graph.keys():
        raise ValueError("Missing declaration dependencies")
    frozen = {}
    for name, edges in graph.items():
        frozen[_dependency_name(name)] = _freeze_dependencies(edges)
        if name in frozen[name]:
            raise ValueError("Dependency graph has a self-loop")
    return frozen


def _check_transitivity(ancestors, direct):
    """Follow all known paths, including switches between direct and ancestry rows."""
    combined = {name: set(direct.get(name, ())) | set(ancestors.get(name, ()))
                for name in direct.keys() | ancestors.keys()}
    try:
        order = tuple(TopologicalSorter(combined).static_order())
    except CycleError as exc:
        raise ValueError("Dependency cycle detected") from exc

    def transitive_closure(graph):
        memo = {}
        for name in order:
            deps = graph.get(name, ())
            if not deps:
                memo[name] = set()
                continue
            # A closure row may already list a whole chain. Cover the largest
            # branch first to avoid merging every prefix of that chain again.
            first = max(deps, key=lambda dep: len(memo[dep]))
            reachable = memo[first].copy()
            reachable.add(first)
            for dep in deps:
                if dep not in reachable:
                    reachable.add(dep)
                    reachable.update(memo[dep])
            memo[name] = reachable
        return memo

    memo = transitive_closure(combined)
    for name, closure in ancestors.items():
        if not closure.issuperset(memo[name]):
            raise ValueError("Transitive dependency absent from ancestry")

    # The combined order also includes every target without a supplied row.
    if direct.keys() == set(order):
        del memo
        direct_closure = transitive_closure(direct)
        for name, closure in ancestors.items():
            if closure != direct_closure[name]:
                raise ValueError("Ancestry disagrees with complete direct graph")


def _check_role_ancestry(config, ancestors_map, direct_deps_map):
    """Certify direct support and isolation in the original transitive closure."""
    _, regime, focals, pairs, clean, _ = config["config_key"]
    decls = config["decls"]
    names = tuple(f[2] for f in focals)
    focal_set = frozenset(names)
    if any(ancestors_map[name] & focal_set for name in names):
        raise ValueError("Focals must form an antichain")
    for i, pair in enumerate(pairs):
        required = set(names[:2]) if regime == "2" and i == 1 else {names[i]}
        for _, client, _, _ in pair:
            if not required <= direct_deps_map[client]:
                raise ValueError("Missing direct focal support")
            if ancestors_map[client] & focal_set != required:
                raise ValueError("Forbidden sibling ancestry")
    if clean:
        upstream, survivor = (c[1] for c in clean)
        if (upstream not in direct_deps_map[survivor] or ancestors_map[upstream] & decls
                or ancestors_map[survivor] & decls != {upstream}
                or any(ancestors_map[d] & {upstream, survivor}
                       for d in decls - {upstream, survivor})):
            raise ValueError("Missing or non-isolated clean route")


def _check_role_digests(config, row, originals, cut_roles):
    names, modules = config["decls"], config["footprint"]
    if row["decls"] != sorted(names) or row["footprint"] != sorted(modules):
        raise ValueError("Inexact declaration or owner registry")
    norms, skeletons = row["norm_stmts"], row["proof_skeletons"]
    if any(type(table) is not dict or table.keys() != names for table in (norms, skeletons)):
        raise ValueError("Incomplete all-role fingerprints")
    for name in names:
        norm, skeleton = norms[name], skeletons[name]
        if (not sampler._SHA.fullmatch(norm) or skeleton is not None and not sampler._SHA.fullmatch(skeleton)
                or originals.setdefault(name, (norm, skeleton)) != (norm, skeleton)):
            raise ValueError("Inconsistent original fingerprint")
    _, _, focals, pairs, clean, _ = config["config_key"]
    expected_types = {c[2] for group in (*pairs, clean or ()) for c in group}
    if not expected_types.isdisjoint(norms.values()):
        raise ValueError("Client expected_type_digest cannot replace a normalized statement")
    cuts = row["cut_digests"]
    focal_names = {f[2] for f in focals}
    if type(cuts) is not dict or cuts.keys() != {"P", "W", "L"}:
        raise ValueError("Missing P/W/L cut registry")
    for role, owners in cuts.items():
        expected = names - focal_names if role == "L" else focal_names
        if type(owners) is not dict or owners.keys() != expected:
            raise ValueError("Incomplete cut coverage")
        for digest in owners.values():
            if not sampler._SHA.fullmatch(digest) or cut_roles.setdefault(digest, role) != role:
                raise ValueError("Invalid or cross-role cut digest")
    config.update(fixture_origin=row["fixture_origin"], cut_digests=cuts,
                  norm_stmts=frozenset(norms.values()), proof_skeletons=frozenset(skeletons.values()) - {None},
                  norm_by_decl=norms, skeleton_by_decl=skeletons)


def _require_dependency_maps(fn):
    """Report even omitted required keywords through the frame's ValueError contract."""
    @wraps(fn)
    def checked(*args, **kwargs):
        for key in ("ancestors_map", "direct_deps_map"):
            if not isinstance(kwargs.get(key), Mapping):
                raise ValueError(f"Expected a mapping for {key}")
        return fn(*args, **kwargs)
    return checked


@_entrypoint
@_require_dependency_maps
def validate_candidate_frame_v2(frame, *, ancestors_map, direct_deps_map, allow_synthetic_gate_a_v2=False):
    """Validate a canonical {"records": [...]} frame, returning ordered solver rows.

    Each six-field config_key retains the guard and single witness bundle digest
    on each focal mutation. decls and footprint are sorted unique name lists.
    norm_stmts and proof_skeletons are maps on all declarations, with explicit
    nulls for short skeletons. cut_digests maps P and W to each focal's digest
    and L to each client and clean role's digest. The caller supplies certified
    digests, direct edges and the original Anc closure as reusable collections,
    including explicit empty entries for leaves. This reader performs no discovery.
    """
    try:
        if isinstance(frame, bytes):
            frame = frame.decode("ascii")
        if isinstance(frame, str):
            raw = frame
        else:
            raw = json.dumps(frame, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        data = json.loads(raw)
        if (raw != json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
                or type(data) is not dict or data.keys() != {"records"}
                or type(data["records"]) is not list or not data["records"]):
            raise ValueError("Noncanonical or empty v2 frame")
        rows = data["records"]
        origins = {row["fixture_origin"] for row in rows}
        synthetic = origins == {SYNTHETIC_ORIGIN} and allow_synthetic_gate_a_v2 is True
        if origins != {REAL_ORIGIN} and not synthetic:
            raise ValueError("Invalid v2 fixture_origin")
        # Reuse the exact signed key order, client ranking, stratum, fan-in,
        # direct-client union, kappa and mutation consistency checks. Their
        # internal projection does not cross this interface.
        keys = json.dumps({"records": [_selection_fields(r) for r in rows]},
                          sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        configs = sampler.validate_candidate_frame(keys, allow_synthetic_gate_a=synthetic)
        decls = {d for config in configs for d in config["decls"]}
        ancestors = _freeze_role_graph(ancestors_map, decls)
        direct = _freeze_role_graph(direct_deps_map, decls)
        _check_transitivity(ancestors, direct)
        originals, cut_roles = {}, {}
        for config, row in zip(configs, rows, strict=True):
            _check_role_digests(config, row, originals, cut_roles)
            _check_role_ancestry(config, ancestors, direct)
            by_decl = {d: ancestors[d] for d in config["decls"]}
            config["ancestors_by_decl"] = MappingProxyType(by_decl)
            config["ancestors"] = frozenset().union(*by_decl.values())
        return configs
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
        raise ValueError("Malformed v2 selection encoding") from exc


M3WitnessAST_V2 = list[object]
WitnessV2 = tuple[tuple[str, M3WitnessAST_V2], ...]
_SIGNED_V2 = (0, 1, -1, 2, -2, 3, -3, 4)
_LITERALS_V2 = {
    "Nat": tuple(("nat", n) for n in range(8)),
    "Int": tuple(("int", n) for n in _SIGNED_V2),
    "Rat": tuple(("rat", p, q) for p, q in
                 ((0, 1), (1, 1), (-1, 1), (2, 1), (-2, 1), (1, 2), (-1, 2), (3, 1))),
    "Real": tuple(("real", n) for n in _SIGNED_V2),
    "Bool": (("bool", False), ("bool", True)),
}


def _atom_hash(tag, ast):
    return _grammar._digest({"v": "m14-wit-v2", "type": tag, "ast": ast})


def _tuple_hash(pairs):
    return _grammar._digest({"v": "m14-wit-tuple-v2",
                             "binders": [{"type": tag, "ast": ast} for tag, ast in pairs]})


def _shape_v2(ast):
    if type(ast) is not list or not ast or type(ast[0]) is not str:
        raise ValueError("Malformed witness AST")
    op, *args = ast
    if op in ("nat", "int", "rat", "real", "bool"):
        tag = op.capitalize()
        scalar = bool if op == "bool" else int
        if all(type(v) is scalar for v in args) and tuple(ast) in _LITERALS_V2[tag]:
            return tag, 0
    elif op == "ctor1" and len(args) == 2:
        if isinstance(args[0], str) and _grammar._CTOR.fullmatch(args[0]) and _shape_v2(args[1])[1] == 0:
            return "Expr", 1
    elif op == "const_fn" and len(args) == 1 and _shape_v2(args[0])[1] == 0:
        return "Fn", 1
    elif op in ("list", "set", "finset") and len(args) == 1:
        items = args[0]
        if (type(items) is list and len(items) in (1, 2)
                and (len(items) == 1 or items[0] != items[1])
                and all(_shape_v2(item)[1] == 0 for item in items)):
            return op.capitalize(), 1
    elif op in ("empty_list", "empty_set", "empty_finset", "id", "tc_const", "ctor0"):
        return _grammar._shape(ast)
    raise ValueError("Malformed or over-depth witness AST")


def _validate_v2(tree, ast):
    head, depth = _shape_v2(ast)
    if head != tree[0]:
        raise ValueError("Witness form forbidden for this type")
    if not depth:
        if head == "Fn" and tree[1] != tree[2]:
            raise ValueError("Identity requires equal domain and codomain")
        return
    if head == "Expr":
        return  # The kernel supplies the constructor's argument type.
    children = [ast[1]] if head == "Fn" else ast[1]
    for child in children:
        _validate_v2(tree[-1], child)
    tag = _grammar._render(tree[-1])
    if tag in _LITERALS_V2:
        atoms = sorted(map(list, _LITERALS_V2[tag]), key=lambda a: _atom_hash(tag, a))
        if children != atoms[:len(children)]:
            raise ValueError("Expected the first depth-zero atoms")
    elif len(children) == 2 and _atom_hash(tag, children[0]) >= _atom_hash(tag, children[1]):
        raise ValueError("Unsorted generic children")


@_entrypoint
def canonical_type_tag_v2(type_spec):
    return _grammar.canonical_type_tag(type_spec)


@_entrypoint
def gdepth_v2(ast):
    return _shape_v2(ast)[1]


@_entrypoint
def validate_witness_ast_v2(type_tag, ast):
    if type(type_tag) is not str:
        raise ValueError("Expected a canonical type tag")
    _validate_v2(_grammar._type_tree(type_tag), ast)


@_entrypoint
def m14_witness_expr_sha256_v2(type_tag, ast):
    validate_witness_ast_v2(type_tag, ast)
    return _atom_hash(type_tag, ast)


@_entrypoint
def canonical_tuple_sha256_v2(binder_pairs):
    pairs = tuple(binder_pairs)
    for tag, ast in pairs:
        validate_witness_ast_v2(tag, ast)
    return _tuple_hash(pairs)


canonical_witness_sha256_v2 = canonical_tuple_sha256_v2


def _pool_v2(tree, generic_atoms, is_def_eq):
    head, tag = tree[0], _grammar._render(tree)
    if head in _LITERALS_V2:
        atoms = list(map(list, _LITERALS_V2[head]))
    elif head == "Expr":
        atoms = list(generic_atoms.get(tag, ()))
        for atom in atoms:
            _validate_v2(tree, atom)
    else:
        children = [a for a in _pool_v2(tree[-1], generic_atoms, is_def_eq) if not _shape_v2(a)[1]]
        if head == "Fn":
            atoms = [["id"]] if tree[1] == tree[2] else []
            if children:
                atoms.append(["const_fn", children[0]])
        else:
            op = head.lower()
            atoms = [["empty_" + op]]
            atoms.extend([op, children[:n]] for n in (1, 2) if len(children) >= n)
    atoms.sort(key=lambda a: (_shape_v2(a)[1], _atom_hash(tag, a)))
    if head == "Expr" and len(atoms) > 1:
        if is_def_eq is None:
            raise ValueError("Generic pool requires kernel isDefEq")
        unique = []
        for atom in atoms:
            if not any(_grammar._certified(is_def_eq(tag, atom, prev)) for prev in unique):
                unique.append(atom)
        atoms = unique
    return atoms[:16]


@_entrypoint
def build_atom_pool_v2(type_spec, *, generic_atoms=None, is_def_eq=None):
    """Supply kernel-typed generic atoms and the kernel's equality predicate."""
    return _pool_v2(_grammar._type_tree(type_spec), generic_atoms or {}, is_def_eq)


def _layer_size(base, deeper, depth, budget):
    """Count the requested coefficient of ∏ (base_count + deeper_count * x)."""
    counts = [1] + [0] * depth
    for i, atoms in enumerate(base):
        a, b = len(atoms), len(deeper.get(i, ()))
        for j in range(depth, 0, -1):
            counts[j] = min(budget + 1, a * counts[j] + b * counts[j - 1])
        counts[0] = min(budget + 1, a * counts[0])
    return counts[depth]


def _witness_layer(base, deeper, depth):
    for indices in combinations(deeper, depth):
        pools = base.copy()
        for i in indices:
            pools[i] = deeper[i]
        yield from product(*pools)


@_entrypoint
def build_witness_pool_v2(binder_type_specs, *, generic_atoms=None, is_def_eq=None,
                          max_tuples=256,
                          max_eval_tuples: int = MAX_WITNESS_EVAL_TUPLES) -> list[WitnessV2]:
    """Rank complete total-depth layers by tuple hash, stopping at the first full layer."""
    if type(max_eval_tuples) is not int or not 0 < max_eval_tuples <= MAX_WITNESS_EVAL_TUPLES:
        raise ValueError("max_eval_tuples exceeds frozen limit")
    if type(max_tuples) is not int or max_tuples < 0:
        raise ValueError("Invalid tuple cap")
    cap = min(256, max_tuples)
    if not cap:
        return []
    base, deeper = [], {}
    for spec in binder_type_specs:
        tree = _grammar._type_tree(spec)
        tag = _grammar._render(tree)
        levels = ([], [])
        for ast in _pool_v2(tree, generic_atoms or {}, is_def_eq):
            levels[_shape_v2(ast)[1]].append((tag, ast))
        zero, one = levels
        if not zero and not one:
            return []
        if zero and one:
            deeper[len(base)] = one
        # An exclusively depth-one binder contributes the same offset to every tuple.
        base.append(zero or one)

    collected = []
    remaining = max_eval_tuples
    for depth in range(len(deeper) + 1):
        size = _layer_size(base, deeper, depth, remaining)
        if size > remaining:
            raise ExclusionError("EXC_BUILD_TIMEOUT")
        remaining -= size
        layer = _witness_layer(base, deeper, depth)
        collected.extend(nsmallest(cap - len(collected), layer, key=_tuple_hash))
        if len(collected) >= cap:
            break
    return collected


@_entrypoint
def select_joint_polymorphic_carriers_v2(m, can_synthesize):
    return _grammar.select_joint_polymorphic_carriers(m, can_synthesize)


@_entrypoint
def select_negative_witness_v2(pool, neg_cert_pred):
    return min((w for w in pool if _grammar._certified(neg_cert_pred(w))),
               key=canonical_tuple_sha256_v2, default=None)


def _joint_positives(p_cert, e1, e2, distinct, count, x_pub):
    if x_pub is None:
        raise ValueError("Missing public counterexample")
    witnesses = {canonical_tuple_sha256_v2(w): w for w in p_cert}
    public = canonical_tuple_sha256_v2(x_pub)
    keys = [k for k in sorted(witnesses)
            if k != public and _grammar._certified(distinct(witnesses[k], x_pub))]
    if len(keys) < count:
        return None
    domains = [sorted(set(keys).intersection(map(canonical_tuple_sha256_v2, edge))) for edge in (e1, e2)]
    domains += [keys] * (count - 2)

    @lru_cache(maxsize=None)
    def separated(i, j):
        return i != j and _grammar._certified(distinct(witnesses[i], witnesses[j]))

    def complete(prefix):
        if len(prefix) == count:
            return tuple(witnesses[k] for k in prefix)
        for candidate in domains[len(prefix)]:
            # The unrestricted tail can be sorted without affecting feasibility.
            if len(prefix) > 2 and candidate <= prefix[-1]:
                continue
            if all(separated(k, candidate) for k in prefix):
                result = complete((*prefix, candidate))
                if result is not None:
                    return result
        return None

    return complete(())


@_entrypoint
def select_primary_positive_triple_v2(p_cert, e1_set, e2_set, are_value_distinct, *, x_pub):
    """Require kernel-certified inequalities between positives and against x_pub."""
    return _joint_positives(p_cert, e1_set, e2_set, are_value_distinct, 3, x_pub)


@_entrypoint
def select_sequential_positive_5tuple_v2(p_cert, e1_set, e2_set, x_pub, are_value_distinct):
    """The two reserved positions must also differ from x_pub and all earlier values."""
    return _joint_positives(p_cert, e1_set, e2_set, are_value_distinct, 5, x_pub)
