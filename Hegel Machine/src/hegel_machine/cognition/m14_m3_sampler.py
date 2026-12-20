"""Offline M3 screening, exact joint packing and deterministic roster draws.

All inputs are supplied metadata. No theorem discovery or beacon lookup occurs
here. Solver configurations carry stratum_id, regime_tag, focal_key, config_key,
kappa_regime (primary only) and the role data needed by conflict_fn.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
import hmac
from itertools import combinations
import json
from pathlib import Path
import re
from types import MappingProxyType

from .m14_m1_lean_runner import assert_zero_live_dispatch


EXCLUSION_TAXONOMY = (
    "EXC_M1_M2B_EXCLUDED", "EXC_EXCLUSION_BRIDGE", "EXC_CROSS_STRATUM_COMPONENT",
    "EXC_HYP_LT2", "EXC_DEPENDENT_HYP_BINDER", "EXC_NONSTANDARD_AXIOM",
    "EXC_NO_CLEAN_CLIENT", "EXC_MALFORMED_CLIENT", "EXC_CUT_LEAKAGE",
    "EXC_NO_REFUTATION", "EXC_NO_SEPARATION", "EXC_VACUOUS",
    "EXC_GUARD_MENU_INCOMPLETE", "EXC_MENU_NON_DISTINCT", "EXC_MENU_LEAKAGE",
    "EXC_EQUAL_FAN_IN", "EXC_LINEAGE_CLUSTER", "EXC_REGIME_ALLOC_UNFILLED",
    "EXC_RESERVE_EXHAUSTED", "EXC_BUILD_TIMEOUT",
)
RESERVE_CODES = frozenset({
    "RES_BUILD_ENV_FAIL", "RES_LEAKAGE_AUDIT_FAIL", "RES_CLOCK_SYMMETRY_FAIL",
    "RES_CLIENT_REPLAY_FAIL", "RES_MENU_RECHECK_FAIL",
})
STRATA = tuple(f"S{i}" for i in range(1, 9))
SEQ_SLOTS = ("1a", "1b", "2_1", "2_2", "3", "4")
SEQ_ACTION_IDS = {"action_0": "A", "action_1": "B", "action_2": "C"}
SYNTHETIC = "SYNTHETIC_GATE_A_FROM_34_PUBLIC_ONLY"
REAL = "REAL_GATE_B_EXTRACTED"
_KAPPA = ("HD_HARDER", "HD_EASIER", "HD_TIED")
_INVENTORY = Path(__file__).resolve().parents[3] / "docs/architecture/M14_M3_EXCLUSION_INVENTORY.json"
_PATHS_HASH = "6697198ca366b4f63c035938d01112207a5f83c50ca352274ef17d4cd001279e"
_SHA = re.compile("[0-9a-f]{64}")
_UINT64 = 1 << 64


class ExclusionError(ValueError):
    """A frozen exclusion reason."""


def derive_master_seed(frame_sha256, sampler_sha256, beacon_source_id, beacon_output_hex) -> bytes:
    assert_zero_live_dispatch()
    length = {"nist-beacon-v2": 128, "btc-mainnet": 64}.get(beacon_source_id)
    if (not length or not all(isinstance(s, str) and _SHA.fullmatch(s)
                              for s in (frame_sha256, sampler_sha256))
            or not isinstance(beacon_output_hex, str) or len(beacon_output_hex) != length
            or not re.fullmatch("[0-9a-f]+", beacon_output_hex)):
        raise ValueError("Invalid master seed input")
    data = f"{frame_sha256}:{sampler_sha256}:{beacon_source_id}:{beacon_output_hex}"
    return sha256(data.encode()).digest()


class M3PRNG:
    """Independent counter streams. Bulk operations consume the same stream as scalar draws."""

    def __init__(self, master_seed: bytes):
        assert_zero_live_dispatch()
        if not isinstance(master_seed, bytes) or len(master_seed) != 32:
            raise ValueError("Expected a 32-byte master seed")
        self._seed = master_seed
        self._counters = Counter()

    def counter(self, tag: str) -> int:
        assert_zero_live_dispatch()
        return self._counters[tag]

    def _word(self, tag, counter):
        if not 0 <= counter < _UINT64:
            raise ValueError("Counter outside uint64")
        digest = hmac.digest(self._seed, f"{tag}:{counter}".encode(), "sha256")
        return int.from_bytes(digest[:8], "big")

    def u64(self, tag: str, counter: int) -> int:
        assert_zero_live_dispatch()
        if type(counter) is not int or not isinstance(tag, str) or not tag:
            raise ValueError("Invalid stream or counter")
        return self._word(tag, counter)

    def _below(self, tag, m):
        if m == 1:
            return 0
        limit = (_UINT64 // m) * m
        while True:
            value = self._word(tag, self._counters[tag])
            self._counters[tag] += 1
            if value < limit:
                return value % m

    def unbiased_randbelow(self, tag: str, m: int) -> int:
        assert_zero_live_dispatch()
        if type(m) is not int or not 1 <= m <= _UINT64 or not isinstance(tag, str) or not tag:
            raise ValueError("Invalid stream or draw bound")
        return self._below(tag, m)

    def shuffle(self, tag: str, values: Iterable) -> list:
        assert_zero_live_dispatch()
        if not isinstance(tag, str) or not tag:
            raise ValueError("Invalid stream")
        result = list(values)
        for i in range(len(result) - 1, 0, -1):
            j = self._below(tag, i + 1)
            result[i], result[j] = result[j], result[i]
        return result

    def signs(self, tag: str, n: int) -> list[int]:
        assert_zero_live_dispatch()
        if type(n) is not int or n < 0 or not isinstance(tag, str) or not tag:
            raise ValueError("Invalid sign stream")
        return [1 - 2 * self._below(tag, 2) for _ in range(n)]


def load_excluded_34_modules(inventory_path=_INVENTORY) -> frozenset[str]:
    assert_zero_live_dispatch()
    inventory = json.loads(Path(inventory_path).read_bytes())
    rows = inventory["modules"]
    modules = frozenset(row["module"] for row in rows)
    paths = sorted(row["path"] for row in rows)
    digest = sha256("".join(path + "\n" for path in paths).encode()).hexdigest()
    if (len(rows) != 34 or len(modules) != 34 or inventory["excluded_module_count"] != 34
            or inventory["canonical_lf_paths_sha256"] != _PATHS_HASH or digest != _PATHS_HASH
            or any(r["module"].replace(".", "/") + ".lean" != r["path"] for r in rows)):
        raise ValueError("Invalid M3 exclusion inventory")
    return modules


def is_clean_mathlib_theorem(
    name: str, module: str, excluded_modules: frozenset[str], *, is_internal: bool = False,
) -> bool:
    """The caller supplies the kernel's Name.isInternal flag for thmInfo entries."""
    assert_zero_live_dispatch()
    return (bool(name) and module.startswith("Mathlib.") and module not in excluded_modules
            and not is_internal and not name.startswith("_") and not name.endswith((".rec", ".recOn"))
            and not any(part in name for part in ("._", ".match_", ".proof_", ".eq_")))


def compute_clean_fan_in(
    callers_by_callee: Mapping[str, Sequence[tuple[str, str] | tuple[str, str, bool]]],
    excluded_modules: frozenset[str],
) -> dict[str, int]:
    """Count distinct direct callers without a cap. A third field may carry isInternal."""
    assert_zero_live_dispatch()
    counts = {}
    for callee, callers in callers_by_callee.items():
        clean = set()
        for caller, module, *flags in callers:
            if len(flags) > 1:
                raise ValueError("Malformed direct caller")
            if caller != callee and is_clean_mathlib_theorem(
                caller, module, excluded_modules, is_internal=bool(flags and flags[0])
            ):
                clean.add(caller)
        counts[callee] = len(clean)
    return counts


def _name(decl):
    return decl if isinstance(decl, str) else decl["fully_qualified_decl_name"]


def order_primary_fork_pair(fork_a, fork_b, fan_in_map):
    assert_zero_live_dispatch()
    high, low = sorted((fork_a, fork_b), key=lambda f: -fan_in_map[_name(f)])
    h, low_count = fan_in_map[_name(high)], fan_in_map[_name(low)]
    if h == low_count:
        raise ExclusionError("EXC_EQUAL_FAN_IN")
    if h < max(2, low_count + 1):
        raise ExclusionError("EXC_NO_CLEAN_CLIENT")
    return high, low


def sort_fork_clients(clients, fan_in_map, *, fork_tier=None):
    """Return ranked clients or (client, payment) pairs when H or L is specified."""
    assert_zero_live_dispatch()
    ordered = sorted(clients, key=lambda c: (
        -fan_in_map[_name(c)], c["expected_type_digest"], _name(c)
    ))
    if len(ordered) != 2 or _name(ordered[0]) == _name(ordered[1]):
        raise ExclusionError("EXC_MALFORMED_CLIENT")
    if fork_tier is None:
        return ordered
    payments = {"H": (14, 10), "L": (7, 5)}
    if fork_tier not in payments:
        raise ValueError("Expected H or L")
    return list(zip(ordered, payments[fork_tier]))


def classify_kappa_regime(kappa_h, kappa_l) -> str:
    assert_zero_live_dispatch()
    h, low = tuple(kappa_h), tuple(kappa_l)
    if len(h) != 3 or len(low) != 3 or any(type(x) is not int or x < 0 for x in h + low):
        raise ValueError("Expected two complexity triples")
    return "HD_HARDER" if h > low else "HD_EASIER" if h < low else "HD_TIED"


def compute_ancestors(edges: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    """Strict directed transitive closure, including referenced leaves."""
    assert_zero_live_dispatch()
    graph = {node: tuple(adj) for node, adj in edges.items()}
    nodes = set(graph).union(*graph.values())
    result = {}
    for source in sorted(nodes):
        seen = set()
        stack = [source]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if node in result:
                seen.update(result[node])
            else:
                stack.extend(graph.get(node, ()))
        seen.remove(source)
        result[source] = frozenset(seen)
    return result


_AMBIENT = frozenset({
    "Eq.refl", "Prop", "Sort", "Function.comp", "id", "And.intro", "Or.inl", "Or.inr", "Iff.intro",
})


def compute_proof_skeleton_sha256(ordered_non_ambient_consts: Sequence[str]) -> str | None:
    """Input is already filtered by kernel module ownership and in DFS order."""
    assert_zero_live_dispatch()
    seq = [c for c in ordered_non_ambient_consts if c not in _AMBIENT]
    if len(seq) < 2:
        return None
    return sha256(json.dumps(seq, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def sentinel_exclusion(decl, sentinels, ancestors_map, excluded_modules) -> str | None:
    """Screen any role against the supplied development sentinel manifest."""
    assert_zero_live_dispatch()
    if decl["M_src"] in excluded_modules:
        return "EXC_M1_M2B_EXCLUDED"
    skeleton = decl["proof_skeleton_sha256"]
    for sentinel in sentinels:
        if (_name(decl) == _name(sentinel) or _name(decl) in ancestors_map.get(_name(sentinel), ())
                or decl["norm_stmt_sha256"] == sentinel["norm_stmt_sha256"]
                or skeleton is not None and skeleton == sentinel["proof_skeleton_sha256"]):
            return "EXC_EXCLUSION_BRIDGE"
    return None


def build_focal_conflict_graph(focal_units, ancestors_map) -> dict[str, str]:
    """Map eligible mutation keys to the least key in their connected component.

    Cross-stratum vertices instead carry EXC_CROSS_STRATUM_COMPONENT and must
    be removed before constructing configurations. Only supplied focals join.
    """
    assert_zero_live_dispatch()
    units = {}
    for row in focal_units:
        key = row["focal_key"]
        if key in units:
            raise ValueError("Duplicate focal key")
        units[key] = row
    parent = {key: key for key in units}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    by_decl, first = {}, {}
    for key, row in units.items():
        by_decl[_name(row)] = key  # mutations of a declaration already share its module
        for field in ("M_src", "norm_stmt_sha256", "proof_skeleton_sha256"):
            value = row[field]
            if value is not None:
                join(key, first.setdefault((field, value), key))
    for name, key in by_decl.items():
        for ancestor in ancestors_map.get(name, ()):
            if ancestor in by_decl:
                join(key, by_decl[ancestor])
    strata = defaultdict(set)
    for key, row in units.items():
        strata[root(key)].add(row["stratum_id"])
    return {key: root(key) if len(strata[root(key)]) == 1 else "EXC_CROSS_STRATUM_COMPONENT"
            for key in units}


def configs_conflict(w1, w2, focal_comp_map, ancestors_map) -> bool:
    """Footprint and decls include every focal, client and surviving clean role."""
    assert_zero_live_dispatch()
    k1, k2 = ({focal_comp_map[f] for f in w["focal_units"]} for w in (w1, w2))
    if "EXC_CROSS_STRATUM_COMPONENT" in k1 | k2:
        raise ExclusionError("EXC_CROSS_STRATUM_COMPONENT")
    d1, d2 = set(w1["decls"]), set(w2["decls"])
    return (not set(w1["footprint"]).isdisjoint(w2["footprint"]) or bool(k1 & k2 or d1 & d2)
            or any(not d2.isdisjoint(ancestors_map.get(x, ())) for x in d1)
            or any(not d1.isdisjoint(ancestors_map.get(y, ())) for y in d2))


def canonical_slot_order(strata=STRATA, n_primary=24) -> tuple[str, ...]:
    assert_zero_live_dispatch()
    return tuple(slot for s in strata for slot in (
        *(f"{s}:seq:{k}" for k in SEQ_SLOTS),
        *(f"{s}:prim:{k:02}" for k in range(1, n_primary + 1)),
    ))


def _requirements(m3_map, m4_map, quotas):
    """Bind each slot to its exact stratum and regime once, including both 2 slots."""
    if quotas is None:
        if (set(m3_map) != set(STRATA) or set(m4_map) != set(STRATA)
                or Counter(m3_map.values()) != {"3a": 4, "3b": 4}
                or Counter(m4_map.values()) != {"4a": 4, "4b": 2, "4c": 2}):
            raise ValueError("Invalid joint subtype maps")
        quotas = {s: dict(primary=24, min_harder=6, min_easier=6, sequential=True) for s in STRATA}
    slots, floors = {}, Counter()
    for s, q in quotas.items():
        count, h, e = q["primary"], q["min_harder"], q["min_easier"]
        if (s not in STRATA or any(type(v) is not int or v < 0 for v in (count, h, e))
                or count > 24 or set(q) - {"primary", "min_harder", "min_easier", "sequential"}):
            raise ValueError("Invalid stratum quotas")
        floors[s, "HD_HARDER"] = h
        floors[s, "HD_EASIER"] = e
        if q.get("sequential", False):
            if m3_map[s] not in ("3a", "3b") or m4_map[s] not in ("4a", "4b", "4c"):
                raise ValueError("Invalid subtype")
            for k, regime in zip(SEQ_SLOTS, ("1a", "1b", "2", "2", m3_map[s], m4_map[s])):
                slots[f"{s}:seq:{k}"] = (s, regime)
        for i in range(1, count + 1):
            slots[f"{s}:prim:{i:02}"] = (s, "primary")
    return slots, floors


def global_feasible(
    m3_map, m4_map, active_assignments, disqualified_exclusions, pending_slots,
    candidates_by_slot, conflict_fn, *, strata_quotas=None,
) -> bool:
    """Exact global completion. Only assignments to actual slots satisfy quotas.

    The default requires the entire 240-slot design. Small synthetic cases can
    supply per-stratum primary, min_harder, min_easier and optionally sequential
    (True includes that stratum's six sequential slots).
    """
    assert_zero_live_dispatch()
    requirements, floors = _requirements(m3_map, m4_map, strata_quotas)
    pending = tuple(pending_slots)
    if (len(active_assignments) + len(pending) != len(requirements)
            or set(active_assignments).union(pending) != requirements.keys()):
        return False

    def fits(slot, cfg):
        s, regime = requirements[slot]
        return (cfg["stratum_id"] == s and cfg["regime_tag"] == regime
                and (regime != "primary" or cfg["kappa_regime"] in _KAPPA))

    def credit(slot, cfg, amount):
        s, regime = requirements[slot]
        if regime == "primary":
            floors[s, cfg["kappa_regime"]] -= amount

    blocked = list(disqualified_exclusions)
    for slot, cfg in active_assignments.items():
        if not fits(slot, cfg) or any(conflict_fn(cfg, other) for other in blocked):
            return False
        blocked.append(cfg)
        credit(slot, cfg, 1)

    domains = {}
    for slot in pending:
        options = [c for c in candidates_by_slot.get(slot, ()) if fits(slot, c)
                   and not any(conflict_fn(c, other) for other in blocked)]
        if not options:
            return False
        domains[slot] = options

    # domains retains every option throughout the search. Object IDs therefore
    # identify options exactly, even for unhashable metadata and custom conflicts.
    exclusive = {}
    infeasible = set()

    def enough_options(remaining, need, *, slots=None, kind=None):
        """Necessary matching bound, ignoring conflicts between distinct options."""
        if slots is None:
            slots = remaining
        owners = {}

        def augment(slot, seen):
            for cfg in remaining[slot]:
                if kind is not None and cfg["kappa_regime"] != kind:
                    continue
                key = id(cfg)
                if key in seen:
                    continue
                seen.add(key)
                if key in owners:
                    if key not in exclusive:
                        exclusive[key] = conflict_fn(cfg, cfg)
                    # A reusable option can serve every slot that offers it.
                    if not exclusive[key]:
                        return True
                    if not augment(owners[key], seen):
                        continue
                owners[key] = slot
                return True
            return False

        for i, slot in enumerate(slots, 1):
            if augment(slot, set()):
                need -= 1
                if not need:
                    return True
            elif len(slots) - i < need:
                return False
        return False

    def search(remaining):
        # The same remaining domains can arise with different unmet floors.
        key = (frozenset((slot, frozenset(map(id, options)))
                         for slot, options in remaining.items()),
               frozenset((k, v) for k, v in floors.items() if v > 0))
        if key in infeasible:
            return False
        if extend(remaining):
            return True
        infeasible.add(key)
        return False

    def extend(remaining):
        primary = defaultdict(list)
        for slot in remaining:
            s, regime = requirements[slot]
            if regime == "primary":
                primary[s].append(slot)
        deficit = Counter()
        for (s, kind), need in floors.items():
            if need > 0:
                deficit[s] += need
                if (deficit[s] > len(primary[s])
                        or not enough_options(remaining, need, slots=primary[s], kind=kind)):
                    return False
        if not remaining:
            return True
        if not enough_options(remaining, len(remaining)):
            return False
        slot = min(remaining, key=lambda t: len(remaining[t]))
        s, regime = requirements[slot]
        for choice in remaining[slot]:
            if (regime == "primary" and deficit[s] == len(primary[s])
                    and floors[s, choice["kappa_regime"]] <= 0):
                continue
            reduced = {}
            for other, domain in remaining.items():
                if other != slot:
                    reduced[other] = [c for c in domain if not conflict_fn(choice, c)]
                    if not reduced[other]:
                        break
            else:
                credit(slot, choice, 1)
                if search(reduced):
                    return True
                credit(slot, choice, -1)
        return False

    return search(domains)


def joint_subtype_maps():
    """Enumerate the 70 × 420 subtype pairs in registered lexicographic order."""
    assert_zero_live_dispatch()
    third = [tuple("3a" if s in a else "3b" for s in STRATA)
             for a in combinations(STRATA, 4)]
    fourth = [tuple("4a" if s in a else "4b" if s in b else "4c" for s in STRATA)
              for a in combinations(STRATA, 4)
              for b in combinations([s for s in STRATA if s not in a], 2)]
    return ((dict(zip(STRATA, t)), dict(zip(STRATA, f))) for t in sorted(third)
            for f in sorted(fourth))


def draw_joint_subtype_pair(prng, candidates_by_slot, conflict_fn):
    assert_zero_live_dispatch()
    slots = canonical_slot_order()
    feasible = [(m3, m4) for m3, m4 in joint_subtype_maps()
                if global_feasible(m3, m4, {}, (), slots, candidates_by_slot, conflict_fn)]
    if not feasible:
        raise ExclusionError("EXC_REGIME_ALLOC_UNFILLED")
    return feasible[prng.unbiased_randbelow("joint_subtype_pair", len(feasible))]


def two_stage_draw_slot(
    prng, stream_tag, slot_id, m3_map, m4_map, active_assignments, disqualified_exclusions,
    pending_slots, candidates_by_slot, conflict_fn, *, strata_quotas=None,
):
    """Choose a distinct feasible focal, then its configuration, and commit this slot."""
    assert_zero_live_dispatch()
    pending = tuple(pending_slots)
    if (not pending or any(type(s) is not str for s in pending)
            or pending[0] != slot_id or slot_id in active_assignments):
        raise ValueError("Invalid pending slot or traversal")
    # A reserve queue may skip slots. Filtering the canonical order also
    # rejects duplicates and unknown slots, including in the unvisited tail.
    queued = set(pending)
    if pending != tuple(s for s in canonical_slot_order() if s in queued):
        raise ValueError("Expected pending slots in strict canonical order")
    disqualified_exclusions = tuple(disqualified_exclusions)
    stream = "reserve_draw" if disqualified_exclusions else "joint_draw"
    if stream_tag != f"{stream}:{slot_id.split(':')[0]}":
        raise ValueError("Invalid draw stream for phase or stratum")
    remaining = pending[1:]
    options = defaultdict(dict)
    for cfg in candidates_by_slot.get(slot_id, ()):
        trial = {**active_assignments, slot_id: cfg}
        if global_feasible(m3_map, m4_map, trial, disqualified_exclusions, remaining,
                           candidates_by_slot, conflict_fn, strata_quotas=strata_quotas):
            group = options[cfg["focal_key"]]
            key = cfg["config_key"]
            if key in group and group[key] != cfg:
                raise ValueError("Ambiguous configuration key")
            group[key] = cfg
    if not options:
        raise ExclusionError("EXC_RESERVE_EXHAUSTED" if disqualified_exclusions
                             else "EXC_REGIME_ALLOC_UNFILLED")
    # Unicode scalar order coincides with lexicographic order of UTF-8 encodings.
    focal = sorted(options)[prng.unbiased_randbelow(stream_tag, len(options))]
    group = options[focal]
    chosen = group[sorted(group)[prng.unbiased_randbelow(stream_tag, len(group))]]
    active_assignments[slot_id] = chosen
    return chosen


def replace_disqualified_slots(
    prng, m3_map, m4_map, active_assignments, disqualified_exclusions, newly_disqualified_slots,
    candidates_by_slot, conflict_fn, slot_metadata, *, strata_quotas=None,
):
    """Gate C pre-freeze only. Map failed slots to reserve codes and return log rows.

    Mutates the active map, permanent exclusion list and slot metadata in place.
    On exhaustion, all failures remain disqualified.
    """
    assert_zero_live_dispatch()
    if (not set(newly_disqualified_slots) <= set(active_assignments)
            or not set(newly_disqualified_slots) <= set(canonical_slot_order())
            or any(s not in slot_metadata or not _nat(slot_metadata[s].get("gen"))
                   for s in newly_disqualified_slots)
            or not set(newly_disqualified_slots.values()) <= RESERVE_CODES):
        raise ValueError("Invalid reserve request")
    pending = [s for s in canonical_slot_order() if s in newly_disqualified_slots]
    old = {s: active_assignments.pop(s) for s in pending}
    disqualified_exclusions.extend(old.values())
    log = []
    for index, slot in enumerate(pending):
        stream = "reserve_draw:" + slot.split(":")[0]
        chosen = two_stage_draw_slot(
            prng, stream, slot, m3_map, m4_map, active_assignments, disqualified_exclusions,
            pending[index:], candidates_by_slot, conflict_fn, strata_quotas=strata_quotas,
        )
        meta = slot_metadata[slot]
        slot_metadata[slot] = {**meta, "gen": meta["gen"] + 1}
        log.append(dict(slot_id=slot, reason=newly_disqualified_slots[slot],
                        old_config_key=old[slot]["config_key"], new_config_key=chosen["config_key"],
                        gen=slot_metadata[slot]["gen"]))
    return log


def primary_action_ids(prng, stratum) -> dict:
    """Assign H to action_0 in exactly twelve slots per stratum."""
    assert_zero_live_dispatch()
    if stratum not in STRATA:
        raise ValueError("Unknown stratum")
    labels = prng.shuffle(f"primary_action_ids:{stratum}", ["H0"] * 12 + ["L0"] * 12)
    return {f"{stratum}:prim:{i:02}": {"H": "action_0", "L": "action_1"} if label == "H0"
            else {"H": "action_1", "L": "action_0"} for i, label in enumerate(labels, 1)}


def _blocks(prng, stream, labels, per_block):
    blocks = [[] for _ in range(len(labels) // per_block)]
    for s in STRATA:
        slots = prng.shuffle(stream, [f"{s}:{suffix}" for suffix in labels])
        for i, slot in enumerate(slots):
            blocks[i // per_block].append(slot)
    # Re-sort the sampled slices before the second Fisher–Yates pass (§3.3).
    # Finish every block shuffle before the first position or arm draw.
    return [prng.shuffle(stream, sorted(block)) for block in blocks]


def primary_schedule(prng) -> list[dict]:
    assert_zero_live_dispatch()
    labels = [f"prim:{i:02}" for i in range(1, 25)]
    stream = "primary_schedule"
    rows = []
    for block, slots in enumerate(_blocks(prng, stream, labels, 2), 1):
        for slot in slots:
            h = 1 + prng.unbiased_randbelow(stream, 2)
            rows.append(dict(slot_id=slot, gen=0, time_block=block, family_exec_index=len(rows) + 1,
                             h_execution_slot=h, h_exec_index=2 * len(rows) + h,
                             l_exec_index=2 * len(rows) + 3 - h))
    return rows


def _slot_stream(name, slot_id, gen, suffix):
    if slot_id not in canonical_slot_order() or type(gen) is not int or gen < 0:
        raise ValueError("Invalid slot or generation")
    tiers = ("H", "L") if ":prim:" in slot_id else ("A", "B", "C")
    if name != "seq_tie" and suffix not in tiers:
        raise ValueError("Invalid fork tier")
    return f"{name}:{slot_id}:{gen}:{suffix}"


def client_pub_order(prng, slot_id, gen, fork_tier) -> dict:
    assert_zero_live_dispatch()
    tag = _slot_stream("client_pub_order", slot_id, gen, fork_tier)
    first = prng.unbiased_randbelow(tag, 2)
    return {"c_1": f"pub_slot_{first}", "c_2": f"pub_slot_{1-first}"}


def guard_menu(prng, slot_id, gen, fork_tier) -> list[str]:
    assert_zero_live_dispatch()
    tag = _slot_stream("guard_menu", slot_id, gen, fork_tier)
    return prng.shuffle(tag, [f"choice_{i}" for i in range(1, 9)])


def seq_schedule(prng, m3_map, m4_map) -> list[dict]:
    assert_zero_live_dispatch()
    requirements, _ = _requirements(m3_map, m4_map, None)
    blocks = _blocks(prng, "seq_schedule", [f"seq:{k}" for k in SEQ_SLOTS], 1)
    rows = []
    for block, slots in enumerate(blocks, 1):
        for slot in slots:
            regime = requirements[slot][1]
            arms = ["G_11_demand_blind", "G_11_formal", "Static_Gross_Greedy"]
            if regime == "4a":
                arms.append("Recomputing_Marginal_Greedy")
            order = [] if regime == "4c" else prng.shuffle("seq_schedule", sorted(arms))
            rows.append(dict(slot_id=slot, gen=0, time_block=block, family_exec_index=len(rows) + 1,
                             regime_tag=regime, arm_order=order))
    return rows


def seq_tie(prng, slot_id, gen, k) -> list[str]:
    assert_zero_live_dispatch()
    if type(k) is not int or k not in (1, 2) or ":seq:" not in slot_id:
        raise ValueError("Invalid sequential step")
    tag = _slot_stream("seq_tie", slot_id, gen, f"step_{k}")
    return prng.shuffle(tag, sorted(SEQ_ACTION_IDS))


_FRAME_FIELDS = {
    "config_key", "fan_in", "fixture_origin", "kappa_regime", "norm_stmt_sha256",
    "proof_skeleton_sha256", "regime_eligibility", "residual_menu_ambiguity_after_pub_cex",
}
_REGIMES = ("primary", "1a", "1b", "2", "3a", "3b", "4a", "4b", "4c")


def _array(values, size):
    if type(values) is not list or len(values) != size:
        raise ValueError("Wrong selection tuple arity")
    return values


def _nat(value):
    return type(value) is int and value >= 0


def _decode_config(row, excluded):
    if type(row) is not dict or row.keys() != _FRAME_FIELDS:
        raise ValueError("Missing or unknown frame fields")
    unit, regime, focals, clients, clean, guards = _array(row["config_key"], 6)
    primary = regime == "primary"
    n = 2 if primary else 3
    flags = row["regime_eligibility"]
    if (unit != ("primary" if primary else "sequential") or regime not in _REGIMES
            or type(flags) is not dict or flags.get(regime) is not True
            or any(r not in _REGIMES or type(v) is not bool for r, v in flags.items())
            or row["kappa_regime"] not in (_KAPPA if primary else (None,))):
        raise ValueError("Invalid unit or eligibility")
    fan = _array(row["fan_in"], n)
    ambiguity = _array(row["residual_menu_ambiguity_after_pub_cex"], n)
    if (not all(map(_nat, fan)) or primary and fan[0] < max(2, fan[1] + 1)
            or any(type(v) is not int or not 1 <= v <= 8 for v in ambiguity)):
        raise ValueError("Invalid fan_in or residual ambiguity")
    statements = _array(row["norm_stmt_sha256"], n)
    skeletons = _array(row["proof_skeleton_sha256"], n)
    if (not all(_SHA.fullmatch(x) for x in statements)
            or any(x is not None and not _SHA.fullmatch(x) for x in skeletons)):
        raise ValueError("Invalid structural digest")
    synthetic = row["fixture_origin"] == SYNTHETIC
    modules, names = set(), set()

    def add_decl(module, name):
        if (not all(type(x) is str and x and x == x.strip() and x.isprintable()
                    and x != SYNTHETIC for x in (module, name))
                or name in names or (module in excluded) != synthetic
                or not is_clean_mathlib_theorem(name, module, frozenset())):
            raise ValueError("Invalid module, origin or declaration")
        module.encode("utf-8")
        name.encode("utf-8")
        modules.add(module)
        names.add(name)

    def check_client(client):
        module, name, digest, count = _array(client, 4)
        add_decl(module, name)
        if not _SHA.fullmatch(digest) or not _nat(count):
            raise ValueError("Invalid client key")

    _array(guards, n)
    _array(clients, n)
    for i, focal in enumerate(_array(focals, n)):
        s, module, name, index, guard, witnesses = _array(focal, 6)
        if (s not in STRATA or s != focals[0][0] or not _nat(index) or guard != guards[i]
                or not _SHA.fullmatch(guard) or not _SHA.fullmatch(witnesses)):
            raise ValueError("Invalid focal key")
        add_decl(module, name)
        for client in _array(clients[i], 2):
            check_client(client)
    if regime == "3a":
        for decl in _array(clean, 2):
            check_client(decl)
    elif clean is not None:
        raise ValueError("Unexpected clean route")

    focal_key = tuple(map(tuple, focals))
    key = (unit, regime, focal_key, tuple(tuple(map(tuple, pair)) for pair in clients),
           None if clean is None else tuple(map(tuple, clean)), tuple(guards))
    return dict(row, config_key=key, focal_key=focal_key, focal_units=focal_key,
                norm_stmt_sha256=tuple(statements), proof_skeleton_sha256=tuple(skeletons),
                residual_menu_ambiguity_after_pub_cex=tuple(ambiguity),
                footprint=frozenset(modules), decls=frozenset(names),
                stratum_id=focals[0][0], regime_tag=regime)


def _frame_registries(configs):
    """Bind facts at their source and return the validated client ranking data."""
    clients, declarations = {}, {}
    strata, originals = {}, {}
    mutations, families = {}, {}
    direct_clients = defaultdict(set)

    def check_declaration(name, module, count):
        if declarations.setdefault(name, (module, count)) != (module, count):
            raise ValueError("Inconsistent declaration module or fan_in")

    for config in configs:
        _, regime, focals, pairs, clean, _ = config["config_key"]
        for i, focal in enumerate(focals):
            stratum, module, name, _, guard, witnesses = focal
            check_declaration(name, module, config["fan_in"][i])
            original = config["norm_stmt_sha256"][i], config["proof_skeleton_sha256"][i]
            mutation = guard, witnesses, config["residual_menu_ambiguity_after_pub_cex"][i]
            if (strata.setdefault(module, stratum) != stratum
                    or originals.setdefault((module, name), original) != original
                    or mutations.setdefault(focal[1:4], mutation) != mutation):
                raise ValueError("Inconsistent deterministic focal metadata")
            # _decode_config has excluded self references, ineligible names and
            # excluded production modules. Synthetic fixtures use stand-ins.
            direct_clients[name].update(client[1] for client in pairs[i])
        if regime == "2":
            # Both clients in B's pair directly use A as well.
            direct_clients[focals[0][2]].update(client[1] for client in pairs[1])
        if clean:
            # U_clean may also be a focal in another configuration.
            direct_clients[clean[0][1]].add(clean[1][1])
        if regime == "primary":
            family = (tuple(f[1:3] for f in focals),
                      tuple(tuple(c[:2] for c in pair) for pair in pairs))
            kappa = config["kappa_regime"]
            if families.setdefault(family, kappa) != kappa:
                raise ValueError("Inconsistent primary kappa_regime")
        for group in (*pairs, clean or ()):
            for module, name, digest, count in group:
                check_declaration(name, module, count)
                identity = module, digest, count
                if clients.setdefault(name, identity) != identity:
                    raise ValueError("Inconsistent client expected_type_digest")
    for name, known in direct_clients.items():
        if declarations[name][1] < len(known):
            raise ValueError("fan_in below distinct direct client count")
    return MappingProxyType(clients)


def validate_candidate_frame(frame, *, allow_synthetic_gate_a=False) -> tuple[dict, ...]:
    """Decode canonical JSON bytes, text or an ordered {"records": [...]} object.

    Each record holds the §2.3 six-field config_key and role-aligned arrays of
    structural digests, fan_in and residual counts. Each client or clean key
    is [module, declaration, expected_type_digest, fan_in]. Eligibility is a
    map of regime tags to booleans. No private witness fields are permitted.
    Return solver configurations in the supplied, verified selection order.
    """
    assert_zero_live_dispatch()
    try:
        if isinstance(frame, bytes):
            frame = frame.decode("utf-8")
        if isinstance(frame, str):
            raw, frame = frame, json.loads(frame)
        else:
            raw = json.dumps(frame, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        canonical = json.dumps(frame, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False)
        if (raw != canonical or type(frame) is not dict or set(frame) != {"records"}
                or type(frame["records"]) is not list or not frame["records"]):
            raise ValueError("Noncanonical or empty candidate frame")
        records = frame["records"]
        origins = {r["fixture_origin"] for r in records}
        if origins != {REAL} and not (allow_synthetic_gate_a is True and origins == {SYNTHETIC}):
            raise ValueError("Invalid fixture_origin for candidate frame")
        excluded = load_excluded_34_modules()
        result = tuple(_decode_config(record, excluded) for record in records)
        clients = _frame_registries(result)

        def rank(name):
            _, digest, count = clients[name]
            return -count, digest, name

        seen = set()
        previous = None
        for config in result:
            unit, regime, focals, pairs, clean, _ = config["config_key"]
            roles = tuple((first[1], second[1]) for first, second in pairs)
            identity = (unit, regime, focals, tuple(map(frozenset, roles)),
                        tuple(decl[1] for decl in clean or ()))
            if identity in seen:
                raise ValueError("Duplicate focal and client role assignment")
            seen.add(identity)
            if any(rank(first) >= rank(second) for first, second in roles):
                raise ValueError("Unranked clients")
            key = config["focal_key"], config["config_key"]
            if previous is not None and key <= previous:
                raise ValueError("Unsorted or duplicate selection key")
            previous = key
        return result
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed selection encoding") from exc
