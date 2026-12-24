"""Frozen Cycle 42 diagnostic constructors. No dispatch, proof or result inputs.

The first ten families follow the exposed Turn 22 scope22() grid, including
its greedy undershoots and reused identifiers. All randomness is local to
public diagnostic parameters. The two new definitions are specified below.
"""

from __future__ import annotations

from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random

from .types_and_tariff import (
    COLD_CAP_UNITS,
    MCFGHardTable,
    MCFGInstance,
    canonical_content_digest,
    canonical_instance_bytes,
)

_OPTIONS = tuple(range(8))
_VALUES = range(4)
_BIJECTIONS = tuple(permutations(_VALUES))
_BALANCED = tuple(bits for bits in product(range(2), repeat=4) if sum(bits) == 2)
_HARD_SEED = "track-40-3-tests"
_PLANTED_GRID = (
    (4, 1), (6, 1), (8, 1), (12, 1), (6, 2), (8, 2),
    (10, 2), (14, 2), (6, 3), (8, 3), (10, 3),
)


def _instance(name, defaults, tables, *, family=None, table_ids=None, version="v1"):
    if table_ids is None:
        table_ids = (f"t{i}" for i in range(len(tables)))
    hard = tuple(MCFGHardTable(tid, scope, bans)
                 for tid, (scope, bans) in zip(table_ids, tables, strict=True))
    return MCFGInstance(name, (4,) * 8, tuple(defaults), _OPTIONS, (), hard,
                        version, family or f"fam-{name}")


def _unrank(items, rank):
    remaining = list(items)
    while remaining:
        rank, i = divmod(rank, len(remaining))
        yield remaining.pop(i)


def _edge(i, j, parity):
    return (i, j), tuple((x, y) for x, y in product(_VALUES, repeat=2)
                         if (x + y) % 2 != parity)


def _coupling(a=1, b=1):
    return tuple((x, y, z, w) for x, y, z, w in product(_VALUES, repeat=4)
                 if max(y, z) >= 2 and (x + a * y + b * z + w) % 4 >= 2)


def _fixture_key(master, group, family, stage, slot, purpose):
    labels = ("fixture", "hegel_dual.q2.v2_8", "M-CFG", group, family,
              stage, slot, f"exo:{purpose}", master)
    framed = b"|".join(str(len(b)).encode() + b":" + b for b in map(str.encode, labels))
    return sha256(framed).hexdigest()


def build_hard_c40(fold: int) -> MCFGInstance:
    """Public COMPOSED_GUARD target. Fold zero designates the exposed panel."""
    if not 0 <= fold <= 6:
        raise ValueError("expected panel or fixture fold 1..6")
    if fold:
        # _Group numbers folds from 1, group names from 0. Eval slot 2 is COMPOSED_GUARD.
        key = _fixture_key(_HARD_SEED, f"G{fold - 1}", "Eval/2", "Eval", "2", "mod4")
    else:
        key = _fixture_key(_HARD_SEED, "panel", "fixture", "saturation", "hard", "mod4")

    def stream(purpose):
        return _fixture_key(key, "panel", "transfer", "saturation", "target", purpose)

    tables = []
    for i in range(4):
        tables.extend((_edge(i, (i + 1) % 4, int(i == 3)), _edge(i, i + 4, 0)))
    tables.extend((((0, 1), tuple(product((1, 3), _VALUES))), ((2, 0), ((2, 0), (3, 1)))))
    signs = stream("coupling_signs")
    for i, omissions in enumerate(((6, 7), (6, 7), (5,), (4,))):
        a, b = (1 if int(c, 16) % 2 else -1 for c in signs[2 * i:2 * i + 2])
        for omit in omissions:
            tables.append(((i, *(j for j in range(4, 8) if j != omit)), _coupling(a, b)))
    ids = _unrank((f"t{i}" for i in range(len(tables))), int(stream("table_order"), 16))
    return _instance("q2-" + stream("opaque_id")[:16], (0,) * 8, tables, table_ids=ids,
                     family="q2-" + stream("family_token")[:16])


def _prefix_bans(rng, width, count, plant=None):
    rows = []
    for prefix in product(_VALUES, repeat=width - 1):
        pool = [v for v in _VALUES if prefix + (v,) != plant]
        rows.extend(prefix + (v,) for v in sorted(rng.sample(pool, count)))
    return tuple(rows)


def _planted(regime, seed, width, num_tables, bans_per_prefix):
    # sat3 intentionally omits the table request from its random stream.
    key = f"sat{width}:{regime}:{seed}"
    if width == 4:
        key += f":{num_tables}:{bans_per_prefix}"
    rng = Random(key)
    defaults = tuple(rng.randrange(4) for _ in _OPTIONS)
    while True:
        offsets = [rng.choice((0, 1)) for _ in _OPTIONS]
        if 2 <= sum(offsets) <= 6:
            break
    plant = tuple((d + regime + o) % 4 for d, o in zip(defaults, offsets))
    candidates = list(combinations(_OPTIONS, width))
    rng.shuffle(candidates)
    # Retain the public greedy rule, even when the request is undershot.
    limit = 6 if width == 3 else num_tables // 2
    degrees = [0] * 8
    tables = []
    for scope in candidates:
        if all(degrees[i] < limit for i in scope):
            for i in scope:
                degrees[i] += 1
            bans = _prefix_bans(rng, width, bans_per_prefix, tuple(plant[i] for i in scope))
            tables.append((scope, bans))
            if len(tables) == num_tables:
                break
    return _instance(f"sat{width}-r{regime}-s{seed}", defaults, tables), plant


def build_planted_sat_4ary(regime, seed, *, num_tables=12, bans_per_prefix=2):
    return _planted(regime, seed, 4, num_tables, bans_per_prefix)


def build_planted_sat_3ary(regime, seed, *, num_tables=16):
    return _planted(regime, seed, 3, num_tables, 2)


def _split(rng, *, overlap=False):
    order = list(_OPTIONS)
    rng.shuffle(order)
    size = 3 if overlap else 4
    left, right = tuple(sorted(order[:size])), tuple(sorted(order[-size:]))
    middle = tuple(sorted(order[size:8 - size]))
    defaults = [0] * 8
    for i in left:
        defaults[i] = rng.choice((0, 1))
    for i in right:
        defaults[i] = rng.choice((2, 3))
    for i in middle:
        defaults[i] = rng.randrange(4)
    return defaults, (tuple(sorted(left + middle)), tuple(sorted(right + middle)))


def _tight_block(options, contradiction, rng, decoy_tables, bans_per_2p):
    # Exact constructor rejection criterion on five local variables. Use
    # bit sets to count surviving local tuples without any portfolio calls.
    scopes = list(combinations(options, 3))[:decoy_tables]
    covers = []
    for scope in scopes:
        positions = tuple(options.index(i) for i in scope)
        masks = {}
        for bit, row in enumerate(product(_VALUES, repeat=5)):
            key = tuple(row[i] for i in positions)
            masks[key] = masks.get(key, 0) | (1 << bit)
        covers.append(masks)

    for _ in range(500):
        plant = None if contradiction else {o: rng.randrange(4) for o in options}
        tables = []
        covered = 0
        for scope, masks in zip(scopes, covers):
            projection = None if plant is None else tuple(plant[o] for o in scope)
            bans = _prefix_bans(rng, 3, bans_per_2p, projection)
            tables.append((scope, bans))
            for row in bans:
                covered |= masks[row]
        survivors = 4**5 - covered.bit_count()
        if survivors in ((0,) if contradiction else (1, 2)):
            return tables
    raise RuntimeError("exhausted the public tight-block sampling limit")


def build_symmetric_tight_decoy_unsat(regime, seed, *, decoy_tables=8, bans_per_2p=2):
    rng = Random(f"tight:{regime}:{seed}:{decoy_tables}:{bans_per_2p}")
    defaults, blocks = _split(rng, overlap=True)
    tables = []
    for side, options in enumerate(blocks):
        tables.extend(_tight_block(options, side == regime, Random(rng.randrange(1 << 60)),
                                   decoy_tables, bans_per_2p))
    rng.shuffle(tables)
    return _instance(f"tight5-r{regime}-s{seed}", defaults, tables)


def _trap_patterns(rng, plant):
    """Five binary cylinders per scope, following the public greedy cover."""
    patterns = list(product(range(2), repeat=4))
    if plant is not None:
        return [rng.sample([p for p in patterns if p != plant[:i] + plant[i + 1:]], 5)
                for i in reversed(range(5))]
    for _ in range(200):
        chosen = [[] for _ in range(5)]
        order = list(product(range(2), repeat=5))
        rng.shuffle(order)
        uncovered = set(order)
        for row in order:
            if row not in uncovered:
                continue
            slots = [i for i in range(5) if len(chosen[i]) < 5]
            if not slots:
                break
            slot = rng.choice(slots)
            drop = 4 - slot
            chosen[slot].append(row[:drop] + row[drop + 1:])
            for bit in range(2):
                uncovered.discard(row[:drop] + (bit,) + row[drop + 1:])
        if not uncovered:
            for part in chosen:
                unused = [p for p in patterns if p not in part]
                rng.shuffle(unused)
                while len(part) < 5:
                    part.append(unused.pop())
            return chosen
    raise RuntimeError("exhausted the public trap sampling limit")


def build_4ary_asymmetric_trap(regime, seed):
    rng = Random(f"trap4:{regime}:{seed}")
    defaults, blocks = _split(rng, overlap=True)
    tables = []
    for side, options in enumerate(blocks):
        sub = Random(rng.randrange(1 << 60))
        plant = None if side == regime else tuple(sub.randrange(2) for _ in options)
        maps = {i: sub.choice(_BALANCED) for i in options}
        for scope, patterns in zip(combinations(options, 4), _trap_patterns(sub, plant)):
            bans = tuple(row for row in product(_VALUES, repeat=4)
                         if tuple(maps[o][v] for o, v in zip(scope, row)) in patterns)
            tables.append((scope, bans))
    rng.shuffle(tables)
    return _instance(f"trap4-r{regime}-s{seed}", defaults, tables)


def build_dual_5clique_instance(regime, seed, *, mode="mod4"):
    h = sha256(f"{mode}:{regime}:{seed}".encode()).hexdigest()
    order = list(_unrank(_OPTIONS, int(h[:16], 16)))
    left, middle, right = sorted(order[:3]), sorted(order[3:5]), sorted(order[5:])
    defaults = [0] * 8
    for group, start, mask, offset in ((left, 16, 1, 0), (right, 20, 1, 2), (middle, 24, 3, 0)):
        for j, i in enumerate(group):
            defaults[i] = offset + (int(h[start + j], 16) & mask)

    if mode == "mod4":
        mod, functions, stride, start, width = 4, _BIJECTIONS, 5, 40, 2
    elif mode == "mod2":
        mod, functions, stride, start, width = 2, _BALANCED, 4, 32, 1
    else:
        raise ValueError("unknown modulus")
    tables = []
    for side, outer in (("A", left), ("B", right)):
        options = sorted(outer + middle)
        rank = int(sha256(f"{side}:{seed}".encode()).hexdigest(), 16)
        maps = {o: functions[(rank >> (stride * i)) % len(functions)]
                for i, o in enumerate(options)}
        constants = [(rank >> (start + width * i)) % mod for i in range(4)]
        constants.append((int(regime == side) - sum(constants)) % mod)
        for dropped, c in zip(options, constants):
            scope = tuple(o for o in options if o != dropped)
            bans = tuple(row for row in product(_VALUES, repeat=4)
                         if sum(maps[o][v] for o, v in zip(scope, row)) % mod != c)
            tables.append((scope, bans))
    ordered = list(_unrank(tables, int(h[32:48], 16)))
    suffix = f"{mode}-{regime}-{seed}"
    return _instance("probe-" + suffix, defaults, ordered, family="fam-" + suffix)


def build_dual_c40(regime):
    """The two inline dc40 roots from sweep_unsat_window()."""
    rng = Random(f"dual_c40:{regime}")
    defaults, (left, right) = _split(rng)
    tables = []
    for side, block in enumerate((left, right)):
        for i in range(4):
            tables.append(_edge(block[i], block[(i + 1) % 4], int(side == regime and i == 3)))
    for i in range(3):
        tables.append(((left[i], left[i + 1], right[i], right[i + 1]), _coupling()))
        tables.append(((right[i], right[i + 1], left[(i + 2) % 4], left[(i + 3) % 4]), _coupling()))
    rng.shuffle(tables)
    return _instance(f"dc40-r{regime}", defaults, tables, family=f"f-dc40-{regime}")


def _tetrahedron(options, maps, plant, flip, mod):
    # Every option appears twice with opposite signs. Modulo two the signs
    # disappear, giving the four-regime parity construction as a special case.
    triples = ((0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5))
    for index, positions in enumerate(triples):
        scope = tuple(options[i] for i in positions)
        signs = (-1,) * index + (1,) * (3 - index)

        def residue(row):
            return sum(s * maps[o][v] for s, o, v in zip(signs, scope, row)) % mod

        c = (residue(tuple(plant[o] for o in scope)) + int(flip and index == 3)) % mod
        yield scope, tuple(row for row in product(_VALUES, repeat=3) if residue(row) != c)


def build_unsat_3ary_coupled(regime, seed):
    rng = Random(f"unsat_tet:{regime}:{seed}")
    defaults, (left, right) = _split(rng)
    decoy = [rng.randrange(4) for _ in _OPTIONS]
    tables = []
    for side, options in enumerate((left + right[:2], right + left[:2])):
        maps = {o: rng.choice(_BIJECTIONS) for o in options}
        tables.extend(_tetrahedron(options, maps, decoy, regime == side, 4))
    for i, j, k, l in ((0, 2, 0, 2), (1, 3, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3)):
        scope = (left[i], left[j], right[k], right[l])
        tables.append((scope, _prefix_bans(rng, 4, 1, tuple(decoy[o] for o in scope))))
    rng.shuffle(tables)
    return _instance(f"tet-r{regime}-s{seed}", defaults, tables)


def build_unsat_4regime(regime, seed):
    rng = Random(f"unsat4:{regime}:{seed}")
    order = list(_OPTIONS)
    rng.shuffle(order)
    pairs = [sorted(order[j:j + 2]) for j in range(0, 8, 2)]
    defaults = [order.index(i) // 2 for i in _OPTIONS]
    decoy = [rng.randrange(4) for _ in _OPTIONS]
    tables = []
    for k in range(4):
        options = tuple(o for j, pair in enumerate(pairs) if j != k for o in pair)
        maps = {o: rng.choice(_BALANCED) for o in options}
        tables.extend(_tetrahedron(options, maps, decoy, regime == k, 2))
    rng.shuffle(tables)
    return _instance(f"unsat6-r{regime}-s{seed}", defaults, tables)


def build_regular_4regime_sat_surrogate(regime, seed):
    """Cycle 42 definition following §5.1. Local coordinates are bijections.

    Options 0..3 use the two phases starting at default + regime. For each
    scope, two consecutive residues of the permuted sum modulo four are
    allowed, with the planted residue uniformly in either position. Thus
    every three fixed values admit exactly two completions, and translating
    a value by any nonzero amount changes its forbidden slice.
    """
    rng = Random(f"cycle42:regular:v1:{regime}:{seed}")
    defaults = tuple(rng.randrange(4) for _ in _OPTIONS)
    plant = tuple((defaults[o] + regime + rng.randrange(2)) % 4 if o < 4 else rng.randrange(4)
                  for o in _OPTIONS)
    # The affine planes satisfy a.x = b over GF(2). The two extra sets
    # have nonzero bitwise XOR, so neither can be an affine plane.
    scopes = [tuple(o for o in _OPTIONS if (o & a).bit_count() % 2 == b)
              for a in range(1, 8) for b in range(2)]
    scopes.extend(((0, 1, 2, 4), (3, 5, 6, 7)))
    tables = []
    for scope in scopes:
        local = [rng.choice(_BIJECTIONS) for _ in scope]
        start = sum(p[plant[o]] for p, o in zip(local, scope)) - rng.randrange(2)
        bans = tuple(row for row in product(_VALUES, repeat=4)
                     if (sum(p[v] for p, v in zip(local, row)) - start) % 4 >= 2)
        tables.append((scope, bans))
    name = f"regular-r{regime}-s{seed}"
    return _instance(name, defaults, tables, version="cycle42.v1"), plant


def build_guarded_coloring_surrogate(regime, seed):
    """Cycle 42 definition following §5.2. Option 7 selects a color encoding.

    The shared triangle uses the same encodings in both cliques and appears
    only once. The edge joining the two private vertices of the decoy clique
    excludes a cyclic successor instead of equality. Those vertices can
    therefore share the fourth color for every guard value.
    """
    rng = Random(f"cycle42:guarded:v1:{seed}")
    cliques = ((0, 1, 2, 3, 4), (0, 1, 2, 5, 6))
    altered = cliques[1 - regime][-2:]
    enc = [[rng.choice(_BIJECTIONS) for _ in range(7)] for _ in _VALUES]
    edges = sorted({edge for clique in cliques for edge in combinations(clique, 2)})
    tables = []
    for i, j in edges:
        shift = int((i, j) == altered)
        bans = tuple((g, v, enc[g][j].index((enc[g][i][v] + shift) % 4))
                     for g, v in product(_VALUES, repeat=2))
        tables.append(((7, i, j), bans))
    return _instance(f"guarded-r{regime}-s{seed}", (0,) * 8, tables, version="cycle42.v1")


def build_exclusion(num_tables: int):
    """Reproduce the 192-ban representatives in Turn 22 floor22()."""
    if num_tables not in (13, 14):
        raise ValueError("only the two published exclusion sizes are defined")
    scopes = [(0, 1, 2, 3), (0, 1, 4, 5), (2, 3, 4, 5)]
    scopes += [triple + (7,) for triple in list(combinations(range(7), 3))[:11]]
    tables = [(scope, tuple(row for row in product(_VALUES, repeat=4)
                            if sum(row) % 4 != int(i == 2)))
              for i, scope in enumerate(scopes[:num_tables])]
    return _instance("exposed", (0,) * 8, tables, family="mod4")


_PUBLIC = "reconstructed_public_constructor"
_NEW = "new_surrogate_cycle42"
_EXCLUSION = "expected_verifier_exclusion"
_EXTRA = "sensitivity_catalog_only"
_SURROGATE_NOTE = (
    "Original Turn 22 in-memory definitions were absent. This is a new Cycle 42 "
    "surrogate based on the reported structural specification, never a historical receipt."
)
_EXTRA_REASON = (
    "Outside primary 12-family diagnostic strata; retained separately to prevent "
    "denominator inflation or silent omission"
)


def _case(family, suffix, inst, seed, parameters, *, ancestry=None, provenance=_PUBLIC):
    case_id = family if not suffix else f"{family}-{suffix}"
    role, reason = {
        _PUBLIC: ("primary_diagnostic", "Reconstructed from the public Turn 22 scope22() grid."),
        _NEW: ("primary_diagnostic", _SURROGATE_NOTE),
        _EXCLUSION: ("outside_solved_denominator", "Check the Turn 22 floor22() verifier bounds."),
        _EXTRA: ("separate_sensitivity_catalog", "Distinct additional Turn 22 sensitivity input."),
    }[provenance]
    row = dict(
        case_id=case_id, family_id=family, declared_instance_id=inst.instance_id,
        declared_family_id=inst.family_id, provenance_class=provenance,
        denominator_role=role, surrogate_new_definition=provenance == _NEW,
        generator_version="exit2.mcfg_diagnostics.cycle42.v1", parameters=parameters,
        public_diagnostic_seed=seed, canonical_content_digest=canonical_content_digest(inst),
        input_sha256=sha256(canonical_instance_bytes(inst)).hexdigest(),
        ancestry_key=ancestry or case_id, inclusion_reason=reason,
        table_count=len(inst.hard_tables),
        total_bans=sum(len(t.forbidden_tuples) for t in inst.hard_tables),
    )
    if provenance == _EXTRA:
        row["exclusion_reason"] = _EXTRA_REASON
    if provenance == _EXCLUSION:
        row["exclusion_reason"] = "Mandatory verifier entry plus support exceeds the cold cap."
    if "requested_tables" in parameters:
        requested = parameters["requested_tables"]
        row.update(requested_tables=requested, actual_tables=row["table_count"],
                   table_count_undershoot=row["table_count"] < requested)
    return row, inst


def _planted_case(width, r, s, n, b, *, primary=False):
    name = "planted_sat" if primary else f"planted_sat_{width}ary"
    ancestry = f"planted_sat_seed_{s}" if width == 4 else f"planted_sat_3ary_r{r}_seed_{s}"
    inst, _ = _planted(r, s, width, n, b)
    return _case(name, f"r{r}-s{s}-n{n}-b{b}", inst, s,
                 dict(regime=r, requested_tables=n, bans_per_prefix=b),
                 ancestry=ancestry, provenance=_PUBLIC if primary else _EXTRA)


def _primary():
    for fold in range(7):
        root = f"G{fold}" if fold else "panel"
        group = f"G{fold - 1}" if fold else "panel"
        yield _case("hard_c40", root, build_hard_c40(fold), _HARD_SEED,
                    dict(root=root, fixture_group=group, fold=fold, role="COMPOSED_GUARD"))
    for (n, b), s in product(_PLANTED_GRID, range(6)):
        yield _planted_case(4, s % 4, s, n, b, primary=True)
    for b, seeds, sizes in ((2, range(4), (8, 10)), (3, (0,), (4, 5, 6))):
        for r, s, d in product(range(2), seeds, sizes):
            inst = build_symmetric_tight_decoy_unsat(r, s, decoy_tables=d, bans_per_2p=b)
            yield _case(f"ternary{16 * b}", f"r{r}-s{s}-d{d}", inst, s,
                        dict(regime=r, decoy_tables=d, bans_per_2p=b))
    for r, s in product(range(2), range(4)):
        yield _case("trap_4ary_80", f"r{r}-s{s}", build_4ary_asymmetric_trap(r, s),
                    s, dict(regime=r))
    for mode, r in product(("mod2", "mod4"), ("A", "B")):
        inst = build_dual_5clique_instance(r, "seed-0", mode=mode)
        yield _case(mode, r, inst, "seed-0", dict(regime=r, mode=mode),
                    ancestry="dual_5clique_seed-0")
    for r in range(2):
        yield _case("dual_c40", f"r{r}", build_dual_c40(r), f"dual_c40:{r}", dict(regime=r))
    for r in range(2):
        yield _case("signed_tetrahedron", f"r{r}-s0", build_unsat_3ary_coupled(r, 0),
                    0, dict(regime=r))
    for r, s in product(range(4), range(3)):
        yield _case("four_regime_parity", f"r{r}-s{s}", build_unsat_4regime(r, s),
                    s, dict(regime=r))
    for r, s in product(range(4), range(4)):
        inst, _ = build_regular_4regime_sat_surrogate(r, s)
        yield _case("regular_4regime_sat_surrogate", f"r{r}-s{s}", inst, s,
                    dict(regime=r, phase_options=[0, 1, 2, 3]), provenance=_NEW)
    for r, s in product(range(2), range(3)):
        yield _case("guarded_coloring_surrogate", f"r{r}-s{s}",
                    build_guarded_coloring_surrogate(r, s), s, dict(regime=r, guard=7),
                    ancestry=f"guarded_coloring_seed_{s}", provenance=_NEW)


def _sensitivity_requests():
    for r, s, n in product(range(4), range(4), (14, 16, 18)):
        yield _planted_case(3, r, s, n, 2)
    for r, s, (n, b) in product(range(4), range(3), ((10, 2), (12, 2), (8, 3))):
        yield _planted_case(4, r, s, n, b)


def _catalog():
    primary = list(_primary())
    exclusions = [_case(f"mod4_{n}x192_exclusion", "", build_exclusion(n), "floor22",
                        dict(num_tables=n, bans_per_table=192), ancestry="floor22_mod4",
                        provenance=_EXCLUSION) for n in (13, 14)]
    by_digest = {row["canonical_content_digest"]: row["case_id"] for row, _ in primary}
    distinct = {}
    deduplication, overlaps = [], []
    for row, inst in _sensitivity_requests():
        digest = row["canonical_content_digest"]
        request = dict(request_id=row["case_id"], canonical_content_digest=digest,
                       parameters=row["parameters"], public_diagnostic_seed=row["public_diagnostic_seed"])
        if digest in by_digest:
            overlaps.append(dict(request, overlap_with_primary_case_id=by_digest[digest],
                                 exclusion_reason="Already represented in the primary diagnostic suite."))
            continue
        retained, _ = distinct.setdefault(digest, (row, inst))
        if row["family_id"] == "planted_sat_3ary":
            deduplication.append(dict(request, case_id=retained["case_id"]))

    sensitivity = list(distinct.values())
    all_rows = [row for row, _ in primary + exclusions + sensitivity]
    if (len(primary), len(exclusions), len(sensitivity), len(deduplication), len(overlaps),
            len({x["case_id"] for x in all_rows}), len({x["canonical_content_digest"] for x in all_rows})
            ) != (145, 2, 60, 48, 6, 207, 207):
        raise ValueError("diagnostic grid or overlap counts changed")
    return primary, exclusions, sensitivity, deduplication, overlaps


def iter_cases():
    """Yield (metadata, typed input) in frozen order, once per distinct problem."""
    primary, exclusions, sensitivity, _, _ = _catalog()
    yield from primary
    yield from exclusions
    yield from sensitivity


def build_manifest() -> dict:
    primary, exclusions, sensitivity, deduplication, overlaps = _catalog()
    sources = ("types_and_tariff.py", "families.py", "blind_dispatcher.py",
               "independent_verifier.py", "runner.py")
    return dict(
        schema_version="exit2.mcfg_diagnostics.manifest.v1",
        source_sha256={name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                       for name in sources},
        cold_cap_units=COLD_CAP_UNITS,
        freeze_policy="FROZEN_BEFORE_COSTED_EXECUTION_NO_RESULT_DIRECTED_REPAIR",
        historical_145_status="REPORTED_ONLY_NOT_HISTORICAL_RECEIPTS",
        historical_145=dict(status="HISTORICAL_REPORTED_ONLY", reported_solved=145,
                            reported_total=145, reported_max_units=48973),
        surrogate_definition_note=_SURROGATE_NOTE,
        primary_cases=[row for row, _ in primary],
        verifier_exclusions=[row for row, _ in exclusions],
        sensitivity_catalog=[row for row, _ in sensitivity],
        sensitivity_deduplication=deduplication,
        sensitivity_overlaps=overlaps,
    )
