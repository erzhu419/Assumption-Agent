"""Offline arithmetic and document checks for the invented Arena B v2.5 example."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "docs/architecture"
RULING = (
    ROOT
    / "workflow/05_handoff/attachments_turn17_cycle36"
    / "Hegel_Dual_T17_Independent_Ruling.md"
)
COURSE = ARCH / "HEGEL_DUAL_STAGE0_ARENA_B_V2_4_COURSE_TIMETABLING.md"
JOINT = ARCH / "HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_4_DRAFT.md"
PAPER = ARCH / "HEGEL_DUAL_STAGE0_ARENA_B_V2_5_DOMAIN_COMPARISON.md"
TEXT = PAPER.read_text(encoding="utf-8")


def table(first_column):
    """Read one of the paper's simple data tables, preserving row order."""
    lines = [line.strip() for line in TEXT.splitlines()]
    (start,) = (i for i, line in enumerate(lines) if line.startswith(f"| {first_column} |"))
    rows = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        key, *values = (cell.strip() for cell in line.strip("|").split("|"))
        assert key not in rows
        rows[key] = values
    return rows


@pytest.mark.parametrize(
    "path,digest",
    [
        (RULING, "e05b7705f6e0d352da79542d74217ad282b25c2a6f8baa06ca31718361e65d55"),
        (COURSE, "3c934ecf86a25005009e24a6ce4ecb171625c8f7ecc80cfe54795642c2de386f"),
        (JOINT, "cc1ce8556b7d86467c7947061580d3904d4db46091ed9a6d80e7fb6ac8e0c92a"),
    ],
)
def test_pinned_authorities(path, digest):
    assert sha256(path.read_bytes()).hexdigest() == digest
    assert path.name in TEXT and digest in TEXT


def test_exact_status_section_including_terminal_newline():
    heading = b"## Machine-readable Turn 17 status\n\n```text\n"
    source = RULING.read_bytes()
    section = source[source.index(heading):]
    # Pinned lines 187–238 include 51 assignments and the closing fence.
    body = section.removeprefix(heading)
    assert len(body.splitlines()) == 52
    assert body.endswith(b"```\n")
    payload = body.removesuffix(b"```\n")
    assert len(payload.split(b"\n")) == 52  # The last field is empty.
    assert len(payload.splitlines()) == 51
    assert all(line.count(b" = ") == 1 for line in payload.splitlines())
    paper = PAPER.read_bytes()
    assert paper.count(heading) == 1
    assert paper[paper.index(heading):] == section


def test_scope_and_binding_course_clarifications():
    assert TEXT.splitlines()[2] == (
        "**Zero benchmarks endorsed, inspected, downloaded, or admitted. "
        "Zero live B catalog lookups or screens executed. "
        "The arithmetic worked example below is invented and earns zero study credit.**"
    )
    course = TEXT.split("## 4. B-CT")[1].split("## 5.")[0]
    for phrase in (
        "at least one legal internal assignment",
        "nonempty local support",
        "at least one surviving legal joint row",
        "strictly proper target scope",
        "direct solver work with zero incremental map credit",
        "Higher-arity containment, duplicate choices, dominance and resource symmetries",
        "unimplemented baseline earns zero novelty credit",
        "stale `18`-class early stop is superseded",
        "24 independent closed classes at G = 8",
        "STRICT_GLOBAL_DISJOINT",
        "550 native positions",
        "simultaneous whole-lineage role matching and chronological feasibility",
        "25 truly separate owners there is room for at most one loss",
    ):
        assert phrase in course


def test_common_capacity_and_one_conditional_plan():
    groups = 8
    expected = [
        2 * (4 + 3 + 3), 2 * 2 * 10, 2 * 2, 2 * 2, 8 * groups, 2,
        groups, groups, 20 * groups, 20 * groups, 10 * groups,
    ]
    assert (sum(expected[:6]), sum(expected[6:10]), expected[-1]) == (134, 336, 80)
    assert 12 + groups + 4 == 24 and sum(expected) == 550
    matrix = table("Role for either candidate")
    for column in (1, 2):
        assert [int(row[column]) for row in matrix.values()] == [*expected, 550]
    plan = TEXT.split("## 7.")[1].split("## Machine-readable")[0]
    assert "B-CFG only" in plan and "Freeze exactly 32 slots" in plan
    assert "No execution in Cycle 37" in plan and "U < 24" in plan
    assert "https://api.github.com" in plan
    assert list(table("Fixed route template")) == [
        "`/repositories/{id}`",
        "`/repositories/{id}/releases?per_page=8&page=1`",
    ]
    assert "64 total requests" in plan and "No redirects, retries" in plan
    assert "Passing optimistic screening earns zero admission credit" in TEXT


# Native input specifications. No arithmetic results or clause IDs are imported.
GEN = "123"
VERSION = dict(zip("abcdpqrs", "11231123"))


def adapts(left, right):
    return left == right or (left, right) == ("1", "2")


@dataclass
class Model:
    domains: dict[str, str]
    allowed: dict[str, set[str]]

    def rows(self, scope):
        """Induce only whole native relations, including on the empty face."""
        rules = [
            (scope.index(u), scope.index(v), pairs)
            for (u, v), pairs in self.allowed.items()
            if u in scope and v in scope
        ]
        for row in product(*(self.domains[key] for key in scope)):
            if all(row[i] + row[j] in pairs for i, j, pairs in rules):
                yield "".join(row)


S = Model(
    dict.fromkeys("UVW", GEN),
    {
        scope: {x + y for x in GEN for y in GEN if adapts(x, y) != (scope == "UW")}
        for scope in ("UV", "UW", "VW")
    },
)
T = Model(
    {"A": GEN, "B": "abcd", "C": "pqrs", "D": GEN},
    {
        "AB": {VERSION[b] + b for b in "abcd"},
        "BC": {"ap", "ar", "bq", "cr", "ds"},
        "CD": {c + d for c in "pqrs" for d in GEN if adapts(VERSION[c], d)},
        "AD": {"13", "21", "32"},
    },
)
RELAXED = Model(T.domains, {**T.allowed, "AD": T.allowed["AD"] | {"12"}})
# Each legal AB pair can also be identified by B alone, since A is determined.
BUNDLED = Model(
    {k: T.domains[k] for k in "BCD"},
    {
        "BC": T.allowed["BC"],
        "BD": {b + d for a, b in T.allowed["AB"] for d in GEN if a + d in T.allowed["AD"]},
        "CD": T.allowed["CD"],
    },
)


def subsets(sequence, max_size=None):
    for size in range((len(sequence) if max_size is None else max_size) + 1):
        yield from combinations(sequence, size)


@pytest.mark.parametrize(
    "name,model,total,expected",
    [
        ("S", S, 27, [1, 3, 3, 3, 4, 5, 4, 0]),
        ("T", T, 144, [1, 3, 4, 4, 3, 4, 12, 3, 5, 12, 6, 5, 4, 6, 7, 0]),
    ],
)
def test_all_induced_subsets_and_unique_minimal_denial(name, model, total, expected):
    assert len(list(product(*model.domains.values()))) == total
    scopes = ["".join(keys) for keys in subsets(model.domains)]
    counts = [len(list(model.rows(scope))) for scope in scopes]
    assert counts == expected
    assert counts[-1] == 0 and all(counts[:-1])
    printed_scopes, printed_counts = table("Root")[name]
    assert printed_scopes.split() == [scope or "empty" for scope in scopes]
    assert list(map(int, printed_counts.split())) == counts


def test_native_tables_and_one_request_relaxation():
    assert {k: set(row[0].split()) for k, row in table("Target scope").items()} == T.allowed
    assert RELAXED.allowed["AD"] - T.allowed["AD"] == {"12"}
    valid = list(RELAXED.rows("ABCD"))
    assert valid == ["1ap2", "1ar2", "1bq2"]
    assert "Exactly **3**" in TEXT and " ".join(valid) in TEXT


FIBERS = {"U": "AB", "V": "C", "W": "D"}


def project(key, row):
    if key == "U":
        a, b = row
        assert a == VERSION[b]
        return a
    if key == "V":
        return VERSION[row]
    assert key == "W"
    return row


def test_total_fibers_and_all_local_preimages():
    printed = table("Source option")
    fibers = {}
    for key, scope in FIBERS.items():
        rows = list(T.rows(scope))
        images = [project(key, row) for row in rows]
        assert rows and set(images) == set(S.domains[key])
        assert printed[key] == [scope, " ".join(rows), " ".join(images)]
        fibers[key] = rows
    assert list(map(len, fibers.values())) == [4, 4, 3]
    assert "".join(FIBERS.values()) == "".join(T.domains)

    supports = table("Source relation")
    gaps = {}
    sizes = []
    for (u, v), legal in S.allowed.items():
        scope = FIBERS[u] + FIBERS[v]
        assert set(scope) < set(T.domains)
        pairs = list(product(fibers[u], fibers[v]))
        rows = list(T.rows(scope))
        survivors = [(x, y) for x, y in pairs if x + y in rows]
        assert rows and rows == [x + y for x, y in survivors]
        images = [project(u, x) + project(v, y) for x, y in survivors]
        assert set(images) <= legal
        gaps[u + v] = legal - set(images)
        sizes.append((len(rows), len(pairs)))
        assert supports[u + v] == [
            scope, f"{len(rows)} / {len(pairs)}", " ".join(rows), " ".join(images)
        ]
    assert sizes == [(5, 16), (4, 12), (6, 12)]
    assert tuple(map(sum, zip(*sizes))) == (15, 40)
    assert gaps == {"UV": set(), "UW": {"23", "31"}, "VW": set()}


@pytest.mark.parametrize("model", [S, T, BUNDLED], ids=["source", "target", "contracted"])
def test_no_twin_or_dominance_reduction(model):
    for u, domain in model.domains.items():
        neighbors = {
            x: {
                (v, y)
                for v in model.domains if v != u
                for first, y in model.rows(u + v) if first == x
            }
            for x in domain
        }
        for x, y in permutations(domain, 2):
            assert neighbors[x] - neighbors[y], (u, x, y)


def ordinary_embeddings(left, right):
    """All option injections and contravariant value injections, ignoring type barriers."""
    for image in permutations(right.domains, len(left.domains)):
        options = dict(zip(left.domains, image))
        choices = [
            permutations(left.domains[u], len(right.domains[v]))
            for u, v in options.items()
        ]
        for values in product(*choices):
            maps = {
                u: dict(zip(right.domains[v], row))
                for (u, v), row in zip(options.items(), values)
            }
            if all(
                maps[u][x] + maps[v][y] in allowed
                for (u, v), allowed in left.allowed.items()
                for x, y in right.rows(options[u] + options[v])
            ):
                yield options, maps


def test_exhaustive_option_non_inclusion():
    triples = list(permutations(T.domains, 3))
    assert len(triples) == 24
    for triple in triples:
        assert any("".join(sorted(pair)) not in T.allowed for pair in combinations(triple, 2))
    assert not list(permutations(S.domains, 4))
    for other in (T, BUNDLED):
        assert not list(ordinary_embeddings(S, other))
        assert not list(ordinary_embeddings(other, S))
    assert next(ordinary_embeddings(S, S))
    assert next(ordinary_embeddings(T, T))


def cnf(model):
    """Number indicators, then exact-one clauses, then forbidden joint choices."""
    ids = {}
    start = 1
    for option, values in model.domains.items():
        ids[option] = dict(zip(values, range(start, start + len(values))))
        start += len(values)
    clauses = [tuple(group.values()) for group in ids.values()]
    for group in ids.values():
        clauses.extend((-x, -y) for x, y in combinations(group.values(), 2))
    for u, v in sorted(model.allowed):
        for x, y in product(ids[u], ids[v]):
            if x + y not in model.allowed[u + v]:
                clauses.append((-ids[u][x], -ids[v][y]))
    return ids, clauses


@pytest.mark.parametrize(
    "name,model,variables,amo,cross,total",
    [
        ("S", S, 9, 9, [5, 4, 5], 26),
        ("T", T, 14, 18, [8, 6, 11, 6], 53),
    ],
)
def test_exact_cnf_inventory(name, model, variables, amo, cross, total):
    ids, clauses = cnf(model)
    assert [i for group in ids.values() for i in group.values()] == list(range(1, variables + 1))
    assert sum(len(list(combinations(group, 2))) for group in ids.values()) == amo
    scopes = sorted(model.allowed)
    for (u, v), expected in zip(scopes, cross, strict=True):
        assert sum((-x, -y) in clauses for x in ids[u].values() for y in ids[v].values()) == expected
    assert len(clauses) == len(set(clauses)) == len(ids) + amo + sum(cross) == total
    assert table("CNF")[name] == [
        str(len(ids)), str(amo), ", ".join(f"{s} {n}" for s, n in zip(scopes, cross)), str(total)
    ]


@pytest.mark.parametrize("model", [S, T, RELAXED], ids=["source", "target", "relaxed"])
def test_exact_translation_in_both_directions(model):
    ids, clauses = cnf(model)
    variables = [i for group in ids.values() for i in group.values()]
    decoded = []
    for true_ids in subsets(variables):
        bits = set(true_ids)
        if all(any((abs(lit) in bits) == (lit > 0) for lit in clause) for clause in clauses):
            result = []
            for group in ids.values():
                (value,) = (x for x, i in group.items() if i in bits)
                result.append(value)
            decoded.append("".join(result))
    assert sorted(decoded) == sorted(model.rows("".join(ids)))


def signed_clause_embedding(left, right):
    """The disjoint positive domain clauses cover all variables of these CNFs."""
    domains = [c for c in left if all(lit > 0 for lit in c)]
    assert sorted(i for c in domains for i in c) == sorted({abs(i) for c in left for i in c})
    # A domain clause must map to an equal-width clause. Its image fixes all
    # the corresponding signs. Backtrack over every still-injective image.
    available = {frozenset(c) for c in right}

    def search(index, mapping):
        if index == len(domains):
            return all(
                frozenset(mapping[i] if i > 0 else -mapping[-i] for i in c) in available
                for c in left
            )
        source = domains[index]
        used = set(map(abs, mapping.values()))
        for target in right:
            if len(source) != len(target) or used.intersection(map(abs, target)):
                continue
            for image in permutations(target):
                if search(index + 1, {**mapping, **dict(zip(source, image))}):
                    return True
        return False

    return search(0, {})


def test_signed_clause_subset_non_inclusion_and_positive_control():
    _, source = cnf(S)
    _, target = cnf(T)
    assert sum(len(c) == 3 for c in source) == 3
    assert sum(len(c) == 3 for c in target) == 2
    assert max(map(len, source)) == 3 < max(map(len, target)) == 4
    assert not signed_clause_embedding(source, target)
    assert not signed_clause_embedding(target, source)
    renamed = [tuple(-x for x in c) for c in reversed(source)]
    assert signed_clause_embedding(source, [*renamed, (10,)])


@pytest.mark.parametrize("model", [S, T], ids=["source", "target"])
def test_o5_every_old_presence_table_and_deletion_witness(model):
    keys = tuple(model.domains)
    root = set(keys)
    feasible = [set(face) for face in subsets(keys) if list(model.rows(face))]
    assert root not in feasible
    assert all((set(face) in feasible) == (set(face) != root) for face in subsets(keys))
    for scope in subsets(keys, 2):
        omitted = next(key for key in keys if key not in scope)
        witness = root - {omitted}
        assert witness in feasible and witness.issuperset(scope)
        observed = {tuple(key in face for key in scope) for face in feasible}
        all_present = (True,) * len(scope)
        inputs = list(product((False, True), repeat=len(scope)))
        for accepted in subsets(inputs):
            if observed.issubset(accepted):
                assert all_present in accepted
    assert "1ar" in T.rows("ABC") and "bq2" in T.rows("BCD")


def test_o5_coarse_version_recoding_cannot_project():
    # Each pair has the same two coarse inputs, even with the partition granted.
    witnesses = {"UV": "2cr", "VW": "r2", "UW": "3d2"}
    typed = {}
    for (u, v), row in witnesses.items():
        scope = FIBERS[u] + FIBERS[v]
        assert row in T.rows(scope)
        cut = len(FIBERS[u])
        pair = project(u, row[:cut]) + project(v, row[cut:])
        assert set(pair) <= set("23") and pair in S.allowed[u + v]
        typed[u + v] = pair
    assert typed == {"UV": "22", "VW": "22", "UW": "32"}
    candidates = list(product(GEN, repeat=3))
    assert len(candidates) == 27
    for u, v, w in candidates:
        image = {"UV": u + v, "VW": v + w, "UW": u + w}
        assert any(pair not in S.allowed[scope] for scope, pair in image.items())


def proof(name):
    """Read exactly the published records, without running an external solver."""
    section = TEXT.split(f"**{name}")[1]
    block = section.split("```text\n", 1)[1].split("\n```", 1)[0]
    records = []
    for line in block.splitlines():
        fields = list(map(int, line.split()))
        assert fields[-1] == 0 and fields.count(0) == 2
        end = fields.index(0)
        records.append((fields[0], tuple(fields[1:end]), tuple(fields[end + 1:-1])))
    return records


def check_rup(originals, trace):
    """Negate each addition in isolation, then follow only its named hints."""
    database = dict(enumerate(originals, 1))
    variables = {abs(i) for clause in originals for i in clause}
    assert trace
    for step, (number, clause, hints) in enumerate(trace):
        assert number == len(database) + 1
        assert (not clause) == (step == len(trace) - 1)
        assert hints and clause not in database.values()
        assert len(set(map(abs, clause))) == len(clause)
        assert set(map(abs, clause)) <= variables
        true = {-i for i in clause}
        for index, hint in enumerate(hints):
            assert 0 < hint < number
            previous = database[hint]
            assert true.isdisjoint(previous), (number, hint, "already satisfied")
            remaining = [i for i in previous if -i not in true]
            if index + 1 == len(hints):
                assert not remaining, (number, hint, "missing conflict")
            else:
                assert len(remaining) == 1, (number, hint, "expected unit")
                true.add(remaining[0])
        database[number] = clause


@pytest.mark.parametrize(
    "label,model,expected",
    [
        ("Source RUP.", S, (9, 13, 36, 58, 116)),
        ("Direct target RUP.", T, (3, 2, 39, 44, 88)),
        ("Lifted target RUP.", T, (14, 23, 66, 103, 206)),
    ],
)
def test_every_published_rup_hint_and_invoice(label, model, expected):
    _, original = cnf(model)
    records = proof(label)
    check_rup(original, records)
    costs = (len(records), sum(len(c) for _, c, _ in records), sum(len(h) for _, _, h in records))
    invoice = (*costs, sum(costs), 2 * sum(costs))
    assert invoice == expected
    assert tuple(map(int, table("Proof")[label.split()[0]])) == invoice
    # No step may lose its final conflict or use its own clause as evidence.
    for index, (number, clause, hints) in enumerate(records):
        for broken in (hints[:-1], (number, *hints[1:])):
            mutated = records.copy()
            mutated[index] = (number, clause, broken)
            with pytest.raises(AssertionError):
                check_rup(original, mutated)


def test_lift_is_the_expanded_source_proof():
    """Independently pull back every source ban and every source proof line."""
    source, source_cnf = cnf(S)
    target, target_cnf = cnf(T)
    inverse = {}
    for key, representative in zip("UVW", "ACD"):
        for generation, variable in source[key].items():
            inverse[variable] = [
                i for x, i in target[representative].items()
                if (VERSION[x] if key == "V" else x) == generation
            ]

    def expand(clause):
        assert all(lit < 0 for lit in clause)
        for row in product(*(inverse[-lit] for lit in clause)):
            yield tuple(-i for i in row)

    # Within-option and cross-option bans must hold before using the denial.
    missing = [
        row for clause in source_cnf if clause[0] < 0
        for row in expand(clause) if row not in target_cnf
    ]
    assert len(missing) == 7
    assert all(-i in target["A"].values() and -j in target["C"].values() for i, j in missing)
    additions = []
    skipped = []
    for _, clause, _ in proof("Source RUP."):
        for row in expand(clause):
            if row in target_cnf:
                skipped.append(target_cnf.index(row) + 1)
            else:
                additions.append(row)
    assert skipped == [34, 35]
    lifted = proof("Lifted target RUP.")
    assert [clause for _, clause, _ in lifted] == missing + additions
    assert [hints[-1] for _, _, hints in lifted] == [2] * 7 + [3] * 3 + [4] * 3 + [1]
    prices = table("Proof")
    assert int(prices["Direct"][3]) < int(prices["Lifted"][3])
    assert "Zero incremental transport credit" in TEXT
