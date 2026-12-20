"""Offline Gate A groups (2), (3), and (5) with independent synthetic oracles."""

import hmac
import json
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product

import pytest

from hegel_machine.cognition import m14_m3_sampler as sampler
from hegel_machine.cognition import m14_m3_stats as stats
from hegel_machine.cognition import m14_m3_witness_grammar as grammar
from hegel_machine.cognition.m14_m1_lean_runner import assert_zero_live_dispatch

fixture_origin = "SYNTHETIC_GATE_A_FROM_34_PUBLIC_ONLY"


class _RefPRNG:
    def __init__(self, seed):
        self.seed = seed
        self.counters = Counter()
        self.prefix = {}

    @staticmethod
    def master_seed(frame, sampler, source, beacon):
        return sha256(b":".join(x.encode() for x in (frame, sampler, source, beacon))).digest()

    def word(self, tag, index):
        if tag not in self.prefix:
            self.prefix[tag] = hmac.new(self.seed, (tag + ":").encode(), "sha256")
        digest = self.prefix[tag].copy()
        digest.update(str(index).encode("ascii"))
        return int.from_bytes(digest.digest()[:8], "big")

    def below(self, tag, m):
        assert 1 <= m <= 2**64
        if m == 1:
            return 0
        last = 2**64 - 1 - (2**64 % m)
        while True:
            word = self.word(tag, self.counters[tag])
            self.counters[tag] += 1
            if word <= last:
                return word % m

    def shuffle(self, tag, items):
        # Remove a random item by replacing it with the last, then fill from the right.
        pool = list(items)
        out = []
        while len(pool) > 1:
            index = self.below(tag, len(pool))
            out.append(pool[index])
            pool[index] = pool[-1]
            pool.pop()
        return pool + out[::-1]

    def draw(self, tag, slot, active, disqualified, pending, solver):
        tail = [s for s in pending if s != slot]
        options = {}
        for cfg in solver.domains[slot]:
            if solver({**active, slot: cfg}, disqualified, tail):
                options.setdefault(cfg["focal_key"], {})[cfg["config_key"]] = cfg
        focal = sorted(options)[self.below(tag, len(options))]
        configs = options[focal]
        return configs[sorted(configs)[self.below(tag, len(configs))]]


class _RefWitnessEncoder:
    @staticmethod
    def digest(values):
        # Literal byte grammar for the equal-depth Nat sublanguage only.
        binders = ','.join('{"ast":["nat",%d],"type":"Nat"}' % x for x in values)
        raw = '{"binders":[' + binders + '],"v":"m14-wit-tuple-v1"}'
        return sha256(raw.encode("ascii")).hexdigest()

    @classmethod
    def pool(cls):
        return sorted((cls.digest(t), t) for t in product(range(4), repeat=5))[:256]


class _RefGlobalFeasible:
    """Exhaustive primary-only oracle for the small footprint conflict fixtures."""

    def __init__(self, domains, quotas):
        self.domains = domains
        self.quotas = quotas

    def __call__(self, active, disqualified, pending):
        blocked = {m for cfg in disqualified for m in cfg["footprint"]}
        for trial in product(*(self.domains[s] for s in pending)):
            roster = [*active.values(), *trial]
            used = [m for cfg in roster for m in set(cfg["footprint"])]
            if len(set(used)) != len(used) or blocked.intersection(used):
                continue
            counts = {s: Counter(c["kappa_regime"] for c in roster if c["stratum_id"] == s)
                      for s in self.quotas}
            if len(roster) == sum(q["primary"] for q in self.quotas.values()) and all(
                sum(counts[s].values()) == q["primary"]
                and counts[s]["HD_HARDER"] >= q["min_harder"]
                and counts[s]["HD_EASIER"] >= q["min_easier"]
                for s, q in self.quotas.items()
            ):
                return True
        return False


class _RefExactLag1:
    @staticmethod
    def squared(z):
        # Center each side in units of 1/(len(z)-1) before taking inner products.
        def center(v):
            total = sum(v)
            return [len(v) * x - total for x in v]

        a, b = center(z[:-1]), center(z[1:])
        norm = sum(x * x for x in a) * sum(y * y for y in b)
        cross = sum(x * y for x, y in zip(a, b))
        return Fraction(cross**2, norm) if norm else Fraction(0)

    @classmethod
    def run(cls, rows, n_perms=10000):
        ordered = sorted(rows, key=lambda r: r["family_exec_index"])
        assert [r["family_exec_index"] for r in ordered] == list(range(1, 193))
        triples = [[r["U_H"], r["U_L"], r["h_execution_slot"]] for r in ordered]
        raw = json.dumps(triples, separators=(",", ":")).encode("ascii")
        digest = sha256(raw).hexdigest()
        seed = sha256(b"m14_m3_diag_v1:" + digest.encode("ascii")).digest()
        rng = _RefPRNG(seed)
        stream = "diag_lag1_perm"
        z = [h - l for h, l, _ in triples]
        obs = cls.squared(z)
        hits = sum(cls.squared(rng.shuffle(stream, z)) >= obs for _ in range(n_perms))
        p = Fraction(hits + 1, n_perms + 1)
        return dict(r1_sq=obs, hits=hits, p=p, final_counter=rng.counters[stream],
                    diag_input_sha256=digest, diag_seed_hex=seed.hex(),
                    n_perms=n_perms, confirmatory_eligible=n_perms == 10_000,
                    downgrade_trigger=obs > Fraction(1, 16) and p < Fraction(1, 100))


@pytest.fixture(autouse=True)
def _gate_a_only():
    assert_zero_live_dispatch()
    assert fixture_origin == sampler.SYNTHETIC
    yield
    assert_zero_live_dispatch()


def _row(**data):
    return dict(fixture_origin=fixture_origin, **data)


def _outcomes():
    return [_row(family_id=f"P{192-i:03}", family_exec_index=i + 1, h_execution_slot=1 + i % 2,
                 U_H=24, U_L=12, timed_out_slot_1=False, timed_out_slot_2=False,
                 halt_triggered=False, family_safety_failed=False, safety_violation_classes=[],
                 runtime_invariance_passed=True,
                 time_block=i // 16 + 1, account_window_group_id="public")
            for i in range(192)]


def _golden_rows(vector):
    rows = _outcomes()
    bits = ("0001110001100011" * 2 + "0001110001110011") * 4
    for i, row in enumerate(rows):
        if (bits[i] == "0" if vector == "A" else i in (15, 16)):
            row.update(U_H=0, U_L=0)
    return rows


@pytest.mark.parametrize("vector,digest,seed,squared,hits", [
    ("A", "97537650d1f15a929fa682db517ef55be50330fb2a797d50670f487849029b0a",
     "cf94de6b51d4e99ad5d85988a6882d4c90bf54b854778f1539795b6a8437656b",
     Fraction(323761, 5125692), 15),
    ("B", "474fde6d6e3a2192e76f447b5eb8de77e34478fb121b0acc818447e3a5631ebf",
     "5f5c25ad3f66cd2385c175c15a32be3e95a9245a8aea22097d968553186ba19b",
     Fraction(34969, 142884), 81),
])
def test_group5_exact_lag1_golden_both_file_orders(vector, digest, seed, squared, hits):
    rows = _golden_rows(vector)
    expected = dict(diag_input_sha256=digest, diag_seed_hex=seed, r1_sq=squared, hits=hits,
                    n_perms=10_000, confirmatory_eligible=True,
                    p=Fraction(1 + hits, 10001), final_counter=1910000, downgrade_trigger=True)
    for order in ("family_exec_index", "family_id"):
        ordered = sorted(rows, key=lambda r: r[order])
        assert stats.run_lag1_autocorr_diagnostic(ordered) == expected
        assert _RefExactLag1.run(ordered) == expected


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("delay", [False, True])
def test_group5_slot_2_delay(swap, delay):
    rows = _outcomes()
    for row in rows:
        if swap:
            row["h_execution_slot"] = 3 - row["h_execution_slot"]
        if delay:
            # Only the second position misses its budget, irrespective of tier.
            row["U_H" if row["h_execution_slot"] == 2 else "U_L"] = 0
            row["timed_out_slot_2"] = True
    result = stats.run_slot_interference_diagnostic(rows)
    assert result["confirmatory_eligible"] is True and result["n_perms"] == 10_000
    assert result["diag_input_sha256"] == stats.derive_diag_seed(rows)[1]
    assert result["n1"] == result["n2"] == 96
    assert result["T_obs"] == (18 if delay else 0)
    for key in ("p", "timeout_p", "util_p"):
        assert result[key] == (Fraction(1, 10001) if delay else Fraction(1))
    assert result["downgrade_trigger"] is delay


# Excluded public module paths supply all synthetic module labels. For clean
# caller simulations we mark only a subset excluded, then test the full ban.
_PUBLIC = sorted(sampler.load_excluded_34_modules())
_SEED_ARGS = ("a" * 64, "b" * 64, "nist-beacon-v2", "0" * 128)
_SEED = bytes.fromhex("0ab38e377d3ca1ae3fe745c9f97c4afa682566731698aed22d44c9b45bff9da6")


def test_group2_inventory_fan_in_reversal_and_tie():
    paths = "".join(m.replace(".", "/") + ".lean\n" for m in _PUBLIC)
    assert len(_PUBLIC) == 34
    assert sha256(paths.encode()).hexdigest() == (
        "6697198ca366b4f63c035938d01112207a5f83c50ca352274ef17d4cd001279e")
    assert len(set(sampler.EXCLUSION_TAXONOMY)) == 20
    fixture = _row(callers={"A": [(f"a{i}", _PUBLIC[i]) for i in range(4)],
                            "B": [(f"b{i}", _PUBLIC[4 + i]) for i in range(3)]})
    graph = fixture["callers"]
    raw = sampler.compute_clean_fan_in(graph, frozenset())
    assert raw == {"A": 4, "B": 3}
    assert sampler.order_primary_fork_pair("B", "A", raw) == ("A", "B")
    clean = sampler.compute_clean_fan_in(graph, frozenset(_PUBLIC[:2]))
    assert clean == {"A": 2, "B": 3}
    assert sampler.order_primary_fork_pair("A", "B", clean) == ("B", "A")
    assert sampler.compute_clean_fan_in(graph, frozenset(_PUBLIC)) == {"A": 0, "B": 0}
    tied = sampler.compute_clean_fan_in(graph, frozenset(_PUBLIC[:1]))
    with pytest.raises(sampler.ExclusionError, match="EXC_EQUAL_FAN_IN"):
        sampler.order_primary_fork_pair("A", "B", tied)
    with pytest.raises(sampler.ExclusionError):
        sampler.order_primary_fork_pair("A", "B", {"A": 1, "B": 0})


def test_group2_caller_universe_and_total_payment_key():
    bad = ["a._b", "a.match_c", "a.proof_d", "a.eq_e", "a.rec", "a.recOn", "_a", "self"]
    calls = [(x, _PUBLIC[0]) for x in bad] + [("internal", _PUBLIC[1], True)]
    calls += [(f"sym{i}", module) for i, module in enumerate(_PUBLIC)] * 2
    assert sampler.compute_clean_fan_in({"self": calls}, frozenset()) == {"self": 34}
    first = _row(fully_qualified_decl_name="alpha", expected_type_digest="a" * 64)
    second = _row(fully_qualified_decl_name="beta", expected_type_digest="b" * 64)
    fan = {"alpha": 2, "beta": 3}
    assert sampler.sort_fork_clients([first, second], fan) == [second, first]
    fan["alpha"] = 3
    first["expected_type_digest"] = "c" * 64
    assert sampler.sort_fork_clients([first, second], fan) == [second, first]
    first["expected_type_digest"] = second["expected_type_digest"]
    for order in ([first, second], [second, first]):
        assert sampler.sort_fork_clients(order, fan) == [first, second]
        for tier, pay in (("H", [14, 10]), ("L", [7, 5])):
            assert sampler.sort_fork_clients(order, fan, fork_tier=tier) == list(zip([first, second], pay))
    for k, expected in [((3, 0, 0), "HD_HARDER"), ((2, 0, 4), "HD_EASIER"),
                        ((2, 1, 1), "HD_TIED")]:
        assert sampler.classify_kappa_regime(k, (2, 1, 1)) == expected


def test_group3_master_seed_and_golden_1_2(monkeypatch):
    assert sampler.derive_master_seed(*_SEED_ARGS) == _RefPRNG.master_seed(*_SEED_ARGS) == _SEED
    tag = "guard_menu:S1:prim:01:0:H"
    rng, ref = sampler.M3PRNG(_SEED), _RefPRNG(_SEED)
    for i, expected in enumerate([7145085369626772221, 9057904822870911294, 17178196858463906028]):
        assert rng.u64(tag, i) == ref.word(tag, i) == expected
    choices = [f"choice_{i}" for i in range(1, 5)]
    assert rng.shuffle(tag, choices) == ref.shuffle(tag, choices) == [
        "choice_4", "choice_3", "choice_1", "choice_2"]
    assert rng.counter(tag) == ref.counters[tag] == 3
    with monkeypatch.context() as patch:
        def forbidden(*args):
            pytest.fail("Singleton drew a word")
        patch.setattr(rng, "_word", forbidden)
        patch.setattr(ref, "word", forbidden)
        assert rng.unbiased_randbelow(tag, 1) == ref.below(tag, 1) == 0
    assert rng.counter(tag) == ref.counters[tag] == 3
    rejection = "golden_rej_test:2"
    assert rng.u64(rejection, 0) == ref.word(rejection, 0) == 14603743010191789521
    assert rng.u64(rejection, 1) == ref.word(rejection, 1) == 9183947943358662141
    m = 9223372036854775809
    assert rng.unbiased_randbelow(rejection, m) == ref.below(rejection, m) == 9183947943358662141
    assert rng.counter(rejection) == ref.counters[rejection] == 2
    for bound in (0, -1, True, 2**64 + 1):
        with pytest.raises(ValueError):
            rng.unbiased_randbelow(tag, bound)


def test_group3_strict_seed_inputs():
    btc = (*_SEED_ARGS[:2], "btc-mainnet", "f" * 64)
    assert sampler.derive_master_seed(*btc) == _RefPRNG.master_seed(*btc)
    for index, value in [(0, "a" * 63), (1, "A" * 64), (2, "other"), (3, "0x" + "a" * 126),
                         (3, "0" * 127), (3, "B" * 128), (3, "0" * 128 + "\n")]:
        args = list(_SEED_ARGS)
        args[index] = value
        with pytest.raises(ValueError):
            sampler.derive_master_seed(*args)


def _cfg(key, module, s="S1", *, focal=None, kappa="HD_TIED", regime="primary"):
    return _row(stratum_id=s, regime_tag=regime, focal_key=focal or key, config_key=key,
                kappa_regime=kappa, footprint=(_PUBLIC[module],))


def _quota(n, h=0, e=0):
    return dict(primary=n, min_harder=h, min_easier=e)


def _conflicts(a, b):
    return not set(a["footprint"]).isdisjoint(b["footprint"])


def _check_feasible(oracle, active, disqualified, pending, expected):
    assert oracle(active, disqualified, pending) is expected
    assert sampler.global_feasible(
        {}, {}, active, disqualified, pending, oracle.domains, _conflicts,
        strata_quotas=oracle.quotas) is expected


def _golden_3_domains():
    choices = [_cfg("cfg_B_1", 1, focal="focal_B")]
    choices += [_cfg(f"cfg_A_{i}", 0, focal="focal_A") for i in (3, 1, 2)]
    slots = ["S1:prim:01", "S1:prim:02"]
    return slots, {s: choices for s in slots}


def test_group3_golden_3_multiplicity_free():
    slots, domains = _golden_3_domains()
    oracle = _RefGlobalFeasible(domains, {"S1": _quota(2)})
    stream = "joint_draw:S1"
    rng, ref = sampler.M3PRNG(_SEED), _RefPRNG(_SEED)
    active = {}
    expected = [("focal_B", "cfg_B_1"), ("focal_A", "cfg_A_3")]
    for i, slot in enumerate(slots):
        assert rng.u64(stream, i) == ref.word(stream, i) == [8109294864410908049, 5849430810550452704][i]
        reference = ref.draw(stream, slot, active, [], slots[i:], oracle)
        picked = sampler.two_stage_draw_slot(
            rng, stream, slot, {}, {}, active, [], slots[i:], domains, _conflicts,
            strata_quotas=oracle.quotas)
        assert active[slot] == picked == reference
        assert (picked["focal_key"], picked["config_key"]) == expected[i]
        assert rng.counter(stream) == ref.counters[stream] == i + 1


@pytest.mark.parametrize("order,slot_index,stream,reserve", [
    ((1, 0), 1, "joint_draw:S1", False),
    ((0, 1), 0, "reserve_draw:S1", False),
    ((0, 1), 0, "joint_draw:S1", True),
    ((0, 1), 0, "reserve_draw:S2", True),
    ((0, 1), 1, "joint_draw:S1", False),
    ((0, 1, 1), 0, "joint_draw:S1", False),
])
def test_group3_golden_3_rejects_wrong_traversal_or_phase_before_draw(
    order, slot_index, stream, reserve, monkeypatch,
):
    slots, domains = _golden_3_domains()
    pending = [slots[i] for i in order]
    disqualified = [_cfg("failed", 2)] if reserve else []
    rng, active = sampler.M3PRNG(_SEED), {}
    monkeypatch.setattr(rng, "unbiased_randbelow", lambda *_: pytest.fail("Unexpected draw"))
    with pytest.raises(ValueError, match="slot|stream"):
        sampler.two_stage_draw_slot(
            rng, stream, slots[slot_index], {}, {}, active, disqualified, pending,
            domains, _conflicts, strata_quotas={"S1": _quota(2)})
    assert active == {} and rng.counter(stream) == 0


def test_group3_golden_4_witness_pool():
    reference = _RefWitnessEncoder.pool()
    pool = grammar.build_witness_pool(["Nat"] * 5)
    actual = [(grammar.canonical_tuple_sha256(w), tuple(ast[1] for _, ast in w)) for w in pool]
    assert len(actual) == 256 and actual == reference
    assert actual[0] == ("002a4f87c98434b534c842a6db80a4002645522c37e9a1c91d9e46f14f18a742",
                         (2, 3, 0, 1, 2))
    assert actual[-1] == ("3ee457d44edbb36a602d119ab0566ab35aaf680aabe45e2f5c674d46ef79e065",
                          (1, 1, 2, 1, 1))
    for result in (actual, reference):
        raw = json.dumps([d for d, _ in result], separators=(",", ":")).encode()
        assert sha256(raw).hexdigest() == "e625f133babe0e7debc52173042b2bb26b6c84a28a8ad062d798d28cab466577"


def test_group3_typed_witness_syntax_and_depth():
    tag = grammar.canonical_type_tag
    assert tag(("Fn", "Nat", "Nat")) == "Fn(Nat,Nat)"
    assert tag(("List", ("Fn", "Nat", "Int"))) == "List(Fn(Nat,Int))"
    assert tag(("Expr", "0" * 64)) == "Expr(" + "0" * 64 + ")"
    for invalid in ("Fn(Int)", "Fn(Nat,Nat,Bool)", "List( Nat)", "Expr(A)", "Expr(" + "F"*64 + ")"):
        with pytest.raises(ValueError):
            tag(invalid)
    for builtin in ("Nat", "Int", "Rat", "Real", "Bool", "Set(Int)", "Finset(Nat)",
                    "List(Nat)", "Fn(Nat,Nat)"):
        for alias in (["ctor0", "Nat.zero"], ["tc_const", "zero"], ["ctor1", "Nat.succ", ["nat", 0]]):
            with pytest.raises(ValueError):
                grammar.validate_witness_ast(builtin, alias)
    for typ, ast in (("Nat", ["nat", True]), ("Bool", ["bool", 1]), ("Rat", ["rat", 1, 2]),
                     ("Int", ["int", 3]), ("Real", ["real", 2.0]), ("Fn(Int,Nat)", ["id"]),
                     ("Set(Nat)", ["set", [["nat", 1], ["nat", 1]]]),
                     ("List(Int)", ["list", [["nat", 0]]])):
        with pytest.raises(ValueError):
            grammar.m14_witness_expr_sha256(typ, ast)
    for typ, size in [("Nat", 4), ("Int", 5), ("Rat", 5), ("Real", 5), ("Bool", 2)]:
        atoms = grammar.build_atom_pool(typ)
        assert len(atoms) == size
        assert all(grammar.gdepth(a) == 0 for a in atoms)
        assert atoms == sorted(atoms, key=lambda a: grammar.m14_witness_expr_sha256(typ, a))
    first = grammar.build_atom_pool("Nat")[:2]
    with pytest.raises(ValueError):
        grammar.validate_witness_ast("Set(Nat)", ["set", first[::-1]])
    with pytest.raises(ValueError):
        grammar.validate_witness_ast("Fn(Bool,Nat)", ["const_fn", first[1]])
    for typ in ("List", "Set", "Finset"):
        pool = grammar.build_atom_pool((typ, "Nat"))
        assert pool[0] == ["empty_" + typ.lower()]
        assert sorted(pool[1:], key=lambda a: len(a[1])) == [[typ.lower(), first[:i]] for i in (1, 2)]
    assert grammar.build_atom_pool("Fn(Nat,Nat)") == [["id"], ["const_fn", first[0]]]
    assert grammar.build_atom_pool("List(Fn(Nat,Int))") == [["empty_list"]]
    pool = grammar.build_witness_pool(["List(Int)", "Fn(Nat,Nat)"])
    keys = [(sum(grammar.gdepth(a) for _, a in w), grammar.canonical_tuple_sha256(w)) for w in pool]
    assert [d for d, _ in keys] == [0, 1, 1, 1, 2, 2]
    assert keys == sorted(keys)


def test_group3_generic_kernel_aliases_before_cap_and_joint_carriers():
    typ = grammar.canonical_type_tag(("Expr", "a" * 64))
    zero = ["tc_const", "zero"]
    alias = ["ctor0", "Synthetic.zero"]
    unary = ["ctor1", "Synthetic.wrap", ["nat", 1]]
    digest = lambda a: grammar.m14_witness_expr_sha256(typ, a)
    atoms = {typ: [unary, alias, zero]}
    def same_value(tag, a, b):
        assert tag == typ
        return a == b or (a in (alias, zero) and b in (alias, zero))
    pool = grammar.build_atom_pool(typ, generic_atoms=atoms, is_def_eq=same_value)
    assert pool == [min([zero, alias], key=digest), unary]
    with pytest.raises(ValueError):
        grammar.build_atom_pool(typ, generic_atoms=atoms, is_def_eq=lambda *_: None)
    assert grammar.build_atom_pool(("Set", typ), generic_atoms=atoms, is_def_eq=same_value) == [
        ["empty_set"], ["set", [pool[0]]]]
    atoms[typ] += [["ctor0", f"Synthetic.atom{i}"] for i in range(20)]
    capped = grammar.build_atom_pool(typ, generic_atoms=atoms, is_def_eq=same_value)
    assert capped == sorted([pool[0], *atoms[typ][3:]], key=digest)[:16]
    assert grammar.select_joint_polymorphic_carriers(
        2, lambda ts: ts in {("Nat", "Int"), ("Int", "Nat")}) == ("Nat", "Int")
    assert grammar.select_joint_polymorphic_carriers(2, lambda ts: False) is None


def test_group3_generic_equality_uses_the_coordinate_type():
    tags = [grammar.canonical_type_tag(("Expr", letter * 64)) for letter in "ab"]
    atoms = [["tc_const", "zero"], ["tc_const", "one"]]

    def same_value(tag, atom, prev):
        assert {atom[1], prev[1]} == {"zero", "one"}
        return tag == tags[0]

    pool = grammar.build_witness_pool(
        tags, generic_atoms=dict.fromkeys(tags, atoms), is_def_eq=same_value)
    assert len(pool) == 2
    assert pool[0][0] == pool[1][0]
    assert {w[1][1][1] for w in pool} == {"zero", "one"}


@pytest.mark.parametrize("indeterminate", ["UNKNOWN", 1, None])
def test_group3_certification_callbacks_require_booleans(indeterminate):
    witnesses = grammar.build_witness_pool(["Nat", "Bool"])
    x_pub, positives = witnesses[0], witnesses[1:]
    edges = (positives, positives[:1], positives[1:2])

    def unknown(*args):
        return indeterminate

    with pytest.raises(TypeError):
        grammar.select_joint_polymorphic_carriers(2, unknown)
    with pytest.raises(TypeError):
        grammar.select_negative_witness(witnesses, unknown)
    with pytest.raises(TypeError):
        grammar.select_primary_positive_triple(*edges, unknown)
    with pytest.raises(TypeError):
        grammar.select_sequential_positive_5tuple(*edges, x_pub, unknown)
    with pytest.raises(TypeError):
        grammar.select_sequential_positive_5tuple(
            *edges, x_pub, lambda a, b: True if b == x_pub else indeterminate)


def test_group3_joint_completion_third_distinct_certified_positive_and_reservation():
    a, b, c, d, e, f, x_pub = grammar.build_witness_pool(["Nat", "Bool"])[:7]
    def distinct(x, y):
        return x != y and not (x in (e, x_pub) and y in (e, x_pub))
    assert grammar.select_negative_witness([c, b, a], lambda w: w != a) == b
    assert grammar.select_primary_positive_triple([c, b, a], [a, b], [a], distinct) == (b, a, c)
    # P2-05 permits w_3 = c, the third distinct certified positive, even though c belongs to E_1.
    assert grammar.select_primary_positive_triple(
        [d, b, a, c], [c, a], [b], distinct) == (a, b, c)
    assert grammar.select_primary_positive_triple([a, b, c], [a], [a], distinct) is None
    positives = [f, e, d, c, b, a]
    five = grammar.select_sequential_positive_5tuple(positives, [a, b], [a], x_pub, distinct)
    assert five == (b, a, c, d, f)
    runtime, audit = five[:3], five[3:]
    assert all(distinct(u, v) for u in audit for v in (*runtime, x_pub))
    assert distinct(*audit)
    assert grammar.select_sequential_positive_5tuple(
        positives[1:], [a, b], [a], x_pub, distinct) is None


def test_group3_compound_guard_disclosure_and_residual_ambiguity():
    choices = ["( a  < b ∧ (P x) )", "Q", "R ∧ S", "a < b", "R", "T", "U", "V"]
    assert grammar.decompose_conjunctive_atoms("((P ∧ Q) ∧ R [u ∧ v])") == ("P", "Q", "R [u ∧ v]")
    assert grammar.compute_menu_signatures(["P ∧ P", "P"])[0] == (2, (2, 2))
    assert grammar.compute_menu_signatures(choices)[0] == (2, (1, 2))
    roles = dict(eligible_match_indices=(2, 3, 4, 5, 6), trap_indices=(1, 7))
    surface = grammar.diagnose_surface_guard_menu_nonqualifying(0, 1, choices, **roles)
    assert surface["qualifying"] is False and surface["matching_indices"] == [2]
    malformed = grammar.diagnose_surface_guard_menu_nonqualifying(0, 1, [*choices[:7], "(P"], **roles)
    assert malformed["qualifying"] is False and malformed["reason"] == "EXC_MENU_LEAKAGE"
    # Synthetic independent atom identities. The Lean suite checks elaboration.
    a, p, q, r, s, t, u, v, w = (sha256(c.encode()).hexdigest() for c in "apqrstuvw")
    atoms = [(a, p), (q,), (r, s), (a,), (r,), (t,), (u,), (v,)]
    ok, reason, details = grammar.audit_guard_menu_anti_disclosure(0, 1, atoms, **roles)
    assert ok and reason == "OK" and details["matching_indices"] == [2]
    for i, change in ((2, (r,)), (1, (a,)), (1, (r, s)), (4, (w,)), (7, ("(P",))):
        leaking = atoms.copy()
        leaking[i] = change
        assert grammar.audit_guard_menu_anti_disclosure(0, 1, leaking, **roles)[:2] == (
            False, "EXC_MENU_LEAKAGE")
    yes, no = "SURVIVES_XPUB", "REFUTED_AT_XPUB"
    for count in range(1, 9):
        assert grammar.compute_residual_menu_ambiguity([yes] * count + [no] * (8-count)) == count
    for statuses in ([no] * 8, [no] * 6 + [yes, "UNDECIDED"], [yes] * 7):
        with pytest.raises(ValueError, match="EXC_GUARD_MENU_INCOMPLETE"):
            grammar.compute_residual_menu_ambiguity(statuses)


def test_group3_cross_stratum_completion_and_simultaneous_reserve():
    s1, s2 = "S1:prim:01", "S2:prim:01"
    quotas = {"S1": _quota(1), "S2": _quota(1)}
    x1, y, x2 = _cfg("x1", 0), _cfg("y", 1), _cfg("x2", 0, "S2")
    domains = {s1: [x1, y], s2: [x2]}
    oracle = _RefGlobalFeasible(domains, quotas)
    _check_feasible(oracle, {}, [], [s1, s2], True)
    _check_feasible(oracle, {s1: x1}, [], [s2], False)
    _check_feasible(oracle, {s1: y}, [], [s2], True)
    _check_feasible(_RefGlobalFeasible({s1: [x1], s2: [x2]}, quotas), {}, [], [s1, s2], False)
    active, rng = {}, sampler.M3PRNG(_SEED)
    assert sampler.two_stage_draw_slot(
        rng, "joint_draw:S1", s1, {}, {}, active, [], [s1, s2],
        domains, _conflicts, strata_quotas=quotas) == y
    assert rng.counter("joint_draw:S1") == 0

    old1, old2 = _cfg("old1", 2), _cfg("old2", 3, "S2")
    domains[s1].append(_cfg("bridge_to_old2", 3))
    domains[s2].append(_cfg("bridge_to_old1", 2, "S2"))
    failures = {s2: "RES_MENU_RECHECK_FAIL", s1: "RES_BUILD_ENV_FAIL"}
    meta = {s1: dict(gen=1, time_block=4, h_execution_slot=1, action_id="action_0"),
            s2: dict(gen=0, time_block=2, h_execution_slot=2, action_id="action_1")}
    before = {s: dict(m) for s, m in meta.items()}
    active, banned = {s2: old2, s1: old1}, []
    log = sampler.replace_disqualified_slots(
        rng, {}, {}, active, banned, failures, domains, _conflicts, meta, strata_quotas=quotas)
    assert [entry["slot_id"] for entry in log] == [s1, s2]
    assert banned == [old1, old2] and active == {s1: y, s2: x2}
    assert meta == {s: dict(m, gen=m["gen"] + 1) for s, m in before.items()}
    _check_feasible(oracle, active, banned, [], True)


def test_group3_permanent_exclusions_do_not_satisfy_active_floors():
    kinds = ["HD_HARDER"] * 6 + ["HD_EASIER"] * 7 + ["HD_TIED"] * 11
    active = {f"S1:prim:{i+1:02}": _cfg(str(i), i, kappa=k) for i, k in enumerate(kinds)}
    failed = "S1:prim:01"
    original = active[failed]
    survivors = {s: cfg for s, cfg in active.items() if s != failed}
    quotas = {"S1": _quota(24, 6, 6)}
    wrong = _cfg("tied", 24)
    blocked = _cfg("blocked", 0, kappa="HD_HARDER")
    valid = _cfg("harder", 25, kappa="HD_HARDER")
    domains = {failed: [wrong, blocked]}
    oracle = _RefGlobalFeasible(domains, quotas)
    _check_feasible(oracle, active, [], [], True)
    _check_feasible(oracle, survivors, [original], [failed], False)
    failures = {failed: "RES_CLOCK_SYMMETRY_FAIL"}
    with pytest.raises(sampler.ExclusionError, match="EXC_RESERVE_EXHAUSTED"):
        sampler.replace_disqualified_slots(
            sampler.M3PRNG(_SEED), {}, {}, dict(active), [], failures, domains, _conflicts,
            {failed: {"gen": 0}}, strata_quotas=quotas)
    domains[failed].append(valid)
    _check_feasible(oracle, survivors, [original], [failed], True)
    banned, meta = [], {failed: {"gen": 0}}
    sampler.replace_disqualified_slots(
        sampler.M3PRNG(_SEED), {}, {}, active, banned, failures, domains, _conflicts,
        meta, strata_quotas=quotas)
    assert active[failed] == valid and banned == [original]
    assert sum(w["kappa_regime"] == "HD_HARDER" for w in active.values()) == 6
    _check_feasible(oracle, active, banned, [], True)


def test_group3_solver_against_exhaustive_oracle_with_cross_stratum_floors():
    slots = ["S1:prim:01", "S1:prim:02", "S2:prim:01", "S2:prim:02"]
    quotas = {s: _quota(2, 1, 1) for s in ("S1", "S2")}
    for offsets in product(range(3), repeat=4):
        domains = {
            slot: [_cfg(f"{i}H", i, slot[:2], kappa="HD_HARDER"),
                   _cfg(f"{i}E", (i + offset) % 4, slot[:2], kappa="HD_EASIER")]
            for i, (slot, offset) in enumerate(zip(slots, offsets))
        }
        oracle = _RefGlobalFeasible(domains, quotas)
        _check_feasible(oracle, {}, [], slots, oracle({}, [], slots))


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_group3_distinct_option_and_floor_capacity(n):
    slots = [f"S1:prim:{i+1:02}" for i in range(n + 1)]
    choices = [_cfg(str(i), i, kappa="HD_HARDER" if i % 2 else "HD_EASIER") for i in range(n)]
    checks = 0

    def conflicts(left, right):
        nonlocal checks
        checks += 1
        return _conflicts(left, right)

    def feasible(pending, harder, easier):
        return sampler.global_feasible(
            {}, {}, {}, (), pending, {s: choices for s in pending}, conflicts,
            strata_quotas={"S1": _quota(len(pending), harder, easier)})

    assert not feasible(slots, 1, 1)
    assert not feasible(slots[:-1], n // 2 + 1, 1)
    assert not feasible(slots[:-1], 1, n - n // 2 + 1)
    assert checks < 100
    assert feasible(slots[:-1], n // 2, n - n // 2)
    # A custom predicate can allow a configuration to be reused.
    assert sampler.global_feasible(
        {}, {}, {}, (), slots, {s: choices for s in slots}, lambda left, right: False,
        strata_quotas={"S1": _quota(n + 1, n, 1)})


def test_group3_memoized_residual_domains_include_unfilled_floors():
    slots = ["S1:prim:01", "S1:prim:02", "S1:prim:03"]
    # Both initial choices leave identical domains. Only the second covers
    # the harder floor without using the module needed by the easier option.
    rest = [_cfg("hard", 1, kappa="HD_HARDER"), _cfg("easy", 1, kappa="HD_EASIER"),
            _cfg("other", 2)]
    domains = {slots[0]: [_cfg("tie", 0), _cfg("first", 0, kappa="HD_HARDER")],
               slots[1]: rest, slots[2]: rest}
    _check_feasible(_RefGlobalFeasible(domains, {"S1": _quota(3, 1, 1)}), {}, [], slots, True)


def test_group3_memoized_symmetric_failure_with_distinct_options():
    slots = [f"S1:prim:{i+1:02}" for i in range(8)]
    # The options are distinct, but two consume the same module.
    choices = [_cfg(str(i), max(1, i)) for i in range(8)]
    checks = 0

    def conflicts(left, right):
        nonlocal checks
        checks += 1
        return _conflicts(left, right)

    assert not sampler.global_feasible(
        {}, {}, {}, (), slots, {s: choices for s in slots}, conflicts,
        strata_quotas={"S1": _quota(8)})
    assert checks < 10000


def _focal(name, idx, stratum="S1", skeleton=None):
    return _row(focal_key=name, fully_qualified_decl_name=name, M_src=_PUBLIC[idx],
                norm_stmt_sha256=sha256(name.encode()).hexdigest(),
                proof_skeleton_sha256=skeleton, stratum_id=stratum)


def test_group3_common_descendant_both_roles_and_sentinel_exclusion():
    a, b, u = _focal("a", 0), _focal("b", 1), _focal("u", 2)
    anc = sampler.compute_ancestors({"u": ["a", "b"], "past": ["u"]})
    assert anc["past"] == {"u", "a", "b"} and not anc["a"] and not anc["b"]
    case1 = sampler.build_focal_conflict_graph([a, b], anc)
    assert set(case1) == {"a", "b"} and case1["a"] != case1["b"]
    case2 = sampler.build_focal_conflict_graph([u, b, a], anc)
    assert case2["u"] == case2["a"] == case2["b"]
    crossed = sampler.build_focal_conflict_graph([a, b, dict(u, stratum_id="S2")], anc)
    assert set(crossed.values()) == {"EXC_CROSS_STRATUM_COMPONENT"}
    assert sampler.sentinel_exclusion(a, [u], anc, frozenset()) == "EXC_EXCLUSION_BRIDGE"
    assert sampler.sentinel_exclusion(u, [a], anc, frozenset()) is None
    assert sampler.sentinel_exclusion(a, [], anc, frozenset(_PUBLIC)) == "EXC_M1_M2B_EXCLUDED"
    skeleton = sampler.compute_proof_skeleton_sha256(["Eq.refl", "a", "Or.inr", "a", "id"])
    assert skeleton == sha256(b'["a","a"]').hexdigest()
    assert sampler.compute_proof_skeleton_sha256(["a", "And.intro"]) is None
    for field in ("M_src", "norm_stmt_sha256", "proof_skeleton_sha256"):
        left = dict(a, proof_skeleton_sha256=skeleton)
        right = dict(b, **{field: left[field]})
        merged = sampler.build_focal_conflict_graph([left, right], anc)
        assert merged["a"] == merged["b"]


def test_group3_dynamic_cross_role_footprint_component_and_ancestry():
    anc = sampler.compute_ancestors({"clean": ["middle"], "middle": ["a"]})
    components = {"a": "K1", "b": "K2", "c": "K1"}
    first = _row(footprint={_PUBLIC[0]}, focal_units=["a"], decls={"a"})
    other = _row(footprint={_PUBLIC[1]}, focal_units=["b"], decls={"b"})
    assert not sampler.configs_conflict(first, other, components, anc)
    for collision in (dict(footprint={_PUBLIC[1], _PUBLIC[0]}), dict(decls={"b", "clean"}),
                      dict(decls={"a", "b"}), dict(focal_units=["b", "c"])):
        second = dict(other, **collision)
        assert sampler.configs_conflict(first, second, components, anc)
        assert sampler.configs_conflict(second, first, components, anc)


def test_group3_subtype_maps_and_all_240_slots():
    maps = [(tuple(a.values()), tuple(b.values())) for a, b in sampler.joint_subtype_maps()]
    assert len(maps) == 70 * 420 and maps == sorted(set(maps))
    m3, m4 = next(sampler.joint_subtype_maps())
    slots = sampler.canonical_slot_order()
    assert len(set(slots)) == 240
    assert slots[:7] == ("S1:seq:1a", "S1:seq:1b", "S1:seq:2_1", "S1:seq:2_2",
                         "S1:seq:3", "S1:seq:4", "S1:prim:01")
    assert slots[-1] == "S8:prim:24"
    # Reuse a public module label for multiple synthetic roles, keeping
    # independently tagged module copies disjoint in this quota-only case.
    domains = {}
    for i, slot in enumerate(slots):
        s, unit, index = slot.split(":")
        if unit == "seq":
            regime = {"3": m3[s], "4": m4[s]}.get(index, index.split("_")[0])
            kind = None
        else:
            regime = "primary"
            kind = "HD_HARDER" if int(index) <= 6 else "HD_EASIER" if int(index) <= 12 else "HD_TIED"
        config = _cfg(slot, i % 34, s, regime=regime, kappa=kind)
        config["footprint"] = ((config["footprint"][0], i),)
        domains[slot] = [config]
    assert sampler.global_feasible(m3, m4, {}, [], slots, domains, _conflicts)
    assert not sampler.global_feasible(m3, m4, {}, [], slots[1:], domains, _conflicts)
    domains["S1:seq:3"][0]["regime_tag"] = "3b"
    assert not sampler.global_feasible(m3, m4, {}, [], slots, domains, _conflicts)


def test_group3_all_slot_bound_streams_replay():
    rng, ref = sampler.M3PRNG(_SEED), _RefPRNG(_SEED)
    m3, m4 = next(sampler.joint_subtype_maps())
    strata = [f"S{i}" for i in range(1, 9)]
    for s in strata:
        ids = sampler.primary_action_ids(rng, s)
        labels = ref.shuffle(f"primary_action_ids:{s}", ["H0"] * 12 + ["L0"] * 12)
        for i, label in enumerate(labels, 1):
            mapping = ids[f"{s}:prim:{i:02}"]
            assert mapping[label[0]] == "action_0"
            assert sorted(mapping.values()) == ["action_0", "action_1"]

    def reference_blocks(tag, suffixes, stride):
        shuffled = [ref.shuffle(tag, [f"{s}:{k}" for k in suffixes]) for s in strata]
        return [ref.shuffle(tag, sorted(slot for group in shuffled for slot in group[i:i+stride]))
                for i in range(0, len(suffixes), stride)]

    schedule = sampler.primary_schedule(rng)
    blocks = reference_blocks("primary_schedule", [f"prim:{i:02}" for i in range(1, 25)], 2)
    for i, row in enumerate(schedule):
        assert row["slot_id"] == blocks[i//16][i%16]
        assert row["family_exec_index"] == i+1 and row["time_block"] == i//16 + 1
        assert row["h_execution_slot"] == 1 + ref.below("primary_schedule", 2)
        assert {row["h_exec_index"], row["l_exec_index"]} == {2*i + 1, 2*i + 2}
    assert len(schedule) == 192 and rng.counter("primary_schedule") == 556
    assert schedule[1]["slot_id"] == "S8:prim:07"
    encoded = json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert sha256(encoded).hexdigest() == (
        "5713feb2ec72344585e8cc7ae73f72b9ccb9b9af2af7bd5cddea38edcd76ceb8")
    seq = sampler.seq_schedule(rng, m3, m4)
    blocks = reference_blocks("seq_schedule", [f"seq:{k}" for k in ("1a", "1b", "2_1", "2_2", "3", "4")], 1)
    assert len(seq) == 48
    for i, row in enumerate(seq):
        assert row["slot_id"] == blocks[i//8][i%8]
        assert row["time_block"] == i//8 + 1
        arms = ["G_11_demand_blind", "G_11_formal", "Static_Gross_Greedy"]
        if row["regime_tag"] == "4a":
            arms.insert(2, "Recomputing_Marginal_Greedy")
        if row["regime_tag"] == "4c":
            arms = []
        assert row["arm_order"] == ref.shuffle("seq_schedule", arms)
    assert Counter(len(r["arm_order"]) for r in seq) == {3: 42, 4: 4, 0: 2}
    encoded = json.dumps(seq, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert sha256(encoded).hexdigest() == (
        "cc5d84b99b0324cb0e80def77cd41ac23cc293b4feb70619fb7621452a84d2de")
    for gen in (0, 1):
        slot = "S3:prim:15"
        tag = f"{slot}:{gen}:L"
        pos = ref.below(f"client_pub_order:{tag}", 2)
        assert sampler.client_pub_order(rng, slot, gen, "L") == {
            "c_1": f"pub_slot_{pos}", "c_2": f"pub_slot_{1-pos}"}
        assert sampler.guard_menu(rng, slot, gen, "L") == ref.shuffle(
            f"guard_menu:{tag}", [f"choice_{i}" for i in range(1, 9)])
        for step in (1, 2):
            assert sampler.seq_tie(rng, "S2:seq:2_1", gen, step) == ref.shuffle(
                f"seq_tie:S2:seq:2_1:{gen}:step_{step}", ["action_0", "action_1", "action_2"])


def _frame_record(label):
    digest = "a" * 64
    focals = [["S1", _PUBLIC[i], f"{label}{i}", 0, digest, "b"*64] for i in range(2)]
    clients = [[[_PUBLIC[i], f"client{i}", digest, 10-i] for i in (j, j+1)] for j in (2, 4)]
    row = _row(config_key=["primary", "primary", focals, clients, None, [digest]*2],
               fan_in=[7, 5], kappa_regime="HD_HARDER", norm_stmt_sha256=[digest]*2,
               proof_skeleton_sha256=[None, None], regime_eligibility={"primary": True},
               residual_menu_ambiguity_after_pub_cex=[2, 3])
    return dict(sorted(row.items()))


def _decode_frame(*records):
    return sampler.validate_candidate_frame({"records": list(records)}, allow_synthetic_gate_a=True)


@pytest.mark.parametrize("field", [
    "stratum", "norm_stmt_sha256", "proof_skeleton_sha256", "kappa_regime",
])
def test_group3_original_facts_and_complexity_survive_deletion_changes(field):
    original = _frame_record("a")
    original["norm_stmt_sha256"][1] = "e" * 64
    other = deepcopy(original)
    for focal in other["config_key"][2]:
        focal[3] = 1
    other["config_key"][2][0][4] = other["config_key"][5][0] = "d" * 64
    other["config_key"][2][0][5] = "f" * 64
    other["residual_menu_ambiguity_after_pub_cex"][0] = 7
    assert len(_decode_frame(original, other)) == 2
    if field == "stratum":
        for focal in other["config_key"][2]:
            focal[0] = "S2"
            focal[2] += "_different_decl"
    elif field == "kappa_regime":
        other[field] = "HD_EASIER"
    else:
        other[field][0] = "d" * 64
    with pytest.raises(ValueError, match="Inconsistent"):
        _decode_frame(original, other)
    if field == "kappa_regime":
        other["config_key"][3][0][0][1] = "otherClient"
        assert len(_decode_frame(original, other)) == 2


def test_group3_direct_client_union_across_frame():
    first = dict(_frame_record("a"), fan_in=[3, 2])
    second = deepcopy(first)
    second["config_key"][2][1][3] = 1
    assert len(_decode_frame(first, second)) == 2
    with pytest.raises(ValueError, match="direct client"):
        _decode_frame(dict(first, fan_in=[2, 0]))
    second["config_key"][3][1][1][1] = "otherClient"
    with pytest.raises(ValueError, match="direct client"):
        _decode_frame(first, second)
    first["fan_in"] = second["fan_in"] = [4, 3]
    assert len(_decode_frame(first, second)) == 2


def _sequential_frame_record(regime):
    row = _frame_record("a")
    _, _, focals, clients, _, guards = row["config_key"]
    focals.append(["S1", _PUBLIC[6], "a2", 0, "a" * 64, "b" * 64])
    clients.append([[_PUBLIC[i], f"client{i}", "a" * 64, 10 - i] for i in (7, 8)])
    guards.append("a" * 64)
    row["config_key"][:2] = ["sequential", regime]
    row.update(fan_in=[4, 2, 2], kappa_regime=None, regime_eligibility={regime: True},
               norm_stmt_sha256=["a" * 64, "b" * 64, "c" * 64],
               proof_skeleton_sha256=[None] * 3, residual_menu_ambiguity_after_pub_cex=[2, 3, 4])
    return row


@pytest.mark.parametrize("index", [0, 1, 2])
def test_group3_conjunctive_direct_client_bounds(index):
    row = _sequential_frame_record("2")
    assert len(_decode_frame(row)) == 1
    row["fan_in"][index] -= 1
    with pytest.raises(ValueError, match="direct client"):
        _decode_frame(row)


@pytest.mark.parametrize("fan_in", [0, 1])
def test_group3_clean_only_upstream_direct_client_bound(fan_in):
    row = _sequential_frame_record("3a")
    row["config_key"][4] = [
        [_PUBLIC[9], "clean_up", "d" * 64, fan_in],
        [_PUBLIC[10], "clean_down", "e" * 64, 0],
    ]
    if fan_in == 0:
        with pytest.raises(ValueError, match="fan_in below distinct direct client count"):
            _decode_frame(row)
    else:
        assert len(_decode_frame(row)) == 1


def test_group3_synthetic_boundary_and_malformed_frames():
    a, b = _frame_record("a"), _frame_record("b")
    frame = {"records": [a, b]}
    raw = json.dumps(frame, separators=(",", ":"), sort_keys=True).encode()
    for encoded in (frame, raw, raw.decode()):
        with pytest.raises(ValueError, match="fixture_origin"):
            sampler.validate_candidate_frame(encoded)
        decoded = sampler.validate_candidate_frame(encoded, allow_synthetic_gate_a=True)
        assert [r["fixture_origin"] for r in decoded] == [fixture_origin] * 2
        assert set(decoded[0]["footprint"]) == set(_PUBLIC[:6])
    malformed = [raw + b"\n", raw.replace(b'"fan_in"', b'"fan_in":[], "fan_in"'),
                 raw.replace(b"[7,5]", b"[NaN,5]"), {"records": [b, a]}, {"records": [a, a]},
                 {"records": [dict(reversed(a.items()))]}, {"records": []}]
    for change in [dict(fan_in=[float("inf"), 2]), dict(fan_in=[5, 5]),
                   dict(kappa_regime="UNKNOWN"), dict(residual_menu_ambiguity_after_pub_cex=[0, 1]),
                   dict(norm_stmt_sha256=["A"*64, "b"*64]), dict(private_witness=[1, 2]),
                   dict(regime_eligibility={"primary": 1}), dict(config_key=["x"])]:
        malformed.append({"records": [dict(a, **change)]})
    unsorted = _frame_record("z")
    unsorted["config_key"][3][0].reverse()
    malformed.append({"records": [unsorted]})
    for bad in malformed:
        with pytest.raises(ValueError):
            sampler.validate_candidate_frame(bad, allow_synthetic_gate_a=True)


def test_group3_cannot_reverse_roles_by_inflating_one_client_count():
    original, clone = _frame_record("a"), _frame_record("a")
    pair = clone["config_key"][3][0]
    pair.reverse()
    assert pair[0][1] == "client3" and pair[0][3] == 7 and pair[1][3] == 8
    pair[0][3] = 9
    with pytest.raises(ValueError, match="fan_in"):
        sampler.validate_candidate_frame({"records": [original, clone]}, allow_synthetic_gate_a=True)
    pair[0][3] = 7
    with pytest.raises(ValueError, match="Duplicate focal"):
        sampler.validate_candidate_frame({"records": [original, clone]}, allow_synthetic_gate_a=True)


@pytest.mark.parametrize("field,other", [(0, _PUBLIC[10]), (2, "c" * 64), (3, 6)])
def test_group3_client_identity_must_agree_even_for_different_focals(field, other):
    first, second = _frame_record("a"), _frame_record("b")
    second["config_key"][3][0][1][field] = other
    with pytest.raises(ValueError, match="Inconsistent"):
        sampler.validate_candidate_frame({"records": [first, second]}, allow_synthetic_gate_a=True)


@pytest.mark.parametrize("change_witnesses", [False, True])
def test_group3_same_mutation_cannot_span_strata(change_witnesses):
    first, second = _frame_record("a"), _frame_record("b")
    focals = second["config_key"][2]
    focals[0] = first["config_key"][2][0].copy()
    frame = {"records": [first, second]}
    assert len(sampler.validate_candidate_frame(frame, allow_synthetic_gate_a=True)) == 2
    for focal in focals:
        focal[0] = "S2"
    if change_witnesses:
        focals[0][5] = "f" * 64
    with pytest.raises(ValueError, match="Inconsistent deterministic focal metadata"):
        sampler.validate_candidate_frame(frame, allow_synthetic_gate_a=True)


@pytest.mark.parametrize("field", [
    "witnesses_sha256", "norm_stmt_sha256", "guard_menu_sha256",
    "proof_skeleton_sha256", "residual_menu_ambiguity_after_pub_cex",
])
@pytest.mark.parametrize("different_clients", [False, True])
def test_group3_immutable_metadata_for_every_occurrence_of_a_mutation(field, different_clients):
    records = [_frame_record(label) for label in "abc"]
    frame = {"records": records}
    domain = sampler.validate_candidate_frame(frame, allow_synthetic_gate_a=True)
    slot = "S1:prim:01"
    chosen = sampler.two_stage_draw_slot(
        sampler.M3PRNG(_SEED), "joint_draw:S1", slot, {}, {}, {}, [], [slot],
        {slot: domain}, _conflicts, strata_quotas={"S1": _quota(1)})
    assert chosen["focal_key"][0][2] == "c0"

    clone = _frame_record("a")
    records.insert(1, clone)
    if different_clients:
        clone["config_key"][3][0][0][1] = "otherClient"
        assert len(sampler.validate_candidate_frame(frame, allow_synthetic_gate_a=True)) == 4
    if field == "witnesses_sha256":
        clone["config_key"][2][0][5] = "f" * 64
    elif field == "guard_menu_sha256":
        clone["config_key"][2][0][4] = clone["config_key"][5][0] = "f" * 64
    else:
        clone[field][0] = 5 if field == "residual_menu_ambiguity_after_pub_cex" else "f" * 64
    with pytest.raises(ValueError, match="Inconsistent deterministic focal metadata"):
        sampler.validate_candidate_frame(frame, allow_synthetic_gate_a=True)


@pytest.mark.parametrize("run", [3, 4])
def test_group5_constant_outcomes_and_timeout_boundary(run):
    rows = _outcomes()
    for i, row in enumerate(rows):
        row["account_window_group_id"] = f"group{i % 2}"
        row[f"timed_out_slot_{1 + i % 2}"] = 14 <= i < 14 + run
        row.update(U_H=0, U_L=0)
    result = stats.run_cross_family_independence_diagnostic(rows[::2] + rows[1::2])
    for key in ("time_block", "account_window_group_id"):
        assert result[key] == {"H": 0.0, "p": 1.0}
    assert result["lag1"]["r1_sq"] == 0 and result["lag1"]["p"] == Fraction(1)
    assert result["max_timeout_run"] == run
    assert result["downgrade_trigger"] is (run == 4)


def test_group5_kruskal_ties_and_missing_order_rejection():
    from scipy.stats import kruskal

    rows = _outcomes()
    for i, row in enumerate(rows):
        if i < 96 or i % 3 == 1:
            row.update(U_H=0, U_L=0)
    result = stats.run_nonconfirmatory_cross_family_independence_diagnostic(rows, n_perms=9)
    assert result["confirmatory_eligible"] is result["lag1"]["confirmatory_eligible"] is False
    samples = [[(r["U_H"] - r["U_L"])/2 for r in rows if r["time_block"] == b] for b in range(1, 13)]
    h, p = kruskal(*samples)
    assert result["time_block"] == {"H": h, "p": p}
    assert p < 0.01 and result["downgrade_trigger"] and result["account_window_group_id"] is None
    as_floats = [dict(r, U_H=float(r["U_H"]), U_L=float(r["U_L"])) for r in rows]
    assert stats.derive_diag_seed(as_floats) == stats.derive_diag_seed(rows)
    for invalid in (rows[1:], rows[:-1] + [rows[1]], [dict(rows[0], U_H=1.1), *rows[1:]]):
        with pytest.raises(ValueError):
            stats.derive_diag_seed(invalid)


@pytest.mark.parametrize("h_slot", [1, 2])
def test_group5_empty_slot_group(h_slot):
    result = stats.run_slot_interference_diagnostic(
        [dict(r, h_execution_slot=h_slot) for r in _outcomes()])
    assert result["reason"] == "DEGENERATE_EMPTY_SLOT_GROUP" and result["downgrade_trigger"]


def test_group5_signflip_inclusive_tails_and_timeout_only_downgrade():
    rows = _outcomes()
    for i, row in enumerate(rows):
        row["timed_out_slot_1"] = i < 10
        row.update(U_H=0, U_L=0)
    result = stats.run_nonconfirmatory_slot_interference_diagnostic(rows, n_perms=199)
    assert result["confirmatory_eligible"] is False
    assert result["p"] == result["util_p"] == 1
    assert result["timeout_p"] < Fraction(1, 20) and result["downgrade_trigger"]
    ref = _RefPRNG(bytes.fromhex(result["diag_seed_hex"]))
    hits = 0
    for _ in range(199):
        signs = [1 - 2 * ref.below("diag_slot_signflip:timeout", 2) for _ in rows]
        hits += abs(sum(signs[:10])) >= 10
    assert result["timeout_p"] == Fraction(1 + hits, 200)


def test_group5_exact_power_thresholds_and_cp():
    c, h = stats.critical_threshold(192, Fraction(1, 3))
    negative, hn = stats.critical_threshold(192, Fraction(2, 3))
    assert h == 81 and hn == 144
    assert 691 <= 36*c - 12*192 < 692
    assert -664 < 24*192 - 36*negative <= -663
    assert stats.binomial_losses(2, Fraction(1, 2)) == (1, Fraction(1, 4), 0)
    for delta, expected, j in [(3, "91.77782749", 106), (2, "17.11438470", 100)]:
        power, threshold, best_h, best_j = stats.power_lower_bound(192, Fraction(delta))
        assert (threshold, best_h, best_j) == (c, h, j)
        assert f"{float(power * 100):.8f}" == expected
    upper = stats.clopper_pearson_upper(0, 192)
    assert upper == 1 - 0.05**(1/192) and f"{100*upper:.6f}" == "1.548168"
    assert stats.clopper_pearson_upper(1, 2) == pytest.approx(0.95**0.5)
    assert stats.clopper_pearson_upper(2, 2) == 1


@pytest.mark.parametrize("z,values", [
    (692, [24]*28 + [10, 10]), (691, [24]*28 + [19]),
    (-664, [-12]*55 + [-2, -2]), (-663, [-12]*54 + [-5]*3),
])
def test_group5_exact_inference_edges(z, values):
    ds = [Fraction(v, 2) for v in values] + [0] * (192-len(values))
    result = stats.exact_primary_inference(ds)
    assert result["sum_z_int"] == z and result["mean_exact"] == Fraction(z, 384)
    assert result["positive_rejection"] is (z >= 692)
    assert result["negative_rejection"] is (z <= -664)
    assert all(isinstance(result[k], Fraction) for k in ("p_plus", "p_minus", "p_two_sided"))
    assert result["p_two_sided"] == min(1, 2*min(result["p_plus"], result["p_minus"]))
    left, right = result["ci_99_exact"]
    assert (left > 0) == (z >= 692) and (right < 0) == (z <= -664)
    assert all(isinstance(endpoint, Fraction) for endpoint in (left, right))


def _confirmation(rows):
    return dict(completed_families=192, eligible_actions=384, safety_violations=0, halted=False,
                family_rows=rows,
                cross_family_diagnostic=stats.run_cross_family_independence_diagnostic(rows))


def test_group5_rotation_cannot_convert_inconclusive_to_confirmed():
    bits = "0011001100110011" * 5 + "0011001100000001" * 7
    inference = stats.exact_primary_inference([6 * int(bit) for bit in bits])
    rows = _outcomes()
    for i, (row, bit) in enumerate(zip(rows, bits, strict=True)):
        row.update(U_H=24 * int(bit), U_L=12 * int(bit), account_window_group_id="A" if i < 80 else "B",
                   stage_id=1 + (i >= 16) + (i >= 80) + (i >= 144))
    complete = _confirmation(rows)
    valid = complete["cross_family_diagnostic"]
    verdict = stats.classify_primary_confirmatory_verdict
    assert valid["account_rotation_valid"] and valid["account_window_group_id"]["p"] < 0.01
    assert verdict(inference, **complete) == "FAILED CONFIRMATION (INCONCLUSIVE)"
    rows[79]["account_window_group_id"] = "B"
    invalid = _confirmation(rows[::-1])
    report = invalid["cross_family_diagnostic"]
    assert report["account_window_group_id"]["p"] > 0.01
    assert report["lag1"] == valid["lag1"] and report["lag1"]["p"] == Fraction(1471, 10001)
    assert report["account_rotation_valid"] is report["confirmatory_eligible"] is False
    assert verdict(inference, **invalid) == "BLOCKED / HALTED / INCOMPLETE"
    assert verdict(inference, **complete) == "BLOCKED / HALTED / INCOMPLETE"


@pytest.mark.parametrize("boundary", [16, 80, 144])
def test_group5_rotation_and_stage_ids_follow_chronology(boundary):
    rows = _outcomes()
    for i, row in enumerate(rows):
        row["account_window_group_id"] = "first" if i < boundary else "second"
    inference = stats.exact_primary_inference([6] * 192)
    complete = _confirmation(rows)
    verdict = stats.classify_primary_confirmatory_verdict
    assert verdict(inference, **complete) == "CONFIRMED POSITIVE"
    for index in (boundary - 1, boundary):
        original = rows[index]["account_window_group_id"]
        rows[index]["account_window_group_id"] = "second" if index < boundary else "first"
        assert verdict(inference, **_confirmation(rows)) == "BLOCKED / HALTED / INCOMPLETE"
        rows[index]["account_window_group_id"] = original
    for bad in (True, 1.0, None, 1):
        rows[boundary]["stage_id"] = bad
        with pytest.raises(ValueError, match="stage_id"):
            stats.run_cross_family_independence_diagnostic(rows)
        assert verdict(inference, **complete) == "BLOCKED / HALTED / INCOMPLETE"


@pytest.mark.parametrize("change", [
    dict(family_id="P191"), dict(halt_triggered=True), dict(family_safety_failed=True),
    dict(runtime_invariance_passed=False), dict(timed_out_slot_1=True),
    dict(timed_out_slot_2=True), dict(safety_violation_classes=["lost_accounting"]),
    dict(family_id=""), dict(family_id="  "), dict(eligible_actions=1),
    dict(halt_triggered=0), dict(runtime_invariance_passed=1),
])
def test_group5_clean_aggregate_cannot_override_family_evidence(change):
    rows = _outcomes()
    rows[0].update(change)
    positive = stats.exact_primary_inference((r["U_H"] - r["U_L"]) / 2 for r in rows)
    complete = _confirmation(rows)
    assert positive["positive_rejection"] and not complete["cross_family_diagnostic"]["downgrade_trigger"]
    assert stats.classify_primary_confirmatory_verdict(positive, **complete) == (
        "BLOCKED / HALTED / INCOMPLETE")


@pytest.mark.parametrize("h_slot", [1, 2])
def test_group5_timeout_follows_execution_position_and_preserves_other_payment(h_slot):
    rows = [dict(r, U_L=0) for r in _outcomes()]
    row = rows[h_slot - 1]
    assert row["h_execution_slot"] == h_slot
    row[f"timed_out_slot_{3 - h_slot}"] = True
    positive = stats.exact_primary_inference([12] * 192)
    verdict = stats.classify_primary_confirmatory_verdict
    assert verdict(positive, **_confirmation(rows)) == "CONFIRMED POSITIVE"
    row[f"timed_out_slot_{h_slot}"] = True
    assert verdict(positive, **_confirmation(rows)) == "BLOCKED / HALTED / INCOMPLETE"


def test_group5_golden_a_shortened_permutations_cannot_confirm():
    rows = _golden_rows("A")
    for diagnostic in (stats.run_lag1_autocorr_diagnostic, stats.run_slot_interference_diagnostic,
                       stats.run_cross_family_independence_diagnostic):
        for n in (1, 9999, 10001, 10000.0):
            with pytest.raises(ValueError):
                diagnostic(rows, n_perms=n)
    short = stats.run_nonconfirmatory_cross_family_independence_diagnostic(rows, n_perms=1)
    assert short["lag1"] == stats.run_nonconfirmatory_lag1_diagnostic(rows, n_perms=1)
    assert short["lag1"]["p"] == Fraction(1, 2) and not short["downgrade_trigger"]
    assert short["confirmatory_eligible"] is short["lag1"]["confirmatory_eligible"] is False

    complete = _confirmation(rows)
    full = complete["cross_family_diagnostic"]
    assert full["lag1"]["p"] == Fraction(16, 10001) and full["downgrade_trigger"]
    assert full["confirmatory_eligible"] is full["block_layout_valid"] is True
    assert full["n_perms"] == 10_000
    assert full["diag_input_sha256"] == "97537650d1f15a929fa682db517ef55be50330fb2a797d50670f487849029b0a"
    positive = stats.exact_primary_inference((r["U_H"] - r["U_L"]) / 2 for r in rows)
    assert positive["positive_rejection"]
    verdict = stats.classify_primary_confirmatory_verdict
    assert verdict(positive, **complete) == "FAILED CONFIRMATION (INCONCLUSIVE)"
    for bad in (False, short, dict(short, n_perms=10_000, confirmatory_eligible=True),
                dict(full, downgrade_trigger=False)):
        assert verdict(positive, **dict(complete, cross_family_diagnostic=bad)) == (
            "BLOCKED / HALTED / INCOMPLETE")


def test_group5_reject_malformed_blocks_even_with_correct_seed():
    rows = _golden_rows("A")
    complete = _confirmation(rows)
    inference = stats.exact_primary_inference((r["U_H"] - r["U_L"]) / 2 for r in rows)
    two = [dict(r, time_block=1 + i // 96) for i, r in enumerate(rows)]
    shuffled = [dict(r, time_block=1 + i % 12) for i, r in enumerate(rows)]
    for bad in (two, shuffled, [dict(rows[0], time_block=True), *rows[1:]],
                [dict(rows[0], time_block=2), *rows[1:]]):
        assert stats.derive_diag_seed(bad) == stats.derive_diag_seed(rows)
        with pytest.raises(ValueError, match="12 consecutive"):
            stats.run_cross_family_independence_diagnostic(bad)
        assert stats.classify_primary_confirmatory_verdict(
            inference, **dict(complete, family_rows=bad)) == "BLOCKED / HALTED / INCOMPLETE"


def test_group5_confirmatory_input_and_diagnostic_binding():
    rows = _outcomes()
    complete = _confirmation(rows)
    report = complete["cross_family_diagnostic"]
    verdict = stats.classify_primary_confirmatory_verdict
    positive = stats.exact_primary_inference([6]*192)
    blocked = "BLOCKED / HALTED / INCOMPLETE"
    for changes in (dict(diag_input_sha256="e"*64), dict(confirmatory_eligible=1),
                    dict(n_perms=1), dict(block_layout_valid=False), dict(downgrade_trigger=0)):
        bad = dict(report, **changes)
        assert verdict(positive, **dict(complete, cross_family_diagnostic=bad)) == blocked
    for field, value in (("h_execution_slot", 2), ("U_L", 5)):
        other = [dict(rows[0], **{field: value}), *rows[1:]]
        assert verdict(positive, **dict(complete, family_rows=other)) == blocked
    assert verdict(stats.exact_primary_inference([12]*192), **complete) == blocked
    # The timeout run changes the decision while leaving the registered seed intact.
    rows = [dict(r, U_L=0) for r in rows]
    complete = _confirmation(rows)
    positive = stats.exact_primary_inference([12]*192)
    other = [dict(r, timed_out_slot_1=i < 4 and r["h_execution_slot"] == 2,
                  timed_out_slot_2=i < 4 and r["h_execution_slot"] == 1) for i, r in enumerate(rows)]
    assert stats.derive_diag_seed(other) == stats.derive_diag_seed(rows)
    assert verdict(positive, **dict(complete, family_rows=other)) == blocked
    assert verdict(positive, **_confirmation(other)) == "FAILED CONFIRMATION (INCONCLUSIVE)"


def test_group5_confirmatory_rules_including_last_call_and_descriptive_sensitivity():
    complete = _confirmation(_outcomes())
    verdict = stats.classify_primary_confirmatory_verdict
    positive = stats.exact_primary_inference([6]*192)
    assert verdict(positive, **complete) == "CONFIRMED POSITIVE"
    for override in (dict(halted=True), dict(safety_violations=1),
                     dict(completed_families=191), dict(eligible_actions=383)):
        assert verdict(positive, **dict(complete, **override)) == "BLOCKED / HALTED / INCOMPLETE"
    inconclusive = "FAILED CONFIRMATION (INCONCLUSIVE)"
    small = _confirmation([dict(r, U_H=14) for r in _outcomes()])
    zero = _confirmation([dict(r, U_H=0, U_L=0) for r in _outcomes()])
    assert verdict(stats.exact_primary_inference([1]*192), **small) == inconclusive
    assert verdict(stats.exact_primary_inference([0]*192), **zero) == "RELINQUISH SUPERIORITY CLAIM"
    rows = _outcomes()[:3]
    for i, mod in enumerate(("Mathlib.Algebra.Group.Basic", "Mathlib.Algebra.Group.Defs",
                             "Mathlib.Data.Nat.Defs")):
        assert mod in _PUBLIC
        rows[i].update(fork_H_module=mod, time_block=1 if i < 2 else 2)
    rows[1].update(U_H=0, U_L=12)
    rows[2].update(U_H=14, U_L=5)
    loo = stats.leave_one_group_out_inference(rows, "time_block")
    assert loo[1]["mean_exact"] == Fraction(9, 2) and loo[2]["mean_exact"] == 0
    cluster = stats.l2_cluster_mean_inference(rows)
    assert cluster["cluster_means"] == {"Mathlib.Algebra.Group": 0, "Mathlib.Data.Nat": Fraction(9, 2)}
    assert cluster["mean_exact"] == Fraction(9, 4)


def test_zero_live_entry_guards(monkeypatch):
    from hegel_machine.cognition import m14_m1_lean_runner as runner

    rng = sampler.M3PRNG(_SEED)
    def blocked():
        raise runner.LiveDispatchDisabledError("Synthetic dispatch guard")
    # Exercise fail-closed entry points while keeping live access disabled.
    for module, entry in [(sampler, lambda: rng.unbiased_randbelow("test", 1)),
                          (grammar, lambda: grammar.build_atom_pool("Nat")),
                          (stats, lambda: stats.binomial_losses(2, Fraction(1, 2)))]:
        monkeypatch.setattr(module, "assert_zero_live_dispatch", blocked)
        with pytest.raises(runner.LiveDispatchDisabledError):
            entry()
