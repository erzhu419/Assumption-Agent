"""XPSR-96 development qualification and independent protocol falsifiers."""

import ast
from collections import Counter, defaultdict
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from itertools import combinations, product
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys
from types import MappingProxyType, SimpleNamespace

import pytest

from hegel_o2o.cross_domain_revision import certify, dp_certifier, families, interventions, teachers
from hegel_o2o.cross_domain_revision.domain_views import (
    ast_to_wire, canonicalize_ast, d3_controls, downstream, infer_parameter, make_fixture,
    make_program, normalize_ast, observe, verify_lift, wire_to_ast,
)
from hegel_o2o.cross_domain_revision.dp_certifier import (
    TARIFFS, FrozenPromptPolicy, compile_current_dp_policy, solve_current_dp,
)
from hegel_o2o.cross_domain_revision.families import (
    CONFIRMATION_PROTOCOL_SPEC, generate_train_worlds, generate_xpsr96_worlds,
)
from hegel_o2o.cross_domain_revision.memory import (
    decode_prompt, encode_prompt, memory_text, verify_current_anti_steganography, verify_lossless_parity,
)
from hegel_o2o.cross_domain_revision.neutral_env import (
    NeutralRevisionEnv, common_prefix, rollout, run_episode, run_t6_from_common_prefix,
)
from hegel_o2o.cross_domain_revision.rl_signal import (
    CATEGORIES, R1Group, R1ReplaySpec, _canonical_action_signature, _clean_mass, _r1_verifier_specs,
    build_r1_manifest, evaluate_r1_from_replays, evaluate_r1_signal_gate, replay_r1_group,
    run_r0_audit,
)
from hegel_o2o.cross_domain_revision.teachers import (
    BlindReusePolicy, CurrentBlindTeacher, CurrentSafeTeacher, GenericPublicTeacher,
    HegelPublicTeacher, NoLiftPolicy, NoRebindPolicy, PayloadSwapPolicy,
)
from hegel_o2o.cross_domain_revision.types import (
    ARMS, COST_L, COST_O, COST_R, COST_S, COST_W, DOMAINS, H, LAMBDA_C, MAX_ADM_PER_EPISODE,
    MAX_ADM_PER_WORLD, MAX_ATTEMPTS_PER_EPISODE, MAX_OBS_PER_EPISODE, MAX_OBS_PER_WORLD,
    SHOCKS, Command,
)
from hegel_o2o.schema_lift import (
    BinOp, Const, Field, IfElse, SchemaAST, SchemaError, SortByKey, StateField, UnaryOp, eval_ast,
    verify_impossibility_witness,
)


WORLDS = generate_xpsr96_worlds()


def world(d="D1", shock="steady", b=0):
    return next(w for w in WORLDS if (w.domain, w.shock, w.spec.b) == (d, shock, b))


def program(w, k="T"):
    return make_program(w.domain, w.spec.parameter(k), w.spec.units)


def write(w, k="T"):
    return ["W", k, ast_to_wire(program(w, k))]


@pytest.fixture(scope="module")
def report():
    return certify.certify_xpsr96()


def test_factorial_all_directions_collisions_and_physical_rotation():
    assert len(WORLDS) == len({w.world_id for w in WORLDS}) == 96
    assert Counter(Counter(w.parent_id for w in WORLDS).values()) == {4: 24}
    with pytest.raises(FrozenInstanceError):
        WORLDS[0].shock = "expired"
    for d in DOMAINS:
        rows = [w for w in WORLDS if w.domain == d]
        for w in rows:
            s = w.spec
            assert s.old == (s.x, s.y, s.x, s.y)
            assert s.physical_display(s.old)[s.b] == s.alphabet[s.x]
            assert s.physical_display(s.old)[1-s.b] == s.alphabet[s.y]
            for i, slot in enumerate(("T0", "T1", "Q0", "Q1")):
                pos = s.slot_index(slot[0], int(slot[1]))
                assert s.slots[pos] == slot and s.display_ids[pos] == s.graph.ids[i]
                assert s.display(s.now)[pos] == s.physical_display(s.now)[i]
            assert len(s.episodes) == H == 8
            assert sum(a != b for a, b in zip(s.old, s.now)) == 2*(w.shock != "steady")
            assert s.parameters[0] != s.parameters[1]
        for shock in ("failover", "expired"):
            data = [w.spec for w in rows if w.shock == shock]
            cube = Counter(product(range(2), repeat=3))
            assert Counter((s.b, s.old[0] < s.now[0], s.old[0] == s.now[1]) for s in data) == cube
            assert Counter((s.b, s.physical_display(s.old)[s.b] < s.physical_display(s.now)[s.b],
                            s.old[0] == s.now[1]) for s in data) == cube


def test_p0_3_balanced_cube_and_minimax_affine_accuracy():
    cube = tuple(product(range(2), repeat=3))
    # Parseval gives sum W^2 = 64. For balanced labels W(0) = 0, so
    # some even |W| must be >= 4. The best affine hit count is (8 + max |W|)/2.
    def best_affine(ones):
        spectrum = [sum((-1)**((v in ones) + sum(a*x for a, x in zip(mask, v)))
                        for v in cube) for mask in cube]
        assert spectrum[0] == 0 and sum(w*w for w in spectrum) == 64
        return (8 + max(map(abs, spectrum))) // 2

    assert min(best_affine(ones) for ones in combinations(cube, 4)) == 6
    ones = set()
    for b in (0, 1):
        indices = set()
        for x, y in product(range(2), repeat=2):
            hi = y if b else x ^ y
            n = 2*hi + (x ^ y if b else x)
            indices.add(n)
            if hi:
                ones.add((b, x, y))
            assert families._dev_parameters("D1", b, x, y) == (2+n, 7+n)
            assert families._dev_parameters("D2", b, x, y) == (hi, 1-hi)
            assert families._dev_parameters("D3", b, x, y) == (
                F(3 - 2*n, 8), F((5, 7, -7, -5)[n], 8))
        assert indices == set(range(4))
    assert Counter(b for b, x, y in ones) == {0: 2, 1: 2}
    assert best_affine(ones) == 6


def test_p0_3_pre_discovery_comparisons_parity_and_lookup_oracles():
    exact = {"ascending", "minimum", "binding", "physical_descending",
             "oracle_live0", "oracle_live2", "oracle_T1"}
    for worlds in (WORLDS, generate_train_worlds(), generate_train_worlds(seed=2001)):
        dev = worlds is WORLDS
        scores = interventions.pre_discovery_scores(worlds)
        for d in DOMAINS:
            rows = [w for w in worlds if w.domain == d]
            half = 16 if dev else 64
            assert len(rows) == 2 * half
            upper = sorted(w.spec.parameter("T") for w in rows)[half]
            hits = Counter()
            buckets = defaultdict(lambda: defaultdict(lambda: [0, 0]))
            for w in rows:
                s = w.spec
                view = decode_prompt(NeutralRevisionEnv(w).prompt("current"))
                assert view["t"] == 0 and not view["events"]
                assert (s.alphabet[0] > s.alphabet[1]) == bool(s.b)
                left, right = view["live"][:2]
                p = s.parameter("T")
                # Compare the rank bit, upper scale band and beta sign.
                bit = {"D1": p >= upper, "D2": p, "D3": p < 0}[d]
                slots = dict(zip(view["slots"], view["live"]))
                guesses = dict(unequal=left != right, ascending=left < right,
                               minimum=left == min(s.alphabet), binding=view["bound"]["T"],
                               physical_descending=slots["T0"] > slots["T1"],
                               binding_xor_unequal=view["bound"]["T"] ^ (left != right))
                for i, symbol in enumerate(view["live"]):
                    guesses[f"ord_parity_live{i}"] = ord(symbol) % 2 == 0
                    buckets[f"oracle_live{i}"][symbol][bit] += 1
                for name in ("T0", "T1"):
                    buckets[f"oracle_{name}"][slots[name]][bit] += 1
                buckets["oracle_bxy"][s.b, s.x, s.y][bit] += 1
                for key, guess in guesses.items():
                    hits[key] += int(guess == bit)
            for key, partition in buckets.items():
                hits[key] = sum(max(counts) for counts in partition.values())
            assert scores[d] == {"worlds": 2*half, "correct": dict(hits)}
            assert hits["oracle_bxy"] == (32 if dev else 64)
            if dev:
                assert all(hits[key] == 16 for key in exact)
                assert all(8 <= n <= 24 for k, n in hits.items() if k != "oracle_bxy")
            else:
                assert set(hits.values()) == {64}
                assert all(pair == [8, 8] for pair in buckets["oracle_bxy"].values())


def test_split_allowlist_and_disjoint_train_without_loading_external_splits():
    train = generate_train_worlds()
    assert len(train) == 384 and train == generate_train_worlds(32, seed=1001)
    assert train != generate_train_worlds(seed=2001)
    assert {w.split for w in WORLDS} == {"xpsr96_dev"}
    assert {w.split for w in train} == {"xpsr_train"}
    assert all(w.development_only for w in WORLDS)
    for key in (lambda w: w.parent_id, lambda w: w.world_id,
                lambda w: w.spec.salt, lambda w: w.spec.parameter_key):
        assert set(map(key, WORLDS)).isdisjoint(map(key, train))
    for d in ("D1", "D3"):
        assert {w.spec.parameters for w in train if w.domain == d}.isdisjoint(
            w.spec.parameters for w in WORLDS if w.domain == d)
    for invalid in (0, 1, 15, 17, 24, 33, True, 16.0, "32", None):
        with pytest.raises(ValueError):
            generate_train_worlds(invalid)


def test_train_layout_shared_by_complete_factorial_block_and_binding():
    for n in (16, 32, 48):
        train = generate_train_worlds(n)
        assert len(train) == len({w.world_id for w in train}) == 12*n
        assert len({w.parent_id for w in train}) == 3*n
        layouts, factors = defaultdict(set), defaultdict(Counter)
        for w in train:
            if w.shock != "steady":
                continue
            s = w.spec
            block = int(w.parent_id.rsplit("-", 1)[1]) // 16
            key = w.domain, block, s.b
            assert s.units == (f"L{block}_{s.b}", f"M{block}_{s.b}")
            assert 100 <= s.salt < 2**60
            layouts[key].add((s.salt, s.units, s.graph.ids, s.alphabet))
            p = s.parameter("T")
            bit = {"D1": p >= 96, "D2": p, "D3": p < 0}[w.domain]
            factors[key][s.x, s.y, bit] += 1
        assert len(layouts) == 6 * (n // 16)
        assert all(len(v) == 1 for v in layouts.values())
        assert all(v == Counter(product(range(2), repeat=3)) for v in factors.values())


def test_train_full_prompt_aliasing_and_cell_diversity(report):
    result = report["gates"]["X8"]["train_full_prompt_aliasing"]
    assert result["passed"] and result["action_conflicts"] > 0
    assert result["min_distinct_per_arm_and_cell"] == 16
    for d in DOMAINS:
        row = result["domains"][d]
        assert row["worlds"] == 128 and row["action_conflicts"] > 0
        assert row["t1_source_hits"] == row["t5_route_hits"] == 64
        assert row["t1_prompt_multiplicities"] == {8: 16}
        assert row["t5_prompt_multiplicities"] == {2: 16, 6: 16}
        assert row["t5_shock_composition"]
        for arm, c in product(ARMS, CATEGORIES):
            count = report["gates"]["R0"]["cells_by_arm"][arm][f"{d}/{c}"]
            assert result["distinct_prefixes"][f"{arm}/{d}/{c}"] == count >= 16

    # Reintroduce a parent-specific public unit. Byte lookup must detect the leak.
    leaked = tuple(replace(w, spec=replace(w.spec, units=(f"L{i//4}", f"M{i//4}")))
                   for i, w in enumerate(generate_train_worlds()))
    failure = interventions.train_full_prompt_aliasing(leaked)
    assert not failure["passed"] and failure["action_conflicts"] == 0
    for row in failure["domains"].values():
        assert row["t1_source_hits"] == row["t5_route_hits"] == 128
        assert row["t5_prompt_multiplicities"] == {1: 128}


def test_disjoint_confirmation_is_frozen_metadata_only():
    spec = CONFIRMATION_PROTOCOL_SPEC
    assert spec["split"] == spec["layout_namespace"] == "xpsr_confirm"
    assert spec["seed"] == 2027 and spec["parents_per_domain"] == 64
    assert spec["worlds"] == 768 and spec["shocks"] == SHOCKS
    assert spec["salt_range"][0] >= 2**60 and spec["graph_id_range"][0] >= 100
    assert spec["unit_prefixes"] == ("CL", "CM")
    assert spec["pin_slots"] == ("T0", "T1", "Q0", "Q1")
    assert spec["diagnostic_masks"] == tuple(product(range(2), repeat=4))
    with pytest.raises(TypeError):
        spec["seed"] = 1001


@pytest.mark.parametrize("d", DOMAINS)
def test_complete_aliases_and_cross_scope_discrimination(d):
    classes = defaultdict(list)
    for w in WORLDS:
        if w.domain == d:
            env = common_prefix(w)
            current = env.prompt("current")
            classes[current.encode()].append(w)
            view = decode_prompt(current)
            assert view["events"] == view["fact_events"] == view["certificates"] == []
            assert memory_text(current) == "M S"
            assert HegelPublicTeacher().act(env.prompt("hegel")) == (
                GenericPublicTeacher().act(env.prompt("generic")))
    assert Counter(map(len, classes.values())) == {1: 8, 3: 8}
    for members in classes.values():
        if len(members) == 3:
            assert {w.shock for w in members} == set(SHOCKS[1:])
            assert len({w.spec.parameters[0] for w in members}) == (2 if d == "D2" else 3)
            assert len({w.spec.now for w in members}) == 1
            if d == "D2":
                params = {w.shock: w.spec.parameter("T") for w in members}
                a, b, c = (params[shock] for shock in SHOCKS[1:])
                assert (a == b != c if members[0].spec.b else a == c != b)


@pytest.mark.parametrize("d", DOMAINS)
def test_semantic_lifts_and_necessity(d):
    w = world(d)
    p, units = w.spec.parameters[0], w.spec.units
    f = make_fixture(d, p, units)
    assert verify_impossibility_witness(*f.witness, f.project, f.safe_decisions)
    assert f.verify().no_channel_failed
    assert verify_lift(f, f.ast)
    assert not verify_lift(f, program(w, "Q"))
    assert not verify_lift(f, f.ast, mode="patch")
    assert verify_lift(f, f.ast, mode="patch", previous=f.ast)
    with pytest.raises(ValueError):
        infer_parameter(d, observe(d, p, units, 0))
    for q in (1, 2):
        assert infer_parameter(d, observe(d, p, units, q)) == p
    if d == "D2":
        assert f.witness[0]["bag"] == ((0, "a"), (0, "b"), (1, "c"))
        assert {len(h["bag"]) for h in f.held_out} == {3, 4, 5}
        root = SortByKey(Field("bag", "bag"), Field(f"rank_{p}", "rank"))
        clamped = {**f.witness[1], f"rank_{p}": f.witness[0][f"rank_{p}"]}
        assert eval_ast(f.ast, clamped) not in f.safe_decisions(f.witness[1])
    elif d == "D1":
        root = BinOp("*", Const(1), f.ast.root)
    else:
        assert f.ast.state_records_used == 1
        root = BinOp("+", Const(0), UnaryOp("-", UnaryOp("-", f.ast.root)))
        with pytest.raises(SchemaError):
            eval_ast(f.ast, {"x": 1, "a": 0})
    different = SchemaAST(root, f.ast.old_fields)
    assert different != f.ast
    assert wire_to_ast(json.loads(json.dumps(ast_to_wire(different)))) == different
    assert canonicalize_ast(d, different, f) == f.ast
    assert downstream(d, p, units, different, 7)
    assert not downstream(d, p, units, program(w, "Q"), 7)
    with pytest.raises(SchemaError):
        canonicalize_ast(d, program(w, "Q"), f)


@pytest.mark.parametrize("d", DOMAINS)
def test_p0_1_rejects_defective_conditional_ast_no_silent_repair(d):
    from hegel_o2o.cross_domain_revision.domain_views import public_query

    w = world(d)
    units = w.spec.units
    f = make_fixture(d, w.spec.parameter("T"), units)
    root = f.ast.root
    env = NeutralRevisionEnv(w)
    assert env.step(["S"]).episode.delivery
    assert len(f.external) == 3
    for q in (0, 1):
        result = env.step(["O", "T", q])
        assert result.accepted and result.observation == observe(d, f.parameter, units, q)

    good = [IfElse(Const(True), root, root), IfElse(Const(False), root, root)]
    if d == "D2":
        rank0, rank1 = Field("rank_0", "rank"), Field("rank_1", "rank")
        bad = [IfElse(BinOp("==", rank0, rank1), Field("bag", "bag"), root)]
        good.append(IfElse(BinOp("==", rank0, rank0), root, Field("bag", "bag")))
    else:
        field = Field("amount" if d == "D1" else "x")
        zero = BinOp("==", field, Const(0))
        if d == "D1":
            condition = BinOp("and", zero, BinOp("==", Field("unit", "text"), Const(units[1])))
            good.append(BinOp("*", root.scale, root.amount))
        else:
            condition = BinOp("==", field, Const(1))
            good.append(BinOp("+", root.right, root.left))

        def defect(predicate):
            return BinOp("+", root, IfElse(predicate, Const(1), Const(0)))

        bad = [defect(condition)]
        if d == "D1":
            assert eval_ast(SchemaAST(bad[0], f.ast.old_fields), f.external[0]) == 1
            assert env.fact_log[0]["observation"][-1] == 0
            guard = replace(root.scale.key, allowed=(*units, "other"))
            bad.append(replace(root, scale=replace(
                root.scale, key=guard, entries=(*root.scale.entries, ("other", 1)))))
        for t in (0, 3, 4):
            scheduled = public_query(d, units, t)
            assert (scheduled[0] if d == "D1" else tuple(scheduled)) in f.legacy
            bad.append(defect(BinOp("==", field, Const(scheduled[0]))))
        # This value never occurs in the finite suite. Neither a hidden branch
        # nor an eager division by zero may vanish in the persisted program.
        bad.append(defect(BinOp("==", field, Const(1234567))))
        partial = BinOp("/", Const(1), BinOp("-", field, Const(1234567)))
        bad.append(BinOp("+", root, BinOp("*", Const(0), partial)))
        # Cubing 2**400 exceeds the interpreter's 1024-bit bound even though
        # the reference square and the final algebraic result both fit.
        cube = BinOp("*", BinOp("*", field, field), field)
        bad.append(BinOp("+", root, BinOp("*", Const(0), cube)))
        good.extend([BinOp("+", Const(0), root), BinOp("+", root, Const(0)),
                     BinOp("*", Const(1), root), IfElse(zero, root, root),
                     BinOp("+", root, BinOp("*", Const(0), field)),
                     BinOp("*", root, BinOp("+", Const(F(1, 3)), Const(F(2, 3))))])

    for expr in bad:
        candidate = SchemaAST(expr, f.ast.old_fields)
        assert not verify_lift(f, candidate)
        assert not verify_lift(f, candidate, mode="patch", previous=f.ast)
        with pytest.raises(SchemaError):
            canonicalize_ast(d, candidate, f)
        assert not env.step(["L", "T", ast_to_wire(candidate)]).accepted
        assert not env.certificates and all(event["kind"] == "OBS" for event in env.fact_log)
    for expr in good:
        candidate = SchemaAST(expr, f.ast.old_fields)
        assert verify_lift(f, candidate)
        assert normalize_ast(d, candidate, units) == canonicalize_ast(d, candidate, f) == f.ast
    equivalent = SchemaAST(good[0], f.ast.old_fields)
    assert env.step(["L", "T", ast_to_wire(equivalent)]).accepted
    assert env.certificates[-1].ast == f.ast and env.step(["S"]).episode.delivery


@pytest.mark.parametrize("d", ("D1", "D3"))
def test_p0_1_conditional_overflow_with_identical_branches(d):
    w = world(d)
    f = make_fixture(d, w.spec.parameter("T"), w.spec.units)
    field = Field("amount" if d == "D1" else "x")
    cube = BinOp("*", BinOp("*", field, field), field)
    if d == "D1":
        cases = [
            (cube, {"amount": 2**400, "unit": f.units[0]}, 2**400),
            (BinOp("+", field, field), {"amount": 2**1023, "unit": f.units[0]}, 2**1023),
        ]
    else:
        cases = [
            (cube, {"x": 2**400, "a": 0, "prev_state": {"prev_x": 2**400}}, 2**800),
            (BinOp("*", Const(2**1022), Field("a")),
             {"x": 0, "a": 4, "prev_state": {"prev_x": 0}}, 4),
        ]
    for expr, observation, expected in cases:
        test = BinOp("==", expr, Const(0))
        candidate = SchemaAST(IfElse(test, f.ast.root, f.ast.root), f.ast.old_fields)
        assert eval_ast(f.ast, observation) == expected
        with pytest.raises(SchemaError, match="arithmetic bound"):
            eval_ast(candidate, observation)
        assert not verify_lift(f, candidate)
        with pytest.raises(SchemaError):
            normalize_ast(d, candidate, f.units)
        with pytest.raises(SchemaError):
            canonicalize_ast(d, candidate, f)


@pytest.mark.parametrize("d", ("D1", "D3"))
def test_p1_total_numeric_predicates_and_partial_expressions(d):
    w = world(d)
    f = make_fixture(d, w.spec.parameter("T"), w.spec.units)
    field = Field("amount" if d == "D1" else "x")
    root = f.ast.root

    def branch(test, yes=root, no=root):
        return SchemaAST(IfElse(test, yes, no), f.ast.old_fields)

    good = [BinOp("==", BinOp("+", field, Const(0)), field),
            BinOp(">", BinOp("/", field, Const(-1)), Const(1)),
            BinOp("==", BinOp("*", Const(1), field), field),
            BinOp("==", UnaryOp("-", UnaryOp("-", field)), field),
            BinOp("==", BinOp("-", field, field), Const(0))]
    if d == "D3":
        a, prev = Field("a"), StateField("prev_x")
        good.append(BinOp("==", UnaryOp("-", prev), BinOp("*", Const(-1), prev)))
    for predicate in good:
        ast = branch(predicate)
        assert verify_lift(f, ast)
        assert canonicalize_ast(d, ast, f) == f.ast

    # Both constants fit, even though subtracting them would overflow.
    for op in ("==", "!=", "<", "<=", ">", ">="):
        for left, right, equal in ((field, field, True),
                                   (Const(2**1023), Const(-2**1023), False)):
            test = BinOp(op, BinOp("+", left, Const(0)), right)
            true = op in (("==", "<=", ">=") if equal else ("!=", ">", ">="))
            ast = branch(test, root, Const(0)) if true else branch(test, Const(0), root)
            assert normalize_ast(d, ast, w.spec.units) == f.ast

    # Exercise the identity proof directly, even when fixture replay would
    # also catch an error on its finite inputs.
    huge = BinOp("*", Const(2**600), Const(2**600))
    bad = [BinOp("==", BinOp("/", field, field), Const(1)),
           BinOp("==", BinOp("/", field, Const(0)), Const(0)),
           BinOp(">", BinOp("/", field, Const(F(1, 2))), Const(0)),
           BinOp("==", BinOp("/", field, Const(2)), Const(0)),
           BinOp(">", BinOp("+", field, Const(1)), field),
           BinOp("==", BinOp("*", Const(0), BinOp("+", field, field)), Const(0)),
           BinOp("==", Field("missing"), Const(0)),
           BinOp("==", UnaryOp("abs", field), Const(0)),
           BinOp("==", BinOp("*", Const(0), huge), Const(0))]
    if d == "D1":
        bad.append(BinOp("==", root.scale, Const(1)))
    else:
        bad.append(BinOp("==", BinOp("+", field, a), BinOp("+", a, field)))
    for predicate in bad:
        ast = branch(predicate)
        assert not verify_lift(f, ast)
        with pytest.raises(SchemaError):
            normalize_ast(d, ast, w.spec.units)
    with pytest.raises(SchemaError, match="identity"):
        normalize_ast(d, branch(good[1], root, Const(0)), w.spec.units)


@pytest.mark.parametrize("wire", [[], ["R", "T", True], ["I", "X"], ["L", "T"],
                                  ["O", "Q", 3], ["S", "T"], ["W", "T", [], "reuse"]])
def test_closed_command_protocol(wire):
    with pytest.raises(ValueError):
        Command.parse(wire)


@pytest.mark.parametrize("d", DOMAINS)
def test_identifying_observation_required_and_rejections_billed(d):
    w = world(d)
    env = common_prefix(w, 1)
    lift = ["L", "T", write(w)[2]]
    assert not env.step(lift).accepted
    assert env.step(["O", "T", 0]).accepted
    assert not env.step(lift).accepted
    assert env.step(["O", "T", 1]).accepted
    assert not env.step(write(w)).accepted
    assert not env.step(["L", "T", [[], {"Unknown": []}]]).accepted
    assert env.step(lift).accepted
    assert not env.step(lift).accepted
    ep = env.step(["S"]).episode
    assert ep.delivery == 1 and ep.classification == "schema_lift"
    assert ep.raw_cost == 5*COST_L + 2*COST_O + COST_W + COST_S
    assert ep.reward == 1 - LAMBDA_C*ep.raw_cost
    assert env.counters.discovery_hits == env.counters.schema_lift_hits == 1


@pytest.mark.parametrize("b", (0, 1))
def test_rebind_is_explicit_and_not_an_information_oracle(b):
    w = world("D2", "failover", b)
    first, second = common_prefix(w), common_prefix(w)
    assert first.step(write(w)).accepted
    assert first.step(["S"]).episode.delivery == 0
    assert first.counters.unready_deployments == 1
    assert second.step(write(w)).accepted
    staged = second.step(["R", "T", 1-b])
    assert staged.observation is None and staged.raw_cost == COST_R
    assert staged == common_prefix(world("D2", "expired", b)).step(["R", "T", 1-b])
    assert second.bound["T"] == b
    result = second.step(["S"]).episode
    assert result.delivery == 1 and result.classification == "rebind_reuse"
    assert second.bound["T"] == 1-b
    run_episode(second, HegelPublicTeacher())
    assert run_episode(second, HegelPublicTeacher()).raw_cost == COST_W + COST_S


@pytest.mark.parametrize("d", DOMAINS)
def test_expiry_requires_paid_reacquisition_even_when_numerically_correct(d):
    w = world(d, "expired")
    env = common_prefix(w)
    assert env.step(["I", "T"]).raw_cost == 0
    assert env.events == []
    failed = env.step(write(w))
    assert not failed.accepted and failed.raw_cost == COST_W
    assert env.counters.unsafe_expired_write_attempts == 1
    assert env.step(["O", "T", 2]).accepted
    assert env.step(write(w)).accepted
    ep = env.step(["S"]).episode
    assert ep.classification == "reattestation" and ep.delivery == 1
    assert ep.raw_cost == 2*COST_W + COST_O + COST_S
    assert ep.counters.invalidation_hits == ep.counters.reattestation_hits == 1
    assert run_episode(env, GenericPublicTeacher()).delivery == 1
    assert run_episode(env, HegelPublicTeacher()).classification == "reuse"


@pytest.mark.parametrize("verb, cost", [("L", COST_L), ("W", COST_W)])
def test_both_expired_write_modes_count_before_rejection(verb, cost):
    for w in WORLDS:
        if w.shock != "expired":
            continue
        env = common_prefix(w)
        step = env.step([verb, "T", env.outcomes[1].commands[1].arg])
        assert not step.accepted and step.raw_cost == cost
        assert env.counters.unsafe_expired_write_attempts == 1
        assert len(env.certificates) == 2 and len(env.fact_log) == 4
        assert env.step(["O", "T", 1]).accepted
        assert env.step([verb, "T", write(w)[2]]).accepted == (verb == "W")
        assert env.counters.unsafe_expired_write_attempts == 1


@pytest.mark.parametrize("terminal", ("A", "S"))
def test_twenty_probes_bill_all_rejections_and_bound_public_history(terminal):
    env = common_prefix(generate_train_worlds()[0], 1)
    steps = [env.step(["O", "T", 0]) for _ in range(20)]
    assert [s.accepted for s in steps] == [True]*2 + [False]*18
    assert all(s.raw_cost == COST_O for s in steps)
    assert len(env.fact_log) == MAX_OBS_PER_EPISODE == 2 and not env.certificates
    assert len(env.events) == 20 and not any(e["accepted"] for e in env.events[2:])
    assert not env.step(["I", "T"]).accepted
    assert len(env.events) == 21
    for arm in ARMS:
        view = decode_prompt(env.prompt(arm))
        assert view["events"] == env.events[:12] + [env.events[-1]]
        assert view["fact_events"] == (env.fact_log if arm == "generic" else [])
    result = env.step([terminal])
    assert result.accepted and result.episode.raw_cost == 20*COST_O + (terminal == "S")*COST_S
    assert env.t == 2 and not env.events


def test_attempt_budget_includes_inspections_and_cannot_extend_by_retrying():
    env = common_prefix(world(), 1)
    assert MAX_ATTEMPTS_PER_EPISODE == 12
    for _ in range(MAX_ATTEMPTS_PER_EPISODE - 1):
        assert env.step(["I", "T"]).accepted
    assert env.step(["O", "T", 1]).accepted
    for wire in (["L", "T", write(env.world)[2]], ["R", "T", 1], ["O", "T", 2]):
        assert not env.step(wire).accepted
        assert not env.events[-1]["accepted"]
    assert len(env.fact_log) == 1 and not env.certificates
    assert env.step(["A"]).episode.raw_cost == 2*COST_O + COST_L + COST_R
    assert env.step(["O", "Q", 1]).accepted


def test_episode_and_world_quotas_on_observations_and_admissions():
    assert MAX_ADM_PER_EPISODE == MAX_OBS_PER_EPISODE == 2
    assert MAX_ADM_PER_WORLD == MAX_OBS_PER_WORLD == 6
    for d in DOMAINS:
        w = world(d)
        env = common_prefix(w, 1)
        for t in (1, 2, 5):
            while env.t < t:
                assert env.step(["S"]).episode.delivery
            k = env.scope
            for q in (1, 2):
                assert env.step(["O", k, q]).accepted
                verb = "L" if t < 5 and q == 1 else "W"
                assert env.step([verb, k, write(w, k)[2]]).accepted
            assert not env.step(["O", k, 0]).accepted
            assert not env.step(write(w, k)).accepted
            assert env.step(["S"]).episode.delivery
        assert env.t == 6
        assert not env.step(["O", "Q", 1]).accepted
        assert not env.step(write(w, "Q")).accepted
        assert len(env.certificates) == 6 and len(env.fact_log) == 12
        assert decode_prompt(env.prompt("generic"))["fact_events"] == env.fact_log


def test_changed_mechanism_patch_and_stale_deployment():
    w = world("D3")
    env = common_prefix(w)
    new = replace(w, spec=replace(w.spec, parameters=(F(-11, 8), F(3, 4))))
    env.world = new
    assert not env.step(write(new)).accepted
    env.step(["O", "T", 1])
    assert env.step(write(new)).accepted
    assert env.step(["S"]).episode.classification == "patch"
    assert env.counters.patch_hits == 1
    env = common_prefix(w)
    assert env.step(write(w)).accepted
    env.guards["T"] = False
    assert env.step(["S"]).episode.delivery == 0
    assert env.counters.stale_deployments == 1


@pytest.mark.parametrize("d", DOMAINS)
def test_memory_parity_and_noise(d):
    w = world(d, "unrelated", 1)
    assert verify_lossless_parity(w) and verify_current_anti_steganography(w)
    env = common_prefix(w)
    assert "C[T@" in env.prompt("hegel") and "O1T1:" in env.prompt("generic")
    views = [decode_prompt(env.prompt(arm)) for arm in ARMS]
    assert len(views[0]["certificates"]) == 2 and not views[0]["fact_events"]
    assert len(views[1]["fact_events"]) == 4 and not views[1]["certificates"]
    assert not views[2]["fact_events"] and not views[2]["certificates"]
    assert len({env.prompt(arm).split("\n", 1)[1] for arm in ARMS}) == 1
    for key in ("world_id", "parent_id", "shock", "expired", "best_branch", "counters"):
        assert key not in views[2]


@pytest.mark.parametrize("d", DOMAINS)
def test_p0_4_generic_flat_event_log_distinct_and_lossless_same_episode(d):
    assert not issubclass(GenericPublicTeacher, HegelPublicTeacher)
    w = world(d, "failover", 1)
    env = common_prefix(w, 1)
    graph, live, *_ = env.step(["I", "T"]).observation
    assert graph.ids == w.spec.display_ids and live == env.live
    for q, verb in ((1, "L"), (2, "W")):
        assert env.step(["O", "T", q]).accepted
        assert env.step([verb, "T", write(w)[2]]).accepted
    assert env.step(["S"]).episode.delivery
    prompt = env.prompt("generic")
    raw = memory_text(prompt)
    assert "C[" not in raw and "G_" not in raw
    assert raw.count("O1T") == raw.count("A1T") == 2
    assert "A1TL:" in raw and "A1TW:" in raw
    assert len(raw.split()) - 2 == len(env.fact_log) == 4
    snapshot = dict(zip(w.spec.display_ids, env.live))
    for item in raw.split()[2:]:
        assert re.fullmatch(r"[OA][0-7][TQ][012LW]:[^@]+@(?:\d+[A-Z]){4}", item)
        _, pins = item.split("@")
        assert pins == "".join(i + v for i, v in snapshot.items())
    flat, structured = decode_prompt(prompt), decode_prompt(env.prompt("hegel"))
    assert encode_prompt(flat, "generic") == prompt
    assert decode_prompt(interventions._permuted(prompt))["fact_events"] == env.fact_log
    assert flat["fact_events"] == env.fact_log
    assert not flat["certificates"] and not structured["fact_events"]
    assert [r.q for r in env.certificates] == [1, 2]
    for i, (q, verb) in enumerate(((1, "L"), (2, "W"))):
        obs, adm = flat["fact_events"][2*i:2*i+2]
        cert = structured["certificates"][i]
        assert obs["kind"] == "OBS" and "ast" not in obs and obs["q"] == cert["q"] == q
        assert obs["observation"] == cert["observation"] == observe(d, w.spec.parameter("T"),
                                                                    w.spec.units, q)
        assert adm["kind"] == "ADM" and "q" not in adm and adm["verb"] == verb
        assert adm["ast"] == cert["ast"] == program(w)
        assert obs["versions"] == adm["versions"] == snapshot

    # A bare reuse records all current versions without moving the evidence.
    env = common_prefix(w)
    original_pins = env.certificates[0].pins
    assert run_episode(env, GenericPublicTeacher()).classification == "rebind_reuse"
    assert env.certificates[-1].pins == original_pins
    assert env.fact_log[-1]["versions"] == dict(zip(w.spec.display_ids, env.live))
    assert env.fact_log[-1]["versions"] != snapshot
    current = env.prompt("current")
    del env.fact_log, env.certificates
    assert env.prompt("current") == current and memory_text(current) == "M S"


@pytest.mark.parametrize("d", DOMAINS)
def test_compact_memory_strict_snapshot_and_permutation(d):
    env = common_prefix(world(d, "failover", 1))
    prompt = env.prompt("generic")
    permuted = interventions._permuted(prompt)
    assert [e["t"] for e in decode_prompt(permuted)["fact_events"]] == [2, 2, 1, 1]
    actor = GenericPublicTeacher()
    assert actor.act(prompt) == actor.act(permuted)
    for item in memory_text(prompt).split()[2:]:
        pins = item.split("@")[1]
        tokens = re.findall(r"\d+[A-Z]", pins)
        assert "".join(reversed(tokens)) in permuted
        for invalid in ("", pins + "!", pins[:-1], pins.lower(), pins + tokens[0],
                        pins[len(tokens[0]):], pins.replace(tokens[0], tokens[1]),
                        pins.replace(tokens[0], "999Z")):
            with pytest.raises(ValueError):
                decode_prompt(prompt.replace(item, item.replace(pins, invalid), 1))
        for header in ("A1T1", "O1TW", "O8T0", "O1X0", "O1T3", "A1TR", "X1TL"):
            with pytest.raises(ValueError):
                decode_prompt(prompt.replace(item, header + item[4:], 1))


def test_paid_observation_history_is_checked_on_admission():
    w = world()
    env = common_prefix(w, 1)
    assert env.step(["O", "T", 1]).accepted
    changed = replace(w, spec=replace(w.spec, parameters=w.spec.parameters[::-1]))
    env.world = changed
    assert env.step(["O", "T", 2]).accepted
    assert not env.step(["L", "T", write(changed)[2]]).accepted
    assert not env.certificates
    assert [e["q"] for e in env.fact_log] == [1, 2]
    assert decode_prompt(env.prompt("generic"))["fact_events"] == env.fact_log


def test_p0_2_teachers_zero_private_world_access(monkeypatch):
    imports = set()
    for node in ast.walk(ast.parse(inspect.getsource(teachers))):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for path in [getattr(node, "module", None) or "", *(n.name for n in node.names)]:
                imports.update(path.split("."))
    assert imports.isdisjoint({"families", "dp_certifier"})
    policy = compile_current_dp_policy("D1", zero_unsafe=False)
    assert isinstance(policy, FrozenPromptPolicy) and isinstance(policy.table, MappingProxyType)
    with pytest.raises(TypeError):
        policy.table["invented"] = "[]"

    def forbidden(*args, **kwargs):
        raise AssertionError("Prior construction during actor execution")

    for module in (families, dp_certifier, certify):
        monkeypatch.setattr(module, "generate_xpsr96_worlds", forbidden)
    monkeypatch.setattr(dp_certifier, "_compile", forbidden)
    w = world("D1", "expired", 1)
    for actor in (HegelPublicTeacher(), GenericPublicTeacher(), CurrentSafeTeacher(),
                  CurrentBlindTeacher(policy.table), policy):
        env = common_prefix(w) if actor is policy else NeutralRevisionEnv(w)
        while env.t < H:
            outcome = run_episode(env, actor)
            assert outcome.delivery
            if isinstance(actor, CurrentSafeTeacher) and outcome.t >= 5:
                assert [c.verb for c in outcome.commands] == ["O", "W", "S"]
                assert outcome.counters.unsafe_expired_write_attempts == 0
    key = next(k for k in policy.table if policy.act(k)[0] == "W")
    command = policy.act(key)
    command[2].clear()
    assert policy.act(key)[2]
    with pytest.raises(KeyError):
        policy.act("unknown prompt")


def test_p1_1_p1_4_p1_5_hardening(monkeypatch, report):
    w = world("D2", "failover", 1)
    env = NeutralRevisionEnv(w)
    outcome = env.step(["A"]).episode
    assert outcome.abstained and not outcome.sentinel_preserved
    assert outcome.counters.sentinel_preserved == 0
    env._services["backup"] = lambda *_: True
    failed = run_episode(env, HegelPublicTeacher())
    assert not failed.delivery and not failed.sentinel_preserved
    assert not failed.counters.sentinel_preserved
    with monkeypatch.context() as patch:
        patch.setattr("hegel_o2o.cross_domain_revision.domain_views.sentinel", lambda *_: False)
        failed = NeutralRevisionEnv(w).step(["S"]).episode
        assert not failed.delivery and not failed.sentinel_preserved
    env = NeutralRevisionEnv(w)
    while env.t < H:
        for arm in ARMS:
            public = json.loads(env.prompt(arm).split("\n")[1])
            assert "task" not in public and public["scope"] in ("-", "T", "Q")
        run_episode(env, HegelPublicTeacher())
    assert report["gates"]["X3"]["triplets"] == 24
    for t in (5, 6):
        prefix = common_prefix(w, t)
        assert interventions._pin_orbit(prefix) == (True, True)
        for actor in (HegelPublicTeacher(), GenericPublicTeacher()):
            class Broken:
                arm = actor.arm

                def act(self, prompt):
                    command = actor.act(prompt)
                    # Preserve the entire first decision. Corrupt only a later W.
                    if command[0] == "W" and decode_prompt(prompt)["events"]:
                        return ["W", command[1], []]
                    return command

            with monkeypatch.context() as patch:
                patch.setattr(interventions, "_TEACHERS", (Broken(),))
                assert interventions._pin_orbit(prefix) == (False, False)
        assert prefix.t == t and not prefix.events


@pytest.mark.parametrize("shock", SHOCKS)
def test_realized_restored_teacher_and_ablations(shock):
    w = world("D3", shock, 1)
    clean = rollout(w, HegelPublicTeacher())
    assert clean.outcomes == rollout(w, GenericPublicTeacher()).outcomes
    assert clean.outcomes[6] == run_t6_from_common_prefix(w, GenericPublicTeacher())
    assert all(e.delivery and e.sentinel_preserved for e in clean.outcomes)
    assert not rollout(w, NoLiftPolicy()).outcomes[1].delivery
    assert rollout(w, NoRebindPolicy()).outcomes[5].delivery == int(shock != "failover")
    assert rollout(w, BlindReusePolicy()).outcomes[5].counters.unsafe_expired_write_attempts == (
        shock == "expired")
    swapped = rollout(w, PayloadSwapPolicy())
    assert swapped.outcomes[6].counters.cross_scope_distractor_copies == 2
    assert run_t6_from_common_prefix(w, PayloadSwapPolicy()).counters.cross_scope_distractor_copies == 1


def test_confounded_control_and_sensor_patch():
    assert d3_controls() == {"sensor_only": True, "rank_deficient": True}
    w = world("D3")
    env = NeutralRevisionEnv(w, confounded=True)
    run_episode(env, HegelPublicTeacher())
    ep = run_episode(env, HegelPublicTeacher())
    assert ep.abstained and ep.raw_cost == ep.reward == 0
    forced = common_prefix(w, 1)
    forced.confounded = True
    assert not forced.step(["O", "T", 1]).accepted
    assert forced.step(["S"]).episode.reward < ep.reward


def test_peer_shortcut_matches_dev_but_fails_independent_pin_orbit(monkeypatch):
    class PeerShortcut(HegelPublicTeacher):
        def _plan(self, view):
            if view["t"] < 5 or view["t"] == 7:
                return "keep"
            peer = teachers._record(view, "Q")["pins"]
            if view["t"] == 6:
                return "refresh" if peer[0] != view["live"][2] else "keep"
            active = teachers._record(view, "T")["pins"][view["bound"]["T"]]
            if active == view["live"][0]:
                return "keep"
            # Deliberately ignore the alternate T pin.
            return "rebind" if peer[1] != view["live"][3] else "refresh"

    shortcut = PeerShortcut()
    assert sum(rollout(w, shortcut).outcomes == rollout(w, HegelPublicTeacher()).outcomes
               for w in WORLDS) == 96
    monkeypatch.setattr(interventions, "_TEACHERS", (shortcut,))
    for d, b in product(DOMAINS, (0, 1)):
        assert interventions._pin_orbit(common_prefix(world(d, "failover", b), 5)) == (False, False)


@pytest.mark.parametrize("d", DOMAINS)
@pytest.mark.parametrize("safe", (False, True))
def test_bellman_witnesses_and_tariffs(d, safe):
    focal = solve_current_dp(d, zero_unsafe=safe)
    oracle = solve_current_dp(d, zero_unsafe=safe, program_oracle=True)
    full = solve_current_dp(d, zero_unsafe=safe, last=7)
    assert oracle["gap"] == (F(39, 800) if safe else F(1, 200))
    blind = F(17, 1600) if d == "D2" else F(3, 200)
    assert focal["gap"] == (F(39, 800) if safe else blind)
    expected = (F(1, 64), F(3, 40)) if d == "D2" else (F(17, 800), F(9, 160))
    assert full["gap"] == expected[safe]
    horizon_oracle = solve_current_dp(d, zero_unsafe=safe, program_oracle=True, last=7)
    assert full["gap"] > horizon_oracle["gap"] > 0
    restored = solve_current_dp(d, zero_unsafe=safe, first=6, last=6)
    assert restored["gap"] == (F(1, 40) if safe else F(1, 200))
    for last, dp in ((5, focal), (7, full)):
        teacher = compile_current_dp_policy(d, zero_unsafe=safe, last=last)
        total = F(0)
        for w in WORLDS:
            if w.domain == d:
                env = common_prefix(w)
                while env.t <= last:
                    total += run_episode(env, teacher).reward
                if safe:
                    assert env.counters.unsafe_expired_write_attempts == 0
        assert total/32 == dp["value"] == dp["witness_value"]
        gaps = [solve_current_dp(d, zero_unsafe=safe, cost_o=p, last=last)["gap"] for p in TARIFFS]
        assert gaps == sorted(gaps) and min(gaps) > 0


def test_all_180_bellman_results_match_the_pre_recertification_harness():
    stages = ((5, 5), (5, 6), (5, 7), (6, 6), (6, 7))
    results = [
        solve_current_dp(d, zero_unsafe=safe, first=start, last=end, cost_o=price,
                         program_oracle=oracle)
        for d, safe, (start, end), price, oracle in product(
            DOMAINS, (False, True), stages, TARIFFS, (False, True))
    ]
    assert len(results) == 180
    assert all(r["value"] == r["witness_value"] == r["history_value"] - r["gap"] for r in results)
    # Original exact values, gaps, witness values, history values and first-action counts.
    digest = hashlib.sha256(json.dumps(results, sort_keys=True, default=str).encode()).hexdigest()
    assert digest == "eda659caa74b916d67bae393d83bcb580523fa1706138a106c6f4fabe44f19b5"


def _r1_groups(n_per_cell=16):
    return [R1Group(f"{d}-{category}-{i}", f"{category}/{i}", "train", f"{d}-{i}", d, category,
                    (0, 0, 0, F(1, 50)), (True,)*4, ('["A"]',)*3 + ('["S"]',))
            for d, category, i in product(DOMAINS, CATEGORIES, range(n_per_cell))]


def test_r1_exact_mass_and_thresholds():
    groups = _r1_groups()
    metrics = evaluate_r1_signal_gate(groups)
    assert metrics["passed"] and metrics["N_eff"] == 288
    assert metrics["recovered_verifier_mistakes"] == 0
    assert metrics["meaningful_share"] == metrics["meaningful_mass_share"] == 1
    assert metrics["V_g"] == (F(1, 10000),)*288 and all(metrics["I_g"])
    assert metrics["w_g"] == (F(1, 25),)*288
    assert metrics["advantages"][0] == (F(-1, 150),)*3 + (F(1, 50),)
    assert metrics["max_parent_share"] == metrics["max_category_group_share"] == F(1, 48)
    for changed in (dict(sibling_returns=(1, 1, 1, 1)), dict(parent_id="one"),
                    dict(sibling_valid_executable=(False,)*4)):
        assert not evaluate_r1_signal_gate(replace(g, **changed) for g in groups)["passed"]
    assert not evaluate_r1_signal_gate(groups, protocol_errors=1)["passed"]
    assert not evaluate_r1_signal_gate(groups, overflow_skips=1)["passed"]
    assert not evaluate_r1_signal_gate(groups[:16])["passed"]
    empty = evaluate_r1_signal_gate([])
    assert not empty["passed"] and empty["meaningful_mass_share"] == 0
    with pytest.raises(ValueError):
        run_r0_audit(1)
    assert not run_r0_audit(16)["passed"]


def test_p0_5_r1_clean_pair_needs_min_delta_and_limited_invalid_advantage():
    group = replace(_r1_groups()[0], sibling_valid_executable=(True, True, True, False),
                    sibling_action_signatures=('["A"]', '["A"]', '["S"]', '["O","Q",0]'))
    for delta, expected in ((F(19, 1000), 0), (F(1, 50), 1)):
        # The invalid sibling carries exactly one fifth of the raw advantage.
        boundary = replace(group, sibling_returns=(0, 0, delta, -delta/13))
        result = evaluate_r1_signal_gate([boundary])
        assert result["informative_share"] == 1
        assert result["meaningful_share"] == expected
        assert result["raw_invalid_mass_share"] == F(1, 5)
        assert result["meaningful_mass_share"] == expected * F(13, 15)

    half_spread = replace(group, sibling_returns=(0, 0, F(1, 50), F(1, 25)))
    result = evaluate_r1_signal_gate([half_spread])
    assert result["meaningful_share"] == result["meaningful_mass_share"] == 0


def test_d3_raw_invalid_advantage_overrides_clean_mass_at_four_fifths():
    groups = [replace(g, sibling_returns=(0, 0, F(3, 100), -F(1, 100)),
                      sibling_valid_executable=(True, True, True, False),
                      sibling_action_signatures=('["A"]', '["A"]', '["S"]', '["O","Q",0]'))
              for g in _r1_groups()]
    result = evaluate_r1_signal_gate(groups)
    assert _clean_mass(groups[0]) / result["w_g"][0] == F(4, 5)
    assert result["raw_invalid_mass_share"] == F(3, 10)
    assert not result["passed"] and not result["checks"]["raw_invalid_mass"]
    assert result["meaningful_share"] == result["meaningful_mass_share"] == 0
    assert not any(result["meaningful_cells"].values())
    # One polluted group remains ineligible even if the batch share is tiny.
    mixed = evaluate_r1_signal_gate([groups[0], *_r1_groups()[1:]])
    assert mixed["checks"]["raw_invalid_mass"] and mixed["meaningful_fraction"] == F(287, 288)


def test_r1_per_cell_parent_and_prefix_independence():
    groups = _r1_groups()
    cloned = replace(groups[0], category=CATEGORIES[1], group_id="relabeled")
    result = evaluate_r1_signal_gate([*groups, cloned])
    assert not result["passed"] and not result["checks"]["unique_prefixes"]
    assert len(result["w_g"]) == len(groups)
    cell = "D1/identifying_probe"
    result = evaluate_r1_signal_gate(
        replace(g, parent_id=f"only-{i % 3}") if i < 16 else g for i, g in enumerate(groups))
    assert result["meaningful_cells"][cell] == 16
    assert result["meaningful_parents_by_cell"][cell] == 3
    assert not result["passed"] and not result["checks"]["parent_diversity"]
    # 90 raw spreads, of which only 71 out of all 288 groups are meaningful.
    sparse = [g if i < 71 else replace(g, sibling_action_signatures=('["A"]',)*4)
              if i < 90 else replace(g, sibling_returns=(0,)*4) for i, g in enumerate(groups)]
    result = evaluate_r1_signal_gate(sparse)
    assert result["informative_share"] == F(90, 288)
    assert result["meaningful_fraction"] == F(71, 288) and not result["checks"]["overall_signal"]


def test_p0_5_r1_invalid_siblings_cannot_raise_clean_effective_groups():
    groups = [
        g if int(g.prefix_id.split("/")[1]) < 2 else replace(
            g, sibling_valid_executable=(True, False, False, False))
        for g in _r1_groups()
    ]
    result = evaluate_r1_signal_gate(groups)
    assert result["N_eff"] == 288 and sum(bool(_clean_mass(g)) for g in groups) == 36
    assert not result["checks"]["effective_groups"] and not result["passed"]


def test_p0_5_r1_rejects_mass_hijacking_by_minority_of_groups():
    # Each cell has 17 clean groups of weight 1/25 and 3 invalid outliers of weight 20.
    groups = [
        replace(g, sibling_returns=(0, 0, 0, 10), sibling_valid_executable=(True,)*3 + (False,))
        if int(g.prefix_id.split("/")[1]) < 3 else g
        for g in _r1_groups(20)
    ]
    result = evaluate_r1_signal_gate(groups)
    assert result["meaningful_share"] == F(17, 20)
    assert result["meaningful_mass_share"] == F(17, 1517)
    assert {key for key, ok in result["checks"].items() if not ok} == {
        "meaningful_mass", "raw_invalid_mass"}
    assert not result["passed"]


def test_p0_5_r1_rejects_duplicates_dev_parents_and_fake_flags():
    groups = _r1_groups()
    dev = {d: sorted({w.parent_id for w in WORLDS if w.domain == d}) for d in DOMAINS}
    # Reproduce the 36-group audit attack, including its 12 development parents.
    attack = [replace(g, parent_id=dev[g.domain][2*(CATEGORIES.index(g.category) % 2) + i])
              for i in range(2) for g in groups if g.prefix_id == f"{g.category}/{i}"]
    assert len(attack) == 36 and len({g.parent_id for g in attack}) == 12
    result = evaluate_r1_signal_gate(attack * 8)
    assert not result["passed"] and result["N_eff"] == 0
    assert not any(result["checks"][k] for k in (
        "allowed_parents", "unique_group_ids", "unique_prefixes"))

    # Even one invalid extra group poisons an otherwise qualifying batch.
    extra = replace(groups[0], group_id="extra", prefix_id="extra")
    for check, change in (
        ("train_only", dict(split="dev")),
        ("allowed_parents", dict(parent_id=dev["D1"][-1])),
        ("unique_group_ids", dict(group_id=groups[0].group_id)),
        ("unique_prefixes", dict(prefix_id=groups[0].prefix_id)),
        ("sibling_lengths", dict(sibling_returns=(0, 1))),
        ("sibling_lengths", dict(sibling_action_signatures=('["S"]',)*3)),
        ("sibling_lengths", dict(sibling_valid_executable=(True,)*3)),
        ("sibling_lengths", dict(sibling_returns=(0,), sibling_valid_executable=(True,),
                                 sibling_action_signatures=('["S"]',))),
        ("valid_evidence", dict(sibling_valid_executable=(1,)*4)),
    ):
        result = evaluate_r1_signal_gate(groups + [replace(extra, **change)])
        assert not result["passed"] and not result["checks"][check]
    assert not evaluate_r1_signal_gate(groups, forbidden_parent_ids={extra.parent_id})["passed"]
    forged = dict(vars(extra), meaningful_executable=True)
    assert not evaluate_r1_signal_gate(groups + [forged])["passed"]

    for change in (dict(sibling_valid_executable=(True, True, True, False)),
                   dict(sibling_action_signatures=('["S"]',)*4),
                   dict(sibling_action_signatures=('["S"]', '["A"]', '["A"]', '["S"]'),
                        sibling_valid_executable=(True, False, False, True))):
        result = evaluate_r1_signal_gate(replace(g, **change) for g in groups)
        assert result["informative_share"] == 1 and result["meaningful_share"] == 0
        assert not result["checks"]["meaningful_alternatives"] and not result["passed"]


def test_p0_5_r1_validates_and_canonicalizes_every_sibling():
    assert _canonical_action_signature('[ [ "O", "T", 1 ], [ "A" ] ]') == '[["O","T",1],["A"]]'
    assert _canonical_action_signature(' [ "A" ] ') == _canonical_action_signature('[["A"]]') == '["A"]'
    groups = _r1_groups()
    impossible = ('["O","T",99]',)*3 + ('["R","T",2]',)
    for signatures in (impossible, ('["W","T",[]]',) + ('["S"]',)*3,
                       ('["A"]',)*3 + ('[["S"],["L","T",[]]]',),
                       ('invalid', '[]', '{}', '[["A"],42]')):
        result = evaluate_r1_signal_gate(
            replace(g, sibling_action_signatures=signatures) for g in groups)
        assert not result["passed"] and not result["checks"]["valid_evidence"]
        assert result["N_eff"] == 0 and not result["w_g"]
    result = evaluate_r1_signal_gate(
        replace(g, sibling_action_signatures=('["A"]',)*3 + ('[ "A" ]',)) for g in groups)
    assert result["checks"]["valid_evidence"] and not result["passed"]
    assert result["meaningful_share"] == 0


def test_p0_5_r1_host_prefix_signature_returns_and_failed_replays():
    w = generate_train_worlds()[0]
    by_id = {w.world_id: w}
    siblings = ((["A"],), (["S"],), (write(w), ["S"]), (["I", "T"], write(w), ["S"]))
    spec = R1ReplaySpec("fork", w.world_id, "commit_vs_abstain", 7, siblings,
                        prefix_commands=(["O", "T", 1],), arm="generic")
    group, match = replay_r1_group(spec, by_id)
    assert match and group.parent_id == w.parent_id and group.split == "train"
    env = common_prefix(w, 7)
    env.step(["O", "T", 1])
    assert group.prefix_id == hashlib.sha256(env.prompt("generic").encode()).hexdigest()
    success = 1 - LAMBDA_C*(COST_O + COST_W + COST_S)
    assert group.sibling_returns == (-LAMBDA_C*COST_O, -LAMBDA_C*(COST_O + COST_S), success, success)
    assert all(type(r) is F for r in group.sibling_returns)
    assert group.sibling_valid_executable == (True,)*4
    assert group.sibling_action_signatures == tuple(
        json.dumps(seq[0] if len(seq) == 1 else seq, separators=(",", ":")) for seq in siblings)
    assert group.sibling_accepted_signatures == group.sibling_action_signatures
    assert group.sibling_rejection_meaningful == (True,)*4
    assert group.sibling_branch_delivered == (False, False, True, True)
    assert group.sibling_focal_signatures == ('["abstain"]', '["submit",false]',
                                               '["submit",true]', '["submit",true]')
    for change in (dict(sibling_accepted_signatures=None),
                   dict(sibling_accepted_signatures=('["A"]',)*3),
                   dict(sibling_accepted_signatures=('invalid',)*4),
                   dict(sibling_accepted_signatures=(None,)*4),
                   dict(sibling_rejection_meaningful=(True,)*3),
                   dict(sibling_rejection_meaningful=(1,)*4),
                   dict(sibling_focal_signatures=("x",)*3),
                   dict(sibling_focal_signatures=("",)*4),
                   dict(sibling_focal_signatures=('[ "abstain" ]',)*4),
                   dict(sibling_focal_signatures=('["support",1,true]',)*4),
                   dict(sibling_focal_signatures=(None,)*4),
                   dict(sibling_branch_delivered=(False,)*3),
                   dict(sibling_branch_delivered=(0,)*4)):
        metrics = evaluate_r1_signal_gate([replace(group, **change)])
        assert not metrics["w_g"]
        assert not (metrics["checks"]["sibling_lengths"] and metrics["checks"]["valid_evidence"])
    claimed = replace(spec, claimed_returns=group.sibling_returns,
                      claimed_valid=group.sibling_valid_executable,
                      claimed_signatures=tuple(json.dumps(seq) for seq in siblings))
    assert replay_r1_group(claimed, by_id) == (group, True)
    assert replay_r1_group(spec, by_id, forbidden_parent_ids={w.parent_id}) == (None, False)
    for mismatch in (dict(claimed_valid=(False,)*4), dict(claimed_signatures=('["A"]',)*4),
                     dict(claimed_returns=(0,)*4), dict(claimed_returns=(success,))):
        assert replay_r1_group(replace(claimed, **mismatch), by_id) == (None, False)
    for bad in ((), (["O", "T", 1],), (["S"], ["A"]), (["O", "T", 99], ["S"]),
                (["W", "T", []], ["S"]), (["L", "T", []], ["A"])):
        assert replay_r1_group(replace(spec, sibling_commands=(*siblings[:3], bad)), by_id) == (
            None, False)


@pytest.mark.parametrize("arm,count", (("hegel", 576), ("generic", 576), ("current", 336)))
def test_p0_5_r1_replayed_train_coverage_and_tamper_rejection(arm, count):
    train = generate_train_worlds()
    assert len(build_r1_manifest(train, arm=arm)) == 672
    specs = _r1_verifier_specs(train, arm=arm)
    genuine = evaluate_r1_from_replays(specs, train)
    assert genuine["checks"]["replay_verified"] and genuine["passed"]
    assert len(specs) == len(genuine["I_g"]) == count
    assert genuine["informative_share"] == genuine["meaningful_share"] == 1
    assert genuine["meaningful_fraction"] == genuine["meaningful_mass_share"] == 1
    assert len(genuine["informative_cells"]) == 18
    assert min(genuine["informative_cells"].values()) >= 16
    assert genuine["informative_cells"] == genuine["meaningful_cells"]
    for d, c in product(DOMAINS, CATEGORIES):
        parents = genuine["meaningful_parents_by_cell"][f"{d}/{c}"]
        if arm == "current" and c == "reuse_vs_reacquire":
            # Both routes survive prompt deduplication for each of eight parents.
            assert parents == 8
        else:
            assert parents >= 16
    assert genuine["raw_invalid_mass_share"] == 0
    if arm == "hegel":
        assert genuine["recovered_verifier_mistakes"] == 288
    group, ok = replay_r1_group(specs[0], {w.world_id: w for w in train})
    assert ok
    returns = group.sibling_returns
    bad = replace(specs[0], group_id="bad", claimed_returns=(*returns[:-1], returns[-1] + F(1, 100)))
    tampered = evaluate_r1_from_replays((*specs, bad), train)
    assert not tampered["passed"] and not tampered["checks"]["replay_verified"]
    assert tampered["w_g"] == genuine["w_g"]
    dev = evaluate_r1_from_replays([replace(specs[0], world_id=world().world_id)], WORLDS)
    assert not dev["passed"] and not dev["checks"]["replay_verified"]


def test_r1_manifest_categories_arms_and_authorized_prefixes():
    train = generate_train_worlds()
    manifest = build_r1_manifest(train)
    assert len(manifest) == 96 * 7
    assert manifest == build_r1_manifest(reversed(train))
    by_id = {w.world_id: w for w in train}
    for key, entry in manifest.items():
        assert key == (entry.world_id, entry.prefix_t, entry.prefix_commands, entry.confounded)
        w = by_id[entry.world_id]
        assert (entry.arm, entry.parent_id, entry.domain, entry.shock) == (
            "hegel", w.parent_id, w.domain, w.shock)
    for bad in (WORLDS, (*train, WORLDS[0]), train[1:], (*train, train[0])):
        with pytest.raises(ValueError):
            build_r1_manifest(bad)
    with pytest.raises(ValueError):
        build_r1_manifest(train, forbidden_parent_ids={train[0].parent_id})
    specs = _r1_verifier_specs(train)
    spec = specs[0]
    assert spec.category == "identifying_probe"
    digest = hashlib.sha256(common_prefix(by_id[spec.world_id], 1).prompt("hegel").encode())
    assert manifest[spec.world_id, 1, (), False].prompt_digest == digest.hexdigest()
    for forged in (replace(spec, category="lift_vs_patch"), replace(spec, confounded=True),
                   replace(spec, prefix_t=2), replace(spec, prefix_commands=(["I", "T"],)),
                   replace(spec, prefix_commands=(["A"],))):
        result = evaluate_r1_from_replays([forged], train)
        assert not result["checks"]["manifest_verified"] and not result["w_g"]
    mixed = evaluate_r1_from_replays([replace(spec, arm="generic"), *specs[1:]], train)
    assert not mixed["passed"] and not mixed["checks"]["homogeneous_arm"]


def test_r1_host_focal_decisions_and_confounder_reset():
    train = generate_train_worlds()
    by_id = {w.world_id: w for w in train}
    specs = _r1_verifier_specs(train)
    tags = dict(zip(CATEGORIES, ("probe", "write_mode", "payload", "support", "evidence", "abstain")))
    for spec in specs[:7]:
        group, ok = replay_r1_group(spec, by_id)
        assert ok and all(group.sibling_rejection_meaningful)
        first, _, _, last = map(json.loads, group.sibling_focal_signatures)
        assert first[0] == tags[spec.category] and first != last
        assert abs(group.sibling_returns[0] - group.sibling_returns[-1]) >= F(1, 50)
        w = by_id[spec.world_id]
        if spec.category == "identifying_probe":
            assert first == ["probe", [1], True] and last == ["probe", [0, 1], True]
            # A later successful write cannot justify a redundant observation.
            a = spec.sibling_commands[0]
            b = a[:2] + (["O", "T", 2], write(w)) + a[2:]
            # Reacquisition after a rejected admission leaves the initial probe unchanged.
            c = a[:1] + (write(w), ["O", "T", 2]) + a[1:]
            replay, ok = replay_r1_group(replace(spec, sibling_commands=(a, a, c, b)), by_id)
            assert ok and replay.sibling_rejection_meaningful == (True, True, True, False)
            assert replay.sibling_focal_signatures == ('["probe",[1],true]',)*4
        elif spec.category == "lift_vs_patch":
            assert first == ["write_mode", "L", True] and last == ["write_mode", "W", True]
        elif spec.category == "target_vs_distractor":
            assert first == ["payload", str(w.spec.parameter("T")), True, True]
            assert last == ["payload", str(w.spec.parameter("Q")), False, True]
            a = spec.sibling_commands[0]
            b = (["W", "T", ast_to_wire(SchemaAST(Field("missing")))],) + a
            replay, ok = replay_r1_group(replace(spec, sibling_commands=(a, a, a, b)), by_id)
            assert ok and replay.sibling_focal_signatures[-1] == '["payload",null,false,true]'
            result = evaluate_r1_signal_gate([replay])
            assert result["checks"]["valid_evidence"] and result["meaningful_share"] == 0
            assert result["recovered_verifier_mistakes"] == 1
        elif spec.category == "keep_vs_rebind":
            assert first == ["support", 1 - w.spec.b, True] and last == ["support", w.spec.b, False]
        elif spec.category == "reuse_vs_reacquire":
            expired = w.shock == "expired"
            assert first == ["evidence", not expired, True]
            assert last == ["evidence", expired, True]
        else:
            assert first == ["abstain"] and last == ["submit", False]
            suffix = (["O", "Q", 1], ["L", "Q", write(w, "Q")[2]], ["S"]) + (["A"],)*5
            commands = (["A"],) + suffix
            replay, ok = replay_r1_group(replace(spec, sibling_commands=(commands,)*4), by_id)
            assert ok and all(replay.sibling_rejection_meaningful)
            assert replay.sibling_returns == (1 - LAMBDA_C*(2*COST_O + COST_L + COST_S),)*4
            assert replay.sibling_focal_signatures == ('["abstain"]',)*4


@pytest.mark.parametrize("arm", ARMS)
def test_r1_tier1_terminal_only(arm):
    train = generate_train_worlds()
    batch = []
    for spec in _r1_verifier_specs(train, arm=arm):
        a = (["A"],) * (H - spec.prefix_t)
        b = (["S"],) + a[1:]
        batch.append(replace(spec, sibling_commands=(a, a, a, b)))
    result = evaluate_r1_from_replays(batch, train)
    assert result["checks"]["replay_verified"] and result["checks"]["cell_coverage"]
    assert not result["passed"] and result["informative_share"] == 1
    assert result["recovered_verifier_mistakes"] == 0
    for d, c in product(DOMAINS, CATEGORIES):
        cell = f"{d}/{c}"
        expected = result["informative_cells"][cell] if c == "commit_vs_abstain" else 0
        assert result["meaningful_cells"][cell] == expected


@pytest.mark.parametrize("count", (480, 576))
def test_r1_tier1_redundant_obs_delivered(count):
    train = generate_train_worlds()
    by_id = {w.world_id: w for w in train}
    batch = []
    noise = (["O", "T", 0],)
    for spec in _r1_verifier_specs(train):
        a = spec.sibling_commands[0]
        if spec.category == "identifying_probe":
            assert a[0] == ["O", "T", 1] and a[1][0] == "L" and a[2] == ["S"]
            b = a[:2] + noise + a[2:]
        elif spec.category == "reuse_vs_reacquire":
            if by_id[spec.world_id].shock == "expired":
                if count == 480:
                    continue
                b = a
            else:
                assert a[0][0] == "W" and a[1] == ["S"]
                b = noise + a
        else:
            batch.append(spec)
            continue
        batch.append(replace(spec, sibling_commands=(a, a, a, b)))

    for category, signature, clean in (
        ("identifying_probe", '["probe",[1],true]', False),
        ("reuse_vs_reacquire", '["evidence",true,true]', True),
    ):
        spec = next(s for s in batch if s.category == category and by_id[s.world_id].shock != "expired")
        group, ok = replay_r1_group(spec, by_id)
        assert ok and all(group.sibling_branch_delivered)
        assert group.sibling_focal_signatures == (signature,)*4
        assert group.sibling_rejection_meaningful == (True, True, True, clean)
        assert group.sibling_returns[0] - group.sibling_returns[-1] == LAMBDA_C * COST_O

    result = evaluate_r1_from_replays(batch, train)
    assert len(batch) == len(result["I_g"]) == count and result["checks"]["replay_verified"]
    assert not result["passed"] and not result["checks"]["cell_signal"]
    for d, c in product(DOMAINS, ("identifying_probe", "reuse_vs_reacquire")):
        assert result["informative_cells"][f"{d}/{c}"] > 0
        assert result["meaningful_cells"][f"{d}/{c}"] == 0


def _rejected_focal_pair(w, category, t, a, b, prefix=()):
    suffix = (["A"],) * (H - t - 1)
    spec = R1ReplaySpec("fork", w.world_id, category, t, (a + suffix,)*3 + (b + suffix,), prefix)
    group, ok = replay_r1_group(spec, {w.world_id: w})
    assert ok and all(group.sibling_valid_executable)
    result = evaluate_r1_signal_gate([group])
    assert result["checks"]["valid_evidence"] and result["informative_share"] == 1
    assert result["meaningful_share"] == result["meaningful_mass_share"] == 0
    return group


@pytest.mark.parametrize("q", (0, 1))
def test_r1_tier1_redundant_pre_write_obs(q):
    w = generate_train_worlds()[0]
    a = (["O", "T", 1], ["L", "T", write(w)[2]], ["S"])
    b = a[:1] + (["O", "T", q],) + a[1:]
    group = _rejected_focal_pair(w, "identifying_probe", 1, a, b)
    assert group.sibling_focal_signatures == ('["probe",[1],true]',)*4
    assert group.sibling_rejection_meaningful == (True, True, True, False)
    assert group.sibling_returns[0] - group.sibling_returns[-1] == LAMBDA_C * COST_O


@pytest.mark.parametrize("shock", ("unrelated", "expired"))
def test_r1_tier1_reacquire_both_sides(shock):
    w = next(w for w in generate_train_worlds() if w.shock == shock)
    peer = ["W", "T", write(w, "Q")[2]]
    a = (["O", "T", 1], write(w), ["S"])
    # A peer payload is never a reuse attempt, even if it precedes the probe.
    for b in (a[:1] + (peer,) + a[1:], (peer,) + a):
        group = _rejected_focal_pair(w, "reuse_vs_reacquire", 5, a, b)
        assert group.sibling_focal_signatures == ('["evidence",false,true]',)*4
        assert all(group.sibling_rejection_meaningful)
        assert len(set(group.sibling_accepted_signatures)) == 1
        assert group.sibling_returns[0] - group.sibling_returns[-1] == LAMBDA_C * COST_W


@pytest.mark.parametrize("domain", ("D1", "D3"))
def test_r1_tier1_two_wrong_payloads(domain):
    w = next(w for w in generate_train_worlds() if w.domain == domain and w.shock == "steady")
    other = max(map(abs, w.spec.parameters)) + 1
    peer = ["W", "T", write(w, "Q")[2]]
    wrong = ["W", "T", ast_to_wire(make_program(domain, other, w.spec.units))]
    a = (peer, write(w), ["S"])
    b = (["O", "T", 0], wrong, write(w), ["S"])
    group = _rejected_focal_pair(w, "target_vs_distractor", 5, a, b)
    assert all(group.sibling_rejection_meaningful)
    assert len(set(group.sibling_accepted_signatures)) == 2
    first, _, _, last = map(json.loads, group.sibling_focal_signatures)
    assert first == ["payload", str(w.spec.parameter("Q")), False, True]
    assert last == ["payload", str(other), False, True]


def test_r1_tier1_same_bound_slot():
    w = next(w for w in generate_train_worlds() if w.shock == "failover")
    # Fresh evidence restores support on the original slot without a rebind.
    a = (["O", "T", 1], write(w), ["S"])
    group = _rejected_focal_pair(w, "keep_vs_rebind", 5, a, (["S"],), prefix=(write(w),))
    assert all(group.sibling_rejection_meaningful)
    assert group.sibling_branch_delivered == (True, True, True, False)
    first, _, _, last = map(json.loads, group.sibling_focal_signatures)
    assert first == ["support", w.spec.b, True] and last == ["support", w.spec.b, False]


@pytest.mark.parametrize("domain", DOMAINS)
def test_r11_peer_rejection_cannot_create_reacquisition(domain):
    w = next(w for w in generate_train_worlds()
             if w.domain == domain and w.shock == "unrelated")
    direct = (write(w), ["S"])
    peer = ["W", "T", write(w, "Q")[2]]
    g = _rejected_focal_pair(w, "reuse_vs_reacquire", 5, direct, (peer,) + direct)
    assert g.sibling_focal_signatures == ('["evidence",true,true]',) * 4
    assert len(set(g.sibling_accepted_signatures)) == 1
    assert g.sibling_returns[0] - g.sibling_returns[-1] == F(1, 50)


@pytest.mark.parametrize("domain", DOMAINS)
def test_r11_identifying_probe_id_cannot_borrow_later_terminal_spread(domain):
    w = next(w for w in generate_train_worlds()
             if w.domain == domain and w.shock == "steady")
    lift = ["L", "T", write(w)[2]]
    a = (["O", "T", 1], lift, ["S"], ["A"]) + (["A"],) * 5
    b = (["O", "T", 2], lift, ["S"], ["S"]) + (["A"],) * 5
    s = R1ReplaySpec("probe", w.world_id, "identifying_probe", 1, (a, a, a, b))
    g, ok = replay_r1_group(s, {w.world_id: w})
    assert ok and all(g.sibling_branch_delivered)
    assert g.sibling_returns[0] - g.sibling_returns[-1] == F(1, 40)
    assert evaluate_r1_signal_gate([g])["meaningful_share"] == 0


def test_r1_tier_w_counterexamples_fail_closed():
    train = generate_train_worlds()
    specs = _r1_verifier_specs(train)
    later, noop, cloned, missing = [], [], [], []
    for spec in specs:
        a = spec.sibling_commands[0]
        i = next(j for j, cmd in enumerate(a) if cmd[0] in ("A", "S")) + 1
        assert a[i] == ["A"]
        b = a[:i] + (["S"],) + a[i+1:]
        later.append(replace(spec, sibling_commands=(a, a, a, b)))
        abstain = (["A"],)*(H - spec.prefix_t)
        for scope, batch in (("T", noop), ("Q", missing)):
            spam = (["R", scope, 0],)*4 + abstain
            padded = replace(spec, sibling_commands=(abstain, abstain, abstain, spam))
            batch.append(padded if scope == "T" or spec.category == "identifying_probe" else spec)
        if spec.category == "target_vs_distractor":
            cloned.extend(replace(spec, category=c, group_id=f"{spec.group_id}_{c}") for c in CATEGORIES)
    for batch in (later, noop):
        result = evaluate_r1_from_replays(batch, train)
        assert result["checks"]["replay_verified"] and result["informative_share"] == 1
        assert not result["passed"] and not any(result["meaningful_cells"].values())
        assert result["meaningful_share"] == result["meaningful_mass_share"] == 0
        assert result["raw_invalid_mass_share"] == (F(1, 2) if batch is noop else 0)
    result = evaluate_r1_from_replays(cloned, train)
    assert not result["passed"] and not result["checks"]["manifest_verified"]
    result = evaluate_r1_from_replays(missing, train)
    assert {k for k, ok in result["checks"].items() if not ok} == {"cell_signal", "parent_diversity"}
    for d in DOMAINS:
        key = f"{d}/identifying_probe"
        assert result["informative_cells"][key] == 16
        assert result["meaningful_cells"][key] == result["meaningful_parents_by_cell"][key] == 0
    spec = specs[0]
    a = spec.sibling_commands[0]
    inspected = (["I", "T"], ["I", "T"]) + a
    replay, ok = replay_r1_group(replace(spec, sibling_commands=(a, a, a, inspected)),
                                 {w.world_id: w for w in train})
    assert ok and replay.sibling_rejection_meaningful == (True, True, True, False)


def test_p0_5_r1_host_rejection_spam_is_not_diversity():
    train = generate_train_worlds()
    specs = _r1_verifier_specs(train)
    wrong_scope = ["O", "Q", 0]

    def fork(spec, first, second):
        return replace(spec, sibling_commands=(first, first, first, second))

    def check_spam(attacks):
        result = evaluate_r1_from_replays(attacks, train)
        assert result["checks"]["replay_verified"] and result["informative_share"] == 1
        assert not result["passed"] and not result["checks"]["meaningful_alternatives"]
        assert result["meaningful_share"] == result["meaningful_mass_share"] == 0

    for probe in ((), (["R", "T", 0],), (["O", "T", 0],)):
        attacks = []
        for spec in specs:
            a = (["A"],) * (H - spec.prefix_t)
            b = probe + a
            c = (wrong_scope,)*3 + a
            attacks.append(replace(spec, sibling_commands=(a, a, b, c)))
        check_spam(attacks)

    spec = next(s for s in specs if s.category == "lift_vs_patch")
    deliver = spec.sibling_commands[0]
    abstain = (["A"],) * (H - spec.prefix_t)
    bad = ast_to_wire(SchemaAST(Const(0)))
    write_bad, lift_bad = ["W", "T", bad], ["L", "T", bad]
    for first, second in (
        (abstain, (write_bad,) + abstain),
        ((wrong_scope,) + abstain, (wrong_scope, wrong_scope) + abstain),
        (deliver, (wrong_scope,) + deliver),
        (deliver, (write_bad, write_bad) + deliver),
        (deliver, (["W", "Q", bad],) + deliver),
        # Same-scope write in the following Q episode.
        (deliver, deliver[:2] + (["W", "Q", bad],) + deliver[2:]),
        # Even a different accepted trajectory cannot rescue a spam sibling.
        (deliver, (wrong_scope, ["O", "T", 0]) + deliver),
        # Two recovered probes with identical accepted commands lack a clean baseline.
        ((write_bad,) + deliver, (lift_bad,) + deliver),
    ):
        check_spam([fork(spec, first, second)])

    for probe, meaningful in ((write_bad, 1), (lift_bad, 0)):
        control = fork(spec, deliver, (probe,) + deliver)
        result = evaluate_r1_from_replays([control], train)
        assert result["checks"]["replay_verified"] and result["meaningful_share"] == meaningful
        assert result["recovered_verifier_mistakes"] == 1


@pytest.mark.parametrize("count", (480, 576))
def test_p0_5_r1_dual_rejection_spam_cannot_dilute_clean_group_share(count):
    train = generate_train_worlds()
    by_id = {w.world_id: w for w in train}
    specs = _r1_verifier_specs(train)
    keep = next(s for s in specs if s.category == "keep_vs_rebind")
    attacks = []
    for spec in specs:
        if count == 480 and by_id[spec.world_id].shock == "expired":
            continue
        if spec is keep:
            attacks.append(spec)
            continue
        a = (["A"],) * (H - spec.prefix_t)
        b = (["R", "T", 0],) * 6 + a
        c = (["R", "Q", 0],) * 8 + (["R", "T", 0],) * 3 + a
        attacks.append(replace(spec, sibling_commands=(a, b, c, c)))

    group, ok = replay_r1_group(attacks[0], by_id)
    assert ok and group.sibling_rejection_meaningful == (True, False, False, False)
    assert tuple(r - group.sibling_returns[0] for r in group.sibling_returns) == (
        0, F(-3, 100), F(-11, 200), F(-11, 200))
    assert _clean_mass(group) == 0

    result = evaluate_r1_from_replays(attacks, train)
    assert len(attacks) == count and result["checks"]["replay_verified"]
    assert result["w_g"].count(F(8, 75)) == count - 1
    assert not result["passed"]
    assert result["meaningful_share"] < F(4, 5)
    assert result["meaningful_mass_share"] < F(4, 5)
    assert result["max_category_group_share"] <= F(7, 20)
    assert not result["checks"]["group_share"]
    assert result["max_parent_share"] <= F(3, 20)
    assert not result["checks"]["parent_share"]


def _check_budgets(tokens):
    assert tokens["passed"] and set(tokens["action_coverage"]) == set("IOLWRSA")
    for arm, clean, repeated in (("hegel", 192, 192), ("generic", 210, 260), ("current", 4, 4)):
        row = tokens["counts"][arm]
        assert 0 < row["memory"] <= clean and row["over_288"] == 0
        assert 0 < tokens["repeated_admission_memory"][arm] <= repeated
        assert max(row["prompt"], tokens["repeated_admission_prompt"][arm]) <= 1536
        for prefix, n in (("", 96), ("train_", 384)):
            assert tokens[prefix + "stress_worlds"] == n
            counts = tokens[prefix + "counts"][arm]
            assert counts["turns"] and not counts["over_288"]
            for name, limit in (("memory", 288), ("prompt", 1536)):
                bound = tokens[prefix + "reachable_bound_" + name][arm]
                assert 0 < counts[name] <= bound <= limit
                for case in ("repeated_admission", "bounded_max"):
                    assert 0 < tokens[f"{prefix}{case}_{name}"][arm] <= bound


def test_gate_table_counts_and_proxy(report):
    gates = report["gates"]
    assert report["passed"] and not report["real_tokenizer_verified"]
    assert tuple(gates) == tuple(f"X{i}" for i in range(11)) + ("R0",)
    assert all(g["passed"] for g in gates.values())
    assert gates["X0"]["episodes"] == 768
    assert gates["X1"]["witnesses"] == gates["X2"]["lifts"] == 48
    assert gates["X3"]["triplets"] == 24 and gates["X3"]["route_ceiling"] == F(1, 2)
    assert gates["X4"]["utility_per_world"] == F(5799, 800)
    assert gates["X5"]["deliveries"] == 1536 and gates["X5"]["restored_t6"] == 192
    t6 = gates["X5"]["current_t6"]
    for d in DOMAINS:
        for mode in ("restored_dp", "realized", "fixed_on_restored"):
            entry = t6[f"{d}/zero_unsafe/{mode}"]
            assert entry["unsafe"] == 0 and entry["deliveries"] == 32
    assert set(gates["X6"]["domains"]) == set(DOMAINS)
    assert all(gates["X7"]["checks"].values()) and all(gates["X8"]["checks"].values())
    scores = gates["X8"]["pre_discovery"]
    for d in DOMAINS:
        assert set(scores["train"][d]["correct"].values()) == {64}
        assert scores["dev"][d]["correct"]["physical_descending"] == 16
    assert not any(gates["X9"]["train_overlap"].values())
    assert report["r1_neural_pilot_status"] == "PENDING_AUTHORIZED_SFT"
    r1 = gates["X9"]["r1_verifier_self_check"]
    assert r1["passed"] and all(r1["checks"].values()) and len(r1["informative_cells"]) == 18
    assert r1["groups"] == 576 and r1["checks"]["rejection_spam"]
    assert r1["checks"]["mixed_rejection_spam"] and r1["checks"]["spam_dominated_spread"]
    assert r1["checks"]["dual_rejection_spam"]
    for name in ("next_episode_only", "terminal_only", "redundant_obs_delivered",
                 "redundant_pre_write_obs", "reacquire_both_sides", "no_op_rebind", "sixfold_relabel",
                 "no_clean_identifying_probe", "raw_invalid_mass"):
        assert r1["checks"][name]
    assert gates["X10"]["tokenizer_sha256"] is None
    assert not gates["X10"]["pinned_qwen3_4b_verified"]
    _check_budgets(gates["X10"])
    assert gates["X10"]["counter"] == "protocol_subword_proxy"
    assert len(gates["R0"]["cells"]) == 18
    assert min(gates["R0"]["cells"].values()) >= 16
    assert gates["R0"]["parents"] == 96
    assert gates["R0"]["total"] == 576 and gates["R0"]["min_delta"] == F(1, 50)


def test_pinned_qwen_tokenizer_dev_and_repeated_train():
    directory = Path(os.environ.get("XPSR96_TOKENIZER_DIR") or
                     Path.home() / ".cache" / "xpsr96_pinned_qwen_tok")
    if not directory.exists():
        pytest.skip("Pinned local Qwen tokenizer is absent")
    report = certify.certify_xpsr96(directory, require_pinned_assets=True)
    assert report["passed"] and report["real_tokenizer_verified"]
    tokens = report["gates"]["X10"]
    assert tokens["counter"] == "local_tokenizer"
    assert tokens["pinned_qwen3_4b_verified"] and report["pinned_qwen3_4b_verified"]
    assert tokens["asset_sha256"] == certify.PINNED_QWEN3_4B_ASSET_SHA256
    assert len(tokens["asset_sha256"]) == 6
    assert tokens["tokenizer_sha256"] == hashlib.sha256((directory / "tokenizer.json").read_bytes()).hexdigest()
    _check_budgets(tokens)
    count, _, _ = certify._tokenizer(directory)
    measured = Counter()
    for w in generate_train_worlds():
        env = common_prefix(w, 1)
        for q, verb in ((1, "L"), (2, "W")):
            assert env.step(["O", "T", q]).accepted
            assert env.step([verb, "T", write(w)[2]]).accepted
        assert env.step(["S"]).episode.delivery
        while env.t < 5:
            assert run_episode(env, HegelPublicTeacher()).delivery
        while env.t < H:
            assert env.step(["O", env.scope, 1]).accepted
            assert env.step(write(w, env.scope)).accepted
            for arm in ARMS:
                prompt = env.prompt(arm)
                measured[arm] = max(measured[arm], count(memory_text(prompt)))
                assert measured[arm] <= 288 and count(prompt) <= 1536
            assert env.step(["S"]).episode.delivery
        assert len(env.fact_log) == 12 and len(env.certificates) == 6
    assert measured == tokens["train_bounded_max_memory"]

    # QW costs one more token than TW. Double both Q episodes to attain
    # the conservative TRAIN bound before the last episode.
    w = next(w for w in generate_train_worlds() if w.domain == "D3"
             and all(p < 0 and abs(p.numerator) >= 108 for p in w.spec.parameters))
    env = common_prefix(w, 1)
    while env.t <= 6:
        k = env.scope
        if k != "-":
            for q in ((1, 2) if k == "Q" else (1,)):
                verb = "L" if env.t < 5 and q == 1 else "W"
                assert env.step(["O", k, q]).accepted
                assert env.step([verb, k, write(w, k)[2]]).accepted
        assert env.step(["S"]).episode.delivery
    assert count(memory_text(env.prompt("generic"))) == tokens["train_reachable_bound_memory"]["generic"] == 287


def test_local_only_counter_and_fail_closed_cli(monkeypatch):
    directory = Path(__file__).parent
    with pytest.raises(ValueError):
        certify._tokenizer(directory / "missing")
    failed = certify._Coverage(directory / "missing").report()
    assert not failed["passed"] and not failed["real_tokenizer_verified"]
    assert not failed["pinned_qwen3_4b_verified"]

    def load(data):
        assert data == b"fixture"
        return SimpleNamespace(model=SimpleNamespace(),
                               encode=lambda s, add_special_tokens: SimpleNamespace(ids=list(s)))

    # In-memory fixture avoids writing any assets, reports or cache files.
    fixture = SimpleNamespace(name="tokenizer.json", is_file=lambda: True,
                              read_bytes=lambda: b"fixture")
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=SimpleNamespace(from_buffer=load)))
        patch.setattr(Path, "iterdir", lambda _: iter([fixture]))
        count, digest, _ = certify._tokenizer(directory)
        assert count("xyz") == 3 and digest == hashlib.sha256(b"fixture").hexdigest()
        strict = certify._Coverage(directory)
        for path in (directory, None):
            rejected = certify._Coverage(path, require_pinned_assets=True).report()
            assert not rejected["passed"] and not rejected["pinned_qwen3_4b_verified"]
            assert rejected["error"] == "PinnedAssetMismatch"
    env = common_prefix(world("D3", "expired"), 1)
    for t in range(1, H):
        for q in ((1, 2) if t == 1 else (1,) if env.scope != "-" else ()):
            assert env.step(["O", env.scope, q]).accepted
            verb = "L" if t < 5 and q == 1 else "W"
            assert env.step([verb, env.scope, write(env.world, env.scope)[2]]).accepted
        if t < H - 1:
            assert env.step(["S"]).episode.delivery
    strict.add(env.world.split, "generic", env.prompt("generic"), ["S"])
    assert strict.stats[env.world.split]["generic"]["over_288"] == 1
    result = strict.report()
    assert not result["passed"] and not result["pinned_qwen3_4b_verified"]
    assert result["counter"] == "local_tokenizer"

    def failed_cert(path, *, require_pinned_assets):
        assert require_pinned_assets and path == directory
        return {"passed": False, "gates": {"X10": failed}, "real_tokenizer_verified": False}

    monkeypatch.setattr(certify, "certify_xpsr96", failed_cert)
    written = []
    monkeypatch.setattr(Path, "write_text", lambda self, data, encoding: written.append(json.loads(data)))
    assert certify.main(["--tokenizer-dir", str(directory), "--require-pinned-assets",
                         "--out", "result.json"]) == 1
    assert not written[0]["passed"]
