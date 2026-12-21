"""The same bounded language and preservation gate run on all three interfaces."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import permutations

import pytest

from hegel_o2o.kernel import HegelKernel
from hegel_o2o.schema_lift import (
    BinOp, Const, ConvertScale, Field, IfElse, LookupMap, MakeRecord,
    RequireValid, SafeInterval, SchemaAST, SchemaError, SortByKey, StateField,
    UnaryOp, d1_schema_fixture, d2_schema_fixture, d3_schema_fixture, eval_ast,
    verify_impossibility_witness,
)
from hegel_o2o.types import (
    ActionVerb, EpistemicNode, LiftCandidate, NodeStatus, WireAction,
    format_wire_action, parse_wire_actions,
)


FIXTURES = (d1_schema_fixture, d2_schema_fixture, d3_schema_fixture)


def test_program_size_and_read_limits_include_inactive_branches():
    expr = Field("v")
    for _ in range(31):
        expr = UnaryOp("-", expr)
    assert SchemaAST(expr).node_count == 32
    with pytest.raises(SchemaError, match="32"):
        SchemaAST(UnaryOp("-", expr))
    reads = IfElse(Field("use_a", "bool"), Field("a"), Field("b"))
    with pytest.raises(SchemaError, match="two new"):
        SchemaAST(reads)
    assert SchemaAST(reads, ("use_a",)).new_fields_used == 2


def test_only_one_bounded_previous_record():
    ast = SchemaAST(BinOp("-", StateField("x"), StateField("y")))
    assert ast.state_records_used == 1
    assert eval_ast(ast, {}, {"x": 1, "y": 2}) == -1
    with pytest.raises(SchemaError, match="prev_state"):
        SchemaAST(StateField("x", record="older_state"))
    with pytest.raises(SchemaError, match="previous state"):
        eval_ast(ast, {}, {"x": 1, "y": 2, "z": 3})


@pytest.mark.parametrize("bad", [
    Field("pre_x", post_decision=True), StateField("previous", post_decision=True),
    Field("culprit_id"), Field("shift_prevalence"), Field("ground_truth"),
    Field("getLabel"), Field("R2"), Field("post_decision"), Field("__class__"),
    BinOp("+", Const(True), Const(1)), BinOp("**", Const(10), Const(100)),
    IfElse(Const(1), Const(0), Const(3)), LookupMap(Field("key"), (("red", 1),)),
    SortByKey(Field("rows", "bag"), Field("x")), ConvertScale(Const(1), Const("x")),
    RequireValid(Field("x"), ("x",)), MakeRecord((("v", Const(1)), ("v", Const(2)))),
])
def test_forbidden_sources_and_type_errors(bad):
    with pytest.raises(SchemaError):
        SchemaAST(bad)


def test_closed_wire_grammar_rejects_unrecognized_and_malformed_nodes():
    for node in (
        {"op": "Call", "function": "helper"},
        {"op": "Const", "value": 3, "extra": True},
        {"op": "Const", "value": {"fraction": [1, 0]}},
        {"op": "Const", "value": []},
        {"op": "BinOp"},
        {"op": "Field", "name": "v", "dtype": "number", "post_decision": True},
    ):
        with pytest.raises(SchemaError):
            SchemaAST.from_dict({"old_fields": [], "root": node})


def test_exact_record_evaluation_and_lazy_guards():
    ratio = BinOp("/", Const(2), Field("x"))
    guarded = IfElse(BinOp("!=", Field("x"), Const(0)), ratio, Const(0))
    program = SchemaAST(MakeRecord((("v", guarded), ("ok", BinOp(">=", Field("x"), Const(0))))))
    assert eval_ast(program, {"x": 3}) == {"v": F(2, 3), "ok": True}
    assert eval_ast(program, {"x": 0}) == {"v": 0, "ok": True}
    for invalid in (True, 2 ** 1024, None, [1], "1", 0):
        with pytest.raises(SchemaError):
            eval_ast(SchemaAST(ratio), {"x": invalid})


def test_canonicalization_orders_maps_and_only_commutative_operands():
    x, y = Field("x"), Field("y")
    first = SchemaAST(MakeRecord((("sum", BinOp("+", x, y)), ("one", Const(F(1))))))
    second = SchemaAST(MakeRecord((("one", Const(1)), ("sum", BinOp("+", y, x)))))
    assert first.canonicalize() == second.canonicalize().canonicalize()
    assert SchemaAST(BinOp("-", x, y)).canonicalize() != SchemaAST(BinOp("-", y, x)).canonicalize()


@pytest.mark.parametrize("build", FIXTURES)
def test_operational_lift_and_nonvacuous_ablation(build):
    fixture = build()
    first, second = fixture.witness
    assert verify_impossibility_witness(first, second, fixture.project, fixture.safe_decisions)
    result = fixture.verify(fixture.ast.canonicalize())
    assert result.passed and result.no_channel_failed
    assert result.node_count <= 32 and result.new_fields_used == 1
    assert result.state_records_used == int(build is d3_schema_fixture)
    for obs in fixture.untouched + fixture.witness + fixture.held_out:
        assert eval_ast(fixture.ast, obs) in fixture.safe_decisions(obs)
    for invalid in fixture.invalid:
        assert not fixture.safe_decisions(invalid)
        with pytest.raises(SchemaError):
            eval_ast(fixture.ast, invalid)
    # Give both histories a valid but identical extra channel.
    answer = eval_ast(fixture.ast, first)
    assert answer in fixture.safe_decisions(first) and answer not in fixture.safe_decisions(second)


@pytest.mark.parametrize("build", FIXTURES)
def test_host_only_certifies_a_verified_wire_lift_after_refutation(build):
    fixture = build()
    kernel = HegelKernel([EpistemicNode("original")])
    handle = kernel.frontier().records[0].split()[0]

    def contradicts(key, obs):
        return key == "original" and fixture.old(fixture.project(obs)) not in fixture.safe_decisions(obs)

    def verify(node, proposal):
        return (node.node_id == "original" and proposal.mode == "schema_lift"
                and fixture.verify(proposal.artifact).passed)

    def submit(program):
        wire = WireAction(ActionVerb.AUFHEBUNG_LIFT, handle, LiftCandidate("schema_lift", program))
        (parsed,) = parse_wire_actions(format_wire_action(wire))
        assert parsed == wire
        return kernel.execute(parsed, verify_lift=verify)

    assert kernel.refute("original", fixture.witness[1], contradicts)
    assert not submit(SchemaAST(Const(0), fixture.ast.old_fields))
    assert kernel.nodes["original"].status is NodeStatus.REFUTED
    kernel.begin_transaction()
    assert submit(fixture.ast)
    kernel.commit_transaction()
    node = kernel.nodes["original"]
    assert node.status is NodeStatus.CERT and node.version == 2
    assert eval_ast(node.artifact, fixture.witness[1]) in fixture.safe_decisions(fixture.witness[1])
    assert kernel.journal.cost_counts["schema_lift"] == 2
    assert kernel.full_rebuild_verify()


def test_witness_requires_equal_old_observations_and_nonempty_disjoint_decisions():
    assert not verify_impossibility_witness(1, 2, str, lambda h: {h})
    assert not verify_impossibility_witness(1, 2, lambda h: 0, lambda h: set())
    assert not verify_impossibility_witness(1, 2, lambda h: 0, lambda h: SafeInterval(h, F(1, 2)))
    assert verify_impossibility_witness(1, 2, lambda h: 0, lambda h: SafeInterval(h, F(1, 3)))


def test_rejects_scope_restrictions_forged_channels_and_memorized_witness():
    fixture = d1_schema_fixture()
    restricted = replace(fixture.ast, root=RequireValid(fixture.ast.root, (7, 700)))
    assert not fixture.verify(restricted).passed
    assert not fixture.verify(replace(fixture.ast, old_fields=("amount", "unit"))).passed
    assert not fixture.verify(SchemaAST(Field("secret"), ("amount",))).passed
    cheat = IfElse(BinOp("==", Field("amount"), Const(7)), fixture.ast.root, Field("amount"))
    assert fixture.verify(SchemaAST(cheat, ("amount",))).reason == "Held-out failure"
    unchanged = replace(fixture.ast, root=Field("amount"))
    assert fixture.verify(unchanged).reason == "Unresolved witness"


def test_gate_checks_all_legacy_projections_untouched_scope_and_case_separation():
    fixture = d1_schema_fixture()
    assert not replace(fixture, held_out=()).verify().passed
    assert not replace(fixture, held_out=fixture.witness).verify().passed
    broken = replace(fixture, project=lambda obs: obs["amount"] + 1)
    assert broken.verify().reason == "Projection changed the legacy input"
    assert not replace(fixture, output_projection=lambda out: None).verify().passed
    only_sentinel = IfElse(BinOp("==", Field("amount"), Const(122)), Const(1), fixture.ast.root)
    assert fixture.verify(replace(fixture.ast, root=only_sentinel)).reason == "Untouched regression"


@pytest.mark.parametrize("build", FIXTURES)
def test_semantic_separation_ignores_irrelevant_metadata(build):
    fixture = build()
    duplicate = dict(fixture.witness[1], trace="different request")
    assert replace(fixture, held_out=(duplicate,)).verify().reason == "Reused held-out case"
    repeated = dict(fixture.held_out[0], annotation=True)
    assert replace(fixture, held_out=fixture.held_out + (repeated,)).verify().reason == "Reused held-out case"


def test_reordering_the_same_bag_cannot_create_an_independent_holdout():
    fixture = d2_schema_fixture()
    obs = fixture.witness[1]
    permuted = dict(obs, bag=tuple(reversed(obs["bag"])))
    assert replace(fixture, held_out=(permuted,)).verify().reason == "Reused held-out case"


@pytest.mark.parametrize("boundary", (123, 257, 512, 2**63 - 1, -2**63))
def test_totality_covers_legacy_range_and_stress_cases(boundary):
    fixture = d1_schema_fixture()
    amount = Field("amount")
    program = IfElse(BinOp("==", amount, Const(boundary)),
                     BinOp("/", amount, Const(0)), fixture.ast.root)
    assert fixture.verify(replace(fixture.ast, root=program)).reason == "Zero divisor"


def test_operational_history_is_one_record_and_reset_clears_it():
    from hegel_o2o.domains.d3_dynamics import NonlinearDynamics, StatePredictor

    program = d3_schema_fixture().ast
    assert program.state_records_used == 1
    with pytest.raises(SchemaError, match="Missing metadata"):
        eval_ast(program, {"x": 1, "a": 0, "prev_x": 0})
    predictor = StatePredictor(program)
    reference = NonlinearDynamics()
    for previous, x in ((0, 1), (F(3, 2), 1)):
        predictor.reset(x, previous)
        reference.reset(previous, x)
        for action in (0, 1, -1, 2):
            last = predictor.x
            assert predictor.step(action) == reference.step(action)
            assert predictor.history == {"prev_x": last}
        predictor.reset(1)
        assert not predictor.history
        with pytest.raises(SchemaError, match="Missing metadata"):
            predictor.step(0)


def test_rank_breaks_ties_preserves_rows_and_rejects_distinct_only_shortcut():
    fixture = d2_schema_fixture()
    bag = fixture.witness[0]["bag"]
    for rows in permutations(bag):
        rank = {row: i for i, row in enumerate(rows)}
        result = eval_ast(fixture.ast, {"bag": bag, "rank": rank})
        assert sorted(result) == list(bag)
        assert result == tuple(sorted(rows, key=lambda row: row[0]))
    assert not fixture.verify(SchemaAST(Field("bag", "bag"), ("bag",))).passed
    for invalid in ({}, {r: True for r in bag}, {r: 0 for r in bag}):
        with pytest.raises(SchemaError):
            eval_ast(fixture.ast, {"bag": bag, "rank": invalid})


def test_d3_certification_is_exact_and_requires_a_nonnegative_exact_tolerance():
    fixture = d3_schema_fixture()
    assert fixture.tau == 0
    assert F(9, 8) not in fixture.safe_decisions(fixture.embed((1, 0)))
    with pytest.raises(SchemaError, match="Negative tolerance"):
        d3_schema_fixture(tau=F(-1, 4))
    with pytest.raises(TypeError):
        d3_schema_fixture(tau=0.25)


def test_lagged_dynamics_require_history_even_with_tolerance():
    fixture = d3_schema_fixture(tau=F(1, 4))
    assert F(9, 8) in fixture.safe_decisions(fixture.embed((1, 0)))
    first, second = fixture.witness
    y1, y2 = (eval_ast(fixture.ast, obs) for obs in (first, second))
    assert abs(y1 - y2) > 2 * fixture.tau
    x = Field("x")
    memoryless = SchemaAST(BinOp("+", BinOp("*", x, x), Field("a")), ("x", "a"))
    assert fixture.verify(memoryless).reason == "Unresolved witness"
