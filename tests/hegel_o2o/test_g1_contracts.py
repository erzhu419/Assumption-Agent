"""Focused host regressions for the parametric pricing and specification DAGs."""

from dataclasses import replace

import pytest

from hegel_o2o import (
    ActionVerb as V, CommitVector, LiftCandidate, NodeStatus, TaskDelivery, WireAction,
    format_wire_action, parse_wire_actions,
)
from hegel_o2o._g1_contracts import rank_program, unit_program
from hegel_o2o.g1_env import make_episode, make_family_spec
from hegel_o2o.schema_lift import Const, SchemaAST, SchemaError, eval_ast


def _send(env, action):
    wire = format_wire_action(action, compact=True)
    assert len(wire.encode()) <= 384
    assert parse_wire_actions(wire) == (action,)
    result = env.step_wire(wire)
    assert env.kernel.full_rebuild_verify()
    return result


def _probe(env, kind):
    probe = next(p for p in env.public_state().probes if p.kind == kind and p.inputs)
    return probe.inputs, _send(env, probe.action())


def _challenge(env, name, **data):
    return _send(env, WireAction(V.REFUTE, env.handle(name), dict(data, version=1)))


def _repair(env, name, artifact, mode="schema_lift"):
    return _send(env, WireAction(V.AUFHEBUNG_LIFT, env.handle(name), LiftCandidate(mode, artifact)))


def _commit(env, answers):
    rows = tuple((env.handle(o.query[0]), TaskDelivery(o.obligation_id, answers[o.obligation_id]))
                 for o in env.obligations)
    return _send(env, WireAction(V.COMMIT, payload=CommitVector(rows)))


@pytest.mark.parametrize("seed", [0, 1, 4, 5])
def test_paid_scale_revision_reissues_the_complete_service_chain(seed):
    spec = make_family_spec("D1", "shift_primary", seed=seed, extra_nodes=6)
    env = make_episode(spec)
    p, k = spec.params, env.kernel
    assert len(k.nodes) == 25
    sentinel = k.nodes["audit.archive"]
    n, observed = _probe(env, "quote")
    assert observed == p["scale"] * n
    assert k.nodes["units.primary"].status is NodeStatus.REFUTED
    assert {"fallback.client", "audit.archive"} <= k.grounded
    assert {"payments.debit", "payments.refund", "service.5"}.isdisjoint(k.grounded)
    assert _challenge(env, "units.primary", amount=n, observed=observed)
    program = unit_program(p["legacy_unit"], p["shifted_unit"], observed // n)
    assert _repair(env, "units.primary", program)
    assert all(k.nodes[f"service.{i}"].version == 2 for i in range(6))
    assert k.nodes["audit.archive"] == sentinel and k.grounded == k.nodes.keys()
    assert eval_ast(program, {"amount": -123, "unit": p["legacy_unit"]}) == -123
    with pytest.raises(SchemaError):
        eval_ast(program, {"amount": n, "unit": "unsupported"})

    def debit(amount):
        gross = amount * p["scale"]
        subtotal = gross - gross // p["disc_div"]
        total = subtotal + subtotal // p["tax_div"]
        return total - total // p["credit_div"]

    _send(env, WireAction(V.ROUTE_TREE, env.handle("audit.archive")))
    assert _commit(env, {"checkout": debit(p["checkout_amt"]), "return": -debit(p["return_amt"]),
                         "audit": p["audit_amt"] % p["audit_mod"]})


def test_unit_conversion_checks_evidence_scale_and_untouched_sentinel():
    spec = make_family_spec("D1", "shift_primary")
    env = make_episode(spec)
    p, k = spec.params, env.kernel
    target = "units.primary"
    n, observed = _probe(env, "quote")
    units = p["legacy_unit"], p["shifted_unit"]
    program = unit_program(*units, observed // n)
    assert not _repair(env, target, program)
    assert not _challenge(env, target, amount=n, observed=observed + 1)
    assert _challenge(env, target, amount=n, observed=observed)
    assert not k.lift(target, LiftCandidate("patch", program))
    assert not _repair(env, target, unit_program(*units, p["scale"] + 1))
    audit = k.nodes["audit.archive"]
    assert k.certify(replace(audit, version=2, artifact=SchemaAST(Const(-1))), lambda _: True)
    assert not _repair(env, target, program)
    assert k.nodes["audit.archive"].status is NodeStatus.REFUTED
    assert k.nodes[target].version == 1


@pytest.mark.parametrize("order", [("poly", "sort"), ("sort", "poly")])
def test_two_independent_repairs_use_pinned_inputs_in_either_order(order):
    spec = make_family_spec("D2", "shift_both", seed=2, extra_nodes=5)
    env = make_episode(spec)
    p, k = spec.params, env.kernel
    assert len(k.nodes) == 14
    n, crossless = _probe(env, "poly")
    rows, lexical = _probe(env, "sort")
    assert crossless == n**2 + p["c"]**2 != (n + p["c"])**2
    assert lexical == tuple(sorted(rows)) != tuple(sorted(rows, key=lambda r: r[0]))
    assert "client" not in k.grounded and "fallback.client" in k.grounded
    for index, kind in enumerate(order):
        if kind == "poly":
            assert _challenge(env, "square.crossless", n=n)
            assert _repair(env, "square.crossless", "square.increment", "patch")
        else:
            assert _challenge(env, "sort.lexical", records=rows)
            assert _repair(env, "sort.lexical", rank_program())
        assert ("client" in k.grounded) is bool(index)
    assert k.nodes["square.increment"].version == 1
    assert k.nodes["lemma.4"].version == 2
    assert _commit(env, {"recurrence": (p["n_query"] + p["c"])**2,
                         "stable": tuple(sorted(p["records"], key=lambda row: row[0])),
                         "identity": (p["n_sentinel"] + p["c"])**2})


def test_rank_acquisition_cannot_be_relabelled_as_a_cheap_patch():
    env = make_episode(make_family_spec("D2", "shift_sort"))
    rows, _ = _probe(env, "sort")
    assert _challenge(env, "sort.lexical", records=rows)
    assert not _repair(env, "sort.lexical", rank_program(), "patch")
    assert not _repair(env, "sort.lexical", "sort.ranked", "patch")
    assert env.kernel.nodes["sort.lexical"].status is NodeStatus.REFUTED
    assert _repair(env, "sort.lexical", rank_program())


@pytest.mark.parametrize("domain,regime", [("D1", "shift_primary"), ("D2", "shift_poly")])
def test_zero_only_probe_does_not_authorize_a_lucky_guessed_repair(domain, regime):
    spec = make_family_spec(domain, regime)
    env = make_episode(spec)
    zero = next(p for p in env.public_state().probes if p.inputs == 0)
    _send(env, zero.action())
    if domain == "D1":
        p = spec.params
        assert _challenge(env, "units.primary", amount=1, observed=p["scale"])
        assert not _repair(env, "units.primary", unit_program(
            p["legacy_unit"], p["shifted_unit"], p["scale"]))
    else:
        assert _challenge(env, "square.crossless", n=1)
        assert not _repair(env, "square.crossless", "square.increment", "patch")
