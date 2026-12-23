"""Offline paper certificates only. No native clients or results are loaded."""

import ast
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
from random import Random
from sys import stdlib_module_names
from types import SimpleNamespace

import pytest

from hegel_dual.stage0 import lineage_allocation_oracle as oracle
from hegel_dual.stage0 import lineage_role_allocation as allocation
from hegel_dual.stage0.lineage_role_allocation import (
    HYPOTHETICAL_SIZING_WITNESS_ONLY,
    AllocationSpec,
    DependencyEdge,
    Lineage,
    Mode,
    Placement,
    Revision,
    Role,
    Roster,
    Slot,
    check_capacity_feasibility,
    fair_sign_tail,
    fcc_static_roster,
    hypothetical_sizing_witness,
    turn16_bounds,
    verify_allocation,
)


CROSS = Mode.ISOLATED_CROSS_FIT
STRICT = Mode.STRICT_GLOBAL_DISJOINT


def _replay(roster, assignment, spec, expected):
    audit = verify_allocation(roster, assignment, spec)
    independent = oracle.oracle_verify_allocation(roster, assignment, spec)
    assert audit.valid is expected, audit.violations
    assert independent.valid is expected, independent.violations
    assert independent.valid == (not independent.violations)
    return audit, independent


def _agree(roster, assignment, spec, expected):
    """Use for canonical inputs whose schedule and whole roster have the same verdict."""
    audit, independent = _replay(roster, assignment, spec, expected)
    report = check_capacity_feasibility(roster, spec)
    assert report.feasible is expected, report
    assert report.status == ("FEASIBLE" if expected else "INFEASIBLE")
    assert report.invalid_input is False and independent.binding_digest
    assert report.verified_real_roster is False
    if expected:
        assert report.audit.valid and report.certificate is None
        if sorted(report.assignment) != sorted(assignment):
            _replay(roster, report.assignment, spec, True)
    else:
        assert report.assignment is None
        assert report.certificate is not None and report.audit is None
    return audit, report, independent


# Turn 19 changes the former ValueError and INFEASIBLE expectations for
# ambiguous names/offers, bad edges, R46/R47 types and invalid global ledgers.
# All are unbound input errors. A deficit now requires a certificate. Untyped
# dates and histories fail before ownership or ancestry diagnostics, even on
# unused offers. Integer dates that miss a non-Eval embargo still filter locally.
def _invalid_input(roster, assignment, spec):
    audit, independent = _replay(roster, assignment, spec, False)
    report = check_capacity_feasibility(roster, spec)
    assert report.invalid_input is True and report.status == "INVALID_INPUT"
    assert report.feasible is report.verified_real_roster is False
    assert report.assignment is report.certificate is None
    assert report.audit == audit and audit.violations
    assert audit.uses == independent.stage_trace == ()
    assert independent.binding_digest == ""
    return audit, report, independent


def test_oracle_shares_only_declaration_types_with_the_checker():
    tree = ast.parse(Path(oracle.__file__).read_bytes())
    allowed = {"AllocationSpec", "Assignment", "Block", "DependencyEdge", "Lineage",
               "Mode", "Placement", "Revision", "Role", "Roster", "Slot"}
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(item.name.split(".")[0] in stdlib_module_names for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module == "lineage_role_allocation":
                imported.extend(item.name for item in node.names)
            else:
                assert node.level == 0 and node.module.split(".")[0] in stdlib_module_names
        elif isinstance(node, ast.Attribute):
            assert node.attr not in {"protected", "protected_slots", "slots"}
    assert len(imported) == 11 and set(imported) == allowed


def _row(roster, name):
    return next(row for row in roster.lineages if row.name == name)


def _update(roster, name, **changes):
    return replace(roster, lineages=tuple(
        replace(row, **changes) if row.name == name else row for row in roster.lineages
    ))


def _block(roster, slot):
    return next(block for row in roster.lineages for block in row.blocks if block.slot == slot)


def _change(roster, slot, **changes):
    return replace(roster, lineages=tuple(
        replace(row, blocks=tuple(replace(b, **changes) if b.slot == slot else b for b in row.blocks))
        for row in roster.lineages
    ))


def _assert_global_rejection(roster, assignment, spec, message):
    audit, report, independent = _invalid_input(roster, assignment, spec)
    assert report == check_capacity_feasibility(roster, spec, max_search_nodes=0)
    for result in (audit, report.audit, independent):
        assert any(message in v for v in result.violations), result.violations
    return independent


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("mutation", ["dormant", "selected", "eval-client", "unbound"])
def test_r46_p0_01_cross_class_client_ownership(mode, mutation):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    cal = _block(roster, Slot(Role.CAL, 1))
    client = (_block(roster, Slot(Role.EVAL, 1)) if mutation == "eval-client" else cal).clients[0]
    occupied = "unknown" if mutation == "unbound" else "ALTb"
    offer = replace(cal, clients=(client,), components=frozenset({"ALT/support"}), revisions=(occupied,))
    alt = Lineage("ALT", (Revision("ALTa", 0, None), Revision("ALTb", 1, "ALTa")), (offer,))
    bad = replace(roster, lineages=roster.lineages + (alt,))
    if mutation == "selected":
        assignment = tuple(Placement(cal.slot, alt.name) if p.slot == cal.slot else p for p in assignment)
    _assert_global_rejection(bad, assignment, spec, f"AMBIGUOUS_CLIENT_OWNERSHIP: {client}")
    # A fresh identifier repairs ownership but cannot repair an unbound release.
    distinct = _update(bad, alt.name, blocks=(replace(offer, clients=("ALT/client",)),))
    if mutation == "unbound":
        _assert_global_rejection(distinct, assignment, spec, "INCONSISTENT_CLIENT_PROVENANCE: ALT/client")
    else:
        _agree(distinct, assignment, spec, True)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_two_excluded_non_eval_offers_still_need_one_owner_and_manifest(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.CAL, 1)
    a = replace(allocation._invented_lineage("A", (slot,), spec), rejected=True)
    b = allocation._invented_lineage("B", (slot,), spec)
    client = a.blocks[0].clients[0]
    offer = replace(b.blocks[0], clients=(client,), decision_day=b.blocks[0].decision_day + 1)
    b = replace(b, blocks=(offer,), quarantined=True)
    separate = replace(roster, lineages=roster.lineages + (a, b))
    _assert_global_rejection(separate, assignment, spec, f"AMBIGUOUS_CLIENT_OWNERSHIP: {client}")
    # Matching first days alone cannot reconcile two different releases.
    merged = replace(separate, dependencies=(DependencyEdge("A", "B", "alias"),))
    _assert_global_rejection(merged, assignment, spec, f"INCONSISTENT_CLIENT_PROVENANCE: {client}")
    consistent = _update(merged, "B", revisions=a.revisions,
                         blocks=(replace(offer, revisions=a.blocks[0].revisions),))
    _agree(consistent, assignment, spec, True)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("mutation", ["selected", "quarantined", "duplicate-subclass"])
def test_r46_p1_01_noncanonical_revision_records(mode, mutation):
    class RevisionSubclass(Revision):
        pass

    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    record = RevisionSubclass if mutation == "duplicate-subclass" else SimpleNamespace
    copies = tuple(record(**vars(rev)) for rev in _row(roster, "F1").revisions)
    if mutation == "selected":
        bad = _update(roster, "F1", revisions=copies)
    else:
        alt = Lineage("ALT", copies, (), quarantined=mutation == "quarantined")
        bad = replace(roster, lineages=roster.lineages + (alt,))
    result = _assert_global_rejection(bad, assignment, spec, "invalid revision declaration")
    assert result.binding_digest == ""


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_r47_p1_03_noncanonical_placements_cannot_bind_a_witness(mode):
    class P(Placement):
        pass

    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    _, canonical = _replay(roster, assignment, spec, True)
    forged = tuple(P(**vars(p)) for p in assignment)
    audit, independent = _replay(roster, forged, spec, False)
    for result in (audit, independent):
        assert result.violations == ("NONCANONICAL_DECLARATION_TYPE: Placement",)
    assert audit.uses == independent.stage_trace == ()
    assert independent.binding_digest == ""
    assert independent.binding_digest != canonical.binding_digest


def test_assignment_types_are_checked_before_sorting_or_lookup():
    class Name(str):
        pass

    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    first = assignment[0]
    for malformed in (None, list(assignment), (object(),) + assignment[1:],
                      (replace(first, lineage=Name(first.lineage)),) + assignment[1:],
                      (replace(first, lineage=[]),) + assignment[1:]):
        audit, independent = _replay(roster, malformed, spec, False)
        assert audit.uses == independent.stage_trace == ()
        assert independent.binding_digest == ""


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("quarantined", [False, True], ids=["unused", "quarantined"])
def test_r47_p1_04_cal_embargo_only_disqualifies_the_offer(mode, quarantined):
    spec = AllocationSpec(mode=mode, embargo_days=1)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.CAL, 1)
    offer = replace(_block(roster, slot), clients=("altclient",), revisions=("ALTb",),
                    components=frozenset({"ALT/support"}), last_input_day=157, decision_day=158)
    alt = Lineage("ALT", (Revision("ALTa", 0, None), Revision("ALTb", 1, "ALTa")),
                  (offer,), quarantined=quarantined)
    roster = replace(roster, lineages=roster.lineages + (alt,))
    _, report, _ = _agree(roster, assignment, spec, True)
    assert Placement(slot, alt.name) not in report.assignment
    selected = tuple(Placement(slot, alt.name) if p.slot == slot else p for p in assignment)
    audit, independent = _replay(roster, selected, spec, False)
    if not quarantined:
        for result in (audit, independent):
            assert any("embargo" in v for v in result.violations)
        repaired = _update(roster, alt.name, blocks=(replace(offer, decision_day=159),))
        _replay(repaired, selected, spec, True)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("role", [Role.D1, Role.D2])
def test_r47_p1_04_one_occupied_release_is_a_local_role_constraint(mode, role):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(role, 1)
    # The same 20 clients and schedule fit either position in the fold.
    alt = allocation._invented_lineage("ALT", (Slot(Role.D1, 1),), spec)
    offer = replace(alt.blocks[0], slot=slot, revisions=(alt.revisions[-1].key,),
                    last_input_day=300, decision_day=303)
    assert len(offer.clients) == 20
    alt = replace(alt, blocks=(offer,), quarantined=True)
    roster = replace(roster, lineages=roster.lineages + (alt,))
    selected = tuple(Placement(slot, alt.name) if p.slot == slot else p for p in assignment)
    _agree(roster, assignment, spec, True)
    _replay(roster, selected, spec, False)

    # Remove quarantine to isolate the role-specific minimum from class exclusion.
    available = _update(roster, alt.name, quarantined=False)
    _, report, _ = _agree(available, assignment, spec, True)
    audit, independent = _replay(available, selected, spec, role == Role.D2)
    if role == Role.D1:
        assert Placement(slot, alt.name) not in report.assignment
        for result in (audit, independent):
            assert any("old/new" in v for v in result.violations)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("state", ["unused", "rejected", "quarantined"])
def test_unique_non_eval_client_always_needs_a_bound_manifest(mode, state):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("ALT", (Slot(Role.D1, 1),), spec)
    spare = replace(spare, rejected=state == "rejected", quarantined=state == "quarantined")
    offer = spare.blocks[0]
    roster = replace(roster, lineages=roster.lineages + (spare,))
    _agree(roster, assignment, spec, True)
    for revisions in ((), ("unknown",), offer.revisions[::-1], offer.revisions[:1] * 2):
        bad = _update(roster, spare.name, blocks=(replace(offer, revisions=revisions),))
        _assert_global_rejection(bad, assignment, spec, f"INCONSISTENT_CLIENT_PROVENANCE: {offer.clients[0]}")
    early = replace(offer, last_input_day=spare.revisions[-1].day - 1)
    unscheduled = _update(roster, spare.name, blocks=(early,))
    _agree(unscheduled, assignment, spec, True)
    selected = tuple(Placement(offer.slot, spare.name) if p.slot == offer.slot else p for p in assignment)
    _replay(unscheduled, selected, spec, False)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_noncanonical_non_eval_dates_invalidate_even_unused_offers(mode):
    class Day(int):
        pass

    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.CAL, 1)
    spare = allocation._invented_lineage("ALT", (slot,), spec)
    offer = spare.blocks[0]
    roster = replace(roster, lineages=roster.lineages + (spare,))
    selected = tuple(Placement(slot, spare.name) if p.slot == slot else p for p in assignment)
    assert _replay(roster, selected, spec, True)[1].binding_digest
    for changes in ({"last_input_day": float(offer.last_input_day)}, {"last_input_day": object()},
                    {"decision_day": None}, {"decision_day": Day(offer.decision_day)}):
        bad = _update(roster, spare.name, blocks=(replace(offer, **changes),))
        _invalid_input(bad, assignment, spec)
        _invalid_input(bad, selected, spec)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_excluded_revision_schema_is_checked_even_without_offers(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    first, last = Revision("ALTa", 1, None), Revision("ALTb", 2, "ALTa")
    missing = replace(last)
    object.__delattr__(missing, "day")
    for rev in (missing, replace(last, day=None), replace(last, day=True), replace(last, day=2.0),
                replace(last, key=[]), replace(last, key=" ALTb"), replace(last, parent=1)):
        alt = Lineage("ALT", (first, rev), (), quarantined=True)
        bad = replace(roster, lineages=roster.lineages + (alt,))
        _assert_global_rejection(bad, assignment, spec, "invalid revision declaration")


@pytest.mark.parametrize("kind", ["row", "block", "slot", "edge", "placement-slot"])
@pytest.mark.parametrize("subclass", [False, True], ids=["namespace", "subclass"])
def test_exact_declaration_types_are_required_before_indexing(kind, subclass):
    def imitation(value):
        record = type("Subclass", (type(value),), {}) if subclass else SimpleNamespace
        return record(**vars(value))

    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    row = allocation._invented_lineage("ALT", (Slot(Role.CAL, 1),), spec)
    block = row.blocks[0]
    if kind == "placement-slot":
        forged = replace(assignment[0], slot=imitation(assignment[0].slot))
        _, independent = _replay(roster, (forged,) + assignment[1:], spec, False)
        assert independent.binding_digest == ""
        return
    if kind == "row":
        row = imitation(row)
    elif kind == "block":
        row = replace(row, blocks=(imitation(block),))
    elif kind == "slot":
        row = replace(row, blocks=(replace(block, slot=imitation(block.slot)),))
    else:
        edge = DependencyEdge("F1", row.name, "alias")
        roster = replace(roster, dependencies=(imitation(edge),))
    bad = replace(roster, lineages=roster.lineages + (row,))
    _assert_global_rejection(bad, assignment, spec, "invalid")


def test_non_roster_without_a_label_is_rejected_cleanly():
    _assert_global_rejection(SimpleNamespace(), (), AllocationSpec(), "invalid")


def _forged(record, **overrides):
    """Simulate a frozen instance whose constructor checks have been bypassed."""
    copy = replace(record)
    vars(copy).update(overrides)
    return copy


def _bad_shapes(record):
    yield _forged(record, extra=True)
    for key in vars(record):
        copy = replace(record)
        del vars(copy)[key]
        yield copy


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_r48_p1_05_cannot_remove_cal_or_override_design_fields(mode):
    @dataclass(frozen=True)
    class BadSpec(AllocationSpec):
        slots: tuple = ()

    class PropertyTrap(AllocationSpec):
        @property
        def protected_slots(self):
            raise AssertionError("subclass property accessed")

    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    cal = Slot(Role.CAL, 1)
    slots = tuple(s for s in spec.slots if s != cal)
    short = tuple(p for p in assignment if p.slot != cal)
    assert len(short) == 36 and len(assignment) == 37
    _replay(roster, short, spec, False)
    for bad in (BadSpec(mode=mode, slots=slots), PropertyTrap(mode=mode),
                SimpleNamespace(**vars(spec)), _forged(spec, slots=slots),
                _forged(spec, protected_slots=()), *_bad_shapes(spec)):
        _invalid_input(roster, short, bad)
        _invalid_input(roster, assignment, bad)
        with pytest.raises(ValueError):
            hypothetical_sizing_witness(bad)
        with pytest.raises(ValueError):
            allocation.exclusive_lower_bound(bad, mode)
    with pytest.raises(ValueError):
        allocation.exclusive_lower_bound(spec, mode.value)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_r48_p1_05_rechecks_every_design_primitive(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    cases = {
        "groups": (4, 5.0, True),
        "mode": (mode.value, str.__new__(Mode, mode.value), None),
        "bases_per_group": (7, 8.0, False),
        "natural_per_group": (1, 2.0, True),
        "embargo_days": (-1, 0.0, True),
        "causal_folds": ([1, 4], (1,), (1, 2, 3), (1, 1), (0, 4), (1, 6), (True, 4), ([], 4)),
        "k0_split": ([4, 3, 3], (5, 5), (4, 6, 0), (4, 7, -1), (4, 3, 2), (True, 4, 5), (4.0, 3, 3)),
    }
    for key, values in cases.items():
        for value in values:
            changes = {key: value}
            with pytest.raises(ValueError):
                AllocationSpec(**changes)
            bad = _forged(spec, **changes)
            _invalid_input(roster, assignment, bad)
            with pytest.raises(ValueError):
                allocation.exclusive_lower_bound(bad, mode)
            with pytest.raises(ValueError):
                hypothetical_sizing_witness(bad)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_t19_exact_raw_records_and_primitives_even_on_excluded_rows(mode):
    class Text(str):
        pass

    class RosterSubclass(Roster):
        pass

    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    assert vars(roster)["verified_real_roster"] is False
    for bad in (SimpleNamespace(**vars(roster)), RosterSubclass(roster.lineages),
                _forged(roster, verified_real_roster=True), _forged(roster, verified_real_roster=0),
                replace(roster, label=Text("design")), *_bad_shapes(roster)):
        _invalid_input(bad, assignment, spec)
        with pytest.raises(ValueError):
            turn16_bounds(bad)
    for flag in ("isolated_fits", "isolated_views", "fixed_chain_settings", "k2_sealed",
                 "exposure_prefix_complete"):
        _invalid_input(replace(roster, **{flag: 1}), assignment, spec)

    alt = replace(allocation._invented_lineage("ALT", (Slot(Role.CAL, 1),), spec), quarantined=True)
    block = alt.blocks[0]

    def reject(row):
        _invalid_input(replace(roster, lineages=roster.lineages + (row,)), assignment, spec)

    for row in (*_bad_shapes(alt), replace(alt, rejected=0), replace(alt, quarantined=1),
                replace(alt, name=Text("ALT")), replace(alt, name=" ALT"), replace(alt, name=""),
                replace(alt, prior_exposures=frozenset({" "})), replace(alt, prior_exposures=frozenset({1}))):
        reject(row)
    for rev in _bad_shapes(alt.revisions[0]):
        reject(replace(alt, revisions=(rev,) + alt.revisions[1:]))
    for offer in (*_bad_shapes(block), replace(block, natural_streams=False), replace(block, unmodified_pairs=0.0),
                  replace(block, views=((Text("Valid"),),)), replace(block, views=((1,),)),
                  replace(block, components=frozenset({Text("support")}))):
        reject(replace(alt, blocks=(offer,)))
    slot = block.slot
    for bad in (*_bad_shapes(slot), _forged(slot, role=slot.role.value),
                _forged(slot, role=str.__new__(Role, slot.role.value)), _forged(slot, index=True),
                _forged(slot, index=0), _forged(slot, index=1.0)):
        reject(replace(alt, blocks=(replace(block, slot=bad),)))
        audit, replay = _replay(roster, (Placement(bad, alt.name),), spec, False)
        assert audit.uses == replay.stage_trace == () and replay.binding_digest == ""
    for placement in _bad_shapes(assignment[0]):
        audit, replay = _replay(roster, (placement,) + assignment[1:], spec, False)
        assert audit.uses == replay.stage_trace == () and replay.binding_digest == ""


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_t19_edges_require_one_unambiguous_pair_per_relation(mode):
    class Name(str):
        pass

    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    alt = allocation._invented_lineage("ALT", (Slot(Role.CAL, 1),), spec)
    roster = replace(roster, lineages=roster.lineages + (alt,))
    pair = ("W1", "ALT")
    for invalid in (("W1", "W1"), ("W1", "absent"), ("W1", " ALT"), ("", "ALT"),
                    (Name("W1"), "ALT"), ("W1", []), (1, "ALT")):
        _invalid_input(replace(roster, incompatibility_edges=(invalid,)), assignment, spec)
        _invalid_input(replace(roster, dependencies=(DependencyEdge(*invalid, "alias"),)), assignment, spec)
    for edges in ((("W1",),), (("W1", "W2", "W3"),), (["W1", "W2"],),
                  (pair, pair), (pair, pair[::-1])):
        _invalid_input(replace(roster, incompatibility_edges=edges), assignment, spec)
    edge = DependencyEdge(*pair, "alias")
    reverse = DependencyEdge(*pair[::-1], "alias")
    for malformed in (*_bad_shapes(edge), replace(edge, reason=""), replace(edge, reason=" "),
                      replace(edge, reason=1), replace(edge, resolved=1)):
        _invalid_input(replace(roster, dependencies=(malformed,)), assignment, spec)
    for other in (edge, reverse, replace(edge, reason="ancestry"), replace(reverse, resolved=False)):
        _invalid_input(replace(roster, dependencies=(edge, other)), assignment, spec)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_t19_tuple_conflicts_bind_and_preserve_the_capacity_verdict(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    alt = allocation._invented_lineage("ALT", (Slot(Role.CAL, 1),), spec)
    roster = replace(roster, lineages=roster.lineages + (alt,))
    clean = _agree(roster, assignment, spec, True)[2]
    unused = replace(roster, incompatibility_edges=(("W1", "ALT"),))
    fixed = _agree(unused, assignment, spec, True)[2]
    assert fixed.binding_digest != clean.binding_digest
    reverse = replace(unused, incompatibility_edges=(("ALT", "W1"),))
    assert _agree(reverse, assignment, spec, True)[2] == fixed
    active = replace(roster, incompatibility_edges=(("W1", "W2"),))
    audit, report, conflict = _agree(active, assignment, spec, False)
    assert any("incompatible closed classes" in v for v in audit.violations)
    assert conflict.binding_digest not in (clean.binding_digest, fixed.binding_digest)
    assert report.certificate.kind == "HALL_CLASS_DEFICIT"
    assert oracle.oracle_verify_allocation(active, assignment, spec) == conflict


def _bad_containers(values):
    """Also catch attempts to inspect a foreign container without consuming it."""
    class Trap:
        def __iter__(self):
            raise AssertionError("noncanonical container inspected")

        __len__ = __iter__
        __getitem__ = __iter__

    class TupleSubclass(Trap, tuple):
        pass

    class FrozenSubclass(Trap, frozenset):
        pass

    items = tuple(values)
    assert items
    for once in (iter(items), (v for v in items)):
        yield once
        assert list(once) == list(items)
    yield list(items)
    yield set(items)
    yield Trap()
    if type(values) is tuple:
        yield TupleSubclass(items)
        yield frozenset(items)
    else:
        yield FrozenSubclass(items)
        yield items


def _repeat_rejection(roster, assignment, spec, *, assignment_only=False):
    def verify():
        audit = verify_allocation(roster, assignment, spec)
        assert not audit.valid and audit.violations and audit.uses == ()
        return audit

    def replay():
        result = oracle.oracle_verify_allocation(roster, assignment, spec)
        assert not result.valid and result.violations
        assert result.binding_digest == "" and result.stage_trace == ()
        return result

    def search():
        report = check_capacity_feasibility(roster, spec)
        if assignment_only:
            # Search takes no assignment. Its canonical roster verdict is unchanged.
            active = roster.incompatibility_edges == (("W1", "W2"),)
            assert report.status == ("INFEASIBLE" if active else "FEASIBLE")
        else:
            assert report.status == "INVALID_INPUT" and report.invalid_input and not report.feasible
            assert report.assignment is report.certificate is None
            assert report.audit.violations and report.audit.uses == ()
        return report

    seen = {}
    for order in ((replay, verify, search), (search, replay, verify),
                  (verify, search, replay), (replay, replay)):
        for call in order:
            result = call()
            assert result == seen.setdefault(call, result)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("right", ["ALT", "W2"], ids=["unused", "active"])
@pytest.mark.parametrize("field", [
    "incompatibility_edges", "pair", "dependencies", "lineages", "revisions", "blocks",
    "prior_exposures", "clients", "occupied", "components", "views", "view", "assignment",
    "causal_folds", "k0_split",
])
def test_t19_repeated_api_orders_never_consume_noncanonical_containers(mode, right, field):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    alt = allocation._invented_lineage("ALT", (Slot(Role.CAL, 1),), spec)
    pair = ("W1", right)
    roster = replace(roster, lineages=roster.lineages + (alt,), incompatibility_edges=(pair,))
    roster = _update(roster, "F1", prior_exposures=frozenset({"unrelated-history"}))
    row = _row(roster, "F1")
    block = _block(roster, Slot(Role.EVAL, 1))
    if field in ("causal_folds", "k0_split"):
        for bad in _bad_containers(getattr(spec, field)):
            forged = _forged(spec, **{field: bad})
            _repeat_rejection(roster, assignment, forged)
            with pytest.raises(ValueError):
                hypothetical_sizing_witness(forged)
            with pytest.raises(ValueError):
                allocation.exclusive_lower_bound(forged, mode)
        return
    if field == "assignment":
        for bad in _bad_containers(assignment):
            _repeat_rejection(roster, bad, spec, assignment_only=True)
        return
    if field == "dependencies":
        roster = replace(roster, dependencies=(DependencyEdge(*pair, "alias"),), incompatibility_edges=())
    if field in ("dependencies", "lineages", "incompatibility_edges"):
        original = getattr(roster, field)
    elif field in ("blocks", "revisions", "prior_exposures"):
        original = getattr(row, field)
    elif field == "pair":
        original = pair
    elif field == "view":
        original = block.views[0]
    else:
        original = block.revisions if field == "occupied" else getattr(block, field)
    for bad in _bad_containers(original):
        if field in ("dependencies", "lineages", "incompatibility_edges"):
            changed = replace(roster, **{field: bad})
        elif field in ("blocks", "revisions", "prior_exposures"):
            changed = _update(roster, row.name, **{field: bad})
        elif field == "pair":
            changed = replace(roster, incompatibility_edges=(bad,))
        elif field == "view":
            changed = _change(roster, block.slot, views=(bad,) + block.views[1:])
        else:
            key = "revisions" if field == "occupied" else field
            changed = _change(roster, block.slot, **{key: bad})
        _repeat_rejection(changed, assignment, spec)
        with pytest.raises(ValueError):
            turn16_bounds(changed)


def _ideal(count, spec):
    # Grant every class every possible role. Scarcity alone must still cause a STOP.
    rows = tuple(allocation._invented_lineage(f"L{i:02d}", spec.slots, spec) for i in range(count))
    return Roster(rows, isolated_fits=True, isolated_views=True, fixed_chain_settings=True, k2_sealed=True,
                  exposure_prefix_complete=True, label=HYPOTHETICAL_SIZING_WITNESS_ONLY)


_MINIMA = [
    (5, 18, 21), (6, 18, 22), (7, 19, 23), (8, 20, 24),
]


@pytest.mark.parametrize("groups,minimum_cross,minimum_strict,folds", [
    (groups, cross, strict, folds) for groups, cross, strict in _MINIMA
    for folds in permutations(range(1, groups + 1), 2)
])
@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_exact_minima_and_independent_sizing_replay(groups, minimum_cross, minimum_strict, folds, mode):
    spec = AllocationSpec(groups, mode, folds)
    roster, assignment = hypothetical_sizing_witness(spec)
    minimum = minimum_cross if mode == CROSS else minimum_strict
    assert len(roster.lineages) == minimum
    assert len(assignment) == 12 + 5 * groups
    assert sum(len(b.clients) for row in roster.lineages for b in row.blocks) == 70 + 60 * groups
    assert len(_block(roster, Slot(Role.CORRUPTION_GENERATOR, 1)).clients) == 8 * groups
    audit, report, independent = _agree(roster, assignment, spec, True)
    assert audit.valid and len(audit.uses) == minimum
    assert report.audit == audit
    assert report.minimum_cross_fit == minimum_cross
    assert report.minimum_strict == minimum_strict
    assert report.required_classes == report.usable_independent_classes == minimum
    assert report.label == roster.label == HYPOTHETICAL_SIZING_WITNESS_ONLY
    assert report.verified_real_roster is roster.verified_real_roster is False
    assert [stage.stage for stage in independent.stage_trace] == list(range(10))
    assert [len(stage.placements) for stage in independent.stage_trace] == [8, 1, 1, 1, 1] + [groups] * 5
    roles = {p.slot: p.lineage for p in assignment}
    protected = {roles[s] for s in spec.protected_slots}
    assert len(protected) == 12
    for f in range(1, groups + 1):
        ordinary = {roles[Slot(role, f)] for role in allocation.ORDINARY}
        assert len(ordinary) == 5 and ordinary.isdisjoint(protected)
    assert len({roles[Slot(r, f)] for r in allocation.CHAIN for f in spec.causal_folds}) == 6
    eval_names = {name for slot, name in roles.items() if slot.role == Role.EVAL}
    assert len(eval_names) == groups
    if mode == STRICT:
        assert eval_names.isdisjoint(name for slot, name in roles.items() if slot.role in allocation.FIT)
    evaluation = [_block(roster, Slot(Role.EVAL, f + 1)) for f in range(groups)]
    assert sum(len(b.views) for b in evaluation) == 8 * groups >= 40
    assert sum(b.natural_streams for b in evaluation) == 2 * groups >= 10
    assert all(view == ("Valid", "Scope", "Corrupt", "None") for b in evaluation for view in b.views)


@pytest.mark.parametrize("groups,strict_minimum,positions,c1", [
    (8, 24, 550, 64), (9, 25, 610, 72), (10, 26, 670, 80),
    (11, 27, 730, 88), (12, 28, 790, 96), (13, 29, 850, 104),
])
@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_turn18_synthetic_sizing(groups, strict_minimum, positions, c1, mode):
    spec = AllocationSpec(groups=groups, mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    assert roster.label == HYPOTHETICAL_SIZING_WITNESS_ONLY
    assert len(allocation.exclusive_lower_bound(spec, STRICT)) == strict_minimum == 12 + groups + 4
    assert len(allocation.exclusive_lower_bound(spec, CROSS)) == 12 + groups
    clients = [key for row in roster.lineages for block in row.blocks for key in block.clients]
    assert len(clients) == len(set(clients)) == positions == 70 + 60 * groups
    assert len(_block(roster, Slot(Role.CORRUPTION_GENERATOR, 1)).clients) == c1 == 8 * groups
    if mode == STRICT:
        assert len({p.lineage for p in assignment if p.slot.role in allocation.FIT}) == 4

    audit, _ = _replay(roster, assignment, spec, True)
    # Each slot has one offer. Bound the work directly, independent of machine speed.
    report = check_capacity_feasibility(roster, spec, max_search_nodes=len(assignment))
    assert report.status == "FEASIBLE" and report.audit == audit
    assert report.required_classes == len(roster.lineages) == len(audit.uses)
    assert report.required_classes == (strict_minimum if mode == STRICT else 12 + groups)
    assert sorted(report.assignment) == sorted(assignment)


@pytest.mark.parametrize("groups,minimum_cross,minimum_strict", _MINIMA + [(11, 23, 27), (13, 25, 29)])
@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_one_fewer_independent_class_fails_even_with_all_offers(groups, minimum_cross, minimum_strict, mode):
    spec = AllocationSpec(groups, mode)
    minimum = minimum_cross if mode == CROSS else minimum_strict
    # One injection per single-slot deletion suffices even on the dense roster.
    short = check_capacity_feasibility(_ideal(minimum - 1, spec), spec,
                                       max_search_nodes=minimum * (minimum - 1))
    assert short.status == "INFEASIBLE"
    assert short.usable_independent_classes == minimum - 1 < short.required_classes == minimum
    assert not short.feasible and short.assignment is short.audit is None
    assert short.certificate.kind == "HALL_CLASS_DEFICIT"
    assert len(short.certificate.slots) == minimum
    assert short.certificate.maximum_independent_candidates == minimum - 1
    assert tuple(s for s, _ in short.certificate.deletion_witnesses) == short.certificate.slots
    for omitted, witness in short.certificate.deletion_witnesses:
        assert {p.slot for p in witness} == set(short.certificate.slots) - {omitted}
        assert len({p.lineage for p in witness}) == len(witness) == minimum - 1


def test_cross_fit_never_licenses_global_eval_reuse_or_shared_fit_state():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    audit, _, _ = _agree(roster, assignment, replace(spec, mode=STRICT), False)
    assert any("global Eval/fit overlap" in msg for msg in audit.violations)
    for flag in ("isolated_fits", "isolated_views", "k2_sealed", "fixed_chain_settings",
                 "exposure_prefix_complete"):
        bad = replace(roster, **{flag: False})
        _agree(bad, assignment, spec, False)


def test_larger_frozen_panels_and_different_causal_folds():
    spec = AllocationSpec(7, CROSS, (7, 3), embargo_days=12, bases_per_group=11,
                          natural_per_group=3, k0_split=(1,) * 10)
    roster, assignment = hypothetical_sizing_witness(spec)
    _, report, _ = _agree(roster, assignment, spec, True)
    assert len(_block(roster, Slot(Role.CORRUPTION_GENERATOR, 1)).clients) == 77
    assert len(_block(roster, Slot(Role.D2, 1)).clients) == 28
    assert report.required_classes == 26


@pytest.mark.parametrize("groups,wins,numerator,denominator", [
    (5, 4, 6, 32), (5, 5, 1, 32), (6, 5, 7, 64), (6, 6, 1, 64), (7, 6, 8, 128),
    (7, 7, 1, 128), (8, 7, 9, 256), (8, 8, 1, 256),
])
def test_inclusive_fair_sign_tails(groups, wins, numerator, denominator):
    p = fair_sign_tail(wins, groups)
    assert type(p) is Fraction
    assert p == Fraction(numerator, denominator)
    assert fair_sign_tail(0, groups) == 1


def test_fcc_two_alternative_necessary_bounds_and_exhaustive_static_counts():
    roster = fcc_static_roster()
    assert len(roster.lineages) == 12
    assert {r.name for r in roster.lineages if r.quarantined} == {"region_08"}
    assert roster.incompatibility_edges == (
        ("region_01", "region_08"), ("region_04", "region_08"), ("region_07", "region_12"))
    names = {r.name for r in roster.lineages}
    counts = []
    for universe in (names, names - {"region_08"}):
        counts.append([sum(all(not {a, b} <= set(subset) for a, b in roster.incompatibility_edges)
                           for subset in combinations(universe, k)) for k in range(len(universe) + 1)])
    assert sum(counts[0]) == 1920
    assert (counts[0][5], counts[1][5]) == (483, 378)
    assert counts[1][7:] == [204, 81, 19, 2, 0]
    assert all(max(i for i, n in enumerate(c) if n) == 10 for c in counts)
    for graph in (roster, _update(roster, "region_08", quarantined=False)):
        first, second = turn16_bounds(graph)
        assert first.impossible and second.impossible
        assert first.usable_independent_classes == second.usable_independent_classes == 10
        assert first.required_classes == 11 and second.required_classes == 12
        assert sum(s.role == Role.EVAL for s in first.slots) == 5
        assert sum(s.role == Role.EVAL for s in second.slots) == 1
        assert sum(s.role == Role.K0_WITNESS_GROUP for s in second.slots) == 3
        assert sum(s.role == Role.K2_FRESH_UTILITY for s in second.slots) == 2
        assert all(sum(s.role == Role.TRANSITION_NEUTRAL_RESERVE for s in b.slots) == 2
                   for b in (first, second))


@pytest.mark.parametrize("count", [8, 9, 10])
@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_even_perfect_nominees_fail_and_core_is_inclusion_minimal(count, mode):
    spec = AllocationSpec(mode=mode)
    roster = _ideal(count, spec)
    single = turn16_bounds(roster)[1]
    assert single.usable_independent_classes == count < single.required_classes == 12
    report = check_capacity_feasibility(roster, spec)
    assert report.usable_independent_classes == count and not report.feasible
    core = report.certificate
    assert core.kind == "HALL_CLASS_DEFICIT"
    assert core.maximum_independent_candidates == core.maximum_fillable_slots == count
    assert len(core.slots) == count + 1 and all(s.protected for s in core.slots)
    # Every one-slot deletion admits a concrete injection into the offered classes.
    assert tuple(s for s, _ in core.deletion_witnesses) == core.slots
    for omitted, witness in core.deletion_witnesses:
        assert {p.slot for p in witness} == set(core.slots) - {omitted}
        assert len(witness) == len({p.lineage for p in witness}) == count
        assert all(p.slot in {b.slot for b in _row(roster, p.lineage).blocks} for p in witness)
        partial, independent = _replay(roster, witness, spec, False)
        missing = set(spec.slots) - {p.slot for p in witness}
        assert partial.violations == independent.violations == tuple(
            f"{slot}: missing slot" for slot in sorted(missing))


@pytest.mark.parametrize("excluded", ["rejected", "quarantined"])
def test_transitive_closure_includes_rejected_and_quarantined_bridges(excluded):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    chain = ("W1", "W2", "W3", "T1", "T2", "I1", "R1", "U1", "U2")
    reasons = ("ancestry", "alias", "shared-template", "shared-author", "near-clone",
               "build", "shared-harness", "inherited-obligation")
    edges = tuple(DependencyEdge(x, y, r) for x, y, r in zip(chain, chain[1:], reasons))
    roster = replace(_update(roster, "T2", **{excluded: True}), dependencies=edges)
    _, report, _ = _agree(roster, assignment, spec, False)
    assert tuple(sorted(chain)) in report.closed_classes
    assert report.excluded_classes == (min(chain),)
    assert report.usable_independent_classes == len(roster.lineages) - len(chain)
    assert report == check_capacity_feasibility(replace(roster, dependencies=edges[::-1]), spec)


def test_unresolved_edge_internal_conflict_or_missing_ancestry_quarantines_whole_class():
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    edge = DependencyEdge("T1", "T2", "alias")
    for bad in (replace(roster, dependencies=(replace(edge, resolved=False),)),
                replace(roster, dependencies=(edge,), incompatibility_edges=(("T2", "T1"),))):
        assert _agree(bad, assignment, spec, False)[1].excluded_classes == ("T1",)
    old, new = _row(roster, "T1").revisions
    # Contradictory release dates invalidate T1's manifest. A short chain on
    # an alias with no client claims only excludes the class.
    contradictory = Lineage("X", (old, replace(new, day=new.day + 1)), ())
    bad = replace(roster, lineages=roster.lineages + (contradictory,))
    assert _invalid_input(bad, assignment, spec)[1].excluded_classes == ("T1",)
    incomplete = Lineage("X", (Revision("child", new.day + 1, new.key),), ())
    bad = replace(roster, lineages=roster.lineages + (incomplete,))
    assert _agree(bad, assignment, spec, False)[1].excluded_classes == ("T1",)


@pytest.mark.parametrize("names,message", [
    (("I1", "R1"), "protected class reused"),
    (("T1", "P1"), "protected class reused"),
    (("P1", "P2"), "protected class reused"),
    (("T2", "P2"), "protected class reused"),
    (("C1", "F3"), "protected class reused"),
    (("U1", "F6"), "protected class reused"),
    (("F1", "F2"), "within-fold overlap"),
    (("F1", "F4"), "repeated Eval class"),
])
def test_alias_cannot_bypass_non_crossing(names, message):
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    bad = replace(roster, dependencies=(DependencyEdge(*names, "alias"),))
    audit, _, _ = _agree(bad, assignment, spec, False)
    assert any(message in v for v in audit.violations)


def test_two_disjoint_paid_histories_are_required_even_when_each_fold_is_clean():
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    wrong = replace(spec, causal_folds=(1, 2))
    audit, report, _ = _agree(roster, assignment, wrong, False)
    assert any("causal chain histories overlap" in v for v in audit.violations)
    core = report.certificate
    assert len(core.slots) == 2 and core.maximum_independent_candidates == 1
    assert all(s.role in (Role.D1, Role.D2) for s in core.slots)


@pytest.mark.parametrize("role", list(Role))
def test_each_native_block_is_indivisible_and_mandatory(role):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(role, 1)
    old = _block(roster, slot)
    bad = _change(roster, slot, clients=old.clients[:-1])
    if len(old.clients) == len(old.revisions) == 2:
        # One client cannot occupy both releases. Test the quota separately
        # with a valid manifest and one extra native position.
        _assert_global_rejection(bad, assignment, spec, "INCONSISTENT_CLIENT_PROVENANCE")
        bad = _change(roster, slot, clients=old.clients + ("extra",))
    audit, report, _ = _agree(bad, assignment, spec, False)
    assert any("native client quota" in v for v in audit.violations)
    assert report.usable_independent_classes == report.required_classes
    assert not report.feasible and report.certificate.slots == (slot,)
    assert report.certificate.maximum_independent_candidates == 0


def test_replay_rejects_bad_denominators_repeated_clients_and_forged_slots():
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.EVAL, 3)
    block = _block(roster, slot)
    for changes in (
        {"views": block.views[1:]}, {"views": (("None",) * 4,) + block.views[1:]},
        {"natural_streams": 1},
    ):
        _agree(_change(roster, slot, **changes), assignment, spec, False)
    for changes in (
        {"clients": block.clients[:1] * 10},
        {"clients": "abcdefghij"}, {"components": frozenset()},
        {"revisions": ("absent",)}, {"revisions": block.revisions[::-1]},
        {"revisions": ([],)}, {"clients": ([],) + block.clients[1:]},
    ):
        bad = _change(roster, slot, **changes)
        _invalid_input(bad, assignment, spec)
    bad = _change(roster, Slot(Role.K0_WITNESS_GROUP, 2), unmodified_pairs=0)
    _agree(bad, assignment, spec, False)
    invalid = (assignment[1:], assignment + assignment[:1],
               (Placement(slot, "no-such-name"),) + assignment,
               (Placement(Slot(Role.EVAL, 6), "F1"),) + assignment)
    for attempt in invalid:
        _replay(roster, attempt, spec, False)


@pytest.mark.parametrize("key", ["full-root", "support", "auxiliary", "failed-probe"])
def test_global_exposure_prefix_including_excluded_rows_and_aliases(key):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    history = frozenset({key})
    spare = Lineage("X", (Revision("x", 1, None), Revision("y", 2, "x")), (),
                    prior_exposures=history)
    alias = replace(roster, lineages=roster.lineages + (spare,),
                    dependencies=(DependencyEdge("U2", "X", "alias"),))
    audit, _, _ = _agree(alias, assignment, spec, False)
    assert any("first use lost" in v for v in audit.violations)
    rejected = replace(roster, lineages=roster.lineages + (replace(spare, rejected=True),))
    for role in (Role.K2_FRESH_UTILITY, Role.EVAL):
        bad = _change(rejected, Slot(role, 1), components=history)
        audit, _, _ = _agree(bad, assignment, spec, False)
        assert any("prior root" in v for v in audit.violations)


@pytest.mark.parametrize("pair", [
    (Slot(Role.K2_FRESH_UTILITY, 1), Slot(Role.K2_FRESH_UTILITY, 2)),
    (Slot(Role.EVAL, 5), Slot(Role.D2, 2)),
    (Slot(Role.D1, 1), Slot(Role.D2, 4)),
    (Slot(Role.K0_WITNESS_GROUP, 1), Slot(Role.EVAL, 1)),
])
@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_overlap_certificate_distinguishes_frozen_eval_claims_from_pair_conflicts(pair, mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    a, b = pair
    client = _block(roster, a).clients[0]
    conflict = _change(roster, b, clients=(client,) + _block(roster, b).clients[1:])
    _assert_global_rejection(conflict, assignment, spec, f"AMBIGUOUS_CLIENT_OWNERSHIP: {client}")

    bad = _change(roster, a, components=_block(roster, b).components)
    audit, report, _ = _agree(bad, assignment, spec, False)
    assert any("dependency overlap" in v for v in audit.violations)
    core = report.certificate
    if Role.EVAL in (a.role, b.role):
        assert core.kind == "HALL_CLASS_DEFICIT"
        assert core.slots == tuple(s for s in pair if s.role != Role.EVAL)
        assert core.maximum_independent_candidates == core.maximum_fillable_slots == 0
    else:
        assert core.kind == "SIMULTANEOUS_SLOT_DEFICIT"
        assert set(core.slots) == set(pair)
        assert core.maximum_independent_candidates == 2 and core.maximum_fillable_slots == 1


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_r40_p0_03_rejects_future_eval_revision_in_training_components(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = _block(roster, Slot(Role.D1, 1))
    evaluation = _block(roster, Slot(Role.EVAL, 2))
    key = "F2/Eval[2]/r0"
    assert d1 in _row(roster, "F2" if mode == CROSS else "F6").blocks
    assert (d1.last_input_day, d1.decision_day) == (277, 280)
    assert evaluation.revisions[0] == key
    assert next(r.day for r in _row(roster, "F2").revisions if r.key == key) == 408

    bad = _change(roster, d1.slot, components=d1.components | {key})
    audit, report, _ = _invalid_input(bad, assignment, spec)
    assert any("CROSS_FIELD_REVISION_OR_CLIENT_ID_IN_COMPONENTS" in v and key in v
               for v in audit.violations)
    assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v and key in v for v in audit.violations)
    assert report.audit.violations == audit.violations


@pytest.mark.parametrize("source,field,future", [
    (Slot(Role.D1, 1), "clients", False),
    (Slot(Role.D1, 1), "revisions", False),
    (Slot(Role.CAL, 1), "revisions", False),
    (Slot(Role.EVAL, 2), "clients", False),
    (Slot(Role.D2, 1), "revisions", True),
])
def test_components_cannot_relabel_clients_or_revisions(source, field, future):
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = _block(roster, Slot(Role.D1, 1))
    key = getattr(_block(roster, source), field)[0]
    bad = _change(roster, d1.slot, components=d1.components | {key})
    audit, _, _ = _invalid_input(bad, assignment, spec)
    assert any("CROSS_FIELD_REVISION_OR_CLIENT_ID_IN_COMPONENTS" in v and key in v
               for v in audit.violations)
    assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v for v in audit.violations) is future


@pytest.mark.parametrize("excluded", ["rejected", "quarantined"])
@pytest.mark.parametrize("source,target", [
    ("client", "components"), ("component", "clients"), ("ancestor", "components"),
    ("ancestor", "clients"), ("held-out", "components"), ("held-out", "clients"),
])
def test_namespace_includes_excluded_offers_and_unoccupied_ancestors(excluded, source, target):
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = _block(roster, Slot(Role.D1, 1))
    spare = allocation._invented_lineage("X", (Slot(Role.EVAL, 1),), spec)
    offer = spare.blocks[0]
    # The Eval releases predate D1, so only their held-out role forbids their use as inputs.
    revisions = (Revision("ancestor", 0, None), Revision(offer.revisions[0], 1, "ancestor"),
                 Revision(offer.revisions[1], 2, offer.revisions[0]))
    spare = replace(spare, revisions=revisions, **{excluded: True})
    key = {"client": offer.clients[0], "component": next(iter(offer.components)),
           "ancestor": revisions[0].key, "held-out": revisions[1].key}[source]
    changes = ({"clients": (key,) + d1.clients[1:]} if target == "clients"
               else {"components": d1.components | {key}})
    modified = _change(roster, d1.slot, **changes)
    bad = replace(modified, lineages=modified.lineages + (spare,))
    audit, report, _ = _invalid_input(bad, assignment, spec)
    assert any("CROSS_FIELD" in v and key in v for v in audit.violations)
    if source == "held-out":
        assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v for v in audit.violations)
    assert report == check_capacity_feasibility(replace(bad, lineages=bad.lineages[::-1]), spec)


def test_cross_field_collision_on_an_unused_offer_invalidates_the_namespace():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("X", (Slot(Role.CAL, 1),), spec)
    offer = spare.blocks[0]
    ambiguous = replace(offer, components=offer.components | {offer.clients[0]})
    bad = replace(roster, lineages=roster.lineages + (replace(spare, blocks=(ambiguous,)),))
    audit, _, _ = _invalid_input(bad, assignment, spec)
    assert any("CROSS_FIELD" in v and offer.clients[0] in v for v in audit.violations)


def test_prior_exposure_of_an_occupied_revision_is_global():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    release = _block(roster, Slot(Role.EVAL, 2)).revisions[0]
    bad = _update(roster, "W1", prior_exposures=frozenset({release}))
    audit, _, _ = _agree(bad, assignment, spec, False)
    assert any("Eval[2]" in v and "prior root" in v for v in audit.violations)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("slot", AllocationSpec().slots, ids=str)
@pytest.mark.parametrize("target,source", [
    ("clients", "revisions"), ("clients", "components"),
    ("components", "revisions"), ("components", "clients"), ("components", "ancestor"),
])
def test_r40_cross_field_mutations_on_every_default_slot(mode, slot, target, source):
    # Five distinct collisions per slot across 37 slots and two modes.
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    block = _block(roster, slot)
    key = (_row(roster, "U1").revisions[0].key if source == "ancestor"
           else next(iter(getattr(block, source))))
    values = (key,) + block.clients[1:] if target == "clients" else block.components | {key}
    bad = _change(roster, slot, **{target: values})
    audit, report, _ = _invalid_input(bad, assignment, spec)
    assert report.assignment is report.certificate is None
    for result in (audit, report.audit):
        assert any("CROSS_FIELD" in msg and key in msg for msg in result.violations)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("target", ["components", "clients", "revisions", "declared", "parent"])
@pytest.mark.parametrize("owner", ["selected", "unused", "rejected", "quarantined"])
def test_lineage_names_are_reserved_before_exclusions(mode, target, owner):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    if owner == "selected":
        slot = Slot(Role.D1 if target == "clients" else Role.K0_WITNESS_GROUP, 1)
        row = _row(roster, next(p.lineage for p in assignment if p.slot == slot))
    else:
        slot = Slot(Role.D1, 1)
        row = allocation._invented_lineage("unused", (slot,), spec)
        row = replace(row, rejected=owner == "rejected", quarantined=owner == "quarantined")
        roster = replace(roster, lineages=roster.lineages + (row,))
    name = "U1" if target == "clients" else "F1"
    if target in ("declared", "parent"):
        first, *rest = row.revisions
        revisions = (replace(first, parent=name), *rest)
        if target == "declared":
            revisions = (Revision(name, 0, None), *revisions)
        bad = _update(roster, row.name, revisions=revisions)
    else:
        def collide(block):
            if block.slot != slot:
                return block
            values = (block.components | {name} if target == "components"
                      else (name,) + getattr(block, target)[1:])
            return replace(block, **{target: values})

        bad = _update(roster, row.name, blocks=tuple(map(collide, row.blocks)))
    audit, report, independent = _invalid_input(bad, assignment, spec)
    assert report.certificate is None
    for result in (audit, report.audit, independent):
        assert any("CROSS_FIELD_LINEAGE_NAME_COLLISION" in v for v in result.violations)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_excluded_name_and_parent_only_keys_remain_reserved(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.K0_WITNESS_GROUP, 1)
    block = _block(roster, slot)
    spare = Lineage("unused", (Revision("orphan", 1, "unknown parent"),), (), rejected=True)
    roster = replace(roster, lineages=roster.lineages + (spare,))
    for key in (spare.name, "unknown parent"):
        bad = _change(roster, slot, components=block.components | {key})
        _, report, _ = _invalid_input(bad, assignment, spec)
        assert any("CROSS_FIELD" in v and key in v for v in report.audit.violations)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("field", ["components", "clients", "revisions"])
@pytest.mark.parametrize("invalid", ["", " ", " padded", "trailing "])
def test_invalid_identifiers_on_excluded_unused_offers_fail_closed(mode, field, invalid):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("unused", (Slot(Role.CAL, 1),), spec)
    values = frozenset({invalid}) if field == "components" else (invalid,)
    spare = replace(spare, rejected=True, blocks=(replace(spare.blocks[0], **{field: values}),))
    _, report, _ = _invalid_input(replace(roster, lineages=roster.lineages + (spare,)), assignment, spec)
    assert any("invalid ledger or identifier" in v for v in report.audit.violations)


_EXPOSURE_SOURCES = ("W1", "rejected", "quarantined", "invalid")
_FIRST_USE_LOST = "first use lost in closed lineage"
_PRIOR_EXPOSURE = "prior root, support or auxiliary exposure"


def _record_exposure(roster, source, key):
    history = frozenset({key})
    if source == "W1":
        return _update(roster, source, prior_exposures=history)
    revisions = (Revision("X/old", 1, None), Revision("X/new", 2, "X/old"))
    spare = Lineage("X", revisions[:1] if source == "invalid" else revisions, (),
                    rejected=source == "rejected", quarantined=source == "quarantined",
                    prior_exposures=history)
    return replace(roster, lineages=roster.lineages + (spare,))


def _assert_exposure_rejected(roster, assignment, spec, slot, *messages):
    name = next(p.lineage for p in assignment if p.slot == slot)
    audit, report, _ = _agree(roster, assignment, spec, False)
    assert set(audit.violations) == {f"{slot} {name}: {message}" for message in messages}
    assert report.assignment is report.audit is None
    assert report.certificate.kind == "HALL_CLASS_DEFICIT"
    assert report.certificate.slots == (slot,)
    assert report.certificate.candidate_classes == ()
    assert report.certificate.maximum_independent_candidates == 0


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("source", _EXPOSURE_SOURCES)
@pytest.mark.parametrize("suffix", ["/ancestor", ""], ids=["ancestor", "name"])
def test_r41_p0_01_global_k2_ancestor_or_name_exposure(mode, index, source, suffix):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.K2_FRESH_UTILITY, index)
    bad = _record_exposure(roster, source, f"U{index}{suffix}")
    _assert_exposure_rejected(bad, assignment, spec, slot, _FIRST_USE_LOST, _PRIOR_EXPOSURE)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("source", _EXPOSURE_SOURCES)
@pytest.mark.parametrize("key", ["UtilityAlias", "UtilityAlias/ancestor"])
def test_global_exposure_of_merged_k2_alias_or_its_ancestor(mode, index, source, key):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.K2_FRESH_UTILITY, index)
    # This member sorts after the selected row and offers no blocks of its own.
    alias = Lineage("UtilityAlias", (Revision("UtilityAlias/ancestor", 0, None),
                                     Revision("UtilityAlias/new", 1, "UtilityAlias/ancestor")), ())
    merged = replace(roster, lineages=roster.lineages + (alias,),
                     dependencies=(DependencyEdge(f"U{index}", alias.name, "alias"),))
    _agree(merged, assignment, spec, True)
    bad = _record_exposure(merged, source, key)
    _assert_exposure_rejected(bad, assignment, spec, slot, _FIRST_USE_LOST, _PRIOR_EXPOSURE)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("source", _EXPOSURE_SOURCES)
@pytest.mark.parametrize("owner", ["selected", "alias"])
@pytest.mark.parametrize("field", ["clients", "components", "revisions"])
def test_global_exposure_of_unselected_k2_class_offer(mode, index, source, owner, field):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    name = f"U{index}"
    slot = Slot(Role.K2_FRESH_UTILITY, index)
    unused = Slot(Role.CAL, 1)
    if owner == "selected":
        row = allocation._invented_lineage(name, (slot, unused), spec)
        roster = _update(roster, name, revisions=row.revisions, blocks=row.blocks)
    else:
        row = allocation._invented_lineage("Alias", (unused,), spec)
        roster = replace(roster, lineages=roster.lineages + (row,),
                         dependencies=(DependencyEdge(name, row.name, "alias"),))
    offer = next(block for block in row.blocks if block.slot == unused)
    key = next(iter(getattr(offer, field)))
    _agree(roster, assignment, spec, True)
    bad = _record_exposure(roster, source, key)
    messages = (_FIRST_USE_LOST, _PRIOR_EXPOSURE) if field == "revisions" else (_FIRST_USE_LOST,)
    _assert_exposure_rejected(bad, assignment, spec, slot, *messages)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("source", _EXPOSURE_SOURCES)
@pytest.mark.parametrize("slot", [
    s for s in AllocationSpec().slots
    if (s.protected and s.role != Role.K2_FRESH_UTILITY) or s.role == Role.EVAL
], ids=str)
@pytest.mark.parametrize("target", ["ancestor", "name", "revision"])
def test_global_exposure_of_eval_or_other_protected_class(mode, source, slot, target):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    name = next(p.lineage for p in assignment if p.slot == slot)
    first, *rest = _row(roster, name).revisions
    ancestor = Revision(f"{name}/ancestor", 0, None)
    roster = _update(roster, name, revisions=(ancestor, replace(first, parent=ancestor.key), *rest))
    _agree(roster, assignment, spec, True)
    key = {"ancestor": ancestor.key, "name": name, "revision": _block(roster, slot).revisions[0]}[target]
    bad = _record_exposure(roster, source, key)
    _assert_exposure_rejected(bad, assignment, spec, slot, _PRIOR_EXPOSURE)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("source", _EXPOSURE_SOURCES)
def test_unrelated_global_exposure_preserves_the_witness(mode, source):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    clean = _record_exposure(roster, source, "unrelated-historical-key")
    audit, report, _ = _agree(clean, assignment, spec, True)
    assert report.audit == audit and report.certificate is None
    assert report.excluded_classes == (() if source == "W1" else ("X",))


def _shuffled(roster, assignment):
    random = Random(42)
    rows = [replace(row, blocks=row.blocks[::-1]) for row in roster.lineages]
    placements = list(assignment)
    random.shuffle(rows)
    random.shuffle(placements)
    return replace(roster, lineages=tuple(rows)), tuple(placements)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_chronological_trace_and_symmetric_pairs_ignore_input_order(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    roster = _record_exposure(roster, "rejected", "historical")
    alias = allocation._invented_lineage("ALT", (Slot(Role.CAL, 1),), spec)
    roster = replace(roster, lineages=roster.lineages + (alias,),
                     dependencies=(DependencyEdge(alias.name, "U1", "alias"),))
    results = _agree(roster, assignment, spec, True)
    assert results == _agree(*_shuffled(roster, assignment), spec, True)
    reversed_roster = replace(roster, lineages=roster.lineages[::-1],
                              dependencies=(DependencyEdge("U1", alias.name, "alias"),))
    assert results == _agree(reversed_roster, assignment[::-1], spec, True)
    graph = allocation._Graph(roster)
    for p, q in combinations(assignment, 2):
        assert tuple(allocation._pair_errors(p, q, graph, spec)) == ()
        assert tuple(allocation._pair_errors(q, p, graph, spec)) == ()

    trace = results[2].stage_trace
    assert [stage.placements[0].lineage for stage in trace[1:5]] == ["P1", "U1", "U2", "P2"]
    for stage, role in zip(trace[5:], (Role.CAL, Role.NESTED_TUNING, Role.D1, Role.D2, Role.EVAL)):
        assert {p.slot.role for p in stage.placements} == {role}
    disclosed = {"historical"}
    for stage in trace:
        assert stage.exposed_before == len(disclosed)
        for p in stage.placements:
            block = next(b for b in _row(roster, p.lineage).blocks if b.slot == p.slot)
            disclosed.update(block.clients + block.revisions)
            disclosed.update(block.components)
            disclosed.add(p.lineage)
            if p.lineage == "U1":
                disclosed.add(alias.name)
        assert stage.exposed_after == len(disclosed)
    assert disclosed.isdisjoint(alias.blocks[0].clients)


def test_oracle_binding_distinguishes_design_history_manifests_and_schedule():
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.K0_WITNESS_GROUP, 1)
    spare = allocation._invented_lineage("alternate", (slot,), spec)
    roster = replace(roster, lineages=roster.lineages + (spare,))
    alternate = tuple(Placement(slot, spare.name) if p.slot == slot else p for p in assignment)
    # Keep the exposure count fixed while changing the actual declared history.
    cases = [
        (roster, assignment, spec), (roster, alternate, spec),
        (replace(roster, label="another arena"), assignment, spec),
        (_update(roster, spare.name, rejected=True), assignment, spec),
        (_update(roster, spare.name, prior_exposures=frozenset({"old"})), assignment, spec),
        (_update(roster, spare.name, prior_exposures=frozenset({"other"})), assignment, spec),
        (_update(roster, spare.name, blocks=()), assignment, spec),
        (replace(roster, dependencies=(DependencyEdge(spare.name, "W1", "alias"),)), assignment, spec),
        (replace(roster, incompatibility_edges=((spare.name, "W1"),)), assignment, spec),
        (roster, assignment, replace(spec, mode=CROSS)),
        (roster, assignment, replace(spec, causal_folds=spec.causal_folds[::-1])),
        (roster, assignment, replace(spec, embargo_days=0)),
    ]
    digests = [_agree(r, a, s, True)[2].binding_digest for r, a, s in cases]
    for other in (replace(spec, groups=6), replace(spec, k0_split=(3, 3, 4))):
        digests.append(_agree(roster, assignment, other, False)[2].binding_digest)
    assert all(len(bytes.fromhex(digest)) == 32 for digest in digests)
    assert len(set(digests)) == len(digests)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("field", ["clients", "components", "revisions"])
@pytest.mark.parametrize("early,late", [("P1", "U1"), ("P1", "U2"), ("U1", "U2")])
def test_r42_scheduling_a_recorded_identifier_never_restores_first_use(mode, alias, field, early, late):
    # The 24 Turn 17 client/component cases plus 12 revision cases.
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    selected = {p.lineage: p for p in assignment if p.slot.protected}
    p, q = selected[early], selected[late]
    spare = Slot(Role.TRANSITION_NEUTRAL_RESERVE, 1)
    row = allocation._invented_lineage("ALT" if alias else late,
                                       (spare,) if alias else (spare, q.slot), spec)
    unused = row.blocks[0]
    block = _block(roster, p.slot)
    key = next(iter(getattr(unused, field)))
    if field == "clients":
        changed = replace(block, clients=(key,) + block.clients[1:])
    elif field == "components":
        changed = replace(block, components=block.components | {key})
    else:
        # The later offer stays locally bound in the clean and recorded controls.
        # Claiming its release from a distinct class leaves the earlier offer unbound.
        changed = replace(block, revisions=block.revisions[:-1] + (key,))
    if alias:
        roster = replace(roster, lineages=roster.lineages + (row,),
                         dependencies=(DependencyEdge(late, row.name, "alias"),))
    else:
        roster = _update(roster, late, revisions=row.revisions, blocks=row.blocks)

    _agree(roster, assignment, spec, True)
    recorded = _update(roster, early, prior_exposures=frozenset({key}))
    audit, _, _ = _agree(recorded, assignment, spec, False)
    assert f"{q.slot} {late}: {_FIRST_USE_LOST}" in audit.violations
    scheduled = _update(roster, early, blocks=(changed,))
    if field == "components":
        results = _agree(scheduled, assignment, spec, False)
        assert results == _agree(*_shuffled(scheduled, assignment), spec, False)
    else:
        results = _invalid_input(scheduled, assignment, spec)
        assert results == _invalid_input(*_shuffled(scheduled, assignment), spec)
    audit, report, independent = results
    reason = "scheduled earlier exposure of protected K2 class"
    if field == "components":
        assert len(audit.violations) == 1 and reason in audit.violations[0]
        assert any(str(q.slot) in v and "first use lost" in v for v in independent.violations)
        assert report.certificate.kind == "SIMULTANEOUS_SLOT_DEFICIT"
        assert set(report.certificate.slots) == {p.slot, q.slot}
    else:
        error = "AMBIGUOUS_CLIENT_OWNERSHIP" if field == "clients" else "INCONSISTENT_CLIENT_PROVENANCE"
        assert report.certificate is None
        for result in (audit, report.audit, independent):
            assert any(error in v for v in result.violations)
    # Check pairwise freshness even when the roster already failed before search.
    graph = allocation._Graph(scheduled)
    search = allocation._Search(graph, scheduled, spec)
    for a, b in ((p, q), (q, p)):
        assert tuple(allocation._pair_errors(a, b, graph, spec)) == (reason,)
        assert not search.compatible(a, b)
    assert search.compatibility == {tuple(sorted((p, q))): False}


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_unused_earlier_offer_does_not_create_scheduled_exposure(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = Slot(Role.TRANSITION_NEUTRAL_RESERVE, 1)
    row = allocation._invented_lineage("P1", (spare, _row(roster, "P1").blocks[0].slot), spec)
    unused, paid = row.blocks
    later = _row(roster, "U1").blocks[0]
    # P1 may offer the same native positions at two different decision times.
    # Only its unused alternative shares support with the selected K2 block.
    paid = replace(paid, clients=unused.clients, revisions=unused.revisions)
    unused = replace(unused, components=unused.components | later.components)
    clean = _update(roster, "P1", revisions=row.revisions, blocks=(unused, paid))
    _agree(clean, assignment, spec, True)
    exposed = _change(clean, paid.slot, components=paid.components | later.components)
    audit, _, _ = _agree(exposed, assignment, spec, False)
    assert any("scheduled earlier exposure of protected K2 class" in v for v in audit.violations)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_unused_earlier_alias_does_not_expose_a_later_k2_spare(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    reserve = Role.TRANSITION_NEUTRAL_RESERVE
    earlier = allocation._invented_lineage("SPARE", (Slot(reserve, 2),), spec)
    later = allocation._invented_lineage("ALT", (Slot(reserve, 1),), spec)
    shared = replace(earlier.blocks[0], components=later.blocks[0].components)
    edges = (DependencyEdge("P1", earlier.name, "alias"), DependencyEdge("U1", later.name, "alias"))
    clean = replace(roster, lineages=roster.lineages + (replace(earlier, blocks=(shared,)), later),
                    dependencies=edges)
    _agree(clean, assignment, spec, True)
    paid = _row(clean, "P1").blocks[0]
    exposed = _change(clean, paid.slot, components=paid.components | shared.components)
    audit, _, _ = _agree(exposed, assignment, spec, False)
    assert any("scheduled earlier exposure of protected K2 class" in v for v in audit.violations)


def _dormant_eval(spec, alias):
    """Turn 18's two clean controls, preserving all selected cross-fit offers."""
    roster, assignment = hypothetical_sizing_witness(spec)
    selected = Slot(Role.EVAL, 1 if alias else 2)
    unused = Slot(Role.EVAL, 2 if alias else 1)
    if alias:
        row = allocation._invented_lineage("ALT", (unused,), spec)
        roster = replace(roster, lineages=roster.lineages + (row,),
                         dependencies=(DependencyEdge("F1", row.name, "alias"),))
    else:
        slots = tuple(b.slot for b in _row(roster, "F2").blocks) + (unused,)
        row = allocation._invented_lineage("F2", slots, spec)
        roster = _update(roster, row.name, revisions=row.revisions, blocks=row.blocks)
    return roster, assignment, selected, next(b for b in row.blocks if b.slot == unused)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("alias", [False, True], ids=["same-row", "merged-alias"])
@pytest.mark.parametrize("field", ["clients", "components", "revisions"])
def test_t18_p0_01_prior_only_dormant_eval_exposure(mode, alias, field):
    spec = AllocationSpec(mode=mode)
    roster, assignment, selected, dormant = _dormant_eval(spec, alias)
    _agree(roster, assignment, spec, True)
    key = next(iter(getattr(dormant, field)))
    recorded = _record_exposure(roster, "W1", key)
    audit, report, independent = _agree(recorded, assignment, spec, False)
    assert audit.violations == (f"{selected} F{selected.index}: {_PRIOR_EXPOSURE}",)
    assert report.certificate.slots == (selected,)
    assert any(str(selected) in msg and "prior class exposure" in msg for msg in independent.violations)
    reversed_roster = replace(recorded, lineages=tuple(
        replace(row, blocks=row.blocks[::-1]) for row in recorded.lineages[::-1]))
    assert _agree(reversed_roster, assignment[::-1], spec, False) == (audit, report, independent)

    if field != "revisions":
        # Scheduling the claim instead must still invalidate the non-Eval offer.
        early = _row(roster, "W1").blocks[0]
        values = (key,) + early.clients[1:] if field == "clients" else early.components | {key}
        scheduled = _change(roster, early.slot, **{field: values})
        if field == "clients":
            _assert_global_rejection(scheduled, assignment, spec, f"AMBIGUOUS_CLIENT_OWNERSHIP: {key}")
        else:
            _, report, _ = _agree(scheduled, assignment, spec, False)
            assert report.certificate.slots == (early.slot,)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("alias", [False, True])
def test_contaminated_eval_class_can_be_replaced(mode, alias):
    spec = AllocationSpec(mode=mode)
    roster, assignment, selected, dormant = _dormant_eval(spec, alias)
    roster = _record_exposure(roster, "W1", dormant.clients[0])
    replacement = allocation._invented_lineage("REPLACEMENT", (selected,), spec)
    roster = replace(roster, lineages=roster.lineages + (replacement,))
    _replay(roster, assignment, spec, False)
    report = check_capacity_feasibility(roster, spec)
    assert report.status == "FEASIBLE" and report.certificate is None
    assert Placement(selected, replacement.name) in report.assignment
    _replay(roster, report.assignment, spec, True)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("excluded", ["rejected", "quarantined"])
def test_excluded_bridge_preserves_dormant_eval_claims_and_history(mode, excluded):
    spec = AllocationSpec(mode=mode)
    roster, assignment, selected, dormant = _dormant_eval(spec, alias=True)
    bridge = allocation._invented_lineage("BRIDGE", (Slot(Role.EVAL, 3),), spec)
    bridge = replace(bridge, **{excluded: True})
    edges = (DependencyEdge("X", "BRIDGE", "alias"), DependencyEdge("BRIDGE", "Y", "alias"))
    others = tuple(allocation._invented_lineage(name, (Slot(Role.CAL, 1),), spec)
                   for name in ("X", "Y"))
    roster = replace(roster, lineages=roster.lineages + others + (bridge,),
                     dependencies=roster.dependencies + edges)
    _, report, _ = _agree(roster, assignment, spec, True)
    assert ("BRIDGE", "X", "Y") in report.closed_classes
    assert report.excluded_classes == ("BRIDGE",)
    # Exclusion already bars selection, so inspect the frozen sets directly.
    expected = {"BRIDGE", "X", "Y", *bridge.blocks[0].clients, *bridge.blocks[0].components}
    expected.update(r.key for row in (*others, bridge) for r in row.revisions)
    assert allocation._Graph(roster).eval_ownership["BRIDGE"] == expected
    assert oracle._Declarations(roster, spec, []).eval_ownership["BRIDGE"] == expected

    recorded = _update(roster, bridge.name, prior_exposures=dormant.components)
    _assert_exposure_rejected(recorded, assignment, spec, selected, _PRIOR_EXPOSURE)
    early = _row(roster, "W1").blocks[0]
    scheduled = _change(roster, early.slot, components=early.components | bridge.blocks[0].components)
    _, report, _ = _agree(scheduled, assignment, spec, False)
    assert report.certificate.slots == (early.slot,)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_dormant_non_eval_claims_are_outside_eval_history(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("ALT", (Slot(Role.CAL, 1),), spec)
    roster = replace(roster, lineages=roster.lineages + (spare,),
                     dependencies=(DependencyEdge("F1", spare.name, "alias"),))
    block = spare.blocks[0]
    clean = _update(roster, "W1", prior_exposures=block.components.union(block.clients))
    _agree(clean, assignment, spec, True)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("state", ["unused", "alias", "rejected", "quarantined"])
@pytest.mark.parametrize("field", ["clients", "components", "revisions"])
def test_dormant_eval_dependencies_are_frozen_before_placement(mode, state, field):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    dormant = allocation._invented_lineage("unused", (Slot(Role.EVAL, 1),), spec)
    dormant = replace(dormant, rejected=state == "rejected", quarantined=state == "quarantined")
    edges = (DependencyEdge("F1", dormant.name, "alias"),) if state == "alias" else ()
    roster = replace(roster, lineages=roster.lineages + (dormant,), dependencies=edges)
    _agree(roster, assignment, spec, True)
    d1 = _block(roster, Slot(Role.D1, 1))
    values = getattr(dormant.blocks[0], field)
    key = next(iter(values)) if field == "components" else values[-1]
    changed = d1.components | {key} if field == "components" else getattr(d1, field)[:-1] + (key,)
    bad = _change(roster, d1.slot, **{field: changed})
    if field == "clients":
        _assert_global_rejection(bad, assignment, spec, f"AMBIGUOUS_CLIENT_OWNERSHIP: {key}")
        return
    if field == "revisions":
        _assert_global_rejection(bad, assignment, spec, "INCONSISTENT_CLIENT_PROVENANCE")
        return
    audit, report, _ = _agree(bad, assignment, spec, False)
    assert any("DORMANT_OR_HELDOUT_EVAL_CLIENT_OR_COMPONENT_DEPENDENCY" in v and key in v
               for v in audit.violations)
    assert report.certificate.slots == (d1.slot,)
    assert report.certificate.candidate_classes == ()


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("shared_client", [False, True])
def test_occupied_training_revision_cannot_belong_to_an_unselected_eval_offer(mode, alias, shared_client):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = _block(roster, Slot(Role.D1, 1))
    training = _row(roster, next(p.lineage for p in assignment if p.slot == d1.slot))
    # The release is locally bound and early enough for training. Only the
    # additional Eval claim prevents its use, even on another declaring row.
    extra = replace(_block(roster, Slot(Role.EVAL, 2)), slot=Slot(Role.EVAL, 3),
                    revisions=d1.revisions)
    # A shared client inherits the same releases in both offers. Its provenance
    # is consistent even though its frozen Eval claim bars scheduled training.
    clients = tuple(f"extra/{i}" for i in range(len(extra.clients)))
    if shared_client:
        clients = (d1.clients[0],) + clients[1:]
    extra = replace(extra, clients=clients, components=frozenset({"extra/component"}))
    if alias:
        other = Lineage("alias", training.revisions, (extra,))
        bad = replace(roster, lineages=roster.lineages + (other,))
    else:
        bad = _update(roster, training.name, blocks=training.blocks + (extra,))
    audit, report, _ = _agree(bad, assignment, spec, False)
    if shared_client:
        assert any(f"dependency overlap at {d1.clients[0]}" in v for v in audit.violations)
    assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v and d1.revisions[0] in v
               for v in audit.violations)
    assert report.certificate.slots == (d1.slot,)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("role", [role for role in Role if role != Role.EVAL])
def test_search_skips_only_the_non_eval_offer_consuming_a_frozen_claim(mode, role):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(role, 1)
    spare = allocation._invented_lineage("A", (slot,), spec)
    claim = _block(roster, Slot(Role.EVAL, 1)).components
    spare = replace(spare, blocks=(replace(spare.blocks[0], components=claim),))
    roster = replace(roster, lineages=roster.lineages + (spare,))
    bad = tuple(Placement(slot, spare.name) if p.slot == slot else p for p in assignment)
    audit, _ = _replay(roster, bad, spec, False)
    assert any("DORMANT_OR_HELDOUT_EVAL" in v for v in audit.violations)
    _, report, _ = _agree(roster, assignment, spec, True)
    assert Placement(slot, spare.name) not in report.assignment


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("field", ["clients", "components", "revisions"])
@pytest.mark.parametrize("excluded", [False, True])
def test_eval_ownership_must_resolve_to_one_closed_class(mode, field, excluded):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("unused", (Slot(Role.EVAL, 2),), spec)
    selected = _block(roster, Slot(Role.EVAL, 1))
    offer = replace(spare.blocks[0], **{field: getattr(selected, field)})
    spare = replace(spare, blocks=(offer,), quarantined=excluded)
    bad = replace(roster, lineages=roster.lineages + (spare,))
    audit, report, independent = _invalid_input(bad, assignment, spec)
    for result in (audit, report.audit, independent):
        assert any("AMBIGUOUS_EVAL_OWNERSHIP" in v for v in result.violations)
    if not excluded:
        if field == "revisions":
            # Binding the occupied keys to the same declared chain closes the two rows.
            merged = _update(bad, spare.name, revisions=_row(roster, "F1").revisions)
        else:
            merged = replace(bad, dependencies=(DependencyEdge("F1", spare.name, "alias"),))
            if field == "clients":
                # An alias resolves the owner but leaves two distinct release histories.
                audit, report, independent = _invalid_input(merged, assignment, spec)
                for result in (audit, report.audit, independent):
                    assert any("INCONSISTENT_CLIENT_PROVENANCE" in v for v in result.violations)
                merged = _update(merged, spare.name, revisions=_row(roster, "F1").revisions,
                                 blocks=(replace(offer, revisions=selected.revisions),))
        _agree(merged, assignment, spec, True)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("alias", [False, True])
def test_shared_eval_client_requires_stable_release_provenance(mode, alias):
    spec = AllocationSpec(mode=mode)
    roster, assignment, selected, dormant = _dormant_eval(spec, alias)
    owner = _row(roster, f"F{selected.index}")
    row = _row(roster, "ALT") if alias else owner
    block = next(b for b in owner.blocks if b.slot == selected)
    client = block.clients[0]
    # Same client and occupied releases, with a later cutoff and decision.
    alternative = replace(dormant, clients=(client,) + dormant.clients[1:],
                          revisions=block.revisions, last_input_day=block.last_input_day + 3,
                          decision_day=block.decision_day + 5)

    def with_offer(offer):
        return _update(roster, row.name, revisions=owner.revisions, blocks=tuple(
            offer if b.slot == dormant.slot else b for b in row.blocks))

    _agree(with_offer(alternative), assignment, spec, True)
    _assert_global_rejection(with_offer(replace(alternative, last_input_day=None)),
                             assignment, spec, "invalid block declaration")
    for changes in (
        {"revisions": block.revisions[1:]},  # A different first availability.
        {"revisions": block.revisions[:1]},  # Same first day, different provenance.
        {"revisions": ("unknown",)},
        {"decision_day": alternative.last_input_day + spec.embargo_days},
    ):
        bad = with_offer(replace(alternative, **changes))
        audit, report, independent = _invalid_input(bad, assignment, spec)
        for result in (audit, report.audit, independent):
            assert any("INCONSISTENT_CLIENT_PROVENANCE" in v and client in v
                       for v in result.violations)
        assert (audit, report, independent) == _invalid_input(*_shuffled(bad, assignment), spec)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_shared_non_eval_client_requires_consistent_releases_across_schedules(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    first = _row(roster, "W1")
    spare = allocation._invented_lineage("ALT", (Slot(Role.K0_WITNESS_GROUP, 2),), spec)
    offer = replace(spare.blocks[0], clients=first.blocks[0].clients[:6],
                    revisions=first.blocks[0].revisions)
    spare = replace(spare, revisions=first.revisions, blocks=(offer,))
    roster = replace(roster, lineages=roster.lineages + (spare,))
    _agree(roster, assignment, spec, True)
    _invalid_input(_update(roster, spare.name, blocks=(replace(offer, last_input_day=None),)),
                   assignment, spec)
    # An unavailable integer cutoff still tests local filtering with a valid schema.
    unscheduled = replace(offer, last_input_day=first.revisions[-1].day - 1)
    _agree(_update(roster, spare.name, blocks=(unscheduled,)), assignment, spec, True)
    for revisions in (("unbound",), offer.revisions[:1], offer.revisions[1:]):
        bad = _update(roster, spare.name, blocks=(replace(unscheduled, revisions=revisions),))
        _assert_global_rejection(bad, assignment, spec, f"INCONSISTENT_CLIENT_PROVENANCE: {offer.clients[0]}")


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("excluded", [False, True])
def test_unbound_or_unavailable_dormant_eval_offer_invalidates_the_roster(mode, excluded):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("unused", (Slot(Role.EVAL, 1),), spec)
    block = spare.blocks[0]
    for changes in ({"revisions": ("absent",)}, {"revisions": block.revisions[::-1]},
                    {"last_input_day": spare.revisions[-1].day - 1},
                    {"decision_day": block.last_input_day + spec.embargo_days},
                    {"components": frozenset()}, {"clients": ()},
                    {"clients": block.clients[:1]}, {"clients": block.clients[:1] * 10}):
        row = replace(spare, rejected=excluded, blocks=(replace(block, **changes),))
        bad = replace(roster, lineages=roster.lineages + (row,))
        _assert_global_rejection(bad, assignment, spec, "invalid Eval ownership or availability")
    row = replace(spare, rejected=excluded, blocks=(replace(block, decision_day=None),))
    _assert_global_rejection(replace(roster, lineages=roster.lineages + (row,)),
                             assignment, spec, "invalid block declaration")


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_missing_or_untyped_dormant_eval_revision_history_fails_closed(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("ALT", (Slot(Role.EVAL, 1),), spec)
    old, new = spare.revisions
    for history in (None, "missing", (old, None), (replace(old, day=None), new),
                    (old, replace(new, day=float(new.day)))):
        row = replace(spare, revisions=history, quarantined=True)
        bad = replace(roster, lineages=roster.lineages + (row,))
        _assert_global_rejection(bad, assignment, spec, "invalid revision declaration")


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_conflicting_revision_dates_are_rejected_in_every_declaration_order(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("unused", (Slot(Role.EVAL, 1),), spec)
    old, new = spare.revisions
    first = Lineage("first", spare.revisions, ())
    second = Lineage("second", (old, replace(new, day=new.day + 1)), ())
    results = [_invalid_input(replace(roster, lineages=roster.lineages + order), assignment, spec)
               for order in permutations((first, second, spare))]
    assert all(result == results[0] for result in results)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_r40_p1_01_paid_result_after_declared_last_input(mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = Slot(Role.D1, 1)
    d2 = _block(roster, Slot(Role.D2, 1))
    assert (d2.last_input_day, d2.decision_day, spec.embargo_days) == (337, 340, 1)
    assert 338 + spec.embargo_days < d2.decision_day
    bad = _change(roster, d1, decision_day=338)
    audit, report, _ = _agree(bad, assignment, spec, False)
    assert any("predecessor result after last input" in v for v in audit.violations)
    assert set(report.certificate.slots) == {d1, d2.slot}


@pytest.mark.parametrize("predecessor,consumer", [
    (Slot(Role.TRANSITION_NEUTRAL_RESERVE, 2), Slot(Role.TRANSITION_PAID_REDISCOVERY, 1)),
    (Slot(Role.TRANSITION_PAID_REDISCOVERY, 1), Slot(Role.K2_FRESH_UTILITY, 1)),
    (Slot(Role.K2_FRESH_UTILITY, 1), Slot(Role.K2_FRESH_UTILITY, 2)),
    (Slot(Role.K2_FRESH_UTILITY, 2), Slot(Role.TRANSITION_PAID_REDISCOVERY, 2)),
    (Slot(Role.TRANSITION_PAID_REDISCOVERY, 2), Slot(Role.CAL, 1)),
    (Slot(Role.CAL, 1), Slot(Role.NESTED_TUNING, 1)),
    (Slot(Role.NESTED_TUNING, 1), Slot(Role.D1, 1)),
    (Slot(Role.D1, 1), Slot(Role.D2, 1)),
    (Slot(Role.D2, 1), Slot(Role.EVAL, 1)),
])
@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_predecessor_result_may_arrive_on_but_not_after_last_input(predecessor, consumer, mode):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    cutoff = _block(roster, consumer).last_input_day
    on_time = _change(roster, predecessor, decision_day=cutoff)
    _agree(on_time, assignment, spec, True)
    late = _change(roster, predecessor, decision_day=cutoff + 1)
    audit, _, _ = _agree(late, assignment, spec, False)
    assert any("predecessor result after last input" in v for v in audit.violations)


def test_embargo_results_and_future_evaluation_inputs():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = Slot(Role.D1, 1)
    block = _block(roster, d1)
    for changes in (
        {"last_input_day": 0}, {"last_input_day": block.decision_day - spec.embargo_days},
        {"decision_day": _block(roster, Slot(Role.D2, 1)).decision_day - spec.embargo_days},
    ):
        bad = _change(roster, d1, **changes)
        audit, _, _ = _agree(bad, assignment, spec, False)
        assert any("embargo" in v for v in audit.violations)
    # D1 in fold 1 uses F2, whose own Eval is in fold 2. Equality also leaks.
    eval_block = _block(roster, Slot(Role.EVAL, 2))
    first_day = next(r.day for r in _row(roster, "F2").revisions if r.key == eval_block.revisions[0])
    bad = _change(roster, d1, last_input_day=first_day, decision_day=first_day + 2)
    audit, _, _ = _agree(bad, assignment, spec, False)
    assert any("future revision" in v for v in audit.violations)
    u1 = Slot(Role.K2_FRESH_UTILITY, 1)
    bad = _change(roster, u1, decision_day=_block(roster, Slot(Role.K2_FRESH_UTILITY, 2)).decision_day)
    _agree(bad, assignment, spec, False)


@pytest.mark.parametrize("change", ["one_revision", "fork", "tie", "missing_date"])
def test_dates_do_not_prove_ancestry(change):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    a, b = _row(roster, "T1").revisions
    revisions = {
        "one_revision": (b,), "fork": (a, replace(b, parent=None)),
        "tie": (a, replace(b, day=a.day)), "missing_date": (a, replace(b, day=None)),
    }[change]
    bad = _update(roster, "T1", revisions=revisions)
    _, report, _ = _invalid_input(bad, assignment, spec)
    if change == "missing_date":
        # An untyped revision is rejected before constructing closed classes.
        assert not report.closed_classes
        return
    assert report.excluded_classes == ("T1",)


def test_search_backtracks_and_does_not_bind_to_one_maximum_set():
    spec = AllocationSpec()
    roster, _ = hypothetical_sizing_witness(spec)
    # A and W1 can supply the first slot. B and W2 can supply the second.
    # A conflicts with both second-slot candidates, but W1 and B fit together.
    a = allocation._invented_lineage("A", (Slot(Role.K0_WITNESS_GROUP, 1),), spec)
    b = allocation._invented_lineage("B", (Slot(Role.K0_WITNESS_GROUP, 2),), spec)
    roster = replace(roster, lineages=roster.lineages + (a, b),
                     incompatibility_edges=(("A", "W2"), ("B", "A")))
    report = check_capacity_feasibility(roster, spec)
    assert report.feasible
    _replay(roster, report.assignment, spec, True)
    assert {p.lineage for p in report.assignment if p.slot.role == Role.K0_WITNESS_GROUP} == {
        "W1", "B", "W3"}
    # The unique maximum now discards an indispensable role, yet a smaller set works.
    extra = tuple(Lineage(name, (Revision(name + "0", 1, None),
                                 Revision(name + "1", 2, name + "0")), ()) for name in ("X", "Y"))
    roster = replace(roster, lineages=roster.lineages + extra,
                     incompatibility_edges=roster.incompatibility_edges + (("X", "U1"), ("Y", "U1")))
    report = check_capacity_feasibility(roster, spec)
    assert "U1" not in report.maximum_independent_set
    assert report.feasible and "U1" in {p.lineage for p in report.assignment}
    _replay(roster, report.assignment, spec, True)


def test_conflict_follows_merged_class_and_cannot_be_ignored_even_with_a_spare():
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    x = Lineage("X", (Revision("x", 1, None), Revision("y", 2, "x")), ())
    y = Lineage("Y", (Revision("a", 1, None), Revision("b", 2, "a")), ())
    bad = replace(roster, lineages=roster.lineages + (x, y),
                  dependencies=(DependencyEdge("X", "U2", "shared-author"),),
                  incompatibility_edges=(("X", "T2"),))
    audit, report, _ = _agree(bad, assignment, spec, False)
    assert any("incompatible closed classes" in v for v in audit.violations)
    assert report.usable_independent_classes == report.required_classes
    assert report.certificate.kind == "HALL_CLASS_DEFICIT"
    assert report.certificate.maximum_independent_candidates == 1
    assert set(report.certificate.slots) == {
        Slot(Role.K2_FRESH_UTILITY, 2), Slot(Role.TRANSITION_NEUTRAL_RESERVE, 2)}


def test_maximum_independent_set_matches_exhaustive_small_graphs():
    roster = fcc_static_roster()
    rows = roster.lineages[:5]
    names = {r.name for r in rows}
    pairs = tuple(combinations(sorted(names), 2))
    subsets = [set(s) for n in range(6) for s in combinations(names, n)]
    for mask in range(1 << len(pairs)):
        edges = tuple(e for i, e in enumerate(pairs) if mask & (1 << i))
        expected = max(len(s) for s in subsets if all(a not in s or b not in s for a, b in edges))
        assert turn16_bounds(Roster(rows, incompatibility_edges=edges))[0].usable_independent_classes == expected


def test_malformed_or_weaker_design_inputs_fail_closed():
    for settings in ({"groups": 4}, {"causal_folds": (1, 1)}, {"mode": "other"},
                     {"embargo_days": -1}, {"bases_per_group": 7}, {"natural_per_group": 1},
                     {"k0_split": (5, 5)}, {"k0_split": (3, 3, 3)}):
        with pytest.raises(ValueError):
            AllocationSpec(**settings)
    for args in ((6, 5), (-1, 5), (0, 0), (True, 5)):
        with pytest.raises(ValueError):
            fair_sign_tail(*args)
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    for bad in (
        replace(roster, dependencies=(DependencyEdge("W1", "absent", "alias"),)),
        replace(roster, incompatibility_edges=(("W1", "absent"),)),
        replace(roster, lineages=roster.lineages * 2),
        _update(roster, "W1", blocks=_row(roster, "W1").blocks * 2),
    ):
        _invalid_input(bad, assignment, spec)
        with pytest.raises(ValueError):
            turn16_bounds(bad)


@pytest.mark.parametrize("groups,mode,count", [
    (5, CROSS, 18), (5, STRICT, 21),
    (11, CROSS, 23), (11, STRICT, 27), (13, CROSS, 25), (13, STRICT, 29),
])
def test_search_can_construct_a_schedule_without_preassigned_roles(groups, mode, count):
    spec = AllocationSpec(groups=groups, mode=mode)
    roster = _ideal(count, spec)
    report = check_capacity_feasibility(roster, spec, max_search_nodes=len(spec.slots))
    assert report.feasible and len(report.audit.uses) == count
    _replay(roster, report.assignment, spec, True)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_incomplete_search_has_no_verdict_or_partial_certificate(mode):
    spec = AllocationSpec(groups=5, mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    assert len(roster.lineages) == (21 if mode == STRICT else 18)
    assert sum(len(b.clients) for row in roster.lineages for b in row.blocks) == 370
    assert len(_block(roster, Slot(Role.CORRUPTION_GENERATOR, 1)).clients) == 40
    _, complete, _ = _agree(roster, assignment, spec, True)
    assert complete == check_capacity_feasibility(roster, spec, max_search_nodes=len(assignment))
    short = check_capacity_feasibility(replace(roster, lineages=roster.lineages[:-1]), spec)
    assert short.usable_independent_classes == (20 if mode == STRICT else 17)
    assert short.status == "INFEASIBLE" and short.certificate and not short.invalid_input
    malformed = replace(roster, incompatibility_edges=(("W1", "W1"),))
    _, invalid, _ = _invalid_input(malformed, assignment, spec)
    assert invalid == check_capacity_feasibility(malformed, spec, max_search_nodes=0)
    shortage = _ideal(8, spec)
    assert check_capacity_feasibility(shortage, spec).status == "INFEASIBLE"
    # Eight steps can fill one deletion witness, but not the entire proof.
    for supply, limit in ((roster, 0), (roster, 1), (roster, len(assignment) - 1), (shortage, 8)):
        interrupted = check_capacity_feasibility(supply, spec, max_search_nodes=limit)
        assert interrupted.status == "UNRESOLVED_INCOMPLETE_SEARCH"
        assert interrupted.feasible is interrupted.invalid_input is False
        assert interrupted.assignment is interrupted.certificate is interrupted.audit is None
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_search_nodes"):
            check_capacity_feasibility(roster, spec, max_search_nodes=invalid)


def test_append_only_authority_and_checker_binding():
    root = Path(__file__).resolve().parents[2]
    architecture = root / "docs/architecture"
    path = architecture / "HEGEL_DUAL_STAGE0_ARENA_A1_ALLOCATION_AND_ESTIMAND_V2_4.md"
    assert sha256(path.read_bytes()).hexdigest() == (
        "6e6b2385adaea2289cef6fc88b882b4207dc5c4ba5f5b43e07bd20853c2bb196")
    amendment = path.read_text(encoding="utf-8")
    ruling = root / "workflow/05_handoff/attachments_turn16_cycle35/Hegel_Dual_T16_Independent_Ruling.md"
    assert sha256(ruling.read_bytes()).hexdigest() == (
        "4c8f09032357250d4932882afb1b617a9e7d0c42a36c04f87ffbdf9a9d204829")
    disposition = ruling.read_text(encoding="utf-8").split("## Machine-readable disposition")[1].strip()
    assert disposition in amendment
    for source in (ruling,
                   architecture / "HEGEL_DUAL_STAGE0_ARENA_A1_CONTROL_VERIFICATION.md",
                   architecture / "HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_3.md"):
        assert sha256(source.read_bytes()).hexdigest() in amendment
    # Turn 17 preserves the amendment and its historical Cycle 36 checker binding.
    historical = "df00730158e41803dd1a97eb5fb530e86f3b677543ce92aa935ccbce91dfd110"
    assert f"(../../hegel_dual/stage0/lineage_role_allocation.py) | `{historical}` |" in amendment
