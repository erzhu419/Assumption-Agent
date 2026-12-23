"""Offline paper certificates only. No native clients or results are loaded."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import pytest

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


def _ideal(count, spec):
    # Grant every class every possible role. Scarcity alone must still cause a STOP.
    rows = tuple(allocation._invented_lineage(f"L{i:02d}", spec.slots, spec) for i in range(count))
    return Roster(rows, isolated_fits=True, isolated_views=True, fixed_chain_settings=True, k2_sealed=True,
                  exposure_prefix_complete=True, label=HYPOTHETICAL_SIZING_WITNESS_ONLY)


@pytest.mark.parametrize("groups,minimum_cross,minimum_strict", [
    (5, 18, 21), (6, 18, 22), (7, 19, 23), (8, 20, 24),
])
@pytest.mark.parametrize("mode", [STRICT, CROSS])
def test_exact_minima_and_independent_sizing_replay(groups, minimum_cross, minimum_strict, mode):
    spec = AllocationSpec(groups, mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    minimum = minimum_cross if mode == CROSS else minimum_strict
    assert len(roster.lineages) == minimum
    assert len(assignment) == 12 + 5 * groups
    assert sum(len(b.clients) for row in roster.lineages for b in row.blocks) == 70 + 60 * groups
    audit = verify_allocation(roster, assignment, spec)
    assert audit.valid and len(audit.uses) == minimum
    report = check_capacity_feasibility(roster, spec)
    assert report.feasible and report.audit == audit and report.certificate is None
    assert report.minimum_cross_fit == minimum_cross
    assert report.minimum_strict == minimum_strict
    assert report.required_classes == report.usable_independent_classes == minimum
    assert report.label == roster.label == HYPOTHETICAL_SIZING_WITNESS_ONLY
    assert report.verified_real_roster is roster.verified_real_roster is False
    assert verify_allocation(roster, report.assignment, spec).valid
    assert report == check_capacity_feasibility(replace(roster, lineages=roster.lineages[::-1]), spec)
    roles = {p.slot: p.lineage for p in assignment}
    protected = {roles[s] for s in spec.protected_slots}
    assert len(protected) == 12
    for f in range(1, groups + 1):
        ordinary = {roles[Slot(role, f)] for role in allocation.ORDINARY}
        assert len(ordinary) == 5 and ordinary.isdisjoint(protected)
    assert len({roles[Slot(r, f)] for r in allocation.CHAIN for f in spec.causal_folds}) == 6
    evaluation = [_block(roster, Slot(Role.EVAL, f + 1)) for f in range(groups)]
    assert sum(len(b.views) for b in evaluation) == 8 * groups >= 40
    assert sum(b.natural_streams for b in evaluation) == 2 * groups >= 10
    assert all(view == ("Valid", "Scope", "Corrupt", "None") for b in evaluation for view in b.views)
    # Remove one independent class even while granting every survivor all offers.
    short = check_capacity_feasibility(_ideal(minimum - 1, spec), spec)
    assert not short.feasible and short.assignment is short.audit is None
    assert short.certificate.kind == "HALL_CLASS_DEFICIT"
    assert len(short.certificate.slots) == minimum
    assert short.certificate.maximum_independent_candidates == minimum - 1


def test_cross_fit_never_licenses_global_eval_reuse_or_shared_fit_state():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    audit = verify_allocation(roster, assignment, replace(spec, mode=STRICT))
    assert any("global Eval/fit overlap" in msg for msg in audit.violations)
    assert not check_capacity_feasibility(roster, replace(spec, mode=STRICT)).feasible
    for flag in ("isolated_fits", "isolated_views", "k2_sealed", "fixed_chain_settings",
                 "exposure_prefix_complete"):
        bad = replace(roster, **{flag: False})
        assert not verify_allocation(bad, assignment, spec).valid
        assert not check_capacity_feasibility(bad, spec).feasible


def test_larger_frozen_panels_and_different_causal_folds():
    spec = AllocationSpec(7, CROSS, (7, 3), embargo_days=12, bases_per_group=11,
                          natural_per_group=3, k0_split=(1,) * 10)
    roster, assignment = hypothetical_sizing_witness(spec)
    assert verify_allocation(roster, assignment, spec).valid
    assert len(_block(roster, Slot(Role.CORRUPTION_GENERATOR, 1)).clients) == 77
    assert len(_block(roster, Slot(Role.D2, 1)).clients) == 28
    assert check_capacity_feasibility(roster, spec).required_classes == 26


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
        partial = verify_allocation(roster, witness, spec)
        assert all("missing slot" in v for v in partial.violations)


@pytest.mark.parametrize("excluded", ["rejected", "quarantined"])
def test_transitive_closure_includes_rejected_and_quarantined_bridges(excluded):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    chain = ("W1", "W2", "W3", "T1", "T2", "I1", "R1", "U1", "U2")
    reasons = ("ancestry", "alias", "shared-template", "shared-author", "near-clone",
               "build", "shared-harness", "inherited-obligation")
    edges = tuple(DependencyEdge(x, y, r) for x, y, r in zip(chain, chain[1:], reasons))
    roster = replace(_update(roster, "T2", **{excluded: True}), dependencies=edges)
    report = check_capacity_feasibility(roster, spec)
    assert tuple(sorted(chain)) in report.closed_classes
    assert report.excluded_classes == (min(chain),)
    assert report.usable_independent_classes == len(roster.lineages) - len(chain)
    assert not verify_allocation(roster, assignment, spec).valid
    assert report == check_capacity_feasibility(replace(roster, dependencies=edges[::-1]), spec)


def test_unresolved_edge_internal_conflict_or_missing_ancestry_quarantines_whole_class():
    spec = AllocationSpec()
    roster, _ = hypothetical_sizing_witness(spec)
    edge = DependencyEdge("T1", "T2", "alias")
    for bad in (replace(roster, dependencies=(replace(edge, resolved=False),)),
                replace(roster, dependencies=(edge,), incompatibility_edges=(("T2", "T1"),))):
        assert check_capacity_feasibility(bad, spec).excluded_classes == ("T1",)
    old, new = _row(roster, "T1").revisions
    for revs in ((old, replace(new, day=new.day + 1)), (Revision("child", new.day + 1, new.key),)):
        other = Lineage("X", revs, ())
        bad = replace(roster, lineages=roster.lineages + (other,))
        assert check_capacity_feasibility(bad, spec).excluded_classes == ("T1",)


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
    audit = verify_allocation(bad, assignment, spec)
    assert any(message in v for v in audit.violations)


def test_two_disjoint_paid_histories_are_required_even_when_each_fold_is_clean():
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    wrong = replace(spec, causal_folds=(1, 2))
    assert any("causal chain histories overlap" in v
               for v in verify_allocation(roster, assignment, wrong).violations)
    core = check_capacity_feasibility(roster, wrong).certificate
    assert len(core.slots) == 2 and core.maximum_independent_candidates == 1
    assert all(s.role in (Role.D1, Role.D2) for s in core.slots)


@pytest.mark.parametrize("role", list(Role))
def test_each_native_block_is_indivisible_and_mandatory(role):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(role, 1)
    old = _block(roster, slot)
    bad = _change(roster, slot, clients=old.clients[:-1])
    audit = verify_allocation(bad, assignment, spec)
    assert any("native client quota" in v for v in audit.violations)
    report = check_capacity_feasibility(bad, spec)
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
        {"natural_streams": 1}, {"clients": block.clients[:1] * 10},
        {"clients": "abcdefghij"}, {"components": frozenset()},
        {"revisions": ("absent",)}, {"revisions": block.revisions[::-1]},
        {"revisions": ([],)}, {"clients": ([],) + block.clients[1:]},
    ):
        bad = _change(roster, slot, **changes)
        assert not verify_allocation(bad, assignment, spec).valid
        assert not check_capacity_feasibility(bad, spec).feasible
    assert not verify_allocation(
        _change(roster, Slot(Role.K0_WITNESS_GROUP, 2), unmodified_pairs=0), assignment, spec
    ).valid
    invalid = (assignment[1:], assignment + assignment[:1],
               (Placement(slot, "no-such-name"),) + assignment,
               (Placement(Slot(Role.EVAL, 6), "F1"),) + assignment)
    for attempt in invalid:
        assert not verify_allocation(roster, attempt, spec).valid


@pytest.mark.parametrize("key", ["full-root", "support", "auxiliary", "failed-probe"])
def test_global_exposure_prefix_including_excluded_rows_and_aliases(key):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    history = frozenset({key})
    spare = Lineage("X", (Revision("x", 1, None), Revision("y", 2, "x")), (),
                    prior_exposures=history)
    alias = replace(roster, lineages=roster.lineages + (spare,),
                    dependencies=(DependencyEdge("U2", "X", "alias"),))
    assert any("first use lost" in v for v in verify_allocation(alias, assignment, spec).violations)
    rejected = replace(roster, lineages=roster.lineages + (replace(spare, rejected=True),))
    for role in (Role.K2_FRESH_UTILITY, Role.EVAL):
        bad = _change(rejected, Slot(role, 1), components=history)
        assert any("prior root" in v for v in verify_allocation(bad, assignment, spec).violations)


@pytest.mark.parametrize("pair", [
    (Slot(Role.K2_FRESH_UTILITY, 1), Slot(Role.K2_FRESH_UTILITY, 2)),
    (Slot(Role.EVAL, 5), Slot(Role.D2, 2)),
    (Slot(Role.D1, 1), Slot(Role.D2, 4)),
    (Slot(Role.K0_WITNESS_GROUP, 1), Slot(Role.EVAL, 1)),
])
def test_overlap_between_otherwise_valid_offers_has_exact_two_slot_certificate(pair):
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    a, b = pair
    for bad in (
        _change(roster, a, components=_block(roster, b).components),
        _change(roster, b, clients=_block(roster, a).clients[:1] + _block(roster, b).clients[1:]),
    ):
        assert any("dependency overlap" in v for v in verify_allocation(bad, assignment, spec).violations)
        report = check_capacity_feasibility(bad, spec)
        core = report.certificate
        assert core.kind == "SIMULTANEOUS_SLOT_DEFICIT"
        assert set(core.slots) == set(pair)
        assert core.maximum_independent_candidates == 2 and core.maximum_fillable_slots == 1


def test_r40_p0_03_rejects_future_eval_revision_in_training_components():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = _block(roster, Slot(Role.D1, 1))
    evaluation = _block(roster, Slot(Role.EVAL, 2))
    key = "F2/Eval[2]/r0"
    assert d1 in _row(roster, "F2").blocks and (d1.last_input_day, d1.decision_day) == (277, 280)
    assert evaluation.revisions[0] == key
    assert next(r.day for r in _row(roster, "F2").revisions if r.key == key) == 408

    bad = _change(roster, d1.slot, components=d1.components | {key})
    audit = verify_allocation(bad, assignment, spec)
    assert audit.valid is False
    assert any("CROSS_FIELD_REVISION_OR_CLIENT_ID_IN_COMPONENTS" in v and key in v
               for v in audit.violations)
    assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v and key in v for v in audit.violations)
    report = check_capacity_feasibility(bad, spec)
    assert report.feasible is False
    assert report.assignment is None and report.audit.violations == audit.violations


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
    audit = verify_allocation(bad, assignment, spec)
    assert audit.valid is False
    assert any("CROSS_FIELD_REVISION_OR_CLIENT_ID_IN_COMPONENTS" in v and key in v
               for v in audit.violations)
    assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v for v in audit.violations) is future
    assert check_capacity_feasibility(bad, spec).feasible is False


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
    audit = verify_allocation(bad, assignment, spec)
    assert audit.valid is False
    assert any("CROSS_FIELD" in v and key in v for v in audit.violations)
    if source == "held-out":
        assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v for v in audit.violations)
    assert check_capacity_feasibility(replace(bad, lineages=bad.lineages[::-1]), spec).feasible is False


def test_cross_field_collision_on_an_unused_offer_invalidates_the_namespace():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    spare = allocation._invented_lineage("X", (Slot(Role.CAL, 1),), spec)
    offer = spare.blocks[0]
    ambiguous = replace(offer, components=offer.components | {offer.clients[0]})
    bad = replace(roster, lineages=roster.lineages + (replace(spare, blocks=(ambiguous,)),))
    audit = verify_allocation(bad, assignment, spec)
    assert any("CROSS_FIELD" in v and offer.clients[0] in v for v in audit.violations)
    assert check_capacity_feasibility(bad, spec).feasible is False


def test_prior_exposure_of_an_occupied_revision_is_global():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    release = _block(roster, Slot(Role.EVAL, 2)).revisions[0]
    bad = _update(roster, "W1", prior_exposures=frozenset({release}))
    audit = verify_allocation(bad, assignment, spec)
    assert any("Eval[2]" in v and "prior root" in v for v in audit.violations)
    assert check_capacity_feasibility(bad, spec).feasible is False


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
    audit = verify_allocation(roster, assignment, spec)
    assert not audit.valid
    assert set(audit.violations) == {f"{slot} {name}: {message}" for message in messages}
    report = check_capacity_feasibility(roster, spec)
    assert not report.feasible and report.assignment is report.audit is None
    assert report.certificate.kind == "HALL_CLASS_DEFICIT"
    assert report.certificate.slots == (slot,)
    assert report.certificate.candidate_classes == ()
    assert report.certificate.maximum_independent_candidates == 0


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("source", ["W1", "rejected", "quarantined", "invalid"])
@pytest.mark.parametrize("suffix", ["/ancestor", ""], ids=["ancestor", "name"])
def test_r41_p0_01_global_k2_ancestor_or_name_exposure(mode, index, source, suffix):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.K2_FRESH_UTILITY, index)
    bad = _record_exposure(roster, source, f"U{index}{suffix}")
    _assert_exposure_rejected(bad, assignment, spec, slot, _FIRST_USE_LOST, _PRIOR_EXPOSURE)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("key", ["UtilityAlias", "UtilityAlias/ancestor"])
def test_global_exposure_of_merged_k2_alias_or_its_ancestor(mode, index, key):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(Role.K2_FRESH_UTILITY, index)
    # This member sorts after the selected row and offers no blocks of its own.
    alias = Lineage("UtilityAlias", (Revision("UtilityAlias/ancestor", 0, None),
                                     Revision("UtilityAlias/new", 1, "UtilityAlias/ancestor")), ())
    merged = replace(roster, lineages=roster.lineages + (alias,),
                     dependencies=(DependencyEdge(f"U{index}", alias.name, "alias"),))
    assert verify_allocation(merged, assignment, spec).valid
    bad = _record_exposure(merged, "W1", key)
    _assert_exposure_rejected(bad, assignment, spec, slot, _FIRST_USE_LOST, _PRIOR_EXPOSURE)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("owner", ["selected", "alias"])
@pytest.mark.parametrize("field", ["clients", "components", "revisions"])
def test_global_exposure_of_unselected_k2_class_offer(mode, index, owner, field):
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
    assert verify_allocation(roster, assignment, spec).valid
    bad = _record_exposure(roster, "W1", key)
    messages = (_FIRST_USE_LOST, _PRIOR_EXPOSURE) if field == "revisions" else (_FIRST_USE_LOST,)
    _assert_exposure_rejected(bad, assignment, spec, slot, *messages)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("source", ["W1", "rejected"])
@pytest.mark.parametrize("name,role", [("F1", Role.EVAL), ("T1", Role.TRANSITION_NEUTRAL_RESERVE)])
@pytest.mark.parametrize("target", ["ancestor", "name", "revision"])
def test_global_exposure_of_eval_or_other_protected_class(mode, source, name, role, target):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    slot = Slot(role, 1)
    first, *rest = _row(roster, name).revisions
    ancestor = Revision(f"{name}/ancestor", 0, None)
    roster = _update(roster, name, revisions=(ancestor, replace(first, parent=ancestor.key), *rest))
    assert verify_allocation(roster, assignment, spec).valid
    key = {"ancestor": ancestor.key, "name": name, "revision": _block(roster, slot).revisions[0]}[target]
    bad = _record_exposure(roster, source, key)
    _assert_exposure_rejected(bad, assignment, spec, slot, _PRIOR_EXPOSURE)


@pytest.mark.parametrize("mode", [STRICT, CROSS])
@pytest.mark.parametrize("source", ["W1", "rejected", "quarantined", "invalid"])
def test_unrelated_global_exposure_preserves_the_witness(mode, source):
    spec = AllocationSpec(mode=mode)
    roster, assignment = hypothetical_sizing_witness(spec)
    clean = _record_exposure(roster, source, "unrelated-historical-key")
    audit = verify_allocation(clean, assignment, spec)
    assert audit.valid
    report = check_capacity_feasibility(clean, spec)
    assert report.feasible and report.audit == audit and report.certificate is None
    assert report.excluded_classes == (() if source == "W1" else ("X",))


def test_occupied_training_revision_cannot_belong_to_an_unselected_eval_offer():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = _block(roster, Slot(Role.D1, 1))
    extra = replace(_block(roster, Slot(Role.EVAL, 2)), slot=Slot(Role.EVAL, 3),
                    revisions=d1.revisions)
    bad = _update(roster, "F2", blocks=_row(roster, "F2").blocks + (extra,))
    audit = verify_allocation(bad, assignment, spec)
    assert audit.valid is False
    assert any("FUTURE_OR_HELDOUT_REVISION_DEPENDENCY" in v and d1.revisions[0] in v
               for v in audit.violations)
    assert check_capacity_feasibility(bad, spec).feasible is False


def test_r40_p1_01_paid_result_after_declared_last_input():
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    d1 = Slot(Role.D1, 1)
    d2 = _block(roster, Slot(Role.D2, 1))
    assert (d2.last_input_day, d2.decision_day, spec.embargo_days) == (337, 340, 1)
    assert 338 + spec.embargo_days < d2.decision_day
    bad = _change(roster, d1, decision_day=338)
    audit = verify_allocation(bad, assignment, spec)
    assert audit.valid is False
    assert any("predecessor result after last input" in v for v in audit.violations)
    report = check_capacity_feasibility(bad, spec)
    assert report.feasible is False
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
def test_predecessor_result_may_arrive_on_but_not_after_last_input(predecessor, consumer):
    spec = AllocationSpec(mode=CROSS)
    roster, assignment = hypothetical_sizing_witness(spec)
    cutoff = _block(roster, consumer).last_input_day
    on_time = _change(roster, predecessor, decision_day=cutoff)
    assert verify_allocation(on_time, assignment, spec).valid
    assert check_capacity_feasibility(on_time, spec).feasible
    late = _change(roster, predecessor, decision_day=cutoff + 1)
    audit = verify_allocation(late, assignment, spec)
    assert any("predecessor result after last input" in v for v in audit.violations)
    assert check_capacity_feasibility(late, spec).feasible is False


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
        assert any("embargo" in v for v in verify_allocation(bad, assignment, spec).violations)
    # D1 in fold 1 uses F2, whose own Eval is in fold 2. Equality also leaks.
    eval_block = _block(roster, Slot(Role.EVAL, 2))
    first_day = next(r.day for r in _row(roster, "F2").revisions if r.key == eval_block.revisions[0])
    bad = _change(roster, d1, last_input_day=first_day, decision_day=first_day + 2)
    assert any("future revision" in v for v in verify_allocation(bad, assignment, spec).violations)
    u1 = Slot(Role.K2_FRESH_UTILITY, 1)
    bad = _change(roster, u1, decision_day=_block(roster, Slot(Role.K2_FRESH_UTILITY, 2)).decision_day)
    assert not check_capacity_feasibility(bad, spec).feasible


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
    assert not verify_allocation(bad, assignment, spec).valid
    assert check_capacity_feasibility(bad, spec).excluded_classes == ("T1",)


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


def test_conflict_follows_merged_class_and_cannot_be_ignored_even_with_a_spare():
    spec = AllocationSpec()
    roster, assignment = hypothetical_sizing_witness(spec)
    x = Lineage("X", (Revision("x", 1, None), Revision("y", 2, "x")), ())
    y = Lineage("Y", (Revision("a", 1, None), Revision("b", 2, "a")), ())
    bad = replace(roster, lineages=roster.lineages + (x, y),
                  dependencies=(DependencyEdge("X", "U2", "shared-author"),),
                  incompatibility_edges=(("X", "T2"),))
    assert any("incompatible closed classes" in v for v in verify_allocation(bad, assignment, spec).violations)
    report = check_capacity_feasibility(bad, spec)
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
    roster, _ = hypothetical_sizing_witness(spec)
    for bad in (
        replace(roster, dependencies=(DependencyEdge("W1", "absent", "alias"),)),
        replace(roster, incompatibility_edges=(("W1", "absent"),)),
        replace(roster, lineages=roster.lineages * 2),
        _update(roster, "W1", blocks=_row(roster, "W1").blocks * 2),
    ):
        with pytest.raises(ValueError):
            check_capacity_feasibility(bad, spec)


@pytest.mark.parametrize("mode,count", [(CROSS, 18), (STRICT, 21)])
def test_search_can_construct_a_schedule_without_preassigned_roles(mode, count):
    spec = AllocationSpec(mode=mode)
    roster = _ideal(count, spec)
    report = check_capacity_feasibility(roster, spec)
    assert report.feasible and len(report.audit.uses) == count
    assert verify_allocation(roster, report.assignment, spec).valid


def test_append_only_authority_and_checker_binding():
    root = Path(__file__).resolve().parents[2]
    architecture = root / "docs/architecture"
    amendment = (architecture / "HEGEL_DUAL_STAGE0_ARENA_A1_ALLOCATION_AND_ESTIMAND_V2_4.md").read_text(
        encoding="utf-8")
    ruling = root / "workflow/05_handoff/attachments_turn16_cycle35/Hegel_Dual_T16_Independent_Ruling.md"
    assert sha256(ruling.read_bytes()).hexdigest() == (
        "4c8f09032357250d4932882afb1b617a9e7d0c42a36c04f87ffbdf9a9d204829")
    disposition = ruling.read_text(encoding="utf-8").split("## Machine-readable disposition")[1].strip()
    assert disposition in amendment
    for source in (ruling,
                   architecture / "HEGEL_DUAL_STAGE0_ARENA_A1_CONTROL_VERIFICATION.md",
                   architecture / "HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_3.md"):
        assert sha256(source.read_bytes()).hexdigest() in amendment
    # The harmonized amendment must pin the repaired Round-41 checker digest.
    repaired = "df00730158e41803dd1a97eb5fb530e86f3b677543ce92aa935ccbce91dfd110"
    assert f"(../../hegel_dual/stage0/lineage_role_allocation.py) | `{repaired}` |" in amendment
    assert sha256(Path(allocation.__file__).read_bytes()).hexdigest() == repaired
