"""Offline contracts for signed renewal, live dependencies and Gate G1b."""

import json
import math
import socket
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from fractions import Fraction
from threading import Event

import numpy as np
import pytest

from hegel_machine.hegel_dq import nonlinear_renewal as nr


def test_snapshot_owns_immutable_inputs_and_preserves_invocation_slots():
    ref = nr.PremiseRef("law", "rate", 7)
    vector = np.array([1.0, 2.0])
    matrix = np.eye(2)
    ob = nr.ObligationSpec("safety", 3.0, vector, 0.0, 3.0, 0.0, 0.0, 0.0)
    cert = nr.DecisionCertificate("d", "g", "use", "wait", (ref, ref), (), vector, (ob,), "v1")
    box = nr.BoxSet(vector, vector)
    ellipsoid = nr.EllipsoidSet(vector, matrix)
    hull = nr.PolytopeSet(matrix)
    vector[:] = matrix[:] = 0
    assert cert.dep == (ref, ref) and cert.eligible
    with pytest.raises(FrozenInstanceError):
        cert.eligible = False
    with pytest.raises(FrozenInstanceError):
        ref.version = 8
    for a in (cert.anchor_theta, ob.grad, box.center, box.half_widths, ellipsoid.center):
        np.testing.assert_array_equal(a, [1, 2])
        with pytest.raises(ValueError):
            a[0] = 0
    for a in (ellipsoid.shape_matrix, hull.vertices):
        np.testing.assert_array_equal(a, np.eye(2))
        with pytest.raises(ValueError):
            a[0, 0] = 0


def test_invalid_proof_inputs_fail_closed():
    with pytest.raises(ValueError):
        nr.PremiseRef("unsupported", "key", 0)
    with pytest.raises(ValueError):
        nr.BoxSet([0], [-0.1])
    with pytest.raises(ValueError):
        nr.EllipsoidSet([0, 0], [[1]])
    with pytest.raises(ValueError):
        nr.PolytopeSet(np.empty((0, 1)))
    with pytest.raises(ValueError):
        nr.BoxSet([np.nan], [1])
    ob = nr.ObligationSpec("rival", 1, np.ones(1), 0, 1, 0, 0, 0)
    for key in ("hessian_bound", "e_num", "e_disc", "e_bridge"):
        with pytest.raises(ValueError):
            replace(ob, **{key: -1.0})
    with pytest.raises(ValueError):
        replace(ob, lipschitz_bound=0)
    with pytest.raises(ValueError):
        replace(ob, grad=np.array([np.inf]))
    with pytest.raises(ValueError):
        nr.evaluate_obligation_renewal(ob, nr.BoxSet([0], [1]), True, -0.1)


@pytest.mark.parametrize(
    "domain, support",
    [
        (nr.BoxSet([1, -2], [0.5, 2]), -1.0),
        (nr.EllipsoidSet([1, -2], [[1, -2], [0, 1]]), math.sqrt(53) - 8),
        (nr.PolytopeSet([[1, -2], [0, 1], [-1, 1]]), 5.0),
    ],
)
def test_signed_support_and_single_counted_joint_displacement(domain, support):
    ob = nr.ObligationSpec("rival", 10, np.array([2, -3]), 0, 4, 0.5, 0.25, 0.125)
    assert domain.support(-ob.grad) == pytest.approx(support)
    result = nr.evaluate_obligation_renewal(ob, domain, True, extra_bridge_error=0.0625)
    assert result.debit == pytest.approx(support + 0.9375)
    assert result.remaining_slack == pytest.approx(10 - support - 0.9375)
    assert result.renewed
    missing = nr.evaluate_obligation_renewal(ob, domain, False)
    assert not missing.renewed and missing.reason == "MISSING_STRUCTURAL_BRIDGE"


@pytest.mark.parametrize(
    "domain, squared",
    [
        (nr.BoxSet([1, -2], [0.5, 2]), 18.25),
        (nr.PolytopeSet([[1, -2], [0, 1], [-1, 1]]), 5),
        (nr.EllipsoidSet([-2], [[-3]]), 25),
        # On the unit circle the objective is 5 + 2y - 3y², maximized at y = 1/3.
        (nr.EllipsoidSet([0, 1], [[2, 0], [0, 1]]), 16 / 3),
        (nr.EllipsoidSet([1, 0], [[0, -1], [2, 0]]), 16 / 3),
        (nr.EllipsoidSet([3, 4], np.zeros((2, 2))), 25),
        (nr.EllipsoidSet([0, 0, 1], np.diag([1, 2, 3])), 16),
    ],
)
def test_maximum_displacement(domain, squared):
    assert domain.max_norm() == pytest.approx(math.sqrt(squared), rel=1e-12)
    assert domain.max_norm_squared() == pytest.approx(squared, rel=1e-12)


@pytest.mark.parametrize("radius", [1e-170, 1e170])
def test_curvature_debit_survives_unrepresentable_intermediate_square(radius):
    ob = nr.ObligationSpec("safety", 2 * radius, np.zeros(1), 2 / radius, 3, 0, 0, 0)
    for domain in (
        nr.BoxSet([0], [radius]),
        nr.EllipsoidSet([0], [[radius]]),
        nr.PolytopeSet([[radius]]),
    ):
        result = nr.evaluate_obligation_renewal(ob, domain, True)
        assert result.debit == pytest.approx(radius, rel=1e-13, abs=0)
        assert result.renewed
        assert not nr.evaluate_obligation_renewal(replace(ob, L0=radius / 2), domain, True).renewed


def test_strict_boundary_and_signed_advantage_over_unsigned_sum():
    correlated = nr.PolytopeSet([[1, 1], [2, 2]])
    ob = nr.ObligationSpec("safety", 0.5, np.array([1, -1]), 0.125, 2, 0, 0, 0)
    # g·v cancels for both scenarios. Curvature alone consumes exactly 0.5.
    assert not nr.evaluate_obligation_renewal(ob, correlated, True).renewed
    above = replace(ob, L0=math.nextafter(0.5, math.inf))
    assert nr.evaluate_obligation_renewal(above, correlated, True).renewed
    unsigned = max(np.abs(correlated.vertices) @ np.abs(ob.grad))
    assert unsigned == 4 > above.L0


EAGER = (nr.LiveDepBlanket, nr.MatchedIndexedClone)
NUMPY_INTS = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)
EVIDENCE = nr.PremiseRef("channel_evidence", "sensor", 1)
GUARD = nr.PremiseRef("guard", "bypass", 1)


def _cert(key, dep=(EVIDENCE,), guards=()):
    safety = nr.ObligationSpec("safety", 1, [-1], 0, 1)
    return nr.DecisionCertificate(key, "g", "run", "stop", dep, guards, [0], (safety,), "model")


def _point(x):
    return nr.BoxSet([x], [0])


def _point_sets(value):
    return (
        nr.BoxSet([value], [0]),
        nr.EllipsoidSet([value], [[0]]),
        nr.PolytopeSet([[value]]),
    )


def _assert_native_fractions(*values):
    for q in values:
        assert isinstance(q, Fraction)
        assert type(q.numerator) is int and type(q.denominator) is int


@pytest.mark.parametrize("controller", EAGER)
@pytest.mark.parametrize("group_proofs", [True, False])
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_numpy_fraction_square_cannot_renew_unsafe_point(controller, group_proofs, dtype):
    x = Fraction(dtype(2**32))
    ob = nr.ObligationSpec("safety", 1, [0], 2**-32, 1)
    cert = replace(_cert("a"), obligations=(ob,))
    for domain in _point_sets(x):
        assert domain._radius_squared == 2**64
        result = nr.evaluate_obligation_renewal(ob, domain, True)
        _assert_native_fractions(domain._radius_squared, result.debit, result.remaining_slack)
        assert result.debit == 2**31 and result.remaining_slack == -2147483647
        assert not result.renewed
        engine = controller([cert], group_proofs=group_proofs)
        rev = engine.commit_revision([EVIDENCE], [], set(), {"g": domain}, {}, None)
        assert rev.checked == rev.abstained == {"a"}
        assert not rev.group_hits and not rev.renewed and engine.read("a") == "stop"


@pytest.mark.parametrize("dtype", NUMPY_INTS)
def test_numpy_fraction_displacement_coordinates_and_support(dtype):
    n = 1 << (np.iinfo(dtype).bits // 2)  # n fits in dtype, n² wraps to zero.
    x = Fraction(dtype(n), dtype(3))
    r = Fraction(dtype(1), dtype(3))
    box = nr.BoxSet([x], [r])
    ellipse = nr.EllipsoidSet([x], [[r]])
    hull = nr.PolytopeSet([[x], [r]])
    _assert_native_fractions(*box._center, *box._half_widths, *ellipse._center)
    _assert_native_fractions(*ellipse._shape_matrix[0], *hull._vertices[0], *hull._vertices[1])
    assert box._radius_squared == ellipse._radius_squared == Fraction((n + 1) ** 2, 9)
    assert hull._radius_squared == Fraction(n**2, 9)
    assert hull.support([x]) == float(Fraction(n**2, 9))


@pytest.mark.parametrize("dtype", NUMPY_INTS)
def test_numpy_fraction_group_threshold_denominator_cannot_wrap(dtype):
    n = 1 << (np.iinfo(dtype).bits // 2)
    threshold = Fraction(dtype(1), dtype(n + 1))
    proof = nr.GroupProof(frozenset({"a"}), (threshold,), threshold, True)
    # A fixed-width square of the denominator would yield 2*n + 1.
    assert not proof.proves(_point(Fraction(2, n)))
    assert proof.proves(_point(Fraction(1, n + 2)))
    _assert_native_fractions(*proof.anchor, proof.group_threshold)


@pytest.mark.parametrize("controller", EAGER)
@pytest.mark.parametrize("dtype", NUMPY_INTS)
def test_numpy_fraction_bounds_bridge_and_split_anchors(controller, dtype):
    def thirds(n):
        return Fraction(dtype(n), dtype(3))

    third = thirds(1)
    ob = nr.ObligationSpec("safety", thirds(5), [third], third, thirds(4), third, third, third)
    _assert_native_fractions(ob.L0, *ob._grad, ob.hessian_bound, ob.lipschitz_bound)
    _assert_native_fractions(ob.e_num, ob.e_disc, ob.e_bridge, ob.errors, ob.threshold)
    assert ob.errors == 1 and ob.threshold == Fraction(1, 2)
    result = nr.evaluate_obligation_renewal(ob, _point(1), True, extra_bridge_error=third)
    _assert_native_fractions(result.debit, result.remaining_slack)
    assert result.debit == Fraction(7, 6) and result.remaining_slack == Fraction(1, 2)

    a = replace(_cert("a"), anchor_theta=[third], obligations=(ob,))
    b = replace(a, decision_id="b", anchor_theta=[thirds(7)])
    _assert_native_fractions(*a._anchor_theta, *b._anchor_theta)

    class AnchorFraction(Fraction):
        # Python 3.12's Fraction hash can reject NumPy denominators at dict creation.
        def __hash__(self):
            return hash(Fraction(int(self.numerator), int(self.denominator)))

    domains = {
        (Fraction(dtype(1), 3),): _point(3),
        (AnchorFraction(dtype(7), dtype(3)),): _point(1),
    }
    for anchor in nr._normalize_anchors(domains):
        _assert_native_fractions(*anchor)
    _assert_native_fractions(nr._bridge((True, third))[1])
    engine = controller([a, b])
    rev = engine.commit_revision([EVIDENCE], [], set(), {"g": domains}, {"g": (True, third)}, None)
    assert rev.checked == {"a", "b"} and rev.abstained == {"a"} and rev.renewed == {"b"}
    carried = engine.certificate("b").obligations[0].e_bridge
    _assert_native_fractions(carried)
    assert carried == Fraction(2, 3)


def test_numpy_integer_ratio_components_become_native_ints():
    class RatioFloat(float):
        def as_integer_ratio(self):
            return np.int64(3), np.uint64(4)

    q = nr._fraction(RatioFloat(0.75))
    _assert_native_fractions(q)
    assert q == Fraction(3, 4)


@pytest.mark.parametrize("controller", EAGER)
@pytest.mark.parametrize("group_proofs", [True, False])
@pytest.mark.parametrize(
    "point,L0,e_num,slack",
    [
        (np.int64(2**53 + 1), np.int64(2**53 + 2), 1.5, Fraction(-1, 2)),
        pytest.param(
            np.longdouble(1) + np.longdouble(2) ** -54,
            1 + 2**-52,
            7 * 2**-55,
            Fraction(-1, 2**55),
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).nmant < 54, reason="no extended precision"
            ),
        ),
    ],
    ids=["int64", "longdouble"],
)
def test_exact_point_does_not_renew_after_binary64_rounding(
    controller, group_proofs, point, L0, e_num, slack
):
    ob = nr.ObligationSpec("safety", L0, [-1], 0, 1, e_num=e_num)
    cert = replace(_cert("a"), obligations=(ob,))
    for domain in _point_sets(point):
        result = nr.evaluate_obligation_renewal(ob, domain, True)
        assert not result.renewed and result.remaining_slack == slack
        engine = controller([cert], group_proofs=group_proofs)
        rev = engine.commit_revision([EVIDENCE], [], set(), {"g": domain}, {}, None)
        assert rev.checked == rev.abstained == {"a"}
        assert not rev.group_hits and not rev.renewed and engine.read("a") == "stop"


def test_mixed_precision_coordinates_bounds_and_replacements_remain_exact():
    x = Decimal("1.0000000000000000001")
    q = Fraction(x)
    big = 2**1100 + 1
    ob = nr.ObligationSpec("safety", big, [-x, 0.0], x, 2 * q, x, q, x)
    ob = replace(ob, e_bridge=x)
    assert ob.L0 == big and ob.errors == 3 * q
    assert ob.threshold == (big - 3 * q) / (2 * q)
    assert tuple(ob.grad) == (-q, 0)
    for domain in (
        nr.BoxSet([0, 0], [x, 0.0]),
        nr.EllipsoidSet([0, 0], [[q], [0.0]]),
        nr.PolytopeSet([[x, 0.0]]),
    ):
        result = nr.evaluate_obligation_renewal(ob, domain, True, extra_bridge_error=x)
        expected = q**2 + 4 * q + q**3 / 2
        assert result.debit == expected
        assert result.remaining_slack == big - result.debit
    cert = replace(_cert("a"), anchor_theta=[x, 0.0], obligations=(ob,))
    engine = nr.LiveDepBlanket([cert])
    assert engine.group_proof("g").anchor == (q, 0)
    assert tuple(replace(cert, action="new").anchor_theta) == (q, 0)


@pytest.mark.parametrize("controller", EAGER)
def test_split_anchor_lookup_preserves_longdouble_keys(controller):
    x = np.longdouble(1) + np.finfo(np.longdouble).eps
    engine = controller(
        [
            replace(_cert("a"), anchor_theta=[1]),
            replace(_cert("b"), anchor_theta=[x]),
        ]
    )
    # These keys may share a binary64 hash but are different exact anchors.
    envelopes = {"g": {(1,): _point(2), (x,): _point(0)}}
    rev = engine.commit_revision([EVIDENCE], [], set(), envelopes, {}, None)
    assert rev.renewed == {"b"} and rev.abstained == {"a"}


@pytest.mark.parametrize("controller", EAGER)
def test_tiny_positive_exact_slack_matches_leaf_and_group(controller):
    smallest = 2**-1074
    ob = nr.ObligationSpec("safety", smallest, [-0.75], 0, 0.75)
    cert = replace(_cert("a"), obligations=(ob,))
    for domain in _point_sets(smallest):
        result = nr.evaluate_obligation_renewal(ob, domain, True)
        assert result.renewed and result.remaining_slack == Fraction(1, 2**1076)
        for group_proofs in (True, False):
            engine = controller([cert], group_proofs=group_proofs)
            rev = engine.commit_revision([EVIDENCE], [], set(), {"g": domain}, {}, None)
            assert bool(rev.group_hits) == group_proofs
            assert rev.renewed == {"a"} and engine.read("a") == "run"


@pytest.mark.parametrize("controller", EAGER)
def test_snapshot_metadata_and_in_place_flag_changes_cannot_modify_proofs(controller):
    foreign = np.dtype(np.float64).newbyteorder()
    ob = nr.ObligationSpec("safety", 1, np.array([-1], dtype=foreign), 0, 1)
    engine = controller([replace(_cert("a"), obligations=(ob,))])
    cert = engine.certificate("a")
    box, ellipse, hull = _point_sets(2)
    for obj, field in (
        (cert, "anchor_theta"),
        (cert.obligations[0], "grad"),
        (box, "center"),
        (box, "half_widths"),
        (ellipse, "center"),
        (ellipse, "shape_matrix"),
        (hull, "vertices"),
    ):
        exposed = getattr(obj, field)
        assert exposed.dtype.isnative and exposed.flags.c_contiguous
        assert not exposed.flags.writeable
        original = exposed.copy()
        with warnings.catch_warnings():
            # Exercise the original metadata attack even on NumPy >= 2.5.
            warnings.filterwarnings(
                "ignore", "Setting the dtype on a NumPy array", DeprecationWarning
            )
            exposed.dtype = foreign
        assert getattr(obj, field).dtype.isnative
        np.testing.assert_array_equal(getattr(obj, field), original)
        exposed.setflags(write=True)
        exposed.fill(0)
        np.testing.assert_array_equal(getattr(obj, field), original)
    assert engine.certificate("a").obligations[0].grad[0] == -1
    rev = engine.commit_revision([EVIDENCE], [], set(), {"g": box}, {}, None)
    assert rev.abstained == {"a"} and engine.read("a") == "stop"


@pytest.mark.parametrize("controller", EAGER)
@pytest.mark.parametrize("field", ["negative_guards", "dep"])
def test_simultaneous_version_advance_then_both_rebuilt_on_visible_guard_one(controller, field):
    g0 = nr.PremiseRef("guard", "G", 0)
    g1 = replace(g0, version=1)
    engine = controller(
        [
            replace(_cert("A"), **{field: (g0,)}),
            replace(_cert("B"), **{field: (g1,)}),
        ]
    )

    def rebuild(old):
        assert not old.eligible
        assert getattr(old, field)[0].version == (1 if old.decision_id == "A" else 2)
        return replace(old, eligible=True, **{field: (g1,)})

    revised = engine.commit_revision([g0, g1], [], set(), {}, {}, rebuild)
    assert revised.rebuilt == {"A", "B"}
    for key in ("A", "B"):
        assert getattr(engine.certificate(key), field) == (g1,)
        assert engine.read(key) == "run"

    callbacks = []

    def abstain(old):
        callbacks.append(old.decision_id)
        assert engine.read("A") == engine.read("B") == "stop"
        assert not engine.certificate("A").eligible and not engine.certificate("B").eligible

    # For a negative guard, even a zero displacement cannot renew on activation.
    domains = {"g": _point(0)} if field == "negative_guards" else {}
    activated = engine.commit_revision([], [g1], set(), domains, {}, abstain)
    assert callbacks == ["A", "B"]
    assert activated.affected == activated.abstained == {"A", "B"}
    assert engine.read("A") == engine.read("B") == "stop"


@pytest.mark.parametrize("controller", EAGER)
def test_bridge_carry_forward_republishes_the_current_visible_premise(controller):
    engine = controller([_cert("a")])
    rev = engine.commit_revision(
        [EVIDENCE], [], set(), {"g": _point(0)}, {"g": (True, Decimal("0.1"))}, None
    )
    new = replace(EVIDENCE, version=2)
    assert rev.renewed == {"a"} and engine.certificate("a").dep == (new,)
    assert engine.certificate("a").obligations[0].e_bridge == Fraction(1, 10)
    assert engine.commit_revision([new], [], set(), {}, {}, None).abstained == {"a"}


@pytest.mark.parametrize("controller", EAGER)
def test_diamond_multiplicity_versions_and_unaffected_leaves(controller):
    root, a, b, decoder, policy = (
        nr.PremiseRef(kind, str(i), 1)
        for i, kind in enumerate(("concept", "law", "law", "decoder", "policy"))
    )
    edges = {root: (a, b, a), a: (decoder, decoder), b: (decoder,), decoder: (policy,)}
    untouched = _cert("u")
    c = controller([_cert("d", (policy, policy)), _cert("a", (a,)), untouched], edges)
    for version in (1, 2, 3):
        events = [replace(p, version=version) for p in (root, policy)]
        rev = c.commit_revision(events, [], set(), {"g": _point(0.25)}, {}, None)
        # (2*2 + 1 + 1 direct policy event) * 2 repeated decision slots.
        assert rev.slot_counts == {"d": 12, "a": 2}
        assert rev.renewed == rev.affected == {"d", "a"}
        assert c.certificate("d").dep == (replace(policy, version=version + 1),) * 2
        assert c.certificate("u") is untouched
        assert not c.commit_revision(events, [], set(), {}, {}, None).affected
    with pytest.raises(ValueError):
        controller([untouched], {a: (b,), b: (a,)})


@pytest.mark.parametrize("controller", EAGER)
def test_guard_rebuild_reindexes_new_route_and_preserves_old_result(controller):
    new_dep = nr.PremiseRef("discrepancy_bound", "residual", 1)
    c = controller([_cert("d", guards=(GUARD,)), _cert("u")])

    def reroute(old):
        assert not old.eligible
        return replace(
            old,
            eligible=True,
            action="bypass",
            dep=(new_dep,),
            negative_guards=(),
            structural_hash="new",
        )

    rev = c.commit_revision([], [GUARD], set(), {"g": _point(0)}, {"g": True}, reroute)
    assert not (rev.group_hits or rev.renewed or rev.checked)
    assert rev.rebuilt == {"d"} and c.read("d") == "bypass"
    assert not c.commit_revision([], [GUARD], set(), {}, {}, None).affected
    assert c.commit_revision([EVIDENCE], [], set(), {}, {}, None).abstained == {"u"}
    assert c.commit_revision([new_dep], [], set(), {"g": _point(0)}, {}, None).renewed == {"d"}
    assert c.commit_revision([], [], {"new"}, {}, {}, None).abstained == {"d"}
    assert c.read("d") == "stop" and rev.affected == {"d"}


@pytest.mark.parametrize("controller", EAGER)
def test_constant_group_check_strict_threshold_and_leaf_equivalence(controller, monkeypatch):
    certs = [_cert(str(i)) for i in range(64)]
    rival = nr.ObligationSpec("rival", 1.375, [-2], 0, 2, 0.125, 0.125, 0.125)
    certs[0] = replace(certs[0], obligations=certs[0].obligations + (rival,))
    fast = controller(certs)
    leaves = controller(certs, group_proofs=False)
    assert fast.group_proof("g").group_threshold == 0.5

    def forbidden(*args):
        pytest.fail("group proof touched individual decisions")

    with monkeypatch.context() as m:
        m.setattr(fast, "_certs", None)
        m.setattr(nr._Impact, "ids", forbidden)
        m.setattr(nr, "evaluate_obligation_renewal", forbidden)
        hit = fast.commit_revision([EVIDENCE], [], set(), {"g": _point(0.25)}, {}, None)
        assert hit.group_hits == {"g"} and not hit.checked
    leaf = leaves.commit_revision([EVIDENCE], [], set(), {"g": _point(0.25)}, {}, None)
    assert hit.renewed == leaf.renewed == leaf.checked == {c.decision_id for c in certs}
    for c in (fast, leaves):
        rev = c.commit_revision([], [], set(), {"g": _point(0.5)}, {}, None)
        assert not rev.group_hits and rev.checked == leaf.checked
        assert rev.abstained == {"0"} and rev.renewed == leaf.checked - {"0"}
        assert c.read("0") == "stop" and c.read("1") == "run"


@pytest.mark.parametrize("controller", EAGER)
def test_bridge_debits_persist_and_missing_context_abstains(controller):
    c = controller([_cert("d")])
    valid = c.commit_revision([], [], {"model"}, {"g": _point(0.5)}, {"g": (True, 0.25)}, None)
    assert valid.renewed == valid.checked == {"d"} and not valid.group_hits
    assert c.group_proof("g").group_threshold == 0.75
    assert c.commit_revision([], [], set(), {"g": _point(0.75)}, {}, None).abstained == {"d"}
    for structural, domains, status in (
        ({"d"}, {"g": _point(0)}, {}),
        (set(), {"g": _point(0)}, {"g": False}),
        (set(), {}, {"g": True}),
        (set(), {"g": nr.BoxSet([0, 0], [0, 0])}, {}),
    ):
        c = controller([_cert("d")])
        rev = c.commit_revision([EVIDENCE], [], structural, domains, status, None)
        assert rev.abstained == {"d"} and not rev.renewed and c.read("d") == "stop"
        # A later small shift cannot revive the revoked certificate.
        assert c.commit_revision([], [], set(), {"g": _point(0)}, {}, None).abstained == {"d"}


@pytest.mark.parametrize("controller", EAGER)
@pytest.mark.parametrize("group_proofs", [True, False])
def test_split_anchors_require_separate_absolute_displacements(controller, group_proofs):
    c = controller([_cert("d"), _cert("u")], group_proofs=group_proofs)

    def rebuild(old):
        return replace(
            old,
            anchor_theta=[2],
            eligible=True,
            obligations=(replace(old.obligations[0], L0=0.25),),
        )

    assert c.commit_revision([], [], {"d"}, {}, {}, rebuild).rebuilt == {"d"}
    domains = {"g": {(0,): _point(2.125), (2,): _point(0.125)}}
    rev = c.commit_revision([], [], set(), domains, {}, None)
    assert rev.renewed == {"d"} and rev.abstained == {"u"} and not rev.group_hits
    assert c.certificate("d").anchor_theta[0] == 2
    assert c.certificate("d").obligations[0].L0 == 0.25
    assert c.commit_revision([], [], set(), {"g": _point(0)}, {}, None).abstained == {"d", "u"}


@pytest.mark.parametrize("controller", EAGER)
def test_atomic_revocation_concurrent_read_and_callback_failure(controller):
    c = controller([_cert("a"), _cert("b"), _cert("u", ())])
    ready, resume = Event(), Event()
    calls = []

    def rebuild(old):
        assert not old.eligible and c.read("a") == c.read("b") == "stop"
        calls.append(old.decision_id)
        if len(calls) == 2:
            ready.set()
            assert resume.wait(5)
            raise RuntimeError("solver failed")
        return replace(old, action="fresh", eligible=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(c.commit_revision, [EVIDENCE], [], set(), {}, {}, rebuild)
        try:
            assert ready.wait(5)
            assert not c.certificate("a").eligible and not c.certificate("b").eligible
            assert c.read("a") == c.read("b") == "stop" and c.read("u") == "run"
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="solver failed"):
            job.result()
    assert c.read("a") == c.read("b") == "stop"
    assert c.commit_revision([], [], {"a"}, {}, {}, None).abstained == {"a"}


def test_lazy_coalesces_to_latest_revision_and_coarse_rebuilds_every_affected_leaf():
    certs = [_cert("a"), _cert("b"), _cert("u", ())]
    lazy = nr.LazyOnDemandController(certs)
    coarse = nr.CoarseFullRebuildController(certs)
    calls = []
    for version in (1, 2):

        def rebuild(old, epoch=version):
            assert not old.eligible
            calls.append((old.decision_id, epoch, old.dep[0].version))
            return replace(old, action=f"fresh-{epoch}", eligible=True)

        args = ([replace(EVIDENCE, version=version)], [], set(), {"g": _point(0)}, {}, rebuild)
        rev = lazy.commit_revision(*args)
        assert rev.pending and not (rev.renewed or rev.rebuilt or calls)
        assert not lazy.certificate("a").eligible and lazy.read("u") == "run"
        eager = coarse.commit_revision(*args)
        assert eager.rebuilt == rev.affected == {"a", "b"} and not eager.checked
        assert sorted(calls) == [(k, version, version + 1) for k in ("a", "b")]
        calls.clear()
    assert lazy.read("a") == lazy.read("a") == coarse.read("a") == "fresh-2"
    assert not lazy.certificate("b").eligible and calls == [("a", 2, 3)]


@pytest.mark.parametrize("controller", EAGER)
def test_bridge_charges_smaller_than_one_ulp_cannot_disappear(controller):
    cert = _cert("k")
    ob = replace(cert.obligations[0], L0=2, e_bridge=1)
    engine = controller([replace(cert, obligations=(ob,))])
    for _ in range(4):
        rev = engine.commit_revision(
            [], [], {"model"}, {"g": _point(0)}, {"g": (True, 2**-54)}, None
        )
        assert rev.renewed == {"k"}
    rev = engine.commit_revision([], [], set(), {"g": _point(1 - 2**-53)}, {}, None)
    assert rev.abstained == {"k"} and not rev.group_hits


@pytest.mark.parametrize("controller", EAGER)
def test_version_collision_does_not_rewire_existing_policy_slot(controller):
    p0 = nr.PremiseRef("policy", "routing", 0)
    p1 = replace(p0, version=1)
    engine = controller([_cert("a", (p0,)), _cert("b", (p1,))], {EVIDENCE: (p1,)})
    assert engine.commit_revision([p0], [], set(), {"g": _point(0)}, {}, None).renewed == {"a"}
    assert engine.certificate("a").dep == engine.certificate("b").dep == (p1,)
    rev = engine.commit_revision([], [], {"model"}, {}, {}, lambda old: replace(old, eligible=True))
    assert rev.rebuilt == {"a", "b"}
    assert engine.commit_revision([EVIDENCE], [], set(), {}, {}, None).abstained == {"b"}


def test_clone_parity_with_one_rebuild_available():
    parent = nr.PremiseRef("concept", "parent", 1)
    certs = [_cert("a", (EVIDENCE,)), _cert("b", (parent,))]
    for controller in EAGER:
        order = []

        def limited(old):
            order.append(old.decision_id)
            return replace(old, eligible=True) if len(order) == 1 else None

        engine = controller(certs, {parent: (EVIDENCE,)})
        rev = engine.commit_revision([parent], [], set(), {}, {}, limited)
        assert order == ["a", "b"]
        assert rev.rebuilt == {"a"} and rev.abstained == {"b"}


@pytest.mark.parametrize("controller", EAGER)
def test_50_absolute_shifts_renew_from_last_full_anchor(controller):
    engine = controller([_cert("a")])
    rebuilt = []
    for i in range(1, 51):
        x = i * 0.03
        cert = engine.certificate("a")
        assert cert.anchor_theta[0] == (0 if i <= 34 else 1.02)
        assert cert.obligations[0].L0 == pytest.approx(1 if i <= 34 else 0.02)

        def verify(old):
            rebuilt.append(i)
            return replace(
                old,
                eligible=True,
                anchor_theta=[x],
                action="hold",
                obligations=(nr.ObligationSpec("rival", x - 1, [1], 0, 1),),
            )

        rev = engine.commit_revision(
            cert.dep, [], set(), {"g": _point(x - cert.anchor_theta[0])}, {}, verify
        )
        assert bool(rev.renewed) == (i != 34)
        assert engine.read("a") == ("run" if i < 34 else "hold")
    assert rebuilt == [34]


def test_rotated_and_rank_deficient_ellipse_dual_bounds_dense_primal():
    rng = np.random.default_rng(713)
    theta = np.linspace(-math.pi, math.pi, 32769)
    circle = np.stack((np.sin(theta), np.cos(theta)))
    for i in range(12):
        c, A = rng.normal(size=2), rng.normal(size=(2, 2))
        if i % 2:
            A[:, 1] = 2 * A[:, 0]
        D = nr.EllipsoidSet(c, A)
        primal = np.max(np.linalg.norm(c[:, None] + A @ circle, axis=0))
        assert D.max_norm() == pytest.approx(primal, rel=1e-8)
        assert D.max_norm() >= primal - 2 * math.ulp(primal)


@pytest.mark.parametrize("scale", [1e-170, 1, 1e170])
@pytest.mark.parametrize("shape", [(3, 4), (5, 3)])
def test_large_subspace_triangle_bound_with_mixed_scales(shape, scale):
    rng = np.random.default_rng(831)
    A = rng.normal(size=shape)
    c = rng.normal(size=shape[0])
    D = nr.EllipsoidSet(scale * c, scale * A)
    reference = math.hypot(*c) + np.linalg.norm(A, ord=2)
    assert D.max_norm() / scale == pytest.approx(reference, rel=1e-14)
    ob = nr.ObligationSpec("safety", scale, np.zeros_like(c), 2 / scale, 10)
    result = nr.evaluate_obligation_renewal(ob, D, True)
    assert result.debit / scale == pytest.approx(reference**2, rel=1e-14)
    assert not result.renewed


def test_extreme_signed_support_cancellation():
    # sqrt(10**616 + 10**308) - 10**308 is about one half.
    D = nr.EllipsoidSet([1e308], [[1e308, 1e154]])
    assert D.support([-1]) == pytest.approx(0.5, rel=1e-15)
    ob = nr.ObligationSpec("rival", 0.75, [1], 0, 1)
    assert nr.evaluate_obligation_renewal(ob, D, True).renewed


@pytest.fixture(scope="module")
def gate():

    def offline(*args, **kwargs):
        pytest.fail("G1b attempted network access")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", offline)
        patch.setattr(socket, "getaddrinfo", offline)
        result = nr.run_g1b_audit()
    json.dumps(result, allow_nan=False)
    return result


def test_g1b_differential_soundness_and_coverage_failures(gate):
    assert gate["passed"] and gate["edge_parity"]
    assert gate["regression_checks"] == {
        "int64": True,
        "extended_precision": True,
        "tiny_slack": True,
        "guard_rerouting": True,
    }
    assert gate["live_llm_calls"] == gate["network_calls"] == 0
    assert gate["exhaustive"] == {"cases": 64, "mismatches": 0}
    diff = gate["differential"]
    assert diff["families"] == ["quadratic", "cubic", "exponential", "butler_volmer"]
    assert diff["cases"] == 864 and diff["grid_evaluations"] == 3_051_072
    assert diff["forced_unsafe"] == 281
    assert diff["renewed"] == 488 and diff["group_hits"] == 368
    assert diff["in_envelope_unsound"] == gate["in_envelope_unsound"] == 0
    assert diff["leaf_mismatches"] == diff["clone_mismatches"] == 0
    assert diff["out_of_envelope_trials"] == 62_464
    assert diff["out_of_envelope_violations"] == 11_045
    assert gate["out_of_envelope_violation_rate"] == 11_045 / 62_464
    edge = gate["edge_cases"]
    assert edge["guard_rebuilt"] and edge["missing_bridge_abstained"]
    assert edge["mid_revision_reads"] == 4 and edge["stale_reads"] == 0
    assert edge["shifts"] == 50 and edge["rebuild_steps"] == [34]
    assert edge["signed_advantage"] and edge["signed_debit"] == 0.5
    assert edge["unsigned_debit"] == 4.5


@pytest.mark.parametrize(
    "regime, queries, affected, rebuilt, checked, hits, lazy_rebuilds",
    [
        ("single_current_query", 16, 1536, 843, 1488, 4, 16),
        ("low_fanout", 32, 192, 44, 192, 0, 32),
        ("broad_common_shift", 1536, 1536, 0, 0, 128, 1536),
        ("threshold_heavy_burst", 1536, 1536, 1352, 1440, 8, 1536),
        ("repeated_multi_hop_siblings", 768, 384, 70, 288, 8, 384),
    ],
)
def test_g1b_demand_accounting_and_equivalence(
    gate, regime, queries, affected, rebuilt, checked, hits, lazy_rebuilds
):
    workloads = gate["workloads"]
    assert len(workloads) == 5
    w = workloads[regime]
    assert w["decision_equivalence"] == w["renewal_set_equivalence"] == 1
    assert w["decisions_compared"] == 1536
    expected = {
        "LiveDepBlanket": (rebuilt, checked, hits),
        "MatchedIndexedClone": (rebuilt, checked, hits),
        "LazyOnDemand": (lazy_rebuilds, 0, 0),
        "CoarseFullRebuild": (affected, 0, 0),
    }
    assert w["controllers"].keys() == expected.keys()
    for name, m in w["controllers"].items():
        assert m["wrong_actions"] == 0 and m["N"] == 96 * m["revisions"] == 1536
        assert m["affected"] == affected and m["queries"] == queries
        assert (m["rebuilt"], m["checked"], m["group_hits"]) == expected[name]
        assert m["group_hit_rate"] == m["group_hits"] / m["affected_groups"]
        assert m["r"] == m["rebuilt"] / m["N"] and m["f"] == m["checked"] / m["N"]
        assert 0 < m["p50_ms"] <= m["p95_ms"] <= m["wall_ms"]
        assert 0 < m["query_p50_ms"] <= m["query_p95_ms"] <= m["wall_ms"]
        assert 0 < m["H_ms"] <= m["wall_ms"] and m["c_chk_ms"] >= 0
        assert set(m["speedup"]) == {1, 50, 1000}
        for cost, speedup in m["speedup"].items():
            assert speedup == pytest.approx(
                (m["r"] + m["f"] * m["c_chk_ms"] / cost + m["H_ms"] / (m["N"] * cost)) ** -1
            )
