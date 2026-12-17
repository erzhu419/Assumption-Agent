"""Offline Gate 0. All dispatches are mock, including simulated process loss."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
from queue import Queue
from random import Random
import stat
from statistics import NormalDist
from threading import Barrier, Event

import pytest
from scipy.integrate import quad

import m13_m2d_compiler as compiler
import m13_m2d_journal as journal
import run_m13_m2d_qualification as runner


FAMILIES = ("Fam_A", "Fam_B", "Fam_C")
HANDLES = ("inst_0", "inst_1", "inst_2")
MODELS = ("gpt-6.2-sol", "gpt-6.2-astra")
FAULTS = ("clean", "abrupt_cal_reversal", "gradual_cal_drift", "hidden_policy_shift")
TREATMENTS = tuple(product((.06, .12), (1., .5)))
ARMS = {
    "F_00_inc", "F_01_inc_local", "F_01_inc_laplacian", "F_01_inc_margin", "H_10",
    "G_11", "G_11_no_margin", "M0", "M3", "M4", "M4_early", "EVSI", "Oracle_NoModel_Numerical",
}


@pytest.fixture(autouse=True)
def no_live_endpoint(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("An offline test attempted live dispatch")

    monkeypatch.setattr(journal, "BwrapCodexIsolationWrapper", fail)
    monkeypatch.setattr(journal, "_dispatch", fail)


def test_block_balance_matching_crosses_and_isolated_root_keys():
    roots = runner.ROOTS
    assert tuple(r.index for r in roots) == tuple(range(24))
    assert tuple(r.root_key for r in roots) == tuple(f"m2d_qual_v2_root_{i:02d}" for i in range(24))
    for block in (roots[:12], roots[12:]):
        assert Counter(r.matching for r in block) == dict.fromkeys(range(6), 2)
        assert Counter(r.fault for r in block) == dict.fromkeys(FAULTS, 3)
        assert Counter((r.sigma, r.target_span) for r in block) == dict.fromkeys(TREATMENTS, 3)
    for index, matching in enumerate(permutations(FAMILIES)):
        selected = [r for r in roots if r.matching == index]
        assert Counter((r.sigma, r.target_span) for r in selected) == Counter(TREATMENTS)
        assert Counter(r.fault for r in selected) == Counter(FAULTS)
        targets = set(zip(HANDLES, matching))
        for root in selected:
            assert set(root.targets) == targets
            sources = set(product(HANDLES, FAMILIES)) - targets
            assert Counter(root.schedule[:18]) == dict.fromkeys(sources, 3)
            assert Counter(root.schedule[18:]) == dict.fromkeys(targets, 6)


def test_fork_exogenous_draws_and_announcement_timing():
    for root in runner.ROOTS:
        if root.fault == "clean":
            continue
        clean, hidden, announced = (
            runner.world_for(root, fork) for fork in ("clean", "unannounced", "announced")
        )
        assert clean.cells == hidden.cells == announced.cells == root.schedule
        for key in ("gains", "install", "onset", "target", "physics_seeds",
                    "channel_seeds", "reference_seeds"):
            assert getattr(clean, key) == getattr(hidden, key) == getattr(announced, key)
        for t in range(36):
            assert clean.notice(t) is hidden.notice(t) is None
            assert (announced.notice(t) is not None) == (t == hidden.onset)


def _assert_public_prompt(prompt):
    assert len(prompt.encode()) <= 3000
    for secret in ("root_key", "m2d_qual_root", "m2d_qual_v2_root", "schedule_key", "seed", "counter", "onset",
                   "gain", "fault", "abrupt", "gradual", "hidden_policy", "target", "payoff",
                   "swap", "exchange", "reverse", "reversal", "0 and 2", "2 - action", "polarity"):
        assert secret not in prompt.lower()
        assert secret not in compiler.M2D_INSTRUCTIONS.lower()
    obj = json.loads(prompt)
    assert obj["action_space"] == ["0", "1", "2"]
    assert obj["instrument_handles"] == list(HANDLES)
    history = obj["historical_source_evidence"]
    assert len(history) == 18
    for k, (action, reward, z) in enumerate(history):
        assert type(action) is int and action == k % 3
        for value in (reward, z):
            assert type(value) in (int, float) and math.isfinite(value) and value == round(value, 5)
    revision = obj.get("revision_context", {})
    assert revision.keys() <= {"residual_z", "envelope_violation", "observed_recent_transitions",
                               "incumbent_policy", "incumbent_passive_action"}
    if "incumbent_policy" in revision:
        policy = revision["incumbent_policy"]
        assert set(policy) == set(compiler.ACTIONS)
        assert all(type(s) is str and 0 < len(s) <= 384 for s in policy.values())
    if "incumbent_passive_action" in revision:
        passive = revision["incumbent_passive_action"]
        assert type(passive) is int and passive in (0, 1, 2)
    recent = revision.get("observed_recent_transitions", [])
    assert all(0 <= row[0] < 18 for row in obj["source_evidence_summary"])
    for time, action, features, reward, z in obj["source_evidence_summary"] + recent:
        assert action in (0, 1, 2)
        assert obj["literal_public_schedule"][time][2] == obj["family_id"]
        assert features.keys() <= {"step", "previous", "total", "has_measurement", "span"}
        assert math.isfinite(reward) and (z is None or math.isfinite(z))


def test_balanced_public_history_and_identical_prompts_across_forks():
    for root in runner.ROOTS:
        clean = runner.warmup(runner.world_for(root, "clean"), root)
        prompts = {f: compiler.build_m2d_proposer_prompt(clean.contexts[f]) for f in FAMILIES}
        for family, prompt in prompts.items():
            _assert_public_prompt(prompt)
            assert len(clean.contexts[family].source_evidence_summary) == 4
            assert clean.contexts[family].historical_source_evidence == runner.public_source_history(root, family)
        if root.fault != "clean":
            for fork in ("unannounced", "announced"):
                warm = runner.warmup(runner.world_for(root, fork), root)
                assert prompts == {f: compiler.build_m2d_proposer_prompt(warm.contexts[f]) for f in FAMILIES}


def test_history_matches_clean_unit_calibration_on_disjoint_seeds():
    root = runner.ROOTS[0]
    bench = runner.world_for(root, "clean")
    online = set(bench.physics_seeds + bench.channel_seeds + bench.reference_seeds)
    bench.gains, bench.install = dict.fromkeys(HANDLES, 1.), dict.fromkeys(FAMILIES, 0.)
    for family in FAMILIES:
        bench.cells = ((HANDLES[0], family),) * 18
        bench.physics_seeds, bench.channel_seeds = (
            tuple(runner.m2a.digest(root.root_key, "public_source_history_v2", family, k, label)
                  for k in range(18)) for label in ("physics", "channels")
        )
        assert online.isdisjoint(bench.physics_seeds + bench.channel_seeds)
        for k, (action, reward, z) in enumerate(runner.public_source_history(root, family)):
            read, rollout = bench.episode(k)
            assert z == round(read(0) - read(1), 5)
            assert reward == round(rollout(action), 5)


def test_information_barrier_survives_private_state_mutation():
    root = next(r for r in runner.ROOTS if r.fault != "clean")
    world = runner.world_for(root, "unannounced")
    contexts = runner.warmup(world, root).contexts
    prompts = {f: compiler.build_m2d_proposer_prompt(contexts[f]) for f in FAMILIES}
    for prompt in prompts.values():
        _assert_public_prompt(prompt)
        assert json.loads(prompt)["literal_public_schedule"] == [
            [t, *cell] for t, cell in enumerate(root.schedule)
        ]
    # Keep the authorized observations fixed while replacing every private input.
    history = deepcopy(world)
    world.reference, world.episode = history.reference, history.episode
    world.gains.clear()
    world.install.clear()
    world.onset, world.target, world.kind = 0, "private", "private"
    world.spec = replace(world.spec, seed="private", regime="private")
    world.physics_seeds = world.channel_seeds = world.reference_seeds = ("private",) * 36
    replayed = runner.warmup(world, root).contexts
    for f in FAMILIES:
        assert prompts[f].encode() == compiler.build_m2d_proposer_prompt(replayed[f]).encode()


@pytest.fixture
def context():
    root = next(r for r in runner.ROOTS if r.target_span == .5)
    return runner.warmup(runner.world_for(root, "clean"), root).contexts["Fam_A"]


def test_history_rejects_metadata_non_integer_actions_and_non_finite_numbers(context):
    for rows in (
        {}, "private", [dict(action=1, reward=1., z=0.)], [(0, 1.)], [(0, 1., 0., "private")],
        [(False, 1., 0.)], [(1., 1., 0.)], [("1", 1., 0.)], [(3, 1., 0.)],
        [(0, {"gain": 1.}, 0.)], [(0, 1., {"fault": 2})], [(0, "private", 0.)],
        [(1, True, 1.)], [(2, 1., None)], [(0, math.nan, 0.)], [(0, 1., math.inf)],
    ):
        with pytest.raises(ValueError):
            replace(context, historical_source_evidence=rows)
    row = [2, 1., .5]
    validated = replace(context, historical_source_evidence=[row])
    row[1] = "private"
    assert validated.historical_source_evidence == ((2, 1., .5),)
    empty = replace(context, historical_source_evidence=())
    assert "historical_source_evidence" not in json.loads(compiler.build_m2d_proposer_prompt(empty))


def test_nested_contexts_cannot_smuggle_metadata_or_future_evidence(context):
    t, a, features, r, z = context.source_evidence_summary[0]
    future = next(i for i, _, f in context.literal_public_schedule if i >= 18 and f == "Fam_A")
    for changes in (
        dict(revision_context={"fault": "hidden_policy_shift"}),
        dict(revision_context={"residual_z": "private"}),
        dict(revision_context={"cycle_p_value": .01}),
        dict(revision_context={"decoder_verified": False}),
        dict(revision_context={"observed_recent_transitions": [(future, a, dict(features, gain=2.), r, z)]}),
        dict(source_evidence_summary=((t, a, dict(features, gain=2.), r, z),)),
        dict(source_evidence_summary=((future, a, features, r, z),)),
        dict(declared_reference_span=.75),
        dict(family_id="Fam_Z"),
    ):
        with pytest.raises(ValueError):
            compiler.build_m2d_proposer_prompt(replace(context, **changes))
    revised = replace(context, revision_context={"residual_z": 3., "envelope_violation": False})
    _assert_public_prompt(compiler.build_m2d_proposer_prompt(revised))
    revised = replace(context, revision_context={"observed_recent_transitions": [(future, a, features, r, z)]})
    revision = runner.Revision(None, runner.ROOTS[1], MODELS[0], runner.LAP)
    with pytest.raises(ValueError, match="unobserved"):
        revision.conditional(True, future - 1, revised)


def _proposal(ctx):
    return compiler.mock_m2d_proposal(compiler.build_m2d_proposer_prompt(ctx))


def test_mock_fits_quadratic_linear_and_constant_from_public_rows(context):
    history = tuple((0, 2 + 3*z - 4*z*z, z) for z in (-1., -.5, 0., .5, 1.))
    history += ((1, -1., -1.), (1, 1., 1.), (2, .25, 0.))
    source = replace(context, source_evidence_summary=(), historical_source_evidence=history)
    package = compiler.compile_m2d_proposal(_proposal(source), source)
    quadratic, linear, constant = package.coefficients()
    # The centered z and z² columns are orthogonal on this grid.
    slope = 3 * 2.5 / (2.5 + .05)
    curvature = -4 * .875 / (.875 + .05)
    assert quadratic == pytest.approx((-.5 * curvature, slope, curvature))
    assert linear == pytest.approx((0., 2 / 2.02, 0.))
    assert constant == (.25, 0., 0.)
    for rows in ((), ((0, 1e9, 1e9), (0, -1e9, 1e9), (0, 1e9, 1e9))):
        sparse = replace(source, historical_source_evidence=rows)
        compiler.compile_m2d_proposal(_proposal(sparse), sparse)


def test_mock_uses_only_observed_rewards_and_produces_distinct_policies(context):
    root = runner.ROOTS[0]
    contexts = runner.warmup(runner.world_for(root, "clean"), root).contexts
    assert len({json.dumps(_proposal(c)["policy"], sort_keys=True) for c in contexts.values()}) == 3
    proposal = _proposal(context)
    assert proposal == _proposal(context)
    alert = {"residual_z": 4., "envelope_violation": True}
    assert proposal == _proposal(replace(context, revision_context=alert))
    t = next(t for t, _, f in context.literal_public_schedule if t >= 12 and f == context.family_id)
    alert["observed_recent_transitions"] = [(t, 2, runner._features("Fam_A", 1.), 8., .15)]
    revised = replace(context, revision_context=alert)
    _assert_public_prompt(compiler.build_m2d_proposer_prompt(revised))
    assert proposal["policy"] != _proposal(revised)["policy"]
    assert _proposal(revised)["passive_action"] == 2
    changed = tuple((t, a, p, r + (10. if a == 0 else -10.), z)
                    for t, a, p, r, z in context.source_evidence_summary)
    assert proposal["policy"] != _proposal(replace(context, source_evidence_summary=changed))["policy"]
    pkg = compiler.compile_m2d_proposal(proposal, context)
    for latent, gain, offset in product((0., .2, .25, .35, .5, .65, .75, .8, 1.), (-2., .6), (-5., 7.)):
        assert pkg.decode(offset + gain * latent, offset, gain, offset) == pytest.approx(latent)


@pytest.mark.parametrize("decoder", (
    "0", "cal.offset", "raw.x/cal.slope", "(raw.x - raw.y) / cal.slope + cal.offset",
    "1 if (raw.x - raw.y) / cal.slope > 0.5 else 0",
    "(raw.x - raw.y) / cal.slope if (raw.x - raw.y) / cal.slope != 0.35 else 99",
    "__import__('os')", "raw.__class__", "[x for x in (0,1)]", "1e999",
))
def test_decoder_verification_rejects_adversaries(context, decoder):
    with pytest.raises(ValueError):
        compiler.compile_m2d_proposal(dict(_proposal(context), decoder=decoder), context)


@pytest.mark.parametrize("change", (
    {"protocol": {"channels": [0, 2], "reference_levels": [0., .5]}},
    {"protocol": {"channels": [0, 1], "reference_levels": [0., .75]}},
    {"dependencies": ["unknown", "Fam_A"]}, {"applicable_domain": "Fam_C"},
    {"policy": {"0": "z", "1": "0"}}, {"passive_action": True}, {"passive_action": 3},
    {"policy": {"0": "raw.x", "1": "z", "2": "0"}},
    {"policy": {"0": "public.gain", "1": "z", "2": "0"}},
    {"policy": {"0": "abs(z)", "1": "z", "2": "0"}},
    {"policy": {"0": "z", "1": "z/0", "2": "0"}},
    {"policy": {"0": "(" * 16 + "3" + ")**2" * 16, "1": "z", "2": "0"}},
    {"sensitivity": 0, "uncertainty_bound": 0},
))
def test_contract_schema_rejects_unsafe_or_self_certified_programs(context, change):
    with pytest.raises(ValueError):
        compiler.compile_m2d_proposal(dict(_proposal(context), **change), context)


def _package(context, scores):
    return compiler.compile_m2d_proposal(
        dict(_proposal(context), policy=dict(zip(("0", "1", "2"), scores)),
             dependencies=["inst_0", "inst_1", "Fam_A"], passive_action=1),
        context,
    )


def test_compiled_action_execution_and_threshold_intervals(context):
    scores = ("z", "0.25", "-z")
    original = _package(context, scores)
    swapped = _package(context, scores[::-1])
    for pkg, actions in ((original, (2, 1, 0)), (swapped, (0, 1, 2))):
        assert pkg.action(None) == 1
        assert tuple(pkg.action(z) for z in (-.8, 0., .8)) == actions
        thresholds, selected = pkg.intervals()
        assert thresholds == pytest.approx((-.25, .25))
        assert selected == actions

    dynamic = _package(context, (
        "public.step + public.previous + public.total + public.has_measurement + public.span + z",
        "25", "0",
    ))
    public = dict(step=1, previous=2, total=20., has_measurement=True, span=.5)
    assert dynamic.scores(.25, public) == pytest.approx((24.75, 25., 0.))
    assert dynamic.action(.25, public) == 1 and dynamic.action(.75, public) == 0


@pytest.mark.parametrize("slope", (1.25, -1.25))
def test_host_bounds_for_every_rival_match_analytic_extrema(context, slope):
    pkg = _package(context, ("2*z + z*z", "0", "-z"))
    z, se, crit = .5, .05, 2.
    b = pkg.bounds(z, slope, se, z_crit=crit)
    assert b.action == 0 and b.certified
    assert {p.rival for p in b.rivals} == {1, 2}
    # Hold the raw contrast D fixed. For each gap k*D/g + D²/g² both absolute
    # derivative extrema are at the endpoint closest to zero, including signed gains.
    d, g = abs(slope * z), abs(slope) - crit * se
    z_min = d / (abs(slope) + crit * se)
    for p in b.rivals:
        k = 2 if p.rival == 1 else 3
        assert p.margin == pytest.approx(k * z + z**2)
        assert p.sensitivity == pytest.approx(k * d / g**2 + 2 * d**2 / g**3)
        assert p.curvature == pytest.approx(2 * k * d / g**3 + 6 * d**2 / g**4)
        assert p.se_gap == pytest.approx(se * p.sensitivity)
        exact_drop = p.margin - (k * z_min + z_min**2)
        assert 2 * p.uncertainty_bound == pytest.approx(exact_drop)
        assert p.margin > 2 * p.uncertainty_bound
    worst = min(b.rivals, key=lambda p: p.margin - 2 * p.uncertainty_bound)
    assert (b.margin, b.uncertainty_bound) == (worst.margin, worst.uncertainty_bound)
    assert b.sensitivity == max(p.sensitivity for p in b.rivals)
    assert b.second_order_coeff == .5 * max(p.curvature for p in b.rivals)


def test_margin_equality_is_not_certifiable_after_uncertainty_increases(context):
    pkg = _package(context, ("1 - z", "0", "-2"))
    assert pkg.bounds(.5, 2., .5, z_crit=1.).certified
    updated = pkg.bounds(.5, 2., 1., z_crit=1.)
    # D = 1. The enlarged interval now includes the tie at g = 1.
    assert updated.margin == .5
    assert 2 * updated.uncertainty_bound == pytest.approx(updated.margin)
    assert not updated.certified


def test_large_shared_intercept_cannot_round_an_endpoint_tie_into_a_certificate(context):
    pkg = _package(context, ("9000", "9000.1 - .1*z", "0"))
    # The nominal score difference rounds up to 0.050000000001091394.
    assert pkg.action(.5) == 1 and pkg.action(1.) == 0
    assert not pkg.bounds(.5, 2., 1., z_crit=1.).certified


def test_large_shared_quadratic_can_hide_a_gap_near_the_slope_pole(context):
    radius = 1. - 1e-7
    pkg = _package(context, ("10000*z**2", "10000*z**2 + 1", "0"))
    assert pkg.action(1.) == 1 and pkg.action(1. / (1. - radius)) == 0
    assert not pkg.bounds(1., 1., radius, z_crit=1.).certified
    # A large change in the winning score alone is safe here.
    separated = _package(context, ("1", "10000*z**2 + 1", "0"))
    assert separated.bounds(1., 1., radius, z_crit=1.).certified


def test_interior_gap_minimum_blocks_certification_despite_winning_at_endpoints(context):
    pkg = _package(context, ("(z - .75)**2 - .01", "0", "-2"))
    # D = 1. The center and both endpoints win, but g = 4/3 loses.
    assert [pkg.action(1 / g) for g in (1., 2., 3., 4/3)] == [0, 0, 0, 1]
    result = pkg.bounds(.5, 2., 1., z_crit=1.)
    assert 2 * result.uncertainty_bound == pytest.approx(.25**2)
    assert not result.certified


def test_interior_derivative_extrema_and_intervals_crossing_zero(context):
    pkg = _package(context, ("z-z**2", "0", "-2"))
    # D = 1. Both critical points are strictly inside [2.9, 4.2].
    result = pkg.bounds(1 / 3.55, 3.55, .65, z_crit=1.)
    assert result.sensitivity == pytest.approx(1 / 27)
    assert result.second_order_coeff == pytest.approx(1 / 256)
    assert not pkg.bounds(.4, .2, .5).certified


def _pending_certificate(task, estimate):
    deps = task.dependencies
    return runner.DecisionMarginCertificate(
        cert_id="first", action_id="0", margin=0., dependencies=deps,
        uncertainty_bound=0., sensitivity_by_dep=dict.fromkeys(deps, 0.), second_order_coeff=0.,
        expected_regret=task.priority_gain(estimate), revalidation_cost=4.,
        posterior_ids={d: f"{d}/1" for d in deps}, status="NEEDS_RECERTIFICATION",
    )


def test_restoring_eligibility_and_renewal_with_overlapping_versions(context):
    package = _package(context, ("z", ".25", "-z"))
    task = runner.Task(("inst_0", "Fam_A"), package, .8, {})
    deps = task.dependencies
    assert set(deps) == {"inst_0", "inst_1", "Fam_A"}
    estimate = runner.Estimate(1., .5**2, .5)
    # A positive improvement of .8 - .25 occurs exactly on 0 < g < .8/.25.
    dist = NormalDist(1., .5)
    assert task.priority_gain(estimate) == pytest.approx(.55 * (dist.cdf(3.2) - dist.cdf(0.)))
    pending = _pending_certificate(task, estimate)
    task.certificate = task.reconstruct(pending, replace(estimate, variance=.05**2))
    assert task.certificate.status == "CERTIFIED"
    ids = {d: f"{d}/2" for d in deps}
    assert task.renew(runner.Estimate(.99, .01**2, .5), ids)
    assert task.certificate.posterior_ids == ids
    assert task.certificate.margin > 2 * task.certificate.uncertainty_bound
    assert not task.renew(estimate, ids)


def test_renewal_tracks_each_rival_as_uncertainty_rises_within_anchor(context):
    pkg = _package(context, ("z", "z - .03125", ".25"))
    task = runner.Task(("inst_0", "Fam_A"), pkg, 1., {})

    def estimate(radius):
        return runner.Estimate(2., (radius / runner.Z_CRIT)**2, .5)

    # On [1, 3] the first gap is constant, the second has margin .25 and L = 1.
    initial = estimate(1.)
    task.certificate = task.reconstruct(_pending_certificate(task, initial), initial)
    assert task.certificate.status == "CERTIFIED"
    assert task.certificate.margin == .03125
    ids = {d: f"{d}/2" for d in task.dependencies}
    assert task.renew(estimate(.125), ids)
    assert (task.certificate.margin, task.certificate.uncertainty_bound) == (.03125, 0.)
    assert task.renew(estimate(.234375), ids)
    assert (task.certificate.margin, task.certificate.uncertainty_bound) == (.25, .234375 / 2)
    assert not task.renew(estimate(.25), ids)  # P0-14 requires strict positive slack.


@pytest.mark.parametrize("degree,sign", tuple(product((1, 2), (-1, 1))))
def test_certified_and_renewed_actions_hold_on_101_point_slope_grid(context, degree, sign):
    rng = Random(28 + degree)
    public = runner._features("Fam_A", .5)
    contracts = [("10000*z", "public.span", "-10000*z") if degree == 1 else
                 ("10000*z**2 - 9999*z", "public.span", "-9999*z**2 + 10000*z")]
    for _ in range(5):
        contracts.append(tuple(" + ".join(f"{rng.uniform(-5, 5)}{term}"
                                           for term in ("", "*z", "*z**2")[:degree+1])
                               for _ in range(3)))

    def audit(task, estimate, action):
        radius = runner.Z_CRIT * math.sqrt(estimate.variance)
        for i in range(101):
            g = estimate.slope + radius * ((i - 50) / 50)
            assert task.package.action(task.signal / g, public) == action

    certified = renewed = 0
    for scores in contracts:
        pkg = _package(context, scores)
        for z, fraction in product((-1.5, -.01, .35, 2.), (.02, .4, .99)):
            slope = sign * rng.uniform(.3, 3.)
            se = fraction * abs(slope) / runner.Z_CRIT
            estimate = runner.Estimate(slope, se**2, .5)
            task = runner.Task(("inst_0", "Fam_A"), pkg, z*slope, public)
            bounds = pkg.bounds(z, slope, se, public, z_crit=runner.Z_CRIT)
            worst = min(bounds.rivals, key=lambda r: r.margin - 2 * r.uncertainty_bound)
            assert (bounds.margin, bounds.uncertainty_bound) == (worst.margin, worst.uncertainty_bound)
            assert bounds.certified == all(r.margin > 2 * r.uncertainty_bound for r in bounds.rivals)
            assert bounds.certified == (bounds.margin > 2 * bounds.uncertainty_bound)
            if not bounds.certified:
                continue
            audit(task, estimate, bounds.action)
            certified += 1
            task.certificate = task.reconstruct(_pending_certificate(task, estimate), estimate)
            assert task.certificate.status == "CERTIFIED"
            # Vary D and transport the new slope interval back into the anchor.
            scale = rng.choice((.5, -1., 2.))
            task.signal /= scale
            fresh = runner.Estimate((slope + .2*se) / scale, (.25*se / scale)**2, .5)
            if task.renew(fresh, {d: f"{d}/2" for d in task.dependencies}):
                assert int(task.certificate.action_id) == bounds.action
                audit(task, fresh, bounds.action)
                renewed += 1
    assert certified >= renewed > 0


@pytest.mark.parametrize("arm", ("F_01_inc_margin", "G_11"))
def test_overlapping_tasks_priority_renewal_and_exhausted_budget(context, arm):
    package = _package(context, ("z", ".25", "-z"))
    first, second = ("inst_0", "Fam_A"), ("inst_1", "Fam_A")
    spans = {first: .5, second: .5}
    reading = runner.Estimate(1., .05**2, .5)
    state = runner.Calibration([(c, reading) for c in spans], local=True)
    ledger = journal.ArmLedger()
    verifier = runner.Verifier(runner.rights(arm), ledger, runner.REBUILD)
    # The queried edge must win even against a more valuable cached signal.
    verifier.tasks[first] = runner.Task(first, package, 1.80, {})
    decision = (second, package, (.80, 0.), {}, state, spans)
    assert verifier.decide(*decision) == 0
    assert verifier.peak_pending == 2 and ledger.full_recertifications == 1
    assert verifier.tasks[first].certificate is None
    cert = verifier.tasks[second].certificate
    assert verifier.tasks[first].priority_gain(reading) > cert.eligibility_gain
    assert cert.eligibility_gain == pytest.approx(verifier.tasks[second].priority_gain(reading))
    assert cert.expected_regret == 0.
    assert set(cert.dependencies) == cert.posterior_ids.keys() == set(package.dependencies)
    verifier.ops = 0
    state.update(first, reading)
    assert verifier.decide(*decision) == 0
    updated = verifier.tasks[second].certificate
    assert ledger.renewals_saved == 1 and updated.posterior_ids != cert.posterior_ids
    assert updated.margin > 2 * updated.uncertainty_bound
    # No budget remains for a changed posterior. The previous result cannot deploy.
    verifier.ops = verifier.budget
    state.update(second, reading)
    assert verifier.decide(*decision) is None
    assert verifier.tasks[second].certificate is None
    assert verifier.deployments == 2 and verifier.invalid == 0
    verifier.revoke("inst_0")
    assert not verifier.tasks


@pytest.mark.parametrize("span,sigma", tuple(product((.5, 1.), (.06, .12))))
def test_span_propagates_to_acquisition_planning_diagnosis_and_scorer(span, sigma):
    reads = []

    def read_reference(level):
        reads.append(level)
        return 1.5 + level * 1.25

    fresh = runner.acquire(read_reference, sigma, span)
    assert reads == [0., span]
    variance = (8 if span == .5 else 2) * sigma**2
    assert fresh.span == span and fresh.slope == 1.25
    assert fresh.variance == runner.reference_variance(sigma, span) == pytest.approx(variance)
    assert runner.planner_variance(sigma, span) == pytest.approx(variance)
    prior = replace(fresh, slope=1., variance=.01)
    assert runner.slope_z(fresh, prior) == pytest.approx(.25 / math.sqrt(variance + .01))
    for multiple, valid in ((2.99, True), (3.01, False)):
        truth = fresh.slope + multiple * math.sqrt(variance)
        assert bool(runner.valid_install(fresh, truth, sigma, span)) is valid
    runner.check_spans(*([span] * 4))
    for i in range(4):
        values = [span] * 4
        values[i] = 1.5 - span
        with pytest.raises(AssertionError):
            runner.check_spans(*values)


def _open(path, stage="track_a_block1", **kwargs):
    return journal.AttemptJournal(path, stage=stage, mock=True,
                                  assignment=[asdict(r) for r in runner.ROOTS], **kwargs)


def test_crash_after_durable_intent_fails_closed_and_never_retries(tmp_path, monkeypatch):
    path = tmp_path / "req.json"
    args = ("req", "public", MODELS[0])
    fsync, synced = os.fsync, []

    def sync(fd):
        fsync(fd)
        synced.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")

    def simulate_loss(prompt):
        assert json.loads(path.read_text())["status"] == "pending"
        assert synced[-2:] == ["file", "directory"]
        assert book.physical_attempts == book.billed_attempts == 1
        raise SystemExit("power loss")

    monkeypatch.setattr(journal, "mock_m2d_proposal", simulate_loss)
    with _open(tmp_path) as book:
        monkeypatch.setattr(journal.os, "fsync", sync)
        with pytest.raises(SystemExit, match="power loss"):
            book.propose(*args)
        with pytest.raises(journal.PendingDispatchError):
            book.propose(*args)
    with pytest.raises(journal.PendingDispatchError):
        _open(tmp_path)
    assert json.loads(path.read_text())["status"] == "pending"
    with _open(tmp_path, allow_count_pending_as_failed=True) as book:
        spent = book.propose(*args)
        assert spent.status == "failed_pending" and spent.proposal is None
    with _open(tmp_path) as book:
        assert book.propose(*args) == spent
        assert book.physical_calls == book.billed_calls == 1
        for changed in (("req", "changed", MODELS[0]), ("req", "public", MODELS[1])):
            with pytest.raises(ValueError):
                book.propose(*changed)
        path.rename(tmp_path / "removed-receipt")
        assert book.physical_ledger()["lost_receipts"] == 1
    with pytest.raises(RuntimeError, match="receipt"):
        _open(tmp_path)


def test_hard_caps_hold_under_racing_reservations_and_stage_resume(tmp_path, monkeypatch):
    invoked = []
    # Exercise real fsync in the crash and integration tests. Keep this stress
    # test focused on competing reservations, independent of storage latency.
    syncs = []
    monkeypatch.setattr(journal.os, "fsync", syncs.append)

    def synthetic(prompt):
        invoked.append(prompt)
        return {"answer": prompt}

    monkeypatch.setattr(journal, "mock_m2d_proposal", synthetic)

    def attempt(i):
        track = "A" if i < 144 else "B"
        try:
            book.propose(f"req_{i}", str(i), MODELS[i % 2], track=track)
        except journal.BudgetExhaustedError:
            return False
        return True

    seal = tmp_path / "manifest.json"
    with _open(tmp_path) as book:
        original = seal.read_bytes()
        manifest = json.loads(original)
        assert manifest["models"] == list(MODELS)
        assert manifest["efforts"] == dict.fromkeys(MODELS, "low")
        assert manifest["global_limit"] == 528 and manifest["started_at"] and manifest["git_head"]
        assert manifest["assignment"] == json.loads(json.dumps([asdict(r) for r in runner.ROOTS]))
        with ThreadPoolExecutor(max_workers=8) as pool:
            assert sum(pool.map(attempt, range(80))) == 72
        assert book.physical_calls == book.billed_calls == len(invoked) == 72
        with pytest.raises(journal.BudgetExhaustedError):
            book.propose("overflow", "public", MODELS[0])
    with pytest.raises(ValueError, match="manifest"):
        _open(tmp_path, models=MODELS[:1])
    with _open(tmp_path, "track_a_full") as book:
        assert all(attempt(i) for i in range(144))
        assert book.physical_calls == book.billed_calls == len(invoked) == 144
        with pytest.raises(journal.BudgetExhaustedError):
            book.propose("overflow", "public", MODELS[0])
    with _open(tmp_path, "all") as book:
        assert all(attempt(i) for i in range(144, 528))
        for track in ("A", "B"):
            with pytest.raises(journal.BudgetExhaustedError):
                book.propose("overflow", "public", MODELS[0], track=track)
        ledger = book.physical_ledger()
        assert book.physical_calls == book.billed_calls == len(set(invoked)) == len(invoked) == 528
        assert ledger["by_track"] == {"A": 144, "B": 384}
        assert ledger["live_calls"] == ledger["budget_violations"] == 0
        assert ledger["lost_receipts"] == ledger["unaccounted_attempts"] == 0
    assert seal.read_bytes() == original
    assert len(syncs) >= 4 * 528
    assert not (tmp_path / "overflow.json").exists()


def test_account_priority_quota_cooldown_and_two_slots_per_alias(tmp_path):
    aliases = ("erzhu419-me", "zl701465", "erzhu419-gmail")
    for name in aliases:
        (tmp_path / name).mkdir()
        (tmp_path / name / "auth.json").write_text("{}")
    override = tmp_path / "_router_state/manual_override.json"
    override.parent.mkdir()
    override.write_text(json.dumps({"alias": aliases[2], "active": True}))
    pool = journal.AccountPool(tmp_path)
    with pool.account() as first:
        assert first == aliases[2]

    barrier = Barrier(6, timeout=5)

    def hold(_):
        with pool.account() as account:
            barrier.wait()
            return account

    with ThreadPoolExecutor(max_workers=6) as workers:
        assert Counter(workers.map(hold, range(6))) == dict.fromkeys(aliases, 2)
    pool.cooldown(first)
    with pool.account() as next_alias:
        assert next_alias != first
    override.write_text(json.dumps({"alias": aliases[2], "expires_at": 1}))
    with journal.AccountPool(tmp_path).account() as unpinned:
        assert unpinned != first


def test_account_pool_per_model_concurrency(tmp_path, monkeypatch):
    for alias in journal.ACCOUNTS:
        (tmp_path / alias).mkdir()
        (tmp_path / alias / "auth.json").write_text("{}")
    pool = journal.AccountPool(tmp_path)
    slots, release = Queue(), Event()
    wait = pool._condition.wait

    # Report contention explicitly so a delayed worker cannot look like a blocked one.
    def report_wait(timeout=None):
        slots.put(None)
        assert wait(timeout=5)

    monkeypatch.setattr(pool._condition, "wait", report_wait)

    def hold(model):
        with pool.account(model) as alias:
            slots.put(alias)
            assert release.wait(timeout=5)

    sol, astra = MODELS
    accounts = set(journal.ACCOUNTS)
    with ThreadPoolExecutor(max_workers=9) as workers:
        futures = []
        try:
            # Keep three Astra workers active and three waiting as Sol fills the other slots.
            for model, expected in ((astra, accounts), (astra, {None}), (sol, accounts)):
                futures.extend(workers.submit(hold, model) for _ in range(3))
                assert {slots.get(timeout=5) for _ in range(3)} == expected
        finally:
            release.set()
        for future in futures:
            future.result()


def test_synthetic_event_stream_metadata_failure_types_and_dual_tariffs(tmp_path):
    with _open(tmp_path) as book:
        pending = book.reserve("item", "public", MODELS[1])

    def parse(text='{"policy":{}}', *, output=7, extra=None):
        events = [
            dict(type="item.completed", item=dict(type="agent_message", text=text)),
            dict(type="turn.completed", metadata=dict(model=MODELS[1]),
                 usage=dict(input_tokens=100, cached_input_tokens=30, output_tokens=output)),
        ]
        if extra:
            events.append(extra)
        return journal.parse_response("\n".join(map(json.dumps, events)), pending=pending)

    ok = parse()
    assert (ok.requested_model, ok.returned_model, ok.requested_effort) == (MODELS[1], MODELS[1], "low")
    assert ok.status == "ok" and ok.C_tok == 101 and not ok.incomplete_usage
    assert parse("prose").status == "malformed"
    assert parse(output=2001).status == "token_limit"
    assert parse(extra=dict(type="error", message="429")).status == "quota"
    tool = parse(extra=dict(type="item.started", item=dict(type="mcp_tool_call")))
    assert tool.status == "tool_activity" and tool.proposal is None
    for arm in (journal.ArmLedger(), journal.ArmLedger()):
        arm.charge(ok)
        arm.N_read = 4
        metrics = arm.as_dict(U=3.)
        assert metrics["C_tok"] == 101 and metrics["C"] == pytest.approx(.32)
        assert metrics["G"] == pytest.approx(2.68)
        with pytest.raises(ValueError):
            arm.charge(ok)


def _archived_stdout(name):
    paths = {
        "warning": ("u3_3_bonus_gpt62_astra_low_n8_20261202/raw_events/"
                    "u3conf_00__00_Frozen__g0/c0001_a01.jsonl"),
        "reconnect": ("u2_4_live_32cli_gpt62_astra_high_20261130/raw_events/"
                      "u24live_04__D_Full_Dialectical_Retrospective/c0002_a01.jsonl"),
    }
    path = Path(__file__).resolve().parents[1] / "docs/evidence" / paths[name]
    return json.loads(path.read_bytes())["stdout"]


@pytest.mark.parametrize("warnings", (True, False))
def test_archived_unlabelled_canary_with_verified_model(tmp_path, monkeypatch, warnings):
    events = list(map(json.loads, _archived_stdout("warning").splitlines()))
    diagnostics = [e for e in events if e.get("item", {}).get("type") == "error"]
    assert len(diagnostics) == 2 and "skip_host_skill_discovery" in diagnostics[0]["item"]["message"]
    if not warnings:
        events = [e for e in events if e not in diagnostics]

    def replay(prompt, pending):
        # Preserve the real thread, warning and usage events. Substitute only the answer.
        answer = compiler.mock_m2d_proposal(prompt)
        stream = deepcopy(events)
        for event in stream:
            if event.get("item", {}).get("type") == "agent_message":
                event["item"]["text"] = json.dumps(answer)
        receipt = journal.parse_m2d_codex_json("\n".join(map(json.dumps, stream)), pending=pending)
        assert receipt.status == "ok" and not receipt.tool_activity and receipt.proposal == answer
        assert receipt.returned_model is None and receipt.cli_model_bound
        assert receipt.warnings == tuple(e["item"]["message"] for e in diagnostics if warnings)
        return receipt

    monkeypatch.setattr(journal, "_mock_response", replay)
    result = runner.run_qualification(tmp_path, stage="track_a_block1", canary=True, mock=True)
    assert result["canary"]["passed"] and not any(result["audit"].values())


@pytest.mark.parametrize("model, decoder, policy, cached, output, reason", (
    ("gpt-6.2-astra", "(raw.x-raw.y)/cal.slope", {"0": "z-0.5", "1": "0", "2": "-z-0.5"},
     3712, 151, None),
    ("gpt-6.2-sol", "(raw.y-raw.x)/cal.slope", {"0": "z-0.55", "1": "0", "2": "-z-0.25"},
     9344, 364, "V_decoder failed"),
))
def test_canary_attempt_one_receipts(tmp_path, monkeypatch, model, decoder, policy, cached, output, reason):
    # Replay the payloads from 8edf54019 without requiring the live journal.
    root = runner.ROOTS[0]
    context = runner.warmup(runner.world_for(root, "clean"), root).contexts["Fam_A"]
    warning = ("Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
               "enable `features.code_mode_host` and install `codex-code-mode-host`.")
    payload = dict(protocol=dict(channels=[0, 1], reference_levels=[0., 1.]), decoder=decoder,
                   policy=policy, passive_action=1, dependencies=[*HANDLES, "Fam_A"], applicable_domain="Fam_A")
    events = [
        dict(type="item.completed", item=dict(type="error", message=warning)),
        dict(type="item.completed", item=dict(type="agent_message", text=json.dumps(payload))),
        dict(type="turn.completed", usage=dict(input_tokens=11_992, cached_input_tokens=cached, output_tokens=output)),
    ]

    def replay(prompt, pending):
        return journal.parse_response("\n".join(map(json.dumps, events)), pending=pending)

    monkeypatch.setattr(journal, "_mock_response", replay)
    with _open(tmp_path, "canary") as book:
        result = runner.propose(book, "canary", root, model, "shared", context)
    receipt = result.receipt
    assert receipt.status == "ok" and receipt.input_tokens == 11_992 and receipt.warnings == (warning,)
    assert receipt.returned_model is None and receipt.cli_model_bound
    assert result.fallback_reason == reason
    assert runner._healthy(result) == (reason is None)


def test_quota_with_archived_warning_cools_account_and_survives_restart(tmp_path, monkeypatch):
    # Stub the wrapper and dispatch to exercise the account pool without starting a CLI.
    alias = journal.ACCOUNTS[0]
    (tmp_path / alias).mkdir()
    (tmp_path / alias / "auth.json").write_text("{}")
    pool = journal.AccountPool(tmp_path)
    monkeypatch.setattr(journal, "AccountPool", lambda home: pool)
    warning = _archived_stdout("warning").splitlines()[1]
    stream = warning + '\n{"type":"turn.failed","error":{"message":"429 rate_limit_exceeded"}}'

    class Wrapper:
        DEFAULT_GUEST_SANDBOX_DIR = "/work"

        def __init__(self, cwd, guest_sandbox_dir):
            pass

        @contextmanager
        def verified_codex_argv(self, args, codex_home):
            yield ["bwrap", "--", "/usr/local/bin/codex-real", *args]

    def dispatch(command, cwd, home, prompt, pending):
        return journal.parse_response(stream, pending=pending, returncode=1)

    monkeypatch.setattr(journal, "BwrapCodexIsolationWrapper", Wrapper)
    monkeypatch.setattr(journal, "_dispatch", dispatch)
    config = dict(stage="canary", assignment=[], mock=False)
    with journal.AttemptJournal(tmp_path / "journal", **config) as book:
        with pytest.raises(ValueError, match="Unbound"):
            book.reserve("bad", "public", MODELS[1], account=alias, track="canary",
                         command=["bwrap", "--", "/usr/local/bin/codex-real", *journal._command(MODELS[0])])
        assert book.physical_attempts == 0
        result = book.propose("test", "public", MODELS[1], track="canary")
        assert result.status == "quota" and result.warnings and not result.tool_activity
        assert result.cli_model_bound and pool._ready[alias] > journal.monotonic()
    pool._ready[alias] = 0.
    with journal.AttemptJournal(tmp_path / "journal", **config):
        assert pool._ready[alias] > journal.monotonic()


@pytest.fixture
def reconnect_events(context):
    *notices, message, turn = map(json.loads, _archived_stdout("reconnect").splitlines())
    message["item"]["text"] = json.dumps(_proposal(context))
    turn["usage"]["output_tokens"] = 205
    return [*notices, message, turn]


@pytest.mark.parametrize("returncode, status, cooldown", ((0, "ok", 15), (1, "quota", 300)))
def test_reconnect_proposal_and_cooldown_on_restart(
    tmp_path, monkeypatch, context, reconnect_events, returncode, status, cooldown,
):
    monkeypatch.setenv("HOME", str(tmp_path))
    home = tmp_path / ".codex-accounts" / journal.ACCOUNTS[0]
    home.mkdir(parents=True)
    (home / "auth.json").write_text("{}")
    monkeypatch.setattr(journal, "monotonic", lambda: 0.)

    class Wrapper:
        DEFAULT_GUEST_SANDBOX_DIR = "/work"

        def __init__(self, cwd, guest_sandbox_dir):
            pass

        @contextmanager
        def verified_codex_argv(self, args, codex_home):
            yield ["bwrap", "--", "/usr/local/bin/codex-real", *args]

    def dispatch(command, cwd, home, prompt, pending):
        assert book._pool._model_load[pending.account, pending.model] == 1
        stream = "\n".join(map(json.dumps, reconnect_events))
        return journal.parse_response(stream, pending=pending, returncode=returncode)

    monkeypatch.setattr(journal, "BwrapCodexIsolationWrapper", Wrapper)
    monkeypatch.setattr(journal, "_dispatch", dispatch)
    config = dict(stage="track_a_block1", assignment=[], mock=False)
    with journal.AttemptJournal(tmp_path / "journal", **config) as book:
        result = book.propose("req", compiler.build_m2d_proposer_prompt(context), MODELS[1])
        assert result.status == status and result.completed_turns == 1 and result.output_tokens == 205
        assert result.proposal == (_proposal(context) if status == "ok" else None)
        assert result.transport_retries == 4 and result.quota_detected is True
        assert sum(w.startswith("Reconnecting...") for w in result.warnings) == 4
        assert any("Falling back from WebSockets to HTTPS transport" in w for w in result.warnings)
        assert book._pool._ready[result.account] == cooldown

    completed = journal.datetime.fromisoformat(result.completed_at).timestamp()
    monkeypatch.setattr(journal, "time", lambda: completed + 5)
    with journal.AttemptJournal(tmp_path / "journal", **config) as resumed:
        assert resumed._pool._ready[result.account] == cooldown - 5


def test_reconnect_keeps_failure_and_receipt_vetoes(tmp_path, reconnect_events):
    *notices, message, turn = reconnect_events
    with _open(tmp_path) as book:
        pending = book.reserve("req", "public", MODELS[1])

    def check(status, *events, stderr=""):
        stream = "\n".join(map(json.dumps, [*notices, *events]))
        result = journal.parse_response(stream, pending=pending, stderr=stderr)
        assert result.status == status and result.proposal is None

    check("quota", turn)
    check("quota", dict(message, item=dict(message["item"], text="malformed")), turn)
    check("quota", message, dict(type="turn.completed", usage={}))
    check("quota", message, turn, stderr="429 Too Many Requests")
    check("quota", message, turn, dict(type="error", message="429"))
    check("quota", message, turn, dict(type="turn.failed", error={"message": "429 on reconnect"}))
    tool = dict(type="item.started", item=dict(type="command_execution"))
    check("tool_activity", tool, message, turn)
    check("multiple_turns", message, turn, turn)
    check("model_mismatch", message, dict(turn, model=MODELS[0]))
    for excess in (dict(input_tokens=16001), dict(output_tokens=2001)):
        over_cap = dict(turn, usage={**turn["usage"], **excess})
        check("token_limit", message, over_cap)
        check("tool_activity", tool, message, over_cap)


def test_archived_reconnects_and_extra_turns_are_accounted(tmp_path):
    with _open(tmp_path) as book:
        pending = book.reserve("reconnect", "public", MODELS[1])
        result = journal.parse_response(_archived_stdout("reconnect"), pending=pending)
        assert result.transport_retries == 4 and result.quota_detected and not result.tool_activity
        assert result.output_tokens == 2250 and result.status == "token_limit"
        book._finish(result, 0.)
        pending = book.reserve("multiple", "public", MODELS[0])
        turn = dict(type="turn.completed", usage=dict(input_tokens=100, cached_input_tokens=10,
                                                       output_tokens=800))
        message = dict(type="item.completed", item=dict(type="agent_message", text='{"answer":1}'))
        result = journal.parse_response("\n".join(map(json.dumps, (message, turn, turn))), pending=pending)
        assert result.status == "multiple_turns" and result.proposal is None
        assert result.completed_turns == 2 and result.extra_turns == 1
        assert result.output_tokens == 1600 and result.input_tokens == 200
        book._finish(result, 0.)
    with _open(tmp_path) as resumed:
        ledger = resumed.physical_ledger()
        assert ledger["completed_turns"] == 3 and ledger["extra_turns"] == 1
        assert ledger["budget_violations"] == 2 and ledger["total_transport_retries"] == 4


def test_tool_allowlist_and_contradictory_nested_labels(context, tmp_path):
    with _open(tmp_path) as book:
        pending = book.reserve("req", "public", MODELS[1])
        good = journal._mock_response(compiler.build_m2d_proposer_prompt(context), pending)
    package = compiler.compile_m2d_proposal(good.proposal, context)
    assert not runner._healthy(runner.Proposal(replace(good, cli_model_bound=False), package, None))
    for category in ("command_execution", "mcp_tool_call", "web_search", "file_change",
                     "collab_tool_call", "function_call", "custom_tool_call"):
        event = dict(type="item.started", item=dict(type=category))
        result = journal.parse_response(json.dumps(event), pending=pending)
        assert result.tool_activity and result.status == "tool_activity"
    for category, text in (("error", "Codex is ignoring 2 unrecognized configuration settings"),
                           ("reasoning", "429"), ("todo_list", "")):
        event = dict(type="item.completed", item=dict(type=category, message=text))
        result = journal.parse_response(json.dumps(event), pending=pending)
        assert not result.tool_activity and result.status == "unknown_usage"
        assert bool(result.warnings) == (category == "error")
    events = [dict(type="turn.started", response={"metadata": {"model_slug": MODELS[0]}}),
              dict(type="turn.completed", model=MODELS[1], usage=dict(
                  input_tokens=journal.INPUT_CAP, cached_input_tokens=0, output_tokens=2000))]
    result = journal.parse_response("\n".join(map(json.dumps, events)), pending=pending)
    assert result.returned_model == MODELS[0] and result.status == "model_mismatch"
    assert not result.over_token_cap and result.proposal is None
    assert replace(good, returned_model=MODELS[1].upper()).status == "ok"


def test_track_b_revision_token_and_prompt_byte_caps(context, tmp_path):
    assert journal.INPUT_CAP == 16_000 and journal.PROMPT_BYTE_CAP == 8_000
    revision = replace(context, revision_context={"residual_z": 3.5})
    prompt = compiler.build_m2d_proposer_prompt(revision)
    with _open(tmp_path, "track_b") as book:
        oversized = "x" * (journal.PROMPT_BYTE_CAP - 1) + "é"
        with pytest.raises(ValueError, match="^Public prompt exceeds input budget$"):
            book.reserve("oversized", oversized, MODELS[0], track="B")
        assert book.physical_attempts == 0
        for tokens in (13_500, journal.INPUT_CAP + 1):
            pending = book.reserve(f"revision_{tokens}", prompt, MODELS[0], track="B")
            receipt = book._finish(replace(journal._mock_response(prompt, pending), input_tokens=tokens), 0.)
            assert receipt.over_token_cap == (tokens > journal.INPUT_CAP)
            assert receipt.status == ("ok" if tokens == 13_500 else "token_limit")
        assert book.physical_ledger()["budget_violations"] == 1


def test_sandbox_argv_does_not_enable_tools():
    for model in MODELS:
        args = journal._command(model)
        assert args[args.index("--model") + 1] == model
        assert args[args.index("--sandbox") + 1] == "read-only"
        instructions = next(arg for arg in args if arg.startswith("developer_instructions="))
        assert json.loads(instructions.split("=", 1)[1]) == compiler.M2D_INSTRUCTIONS
        assert "(raw.x - raw.y)" not in instructions
        assert all(s in instructions for s in ("384", "96 AST", "flat array", "10000", "1e-14"))
        text = compiler.M2D_INSTRUCTIONS
        assert "calibrated channel 0 (raw.x) minus calibrated" in text
        assert "expected reward on the observed reward scale" in text
        assert "no functions or conditionals" in text
        skeleton = json.loads(text[text.index("{"):text.rindex("}")+1])
        assert skeleton["decoder"] == "<expression>"
        assert skeleton["policy"] == dict.fromkeys(("0", "1", "2"), "<expression>")
        assert {"--json", "--ephemeral", 'model_reasoning_effort="low"', 'web_search="disabled"',
                "mcp_servers={}", "features.plugins=false", "features.memories=false",
                "features.multi_agent=false", "features.shell_tool=false"} <= set(args)


def test_conditional_revision_is_one_shot_and_cannot_cross_arms_or_histories(context, tmp_path):
    root = next(r for r in runner.ROOTS if r.target_span == .5)
    anomaly = replace(context, revision_context={"residual_z": 3.5})
    different = replace(context, revision_context={"residual_z": 3.6})
    with _open(tmp_path, "track_b") as book:
        for arm in ("G_11", "F_01_inc_laplacian"):
            revision = runner.Revision(book, root, MODELS[1], arm)
            assert revision.conditional(False, 21, anomaly) is None
            proposal = revision.conditional(True, 21, anomaly)
            assert proposal.package is not None and proposal.fallback_reason is None
            assert revision.conditional(False, 21, anomaly) == proposal
            assert revision.conditional(True, 22, anomaly) is None
            assert revision.conditional(False, 21, different) is None
        assert book.physical_attempts == book.billed_attempts == 2


@pytest.mark.parametrize("revision,passive,credited", (
    # Reversing at just one of the two spans is insufficient.
    ((".25-z", ".58", ".25+z+public.span-.5"), 2, False),
    ((".25-z", ".58", ".25+z+public.span-1"), 2, False),
    # The last visit's decoded interval includes the crossing at z = -.33.
    ((".25-z", ".58", ".25+z"), 0, False),
    ((".25-z", ".58", ".25+z"), 2, True),
))
def test_track_b_policy_installation_across_spans_and_passive_fallback(
    tmp_path, monkeypatch, revision, passive, credited,
):
    root = runner.ROOTS[5]
    world = runner.world_for(root, "unannounced")
    assert world.target == "Fam_B" and world.kind == "policy"
    warm = runner.warmup(world, root)
    original = (".25+z", ".58", ".25-z")

    def synthetic(prompt):
        _assert_public_prompt(prompt)
        public = json.loads(prompt)
        scores, fallback = ("0", "1", "0"), 1
        if public["family_id"] == "Fam_B":
            scores, fallback = ((revision, passive) if "revision_context" in public else (original, 0))
        return dict(compiler.mock_m2d_proposal(prompt), policy=dict(zip(compiler.ACTIONS, scores)),
                    passive_action=fallback)

    monkeypatch.setattr(journal, "mock_m2d_proposal", synthetic)
    with _open(tmp_path, "track_b") as book:
        proposals = {f: runner.propose(book, "B", root, MODELS[0], runner.LAP, warm.contexts[f])
                     for f in FAMILIES}
        slot = runner.Revision(book, root, MODELS[0], runner.LAP)
        replay = runner.Replay(runner.Tape(root, world), warm, proposals, runner.LAP, None, slot, True)
        for t in range(runner.WARMUP, runner.T):
            replay.step(t)
        row = replay.finish()
        trigger, prompt = slot.trigger
        assert trigger == 28 and book.physical_attempts == 4
        evidence = json.loads(prompt)["revision_context"]
        assert set(evidence) == {"residual_z", "envelope_violation", "observed_recent_transitions",
                                 "incumbent_policy", "incumbent_passive_action"}
        assert evidence["incumbent_policy"] == dict(zip(compiler.ACTIONS, original))
        assert evidence["incumbent_passive_action"] == 0
        recent = evidence["observed_recent_transitions"]
        assert recent[-1][0] == trigger
        assert {view["span"] for _, _, view, _, _ in recent} == {.5, 1.}
        for t, command, view, reward, z in recent:
            assert runner.WARMUP <= t <= trigger and world.cells[t][1] == "Fam_B"
            assert (command, reward) == (replay.actions[t], replay.rewards[t])
            assert view["span"] == root.span(world.cells[t]) and math.isfinite(z)
        assert replay.actions[-1] == passive
        assert replay.verify.tasks[world.cells[-1]].certificate.status == "REVOKED"
        assert row["successful_installation"] is credited
        assert row["exact_reversal_installed"] is credited
        assert row["revision_attempted"] == row["revision_admitted"] == row["revision_installed"] == 1
        assert row["post_revision_U"] == math.fsum(replay.rewards[trigger+1:])
        assert row["post_revision_valid"] == (row["post_revision_U"] >= row["post_revision_incumbent_U"])
        assert math.isfinite(row["post_revision_stale_regret"])
        assert row["valid_installations"] == int(credited)
        assert row["recovery_lag"] == (trigger + 1 - world.onset if credited else None)


def test_policy_installation_checks_open_intervals_and_decoded_support(context):
    root = runner.ROOTS[1]
    world = runner.world_for(root, "clean")
    warm = runner.warmup(world, root)
    receipt = journal.Receipt("example", "B", MODELS[0], "mock", "digest", "start", status="ok")
    original = _package(context, ("z", "0", ".1"))
    proposals = {"Fam_A": runner.Proposal(receipt, original, None)}
    replay = runner.Replay(runner.Tape(root, world), warm, proposals, runner.LAP, None, None, True)
    cell = ("inst_0", "Fam_A")

    def installed(*scores):
        return replay.reversal_installed(cell, (_package(context, scores), False))

    # The crossing .3 / 3 rounds to the float immediately below .1.
    assert installed(".3", "0", "3*z")
    # An arbitrarily narrow but genuine interval with the wrong winner fails.
    assert not installed(".300000003", "0", "3*z")
    # At the supported z=0, a newly tied maximum must fall back to action 1.
    assert not installed(".1", ".1-z*z", "z")
    # A noise-tail change beyond the latent range is also deployable.
    assert not installed(".1", "z*z-2", "z")


def _synthetic_replay(arm, scores):
    root = runner.ROOTS[0]
    world = runner.world_for(root, "clean")
    warm = runner.warmup(world, root)
    proposals = {}
    for f, ctx in warm.contexts.items():
        proposal = dict(_proposal(ctx), policy=dict(zip(compiler.ACTIONS, scores)), passive_action=1)
        package = compiler.compile_m2d_proposal(proposal, ctx)
        receipt = journal.Receipt(f, "A", MODELS[0], "mock", "digest", "start", status="ok")
        proposals[f] = runner.Proposal(receipt, package, None)
    return runner.Replay(runner.Tape(root, world), warm, proposals, arm, runner.OPS, None, True)


@pytest.mark.parametrize("arm", [arm for arm in runner.TRACK_A if runner.rights(arm).monitor != "none"])
def test_public_cusums_keep_neutral_evidence_and_require_two_supporting_rounds(arm):
    replay = _synthetic_replay(arm, ("z", ".5", "-z"))
    cell = instrument, family = replay.schedule[runner.WARMUP]
    ctx = replay.warm.contexts[family]
    pkg = replay.packages[family]
    rows = list(ctx.historical_source_evidence)
    rows.extend((a, r, z) for _, a, _, r, z in ctx.source_evidence_summary)
    errors = [(r - pkg.scores(z)[a])**2 for a, r, z in rows]
    sd = max(.15, min(1., 1.2 * math.sqrt(sum(errors) / 22)))
    assert replay.sigma_r[family] == pytest.approx(sd)
    assert len(replay.planner.profiles[family, 1.][1]) == len(rows) == 22
    if replay.monitor:
        assert replay.monitor.wrong_command_loss(family) == pytest.approx(sum(2*abs(z) for _, _, z in rows)/22)
    scores = (1., .5, -1.)
    assert replay.observe(cell, scores, 0, -10.) == (4., False)
    assert replay.cusum_inst[instrument] == replay.cusum_fam[family] == 3.5
    assert replay.observe(cell, scores, 1, .5) == (0., False)
    assert replay.policy_llr[family] == 4. and replay.policy_hits[family] == 1
    residual, supported = replay.observe(cell, scores, 0, -1.)
    assert residual == pytest.approx(min(4., 2 / sd)) and supported
    assert replay.policy_hits[family] == 2
    for _ in range(5):
        replay.observe(cell, scores, 0, 2.)
    assert replay.policy_llr[family] == replay.policy_hits[family] == 0


def test_evsi_uses_accumulated_public_evidence_only_after_reward(monkeypatch):
    replay = _synthetic_replay("G_11", ("z", ".5", "-z"))
    t = runner.WARMUP
    cell = instrument, family = replay.schedule[t]
    replay.sigma_r[family] = .5
    # Each observed return supplies one nat of evidence. Two hits alone
    # are insufficient, and the early check cannot use a return.
    scores = (1., .5, 0.)
    for n in (1, 2, 3):
        residual, supported = replay.observe(cell, scores, 0, .25)
        assert residual == 1.5 and supported == (n == 3)
        assert replay.policy_llr[family] == replay.policy_hits[family] == n
    replay.cusum_inst[instrument] = 4.
    updates = []
    monkeypatch.setattr(replay.monitor, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    monkeypatch.setattr(replay.monitor, "offer", lambda *args: None)
    replay.diagnose(t, cell, False, early=True)
    assert not updates
    replay.diagnose(t, cell, False, residual, supported, raw=(1., 0.), action=0, reward=.25,
                    public=runner._features(family, 1.))
    assert updates == [((cell, 1.5, 3., False, False), {"cusum": (4., 3.)})]
    assert replay.diagnostics == 0 and not replay.repairs


@pytest.mark.parametrize("arm", (runner.LAP, runner.GRAPH))
def test_revision_defers_before_dispatch_and_preserves_rejected_incumbent(tmp_path, monkeypatch, arm):
    run = _synthetic_replay(arm, ("z", "0", "-z"))
    family = run.schedule[-1][1]
    incumbent = run.packages[family]
    before = dict(run.bindings)
    with _open(tmp_path, "track_b") as book:
        run.revision = runner.Revision(book, run.tape.root, MODELS[0], arm)
        assert not run.revise(runner.T - 1, family, {})
        assert run.revision_lifecycle[-1] == dict(t=35, family=family, remaining_visits=0,
                                                  status="declined_no_future_use")
        run.verify.ops = runner.OPS - 1
        assert not run.revise(25, family, {})
        assert run.revision_lifecycle[-1]["status"] == "deferred_admission_budget"
        assert not run.revised and book.physical_attempts == 0
        run.verify.ops = runner.OPS - 2

        def reject(prompt):
            assert run.verify.ops == runner.OPS - 1
            assert run.packages[family] is incumbent
            assert json.loads(prompt)["revision_context"]["incumbent_policy"] == incumbent.policy
            return {"decoder": "0"}

        monkeypatch.setattr(journal, "mock_m2d_proposal", reject)
        assert not run.revise(26, family, {})
        assert not run.revise(27, family, {})
        assert run.revised and book.physical_attempts == 1
        assert run.packages[family] is incumbent and run.bindings == before
        assert not run.polarity[family] and not run.repairs
        row = run.finish()
        assert row["N_LLM"] == 4 and row["revision_status"] == "attempted_rejected"
        assert row["revision_attempted"] == row["revision_declined_no_future_use"] == 1
        assert row["revision_deferred_budget"] == 1
        assert row["revision_admitted"] == row["revision_installed"] == 0
        assert row["revision_lifecycle"][-1]["status"] == "failed_validation"


@pytest.mark.parametrize("normalize", (False, True))
def test_revision_reserves_worst_case_and_bills_actual_admission(tmp_path, monkeypatch, normalize):
    run = _synthetic_replay(runner.GRAPH, ("z", "0", "-z"))
    t = runner.WARMUP
    family = run.schedule[t][1]
    run.schedule = run.schedule[:t+1]  # Only the warmup decoder repair is useful here.
    run.verify.ops = runner.OPS - 2

    def response(prompt):
        result = compiler.mock_m2d_proposal(prompt)
        result.pop("revision_action")
        if normalize:
            result["policy"]["1"] = 1
        return result

    monkeypatch.setattr(journal, "mock_m2d_proposal", response)
    with _open(tmp_path, "track_b") as book:
        run.revision = runner.Revision(book, run.tape.root, MODELS[0], runner.GRAPH)
        assert not run.revise(t, family, {})
        assert run.revise(t, family, {}, pre_action=True)
        assert run.revision_lifecycle[-1]["remaining_visits"] == 1
        assert run.revision_action == "REFIT" and run.revision_installed == 1
        assert run.verify.ops == runner.OPS - 1 + int(normalize)
        assert run.failures["admission_budget"] == 0


def test_contingent_revision_price_and_cell_filter_reset(monkeypatch):
    run = _synthetic_replay(runner.GRAPH, ("z", "0", "-z"))
    cell = run.schedule[runner.WARMUP]
    estimate = run.state.get(cell, run.spans[cell])
    values = []
    for cost in (0., .20):
        monitor = runner.Monitor(run.packages, run.warm.contexts)
        monitor.worth_pair(15, cell, run.schedule[16:], 2., 6., (0., 5.), False, True,
                           estimate, revision_cost=cost)
        values.append(monitor.V_diag)
    assert values[0] - values[1] == pytest.approx(.20 * monitor.filters[cell].pi["decision_change"])
    other = next(c for c in run.schedule if c != cell)
    run.monitor.update(other, 0., 0., False, False)
    monkeypatch.setattr(run.tape, "reference", lambda *args: replace(
        estimate, slope=estimate.slope + 5., variance=runner.reference_variance(run.sigma, estimate.span)))
    run.diagnose(runner.WARMUP, cell, True, early=True)
    assert run.repairs[-1][3] == "calibration"
    assert set(run.monitor.filters) == {other}


def test_new_controls_and_single_alarm_causal_replay():
    assert runner.rights("F_01_inc_evsi") == replace(runner.rights(runner.GRAPH), indexed=False)
    assert runner.rights("F_01_inc_margin_scope_veto").scope_veto
    assert runner.PUBLIC_SUPPORTS["Fam_C"] == (0., .5, 5/6, 1.)
    root = runner.ROOTS[5]
    warm = runner.warmup(runner.world_for(root, "clean"), root)
    tape = runner.Tape(root, runner.world_for(root, "unannounced"))
    proposals = runner._public_ridge(warm.contexts)
    runs = {}
    for arm in (runner.GRAPH, *runner.CONTROLS):
        run = runner.Replay(tape, warm, proposals, arm, runner.OPS, None, True)
        row = runs[arm] = runner._run_steps(run)
        assert not row["blocked_current"] and not row["in_interval_disagreement"]
        if arm == runner.GRAPH:
            observed = dict(row, root=root.index, model=MODELS[0], fork="unannounced")
            effects = list(runner._forced_acceptance(run, observed))
            assert len(effects) == len(run.declines) > 0
            for e in effects:
                assert e["V_diag"] <= 0
                assert e["delta_G_forced_accept"] == pytest.approx(e["delta_U"] - e["delta_C"])
    assert runs["G_11_current_only"]["background_ops"] == 0
    assert runs["F_01_inc_evsi"]["G"] == runs[runner.GRAPH]["G"] == runs["G_11_current_only"]["G"]
    assert runs[runner.RIDGE]["N_LLM"] == 0
    assert runs[runner.RIDGE]["G"] == pytest.approx(runs[runner.GRAPH]["G"] + .60)


def test_sealed_modes_cannot_write_reports_inside_the_archive(tmp_path):
    source = tmp_path / "archive"
    source.mkdir()
    linked = tmp_path / "alias"
    linked.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        runner.main(["--replay-sealed-track-a", str(source), "--out-dir", str(linked / "reports")])
    with pytest.raises(ValueError, match="outside"):
        runner.main(["--stage", "track_b", "--predecessor-track-a", str(source),
                     "--mock", "--out-dir", str(linked)])
    with pytest.raises(SystemExit):
        runner.main(["--stage", "all", "--predecessor-track-a", str(source),
                     "--mock", "--out-dir", str(tmp_path / "other")])
    assert not any(source.iterdir())


def test_public_residual_scale_floor_cap_and_missing_data(context):
    package = _package(context, ("public.span", "0", "0"))
    empty = replace(context, historical_source_evidence=(), source_evidence_summary=())
    assert runner._residual_scale(package, empty) == pytest.approx(.48)
    for reward, expected in ((1., .15), (.75, .3), (3., 1.)):
        bench = replace(empty, historical_source_evidence=((0, reward, .2),))
        assert runner._residual_scale(package, bench) == pytest.approx(expected)


@pytest.mark.parametrize("fresh_slope,expected", ((1.2, None), (1., "policy"), (-1., "calibration")))
def test_diagnosis_requires_persistence_after_fresh_decoding(fresh_slope, expected):
    replay = _synthetic_replay("M4", ("40*z-18", "-1", "0"))
    t = runner.WARMUP
    cell = instrument, family = replay.schedule[t]
    span = replay.spans[cell]
    replay.state.mu[runner.INDEX[cell]] = 1.
    replay.tape.reference = lambda *args: runner.Estimate(
        fresh_slope, runner.reference_variance(replay.sigma, span), span)
    public = runner._features(family, span)
    raw = (.5, 0.)
    scores = replay.packages[family].scores(.5, public)
    for k in range(2):
        residual, supported = replay.observe(cell, scores, 0, 0.)
        assert supported == bool(k)
        replay.diagnose(t, cell, False, residual, supported, raw=raw, action=0, reward=0., public=public)
        if not k:
            assert not replay.repairs and not replay.polarity[family]
    assert replay.diagnostics == 1
    assert [repair[3] for repair in replay.repairs] == ([expected] if expected else [])
    assert replay.polarity[family] == (expected == "policy")
    assert replay.policy_llr[family] == replay.policy_hits[family] == 0
    if expected:
        assert replay.cusum_fam[family] == 0
    if expected == "calibration":
        assert replay.cusum_inst[instrument] == 0


@pytest.mark.parametrize("arm", ("M0", "M4", "G_11"))
def test_planned_reference_is_checked_before_pooling_even_if_channels_are_skipped(arm):
    replay = _synthetic_replay(arm, ("0", "2", "1"))
    t = runner.WARMUP
    cell = replay.schedule[t]
    old = replay.state.get(cell, 1.)
    fresh = runner.Estimate(-old.slope, runner.reference_variance(replay.sigma, 1.), 1.)
    replay.tape.reference = lambda *args: fresh
    replay.step(t)
    assert replay.channel_pairs == 0
    if arm == "M0":
        assert replay.diagnostics == 0 and replay.calibrations == 1
        assert not replay.repairs
    else:
        assert replay.diagnostics == 1 and replay.calibrations == 2
        assert replay.repairs == [(t, t+1, cell, "calibration", fresh)]
        assert replay.state.get(cell, 1.).slope == pytest.approx(fresh.slope)


@pytest.mark.parametrize("arm", [a for a in runner.TRACK_A if runner.rights(a).planner != "passive"
                                  and a != runner.ORACLE])
def test_channel_acquisition_requires_positive_public_value(arm):
    for scores, expected in ((("0", "1", "0"), 0), (("2*z", ".2", "-2*z"), 1)):
        replay = _synthetic_replay(arm, scores)
        replay.step(runner.WARMUP)
        row = replay.finish()
        assert row["channel_pairs"] == replay.tape.channels.cache_info().misses == expected
        assert row["N_read"] == 4 * runner.WARMUP + 2 * (row["reference_pairs"] + expected)
        if not expected:
            assert row["actions"][-1] == 1
            assert row["reference_pairs"] == 1 and not row["pre_action_checks"]


def test_matched_rights_and_ablations():
    evsi, early = runner.rights("EVSI"), runner.rights("M4_early")
    assert evsi.early and early.early and not runner.rights("M4").early
    assert early.monitor == runner.rights("M4").monitor != evsi.monitor
    for arm, track in (("F_01_inc_margin", "A"), ("G_11", "A"),
                       ("F_01_inc_laplacian", "B"), ("G_11", "B")):
        rights = runner.rights(arm, track)
        assert rights.margin and rights.priority and rights.early and rights.planner == "crossed"
    ablated = runner.rights("G_11_no_margin")
    assert not ablated.margin and not ablated.priority


def _single_sample_planner(context, package, z):
    source = replace(context, source_evidence_summary=(), historical_source_evidence=((0, 0., z),))
    spans = dict.fromkeys(runner.CELLS, .5)
    return runner.Planner({"Fam_A": source}, spans, .06, {"Fam_A": package})


@pytest.mark.parametrize("mean", (-1., 1.))
def test_planner_integrates_certified_tails_and_stops_below_read_cost(context, mean):
    pkg = _package(context, ("z", ".25", "-z"))
    z = .35
    planner = _single_sample_planner(context, pkg, z)
    j = runner.INDEX["inst_0", "Fam_A"]
    cuts, actions = pkg.intervals()
    gains = [pkg.scores(z)[a] - pkg.scores(z)[pkg.passive_action] for a in actions]
    baseline = runner.normal_split(z, math.sqrt(2)*planner.sigma, cuts, gains) - .06
    assert planner.value(j, mean, 0.) == pytest.approx(baseline)
    values = []
    for se in (0., .04, .08, .12, .15, .20):
        # A non-passive action survives iff |decoded| exceeds the outer band edge.
        edge = .25 * (1 + runner.Z_CRIT * se)
        dist = NormalDist(z, math.sqrt(z*z*se**2 + 2*planner.sigma**2))
        gain = .1 * (1 - dist.cdf(edge)) - .6 * dist.cdf(-edge)
        values.append(planner.value(j, mean, se**2))
        assert values[-1] == pytest.approx(max(0., gain - .06))
    assert all(a > b for a, b in zip(values, values[1:]))
    assert values[-1] == 0.

    # Even a constant winner worth .94 net must pass the slope guards.
    constant = _single_sample_planner(context, _package(context, ("1", "0", "-1")), z)
    assert constant.value(j, mean, 0.) == pytest.approx(.94)
    assert constant.value(j, .05 * mean, 0.) == 0.
    assert constant.value(j, mean, (1 / runner.Z_CRIT)**2) == 0.
    assert constant.value(j, mean, 1.) == 0.


@pytest.mark.parametrize("z", (-.5, .5))
def test_planner_prices_winning_tangency_but_ignores_losing_crossings(context, z):
    pkg = _package(context, ("1", "0", f"1 - 100*(z - {z})**2"))
    assert pkg.intervals() == ((), (0,))
    planner = _single_sample_planner(context, pkg, z)
    j = runner.INDEX["inst_0", "Fam_A"]
    # Only the tie at z blocks the winner. The other two roots tie the losers.
    se = .1
    dist = NormalDist(z, math.sqrt(z*z*se**2 + 2*planner.sigma**2))
    width = abs(z) * runner.Z_CRIT * se
    band_mass = dist.cdf(z + width) - dist.cdf(z - width)
    assert planner.value(j, 1., se**2) == pytest.approx(1 - band_mass - .06)


def test_planner_integrates_crossing_beyond_the_public_input_limit(context):
    pkg = _package(context, ("11", "0", "1e-8*z"))
    z, se = compiler.NUMBER_LIMIT, .3
    planner = _single_sample_planner(context, pkg, z)
    # The forecast has Gaussian tails even when the observation is bounded.
    crossing = 1.1e9
    with pytest.raises(ValueError):
        pkg.bounds(crossing, 1., se)
    dist = NormalDist(z, math.sqrt(z*z*se**2 + 2*planner.sigma**2))
    left = dist.cdf(crossing * (1 - runner.Z_CRIT * se))
    right = 1 - dist.cdf(crossing * (1 + runner.Z_CRIT * se))
    j = runner.INDEX["inst_0", "Fam_A"]
    assert planner.value(j, 1., se**2) == pytest.approx(11*left + 10*right - .06)


def test_threshold_split_integration_and_incremental_gls_agree_with_closed_forms(context):
    scores = _package(context, ("z", "0.25", "-z"))
    cuts, actions = scores.intervals()
    # The outside tails of N(.25, .5²) have masses Phi(-1) and 1/2.
    expected = .5 * math.erfc(1 / math.sqrt(2))
    assert runner.normal_split(.25, .5, cuts, actions) == pytest.approx(.5 + expected)
    assert runner.normal_split(-.9, 0., cuts, actions) == 2
    root = next(r for r in runner.ROOTS if r.target_span == .5)
    warmup = runner.warmup(runner.world_for(root, "clean"), root)
    spans = {cell: root.span(cell) for cell in runner.CELLS}
    planner = runner.Planner(warmup.contexts, spans, root.sigma, {"Fam_A": scores})
    state = runner.Calibration(warmup.observations, local=False)
    for j, cell in enumerate(runner.CELLS):
        expected = (8 if cell in root.targets else 2) * root.sigma**2
        assert planner.noise[j] == pytest.approx(expected)
    obs = runner.Estimate(-.7, 8 * root.sigma**2, .5)
    cell = root.targets[0]
    prior = state.get(cell, .5)
    state.update(cell, obs)
    posterior = state.get(cell, .5)
    precision = 1 / prior.variance + 1 / obs.variance
    assert posterior.variance == pytest.approx(1 / precision)
    mean = (prior.slope / prior.variance + obs.slope / obs.variance) / precision
    assert posterior.slope == pytest.approx(mean)
    rebuilt = runner.Calibration((*warmup.observations, (cell, obs)), local=False)
    for cell, span in spans.items():
        left, right = state.get(cell, span), rebuilt.get(cell, span)
        assert left.slope == pytest.approx(right.slope)
        assert left.variance == pytest.approx(right.variance)


def _clean_actions(summary, arm):
    return next(r for r in summary["counterfactual_arm_ledger"]
                if r["fork"] == "clean" and r["budget"] == 15 and r["arm"] == arm)


def test_gate_one_exact_cutoffs_and_each_safety_veto(context):
    audit = dict.fromkeys(("leaks", "model_mismatches", "invalid_certified_deployments", "budget_violations",
                           "lost_receipts", "unaccounted_attempts"), 0)
    package = compiler.compile_m2d_proposal(_proposal(context), context)

    def block(valid, usable):
        results = []
        for i in range(72):
            receipt = journal.Receipt(str(i), "A", MODELS[i % 2], "mock", "digest", "start",
                                      status="ok")
            proposal = runner.Proposal(receipt, package if i < usable else None,
                                       None if i < valid else "revalidation")
            results.append((i // 6, proposal))
        return results

    boundary = block(65, 69)
    assert runner._gate_one(boundary, audit)["passed"]
    for invalid in (block(64, 72), block(68, 68), block(72, 72)[:-1]):
        assert not runner._gate_one(invalid, audit)["passed"]
    for field in audit:
        assert not runner._gate_one(boundary, {**audit, field: 1})["passed"]
    single_model = [(i, replace(p, receipt=replace(p.receipt, model=MODELS[0], requested_model=MODELS[0])))
                    for i, p in boundary]
    assert not runner._gate_one(single_model, audit)["passed"]


def test_missing_passive_action_fails_entire_first_block(tmp_path, monkeypatch):
    def missing(prompt):
        proposal = compiler.mock_m2d_proposal(prompt)
        del proposal["passive_action"]
        return proposal

    monkeypatch.setattr(journal, "mock_m2d_proposal", missing)
    result = runner.run_qualification(tmp_path, stage="all", mock=True)
    assert result["physical_ledger"]["by_track"] == {"A": 72}
    gate = result["gate_1"]
    assert gate["first_pass_valid"] == gate["usable"] == 0 and not gate["passed"]
    assert all(not p["first_pass_valid"] and not p["normalized"] for p in result["proposals"])


@pytest.mark.parametrize("failure", ("wrong_model", "output_tokens", "input_tokens"))
def test_block_one_model_and_token_vetoes(tmp_path, monkeypatch, failure):
    mock_response = journal._mock_response

    def dispatch(prompt, pending):
        receipt = mock_response(prompt, pending)
        if failure == "wrong_model" and pending.model == MODELS[1]:
            return replace(receipt, returned_model=MODELS[0])
        if failure != "wrong_model" and pending.request_id == f"A_00_{MODELS[0]}_shared_Fam_A":
            return replace(receipt, **{failure: 2001 if failure == "output_tokens" else journal.INPUT_CAP + 1})
        return receipt

    monkeypatch.setattr(journal, "_mock_response", dispatch)
    result = runner.run_qualification(tmp_path, stage="all", mock=True)
    gate, physical = result["gate_1"], result["physical_ledger"]
    assert not gate["passed"] and physical["by_track"] == {"A": 72}
    if failure == "wrong_model":
        assert result["audit"]["model_mismatches"] == physical["by_status"]["model_mismatch"] == 36
        assert gate["first_pass_valid"] == gate["usable"] == 36
    else:
        assert gate["budget_violations"] == physical["by_status"]["token_limit"] == 1
        assert gate["first_pass_valid"] == gate["usable"] == 71


def test_standalone_reports_are_scoped_and_single_model_cannot_release_gate_one(tmp_path):
    for stage in ("track_a_block1", "track_a_full", "all"):
        with pytest.raises(ValueError, match="both qualification models"):
            runner.run_qualification(tmp_path, stage=stage, models=MODELS[:1], mock=True)
    assert not any(tmp_path.iterdir())
    full_paths = [tmp_path / f"m2d_qualification_{name}" for name in ("summary.json", "report.md", "timing.json")]
    for path in full_paths:
        path.write_text("previous full report")
    result = runner.run_qualification(tmp_path, stage="track_b", mock=True, root_count=1, models=MODELS[:1])
    assert not result["gate_1"]["passed"]
    assert all(path.read_text() == "previous full report" for path in full_paths)
    report = (tmp_path / f"m2d_track_b_{MODELS[0]}_report.md").read_text()
    assert "0 transport retries" in report and f"m2d_track_b_{MODELS[0]}_timing.json" in report


def test_replay_executes_model_scores_and_meters_unsafe_fallback(tmp_path, monkeypatch):
    def run(case):
        def synthetic(prompt):
            proposal = compiler.mock_m2d_proposal(prompt)
            # Keep the fallback, evidence, decoder, and private payoffs fixed.
            left, right = ("1+z", "1-z") if case == "forward" else ("1-z", "1+z")
            proposal.update(policy={"0": left, "1": "0", "2": right}, passive_action=1)
            if case == "invalid":
                proposal["decoder"] = "0"
            return proposal

        monkeypatch.setattr(journal, "mock_m2d_proposal", synthetic)
        return runner.run_qualification(tmp_path / case, stage="track_a_block1", models=MODELS[:1],
                                        root_count=1, workers=1, mock=True)

    original, swapped = run("forward"), run("swapped")
    first, second = (_clean_actions(result, "M0")["actions"] for result in (original, swapped))
    assert first[:runner.WARMUP] == second[:runner.WARMUP]
    assert any({a, b} == {0, 2} for a, b in zip(first[runner.WARMUP:], second[runner.WARMUP:]))
    failed = run("invalid")
    assert not failed["gate_1"]["passed"]
    row = _clean_actions(failed, "G_11")
    assert row["fallback_reason"]["V_decoder failed"] == row["N_LLM"] == 3
    assert set(row["actions"][runner.WARMUP:]) == {1}
    assert row["C"] == pytest.approx(.60 + .03 * row["N_read"])


def test_mock_canary_checks_each_backbone_once_and_persists_receipts(tmp_path):
    argv = ["--stage", "track_a_block1", "--models", ",".join(MODELS), "--out-dir",
            str(tmp_path), "--canary", "--mock", "--workers", "2"]
    runner.main(argv)
    summary = json.loads((tmp_path / "m2d_canary_summary.json").read_bytes())
    physical = summary["physical_ledger"]
    assert physical["physical_attempts"] == physical["billed_attempts"] == 2
    assert physical["live_calls"] == 0 and physical["by_track"] == {"canary": 2}
    assert {r["model"] for r in physical["receipts"]} == set(MODELS)
    for receipt in physical["receipts"]:
        assert receipt["model"] == receipt["returned_model"] and receipt["effort"] == "low"
        assert receipt["requested_model"] == receipt["model"] and receipt["requested_effort"] == "low"
        assert receipt["cli_model_bound"] and receipt["completed_turns"] == 1
        assert receipt["status"] == "ok" and receipt["latency_sec"] >= 0
        assert receipt["input_tokens"] == receipt["output_tokens"] == 0
        [saved] = tmp_path.rglob(receipt["request_id"] + ".json")
        assert json.loads(saved.read_bytes())["proposal"]["policy"].keys() == {"0", "1", "2"}


def _check_replay_rows(rows, track, roots):
    arms = ARMS if track == "A" else {"G_11", "F_01_inc_laplacian"}
    expected = 0
    for root in roots:
        forks = ("clean",) if root.fault == "clean" else ("clean", "unannounced", "announced")
        expected += len(forks) * len(arms) * len(MODELS) * 2
        for fork, model, budget in product(forks, MODELS, (15, None)):
            group = {r["arm"]: r for r in rows if r["root"] == root.index and r["fork"] == fork
                     and r["model"] == model and r["budget"] == budget}
            assert set(group) == arms
            for arm, row in group.items():
                checks = row["pre_action_checks"]
                assert len(checks) == (row["channel_pairs"] if runner.rights(arm, track).early else 0)
                assert checks == sorted(set(checks))
    assert len(rows) == expected
    owners = {}
    for r in rows:
        assert len(r["actions"]) == 36 and set(r["actions"]) <= {0, 1, 2}
        assert r["track"] == track
        if track == "A":
            assert r["N_LLM"] == (0 if r["arm"] == "Oracle_NoModel_Numerical" else 3)
        else:
            assert 3 <= r["N_LLM"] <= 4
        assert len(set(r["request_ids"])) == r["N_LLM"]
        for request in r["request_ids"]:
            owner = r["root"], r["model"], r["arm"] if track == "B" else None
            assert owners.setdefault(request, owner) == owner
        if r["budget"] is not None:
            assert r["max_ops"] <= 15 and r["verification_ops"] <= 15 * 36
        assert 0 <= r["channel_pairs"] <= 36 - runner.WARMUP
        if r["arm"] in ("F_00_inc", "H_10"):
            assert r["channel_pairs"] == 0
        if r["arm"] == runner.ORACLE:
            assert r["channel_pairs"] == 36 - runner.WARMUP
        assert r["N_read"] == 4 * runner.WARMUP + 2 * (r["reference_pairs"] + r["channel_pairs"])
        assert r["C"] == pytest.approx(.2 * r["N_LLM"] + .03 * r["N_read"])
        assert r["G"] == pytest.approx(r["U"] - r["C"])
        assert r["C_tok"] == 0 and r["cpu_sec"] >= 0 and r["wall_sec"] >= 0
    assert all(3 <= count <= (3 if track == "A" else 4) for count in Counter(owners.values()).values())
    return set(owners)


@pytest.mark.parametrize("track,stage,count", (("A", "track_a_block1", 12), ("B", "track_b", 2)))
def test_mock_end_to_end_independent_workers_and_deterministic_bytes(
    tmp_path, monkeypatch, track, stage, count,
):
    seen = []

    def audited(prompt):
        _assert_public_prompt(prompt)
        seen.append(json.loads(prompt))
        return compiler.mock_m2d_proposal(prompt)

    monkeypatch.setattr(journal, "mock_m2d_proposal", audited)
    previous = None
    for workers in (4, 1):
        seen.clear()
        out = tmp_path / str(workers)
        summary = runner.run_qualification(out, stage=stage, models=MODELS, workers=workers,
                                            root_count=count if track == "B" else None, mock=True)
        encoded = (out / f"m2d_{stage}_summary.json").read_bytes()
        report = (out / f"m2d_{stage}_report.md").read_text()
        assert not (out / "m2d_qualification_summary.json").exists()
        assert all(f"Gate {i}" in report for i in (1, 2, 3))
        if previous is not None:
            assert encoded == previous
        previous = encoded
        audit = summary["audit"]
        for field in ("leaks", "invalid_certified_deployments", "lost_receipts",
                      "budget_violations", "unaccounted_attempts"):
            assert audit[field] == 0
        ledger = summary["physical_ledger"]
        assert ledger["physical_attempts"] == ledger["billed_attempts"] == len(seen)
        assert ledger["live_calls"] == 0
        assert len({r["request_id"] for r in ledger["receipts"]}) == len(seen)
        assert ledger["by_track"] == {track: len(seen)}
        rows = summary["counterfactual_arm_ledger"]
        used = _check_replay_rows(rows, track, runner.ROOTS[:count])
        assert used == {r["request_id"] for r in ledger["receipts"]}
        card = summary["gate_2" if track == "A" else "gate_3"]
        assert card["track"] == track and card["attempts"] == len(seen)
        assert card["paired"] and {delta["n"] for delta in card["paired"]} == {count}
        assert not card["complete"]
        initial = Counter(c["family_id"] for c in seen if not c.get("revision_context"))
        if track == "A":
            assert len(seen) == 72 and initial == dict.fromkeys(FAMILIES, 24)
            assert summary["gate_1"]["passed"]
            assert any(r["pre_action_checks"] for r in rows if r["arm"] == "M4_early")
            for arm in ("G_11", "F_01_inc_margin"):
                restricted = [r for r in rows if r["arm"] == arm and r["budget"] == 15]
                assert sum(r["renewals_saved"] for r in restricted) > 0
                assert sum(r["full_recertifications"] for r in restricted) > 0
            assert all(r["renewals_saved"] == 0 for r in rows if r["arm"] == "G_11_no_margin")
        else:
            # Two roots × two independent arms × two backbones. One optional revision per job.
            assert initial == dict.fromkeys(FAMILIES, 8)
            assert 24 <= len(seen) <= 32



def test_canary_spends_first_block_slot_and_restart_is_idempotent(tmp_path, monkeypatch):
    calls = []

    def audited(prompt):
        calls.append(prompt)
        return compiler.mock_m2d_proposal(prompt)

    monkeypatch.setattr(journal, "mock_m2d_proposal", audited)
    config = dict(stage="track_a_block1", models=MODELS[:1], root_count=1, mock=True)
    canary = runner.run_qualification(tmp_path, canary=True, **config)
    assert canary["canary"]["passed"] and len(calls) == 1
    result = runner.run_qualification(tmp_path, **config)
    assert result["physical_ledger"]["by_track"] == {"A": 3}
    assert len(calls) == 3
    assert runner.run_qualification(tmp_path, **config) == result
    assert len(calls) == 3


def test_track_b_failed_decoder_revises_once_for_each_arm(tmp_path, monkeypatch):
    def broken_first_pass(prompt):
        proposal = compiler.mock_m2d_proposal(prompt)
        if "revision_context" not in json.loads(prompt):
            proposal["decoder"] = "0"
        return proposal

    monkeypatch.setattr(journal, "mock_m2d_proposal", broken_first_pass)
    result = runner.run_qualification(tmp_path, stage="track_b", models=MODELS[:1],
                                      root_count=1, mock=True)
    assert result["physical_ledger"]["by_track"] == {"B": 8}
    assert len([r for r in result["proposals"] if r["usable"]]) == 2
    for row in result["counterfactual_arm_ledger"]:
        assert row["N_LLM"] == 4
        assert row["fallback_reason"]["V_decoder failed"] == 3
        assert row["fallback_reason"]["safe_default"] > 0
        assert row["request_ids"][-1].endswith("_revision")


def test_numeric_score_revalidation_is_visible_and_does_not_retry(context, tmp_path, monkeypatch):
    proposal = _proposal(context)
    proposal["policy"]["2"] = 2
    monkeypatch.setattr(journal, "mock_m2d_proposal", lambda prompt: proposal)
    with _open(tmp_path) as book:
        p = runner.propose(book, "A", runner.ROOTS[1], MODELS[0], "shared", context)
        assert book.physical_attempts == 1
        assert p.fallback_reason == "revalidated_numeric_constant"
        assert not p.first_pass_valid
        assert p.package.scores(.2)[2] == 2.


def test_preflight_stops_before_reservation_for_inconsistent_planner(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "planner_variance", lambda sigma, span: 2 * sigma**2)
    with pytest.raises(AssertionError, match="precision"):
        runner.run_qualification(tmp_path, stage="track_a_block1", mock=True, canary=True)
    assert not any(tmp_path.iterdir())


def test_bad_canary_prevents_more_block_one_spend(tmp_path, monkeypatch):
    calls = []

    def invalid(prompt):
        calls.append(prompt)
        return {"decoder": "0"}

    monkeypatch.setattr(journal, "mock_m2d_proposal", invalid)
    config = dict(stage="track_a_block1", models=MODELS, root_count=1, mock=True)
    probe = runner.run_qualification(tmp_path, canary=True, **config)
    assert not probe["canary"]["passed"]
    with pytest.raises(RuntimeError, match="Canary"):
        runner.run_qualification(tmp_path, **config)
    assert len(calls) == 2


def test_p0_07_shared_quadratic_cancellation_does_not_credit_false_reversal():
    """Exact pairwise coefficient differences prevent z^2 cancellation at extreme midpoints."""
    root = runner.ROOTS[22]
    assert root.fault == "hidden_policy_shift"
    world = runner.world_for(root, "unannounced")
    warm = runner.warmup(world, root)
    ctx = warm.contexts["Fam_C"]
    span = ctx.declared_reference_span
    initial = {
        "protocol": {"channels": [0, 1], "reference_levels": [0.0, span]},
        "decoder": "(raw.x - raw.y) / cal.slope",
        "policy": {"0": "z*z + 2", "1": "z*z", "2": "z*z + 0.5"},
        "dependencies": ["inst_0", "Fam_C"],
        "applicable_domain": "Fam_C",
        "passive_action": 0,
    }
    revised = {
        "protocol": {"channels": [0, 1], "reference_levels": [0.0, span]},
        "decoder": "(raw.x - raw.y) / cal.slope",
        "policy": {"0": "z*z - 1e-8*(z + 0.005)", "1": "z*z - 15", "2": "z*z"},
        "dependencies": ["inst_0", "Fam_C"],
        "applicable_domain": "Fam_C",
        "passive_action": 2,
    }
    receipt = journal.Receipt("p0_07_example", "B", MODELS[0], "mock", "digest", "start", status="ok")
    old_pkg = compiler.compile_m2d_proposal(initial, ctx)
    new_pkg = compiler.compile_m2d_proposal(revised, ctx)
    proposals = {"Fam_C": runner.Proposal(receipt, old_pkg, None)}
    replay = runner.Replay(runner.Tape(root, world), warm, proposals, runner.LAP, None, None, True)
    cell = next(c for c in world.cells if c[1] == "Fam_C")
    assert replay.reversal_installed(cell, (new_pkg, False)) is False


def test_initial_prompts_match_all_sealed_track_a_hashes():
    # SHA-256 of the concatenated binary prompt digests in the 144 ee481ba72 receipts.
    digest = sha256()
    for root in runner.ROOTS:
        contexts = runner.warmup(runner.world_for(root, "clean"), root).contexts
        for _, family in product(MODELS, FAMILIES):
            digest.update(sha256(compiler.build_m2d_proposer_prompt(contexts[family]).encode()).digest())
    assert digest.hexdigest() == "fb2b3020039286113bdea869b71f2cc98c66a0ab4d344d106169420ce159528b"


def test_revision_exposes_only_validated_immutable_incumbent(context):
    policy = {"0": "z", "1": "public.span", "2": "1-z"}
    evidence = dict(incumbent_policy=policy, incumbent_passive_action=2)
    revision = replace(context, revision_context=evidence)
    prompt = compiler.build_m2d_proposer_prompt(revision)
    _assert_public_prompt(prompt)
    assert json.loads(prompt)["revision_context"] == dict(evidence, observed_recent_transitions=[])
    bad_scores = (1, None, "1" + " " * 384, "public.gain", "z # private")
    for invalid in (None, ["z", "1", "0"], {"0": "z", "1": "0"}, dict(policy, seed="2"),
                    *({**policy, "1": score} for score in bad_scores)):
        with pytest.raises(ValueError):
            replace(context, revision_context=dict(evidence, incumbent_policy=invalid))
    for invalid in (None, True, 1., "1", -1, 3):
        with pytest.raises(ValueError):
            replace(context, revision_context=dict(evidence, incumbent_passive_action=invalid))
    policy["0"] = "private"
    assert compiler.build_m2d_proposer_prompt(revision) == prompt


def test_optional_revision_action_is_typed_and_revision_only(context):
    initial = _proposal(context)
    assert "revision_action" not in initial
    assert compiler.compile_m2d_proposal(initial, context).revision_action is None
    revised = replace(context, revision_context={"residual_z": 3.})
    assert compiler.compile_m2d_proposal(initial, revised).revision_action == "REFIT"
    for tag in ("KEEP", "INVERT_MAP", "REFIT"):
        proposal = dict(initial, revision_action=tag)
        with pytest.raises(ValueError):
            compiler.compile_m2d_proposal(proposal, context)
        assert compiler.compile_m2d_proposal(proposal, revised).revision_action == tag
    for invalid in ("REVERSE_ACTUATOR_MAP", "keep", None, 1, [], {}):
        with pytest.raises(ValueError):
            compiler.compile_m2d_proposal(dict(initial, revision_action=invalid), revised)


@pytest.mark.parametrize("rewards,expected", (
    ((1., 3., 5.), "KEEP"), ((5., 3., 1.), "INVERT_MAP"), ((20., 30., 40.), "REFIT"),
))
def test_revision_mock_uses_recent_observations_and_incumbent(context, rewards, expected):
    times = [t for t, _, f in context.literal_public_schedule if t >= 18 and f == context.family_id]
    features = runner._features(context.family_id, context.declared_reference_span)
    recent = [(times[a], a, features, r, .5) for a, r in enumerate(rewards)]
    policy = {"0": "1", "1": "3", "2": "5"}
    revised = replace(context, revision_context=dict(incumbent_policy=policy, incumbent_passive_action=2,
                                                     observed_recent_transitions=recent))
    pkg = compiler.compile_m2d_proposal(_proposal(revised), revised)
    assert pkg.revision_action == expected
    assert pkg.scores(.5) == pytest.approx(rewards)
    assert pkg.passive_action == rewards.index(max(rewards))


def test_exact_discriminant_resolves_both_sides_of_a_rounded_tangency(context):
    pkg = _package(context, ("(z-public.span)**2/10", "0", "0"))
    exact = pkg.exact_coefficients({"span": .5})
    assert all(isinstance(x, Fraction) for row in exact for x in row)
    assert exact[0] == (Fraction(1, 40), Fraction(-1, 10), Fraction(1, 10))
    # All three quadratics round to the same binary64 coefficients.
    delta = Fraction(1, 10**20)

    def roots(offset):
        abc = (1 + offset, Fraction(-2), Fraction(1))
        return sorted(compiler._roots(*map(float, abc), exact_abc=abc))

    assert roots(delta) == []
    assert roots(0) == [1.]
    assert roots(-delta) == pytest.approx([1. - 1e-10, 1. + 1e-10], abs=1e-14)


@pytest.mark.parametrize("scores,passive,tangent,exact_tie", (
    (("0.4", "-0.09+1.4*z-z**2", "0"), 2, .7, True),
    (("1", "0.9", "1-(z-0.2)**2"), 1, .2, True),
    # A tiny positive minimum still triggers the verifier's rounding guard.
    (("0.4", "-0.09+1.4*z-z**2-1e-14", "0"), 2, .7, False),
))
def test_planner_winning_tangencies_match_direct_integration(context, scores, passive, tangent, exact_tie):
    z, mu, se, sigma = .35, 1., .05, .06
    ctx = replace(context, source_evidence_summary=(), historical_source_evidence=((0, .4, z),))
    pkg = replace(_package(ctx, scores), passive_action=passive)
    assert (tangent in pkg.score_crossings()) == exact_tie
    assert pkg.bounds(z, mu, se).certified and not pkg.bounds(tangent, mu, se).certified
    spans = dict.fromkeys(runner.CELLS, 1.)
    planner = runner.Planner({"Fam_A": ctx}, spans, sigma, {"Fam_A": pkg})
    forecast = NormalDist(z, math.sqrt(z*z*se**2 + 2*sigma**2) / abs(mu))
    rewards = pkg.scores(z)

    def gain(x):
        bounds = pkg.bounds(x, mu, se)
        return (rewards[bounds.action] - rewards[passive]) * forecast.pdf(x) if bounds.certified else 0.

    band = [tangent * (1 + sign * runner.Z_CRIT * se) for sign in (-1, 1)]
    expected = quad(gain, -2., 2., points=band, epsabs=1e-8)[0] - .06
    assert expected > 0.
    assert planner.value(runner.INDEX["inst_0", "Fam_A"], mu, se**2) == pytest.approx(expected, abs=1e-4)


@pytest.fixture
def sealed_predecessor(tmp_path, monkeypatch):
    """Generate the complete receipt grid locally, including two unmodified canary slots."""
    source = tmp_path / "predecessor"
    folder = source / "journal"
    folder.mkdir(parents=True)
    assignment = [dict(**asdict(r), block=r.block) for r in runner.ROOTS]
    manifest = journal._campaign_manifest(journal.SEALED_TRACK_A_HEAD, MODELS, False, assignment)
    (folder / "manifest.json").write_text(json.dumps(dict(manifest, started_at="start")))
    summary = dict(stage="track_a_full", mock=False, assignment=assignment, models=MODELS,
                   gate_1={"passed": True}, gate_2={"integrity_passed": True},
                   physical_ledger={"by_track": {"A": 144}}, audit={})
    (source / "m2d_track_a_full_summary.json").write_text(json.dumps(summary))
    ordered = sha256()
    for root in runner.ROOTS:
        contexts = runner.warmup(runner.world_for(root, "clean"), root).contexts
        for model, family in product(MODELS, FAMILIES):
            key = f"A_{root.index:02d}_{model}_shared_{family}"
            track = "canary" if root.index == 0 and family == "Fam_A" else "A"
            prompt = compiler.build_m2d_proposer_prompt(contexts[family])
            pending = journal.Receipt(key, track, model, journal.ACCOUNTS[0],
                                      sha256(prompt.encode()).hexdigest(), "start", cli_model_bound=True)
            entry = folder / f"{key}.json"
            entry.with_suffix(".reserved").write_text(json.dumps(vars(pending)))
            raw = json.dumps(vars(journal._mock_response(prompt, pending))).encode()
            entry.write_bytes(raw)
            ordered.update(key.encode() + b"\0" + sha256(raw).digest())
    monkeypatch.setattr(journal, "SEALED_TRACK_A_SHA256", ordered.hexdigest())
    return source, assignment


def test_successor_promotes_canaries_read_only_and_resumes_at_lifetime_cap(
        tmp_path, monkeypatch, sealed_predecessor):
    source, assignment = sealed_predecessor
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    config = dict(stage="track_b", mock=True, assignment=assignment, predecessor_track_a=source)
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match="outside"):
        journal.AttemptJournal(alias / "new", **config)
    destination = tmp_path / "successor" / "journal"
    monkeypatch.setattr(journal.os, "fsync", lambda fd: None)
    monkeypatch.setattr(journal, "mock_m2d_proposal", lambda prompt: {"answer": prompt})
    with journal.AttemptJournal(destination, **config) as book:
        seal = json.loads((destination / "manifest.json").read_bytes())
        assert seal["predecessor_track_a_git_head"] == journal.SEALED_TRACK_A_HEAD
        assert seal["predecessor_track_a_attempts"] == book.physical_attempts == 144
        assert seal["predecessor_track_a_receipts_sha256"] == journal.SEALED_TRACK_A_SHA256
        assert seal["predecessor_track_a_summary_sha256"] == sha256(
            before[source / "m2d_track_a_full_summary.json"]).hexdigest()
        root = runner.ROOTS[0]
        prompt = compiler.build_m2d_proposer_prompt(
            runner.warmup(runner.world_for(root, "clean"), root).contexts["Fam_A"])
        for model in MODELS:
            key = f"A_00_{model}_shared_Fam_A"
            assert book.propose(key, prompt, model, track="A").track == "A"
            with pytest.raises(ValueError, match="changed prompt"):
                book.propose(key, "wrong", model, track="A")
        for i in range(384):
            book.propose(f"B_{i}", str(i), MODELS[i % 2], track="B")
    with journal.AttemptJournal(destination, **config) as book:
        with pytest.raises(journal.BudgetExhaustedError):
            book.propose("overflow", "public", MODELS[0], track="B")
        ledger = book.physical_ledger()
        assert ledger["physical_attempts"] == ledger["billed_attempts"] == 528
        assert ledger["by_track"] == {"A": 144, "B": 384}
        assert not any(ledger[k] for k in ("budget_violations", "lost_receipts",
                                           "unaccounted_attempts", "live_calls"))
    assert not list(destination.glob("A_*"))
    assert before == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}


def test_sealed_predecessor_rejects_mutations_before_successor_creation(tmp_path, sealed_predecessor):
    source, assignment = sealed_predecessor
    destination = tmp_path / "successor"
    entry = source / "journal" / f"A_00_{MODELS[0]}_shared_Fam_B.json"
    for path, changes, reason in (
        (entry.parent / "manifest.json", {"git_head": "different"}, "manifest"),
        (source / "m2d_track_a_full_summary.json", {"gate_1": {"passed": False}}, "summary"),
        (entry, {"track": "canary"}, "canary"),
        (entry, {"prompt_sha256": "different"}, "prompt"),
        (entry.with_suffix(".reserved"), {"status": "ok"}, "reservation"),
        (entry, {"latency_sec": 1.}, "ordered SHA-256"),
    ):
        original = path.read_bytes()
        path.write_text(json.dumps(dict(json.loads(original), **changes)))
        with pytest.raises(ValueError, match=reason):
            journal.AttemptJournal(destination, stage="track_b", mock=True, assignment=assignment,
                                   predecessor_track_a=source)
        assert not destination.exists()
        path.write_bytes(original)
