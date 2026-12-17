"""Offline Gate 0. All dispatches are mock, including simulated process loss."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import permutations, product
import json
import math
import os
import stat
from statistics import NormalDist
from threading import Barrier

import pytest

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
    assert tuple(r.root_key for r in roots) == tuple(f"m2d_qual_root_{i:02d}" for i in range(24))
    for block in (roots[:12], roots[12:]):
        assert Counter(r.matching for r in block) == dict.fromkeys(range(6), 2)
        assert Counter(r.fault for r in block) == dict.fromkeys(FAULTS, 3)
        assert Counter((r.sigma, r.target_span) for r in block) == dict.fromkeys(TREATMENTS, 3)
    for index, matching in enumerate(permutations(FAMILIES)):
        selected = [r for r in roots if r.matching == index]
        assert Counter((r.sigma, r.target_span) for r in selected) == Counter(TREATMENTS)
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
    for secret in ("root_key", "m2d_qual_root", "schedule_key", "seed", "counter", "onset",
                   "gain", "fault", "abrupt", "gradual", "hidden_policy", "target", "payoff"):
        assert secret not in prompt.lower()
    obj = json.loads(prompt)
    assert obj["action_space"] == ["0", "1", "2"]
    assert obj["instrument_handles"] == list(HANDLES)
    for time, action, features, reward, z in obj["source_evidence_summary"]:
        assert 0 <= time < 18 and action in (0, 1, 2)
        assert obj["literal_public_schedule"][time][2] == obj["family_id"]
        assert features.keys() <= {"step", "previous", "total", "has_measurement", "span"}
        assert math.isfinite(reward) and (z is None or math.isfinite(z))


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


def test_nested_contexts_cannot_smuggle_metadata_or_future_evidence(context):
    t, a, features, r, z = context.source_evidence_summary[0]
    future = next(i for i, _, f in context.literal_public_schedule if i >= 18 and f == "Fam_A")
    for changes in (
        dict(revision_context={"fault": "hidden_policy_shift"}),
        dict(revision_context={"residual_z": "private"}),
        dict(source_evidence_summary=((t, a, dict(features, gain=2.), r, z),)),
        dict(source_evidence_summary=((future, a, features, r, z),)),
        dict(declared_reference_span=.75),
        dict(family_id="Fam_Z"),
    ):
        with pytest.raises(ValueError):
            compiler.build_m2d_proposer_prompt(replace(context, **changes))
    revised = replace(context, revision_context={"residual_z": 3., "cycle_p_value": .01})
    _assert_public_prompt(compiler.build_m2d_proposer_prompt(revised))


def _proposal(ctx):
    return compiler.mock_m2d_proposal(compiler.build_m2d_proposer_prompt(ctx))


def test_mock_uses_only_observed_rewards_and_produces_distinct_policies(context):
    root = runner.ROOTS[0]
    contexts = runner.warmup(runner.world_for(root, "clean"), root).contexts
    assert len({json.dumps(_proposal(c)["policy"], sort_keys=True) for c in contexts.values()}) == 3
    proposal = _proposal(context)
    assert proposal == _proposal(context)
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
    for p in b.rivals:
        k = 2 if p.rival == 1 else 3
        assert p.margin == pytest.approx(k * z + z**2)
        assert p.sensitivity == pytest.approx(k * d / g**2 + 2 * d**2 / g**3)
        assert p.curvature == pytest.approx(2 * k * d / g**3 + 6 * d**2 / g**4)
        assert p.uncertainty_bound == pytest.approx(crit * se * p.sensitivity)
    assert b.margin == min(p.margin for p in b.rivals)
    assert b.uncertainty_bound == max(p.uncertainty_bound for p in b.rivals)


def test_margin_equality_is_not_certifiable_after_uncertainty_increases(context):
    pkg = _package(context, ("1.5 + z", "0", "-2"))
    assert pkg.bounds(.5, 2., .5, z_crit=1.).certified
    updated = pkg.bounds(.5, 2., 1., z_crit=1.)
    assert updated.margin == 2 * updated.uncertainty_bound == 2.
    assert not updated.certified


def test_interior_derivative_extrema_and_intervals_crossing_zero(context):
    pkg = _package(context, ("z-z**2", "0", "-2"))
    # D = 1. Both critical points are strictly inside [2.9, 4.2].
    result = pkg.bounds(1 / 3.55, 3.55, .65, z_crit=1.)
    assert result.sensitivity == pytest.approx(1 / 27)
    assert result.second_order_coeff == pytest.approx(1 / 256)
    assert not pkg.bounds(.4, .2, .5).certified


def test_restoring_eligibility_and_renewal_with_overlapping_versions(context):
    package = _package(context, ("z", ".25", "-z"))
    task = runner.Task(("inst_0", "Fam_A"), package, .8, {})
    deps = task.dependencies
    assert set(deps) == {"inst_0", "inst_1", "Fam_A"}
    estimate = runner.Estimate(1., .5**2, .5)
    # A positive improvement of .8 - .25 occurs exactly on 0 < g < .8/.25.
    dist = NormalDist(1., .5)
    assert task.priority_gain(estimate) == pytest.approx(.55 * (dist.cdf(3.2) - dist.cdf(0.)))
    pending = runner.DecisionMarginCertificate(
        cert_id="first", action_id="0", margin=0., dependencies=deps,
        uncertainty_bound=0., sensitivity_by_dep=dict.fromkeys(deps, 0.), second_order_coeff=0.,
        expected_regret=task.priority_gain(estimate), revalidation_cost=4.,
        posterior_ids={d: f"{d}/1" for d in deps}, status="NEEDS_RECERTIFICATION",
    )
    task.certificate = task.reconstruct(pending, replace(estimate, variance=.05**2))
    assert task.certificate.status == "CERTIFIED"
    ids = {d: f"{d}/2" for d in deps}
    assert task.renew(runner.Estimate(.99, .01**2, .5), ids)
    assert task.certificate.posterior_ids == ids
    assert task.certificate.margin > 2 * task.certificate.uncertainty_bound
    assert not task.renew(estimate, ids)


@pytest.mark.parametrize("arm", ("F_01_inc_margin", "G_11"))
def test_overlapping_tasks_priority_renewal_and_exhausted_budget(context, arm):
    package = _package(context, ("z", ".25", "-z"))
    first, second = ("inst_0", "Fam_A"), ("inst_1", "Fam_A")
    spans = {first: .5, second: .5}
    reading = runner.Estimate(1., .05**2, .5)
    state = runner.Calibration([(c, reading) for c in spans], local=True)
    ledger = journal.ArmLedger()
    verifier = runner.Verifier(runner.rights(arm), ledger, runner.REBUILD)
    # Both edges need recertification. Only the larger expected gain fits.
    verifier.tasks[first] = runner.Task(first, package, .30, {})
    decision = (second, package, (.80, 0.), {}, state, spans)
    assert verifier.decide(*decision) == 0
    assert verifier.peak_pending == 2 and ledger.full_recertifications == 1
    assert verifier.tasks[first].certificate is None
    cert = verifier.tasks[second].certificate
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


@pytest.mark.parametrize("span,sigma", product((.5, 1.), (.06, .12)))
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


def test_synthetic_event_stream_metadata_failure_types_and_dual_tariffs(tmp_path):
    with _open(tmp_path) as book:
        pending = book.reserve("item", "public", MODELS[1])

    def parse(text='{"policy":{}}', *, output=7, extra=None):
        events = [
            dict(type="item.completed", item=dict(type="agent_message", text=text)),
            dict(type="turn.completed", metadata=dict(model="returned-id"),
                 usage=dict(input_tokens=100, cached_input_tokens=30, output_tokens=output)),
        ]
        if extra:
            events.append(extra)
        return journal.parse_response("\n".join(map(json.dumps, events)), pending=pending)

    ok = parse()
    assert (ok.model, ok.returned_model, ok.effort) == (MODELS[1], "returned-id", "low")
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


def test_sandbox_argv_does_not_enable_tools():
    for model in MODELS:
        args = journal._command(model)
        assert args[args.index("--model") + 1] == model
        assert args[args.index("--sandbox") + 1] == "read-only"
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
    audit = dict.fromkeys(("leaks", "invalid_certified_deployments", "budget_violations",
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
    summary = json.loads((tmp_path / "m2d_qualification_summary.json").read_bytes())
    physical = summary["physical_ledger"]
    assert physical["physical_attempts"] == physical["billed_attempts"] == 2
    assert physical["live_calls"] == 0 and physical["by_track"] == {"canary": 2}
    assert {r["model"] for r in physical["receipts"]} == set(MODELS)
    for receipt in physical["receipts"]:
        assert receipt["model"] == receipt["returned_model"] and receipt["effort"] == "low"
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
            if track == "A":
                assert group["EVSI"]["pre_action_checks"] == group["M4_early"]["pre_action_checks"]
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
        pairs = 0 if r["arm"] in ("F_00_inc", "H_10") else 36 - runner.WARMUP
        assert r["N_read"] == 4 * runner.WARMUP + 2 * (r["reference_pairs"] + pairs)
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
        encoded = (out / "m2d_qualification_summary.json").read_bytes()
        report = (out / "m2d_qualification_report.md").read_text()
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
