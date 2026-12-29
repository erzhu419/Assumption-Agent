"""Wave 1 executable fixtures. Only development episodes are opened."""

from collections import defaultdict
from dataclasses import FrozenInstanceError, fields, replace
from math import inf
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from hegel_v2 import controllers
from hegel_v2.contracts import (
    DEV_BUNDLES, EVAL_BUNDLES, PROBE_IDS, AuditRecord, DecisionReport,
    ProbeResult, PublicStepView, TruthRecord, certified_actions,
)
from hegel_v2.env import (
    FIT_PAIRS, RECOMB_PAIRS, WITHHELD_PAIRS, Environment, content_rng, response,
)
from hegel_v2.imm_a3 import (
    A3, HAZARD, LAWS, R0_ODDS_THRESHOLD, JointIMM, calibrate_r0,
    classify_alarm, exact_conditional_filter_reference,
)
from hegel_v2.ledger import (
    FeasibleHistoryLedger, OneSidedGroupLedger, PrequentialBandProposer,
    WHOLE_SPACE, verify_interval_invariant,
)
from hegel_v2.theorems import (
    verify_distinguishing_probe_deletion_guard, verify_proposition_b,
    verify_routing_counterexample, verify_suffix_and_dp_ledger,
    verify_theorem_a, verify_theorem_c,
)


def _report(view, low=0., high=0.):
    return DecisionReport(view.tick, 0., low, high, low, high, "direct",
                          certified_actions(low, high, view.thresholds),
                          (low, high) == (-inf, inf), False, "NONE", frozenset(),
                          view.tick, False, 0., 0.)


def test_wire_schema_clock_and_immutable_history():
    assert DEV_BUNDLES == tuple(range(16)) and EVAL_BUNDLES == tuple(range(1000, 1064))
    assert [f.name for f in fields(PublicStepView)] == [
        "tick", "x_t", "demand_bin", "remaining_ticks", "remaining_probe_cap",
        "probes_used_tick", "new_audits", "prev_y_obs", "legal_probes", "probe_cost", "thresholds",
    ]
    assert [f.name for f in fields(ProbeResult)] == ["probe_id", "level_or_mode", "value", "cost"]
    for cls in (PublicStepView, AuditRecord, ProbeResult, DecisionReport, TruthRecord):
        assert cls.__dataclass_params__.frozen and cls.__slots__
    env = Environment(0, "R0")
    with pytest.raises(RuntimeError):
        env.buy("std_0")
    view = env.start_tick()
    assert (view.tick, view.remaining_ticks, view.remaining_probe_cap) == (1, 384, 64)
    assert view.prev_y_obs is None and not view.new_audits
    for key in ("truth", "onset", "b", "g", "theta", "kappa", "z_clean", "regime_tag", "y_obs"):
        assert not hasattr(view, key)
    with pytest.raises(RuntimeError):
        env.start_tick()
    probe = env.buy("boundary_1")
    assert probe.level_or_mode == "x=1" and probe.cost == .02
    assert env.view().prev_y_obs is None and env.view().remaining_probe_cap == 63
    report = _report(view, -.15, .15)
    assert report.actions == (None, 0, 0, 0)
    with pytest.raises(ValueError):
        env.commit(replace(report, actions=(1, 0, 0, 0)))
    assert len(env.log) == 0
    y = env.commit(report)
    with pytest.raises(RuntimeError):
        env.commit(report)
    event = env.log[0]
    z = env.truth(1).z_clean
    assert event.loss.total == pytest.approx(.02 + .05 + ((z > .15) + (z > .45)) / 4)
    assert event.loss.interval_score == pytest.approx(.30 + 20*max(0., z - .15))
    assert event.probes == (probe,) and event.view == view
    with pytest.raises(FrozenInstanceError):
        event.report.band_high = inf
    with pytest.raises(FrozenInstanceError):
        event.loss.miss = False
    second = env.start_tick()
    assert second.prev_y_obs == y and not second.new_audits
    env.commit(_report(second, -inf, inf))
    assert env.log[1].loss.total == .20 and env.log[1].loss.service == 0.
    audit, = env.start_tick().new_audits
    assert audit == AuditRecord(1, z, "direct", view.demand_bin, -.15, .15, False)
    with pytest.raises(FrozenInstanceError):
        audit.issued_low = -inf
    forged = replace(env.view(), new_audits=(replace(audit, issued_low=-inf),))
    with pytest.raises(ValueError, match="historical issue"):
        env.log.append(forged, (), _report(forged), env.truth(3).z_clean)
    assert len(env.log) == 2
    env.commit(_report(env.view()))
    assert env.log[0] == event


def test_probe_addressing_and_masked_fixed_replay():
    trace = {1: ("std_0", "boundary_1"), 3: ("std_1", "std_1")}
    a, b, c = [Environment(3, "R3", probe_cap=4) for _ in range(3)]
    masked = Environment(3, "R3", probe_cap=4, masked_probe_replay=trace)
    for tick in range(1, 5):
        va, vb, vc, vm = [e.start_tick() for e in (a, b, c, masked)]
        assert va == vb and va.x_t == vc.x_t == vm.x_t
        assert vm.probes_used_tick == len(trace.get(tick, ())) and not vm.legal_probes
        with pytest.raises(RuntimeError):
            masked.buy("std_0")
        if tick == 1:
            assert va.legal_probes == PROBE_IDS
            standard, boundary = a.buy("std_0"), a.buy("boundary_1")
            assert boundary == b.buy("boundary_1") and standard == b.buy("std_0")
            with pytest.raises(RuntimeError):
                a.buy("std_1")
        if tick == 3:
            draws = (a.buy("std_1"), a.buy("std_1"))
            assert draws[0] != draws[1]
            assert draws == (b.buy("std_1"), b.buy("std_1")) == (c.buy("std_1"), c.buy("std_1"))
        if tick == 4:
            assert not va.legal_probes and va.remaining_probe_cap == 0
            with pytest.raises(RuntimeError):
                a.buy("std_0")
        assert a.commit(_report(va)) == b.commit(_report(vb)) == c.commit(_report(vc)) == masked.commit(_report(vm))
        assert a.log[-1].loss == masked.log[-1].loss
        assert all(p.value is None for p in masked.log[-1].probes)
    assert a.probes_spent == masked.probes_spent == 4
    with pytest.raises(ValueError):
        Environment(3, "R3", probe_cap=3, masked_probe_replay=trace)


@pytest.mark.parametrize("arm", ("A1", "A2"))
def test_synthetic_baselines_drop_unused_standards_but_preserve_fixed_trace(arm):
    active, fixed = Environment(0, "R2"), Environment(0, "R2")
    trace = {tick: (f"std_{i % 2}",)
             for i, tick in enumerate(range(active.probe_phase, active.horizon + 1, 8))}
    for env, schedule in ((active, None), (fixed, trace)):
        env.run(controllers.make_controller(arm, probe_phase=env.probe_phase,
                                            fixed_trace=schedule))
    assert active.probes_spent == 0
    assert fixed.probes_spent == len(trace) == 48
    assert {f.view.tick: tuple(p.probe_id for p in f.probes) for f in fixed.log if f.probes} == trace
    assert sum(f.loss.paid for f in fixed.log) / fixed.horizon == pytest.approx(.0025)
    for a, b in zip(active.log, fixed.log, strict=True):
        assert a.loss.paid == 0
        assert replace(a.report, cpu_time_s=0., wall_time_s=0.) == replace(
            b.report, cpu_time_s=0., wall_time_s=0.)


def test_a1_sensitivity_blend_runs_only_when_requested(monkeypatch):
    fractions = []
    blend = controllers._blend

    def record(local, vote, fraction):
        fractions.append(fraction)
        return blend(local, vote, fraction)

    monkeypatch.setattr(controllers, "_blend", record)
    env = Environment(0, "R2")
    policy = controllers.A1(probe_phase=env.probe_phase)
    for _ in range(12):
        env.commit(policy(env.start_tick(), env.buy))
    assert fractions == [.25] * 12
    assert policy.sensitivity == [blend(a, b, .75) for a, b, _ in policy.transcript]
    assert fractions == [.25] * 12 + [.75] * 12


def test_ramp_walk_excursion_and_split():
    null, ramp, walk, shift, excursion, split = [
        Environment(2, s) for s in ("R0", "R1", "R1_rw", "R3", "R3_excursion", "R3_split")
    ]
    t = null.onset
    assert 129 <= t <= 224
    assert all(e.onset == t and e.truth(t-1) == null.truth(t-1)
               for e in (ramp, walk, shift, excursion, split))
    noise = 0.
    for j in range(40):
        noise += content_rng(2, "R1", t+j, "walk").normal(0., .005)
        assert walk.truth(t+j).b == noise
        assert abs(ramp.truth(t+j).b - noise) == pytest.approx(.4*min(1., (j+1)/12))
        assert shift.x_at(t+j) == null.x_at(t+j) == split.x_at(t+j)
        x = excursion.x_at(t+j)
        assert .4 <= x <= .75 and (x > .5) == (null.x_at(t+j) > .5)
        assert excursion.truth(t+j).z_clean == response(x)
        assert not excursion.truth(t+j).active_shift_flags
    assert abs(shift.truth(t).theta) == 1.2 and shift.truth(t).kappa == .5
    assert split.truth(t).kappa in (.35, .65)


def test_fault_menu_and_both_orders():
    for fault, b, g in (("bias_pos", .4, 1.), ("bias_neg", -.4, 1.),
                        ("gain_low", 0., .5), ("gain_high", 0., 1.5), ("polarity", 0., -1.)):
        env = Environment(1, "R2", fault=fault)
        post = env.truth(env.onset)
        assert (post.b, post.g, post.theta) == (b, g, 0.)
        assert post.active_shift_flags == {"V"}
    for lag in range(-3, 4):
        for tag in ("partial_cancel", "exact_cancel", "general_both", "nonfactorable"):
            env = Environment(4, "R4", stratum=tag, lag=lag)
            assert env.stratum == tag and env.v_onset - env.h_onset == lag
            assert env.onset == min(env.v_onset, env.h_onset)
            if lag:
                assert env.truth(env.onset).active_shift_flags == ({"H"} if lag > 0 else {"V"})
            post = env.truth(env.onset + abs(lag))
            assert post.active_shift_flags == {"H", "V"}
            gap = abs(post.b + post.g*response(1., post.theta) - .6)
            if tag == "exact_cancel":
                assert gap == 0.
            elif tag == "partial_cancel":
                assert 0. < gap < .6


def test_silent_window_bitwise_coupling_and_paid_separation():
    for cap in (0, 40, 80, 160, 320):
        assert Environment(2, "R4_silent", probe_cap=cap).probe_cap == cap
    for sigma in (.08, .60):
        a, b = [Environment(4, "R4_silent", null=null, reference_noise=sigma) for null in (False, True)]
        assert a.horizon == 2000 and a.delay == 20 and 1 <= a.onset == b.onset <= 1981
        for tick in range(1, a.onset+22):
            va, vb = a.start_tick(), b.start_tick()
            assert va.x_t == vb.x_t == 1.
            if tick < a.onset+20:
                assert va == vb
            else:
                assert va.new_audits[0].z_clean == 1.2 and vb.new_audits[0].z_clean == .6
            if tick in (a.onset, a.onset+1):
                assert a.buy("boundary_1") == b.buy("boundary_1")
                name = "std_0" if tick == a.onset else "std_1"
                assert a.buy(name).value - b.buy(name).value == pytest.approx(-.6)
            assert a.commit(_report(va)) == b.commit(_report(vb))


def test_recombination_holdout_and_joint_error():
    assert set(WITHHELD_PAIRS) == {(0, 1), (1, 2), (2, 3), (3, 0)}
    assert len(FIT_PAIRS) == 12 and set(RECOMB_PAIRS) - set(FIT_PAIRS) == set(WITHHELD_PAIRS)
    assert all({pair[axis] for pair in FIT_PAIRS} == set(range(4)) for axis in (0, 1))
    for i, j in RECOMB_PAIRS:
        a, b = [Environment(0, s, pair=(i, j)) for s in ("recomb_4x4", "recomb_4x4_nonfactorable")]
        assert a.withheld == b.withheld == ((i, j) in WITHHELD_PAIRS)
        truth = a.truth(a.onset)
        assert truth.theta == (0., 1.2, -1.2, .8)[i]
        assert (truth.b, truth.g) == ((0., 1.), (.4, 1.), (0., .5), (0., -1.))[j]
        assert b.truth(a.onset) == truth
        for tick in range(1, a.onset+1):
            va, vb = a.start_tick(), b.start_tick()
            assert va == vb
            gap = b.commit(_report(vb)) - a.commit(_report(va))
            active = tick == a.onset and i != 0 and j in (2, 3)
            assert gap == pytest.approx(.25*va.x_t**2 if active else 0.)


def test_return_twins_and_long_workloads():
    a, b = Environment(5, "R5"), Environment(5, "R5_a_only_twin", delay=20)
    assert a.xi_A == b.xi_A and -.3 <= a.xi_A <= .3
    for t in range(1, 385):
        va, vb = a.start_tick(), b.start_tick()
        assert va.x_t == vb.x_t
        assert [audit.tick for audit in vb.new_audits] == ([t-20] if t > 20 else [])
        za, zb = a.truth(t), b.truth(t)
        assert (za.b, za.g) == (zb.b, zb.g)
        assert ((za.b, za.g) == (0., 1.)) == (t < 193)
        assert zb.z_clean == response(vb.x_t, xi=b.xi_A)
        ya, yb = a.commit(_report(va)), b.commit(_report(vb))
        if 129 <= t < 257:
            assert abs(za.theta) == 1.2 and za.z_clean == response(va.x_t, za.theta)
        else:
            assert za == zb and ya == yb
    for scenario in ("R6", "R6_equiv16", "R6_dist64"):
        env = Environment(1, scenario)
        assert env.horizon == 2000 and env.probe_cap == 334
        assert env.thresholds == tuple(np.linspace(-.25, 1.25, 32))
        assert env.sleep_ticks == tuple(range(128, 2001, 128))
        assert len(env.logical_records) == 64
        if scenario == "R6":
            assert all(r.xx > 1 and -.3 <= r.xi <= .3 for r in env.logical_records)
        else:
            assert len({r.predict(1.) for r in env.logical_records}) == (16 if scenario == "R6_equiv16" else 64)
        for t in range(193, 2001, 256):
            before, after = env.truth(t-1), env.truth(t)
            assert abs(after.theta) == 1.2 and env.truth(t-192).theta == 0.
            assert (before.b, before.g) != (after.b, after.g)


def test_unknown_phase_and_duration_jitter():
    a = Environment(3, "delay_alt10", sensor_offset=.12, fault="gain_low")
    b = Environment(3, "delay_alt10_placebo", v_jump=False)
    assert a.phase == b.phase and 0 <= a.phase < 20 and a.horizon == b.horizon == 200
    assert a.delay == b.delay == 20
    assert a.truth(a.v_onset-1).g == 1. and a.truth(a.v_onset).g == .5
    switches = []
    for t in range(1, 201):
        assert a.truth(t).z_clean == (.6 if (t-1+a.phase) % 20 < 10 else 1.2)
        assert a.truth(t).b == .12 and b.truth(t).b == 0.
        if t > 1 and b.truth(t).theta != b.truth(t-1).theta:
            switches.append(t)
    lengths = set(np.diff(switches))
    assert lengths <= set(range(8, 13)) and len(lengths) > 1


def test_gaussian_frontier_crossed_references_and_deletion():
    normal = NormalDist()
    rows = verify_theorem_a()
    assert [r[0] for r in rows] == [0, 1, 2, 2*normal.inv_cdf(.85), 2*normal.inv_cdf(.90), 3]
    for d, accuracy, wide in rows:
        assert accuracy == pytest.approx(normal.cdf(d/2), abs=1e-12)
        assert wide == pytest.approx(max(0., .90-normal.cdf(d-normal.inv_cdf(.90))), abs=1e-12)
    allocations = verify_proposition_b()
    assert set(allocations) == set(range(4, 101))
    for n in range(4, 101, 4):
        assert allocations[n] == (n//4, n//4, n//2)
    assert verify_routing_counterexample() == (.9, 0.)
    assert verify_distinguishing_probe_deletion_guard() == (7.5, 0.)


def test_blind_budget_and_enumerations():
    result = verify_theorem_c()
    assert result["expected_checks"] == pytest.approx(79.24)
    assert (result["count_cap"], result["kl_cap"], result["schedules"]) == (80, 320, 512)
    assert result["wide_floor"] == pytest.approx(.8 - 80*10.5/1981, abs=1e-12)
    assert round(result["wide_floor"]*100, 2) == 37.60
    assert result["lattice_hits"] == tuple(79*u + max(0, u-14) for u in range(1, 21))
    assert verify_suffix_and_dp_ledger() == dict(
        sequences=4096, dp_prefixes=18_351, feasible_served=10, reserve_served=1, model_escape=True)


def test_prequential_scales_backoff_and_issue_order_truncation():
    p = PrequentialBandProposer(range(1, 10))
    assert p.propose(2., 0., "direct", 1) == pytest.approx((1.55, 2.45))
    for t in range(1, 81):
        p.register(t, 2., .25, "direct", 1)
    for t in range(80, 0, -1):
        # Old records have extreme scores and must expire even when audited last.
        assert p.audit(t, 2.+(81-t)/4) == 81-t
        if t == 73:
            assert p.quantile("direct", 1) == 9.
        if t == 70:
            assert p.quantile("direct", 1) == 11.
    assert p.quantile("direct", 1) == 59.
    assert p.quantile("sibling", 1) == p.quantile("direct", 0) == 9.
    with pytest.raises(ValueError):
        p.audit(4, 1.)
    assert PrequentialBandProposer([1.]*8).quantile("direct", 1) == inf


def test_reserve_strict_equality_and_deployment_refusal():
    universal = OneSidedGroupLedger()
    deployed = OneSidedGroupLedger(deployed_only=True)
    for t in range(1, 10):
        deployed.issue(t, (0., 0.), actions=(0,) if t <= 2 else (None,), thresholds=(.5,))
        band = universal.issue(t, (0., 0.))
        assert band == ((0., 0.) if t <= 2 else WHOLE_SPACE)
    assert universal.debts[("all",)] == 1.1
    assert deployed.debts[("all",)] == 1.8
    assert universal.issue(10, (0., 0.)) == (0., 0.)
    assert universal.debts[("all",)] == 2.
    assert deployed.issue(10, (0., 0.)) == WHOLE_SPACE
    deployed.audit(2, .1)  # outside the singleton, correct deployed action
    assert deployed.debts[("all",)] == .8
    assert deployed.issue(11, (0., 0.)) == (0., 0.)
    assert not verify_interval_invariant([0]*100 + [1]*3)


def test_random_adversarial_reserves_against_fresh_full_history_replay():
    rng = np.random.default_rng(20261230)
    ledger = OneSidedGroupLedger(intersections=True)
    pending, resolved, tags = {}, {}, {}
    for t in range(1, 301):
        for old in sorted([i for i, due in pending.items() if due == t], reverse=True):
            resolved[old] = float(rng.random() < .65)
            ledger.audit(old, resolved[old])
            del pending[old]
        role = ("direct", "fallback", "sibling")[int(rng.integers(3))]
        b = int(rng.integers(2))
        tags[t] = (("all",), ("bin", b), ("source", role), ("bin_source", b, role))
        band = ledger.issue(t, (0., 0.), b, role)
        pending[t] = t + int(rng.integers(1, 21))
        assert ledger.history[-1].band == band
        replay = defaultdict(int)
        for issue in ledger.history:
            assert issue.groups == tags[issue.tick]
            miss = issue.band != WHOLE_SPACE and resolved.get(issue.tick, 1) == 1
            for g in issue.groups:
                replay[g] = max(0, replay[g] + 10*miss - 1)
        assert ledger.debts == {k: v/10 for k, v in replay.items()}
        assert max(replay.values()) <= 20
    history = ledger.history
    for tick in reversed(pending):
        ledger.audit(tick, 1.)
    assert ledger.history == history and ledger.verify_invariant()
    with pytest.raises(ValueError):
        ledger.audit(1, 9.)


def test_merged_paths_hard_evidence_and_escape_replay():
    # Paths merge after the first edge. A delayed audit must still be able to
    # remove only the incoming edge that carried the higher debt.
    dp = FeasibleHistoryLedger([0, 1], lambda s, t: [(s, 1)], beta=.9)
    assert dp.issue(1, (0, 0)) == (0, 0)
    assert dp.debts == {1: {("all",): .9}}
    assert dp.preview(2, (0, 0)) == (0, 1)
    dp.audit(1, 0)
    assert dp.preview(2, (0, 0)) == (0, 0)
    dp.issue(2, (0, 0))
    dp.audit(2, 1)
    dp.observe(3, lambda s, z, successor: z == 0)
    assert dp.model_escape and dp.updates_frozen and not dp.prior_guarantee_lost
    assert dp.issue(3, (0, 0)) == WHOLE_SPACE
    assert dp.fallback.debts[("all",)] == .8
    assert dp.verify_invariant()

    broken = FeasibleHistoryLedger([0], lambda s, t: [(0, 0)], beta=.9)
    for tick in (1, 2):
        broken.issue(tick, (0, 0))
    broken.audit(1, 1.)
    broken.audit(2, 1.)
    assert broken.model_escape and broken.prior_guarantee_lost and not broken.verify_invariant()


@pytest.mark.parametrize("jitter", [False, True])
def test_delay_ledger_keeps_every_compatible_phase(jitter):
    ledger = FeasibleHistoryLedger.delay_alt10(jitter=jitter)
    env = Environment(5, "delay_alt10_placebo" if jitter else "delay_alt10")
    possible = set(range(20))
    outcomes = {}
    for t in range(1, 201):
        if t > 20:
            k = t-20
            ledger.audit(k, outcomes[k])
            possible = {a for a in possible if (((k-1+a) % 20 >= 10) == (outcomes[k] == 1.2))}
        if not jitter:
            assert set(ledger.debts) == possible
            if t >= 30:
                assert possible == {env.phase}
        if t <= 20:
            assert ledger.support(t) == {.6, 1.2}
        outcomes[t] = env.truth(t).z_clean
        assert outcomes[t] in ledger.support(t)
        ledger.issue(t, (.6, .6))
        assert not ledger.model_escape
    assert ledger.verify_invariant(outcomes)


def test_exact_filter_gap_and_polarity():
    first = exact_conditional_filter_reference(((.9, .53),))
    assert first.paths == 10 and first.discarded_mass == 0.
    assert max(first.max_probability_gap, first.max_mean_gap, first.max_alarm_gap) < 1e-12
    ref = exact_conditional_filter_reference()
    assert ref.paths == 19_648 and ref.discarded_mass == 0.
    assert 0 < ref.max_probability_gap < 5e-6
    assert 0 < ref.max_alarm_gap < 5e-6
    assert 0 < ref.max_mean_gap < 2e-4
    assert ref.min_positive_gain > .95 and ref.max_negative_gain < -.95


@pytest.mark.parametrize("small", [False, True])
def test_closed_form_scheduler_carry_and_flagged_against_edge_csr(small):
    m = JointIMM(LAWS[:2], ("id", "polarity"), .15) if small else JointIMM()
    src, dst, prob, bits = map(np.array, zip(*m.edges))
    keep = (bits & 2) == 0
    rows = np.concatenate([dst + (bits | old)*m.size for old in range(4)])
    cols = np.concatenate([src + old*m.size for old in range(4)])
    transition = csr_matrix((prob, (dst, src)), shape=m.transition.shape)
    carry = csr_matrix((prob[keep], (dst[keep] % m.n, src[keep])), shape=m.carry.shape)
    flagged = csr_matrix((np.tile(prob, 4), (rows, cols)), shape=m.flagged.shape)
    rng = np.random.default_rng(20261230)
    for kernel, ref in ((m.transition, transition), (m.carry, carry), (m.flagged, flagged)):
        for _ in range(8):
            p = rng.dirichlet(np.full(ref.shape[1], .2))
            assert np.max(abs(kernel @ p - ref @ p)) < 1.e-13
        # The carry also acts on columns of weighted sufficient statistics.
        moments = p[:, None]*rng.standard_normal((len(p), 7))
        assert np.max(abs(kernel @ moments - ref @ moments)) < 1.e-13
    assert np.max(abs(np.asarray(transition.sum(axis=0)) - 1.)) < 1.e-13


def test_incremental_alarm_matches_fresh_rolling_sum_across_audits_and_probes():
    env = Environment(2, "R4", delay=20, lag=-1)
    policy = A3(probe_phase=env.probe_phase)
    for tick in range(1, env.onset+21):
        env.commit(policy(env.start_tick(), env.buy))
        if tick in (1, 2, 3, 4, 19, 20, 21, 33) or tick >= env.onset:
            frames = list(policy.frames)[-20:]
            joint = policy.model.alarm_joint(
                frames[0].prior.weights, [f.emission for f in frames])
            assert np.max(abs(joint - policy._alarm_classes)) < 1.e-13
            assert np.max(abs(joint.sum(1) - policy.alarm_masses)) < 1.e-13


def test_shared_gaussians_replay_clean_pairs_and_standards_once():
    model = JointIMM()
    v, n = model.nv, model.n
    prior = model.initial(factored=True)
    assert prior.mean.shape == (v, 2) and prior.cov.shape == (v, 2, 2)
    assert model.initial().mean.shape == (n, 2)
    z = model.targets(.86, 0.)
    frames = [SimpleNamespace(atoms=z, audit=float(z[1]), y=.19, probes=(
        ProbeResult("std_0", 0., .2, .02),)),
        SimpleNamespace(atoms=z, audit=None, y=.42, boundary=model.targets(1., 0.),
                        probes=(ProbeResult("boundary_1", "x=1", .6, .02),))]
    actual, checkpoint = model.replay_factored(prior, frames)
    # The first tick starts at a common V prior. An ordinary read re-keyed
    # to the *audited* atom must coincide with the full Joseph filter.
    flat = model.predict(model.initial())
    flat = model.read(flat, .2, np.zeros(n))
    flat = model.condition(flat, (-.5*((z-z[1])/.01)**2).repeat(v))
    flat = model.read(flat, .19, np.full(n, z[1]))
    mid = frames[1].prior
    assert mid.weights == pytest.approx(flat.weights, abs=2e-13)
    assert mid.mean == pytest.approx(flat.mean[:v], abs=2e-13)
    assert mid.cov == pytest.approx(flat.cov[:v], abs=2e-13)
    assert np.max(abs(mid.mean - prior.mean)) > .001
    forecast = model.predict_factored(mid)
    partial = model.read_factored(forecast, .6, frames[1].boundary)
    expected = model.read_factored(partial, .42, z)
    for observed, ref in ((checkpoint, partial), (actual, expected)):
        assert observed.weights == pytest.approx(ref.weights, abs=2e-13)
        assert observed.mean == pytest.approx(ref.mean, abs=2e-13)
        assert observed.cov == pytest.approx(ref.cov, abs=2e-13)


def test_rolling_alarm_accounts_for_pending_pairs_and_reversals():
    model = JointIMM(LAWS[:2], ("id", "polarity"))
    initial = model.initial()
    p = model.predict(initial)
    assert p.weights.reshape(7, -1).sum(axis=1) == pytest.approx(
        [1-6*HAZARD/16] + [HAZARD/16]*6)
    assert (model.transition @ np.eye(model.size)).sum(0) == pytest.approx(np.ones(model.size))
    assert model.alarm_masses(initial, [np.ones(4)]) == pytest.approx(
        [1-HAZARD, 7*HAZARD/16, 7*HAZARD/16, HAZARD/8])

    # Explicitly sum a 20-issue window beginning *during* a pending pair.
    # A reversal of polarity within the window still belongs to V or BOTH.
    evidence = np.random.default_rng(8).uniform(.01, 2., (20, 4))
    mass = {(s, 0): w for s, w in enumerate(p.weights) if w}
    for likelihood in evidence:
        nxt = defaultdict(float)
        for src, dst, prob, bits in model.edges:
            for changed in range(4):
                nxt[dst, changed | bits] += mass.get((src, changed), 0.)*prob*likelihood[dst % 4]
        mass = nxt
    expected = np.zeros(4)
    for (_, changed), prob in mass.items():
        expected[changed] += prob
    assert model.alarm_masses(p, evidence) == pytest.approx(expected/expected.sum(), abs=1e-13)
    assert classify_alarm([.1, .4, .4, .1], .38)[0] == "UNKNOWN"
    assert classify_alarm([.1, .05, .05, .8], .38)[0] == "BOTH"
    assert classify_alarm([.9, .1, 0., 0.], .38)[0] == "NONE"


def test_active_probe_prices_multimodal_clean_decision():
    # Equal posterior on A and B, known identity sensor. A boundary read
    # resolves the .75 decision. Standards leave both clean modes tied.
    policy = A3(scheduled=False)
    weights = policy.state.weights.copy()
    weights[0] = weights[policy.model.nv] = .5
    policy.state = replace(policy.state, weights=weights)
    view = Environment(2, "R4_silent").start_tick()
    atoms = policy.model.targets(view.x_t, 0.)
    assert policy._best_probe(view, atoms, 0.) == "boundary_1"
    assert policy.probe_values["boundary_1"] == pytest.approx(.23, abs=.001)
    for name in ("std_0", "std_1"):
        assert policy.probe_values[name] == pytest.approx(-.02)
    assert policy._best_probe(replace(view, probe_cost=.26), atoms, 0.) is None


@pytest.mark.parametrize("scenario,expected", [("R3", "H"), ("R4", "BOTH")])
def test_diagnostic_probing_increases_correct_calls_within_window(scenario, expected):
    class DecisionOnly(A3):
        def _best_probe(self, *args):
            # Ablate only diagnostic acquisition. Keep reports, the decision
            # VOI, the exogenous schedule and the paid-read limits identical.
            cutoff = self.alarm_threshold
            try:
                self.alarm_threshold = inf
                return super()._best_probe(*args)
            finally:
                self.alarm_threshold = cutoff

    correct = []
    for cls in (DecisionOnly, A3):
        count = 0
        for bundle in DEV_BUNDLES:
            e = Environment(bundle, scenario)
            p = cls(probe_phase=e.probe_phase)
            for _ in range(e.onset+19):
                e.commit(p(e.start_tick(), e.buy))
            count += sum(f.report.alarm_class == expected for f in e.log[-20:])
            assert e.probes_spent + len(p._schedule) <= e.probe_cap == 64
            assert all(read.cost == .02 for f in e.log for read in f.probes)
        correct.append(count)
    assert correct[1] > correct[0]


def _check_protected_episode(env, policy):
    outcomes = {e.view.tick: env.truth(e.view.tick).z_clean for e in env.log}
    assert policy.ledger.verify_invariant() and policy.ledger.verify_invariant(outcomes)
    assert len(policy.ledger.history) == len(env.log)
    assert env.probes_spent == sum(len(e.probes) for e in env.log) <= env.probe_cap
    for event, issued in zip(env.log, policy.ledger.history, strict=True):
        report = event.report
        assert len(event.probes) <= 2
        assert issued.band == (report.band_low, report.band_high)
        assert report.actions == certified_actions(*issued.band, event.view.thresholds)
        assert not report.model_escape
        assert report.cpu_time_s >= 0 and report.wall_time_s >= 0
        if report.alarm_class in ("UNKNOWN", "NONE"):
            assert not report.write_mask
        if event.loss.wrong:
            assert event.loss.miss
        if issued.band == WHOLE_SPACE:
            assert report.is_full_cover and event.loss.service == 0.
    assert policy.discarded_mass == 0.


def test_clean_development_alarm_calibration():
    telemetry = calibrate_r0()
    assert len(telemetry.window_maxima) == len(DEV_BUNDLES) == 16
    assert telemetry.threshold == R0_ODDS_THRESHOLD
    assert 0 < max(telemetry.window_maxima) <= telemetry.threshold
    assert telemetry.false_alarm_rate <= .05
    assert telemetry.calls_per_thousand == 0.


def test_polarity_on_every_development_bundle_and_common_schedule():
    deadline = 0
    for bundle in DEV_BUNDLES:
        env = Environment(bundle, "R2", fault="polarity")
        policy = A3(probe_phase=env.probe_phase)
        for _ in range(env.onset+19):
            env.commit(policy(env.start_tick(), env.buy))
        assert policy.sensor_probabilities["polarity"] > .99
        assert "V" in {e.report.alarm_class for e in env.log[-20:]}
        deadline += env.log[-1].report.alarm_class == "V"
        env.run(policy)
        _check_protected_episode(env, policy)
        assert 48 <= env.probes_spent <= 64
        for i, t in enumerate(range(env.probe_phase, 385, 8)):
            assert env.log[t-1].probes[0].probe_id == f"std_{i%2}"
        assert len(policy.frames) == 32
        assert np.linalg.eigvalsh(policy.state.cov).min() > 0
    assert deadline >= 15


@pytest.mark.parametrize("scenario, options, call", [
    ("R1", {}, "V"),
    ("R4", {"stratum": "general_both", "lag": -2}, "BOTH"),
    ("R4", {"stratum": "partial_cancel", "lag": 3}, "BOTH"),
])
def test_drift_and_paired_updates(scenario, options, call):
    env = Environment(0, scenario, **options)
    policy = A3(probe_phase=env.probe_phase)
    for _ in range(env.onset+19):
        env.commit(policy(env.start_tick(), env.buy))
    report = env.log[-1].report
    assert report.alarm_class == call
    assert report.write_mask == ({"V"} if scenario == "R1" else {"H", "V"})
    assert all(policy.confirmed[axis][0] == report.tick for axis in report.write_mask)
    if scenario == "R1":
        assert policy.confirmed["V"][1] in ("ramp+", "ramp-")
    else:
        assert policy.confirmed["V"][1] == env.fault
        assert policy.confirmed["H"][1] == (env.truth(report.tick).theta, .5)
    _check_protected_episode(env, policy)


def test_a3_retains_a_and_handles_unknown_knot_and_delayed_phases():
    env = Environment(2, "R5")
    policy = A3(probe_phase=env.probe_phase)
    for _ in range(2):
        env.commit(policy(env.start_tick(), env.buy))
        assert policy.xi_A == 0.
    env.commit(policy(env.start_tick(), env.buy))
    assert policy.xi_A == pytest.approx(env.xi_A, abs=1e-12)
    env.run(policy)
    _check_protected_episode(env, policy)
    assert policy.xi_A == pytest.approx(env.xi_A, abs=1e-12)
    assert abs(env.log[-1].report.z_hat - env.truth(384).z_clean) < .02

    split = Environment(3, "R3_split")
    policy = A3(probe_phase=split.probe_phase, split_grid=True)
    for _ in range(split.onset+1):
        split.commit(policy(split.start_tick(), split.buy))
        assert policy.active_knots == {.5}
    split.run(policy)
    _check_protected_episode(split, policy)
    post = split.truth(384)
    assert post.kappa in policy.active_knots
    law_probs = policy.model.marginal(policy.state).reshape(-1, policy.model.nv).sum(axis=1)
    assert policy.model.laws[np.argmax(law_probs)] == (post.theta, post.kappa)
    assert law_probs.max() > .9

    delayed = Environment(4, "delay_alt10", sensor_offset=.15)
    policy = A3(probe_phase=delayed.probe_phase, ledger=FeasibleHistoryLedger.delay_alt10())
    delayed.run(policy)
    _check_protected_episode(delayed, policy)
    assert set(policy.ledger.debts) == {delayed.phase}
    assert all(e.report.z_hat == pytest.approx(delayed.truth(e.view.tick).z_clean)
               for e in delayed.log[29:])


def test_cap_zero_cannot_distinguish_blind_twin_before_first_audit():
    twins = [Environment(0, "R4_silent", null=v, probe_cap=0) for v in (False, True)]
    for env in twins:
        policy = A3(probe_phase=env.probe_phase)
        env.run(policy)
        _check_protected_episode(env, policy)
        assert env.probes_spent == 0
    changed, null = twins
    start = changed.onset-1
    for i in range(start+20):
        a, b = changed.log[i], null.log[i]
        assert a.view == b.view
        assert replace(a.report, cpu_time_s=0., wall_time_s=0.) == replace(
            b.report, cpu_time_s=0., wall_time_s=0.)
    assert changed.log[start+20].view.new_audits != null.log[start+20].view.new_audits

    def call(env):
        return any(e.report.alarm_class == "BOTH" for e in env.log[start:start+20])

    assert not call(changed) and not call(null)
    # Pathwise precursor of the random-age width floor. Every common narrow
    # report misses at least one world, regardless of all-stream coverage.
    for a, b in zip(changed.log[start:start+20], null.log[start:start+20], strict=True):
        assert a.loss.miss or b.loss.miss or a.report.band_high-a.report.band_low >= .6


def test_only_noaa_supplies_an_independent_lagged_observation():
    from hegel_v2 import real_replays as real

    for loader in (real.airfoil_episodes, real.yacht_episodes, real.fd003_episodes):
        assert all(p.observation is None for e in loader("dev") for p in e.points)
    episode = next(real.noaa_episodes("dev"))
    log = episode.run(lambda view, buy: _report(view))
    assert log[0].view.prev_y_obs is None
    assert all(event.view.prev_y_obs == point.observation == target
               for event, point, target in zip(log[1:], episode.points[:-1],
                                               episode.targets[:-1], strict=True))


@pytest.mark.parametrize("numpy_only", [False, True])
def test_real_filters_condition_once_on_paid_read_and_share_clean_likelihood(monkeypatch, numpy_only):
    from hegel_v2 import imm_a3, real_replays as real
    from hegel_v2.controllers import make_controller

    if numpy_only:
        monkeypatch.setattr(imm_a3, "_native", None)
    scale = real.SCALES["Airfoil"]
    points = tuple(real._Point(t, (), 10., None, (("std_0", "tone", scale),) if t == 1 else ())
                   for t in (1, 2, 3))
    episode = real.RealEpisode("Airfoil", "fixture", "test", (8., 9., 10.), points,
                               (7., 8., 9.), 1, True)
    # One normalized standard of .30, then an audit at .75. Echoing the
    # original forecast would fabricate two additional readings of .90.
    model = JointIMM()
    paid = model.read(model.predict(model.initial()), .30, np.zeros(model.n))
    expected = model.condition(paid, (-.5*((model.targets(1., 0.) - .75)/.30)**2).repeat(model.nv))
    for arm in ("A3", "A4", "A5", "A6", "A7", "A8"):
        policy = make_controller(arm, scenario=episode.family, scale=scale, probe_phase=1)
        log = episode.run(policy)
        engine = policy.engine
        first, second, third = engine.frames
        assert episode.probes_spent == 1
        assert [p.value for f in engine.frames for p in f.probes] == pytest.approx([.30])
        assert all(e.view.prev_y_obs is None for e in log)
        assert first.y is second.y is None
        assert first.audit == pytest.approx(.75)
        assert engine.xi_A == engine._xx == 0.
        assert second.prior.weights == pytest.approx(expected.weights, abs=2e-13)
        assert second.prior.mean[:model.nv] == pytest.approx(expected.mean[:model.nv], abs=2e-13)
        assert second.prior.cov[:model.nv] == pytest.approx(expected.cov[:model.nv], abs=2e-13)
        # No further evidence was available for request two.
        forecast = model.predict if arm == "A3" else model.predict_factored
        predicted = forecast(second.prior)
        assert third.prior.weights == pytest.approx(predicted.weights, abs=2e-13)
        assert third.prior.mean == pytest.approx(predicted.mean, abs=2e-13)
        assert third.prior.cov == pytest.approx(predicted.cov, abs=2e-13)
