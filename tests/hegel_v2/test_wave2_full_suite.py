"""Wave 2 regression checks on controlled examples and development data."""

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from math import ceil, inf, log1p

import numpy as np
import pytest

from hegel_v2 import eval_metrics as metrics
from hegel_v2 import real_replays as real
from hegel_v2 import imm_a3 as imm
from hegel_v2 import consolidation
from hegel_v2.ledger import FeasibleHistoryLedger, WHOLE_SPACE
from hegel_v2.contracts import (
    BOOTSTRAP_SEED, DEV_BUNDLES, DecisionReport, EventLog, PublicStepView,
    certified_actions,
)
from hegel_v2.controllers import (
    A1, A2, A8, ARMS, IndependentSupportLedger, make_controller, retro_adj,
    score_frozen_v1_fixture, signed_fifo_kernel_step,
)
from hegel_v2.runner import _fixed, _safe
from hegel_v2.consolidation import (
    Dispatch, Rule, ScopeRecut, affine_extrema, affine_margin,
    preserves_diagnostics, refine_partition, smooth_margin,
)
from hegel_v2.env import Environment, LogicalRecord, response
from hegel_v2.theorems import GaussianProbe, verify_distinguishing_probe_deletion_guard


def test_affine_box_extrema_smooth_net_and_strict_margins():
    assert affine_extrema((3., (2., -1.)), ((-1., 3.), (4., 7.))) == (-6., 8.)
    assert affine_margin((1., .2), (.9, .3))
    assert affine_margin((-1., -.2), (-.9, -.3))
    assert affine_margin((0., .1), (0., .1))
    assert not affine_margin((1., 0.), (.5, 0.), rho=.5)
    # Agreement at every sampled x <= .4 does not certify the other end.
    assert not affine_margin((1., 0.), (1., -1.5))
    assert smooth_margin(lambda x: 1+x*x, lambda x: 1.02+x*x,
                         np.linspace(0., 1., 11), .05, (2., 0.))
    # Matching endpoints hide a sign reversal at x=.5.
    assert not smooth_margin(lambda x: 1., lambda x: 1.-8*x*(1.-x),
                             [0., 1.], .5, (0., 8.))
    assert not smooth_margin(lambda x: 1., lambda x: 1., [0., 1.], .4, 0.)


def test_deleted_distinguishing_standard_and_transition_change_rejected_atomically():
    old = {"boundary_1": GaussianProbe(.6, .6), "std_0": GaussianProbe(0., -.6)}
    assert verify_distinguishing_probe_deletion_guard() == (7.5, 0.)
    assert preserves_diagnostics(old, old.copy())
    assert not preserves_diagnostics(old, {"boundary_1": old["boundary_1"]})
    # Equal whitened gap, different reading kernel.
    assert not preserves_diagnostics(old, {**old, "std_0": GaussianProbe(-.6, 0.)})
    rules = (Rule(probes=("std_0", "boundary_1")),
             Rule(probes=("std_0", "boundary_1"), sensor=(-.6, 1.)))
    bank = Dispatch([LogicalRecord(1., 0.), LogicalRecord(1., .6)], rules=rules)
    initial = bank.u
    deletion = tuple(replace(r, probes=("boundary_1",)) for r in rules)
    bad_transition = (replace(rules[0], successors=(1, 0, 0, 0)), rules[1])
    with pytest.raises(ValueError):
        bank.step(1, .8, proposal=deletion)
    for t in range(1, 257):
        proposal = {128: deletion, 256: bad_transition}.get(t)
        bank.step(t, .8, proposal=proposal)
    assert bank.failed_proofs == 2 and bank.sleep_commits == 0
    assert bank.u is initial and bank.versions.tolist() == [256, 256]
    assert bank.probe_kernel(0, "boundary_1")[0] == bank.probe_kernel(1, "boundary_1")[0]
    assert bank.probe_kernel(0, "std_0") == (0., .08, .02, 0)
    assert bank.probe_kernel(1, "std_0") == (-.6, .08, .02, 1)


def test_code_equality_does_not_pool_statistics_tags_filters_or_debt():
    rules = [Rule(), Rule(), Rule(), Rule(), Rule(groups=(("bin", 1),)),
             Rule(protected=((0., .4),)), Rule(pending=(3,)), Rule(guard=(0., .4))]
    records = [LogicalRecord(1., .1)]*8
    records[1] = LogicalRecord(2., .2)
    bank = Dispatch(records, rules=rules)
    bank.P[2] += .1
    bank.debt[3] = (.6, .7, 1.2)
    for t in range(1, 129):
        assert np.all(bank.step(t, .3) == response(.3, xi=.1))
    assert bank.kernel_ids.tolist() == [0]*7+[1]
    assert bank.stats()["hot_dynamic_states"] == 8
    assert bank.debt[3].tolist() == [.6, .7, 1.2]
    assert np.count_nonzero(bank.debt) == 3
    assert bank.applicable(7, .4) and not bank.applicable(7, .41)
    assert bank.applicable(0, .41)


def test_transition_refinement_propagates_a_future_difference_around_cycles():
    # Two copies of a four-cycle, with one observable tag per cycle.
    edges = [(i//4*4+(i+1) % 4,)*5 for i in range(8)]
    labels = ("x", "x", "x", "y")*2
    assert refine_partition(labels, edges) == (0, 1, 2, 3)*2
    rules = [Rule(pending=(label,), successors=edge) for label, edge in zip(labels, edges)]
    bank = Dispatch([LogicalRecord(1., .1)]*8, rules=rules)
    for t in range(1, 129):
        bank.step(t, .7)
    assert bank.stats()["hot_dynamic_states"] == 4
    assert bank.stats()["distinct_compiled_kernels"] == 1
    assert [bank.probe_kernel(i, "std_0")[-1] for i in range(8)] == [e[0] for e in edges]


@pytest.mark.parametrize("scenario,states", [("R6", 64), ("R6_equiv16", 16), ("R6_dist64", 64)])
def test_r6_dispatch_replays_identical_trace_and_only_rebuilds_at_sleep(scenario, states):
    env = Environment(0, scenario)
    bank = Dispatch(env.logical_records)
    resident = Dispatch(env.logical_records, consolidate=False)
    objects = Dispatch(env.logical_records, object_mode=True)
    fields = ("u", "P", "q", "debt", "versions", "active_idx", "kernel_ids")
    for t in range(1, 258):
        before = [getattr(bank, key) for key in fields]
        pair = (env.x_at(t-2), env.truth(t-2).z_clean) if t > 2 else None
        trace = t, env.x_at(t), pair
        debt = (t % 10 / 10., .7, .3)
        y = bank.step(*trace, debt=debt)
        assert np.array_equal(y, resident.step(*trace, debt=debt))
        assert np.array_equal(y, objects.step(*trace, debt=debt))
        for key, array in zip(fields, before):
            current = getattr(bank, key)
            assert current.flags.c_contiguous
            assert (current is array) == (t % 128 != 0)
            assert np.array_equal(current, getattr(objects, key))
    stats = bank.stats()
    assert stats["hot_dynamic_states"] == states
    assert bank.margins.shape == (states,32) and bank.margins.flags.c_contiguous
    assert np.max(abs(bank.margins - (y[bank.active_idx,None]-env.thresholds))) < 1.e-13
    assert stats["margin_updates"] == 128*64 + 129*states
    assert stats["logical_laws"] == resident.stats()["hot_dynamic_states"] == 64
    assert stats["distinct_compiled_kernels"] == stats["expected_kernels_per_tick"] == 1
    assert stats["memory_bytes_incl_archive"] >= sum(getattr(bank, k).nbytes for k in fields)
    assert stats["sleep_commits"] == 2 and stats["failed_proofs"] == 0
    assert stats["cold_hits"] == stats["cold_reactivations"] == 0


def test_clean_epoch_reuses_only_an_unchanged_certified_partition(monkeypatch):
    records = [LogicalRecord(1., x) for x in (.1, -.2, .1, -.2)]
    bank = Dispatch(records)
    resident = Dispatch(records, consolidate=False)
    calls = defaultdict(list)
    for name in ("refine_partition", "_certified"):
        fn = getattr(consolidation, name)

        def counted(*args, name=name, fn=fn):
            assert not bank._bank._clean_epoch
            calls[name].append(bank.tick)
            return fn(*args)

        monkeypatch.setattr(consolidation, name, counted)

    def advance(stop, ids, proposal=None):
        for t in range(bank.tick+1, stop+1):
            audit = (.75, .6) if t % 3 else None
            args = dict(requested=ids, debt=(.1, .2, (t % 10)/10))
            actual = bank.step(t, .83, audit, proposal=proposal if t == stop else None, **args)
            expected = resident.step(t, .83, audit, **args)
            assert actual.tobytes() == expected.tobytes()

    assert not bank._bank._clean_epoch
    advance(128, (0, 1))
    assert bank._bank._clean_epoch and len(bank.active_idx) == 2
    advance(256, (2, 3))  # Different logical addresses, same live classes.
    assert bank._bank.tape_start == 256 and not bank._bank.seen.any()
    advance(384, (0,))  # One class dropped out of the working set.
    assert bank._bank._clean_epoch and bank.stats()["archived_states"] == 1
    advance(525, (2,))  # One stable sleep with a pending cold tape.
    assert bank.probe_kernel(3, "std_1") == resident.probe_kernel(3, "std_1")
    assert not bank._bank._clean_epoch and bank.cold_replay_ticks == 141
    advance(640, None)
    assert bank._bank._clean_epoch and not bank._bank.tape
    bad = (Rule(sensor=(.4, 1.)), Rule(), Rule(), Rule())
    advance(768, None, bad)
    assert bank.failed_proofs == 1 and not bank._bank._clean_epoch
    advance(896, None)  # The failed proposal cannot authorize another skip.
    assert bank._bank._clean_epoch and bank.sleep_commits == 6
    assert calls["refine_partition"] == calls["_certified"] == [128, 384, 640, 768, 896]


def test_cold_probe_reactivation_replays_missed_time_audits_and_unequal_debt():
    records = [LogicalRecord(2., .6)]*2
    bank, resident = Dispatch(records), Dispatch(records, consolidate=False)
    for d in (bank, resident):
        d.debt[:] = [(1.1, .2, .4), (.4, 1.5, .6)]
    for t in range(1, 385):
        if t == 270:
            assert bank.stats()["archived_states"] == 1
            assert bank.probe_kernel(1, "boundary_1") == resident.probe_kernel(1, "boundary_1")
            assert bank.stats()["cold_replay_ticks"] == 128+13
        audit = (.9, .3) if t % 3 == 0 else None
        outputs = [d.step(t, .61, audit, requested=(0,) if t < 270 else None)
                   for d in (bank, resident)]
        assert np.array_equal(*outputs)
    assert bank.stats()["cold_hits"] == bank.stats()["cold_reactivations"] == 1
    for key in ("u", "P", "q", "debt", "versions"):
        assert np.array_equal(getattr(bank, key), getattr(resident, key))


def test_dirty_sleep_batches_cold_replay_without_losing_audit_order_or_debt():
    rows = [LogicalRecord(1. + i, .13*i) for i in range(5)]
    bank, resident = Dispatch(rows), Dispatch(rows, consolidate=False)
    for policy in (bank, resident):
        policy.debt[:, 0] = np.arange(5)/10
    for t in range(1, 258):
        ids = (0, 1) if t <= 128 else (0,) if t <= 256 else None
        pair = (.1*(t % 9), .03*t) if t % 4 else None
        a, b = [d.step(t, .83, pair, requested=ids) for d in (bank, resident)]
        assert a.tobytes() == b.tobytes()
        if t == 256:
            assert bank.cold_replay_ticks == 3*128 and bank.cold_hits == 0
            for i, cls in enumerate(bank._bank.classes):
                assert bank._bank.row(cls).signature() == resident._bank.row(i).signature()
    assert bank.cold_replay_ticks == 3*128 + 4 and bank.cold_hits == 4


def test_scope_screen_uses_only_training_prefix_and_preserves_callable_parent():
    x = np.tile([.1, .2, .8, .95], 16)
    pairs = [(i, v, response(v, 1.2, .65)) for i, v in enumerate(x, 1)]
    scope = ScopeRecut(parent_slope=1.2, protected=((0., .61),))
    assert not scope.consider(127, pairs)
    assert scope.consider(128, [(0, .5, -1000.)] + pairs)
    h = np.maximum(0., x[:48]-.65)
    assert scope.knot == .65 and scope.slope == pytest.approx(1.2*(h @ h)/(h @ h+1.e-4))
    assert scope.commits[0]["high"] == 8
    assert scope.commits[0]["forward_sse"] <= .9*scope.commits[0]["parent_sse"]
    assert scope.predict(.6, tick=129) == scope.parent(.6) == response(.6, 1.2, .5)
    assert not scope.dependencies
    assert scope.predict(.9, tick=130) != scope.parent(.9)
    event, = scope.dependencies
    assert (event["commit_tick"], event["tick"], event["parent_version"], event["version"]) == (
        128, 130, 0, 1)
    assert event["old_z"] == scope.parent(.9) and event["new_z"] == scope.predict(.9)
    # A later validation block preferring the parent vetoes the train winner.
    nominal = [(i, v, response(v, 1.2, .5)) for i, v in enumerate(x, 1)]
    assert not ScopeRecut().consider(128, nominal)
    assert not ScopeRecut().consider(128, pairs[:48]+nominal[48:])
    sparse = (pairs[:48] + [(i, .1, response(.1)) for i in range(49, 62)]
              + [(i, .9, response(.9, 1.2, .65)) for i in range(62, 65)])
    assert not ScopeRecut().consider(128, sparse)
    assert not ScopeRecut().consider(128, pairs[1:])
    with pytest.raises(ValueError):
        ScopeRecut().consider(128, pairs[::-1])
    with pytest.raises(ValueError):
        ScopeRecut().consider(128, pairs[:-1]+[(128, .9, .2)])


def test_live_recut_changes_a_later_public_dependency_and_keeps_parent():
    e = Environment(0, "R3_split")
    p = A8(0, "main", split_grid=True)
    e.run(p)
    commit = p.scope.commits[0]
    assert commit["tick"] == 256 and commit["knot"] == e.truth(257).kappa
    assert p.scope.parent(.3) == p.scope.predict(.3)
    dependencies = [d for d in p.scope.dependencies if d["commit_tick"] == 256]
    assert dependencies
    for d in dependencies:
        event = e.log[d["tick"]-1]
        assert event.view.x_t == d["x"] and d["tick"] > 256
        assert d["version"] == d["parent_version"]+1
        assert d["old_point"] != d["new_point"] or d["old_band"] != d["new_band"]
        assert event.report.z_hat == d["new_point"]
        assert (event.report.base_low, event.report.base_high) == d["new_band"]
    assert any(certified_actions(*d["old_band"], e.thresholds) !=
               certified_actions(*d["new_band"], e.thresholds) for d in dependencies)


@pytest.mark.parametrize("arm", ARMS)
def test_all_arms_end_to_end_no_future_no_ledger_breach(arm):
    e = Environment(1, "R4", lag=-3, fault="gain_low")
    p = make_controller(arm)
    p.reset(1, "main", probe_phase=e.probe_phase)
    def step(view, buy):
        assert type(view) is PublicStepView
        assert not any(hasattr(view, k) for k in ("target", "onset", "truth", "fault"))
        assert all(a.tick == view.tick-2 for a in view.new_audits)
        return p.step(view, buy)
    e.run(step)
    z = [e.truth(i+1).z_clean for i in range(e.horizon)]
    result = metrics.score_episode(e.log, z, onset=e.onset, scenario=e.scenario,
                                   ledger=p.ledger, probe_cap=e.probe_cap,
                                   second_onset=e.h_onset)
    assert not result["ledger_breach"] and not result["model_escape"]
    assert result["probes"] == e.probes_spent <= 64
    assert len(p.ledger.history) == e.horizon
    assert p.ledger.verify_invariant(dict(enumerate(z,1)))
    assert result["utility"] == pytest.approx(-sum(f.loss.total for f in e.log)/e.horizon)
    assert result["r20"] == pytest.approx(sum(f.loss.total for f in e.log[e.onset-1:e.onset+19]))
    assert result["r20_second"] == pytest.approx(
        sum(f.loss.total for f in e.log[e.h_onset-1:e.h_onset+19]))
    assert result["event_loss"] == pytest.approx(
        np.sqrt(np.mean([(e.log[t].report.z_hat-z[t])**2
                         for t in range(e.onset-1,e.onset+19)]))/.2)
    assert result["raw_coverage"] == pytest.approx(np.mean([
        f.report.base_low <= y <= f.report.base_high for f,y in zip(e.log,z)]))
    for f in e.log:
        r, v = f.report, f.view
        assert len(f.probes) <= 2
        assert r.actions == certified_actions(r.band_low, r.band_high, v.thresholds)
        assert f.loss.wrong == 0 or f.loss.miss
        assert not r.write_mask or r.alarm_class not in ("UNKNOWN", "NONE")
        assert r.cpu_time_s >= 0 and r.wall_time_s >= 0
    if arm == "A1":
        assert len(p.sensitivity) == len(e.log)
        assert any(ok and a != b for a,b,ok in p.transcript)
        for (a,b,ok),s,f in zip(p.transcript,p.sensitivity,e.log,strict=True):
            assert s == .25*a+.75*b and f.report.z_hat == .75*a+.25*b
            assert ok or a == b
    if arm == "A2":
        assert p.raw_intervals == [(f.report.base_low,f.report.base_high) for f in e.log]
        assert p.wrapped_intervals == [(f.report.band_low,f.report.band_high) for f in e.log]
        assert len(p.prefix) == e.horizon-2
    if arm in ("A4","A5","A6","A7","A8"):
        assert len(p.engine.frames) == 32
        assert p.dispatch.stats()["sleep_commits"] == (0 if arm=="A6" else 3)
        assert all(0 < r["replay"] <= 32 for r in p.engine.repairs)
        assert p.engine.state.mean.shape == (p.engine.model.nv,2)
        assert p.engine.state.cov.shape == (p.engine.model.nv,2,2)


def test_retro_adj_matches_explicit_leave_one_out_at_training_and_query():
    rng = np.random.default_rng(105)
    x = rng.normal(size=(25,4))
    y = rng.normal(size=len(x))
    q = rng.normal(size=4)
    fit,band,press,new = retro_adj(x,y,q,ridge=.2)
    def coef(rows):
        a = x[rows]
        return np.linalg.solve(a.T @ a+.2*np.eye(4),a.T @ y[rows])
    masks = ~np.eye(len(x),dtype=bool)
    beta = np.array([coef(idx) for idx in masks])
    assert np.allclose(press,y-np.sum(x*beta, axis=1))
    assert new == pytest.approx(beta @ q)
    assert fit == pytest.approx(q @ coef(slice(None)))
    rank = ceil(.9*(len(y)+1))-1
    assert band == pytest.approx((-sorted(abs(press)-new)[rank], sorted(abs(press)+new)[rank]))
    assert retro_adj(x[:8],y[:8],q)[1] == (-inf,inf)
    p = A2(safety=False)
    e = Environment(0,"R0",delay=20)
    for _ in range(21):
        e.commit(p.step(e.start_tick(),e.buy))
    assert len(p.prefix)==1 and p.alpha == pytest.approx(.101)
    assert p.raw_intervals == p.wrapped_intervals


def test_signed_margin_and_frozen_selection_on_common_transcript():
    thresholds = np.linspace(-.25,1.25,32)
    gap = response(.3)-thresholds
    assert signed_fifo_kernel_step(gap,.3,.9,.4,.2) is gap
    assert gap == pytest.approx(response(.9)-thresholds)
    assert signed_fifo_kernel_step(2.,3.,1.,.4,.2) == pytest.approx(-.4)
    rows = [[(4.,2.,0.,True,False,1.,1.), (2.,4.,0.,True,True,3.,1.)]]
    result = score_frozen_v1_fixture(rows)
    a,b = result["predictions"][0]
    assert a == dict(always_fallback_25=1.5,selective_25=3.,always_fallback_75=.5,selective_75=3.)
    assert b == dict(always_fallback_25=3.,selective_25=3.,always_fallback_75=1.,selective_75=1.)
    assert result["scores"]["selective_25"]["cvar90"] == round(2**.5,6)
    frozen = score_frozen_v1_fixture()
    assert frozen["probes"] == 16 and len(frozen["predictions"][0]) == 20
    # Different points can have equal six-place probe scores.
    differences = [p["selective_25"] != p["always_fallback_25"]
                   for block in frozen["predictions"] for p in block]
    assert any(differences) and not all(differences)


@pytest.mark.parametrize("arm", ARMS[2:])
def test_quiet_boundary_probe_preserves_standards_and_reactive_budget(arm):
    for spare in (4, 5):
        e = Environment(10, "R0")
        p = make_controller(arm, 10, "main")
        for _ in range(129):
            e.commit(p(e.start_tick(), e.buy))
        schedule = p.engine._schedule.copy()
        view = replace(e.start_tick(), remaining_probe_cap=len(schedule)+spare)
        assert view.tick not in schedule and response(view.x_t) < imm.SIGMA_OBS
        e.commit(p(view, e.buy))
        paid = [(probe.probe_id, probe.cost) for probe in e.log[-1].probes]
        assert paid == ([("boundary_1", .02)] if spare > 4 else [])
        assert p.engine._schedule == schedule
        assert e.log[-1].report.alarm_class == "NONE"


def test_matched_schedule_masks_and_a4_separate_writes():
    e = Environment(2,"R2",fault="polarity")
    schedule = _fixed(e.probe_phase)
    result = []
    for arm in ("A4","A6","A8"):
        p = make_controller(arm,2,"main",fixed_trace=schedule)
        e = Environment(2,"R2",fault="polarity")
        e.run(p)
        assert e.probes_spent == 64
        assert {f.view.tick:tuple(probe.probe_id for probe in f.probes)
                for f in e.log if f.probes} == schedule
        assert any(f.report.write_mask == {"V"} for f in e.log)
        result.append([replace(f.report,cpu_time_s=0.,wall_time_s=0.) for f in e.log])
    assert result[1] == result[2]
    masked = Environment(2,"R2",masked_probe_replay=schedule)
    masked.run(A8(2))
    assert masked.probes_spent == 64
    assert all(probe.value is None for f in masked.log for probe in f.probes)


def test_retained_law_measured_without_sensor_and_reset_ledger_persists():
    for arm in ("A5","A8"):
        e = Environment(0,"R5")
        p = make_controller(arm,0)
        snapshots = {}
        for tick in range(1,257):
            e.commit(p(e.start_tick(),e.buy))
            if tick in (128,256):
                snapshots[tick] = p.xi_A
        diff = metrics.a_law_forgetting(*snapshots.values(), e.xi_A)
        assert snapshots[128] == pytest.approx(e.xi_A)
        assert len(p.ledger.history)==256 and p.ledger.verify_invariant()
        if arm=="A8":
            assert abs(diff)<1.e-14 and any(r["writes"]==["H"] for r in p.engine.repairs)
        else:
            assert diff>0 and all(r["writes"]==["H","V"] for r in p.engine.repairs)


@pytest.mark.parametrize("jitter",[False,True])
def test_delay_exact_support_and_common_base_replay(jitter):
    name = "delay_alt10_placebo" if jitter else "delay_alt10"
    for arm in ("A7","A8"):
        e = Environment(1,name,sensor_offset=.12)
        p = make_controller(arm,1,name)
        assert isinstance(p.ledger,IndependentSupportLedger) == (arm=="A7")
        e.run(p)
        result = metrics.score_episode(e.log,[e.truth(t).z_clean for t in range(1,201)],
                                       onset=e.onset,scenario=name,ledger=p.ledger)
        key = "common_joint" if arm=="A8" else "common_reserve"
        assert result[key+"_service"] == result["service"]
        assert result[key+"_coverage"] == pytest.approx(result["coverage"])
        assert result["hull_coverage"]==1 and not p.ledger.model_escape
        assert all(not f.audits for f in e.log[:20])


def test_noaa_raw_train_dev_join_and_sealed_archive_manifest():
    # This full-archive reference is independently verified by the eval
    # loader only. The test deliberately does not touch sealed monthly values.
    assert real.NOAA_ARCHIVE_COUNTS == {"MLO":305,"BRW":311,"SMO":302,"SPO":307}
    assert sum(real.NOAA_ARCHIVE_COUNTS.values()) == 1225
    assert real.noaa_counts("train") == {"MLO":156,"BRW":155,"SMO":152,"SPO":151}
    assert real.noaa_counts("dev") == {"MLO":60,"BRW":60,"SMO":59,"SPO":60}
    for site,pairs in real.noaa_pairs().items():
        assert all(2011 <= year <= 2015 and min(channels)>250
                   for (year,_),channels in pairs.items())
        assert abs(np.mean([a-b for a,b in pairs.values()])) < 2
    base,offset = list(real.noaa_episodes())[:2]
    assert base.targets == offset.targets
    k = offset.onset-1
    assert base.points[k].prediction == offset.points[k].prediction
    assert offset.points[k].observation-base.points[k].observation == pytest.approx(-6.4)
    assert offset.points[k+1].offers[0][2]-base.points[k+1].offers[0][2] == pytest.approx(-6.4)


def test_airfoil_withheld_matched_spectra_and_yacht_raw_ratio():
    matches = real.airfoil_matches()
    assert len(matches)==20
    assert all(a <= 5.5 < b for a,b,_ in matches.values())
    counts = [len(f) for _,_,f in matches.values()]
    assert min(counts)==7 and max(counts)==15
    episodes = list(real.airfoil_episodes())
    assert len({e.cluster for e in episodes}) == 5
    first,offset = episodes[:2]
    assert first.targets == offset.targets
    assert np.allclose([a.prediction-b.prediction for a,b in zip(first.points,offset.points)],8.)
    assert len({p.coordinates[-1] for p in first.points})==len(first.targets)
    assert real.yacht_readout(5.,1.25)==log1p(6.25)
    assert real.yacht_readout(5.,1.25)!=1.25*log1p(5.)
    assert set(real.YACHT_GAINS)=={1.1,1/1.1,1.25,1/1.25}
    for e in real.yacht_episodes():
        assert e.scale==.08 and {3.5,4.25} <= {p.coordinates[0] for p in e.points}


def test_fd003_corruption_recomputes_every_s12_feature():
    base = np.arange(80*26,dtype=float).reshape(80,26)
    for drift in (False,True):
        other = real.corrupt_fd003_prefix(base,1.3,drift,onset=67)
        assert not np.shares_memory(other,base)
        assert np.array_equal(other[:66],base[:66])
        expected = base[-21:,16].copy()
        expected[-14:] += 1.3*(np.arange(1,15)/14 if drift else 1.)
        assert real.fd003_features(other)[-4:] == pytest.approx(
            (expected[-1],expected[-1]-expected[0],expected.mean(),expected.std()))
    episodes = list(real.fd003_episodes())
    assert len({e.cluster for e in episodes}) == 25
    assert {e.task for e in episodes} == {"level","change"}
    assert all(e.scale==.65 and e.horizon==1 for e in episodes)
    assert real.fd003_censoring()[80] == dict(at_risk=25,censored=0,scored=25)
    assert episodes[0].points[0].coordinates[-4] != episodes[2].points[0].coordinates[-4]


@pytest.mark.parametrize("loader", [real.noaa_episodes,real.airfoil_episodes,
                                    real.yacht_episodes,real.fd003_episodes])
def test_real_public_boundary_and_rekey(loader):
    e = next(loader())
    def policy():
        p = A8(scenario=e.family,scale=e.scale,train_quantile=real.training_quantile(real.train_quantiles(),e))
        def issue(view,buy):
            assert len(bytes.fromhex(view.request_id))==32
            assert not any(hasattr(view,field) for field in (
                "row","site","eligible","qc","unit","targets","variant","injected"))
            return p.step(view,buy)
        return issue
    assert real.rekey_invariance_check(e,policy)
    e.run(policy())
    assert e.probes_spent <= e.probe_cap
    result = metrics.score_episode(e.log,e.targets,onset=e.onset,scenario=e.family,scale=e.scale)
    if e.horizon<20:
        assert result["r20"] is None and result["coverage20"] is None


def test_balanced_twin_linear_discriminator_and_planted_leak():
    x = [(t/23,t,sha256(str(t).encode()).hexdigest()) for t in range(20)]
    labels = [0]*20+[1]*20
    assert real.twin_id_classifier_auc(x+x,labels)==.5
    assert real.twin_id_classifier_auc(x+[(a+4,t,k) for a,t,k in x],labels)==1.


def test_event_infinite_score_and_manual_losses():
    log = EventLog()
    for t,(low,high,y) in enumerate(((0.,.1,.3),(-inf,inf,1.)),1):
        v = PublicStepView(t,.2,0,3-t,2,0,(),None,(),.02,(.1,.2))
        r = DecisionReport(t,0.,low,high,low,high,"direct",
                           certified_actions(low,high,v.thresholds),t==2,False,
                           "NONE",frozenset(),t,False,0.,0.)
        log.append(v,(),r,y)
    result = metrics.score_episode(log,[.3,1.],onset=1,scenario="R3")
    assert result["utility"] == pytest.approx(-.6)
    assert result["service"]==result["coverage"]==result["full_cover"]==.5
    assert result["proper_coverage"]==result["action_coverage"]==0.
    assert result["proper_interval_score"]==pytest.approx(4.1)
    assert result["interval_score"]==result["width"]==inf
    assert _safe(result)["width"]=="Infinity"
    assert result["event_loss"]==pytest.approx(np.sqrt((.09+1)/2)/.2)
    with pytest.raises(ValueError):
        metrics.score_episode(log,[.1,1.],onset=1,scenario="R3")


def test_paired_bootstrap_reproducible_whole_cluster_resampling():
    rows = [dict(arm=a,bundle=i,scenario="R1",r20=float(i+1)+(a=="A3"),
                 utility=-i/10+.05*(a=="A8"),event_loss=float(i))
            for i in DEV_BUNDLES for a in ("A8","A3")]
    assert BOOTSTRAP_SEED==20261230
    b = metrics.paired_bootstrap(rows)
    assert b == metrics.paired_bootstrap(rows,seed=20261230)
    assert b["draws"]==10000
    assert b["utility_gain"]["lower95"] == pytest.approx(.05)
    assert b["recovery_gain"]["lower95"]==1.
    assert b["r20_threshold"]["point"] == pytest.approx(8.5-.7*9.5)
    assert b["cvar90_a8"]["point"] == pytest.approx(14.5)
    idx = np.random.default_rng(20261230).integers(16,size=(10000,16))
    assert b["r20_ratio"]["upper95"] == pytest.approx(
        np.quantile((idx.mean(1)+1)/(idx.mean(1)+2),.95))
    with pytest.raises(ValueError):
        metrics.paired_bootstrap(rows[:-1])


def test_gate_thresholds_strictness_and_missing_denominators():
    rows = []
    for arm in ARMS:
        a8 = arm=="A8"
        for name in ("R0","R1","R2","R3","R4","R5","delay_alt10",*metrics.REAL):
            rows.append(dict(scenario=name,arm=arm,bundle=0,cluster="site",ticks=384,
                utility=-.1 if a8 else -.2,service=.8 if a8 else .82,coverage=.9,
                full_cover=.05,accuracy=.85,null_call=.05,ledger_breach=False,
                event_loss=.01 if a8 else .05,both_recall=.85 if name=="R4" else None,
                r20=.7 if a8 else 1.,return_r20=.7 if a8 else 1.,
                return_loss=.01 if a8 else .02,forgetting=0. if a8 else .01))
    timing = dict(a8_a1=1.3,a8_a6=.999,utility8=-.1,utility1=-.1,equivalent=True)
    def gates(**kw):
        return metrics.evaluate_gates(rows,pulse=True,draws=100,expected_bundles=[0],**kw)
    assert not gates()["Added Mechanism"]
    next(r for r in rows if r["scenario"]=="delay_alt10" and r["arm"]=="A7")["service"]=.79
    result = gates(timing=timing)
    assert all(result[k] for k in ("Integrity","G1","G2","G3","Added Mechanism","screen"))
    assert gates(timing=dict(timing,workloads=2,reps=2))["G3"] is None
    assert not gates(timing=dict(timing,a8_a6=1.))["G3"]
    for r in rows:
        if r["arm"]=="A3":
            r["r20"] = 0.
    assert not gates()["G2"]
    rows.pop(0)
    assert not gates()["Integrity"]


def test_dev_raw_export_has_replay_fields_and_no_parallel_clock_metrics():
    import io
    import json
    from hegel_v2.runner import _episode, _real_run
    cfg = {"dev_pool":[0.]*16,"thresholds":dict.fromkeys(ARMS,.38)}
    raw = io.StringIO()
    row,trace,_ = _episode("A8",0,"R4",cfg,stream=raw,policy="fixed",lag=2)
    events = list(map(json.loads,raw.getvalue().splitlines()))
    assert len(events)==384 and row["probes"]==64 and trace
    e = events[row["onset"]-1]
    assert e["second_onset"]==e["onset"]+2
    assert e["truth"]["z_clean"]==e["target"]
    assert "target" not in e["view"] and "cpu_time_s" not in e["report"]
    assert e["policy"]=="fixed"
    raw = io.StringIO()
    cfg["Q_train"] = real.train_quantiles()
    _real_run(next(real.fd003_episodes()),cfg,raw)
    rows = list(map(json.loads,raw.getvalue().splitlines()))
    assert len(rows)==8 and {r["request"]["clock"] for r in rows}=={80}
    assert len(set(r["request"]["request_id"] for r in rows))==1


def test_silent_checks_proactive_and_cap_zero_prefix_identical():
    views = []
    for null in (False,True):
        e = Environment(1,"R4_silent",null=null,probe_cap=0)
        p = A8(1,"R4_silent")
        trace = []
        for _ in range(min(e.onset+19,40)):
            r = p(e.start_tick(),e.buy)
            e.commit(r)
            trace.append(replace(r,wall_time_s=0.,cpu_time_s=0.))
        views.append(trace)
    assert views[0]==views[1]
    e = Environment(1,"R4_silent",null=True,probe_cap=80)
    p = A8(1,"R4_silent")
    for _ in range(75):
        e.commit(p(e.start_tick(),e.buy))
    readings = [f.view.tick for f in e.log if f.probes]
    assert np.diff(readings).tolist()==[25,25]


def test_fork_defers_both_writes_and_h_only_repair_preserves_v():
    e = Environment(1,"R0")
    p = A8(1)
    for _ in range(4):
        e.commit(p(e.start_tick(),e.buy))
    model = p.engine
    before = model.sensor
    view = e.log[-1].view
    assert not model._repair(view,"UNKNOWN",frozenset())
    assert model.forks.keys() >= {"H","V"} and model.sensor==before
    assert model._repair(view,"H",frozenset("H"))=={"H"}
    assert not model.forks and model.repairs[-1]["shadow"]
    assert model.sensor==before and "V" not in model.confirmed
    assert np.isfinite(model.jump_log_lr)


def test_natural_hot_margins_and_cold_catchup_match_resident_bank():
    e = Environment(0,"R6")
    bank, full = Dispatch(e.logical_records), Dispatch(e.logical_records,consolidate=False)
    for t in range(1,386):
        request = bank.nearest(-.2 if t < 385 else .2)
        x = e.x_at(t)
        audit = (e.x_at(t-2),e.truth(t-2).z_clean) if t > 2 else None
        y = bank.step(t,x,audit,requested=request)
        assert np.array_equal(y,full.step(t,x,audit,requested=request))
        assert np.allclose(bank.margin_for(request),y[0]-e.thresholds,atol=1.e-13,rtol=0)
        if t==384:
            assert bank.margins.shape==(1,32) and bank.stats()["archived_states"]==63
            assert full.margins.shape==(64,32)
    assert bank.stats()["cold_reactivations"] == 1
    assert bank.stats()["cold_replay_ticks"] >= 256


def test_direct_route_requires_nine_audits_and_strict_certified_gain():
    engine = A8(dev_pool=[4.]*9).engine
    view = replace(Environment(0,"R0").start_tick(),tick=11,x_t=1.,demand_bin=1)
    atoms = engine._targets(1.)
    candidate = engine.candidates["sibling"]
    for tick in range(1,10):
        candidate.register(tick,.6,.05,"sibling",1)
        assert engine._route(view,atoms,.6)[0] == "direct"
        candidate.audit(tick,.6)
    assert engine._route(view,atoms,.6)[0] == "sibling"
    assert engine._route(view,atoms,.6,q=0.)[0] == "direct"


@pytest.mark.parametrize("arm", ["A6","A8"])
def test_factored_rollback_anchors_sensor_and_replays_paid_evidence(arm):
    e = Environment(3,"R5")
    p = make_controller(arm,3,fixed_trace={1:("std_0","boundary_1"),2:("std_1",)})
    for _ in range(2):
        e.commit(p(e.start_tick(),e.buy))
    old = p.ledger.history
    provisional = p.engine.frames[1].prior.mean.copy()
    e.commit(p(e.start_tick(),e.buy))
    first, second, third = p.engine.frames
    assert first.audit == e.truth(1).z_clean and second.audit is None
    assert p.ledger.history[:2] == old
    m = p.engine.model
    state = m.predict_factored(first.prior)
    for probe,z in zip(first.probes,(0.,first.boundary),strict=True):
        state = m.read_factored(state,probe.value,z)
    law = -.5*((first.atoms-first.audit)/.01)**2
    state = m.condition(state,law.repeat(m.nv))
    # Check both the continuous correction and the sensor likelihood.
    mean,cov,ll = imm._kalman(state.mean,state.cov,first.y,np.full(m.nv,first.audit),imm.R)
    post = m.condition(state,np.tile(ll,m.nh))
    assert not np.allclose(provisional,mean)
    assert np.allclose(second.prior.weights,post.weights,atol=1.e-13,rtol=0.)
    assert np.allclose(second.prior.mean,mean,atol=1.e-13,rtol=0.)
    assert np.allclose(second.prior.cov,cov,atol=1.e-13,rtol=0.)
    state = m.predict_factored(replace(post,mean=mean,cov=cov))
    state = m.read_factored(state,second.probes[0].value,1.)
    state = m.read_factored(state,second.y,second.atoms)
    assert np.allclose(third.prior.mean,state.mean)
    assert np.allclose(third.prior.weights,state.weights)
    for _ in range(22):
        e.commit(p(e.start_tick(),e.buy))
    frames = list(p.engine.frames)[-20:]
    expected = m.alarm_masses(frames[0].prior,(f.likelihood for f in frames))
    assert max(abs(expected-p.engine.alarm_masses)) < 1.e-13


def test_delay_singleton_is_informative_and_common_stream_separates():
    ledger = FeasibleHistoryLedger.delay_alt10()
    assert ledger.is_full_cover(1,(.6,1.2))
    ledger.issue(1,(.6,.6))
    ledger.audit(1,.6)
    assert ledger.support(21)=={.6}
    assert not ledger.is_full_cover(21,(.6,.6))
    assert ledger.is_full_cover(21,WHOLE_SPACE)
    fixed, jitter = (metrics.common_delay_streams(j) for j in (False,True))
    for name in fixed:
        assert fixed[name]["A8"]["service"] > fixed[name]["A7"]["service"]
    assert fixed["always_0.6"]["A8"]["singletons"] == 6
    assert fixed["always_0.6"]["A7"]["singletons"] == 4
    assert jitter["always_0.6"]["A8"] == jitter["always_0.6"]["A7"]
    # Check the actual prior, paid readings and MAP issues on every dev phase.
    served = defaultdict(int)
    for b in DEV_BUNDLES:
        for arm in ("A7","A8"):
            e = Environment(b,"delay_alt10",sensor_offset=.12)
            p = make_controller(arm,b,e.scenario,probe_phase=e.probe_phase)
            for _ in range(20):
                report = p(e.start_tick(),e.buy)
                e.commit(report)
                assert report.base_low == report.z_hat == report.base_high
                assert report.z_hat in (.6,1.2)
                served[arm] += int(not report.is_full_cover)
            assert p.ledger.verify_invariant()
    assert served["A8"] > served["A7"]


def test_calibration_never_opens_dev_targets_and_keeps_twins_disjoint(monkeypatch):
    for loader in (real.airfoil_episodes,real.yacht_episodes,real.fd003_episodes):
        train = {e.cluster for e in loader("train")}
        dev = {e.cluster for e in loader("dev")}
        assert train and dev and train.isdisjoint(dev)
    for name in ("noaa_pairs","_halves","_fd003_data"):
        fn = getattr(real,name)
        def guarded(*args,fn=fn):
            assert args[int(fn.__name__=="_halves")] == "train"
            return fn(*args)
        monkeypatch.setattr(real,name,guarded)
    q = real.train_quantiles()
    assert set(q) == set(real.SCALES)
    assert q["FD003"]["level"] != q["FD003"]["change"]
    for loader in (real.airfoil_episodes,real.yacht_episodes,real.fd003_episodes):
        scores = defaultdict(list)
        for task,score in real._training_scores(loader):
            scores[task].append(score)
        e = next(loader("train"))
        for task,values in scores.items():
            rank = ceil(.9*(len(values)+1))
            assert real.training_quantile(q,replace(e,task=task)) == sorted(values)[rank-1]


def test_noaa_cohort_receives_exact_calendar_audits_before_issue_and_flushes_tail():
    cohort = real.ReplayCohort()
    # Include both a full 60-month station and a gap in the calendar.
    stations = [e for e in real.noaa_episodes("dev") if e.variant == "null/+0"]
    assert {e.horizon for e in stations} == {59, 60}
    for episode in stations:
        controller = A1(scenario="NOAA", scale=episode.scale)
        start = len(cohort.ledger.history)
        released = {}

        def issue(view, buy):
            due = {i: episode.targets[i-1] for i, point in enumerate(episode.points, 1)
                   if point.clock + 2 <= view.clock}
            assert {a.tick: a.z_clean for a in view.new_audits} == {
                i: z for i, z in due.items() if i not in released}
            released.update(due)
            assert len(cohort.ledger._labels) == start + len(due)
            assert all(cohort.ledger._labels[start+i] == z for i, z in due.items())
            if episode.horizon == 60 and view.tick == 3:
                assert due == {1: episode.targets[0]}
            return controller(view, buy)

        wrapped = episode.run(issue, cohort=cohort)
        assert len(released) < episode.horizon
        assert tuple(cohort.ledger._labels.values())[start:] == episode.targets
        for event, local in zip(wrapped, episode.log, strict=True):
            assert [(a.tick, a.z_clean) for a in event.audits] == [
                (a.tick, a.z_clean) for a in local.audits]
            for a in event.audits:
                assert (a.issued_low, a.issued_high) == cohort.ledger.history[start+a.tick-1].band
    assert cohort.ledger.verify_invariant()


@pytest.mark.parametrize("loader", [real.yacht_episodes,real.fd003_episodes])
def test_cohort_releases_due_labels_and_covers_short_replays(loader):
    q = real.train_quantiles()
    streams = defaultdict(real.ReplayCohort)
    hits = count = 0
    for episode in loader("dev"):
        cohort = streams[episode.variant]
        n = len(cohort.ledger.history)
        p = A8(scenario=episode.family,scale=episode.scale,
               train_quantile=real.training_quantile(q,episode))
        def issue(view,buy):
            assert len(cohort.ledger._labels) == n + max(0, view.tick-2)
            return p(view,buy)
        log = episode.run(issue,cohort=cohort)
        assert len(cohort.ledger._labels)==n+episode.horizon
        for event,raw in zip(log,episode.log,strict=True):
            assert event.probes == raw.probes
            assert event.report.base_low == raw.report.base_low
            hits += 1-event.loss.miss
            count += 1
    assert hits/count >= .9
    assert all(c.ledger.verify_invariant() for c in streams.values())
