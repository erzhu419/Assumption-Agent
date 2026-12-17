"""Offline M2c counterexamples and independent decision calculations."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import math
from statistics import NormalDist

import numpy as np
import pytest
from scipy.special import ndtr, ndtri
from scipy.stats import chi2, multivariate_normal

from hegel_machine.cognition.m13_calibration_graph import (
    BipartiteCalibrationGraph, CalibrationCellObservation, DecisionMarginCertificate,
    IncrementalRecertificationIndex, SensorModelFamily, posterior_predictive_regret_from_slope,
)
from hegel_machine.cognition.m13_contracts import (
    AssetRetentionStatus, EvidenceVerdict, IndependentTrialLedger, TransportPermission,
)
from hegel_machine.cognition.m13_credit import M13CreditLedger
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m13_investigation import (
    InvestigationExecutor, InvestigationObligation, InvestigationResult, InvestigationStatus,
    infer_noisy_shape_posterior, run_depth2_nonlinear_investigation,
)
from hegel_machine.cognition.m13_observation_design import (
    MECHANISM_HYPOTHESES, CalibrationExperiment, ExperimentalOption, MechanismUncertaintyFilter,
    TwoStageBayesianExperimentPlanner, compute_continuation_option_value,
    expected_payoff_over_gaussian_gain, threshold_split_expected_value,
)
from hegel_machine.cognition.m13_transport import (
    CrossedEstimate, CrossedTransportRegistry, M13DependencyBlanket,
)
import m13_llm_bridge as llm
from m13_pilot_arms import Agent, STREAMS, Stream
from test_m13_stage0_falsification import _match, _receipt, _response, _sources


def test_continuation_charges_now_once_and_prices_waiting_at_full_cost():
    for later in (.08, .06):
        value = compute_continuation_option_value(
            [(1., .13)], current_cal_cost=.06, future_cal_cost=later, can_calibrate_later=True,
        )
        assert value == pytest.approx(later)
        option = ExperimentalOption("calibrate_only", continuation_value=value, cost=.06)
        assert option.envoi == pytest.approx(later - .06)
    tie = compute_continuation_option_value([(1., 1.)], current_cal_cost=.06)
    assert ExperimentalOption("calibrate_only", continuation_value=tie, cost=.06).envoi == 0.
    for p in (.4, 6/13, .5, 1.):
        value = compute_continuation_option_value(
            [(p, .065)] * 2, current_cal_cost=.06, can_calibrate_later=False,
        )
        assert value == pytest.approx(.13 * p)
        only = ExperimentalOption("calibrate_only", 0., value, .06)
        both = ExperimentalOption("calibrate_and_measure", 33/640, value, .12)
        assert (only.envoi > 0) == (p > 6/13)
        assert only.envoi - both.envoi == pytest.approx(.0084375)


def _reading(i, j, y, variance, unit=None):
    return CalibrationCellObservation(i, j, y, variance, 1, 1, (unit or f"{i}/{j}",))


@pytest.mark.parametrize("scale", [1., 1e-6])
def test_psd_cycle_rank_and_probability_are_invariant_to_units(scale):
    rows = [_reading(i, j, scale * y, .75 * scale**2)
            for (i, j), y in zip(product("AB", "12"), (1., 1., 1., 2.))]
    covariance = scale**2 * (np.eye(4) - np.ones((4, 4)) / 4)
    result = BipartiteCalibrationGraph(rows, covariance=covariance).diagnose_cycles()
    assert result.dof == 1
    assert result.chi2_stat == pytest.approx(.25)
    assert result.p_value == pytest.approx(.6170750774519738)


def test_noisy_leaf_does_not_give_an_exact_cycle_stochastic_rank():
    rows = [_reading(i, j, -2., 0.) for i, j in product("AB", "12")]
    rows.append(_reading("B", "3", -2., 1.))
    graph = BipartiteCalibrationGraph(rows)
    result = graph.diagnose_cycles()
    assert (result.dof, result.chi2_stat, result.p_value) == (0, 0., 1.)
    assert result.additivity_consistent
    prediction = graph.posterior("A", "3")
    assert prediction.mean == pytest.approx(-2.) and prediction.variance == pytest.approx(1.)
    assert not prediction.negative_transfer_flagged


def test_noiseless_cycle_residual_is_relative_even_at_small_scales():
    rows = [_reading(i, j, 0., 0.) for i, j in product("AB", "12")]
    zero = BipartiteCalibrationGraph(rows).diagnose_cycles()
    assert (zero.dof, zero.chi2_stat, zero.p_value) == (0, 0., 1.)
    rows[-1] = replace(rows[-1], slope_estimate=1e-12)
    conflict = BipartiteCalibrationGraph(rows).diagnose_cycles()
    assert (conflict.dof, conflict.chi2_stat, conflict.p_value) == (0, math.inf, 0.)


def test_singular_cycles_count_only_stochastic_contrasts_and_reject_exact_conflicts():
    rows = [_reading(i, j, 1., 0.) for i, j in product("AB", "123")]
    rows[-1] = replace(rows[-1], slope_estimate=3.8, trial_variance=1.)
    result = BipartiteCalibrationGraph(rows).diagnose_cycles()
    assert result.dof == 1 and result.chi2_stat == pytest.approx(7.84)
    assert result.p_value == pytest.approx(chi2.sf(7.84, 1))
    assert result.p_value < .01 and not result.additivity_consistent

    # With common noise all cycles are exact, even if each row is noisy.
    covariance = np.full((6, 6), .1)
    rejected = BipartiteCalibrationGraph(rows, covariance=covariance).diagnose_cycles()
    assert rejected.dof == 0 and rejected.chi2_stat == math.inf
    assert rejected.p_value == 0. and not rejected.additivity_consistent
    rows[-1] = replace(rows[-1], slope_estimate=1.)
    accepted = BipartiteCalibrationGraph(rows, covariance=covariance).diagnose_cycles()
    assert accepted.dof == 0 and accepted.p_value == 1. and accepted.additivity_consistent


@pytest.mark.parametrize("variance", [0., .01, 1/18])
def test_shared_gain_requires_compatible_reference_levels(variance):
    rows = [_reading("A", "1", 1., variance), _reading("A", "2", 2., variance)]
    result = BipartiteCalibrationGraph(rows).posterior(
        "A", "3", model_family=SensorModelFamily.SHARED_GAIN,
    )
    assert result.source == "conflicting_shared_gain" and not result.identifiable
    assert result.mean == 0. and result.variance == math.inf
    expected = chi2.sf(1 / (2 * variance), 1) if variance else 0.
    assert result.cycle_p_value == pytest.approx(expected, rel=1e-12, abs=0.)
    assert result.negative_transfer_flagged


@pytest.mark.parametrize("noisy_slope", [-2., 1e12])
def test_noisy_family_cannot_mask_an_exact_shared_gain_conflict(noisy_slope):
    rows = [_reading("A", "1", -6., 0.), _reading("A", "2", 2., 0.),
            _reading("A", "3", noisy_slope, 1e24)]
    result = BipartiteCalibrationGraph(rows).posterior(
        "A", "1", model_family=SensorModelFamily.SHARED_GAIN,
    )
    assert result.source == "conflicting_shared_gain" and not result.identifiable
    assert result.cycle_z_score == math.inf and result.cycle_p_value == 0.


def test_posterior_identity_preserves_full_slope_precision():
    row = _reading("A", "1", 1., .01)
    revised = replace(row, slope_estimate=1.0000000000004)
    first, second = (BipartiteCalibrationGraph([r]).posterior(*r.cell) for r in (row, revised))
    assert first.mean != second.mean and first.posterior_id != second.posterior_id


def test_fixed_numerator_loss_is_exact_on_signed_rays_and_floor_atoms():
    for nodes in (1, 9, 64):
        actual = posterior_predictive_regret_from_slope(
            1., .01, signal=1.018, thresholds=(1.,), utilities=(1., 0.),
            gain_floor=.05, noise_variance=0., nodes=nodes,
        )
        assert abs(actual.regret - (ndtr(.18) - ndtr(-10.))) < 1e-12
    # Negative denominators above -1 cost 1. The positive floor maps to
    # exactly 2, with loss 1/2 under right-hand tie breaking.
    signed = posterior_predictive_regret_from_slope(
        0., 1., signal=1., thresholds=(-1., 0., 2.), utilities=(0., 1., 0., .5),
        gain_floor=.5,
    )
    expected = ndtr(0.) - ndtr(-1.) + .5 * (ndtr(.5) - ndtr(0.)) + ndtr(-.5)
    assert signed.regret == pytest.approx(expected, abs=1e-14)


def _edge(registry):
    for source in _sources():
        registry.register(source)
    return _match(registry).edge_id


def _validate(registry, key, *, variance=0., response=-2., **kwargs):
    return registry.validate(key, CrossedEstimate(.7, variance, 1.), [.7],
                             observed=_response(response), max_bias_squared=0., **kwargs)


def test_shared_gain_conflict_revokes_bound_decoder_and_transport_without_explicit_id():
    engine = Hegel2DHybridEngine()
    graph, registry = engine.calibration_graph, engine.registry
    source, other = _sources()
    key = _edge(registry)
    instrument = source.decoder.instrument_id
    family = SensorModelFamily.SHARED_GAIN
    assert graph.add_observation(_reading(instrument, "1", -2., 0.))
    old = engine.bind_calibration(source.key(), "1", model_family=family)
    assert old.mean == -2. and old.source == "direct_pool"
    prediction = graph.prediction_node(instrument, "1")
    _validate(registry, key)
    registry.certify(key, action_margin=1.)
    args = (key, {"total": 4}, {"x": .5, "zero": 2})
    assert registry.score(*args)["left"] == 1.5

    assert graph.add_observation(_reading(instrument, "2", 2., 0.))
    conflict = graph.posterior(instrument, "1", model_family=family)
    assert conflict.source == "conflicting_shared_gain" and not conflict.identifiable
    for node in (prediction, old.posterior_id, source.decoder.digest(), key):
        assert not engine.blanket.is_eligible(node, {node: True})
    assert not registry.is_eligible(source.key()) and registry.is_eligible(other.key())
    with pytest.raises(ValueError):
        registry.score(*args)


def test_invalidating_implicit_posterior_retires_bound_decoder_and_edge():
    engine = Hegel2DHybridEngine()
    registry = engine.registry
    source, other = _sources()
    key = _edge(registry)
    assert engine.calibration_graph.add_observation(_reading(source.decoder.instrument_id, "1", -2., 0.))
    old = engine.bind_calibration(source.key(), "1", model_family=SensorModelFamily.SHARED_GAIN)
    _validate(registry, key)
    registry.certify(key, action_margin=1.)
    args = (key, {"total": 4}, {"x": .5, "zero": 2})
    assert registry.score(*args)["left"] == 1.5

    registry.invalidate_posterior(old.posterior_id)
    assert not registry.is_eligible(source.key()) and registry.is_eligible(other.key())
    for node in (old.posterior_id, source.decoder.digest(), key):
        assert not engine.blanket.is_eligible(node, {node: True})
    assert registry.edges[0].status == AssetRetentionStatus.QUARANTINED
    assert registry.edges[0].permission == TransportPermission.CANDIDATE
    with pytest.raises(ValueError):
        registry.score(*args)


def test_zero_weight_cycle_evidence_revokes_the_prediction_and_its_certificate():
    cells = ("A1", "A2", "B1", "B2", "B3", "C3", "C4", "D3", "D4")
    rows = {c: _reading(*c, {"A1": .0005, "A2": -.005}.get(c, 0.), 1e-6) for c in cells}
    blanket = M13DependencyBlanket()
    graph = BipartiteCalibrationGraph(rows.values(), blanket=blanket)
    old = graph.posterior("A", "1")
    assert old.source == "gls_crossed" and old.mean == pytest.approx(-.000875)
    assert old.cycle_p_value == pytest.approx(.022794, abs=1e-6)
    prediction = graph.prediction_node("A", "1")
    registry = CrossedTransportRegistry(blanket)
    key = _edge(registry)
    _validate(registry, key, posterior_id=old.posterior_id)
    registry.certify(key, action_margin=1., expected_posterior_id=old.posterior_id)
    args = (key, {"total": 4}, {"x": .5, "zero": 2})
    assert registry.score(*args)["left"] == 1.5

    blanket.quarantine(rows["C3"].node, {})
    for node in (prediction, old.posterior_id):
        assert not blanket.is_eligible(node, {node: True})
    with pytest.raises(ValueError, match="Stale posterior certificate"):
        registry.score(*args)
    revised = graph.posterior("A", "1")
    assert revised.source == "local_only" and revised.mean == .0005
    assert revised.cycle_p_value == pytest.approx(.005960, abs=1e-6)


def test_return_to_a_previous_pool_requires_a_fresh_revision_and_respects_direct_cuts():
    blanket = M13DependencyBlanket()
    first, added = (_reading("A", j, 1., .01) for j in "12")
    graph = BipartiteCalibrationGraph([first], blanket=blanket)
    old = graph.posterior(*first.cell).posterior_id
    assert graph.add_observation(added)
    blanket.quarantine(added.node, {})
    fresh = graph.posterior(*first.cell).posterior_id
    assert not blanket.is_eligible(old, {old: True})
    assert fresh != old and blanket.is_eligible(fresh, {fresh: True})
    blanket.quarantine(fresh, {})
    assert graph.posterior(*first.cell).posterior_id == fresh
    assert not blanket.is_eligible(fresh, {fresh: True})


def test_first_correlated_repeat_retires_the_previous_tree_estimate():
    blanket = M13DependencyBlanket()
    rows = [_reading("A", j, 0., 1.) for j in "12"]
    graph = BipartiteCalibrationGraph(rows, covariance=[[1., .9], [.9, 1.]], blanket=blanket)
    old = graph.posterior("A", "2")
    prediction = graph.prediction_node("A", "2")
    assert old.mean == 0.
    assert graph.add_observation(_reading("A", "1", 2., 1., "repeat"))
    for node in (prediction, old.posterior_id):
        assert not blanket.is_eligible(node, {node: True})
    revised = graph.posterior("A", "2")
    assert revised.mean == pytest.approx(.9) and revised.variance == pytest.approx(.595)


@pytest.mark.parametrize("off_component", [False, True])
def test_exact_correlated_repeat_remains_a_dependency_after_conditioning(off_component):
    engine = Hegel2DHybridEngine()
    source, _ = _sources()
    key = _edge(engine.registry)
    instrument = source.decoder.instrument_id
    first = _reading(instrument, "1", .5, 1.)
    second = _reading("B" if off_component else instrument, "2", 0., 1.)
    graph = engine.calibration_graph = BipartiteCalibrationGraph(
        [first, second], covariance=np.ones((2, 2)), blanket=engine.blanket,
    )
    assert graph.add_observation(_reading(*second.cell, -2.5, 0., "repeat"))
    old = engine.bind_calibration(source.key(), "1")
    assert old.mean == pytest.approx(-2.) and old.variance == pytest.approx(0.)
    prediction = graph.prediction_node(*first.cell)
    _validate(engine.registry, key)
    engine.registry.certify(key, action_margin=1.)
    args = (key, {"total": 4}, {"x": .5, "zero": 2})
    assert engine.registry.score(*args)["left"] == 1.5
    assert (prediction, old.posterior_id) in graph._posterior_dependents[second.cell]
    assert prediction in engine.blanket.live_dependents(second.node)

    if off_component:
        graph.quarantine_cell(second.cell)
    else:
        engine.blanket.quarantine(second.node, {})
    revised = graph.posterior(*first.cell)
    assert revised.mean == pytest.approx(.5) and revised.variance == pytest.approx(1.)
    for node in (prediction, old.posterior_id):
        assert not engine.blanket.is_eligible(node, {node: True})
    with pytest.raises(ValueError):
        engine.registry.score(*args)


def test_standalone_cell_quarantine_revokes_all_indexed_estimates():
    rows = [_reading("A", "1", .5, 1.), _reading("A", "2", 0., 1.)]
    graph = BipartiteCalibrationGraph(rows, covariance=np.ones((2, 2)))
    assert graph.add_observation(_reading("A", "2", -2.5, 0., "repeat"))
    issued = [graph.posterior(*row.cell) for row in rows]
    predictions = [graph.prediction_node(*row.cell) for row in rows]
    graph.quarantine_cell(("A", "2"))
    for node in predictions + [p.posterior_id for p in issued]:
        assert not graph.blanket.is_eligible(node, {node: True})
    assert graph.posterior("A", "1").mean == pytest.approx(.5)


def test_posterior_revisions_invalidate_certificates_even_at_a_fixed_epoch():
    blanket = M13DependencyBlanket()
    rows = [_reading("A", "1", 1., .02), _reading("A", "2", 1., .02),
            _reading("B", "1", 1., .02)]
    graph = BipartiteCalibrationGraph(rows, blanket=blanket)
    cell = ("B", "2")
    old = graph.posterior(*cell).posterior_id
    node = graph.prediction_node(*cell)
    assert old.startswith("posterior/") and len(old) == len("posterior/") + 64
    assert old == BipartiteCalibrationGraph(reversed(rows)).posterior(*cell).posterior_id
    assert old != BipartiteCalibrationGraph(rows, covariance=np.eye(3)).posterior(*cell).posterior_id
    registry = CrossedTransportRegistry(blanket)
    key = _edge(registry)
    _validate(registry, key, posterior_id=old)
    with pytest.raises(ValueError, match="Stale posterior certificate"):
        registry.certify(key, action_margin=1., expected_posterior_id="unrelated")
    registry.certify(key, action_margin=1., expected_posterior_id=old)
    args = (key, {"total": 4}, {"x": .5, "zero": 2})
    assert registry.score(*args, current_posterior_id=old)["left"] == 1.5
    with pytest.raises(ValueError, match="Stale posterior certificate"):
        registry.score(*args, current_posterior_id="another")

    assert graph.add_observation(_reading("A", "2", 1., .02, "repeat"))
    new = graph.posterior(*cell).posterior_id
    assert new != old and graph.prediction_node(*cell) != node
    for current in (old, new, None):
        with pytest.raises(ValueError, match="Stale posterior certificate"):
            registry.score(*args, current_posterior_id=current)
    _validate(registry, key, posterior_id=new)
    registry.certify(key, action_margin=1.)
    assert registry.score(*args, expected_posterior_id=new)["left"] == 1.5
    registry.invalidate_posterior(new)
    assert registry.edges[0].status == AssetRetentionStatus.QUARANTINED
    with pytest.raises(ValueError, match="Stale posterior certificate"):
        registry.score(*args)


def test_certification_uses_the_correlated_difference_standard_error():
    registry = CrossedTransportRegistry()
    key = _edge(registry)
    for k, covariance in enumerate((0., .000099), start=1):
        _validate(registry, key, variance=.0001, target_variance=.0001, covariance=covariance)
        se = math.sqrt(.0002 - 2 * covariance)
        expected = -NormalDist().inv_cdf(.025 / (k * (k + 1))) * se
        assert registry._calibration_bounds[key] == pytest.approx(expected)
        if k == 1:
            with pytest.raises(ValueError, match="uncertainty bound"):
                registry.certify(key, action_margin=1.)
    edge = registry.certify(key, action_margin=1., expected_posterior_id="revision")
    assert edge.permission == TransportPermission.CERTIFIED
    with pytest.raises(ValueError, match="Stale posterior certificate"):
        registry.score(key, {}, {}, current_posterior_id="revision-2")


def test_new_pool_members_retire_old_posteriors_and_revise_diagnostic_evidence():
    blanket = M13DependencyBlanket()
    shared = BipartiteCalibrationGraph([_reading("A", "1", 1., 0.)], blanket=blanket)
    family = SensorModelFamily.SHARED_GAIN
    old = shared.posterior("A", "3", model_family=family).posterior_id
    shared.add_observation(_reading("A", "2", 2., 0.))
    assert not blanket.is_eligible(old, {old: True})
    assert not shared.posterior("A", "3", model_family=family).identifiable
    with pytest.raises(KeyError):
        shared.prediction_node("A", "3")

    rows = [_reading(i, j, 1., .01) for i, j in product("AB", "12")]
    rows[-1] = replace(rows[-1], slope_estimate=4.)
    graph = BipartiteCalibrationGraph(rows, blanket=M13DependencyBlanket())
    fallback = graph.posterior("B", "2")
    assert fallback.source == "local_only"
    repeat = _reading("A", "1", 1., .01, "repeat")
    graph.add_observation(repeat)
    revised = graph.posterior("B", "2")
    assert revised.cycle_z_score != fallback.cycle_z_score
    assert revised.posterior_id != fallback.posterior_id
    rebuilt = BipartiteCalibrationGraph([repeat, *rows]).posterior("B", "2")
    assert rebuilt.posterior_id == revised.posterior_id


@pytest.mark.parametrize("raises", [True, False])
def test_aborted_proposal_keeps_refutations_validations_revocations_and_work(raises):
    engine = Hegel2DHybridEngine(vertical_enabled=True, explore_budget=.1)
    registry, graph, blanket = engine.registry, engine.calibration_graph, engine.blanket
    key = _edge(registry)
    _validate(registry, key)
    registry.certify(key, action_margin=1.)
    original = registry.edges
    assert not engine.apply_proposal_transaction(
        lambda h: _match(h.registry, target_domain="provisional"), lambda h: False,
    )
    assert registry.edges == original

    def propose(h):
        h.blanket.add_dependency("speculative", "unrelated")
        h.calibration_graph.add_observation(_reading("A", "1", 1., .1))
        h.calibration_graph.posterior("A", "1")

    def validate(h):
        h.measure(_receipt(1), lambda: {"x": .1})
        h.blanket.quarantine("cut", {})
        _validate(h.registry, key, response=2.)
        if raises:
            raise RuntimeError("abort")
        return False

    if raises:
        with pytest.raises(RuntimeError, match="abort"):
            engine.apply_proposal_transaction(propose, validate)
    else:
        assert not engine.apply_proposal_transaction(propose, validate)
    assert engine.registry is registry and engine.blanket is blanket
    assert registry._validations == 2 and registry._rejected_pairs
    assert registry.edges[0].status == AssetRetentionStatus.QUARANTINED
    assert registry._calibration_bounds[key] == 0. and _match(registry) is None
    assert not blanket.is_eligible("cut", {"cut": True})
    assert not blanket.live_dependents("speculative")
    assert graph.verification_ops > 0 and graph.matrix_rebuilds > 0 and not graph.observations
    assert engine.credit.explore_spent == .03 and len(engine.trials.receipts) == 1


@pytest.mark.parametrize("certify", [False, True])
def test_aborted_validation_cannot_promote_a_provisional_edge(certify):
    engine = Hegel2DHybridEngine()
    registry, graph = engine.registry, engine.calibration_graph
    source, _ = _sources()
    key = _edge(registry)
    instrument = source.decoder.instrument_id
    family = SensorModelFamily.SHARED_GAIN
    assert graph.add_observation(_reading(instrument, "1", -2., 0.))
    args = (key, {"total": 4}, {"x": .5, "zero": 2})

    def validate(h):
        old = h.bind_calibration(source.key(), "1", model_family=family)
        _validate(h.registry, key, posterior_id=old.posterior_id)
        if certify:
            h.registry.certify(key, action_margin=1.)
            assert h.registry.score(*args)["left"] == 1.5
        return False

    assert not engine.apply_proposal_transaction(lambda h: None, validate)
    assert registry._validations == 1 and key not in registry._posterior_ids
    assert registry.edges[0].status == AssetRetentionStatus.PROVISIONAL
    assert registry.edges[0].permission == TransportPermission.CANDIDATE
    with pytest.raises(ValueError):
        registry.score(*args)
    assert graph.add_observation(_reading(instrument, "2", 2., 0.))
    assert graph.posterior(instrument, "1", model_family=family).source == "conflicting_shared_gain"
    with pytest.raises(ValueError):
        registry.score(*args)


@pytest.mark.parametrize("replace_decoder", [False, True])
def test_rollback_keeps_adverse_revalidation_even_after_decoder_replacement(replace_decoder):
    engine = Hegel2DHybridEngine()
    registry = engine.registry
    source, _ = _sources()
    key = _edge(registry)
    _validate(registry, key)
    original = registry.certify(key, action_margin=1.)
    assert registry._calibration_bounds[key] == 0. and original.error_budget["eps_calibration"] == .01
    args = (key, {"total": 4}, {"x": .5, "zero": 2})
    assert registry.score(*args)["left"] == 1.5

    def validate(h):
        _validate(h.registry, key, variance=.01)
        assert h.registry._calibration_bounds[key] == pytest.approx(.2638257273)
        if replace_decoder:
            h.registry.register(replace(source, decoder=replace(source.decoder, version=2)))
            assert h.registry.edges[0].status == AssetRetentionStatus.DORMANT
        return False

    assert not engine.apply_proposal_transaction(lambda h: None, validate)
    assert registry._validations == 2 and registry.is_eligible(source.key())
    assert registry._calibration_bounds[key] == pytest.approx(.2638257273)
    assert registry.edges[0].permission != TransportPermission.CERTIFIED
    with pytest.raises(ValueError):
        registry.score(*args)
    with pytest.raises(ValueError):
        registry.certify(key, action_margin=1.)


@pytest.mark.parametrize("commit_inner", [False, True])
def test_outer_rollback_preserves_worst_bound_across_nested_revalidation(commit_inner):
    engine = Hegel2DHybridEngine()
    registry = engine.registry
    key = _edge(registry)
    _validate(registry, key)
    registry.certify(key, action_margin=1.)

    def outer(h):
        assert h.apply_proposal_transaction(
            lambda inner: _validate(inner.registry, key, variance=.01),
            lambda _: commit_inner,
        ) is commit_inner
        _validate(h.registry, key)
        h.registry.certify(key, action_margin=1.)

    assert not engine.apply_proposal_transaction(outer, lambda _: False)
    assert engine.registry is registry and registry._validations == 3
    assert registry._calibration_bounds[key] == pytest.approx(.2638257273)
    assert registry.edges[0].permission != TransportPermission.CERTIFIED


def test_aborted_proposal_keeps_a_new_validation_bound_and_its_posterior():
    engine = Hegel2DHybridEngine()
    registry = engine.registry
    key = _edge(registry)

    def validate(h):
        _validate(h.registry, key, variance=.01, posterior_id="p")
        return False

    assert not engine.apply_proposal_transaction(lambda h: None, validate)
    assert registry._validations == 1 and registry._calibration_bounds[key] > .2
    with pytest.raises(ValueError, match="Stale posterior certificate"):
        registry.certify(key, action_margin=1., expected_posterior_id="q")
    with pytest.raises(ValueError, match="uncertainty bound"):
        registry.certify(key, action_margin=1.)


@pytest.mark.parametrize("decoder", [
    "(raw.x - raw.y) * 0",
    "(raw.x - raw.y) / cal.slope if abs(raw.x - raw.y) > 0.99 * abs(cal.slope) else 0",
    "(raw.x - raw.y) / cal.slope if raw.x != raw.y else 1",
])
def test_invalid_decoder_rejected_before_channel_reads_or_transition_admission(monkeypatch, decoder):
    original = llm.mock_proposal
    monkeypatch.setattr(llm, "mock_proposal", lambda prompt: original(prompt) | {"decoder": decoder})
    for name in STREAMS:
        agent, stream = Agent("G_11"), Stream(name)
        pair = stream.initial
        result = agent.run_round(pair, stream.world(pair), llm.Bridge(mock=True, limit=1), "broken")
        assert result["status"] == "invalid_decoder" and result["N_read"] == 2
        assert result["episodes"][0]["reference_check"] == "initial"
        assert all(ep["verdict"] == EvidenceVerdict.REJECTED.value for ep in result["episodes"])
        assert not agent.clean_transitions(pair) and not agent.archive[-1].transitions
        assert not result["utility_valid"] and not agent.graph.verified_evidence


@pytest.mark.parametrize("name, references, comparison, reads", [
    ("h2d_dev_05", [0, 1], ">", 2),
    ("h2d_dev_05", [0, 1], ">=", 2),
    ("h2d_dev_07", [.1, .9], ">", 2),
    ("h2d_dev_07", [.1, .9], ">=", 2),
    # The synthetic differences miss exact equality on this stream.
    ("h2d_dev_07", [.1, .9], "!=", 4),
])
def test_half_slope_threshold_decoder_cannot_admit_verified_transitions(
        monkeypatch, name, references, comparison, reads):
    original = llm.mock_proposal
    decoder = f"(raw.x - raw.y) / cal.slope if abs(raw.x - raw.y) {comparison} .5 * abs(cal.slope) else 0"
    monkeypatch.setattr(llm, "mock_proposal", lambda prompt: original(prompt) | {
        "decoder": decoder, "references": references,
    })
    agent, stream = Agent("G_11"), Stream(name)
    pair = stream.initial
    result = agent.run_round(pair, stream.world(pair), llm.Bridge(mock=True, limit=1), "threshold")
    assert result["status"] == "invalid_decoder" and result["N_read"] == reads
    assert not result["utility_valid"] and not agent.graph.verified_evidence
    assert not agent.archive[-1].transitions and not agent.clean_transitions(pair)
    assert all(ep["verdict"] == EvidenceVerdict.REJECTED.value for ep in result["episodes"])


def test_decoder_must_preserve_balance_under_a_common_offset(monkeypatch):
    original = llm.mock_proposal
    monkeypatch.setattr(llm, "mock_proposal", lambda prompt: original(prompt) | {
        "decoder": "(raw.x - raw.y) / cal.slope if abs(raw.x + raw.y - cal.slope) < 0.1 else 0",
    })
    program = Agent("G_11").choose(Stream(STREAMS[0]).initial, llm.Bridge(mock=True, limit=1),
                                   {"id": "offset"}, delete_edge=False)
    # The legacy fit uses zero offset, so this decoder passes every unshifted pair.
    assert not program.calibrated(_response(2.), 1).decodes_references({})


def test_linear_decoder_passes_without_extra_physical_reads():
    for name in STREAMS:
        agent, stream = Agent("G_11"), Stream(name)
        pair = stream.initial
        result = agent.run_round(pair, stream.world(pair), llm.Bridge(mock=True, limit=1), "linear")
        assert result["status"] == "ok" and result["utility_valid"]
        assert result["N_read"] == len(agent.trials.receipts) == 10
        assert agent.clean_transitions(pair)


@pytest.mark.parametrize("tariff,total", [(.015, .045), (.030, .090), (.060, .180)])
def test_depth_two_uses_actual_tariff_and_epoch_at_every_budget_cutoff(tariff, total):
    weights = {"low": 1/12, "high": 5/12}
    for count in range(4):
        paid = []
        credit, trials = M13CreditLedger(), IndependentTrialLedger()

        def reference(level):
            paid.append(level)
            return level

        run = run_depth2_nonlinear_investigation(
            reference, .2, weights, read_cost=tariff, max_cost=count * Fraction(str(tariff)),
            measurement_epoch=7, calibration_generation=12, credit=credit, trials=trials,
        )
        assert paid == [0., 1., .25][:count] and run.reads == count
        assert run.result.cost == credit.explore_spent == pytest.approx(count * tariff)
        assert all((r.instrument_version, r.calibration_version, r.probe_cost) == (7, 12, tariff)
                   for r in trials.receipts)
        if count < 3:
            assert run.result.status == InvestigationStatus.BUDGET_EXHAUSTED
        else:
            assert run.result.cost == total and run.child.cost == tariff
            assert run.result.status == InvestigationStatus.UNRESOLVED
            assert [r.public_view["depth"] for r in trials.receipts] == [1, 1, 2]

    root = InvestigationObligation("root", None, 1, "gain", ("a", "b"), ("decide",),
                                   ("reference",), (), 4, total, 4)
    executor = InvestigationExecutor(root, read_cost=Fraction(str(tariff)),
                                     measurement_epoch=7, calibration_generation=12)
    for level in (0., 1., .25):
        assert executor.read("reference", float, level) == level
    result = executor.read("reference", lambda: pytest.fail("Over-budget physical read"))
    assert isinstance(result, InvestigationResult) and result.cost == total
    assert result.status == InvestigationStatus.BUDGET_EXHAUSTED


def test_correlated_shape_posterior_matches_dense_marginal_and_conditionals():
    weights = {"low": 1/12, "high": 5/12}
    prior, variance, sigma = .3, 1.7, .2
    result = infer_noisy_shape_posterior(
        3., 4., 3.25, sigma, weights, prior_gain_mean=prior, prior_gain_var=variance,
        action_fn=lambda shape, gain: (shape, gain > 0), read_cost=.6,
    )
    assert result.status == InvestigationStatus.UNRESOLVED and result.action is None
    assert result.further_read_net_value_upper_bound < 0
    z = np.array([1., .25])
    cov = sigma**2 * np.array([[2., 1.], [1., 2.]])
    mass = {}
    for shape, w in weights.items():
        b = np.array([1., w])
        marginal = cov + variance * np.outer(b, b)
        mass[shape] = multivariate_normal.pdf(z, mean=b * prior, cov=marginal)
        gain = variance * np.linalg.solve(marginal, b)
        assert result.gain_means[shape] == pytest.approx(prior + gain @ (z - b * prior))
        assert result.gain_variances[shape] == pytest.approx(variance * (1 - gain @ b))
    for shape in weights:
        assert result.shape_probabilities[shape] == pytest.approx(mass[shape] / sum(mass.values()))
    safe = infer_noisy_shape_posterior(0., 1., .25, sigma, weights, action_fn=lambda _: "same")
    assert safe.status == InvestigationStatus.RESOLVED and safe.action == "same"
    exact = infer_noisy_shape_posterior(0., 1., 1/12, 0., weights)
    assert exact.shape_probabilities == {"low": 1., "high": 0.} and exact.action == "low"


def test_exact_and_adaptive_threshold_splits_match_normal_interval_masses():
    mean, sd = .17, .64
    cuts, payoffs = (-.37, -.05, 0., .05, .42), (1., -2., .3, .7, -.1, 3.)
    normal = NormalDist(mean, sd)
    cdf = (0., *map(normal.cdf, cuts), 1.)
    reference = sum(p * (hi - lo) for p, lo, hi in zip(payoffs, cdf, cdf[1:]))
    exact = threshold_split_expected_value(mean, sd**2, thresholds=cuts, interval_payoffs=payoffs)
    adaptive = expected_payoff_over_gaussian_gain(
        mean, sd**2, lambda g: payoffs[sum(g >= t for t in cuts)],
        split_points=(.42, -.37, .42, math.inf, -math.inf),
    )
    assert abs(exact - reference) < 1e-12
    assert abs(adaptive - reference) < 1e-9
    # Retain both tails beyond six sigma, including positive-tail CDF cancellation.
    tail = threshold_split_expected_value(0., 1., thresholds=(9.,), interval_payoffs=(0., 1.))
    assert tail == pytest.approx(ndtr(-9.), abs=0., rel=1e-12)
    tails = expected_payoff_over_gaussian_gain(0., 1., lambda g: abs(g) > 6.)
    assert tails == pytest.approx(2 * ndtr(-6.), abs=1e-15)
    assert threshold_split_expected_value(.2, 0., thresholds=(.2,), interval_payoffs=(2., 3.)) == 3.
    assert expected_payoff_over_gaussian_gain(.2, 0., lambda g: g**2) == .2**2


def test_gaussian_gain_integrates_a_smooth_payoff_with_a_stopping_kink():
    mean, sd, stop = -.21, .73, .32
    z = (mean - stop) / sd
    positive_part = (mean - stop) * ndtr(z) + sd * NormalDist().pdf(z)
    expected = positive_part + math.cos(9 * mean) * math.exp(-.5 * (9 * sd)**2)

    def payoff(g):
        return max(0., g - stop) + math.cos(9 * g)

    result = expected_payoff_over_gaussian_gain(mean, sd**2, payoff, split_points=(stop,), tol=1e-11)
    assert abs(result - expected) < 1e-9


def test_gaussian_gain_rejects_invalid_intervals_and_integration_inputs():
    for cuts, payoffs in [((1., 0.), (0., 1., 2.)), ((0.,), (1.,)), ((), (math.nan,))]:
        with pytest.raises(ValueError):
            threshold_split_expected_value(0., 1., thresholds=cuts, interval_payoffs=payoffs)
    for options in (dict(tol=0.), dict(max_depth=-1)):
        with pytest.raises(ValueError):
            expected_payoff_over_gaussian_gain(0., 1., abs, **options)
    with pytest.raises(ValueError):
        expected_payoff_over_gaussian_gain(0., -1., abs)
    with pytest.raises(ValueError):
        expected_payoff_over_gaussian_gain(0., 1., lambda _: math.nan)


def test_threshold_split_restores_the_first_crossed_decoder_ranking():
    import run_m13_m2a_sweeps as sweep

    spec = sweep.Stream(1, 12, .12, .10)
    controller = sweep.Controller(spec, "G_11", "generous")
    assert controller.cells[:2] == (("inst_2", "Fam_C"), ("inst_0", "Fam_C"))
    mu, P = sweep.slope_state(controller.graph)
    future = sweep.Counter()
    for i, cell in enumerate(controller.cells[1:], 1):
        future[cell] += (1 - spec.p_fault / 2)**i
    trial = sweep.DecoderRollout(mu, P, future, spec.sigma, spec.tariff)

    def offer(cell):
        return sweep.calibration_offer(cell, spec.sigma, 1., spec.tariff)

    local, other = map(offer, controller.cells[:2])
    later = trial.shortlist(list(map(offer, spec.observed)), other.b, local=other)
    variance = sweep.PRIOR_VARIANCE - trial.variance_reduction(local.b, local)
    immediate = sweep.benefit(controller.cells[0], spec.sigma, variance, spec.tariff)

    def scores():
        return trial.envoi(local, later, current_reward_delta=immediate), trial.envoi(other, later)

    hermite = scores()
    assert hermite[0] < hermite[1]
    active = trial.rewards > 0
    z_star = ndtri(trial.losses[active] / (trial.rewards[active] + trial.losses[active]))

    def integrated(mean, covariance, edge, value):
        projected, var = trial._innovation(covariance, edge)
        post = trial._condition(covariance, edge, projected, var)
        shift = projected / math.sqrt(var)
        # Standardized innovations where a signed decoder ties abstention.
        bound = np.sqrt(post.diagonal()[active]) * z_star
        moving = shift[active] != 0
        offsets = np.outer([-1., 1.], bound) - mean[active]
        cuts = (offsets[:, moving] / shift[active][moving]).ravel()
        if value != trial.v0 and edge == other:
            # The second purchase ties waiting at these two innovations.
            cuts = np.r_[cuts, -2.703247337425185, 2.703247337425185]
        if value == trial.v0:
            # Express the inner decoder maximum as a scalar normal tail.
            scale = np.sqrt(2 * post.diagonal()[active])
            terms = np.column_stack((mean[active] / scale, shift[active] / scale,
                                     trial.rewards[active], trial.losses[active])).tolist()

            def payoff(z):
                return sum(max(0., r - .5 * (r + loss) * math.erfc(abs(a + z * b)))
                           for a, b, r, loss in terms)
        else:
            def payoff(z):
                return value(mean + z * shift, post)

        return expected_payoff_over_gaussian_gain(0., 1., payoff, split_points=cuts, tol=1e-9)

    trial._after = integrated
    trial.waiting.clear()
    refined = scores()
    assert refined[0] > refined[1]
    # Independent nested adaptive integration of the signed normal payoffs.
    assert refined == pytest.approx((.017391264331448, -.001019724807577), abs=1e-7)


def test_planner_matches_exhaustive_contingent_decisions_on_a_small_state_space():
    # Each coordinate has the seven-point normal rule as its finite support.
    # Guess their product under quadratic loss. One observation alone has
    # no value, but the first reading can justify purchasing the second.
    points, mass = np.polynomial.hermite_e.hermegauss(7)
    mass /= math.sqrt(2 * math.pi)
    products = np.outer(points, points)
    actions = np.unique(products)

    def decide(values, probabilities):
        return max(-np.sum(probabilities * (values - a)**2) for a in actions)

    def reveal(values):
        return sum(p * decide(value, 1.) for p, value in zip(mass, values))

    first = CalibrationExperiment((1., 0.), 0., .07)
    second = CalibrationExperiment((0., 1.), 0., .4)
    choices = [(decide(row, mass), reveal(row) - second.cost) for row in products]
    assert {a > b for a, b in choices} == {True, False}
    ready = sum(p * max(pair) for p, pair in zip(mass, choices)) - first.cost
    waiting = max(decide(products, np.outer(mass, mass)),
                  sum(p * decide(col, mass) for p, col in zip(mass, products.T)) - second.cost)

    def moments(mu, P):
        # Both measurements are noiseless and axis aligned. The first two
        # moments of each independent coordinate suffice for all payoffs.
        mean = mu[0] * mu[1]
        second_moment = np.prod(mu**2 + np.diag(P))
        return 2 * actions * mean - actions**2 - second_moment, 0.

    planner = TwoStageBayesianExperimentPlanner([0., 0.], np.eye(2), [(1., moments)], n_quad=7)
    assert planner.envoi(first) == pytest.approx(-first.cost)
    assert planner.envoi(first, [second]) == pytest.approx(ready - waiting, abs=1e-12)
    assert ready > waiting
    assert planner.bayes_risk([0.], [[1.]], lambda x: [x[0], -x[0]]) == pytest.approx(
        math.sqrt(2 / math.pi), abs=1e-10,
    )


def test_planner_prescreen_and_rank_one_update_agree_with_dense_conditioning():
    mu, P = np.array([1., -1.]), np.array([[2., .4], [.4, 10.]])
    planner = TwoStageBayesianExperimentPlanner(mu, P)
    b, c = np.array([1., -1.]), np.array([0., 1.])
    edge = CalibrationExperiment(b, .3, .05)
    observed = 3.
    new_mu, new_P = planner.kalman_update(edge, observed)
    dense = np.linalg.inv(np.linalg.inv(P) + np.outer(b, b) / edge.variance)
    np.testing.assert_allclose(new_P, dense)
    np.testing.assert_allclose(new_mu, dense @ (np.linalg.solve(P, mu) + b * observed / edge.variance))
    assert planner.variance_reduction(c, edge) == pytest.approx(c @ (P - dense) @ c)
    candidates = [replace(edge, variance=v) for v in (1., 2., 3., 4., 5.)]
    local = CalibrationExperiment((1., 0.), 2., .1)
    assert planner.shortlist([local, *candidates], c, local=local) == (*candidates[:3], local, None)
    np.testing.assert_array_equal(planner.P, P)


def test_planner_delayed_amortization_and_timing_substitution():
    # Estimating a Gaussian under squared loss yields payoff -Var(theta).
    def payoff(mu, P):
        return [-P[0, 0]], 0.

    edge = CalibrationExperiment((1.,), 0., .06)
    for p in (.4, 6/13, .5, 1.):
        planner = TwoStageBayesianExperimentPlanner([0.], [[.065]], [(p, payoff)] * 2)
        net = planner.envoi(edge)
        assert net == pytest.approx(.13 * p - .06)
        assert (net > 0) == (p > 6/13)
        assert net - planner.envoi(edge, current_reward_delta=33/640 - .06) == pytest.approx(.0084375)
    assert planner.envoi(edge, [edge]) == pytest.approx(0.)
    assert planner.envoi(edge, [replace(edge, cost=.08)]) == pytest.approx(.02)


def test_planner_handles_diffuse_priors_exact_ties_and_rank_deficient_covariance():
    edge = CalibrationExperiment((1.,), 1., .06)
    planner = TwoStageBayesianExperimentPlanner([0.], [[1e16]])
    mu, P = planner.kalman_update(edge, .5)
    assert mu[0] == pytest.approx(.5) and P[0, 0] == pytest.approx(1.)
    task = lambda mu, P: ([1. - P[0, 0]], 1.)
    planner = TwoStageBayesianExperimentPlanner([0.], [[1.]], [(1., task)])
    perfect = replace(edge, variance=0.)
    assert planner.envoi(perfect, [perfect]) == 0.
    risk = planner.bayes_risk(np.zeros(5), np.ones((5, 5)), lambda t: [t[0], -t[0]])
    assert risk == pytest.approx(math.sqrt(2 / math.pi))


def test_mechanism_filter_distinguishes_changes_and_preserves_low_mass_hypotheses():
    names = MECHANISM_HYPOTHESES
    transitions = np.eye(4)
    transitions[0] = [.5, .4, .1, 0.]
    belief = MechanismUncertaintyFilter(dict(zip(names, [1., 0., 0., 0.])), transitions)
    updated = belief.update(dict(zip(names, [-math.inf, 0., 0., -math.inf])))
    assert list(updated.values()) == pytest.approx([0., .8, .2, 0.])
    assert belief.update(dict(zip(names, [0., -10., 0., 0.])))["decision_change"] > .999
    belief = MechanismUncertaintyFilter()
    belief.update(dict(zip(names, [0., -1000., -1000., -1000.])))
    recovered = belief.update(dict(zip(names, [-1000., 0., -1000., -1000.])))
    assert list(recovered.values()) == pytest.approx([.5, .5, 0., 0.])


def test_diagnostic_evsi_prices_attribution_and_conditional_gain_information():
    names = MECHANISM_HYPOTHESES
    belief = MechanismUncertaintyFilter(dict(zip(names, [0., .5, .5, 0.])))
    losses = dict(zip(names, [[0., 0.], [0., 1.], [1., 0.], [1., 1.]]))
    likelihood = dict(zip(names, [[.5, .5], [.9, .1], [.1, .9], [.5, .5]]))
    assert belief.decision_risk(losses) == pytest.approx(.5)
    assert belief.diagnostic_evsi(likelihood, lambda _: losses, .03) == pytest.approx(.37)

    def conditional_loss(b):
        return {m: np.array(losses[m]) + b.states[m][1][0, 0] for m in names}

    value = belief.diagnostic_evsi(likelihood, conditional_loss, .03,
                                   state_update=lambda m, state, i: (state[0], state[1] / 2))
    assert value == pytest.approx(.87)
    assert belief.pi["measurement_change"] == .5
    assert all(P[0, 0] == 1. for mu, P in belief.states.values())


def _certificate(key, margin, *, dep="shared", regret=1., cost=1., probability=1.):
    return DecisionMarginCertificate(
        key, "act", margin, (dep,), .1, {dep: 2.}, .5, regret, cost,
        {dep: "old"}, change_prob=probability,
    )


def test_boolean_revalidation_cannot_reuse_the_margin_before_a_skipped_check():
    index = IncrementalRecertificationIndex()
    cert = DecisionMarginCertificate("gap", "positive", .025, ("x",), .001, {"x": 1.},
                                     0., 1., 1., {"x": "initial"})
    index.register(cert)
    x = -.020
    index.propagate_update("x", x, .001, "first", max_checks=0)
    assert index.drain_priority_queue(lambda _: .025 + x > 0) == ("gap",)
    assert index.certificates["gap"].status == "CERTIFIED"
    assert index.certificates["gap"].margin == 0.
    x -= .010
    index.propagate_update("x", -.010, .001, "second")
    assert .025 + x < 0
    assert index.certificates["gap"].status == "NEEDS_RECERTIFICATION"
    assert index.renewals_saved == 0 and index.pending_queue_len == 1


def test_incremental_renewal_is_local_and_reconstruction_is_prioritized_and_resumable():
    index = IncrementalRecertificationIndex()
    large = _certificate("large", 1.)
    other = _certificate("other", 1., dep="separate")
    index.register(large)
    index.register(other)
    index.propagate_update("shared", -.1, .15, "next")
    renewed = index.certificates["large"]
    assert renewed.margin == pytest.approx(1. - (.2 + .005))
    assert renewed.posterior_ids["shared"] == "next" and renewed.version > large.version
    assert large.posterior_ids["shared"] == "old"
    with pytest.raises(TypeError):
        renewed.sensitivity_by_dep["shared"] = 0.
    assert index.scalar_margin_checks == index.renewals_saved == 1
    assert index.pending_queue_len == index.full_recertifications == 0
    index.register(replace(_certificate("cheap", .21, cost=.1, probability=.01),
                           posterior_ids=renewed.posterior_ids))
    index.register(replace(_certificate("urgent", .25, regret=2.),
                           posterior_ids=renewed.posterior_ids))
    index.propagate_update("shared", .1, .15, "latest")
    assert index.scalar_margin_checks == 4 and index.renewals_saved == 2
    assert index.pending_queue_len == 2 and index.certificates["other"] is other
    assert index.certificates["urgent"].status == "NEEDS_RECERTIFICATION"
    assert index.drain_priority_queue(lambda _: True, budget_ops=0) == ()
    assert index.drain_priority_queue(lambda c: replace(c, margin=2., status="CERTIFIED"),
                                      budget_ops=1) == ("urgent",)
    assert index.pending_queue_len == 1 and index.full_recertifications == 1
    assert index.certificates["urgent"].margin == 2.
    assert index.drain_priority_queue(lambda _: False, budget_ops=1) == ("cheap",)
    assert index.certificates["cheap"].status == "REVOKED" and index.pending_queue_len == 0


def test_zero_check_budget_revokes_logically_and_coalesces_overlapping_updates():
    index = IncrementalRecertificationIndex()
    both = replace(_certificate("both", 2.), dependencies=("shared", "cell"),
                   sensitivity_by_dep={"shared": 1., "cell": 2.},
                   posterior_ids={"shared": "s1", "cell": "c1"})
    index.register(both)
    index.propagate_update("cell", .01, .1, "c2", max_checks=0)
    index.propagate_update("shared", .02, .1, "s2")
    pending = index.certificates["both"]
    assert pending.status == "NEEDS_RECERTIFICATION"
    assert pending.posterior_ids == {"cell": "c2", "shared": "s2"}
    assert index.scalar_margin_checks == 0 and index.pending_queue_len == 1
    with pytest.raises(ValueError, match="Stale or unknown posterior"):
        index.drain_priority_queue(lambda _: both, budget_ops=1)
    assert index.pending_queue_len == 1 and index.certificates["both"] is pending
    assert index.drain_priority_queue(lambda _: True, budget_ops=1) == ("both",)
    assert index.full_recertifications == 2 and index.pending_queue_len == 0


def test_rising_uncertainty_charges_both_actions_without_eroding_nominal_margin():
    index = IncrementalRecertificationIndex()
    for key, margin in (("unsafe", .275), ("tie", .30), ("safe", .31)):
        index.register(replace(_certificate(key, margin), guarantee="robust_bounded"))
    index.propagate_update("shared", 0., .15, "next")
    assert index.renewals_saved == 1 and index.pending_queue_len == 2
    assert index.certificates["unsafe"].status == "NEEDS_RECERTIFICATION"
    assert index.certificates["tie"].status == "NEEDS_RECERTIFICATION"
    assert index.certificates["safe"].status == "CERTIFIED"
    assert index.certificates["safe"].margin == .31
    assert index.certificates["unsafe"].margin == .275


def test_robust_guarantee_requires_positive_slack_on_registration_and_revalidation():
    cert = _certificate("tie", .2)
    assert cert.guarantee == "posterior_sign"
    with pytest.raises(ValueError, match="robust"):
        replace(cert, guarantee="robust_bounded")
    with pytest.raises(ValueError):
        replace(cert, guarantee="unchecked")
    index = IncrementalRecertificationIndex()
    index.register(replace(cert, guarantee="robust_bounded", status="NEEDS_RECERTIFICATION"))
    with pytest.raises(ValueError, match="robust"):
        index.drain_priority_queue(lambda _: True)
    assert index.drain_priority_queue(lambda c: replace(c, status="CERTIFIED", margin=.21)) == ("tie",)


def test_three_actions_require_positive_slack_against_every_rival():
    slopes = {"left": {"shared": -.5}, "right": {"shared": 2.}}
    cert = replace(_certificate("uniform", .4), guarantee="robust_bounded",
                   rival_margins={"left": .4, "right": .54}, rival_sensitivities=slopes,
                   rival_curvatures={"left": 1., "right": 2.})
    slopes["right"]["shared"] = 0.
    with pytest.raises(TypeError):
        cert.rival_sensitivities["left"]["shared"] = 1.
    index = IncrementalRecertificationIndex()
    index.register(cert)
    # The left rival has the larger nominal gap after drift but the smaller slack.
    index.register(replace(cert, cert_id="asymmetric",
                           rival_uncertainty_bounds={"left": .20, "right": .10}))
    index.propagate_update("shared", -.1, .15, "next")
    for c in index.certificates.values():
        assert c.rival_margins == pytest.approx({"left": .34, "right": .32})
        assert c.margin == pytest.approx(.32)
    assert index.certificates["uniform"].status == "CERTIFIED"
    assert index.certificates["asymmetric"].status == "NEEDS_RECERTIFICATION"
    index.propagate_update("shared", .2, .10, "third")
    crossed = index.certificates["uniform"]
    assert crossed.rival_margins["right"] == pytest.approx(-.16)
    assert crossed.margin == 0 and crossed.status == "NEEDS_RECERTIFICATION"

    for invalid in (dict(rival_curvatures={"left": 1.}),
                    dict(rival_uncertainty_bounds={"right": .1}),
                    dict(rival_sensitivities={"left": {}, "right": {"shared": 1.}}),
                    dict(rival_margins={})):
        with pytest.raises(ValueError):
            replace(cert, **invalid)


def test_revalidator_cannot_swap_dependencies_or_invent_posterior_provenance():
    index = IncrementalRecertificationIndex()
    cert = _certificate("decision", .6, dep="a")
    with pytest.raises(ValueError, match="Incomplete posterior provenance"):
        replace(cert, dependencies=("a", "b"), sensitivity_by_dep={"a": 1., "b": 1.})
    index.register(cert)
    index.propagate_update("a", .1, .1, "current", max_checks=0)
    pending = index.certificates["decision"]
    swapped = replace(cert, dependencies=("b",), sensitivity_by_dep={"b": 1.},
                      posterior_ids={"b": "unverified"})
    with pytest.raises(ValueError, match="Changed dependencies require fresh registration"):
        index.drain_priority_queue(lambda _: swapped)
    with pytest.raises(ValueError, match="Stale or unknown posterior"):
        index.drain_priority_queue(lambda _: cert)
    for ids in ({}, {"a": "old"}):
        with pytest.raises(ValueError, match="Stale or unknown posterior"):
            index.drain_priority_queue(lambda _: True, current_posterior_ids=ids)
    assert index.pending_queue_len == 1 and index.certificates["decision"] is pending
    assert index.drain_priority_queue(lambda _: True, current_posterior_ids={"a": "current"}) == (
        "decision",)


def test_fresh_registration_rejects_stale_posterior_before_indexing():
    index = IncrementalRecertificationIndex()
    index.propagate_update("x", 0., .1, "v1")
    cert = DecisionMarginCertificate("demo", "+", 1., ("x",), .1, {"x": 1.},
                                     0., 1., 1., {"x": "v0"})
    with pytest.raises(ValueError, match="Stale posterior on registration"):
        index.register(cert)
    assert not index.certificates and index.pending_queue_len == 0
    index.register(replace(cert, posterior_ids={"x": "v1"}))
    assert index.certificates["demo"].status == "CERTIFIED"


def test_index_remembers_updates_even_before_pending_registration():
    index = IncrementalRecertificationIndex()
    index.propagate_update("shared", .1, .1, "latest")
    cert = _certificate("delayed", 1.)
    with pytest.raises(ValueError, match="Stale posterior on registration"):
        index.register(replace(cert, status="NEEDS_RECERTIFICATION"))
    assert index.pending_queue_len == 0
    fresh = replace(cert, posterior_ids={"shared": "latest"})
    index.register(replace(fresh, status="NEEDS_RECERTIFICATION"))
    with pytest.raises(ValueError, match="Stale or unknown posterior"):
        index.drain_priority_queue(lambda _: cert)
    assert index.drain_priority_queue(lambda _: fresh) == ("delayed",)


def test_blocked_decisions_prioritize_restored_eligibility_per_unit_cost():
    index = IncrementalRecertificationIndex()
    high = _certificate("high", 5., cost=.5, probability=0.)
    low = _certificate("low", .21, cost=2., regret=100.)
    assert high.priority < low.priority
    index.register(replace(low, eligibility_gain=1.))
    index.register(replace(high, eligibility_gain=.4))
    index.propagate_update("shared", .01, .1, "next", max_checks=0)
    assert index.drain_priority_queue(lambda _: True, budget_ops=1) == ("high",)
    assert index.drain_priority_queue(lambda _: True) == ("low",)
    assert replace(low, eligibility_gain=0.).priority == 0.
    for gain in (-1., math.inf, math.nan):
        with pytest.raises(ValueError):
            replace(low, eligibility_gain=gain)
