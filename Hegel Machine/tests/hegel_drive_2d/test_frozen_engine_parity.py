"""Stage 2A integration tests against the frozen M11 and M13 implementations."""
from dataclasses import asdict, replace
from hashlib import sha256
from math import inf
from pathlib import Path

import pytest

from hegel_machine.cognition.m11_contracts import ConceptContract, WorldObservation
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m13_calibration_graph import DecisionMarginCertificate
from hegel_machine.cognition.m13_contracts import AssetRetentionStatus, EvidenceVerdict
from hegel_machine.cognition.m13_credit import (
    AssetKey, EconomicEntry, Payoff, StructuralBits, compute_four_world_attribution,
)
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine

from hegel_drive_2d.amortization import DrivingAmortizationTracker
from hegel_drive_2d.bridges import DrivingBridgeVerifier
from hegel_drive_2d.counterexample_store import CounterexampleStore, ScopeStatus
from hegel_drive_2d.theory_graph import DrivingAssumption, DrivingTheoryGraph


def test_frozen_core_manifest_and_horizontal_step_parity():
    # All 674 files at 60ccfe5b4, including data and vendored sources.
    root = Path(__file__).resolve().parents[2] / "src" / "hegel_machine"
    manifest = sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            manifest.update(path.relative_to(root).as_posix().encode() + b"\0")
            manifest.update(sha256(path.read_bytes()).digest())
    assert manifest.hexdigest() == "385cf22fcfe9de1f52f72c849d9abb7c540f122959db39a3d17c4af7e7c225e8"

    speeds = range(1, 13)
    observed = WorldObservation("stop", 0, "motion", ("speed2",), tuple((v**2,) for v in speeds),
                                tuple(v**2 / 12 for v in speeds), 1e-6)
    state = GlobalTheoryState()
    graph = DrivingTheoryGraph()
    baseline = DialecticalRevisionEngine().hegel_step(state, observed)
    wrapped = graph.hybrid.step(observed)
    assert asdict(replace(wrapped, elapsed_ms=0)) == asdict(replace(baseline, elapsed_ms=0))
    assert graph.theory.full_checkpoint_digest() == state.full_checkpoint_digest()
    prediction = graph.theory.predict_observation_detailed(observed)
    assert prediction.values == pytest.approx(observed.y_values)
    assert prediction.values.tobytes() == state.predict_observation_detailed(observed).values.tobytes()
    assert not graph.hybrid.credit.events and not graph.hybrid.trials.receipts


def _install(graph, name="braking", version=1):
    chain = DrivingAssumption(*(f"{name}{stage}@{version}"
                                for stage in ("Lidar", "Decoder", "Gap", "", "Decision")))
    law = ConceptContract(name, version, ("distance", "speed"), "margin",
                          "distance - speed * speed / 12", epistemic_status="active")
    margin = 15 - 12**2 / (2 * 6)
    certificate = DecisionMarginCertificate(
        chain.decision, "brake", margin, (chain.sensor,), .1, {chain.sensor: 1.},
        0., 12**2, .5, {chain.sensor: "cal1"}, guarantee="robust_bounded",
    )
    graph.register_assumption(chain, certificate, concept=law)
    return chain


@pytest.mark.parametrize("interrupt", [False, True])
def test_rejected_version_retains_metered_evidence_and_adverse_verdicts(
    interrupt, lane_sensor, released_bridge,
):
    graph = DrivingTheoryGraph(Hegel2DHybridEngine(explore_budget=.05))
    previous = _install(graph)
    assert graph.authorize(previous.decision, released_bridge)
    original = graph.theory.full_checkpoint_digest()
    before = graph.blanket
    decoder, read = lane_sensor
    store = CounterexampleStore(graph)
    request = replace(read(.4, 0), raw_telemetry={})
    asset = AssetKey("new_decoder", 2, "approach", 1)

    def propose(staged):
        candidate = _install(staged, version=2)
        assert not staged.is_eligible(previous.decision)
        assert staged.blanket is not before
        staged.hybrid.register_contract(decoder)
        staged.hybrid.credit.register_asset(asset, StructuralBits(2, 3, 4), built_at=1, build_cost=.01)
        paid = staged.hybrid.measure(request, lambda: {"cm": 100 * 12 * request.acquisition_time})
        estimate, _, valid = decoder.decode(paid.public_view, paid.raw_telemetry)
        assert valid and estimate == pytest.approx(4.8)
        assert staged.authorize(candidate.decision, released_bridge)
        store.record(paid, event_id="late", split_group="fit", parent_drive_id="approach",
                     state_origin="measured", failed_bridge="exec", proposed_action="brake",
                     observed_outcome="missed stop", assumption_id=previous.assumption)

    def validate(staged):
        late = DrivingBridgeVerifier.verify_exec(released_bridge.execution.windows, .4)
        passed = staged.authorize("brakingDecision@2", replace(released_bridge, execution=late))
        if interrupt:
            raise RuntimeError("interrupted verification")
        return passed

    if interrupt:
        with pytest.raises(RuntimeError, match="interrupted"):
            graph.revise_assumption(propose, validate)
    else:
        assert not graph.revise_assumption(propose, validate)
    assert graph.theory.full_checkpoint_digest() == original
    assert graph.blanket is before
    assert not graph.blanket.compute_impacted_set({"braking@2"})
    assert set(graph.recertification.certificates) == set(graph.assumptions) == {previous.decision}
    assert not graph.hybrid.contracts and asset not in graph.hybrid.credit.structure
    assert graph.hybrid.credit.payoff() == Payoff(0, request.probe_cost)
    assert store.trials.independent_trials == (store.witnesses[0].receipt,)
    assert store.witnesses[0].affected_certificate_ids == (previous.decision,)
    assert previous.assumption in graph.adverse_verdicts
    assert "exec:brakingDecision@2" in graph.adverse_verdicts
    assert not graph.authorize(previous.decision, released_bridge)


def test_selective_reverification_matches_full_and_checks_all_three_ancestors(released_bridge):
    graph = DrivingTheoryGraph()
    front, side = _install(graph), _install(graph, "crossing")
    for chain in (front, side):
        assert graph.authorize(chain.decision, released_bridge)
    changed = {front.sensor}
    expected = {*front.bridges, front.decision}
    assert graph.blanket.compute_impacted_set(changed) == expected
    late = DrivingBridgeVerifier.verify_exec(released_bridge.execution.windows, .4)
    checks = {**graph.verified, front.bridges[2]: late.passed}
    assert not graph.verify_parity(set(), checks.__getitem__)
    assert graph.verify_parity(changed, checks.__getitem__)
    visited = []

    def verify(node):
        visited.append(node)
        return checks[node]

    assert graph.reverify(changed, verify) == checks
    assert visited == sorted(expected)
    assert graph.blanket.is_eligible(front.decision, graph.verified)
    assert not graph.is_eligible(front.decision) and graph.is_eligible(side.decision)
    graph.reverify({side.sensor}, verify, budget=1)
    assert not graph.is_eligible(side.decision)
    assert graph.authorize(side.decision, released_bridge)
    graph.quarantine(front.predicate)
    assert graph.verify_parity(changed, checks.__getitem__) and graph.is_eligible(side.decision)


def test_margin_drift_and_unchecked_certificates_block_reuse(released_bridge):
    graph = DrivingTheoryGraph()
    chain = _install(graph)
    index = graph.recertification
    assert graph.authorize(chain.decision, released_bridge)
    index.propagate_update(chain.sensor, .2, .1, "cal2")
    assert index.renewals_saved == 1 and graph.is_eligible(chain.decision)
    assert index.certificates[chain.decision].margin == pytest.approx(2.8)
    index.propagate_update(chain.sensor, .1, .1, "cal3", max_checks=0)
    assert index.pending_queue_len == 1 and not graph.is_eligible(chain.decision)
    measured = 14.7 - 12**2 / 12
    renewed = index.drain_priority_queue(
        lambda cert: replace(cert, status="CERTIFIED", margin=measured), budget_ops=1,
    )
    assert renewed == (chain.decision,) and graph.is_eligible(chain.decision)
    index.propagate_update(chain.sensor, 2.6, .1, "cal4")
    assert not graph.is_eligible(chain.decision)


@pytest.mark.parametrize("revoke", [False, True])
def test_rejected_update_cannot_resurrect_an_unsafe_margin(released_bridge, revoke):
    graph = DrivingTheoryGraph()
    chain = _install(graph)
    assert graph.authorize(chain.decision, released_bridge)

    def propose(staged):
        # Measured range falls below the stopping distance.
        staged.recertification.propagate_update(chain.sensor, -4., .1, "cal2")
        if revoke:
            staged.recertification.drain_priority_queue(lambda cert: cert.margin > 2 * cert.uncertainty_bound)

    def validate(staged):
        return staged.is_eligible(chain.decision)

    assert not graph.revise_assumption(propose, validate)
    assert graph.recertification.pending_queue_len == 0
    assert not graph.authorize(chain.decision, released_bridge)
    graph.recertification.propagate_update(chain.sensor, -.1, .1, "cal3")
    assert graph.is_eligible(chain.decision) == (not revoke)


def test_trial_deduplication_explanation_repair_and_retraction(lane_sensor, released_bridge):
    graph = DrivingTheoryGraph()
    old = _install(graph)
    assert graph.authorize(old.decision, released_bridge)
    store = CounterexampleStore(graph)
    _, read = lane_sensor
    original = read(.4, 12 * .4)
    lineage = dict(event_id="late", split_group="fit", parent_drive_id="approach",
                   state_origin="measured", failed_bridge="exec", proposed_action="brake",
                   observed_outcome="missed stop")
    store.record(original, **lineage, assumption_id=old.assumption)
    store.record(replace(original, receipt_id="copy"), **lineage, verdict=EvidenceVerdict.UNRESOLVED)
    store.record(replace(original, receipt_id="replay", replay_ancestry=original.receipt_id,
                         measurement_id="another"), **lineage)
    assert len(store.trials.receipts) == 3 and store.trials.independent_trials == (original,)
    assert not graph.is_eligible(old.decision)
    key = original.receipt_id
    late = DrivingBridgeVerifier.verify_exec(released_bridge.execution.windows, .4)

    def proposal(staged):
        _install(staged, version=2)

    decision = "brakingDecision@2"
    rejected = store.repair(key, "late brake", "delay <= .4", proposal,
                            lambda g: g.authorize(decision, replace(released_bridge, execution=late)))
    assert rejected.scope.status == ScopeStatus.SUSPENDED and decision not in graph.assumptions
    accepted = store.repair(key, "actuator lag", "delay <= .1", proposal,
                            lambda g: g.authorize(decision, released_bridge))
    assert graph.is_eligible(decision) and accepted.scope.status == ScopeStatus.ACTIVE
    retracted = store.retract(key)
    assert retracted.scope.status == ScopeStatus.RETRACTED
    assert not graph.is_eligible(decision)
    assert store.history(key) == (rejected, accepted, retracted)
    assert store.witnesses[0].receipt == original


def test_matched_costs_deadlines_credit_attribution_and_economic_veto():
    graph = DrivingTheoryGraph()
    tracker = DrivingAmortizationTracker(graph.hybrid.credit)
    key = AssetKey("brake", 1, "approach", 1)
    tracker.register_asset(key, StructuralBits(5, 3, 2), built_at=0, build_cost=3)
    assert tracker.credit.structural_mdl_bits == 10
    tracker.credit.record(EconomicEntry("compile", "compiler", c_probe=3))
    for step, elapsed in enumerate((.1, .3), 1):
        slow = EconomicEntry(f"solve/{step}", str(step), utility=8, c_probe=4, step=step)
        fast = replace(slow, event_id=f"cached/{step}", c_probe=step)
        tracker.record_pair(key, slow, fast, elapsed=elapsed, budget=.1)
    assert tracker.delta_kappa == 2.5 and tracker.completion_rate == .5
    assert tracker.break_even(3, 4, 1.5) == 1.2
    assert tracker.break_even(3, 4, 4) == inf
    assert graph.hybrid.credit.payoff() == Payoff(16, 6)
    assert tracker.credit.lifecycle_value(key, 2) == 2
    forecast = [(1., tracker.delta_kappa)]
    assert tracker.retention(key, t=2, safe=True, valid=True,
                             forecast=forecast) == AssetRetentionStatus.ACTIVE
    assert tracker.retention(key, t=2, safe=False, valid=True,
                             forecast=forecast) == AssetRetentionStatus.QUARANTINED
    worlds = Payoff(8, 4), Payoff(9, 4), Payoff(8, 2), Payoff(11, 2)
    shares = tracker.attribution(*worlds)
    assert shares == compute_four_world_attribution(*worlds)
    assert shares["G"].interaction == 2
    assert shares["G"].phi_H + shares["G"].phi_V == worlds[-1].G - worlds[0].G
