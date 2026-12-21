"""Adversarial replay checks for CARLA controls, calibration and worker identity."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from hegel_contingency import continuation_bank as bank
from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer
from hegel_contingency.contracts import Command, Observation, Packet
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.receipts import CommandReceipt, TickReceipt
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.tree_revision import V2EvidenceStatus
from test_contingency_arms_and_firewall import logged_step, reset, step

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts" / "hegel_contingency")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import run_carla_dev12_matrix as matrix
import run_v4_online_hegel_loop as loop


def test_p1_01_float32_round_trip_preserves_all_31_anchors():
    base = asdict(Command(.15833333333333333, 0., 0.))
    applied = dict(base, gear=2, throttle=float(np.float32(base["throttle"])))
    assert abs(applied["throttle"] - base["throttle"]) > 1.e-9
    assert not matrix._control_diverged(applied, base)
    ticks = [dict(receipt=dict(
        u_base=base, u_selected=base, u_applied=applied, phase="BASE", route_status="REQUEST",
        bound=True, j_base=0., history_ready=True, emergency_active=False,
        snapshot=dict(overlap_bp=i, edge_proximity_bp=0))) for i in range(31)]
    assert [i for i, _ in loop._entry_anchors(ticks)] == list(range(31))
    episode = matrix.telemetry.build_episode_manifest(root_id=1)
    sidecar = matrix.telemetry.build_decision_sidecar(episode, ticks[0], decision_ns=0, b0_applied=base)
    assert "first_divergence_from_b0" not in sidecar["anchor_reasons"]
    ticks[10]["receipt"]["u_selected"] = dict(base, steer=.001)
    assert [i for i, _ in loop._entry_anchors(ticks)] == list(range(11))


def test_p1_02_ambiguous_projection_excluded_even_with_a_computed_j_base(tmp_path):
    tree = tmp_path / "tree.json"
    tree.write_text(json.dumps(dict(schema="hegel-tree/1", root=dict(
        leaf=bank.continuation_action("FULL_ADMISSIBLE")))))
    worker = matrix._tree_worker()
    worker.handle(reset("HEGEL_TREE", tree_json_path=str(tree), discover_prior_probe=True))
    ticks = [logged_step(worker, step(i, gap=None)) for i in range(30)]
    frame = step(30)
    # Both observations project to the same winning locus, so no unique source exists.
    duplicate = make_step(frame["decision_ns"], frame["ego"], frame["visible_front_tracks"] * 2,
                          [], [], frame["route_waypoints_local"], frame["front_cues"])
    ticks.append(logged_step(worker, duplicate))
    receipt = ticks[-1]["receipt"]
    assert receipt["history_ready"] and receipt["j_base"] is not None and not receipt["emergency_active"]
    assert receipt["trigger_reason"] == "unbound_locus" and receipt["bound"] is False
    sidecar = matrix.telemetry.build_decision_sidecar(matrix.telemetry.build_episode_manifest(), ticks[-1])
    assert sidecar["bound"] is False and sidecar["settings_digest"] == receipt["settings_digest"]
    assert receipt["route_status"] == "REQUEST" and set(loop.DIMENSIONS) <= receipt["snapshot"].keys()
    row = dict(root=dict(family_uid="family"), run=dict(decisions=ticks))
    assert not list(loop._sample_rows(row))
    ticks.append(logged_step(worker, step(31)))
    assert ticks[-1]["receipt"]["bound"] is True and len(list(loop._sample_rows(row))) == 1
    assert [i for i, _ in loop._entry_anchors(ticks)] == [31]


@pytest.mark.parametrize("version,choices,status", [
    ("v2", ("PURE_LAT_AWAY_EARLY", "PASS"), V2EvidenceStatus.RESOLVED),
    ("v2", ("PURE_LAT_AWAY_EARLY", None), V2EvidenceStatus.PARTIALLY_RESOLVED),
    ("v2", ("PASS", None), V2EvidenceStatus.TESTED_UNRESOLVED),
    ("v2", ("PASS", "LIGHT_ZERO_FULL"), V2EvidenceStatus.NOT_TESTED),
    ("v1", ("PASS", None), V2EvidenceStatus.NOT_TESTED),
])
def test_p1_07_online_resolution_counts_v1_deficits_before_adding_lateral(version, choices, status):
    evidence = []
    for i, choice in enumerate(choices):
        name = str(i)
        records = [bank.ContinuationRecord(name, name, 0, "a" * 64, policy, bank.FEASIBLE, 0., True)
                   if policy == choice else bank.ContinuationRecord(name, name, 0, "a" * 64, policy,
                                                                     bank.INFEASIBLE)
                   for policy in bank.continuation_policies(version)]
        evidence.append(dict(group_key=("tree", ""), partition="discover", regime="E", world_id=name,
                             current_loss=1., library_version=version, snapshot=dict(heavy=i),
                             records=[asdict(r) for r in records]))
    bundle = loop._diagnose_group("", evidence, version, return_bundle=True)
    assert bundle.v2_evidence_status == bundle.primary_diagnosis.v2_evidence_status == status
    assert bundle.primary_diagnosis.v2_resolves == (status == V2EvidenceStatus.RESOLVED)


def test_p1_08_automatic_gear_change_cannot_hide_a_tick_one_observation_mismatch():
    def run(gear, throttle, suffix):
        command = Command(throttle, 0., 0., gear=gear)
        receipt = CommandReceipt.create(command, command, command, command, "base", "ACTIVE")
        trace = []
        for ns, digest in ((0, "a"), (50_000_000, suffix)):
            obs = Observation(ns, (Packet("speed", ns, ns, digest * 64),))
            trace.append(TickReceipt(obs, receipt, "f" * 64))
        return dict(safe=True, contacts=set(), trace=trace)

    value = .15833333333333333
    base = run(1, value, "b")
    for applied in (value, float(np.float32(value))):
        outcome = matrix._couple(base, run(2, applied, "c"))
        assert not outcome.coupled_through_divergence and not outcome.diverged
        assert outcome.coupling_failure_tick == 1 and outcome.reason == "observation_mismatch"
    assert matrix._couple(base, run(2, value + .001, "c")).first_divergence_tick == 0


@pytest.mark.parametrize("arm", ["B0_emg", "B5", "G6", "Bforward", "HEGEL_TREE"])
def test_p1_09_reject_relabelled_legacy_jsonl_worker_trace(tmp_path, arm):
    path = tmp_path / "shard.jsonl"
    worker = matrix._tree_worker() if arm == "HEGEL_TREE" else UnifiedPolicyWorkerServer()
    request = reset(arm, library_version="v2", monitor_version="legacy_v0", conditional_recovery=False)
    ack = worker.handle(request)
    tick = logged_step(worker, step(gap=None))
    assert tick["receipt"]["settings_digest"] == ack["settings_digest"] == worker.executor.settings_digest
    run = dict(ack, config=request["config"], seed=419, actors={}, collisions=[], decisions=[tick])
    manifest = matrix.policy_seal(arm, run["config"])
    row = dict(run=run, arm=arm, seal=manifest, root_id=1, root=dict(root_id=1), regime="E",
               timing="exogenous", mechanism="occ_ped_dart", status="PASS", safe=True)

    def verify():
        path.write_text(matrix.encode_msg(row))
        return matrix._load_panels([path])[1][arm]

    parts = tuple((part, hashlib.sha256(matrix.encode_msg(
        dict(part=part, manifest=manifest)).encode()).hexdigest()) for part in PARTS)
    seal = PolicySeal("S", manifest["code_commit"], parts)
    assert verify() == worker.executor.bind_policy_seal(seal) != seal
    run["config"] = dict(run["config"], monitor_version="predictive_v1", conditional_recovery=True)
    row["seal"] = matrix.policy_seal(arm, run["config"])
    with pytest.raises(ValueError, match="settings_digest"):
        verify()
    # Replacing just the reset cannot relabel the receipts either.
    run["settings_digest"] = worker.handle(dict(request, config=run["config"]))["settings_digest"]
    with pytest.raises(ValueError, match="settings_digest|tree receipt"):
        verify()
    # Editing both public fields still leaves the original worker offer bound.
    tick["receipt"]["settings_digest"] = run["settings_digest"]
    with pytest.raises(ValueError, match="worker trace|decision_state_digest"):
        verify()
