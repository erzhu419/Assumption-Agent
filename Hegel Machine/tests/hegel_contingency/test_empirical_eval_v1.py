"""Turn 18.5. Exercise the empirical ladder on two synthetic CARLA families."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hegel_contingency import empirical_eval_v1 as empirical, overlay_screen as screen, overlay_v4 as v4
from hegel_contingency.canonical import canonical_digest

with patch.object(sys, "path", [str(Path(__file__).parent), *sys.path]):
    import test_overlay_v4_4_protocol as fx


matrix = fx.matrix
worker_backend = fx.worker_backend
STAGES = ("selection", "replication", "confirmation")
CONTRACT = empirical.EMPIRICAL_EVAL_V1_SPEC


def test_historical_freeze_and_unit_tag():
    assert v4.OVERLAY_PROTOCOL_V4_4_DIGEST == "c2c020c1377d16b1623834028f01f422fb4606e8758d1b4f9c69ccc0c16d5e2e"
    subprocess.run([sys.executable, "scripts/hegel_contingency/check_freeze.py"], cwd=screen.PROJECT, check=True)
    args = SimpleNamespace(prehistory_s=3.5, tm_port=8000, follower_cohort=fx.COHORT)
    run = matrix._new_run(args, {"root_id": 1}, "trial", "E", {}, {}, "a" * 64)
    assert run["angular_velocity_unit"] == "deg/s"


def test_exact_b0_to_b5_geometry_and_direct_edge(worker_backend):
    assert matrix._REUSE_REFERENCE["B5"] == "B0"
    assert matrix._supported_reuse_pair("B0", "B5") is True
    ref = fx._sealed_worker_row_v44("B0", 3)
    ref["root"].update(town="Town06", variant_uid="variant")
    ref["run"].update(versions={}, angular_velocity_unit="deg/s")
    fx._register_b0_pass_v44(ref)
    config = dict(fx._worker_plan_v44("B5")["settings"])
    plan = SimpleNamespace(arm="B5", config=config, seal=matrix.policy_seal("B5", config))
    args = SimpleNamespace(worker_python=None, include_lane_geometry=True, prehistory_s=3.5, follower_cohort=fx.COHORT)
    pool = Mock()
    pool.acquire.return_value.request.side_effect = matrix.fixtures._local_replay_server_v44("B5").handle
    trial = matrix._try_shared_prefix_reuse(args, ref["root"], "trial", "E", "exogenous",
                                            plan, ref, {}, "a" * 64, pool)
    assert trial["run"]["shared_prefix_execution"]["verified_ticks"] == 3
    assert trial["run"]["angular_velocity_unit"] == "deg/s"
    edge = matrix._couple_v4(ref, trial)
    assert edge.strict_receipt["schema"] == "direct-edge-v4/4"
    assert edge.classification == "STRICT_CAUSAL" and not edge.coupling.diverged
    args.include_lane_geometry = False
    assert matrix._prefix_decisions(args, ref["root"], "E", "exogenous", plan, ref, {}, "a" * 64, None) is None


def test_journal_recycle_and_permanent_cap(tmp_path, monkeypatch):
    monkeypatch.delenv("HC_PROACTIVE_RECYCLE_THRESHOLD", raising=False)
    path = tmp_path / "attempts.cumulative_journal.jsonl"
    cell = "selection:1:E:exogenous:B5"
    for i in range(8):
        journal = matrix._CumulativeAttemptJournalV1(path, "campaign", f"server-{i // 3}")
        attempt = (cell, str(i), "DISCARDED", "STARTUP_BEFORE_EXPOSURE")
        if i in (2, 5):
            with pytest.raises(SystemExit) as recycled:
                journal.record(*attempt)
            assert recycled.value.code == matrix.EXIT_CODE_PROACTIVE_SERVER_RECYCLE == 78
        elif i == 7:
            with pytest.raises(ValueError):
                journal.record(*attempt)
        else:
            journal.record(*attempt)
        record = json.loads(path.read_text().splitlines()[-1])
        assert record["startup_discards_cumulative"] == i + 1
        assert record["previous_attempt_uid"] == (str(i - 1) if i else None)
        if i in (2, 5):
            assert record["restart_reason"] == "proactive_stale_server_recycle"
    with pytest.raises(ValueError):
        resumed = matrix._CumulativeAttemptJournalV1(path, "campaign", "fresh")
        resumed.record(cell, "8", "PASS", "COMPLETE_PASS")


def test_journal_first_pass_is_final(tmp_path):
    path, cell = tmp_path / "journal.jsonl", "selection:1:E:exogenous:B0"
    first = matrix._CumulativeAttemptJournalV1(path, "campaign", "original", recycle_threshold=99)
    assert first.recycle_threshold < matrix.MAX_STARTUP_DISCARDS_V44 == 8
    first.record(cell, "timeout", "FAIL", "INFRA_TIMEOUT_ZERO_CONTACT")
    second = matrix._CumulativeAttemptJournalV1(path, "campaign", "recovered")
    event = second.record(cell, "uid", "PASS", "COMPLETE_PASS")
    assert event["infra_failures_cumulative"] == 1 and event["previous_attempt_uid"] == "timeout"
    resumed = matrix._CumulativeAttemptJournalV1(path, "campaign", "fresh")
    resumed.verify_pass(cell, "uid")
    with pytest.raises(ValueError):
        resumed.verify_pass(cell, "other")
    with pytest.raises(ValueError):
        resumed.record(cell, "other", "PASS", "COMPLETE_PASS")
    assert len(path.read_text().splitlines()) == 2 and resumed.state[cell]["first_complete_pass_uid"] == "uid"


@pytest.fixture(scope="module")
def registration():
    draft = json.loads((fx.DOCS / "turn18_receipts/t18_v44_stage1b_draft_unsigned_summary.json").read_bytes())
    geometry = fx.DOCS / "turn16_receipts/t16_stage1b_carla_map_crossval_v2_receipt.json"
    reg = empirical.build_empirical_registration_v1(
        fx._manifest(), signing_key=fx.KEY, selection_public_key=fx.PUBLIC, follower_cohort=fx.COHORT,
        external_geometry_replay_receipt=v4.canonical_geometry_receipt_v4(json.loads(geometry.read_bytes())),
        **{k: draft[k] for k in ("active_seals", "executable_commit", "runtime_dependency_digest", "native_backend_seal")})
    assert reg["historical_v44_dev_receipt_digests"] == draft["dev_qualification_receipt_digests"]
    return json.loads(json.dumps(reg))


def test_registration_is_signed_and_certification_stays_closed(registration):
    reg = registration
    empirical.validate_empirical_registration_v1(reg, expected_public_key=fx.PUBLIC)
    assert reg["contract"]["historical_v44_readiness"] == "FAILED"
    assert reg["contract"]["formal_v44_release_authorized"] is False
    assert set(reg["root_families"]) == set(STAGES)
    assert set(reg["downstream_cohort_pins"]) == {"replication", "confirmation"}
    assert len({family for roots in reg["root_families"].values() for family in roots.values()}) == 36
    acquisition = matrix._empirical_acquisition_v44(reg)
    assert sum(len(v4._expected(reg["root_families"][stage], name, v4._roster(acquisition, name)))
               for stage, name in empirical._PARTITIONS.items()) == 2880
    args = SimpleNamespace(registration_json=reg)
    assert matrix._pinned_registration(args) == (reg, "v4")
    assert args.protocol_version_exact == fx.VERSION and args.expected_registration_digest == canonical_digest(reg)
    with pytest.raises(ValueError):
        empirical.validate_empirical_registration_v1(dict(reg, signature="00" * 64))
    with pytest.raises(ValueError):
        empirical.evaluate_empirical_stage_v1("certification", reg, {}, {}, signing_key=fx.KEY)
    with pytest.raises(ValueError):
        empirical.verify_empirical_stage_receipt_v1(reg, "certification", {})


@pytest.fixture
def tiny_registration(registration, monkeypatch):
    """Substitute two straight corridors and idealized workers. Keep signed pins, producer and replay."""
    families = {s: {"1": s + "-a", "2": s + "-b"} for s in STAGES}
    reg = dict(registration, selection_manifest={"sha256": registration["manifest_sha256"]}, root_families=families)
    del reg["signature"]
    v4._sign_receipt(reg, reg, fx.KEY)
    monkeypatch.setattr(empirical, "_geometry_v1", lambda doc: ({"root_families": families}, {}))
    monkeypatch.setattr(empirical.certification, "verify_geometry_replay_v4", lambda *a, **kw: None)
    monkeypatch.setattr(empirical, "_empirical_stage_roots", lambda reg, stage, doc, **kw: doc["roots"])
    monkeypatch.setattr(v4, "_compact_limits_v43", lambda reg, stage, roots: {uid: (14., 3.5) for uid in roots})
    monkeypatch.setattr(v4, "_check_runtime", lambda reg: None)

    def arm(matrix, reg, name, row, root, regime, *, physical_prefix, attempt_pins):
        trace = screen._physical_trace_v44(row, physical_prefix=physical_prefix)
        return trace, fx._arm(row, trace), SimpleNamespace(digest=lambda: reg["active_seals"][name])

    monkeypatch.setattr(v4, "_arm_evidence", arm)
    return reg


def _drive(root, family, regime, name, case):
    hit, changes = False, ()
    if regime == "E":
        rescued = name in ("B5", "V5_full")
        if case == "headroom" and name == "empty_v3_T1":
            rescued = True
        if case == "no_gain" and name == "V5_full":
            rescued = False
        hit, changes = not rescued, (60,) if rescued else ()
    if regime == "E_R":
        # Common primary at c=105. Test both c+40 and the first tick outside the window.
        hit = True
        if name == "V5_full":
            changes = (144 + root,)
        if case == "harm":
            hit, changes = name == "V5_full", (60,) if name == "V5_full" else ()
    return fx._row(name, [(105, 2)] if hit else [], regime=regime, changes=changes, family=family, root_id=root)


def _acquire(stage, reg, ancestors, case="pass"):
    partition = empirical._PARTITIONS[stage]
    roster = CONTRACT["selection_roster" if stage == "selection" else "downstream_roster"]
    pins = v4._attempt_pins(matrix._empirical_acquisition_v44(reg), partition)
    episodes, roots = {}, {}
    for uid, family in reg["root_families"][stage].items():
        for regime in v4._regimes(partition):
            panel = episodes[f"{uid}/{regime}/exogenous"] = {}
            for name in roster:
                row = panel[name] = _drive(int(uid), family, regime, name, case)
                row.update(pins)
                row["run"].update(pins)
                roots[uid] = row["root"]
    with fx._synthetic_producer_clock():
        attempts = [fx._attempts(panel[name] for panel in episodes.values()) for name in roster]
    doc = dict(roots=roots, sha256=reg["downstream_cohort_pins"].get(stage, reg["manifest_sha256"]))
    return empirical.evaluate_empirical_stage_v1(
        stage, reg, doc, episodes, signing_key=fx.KEY, ancestor_receipts=ancestors,
        attempt_manifest=attempts, cumulative_journal=[] if case == "missing_pass" else None)


def _verify_cli(folder, reg, receipt):
    registration, report = folder / "registration.json", folder / "receipt.json"
    registration.write_text(json.dumps(reg))
    report.write_text(json.dumps(receipt))
    return empirical.main(["verify-receipt", "--registration", str(registration),
                           "--partition", "selection", "--receipt", str(report)])


def test_signed_ladder_and_diagnostic_only_exposure(tiny_registration, tmp_path):
    receipts = {}

    def execute(stage, reg, ancestors):
        assert tuple(ancestors) == tuple(receipts)
        receipts[stage] = _acquire(stage, reg, ancestors)
        return receipts[stage]

    summary = empirical.run_empirical_batch_v1(tiny_registration, execute)
    assert summary["completed_stages"] == list(STAGES), summary
    assert _verify_cli(tmp_path, tiny_registration, receipts["selection"]) == 0
    for stage, receipt in receipts.items():
        assert receipt["status"] == empirical.EMPIRICAL_STAGE_STATUSES[stage]
        assert receipt["Pass_50"] and receipt["Pass_55"]
        assert receipt["c_n_full_horizon"] == receipt["c_r_full_horizon"] == 0
        if stage == "selection":
            assert receipt["LostT1"] == 0 and "v42_comparator_burden" in receipt
        else:
            assert receipt["parent_arm_included"] is False and "LostT1" not in receipt
            assert receipt["net_verified_E"] > 0 and receipt["retention_report"]["incremental_B_pass"] is True
        diag = receipt["post_followup_diagnostics"]
        assert diag["prefix_identical_through_c40"]["1/E_R/exogenous"] is False
        assert diag["prefix_identical_through_c40"]["2/E_R/exogenous"] is True
        assert diag["post_followup_policy_divergence_episodes"] == ["2/E_R/exogenous"]
        assert receipt["exposure_failure_families"] == [stage + "-a", stage + "-b"]
        edge = receipt["episodes"]["2/E_R/exogenous"]["edges"]["emergency_to_candidate"]
        assert edge["classification"] == "COMMON_PRIMARY_ONLY" and edge["exposure_verified"] is False
    with pytest.raises(ValueError):
        empirical.verify_empirical_stage_receipt_v1(tiny_registration, "confirmation", receipts["confirmation"],
                                                     ancestor_receipts={"selection": receipts["selection"]})

    # Even a valid signature over a fabricated score must not authorize the next stage.
    altered = dict(receipts["selection"], net_verified_E=999)
    del altered["signature"]
    v4._sign_receipt(tiny_registration, altered, fx.KEY)
    with pytest.raises(ValueError):
        empirical.verify_empirical_stage_receipt_v1(tiny_registration, "selection", altered)


@pytest.mark.parametrize("case,expected", [
    ("headroom", "INCONCLUSIVE_PARENT_HEADROOM"), ("no_gain", "STOP_NO_WINNER"),
    ("harm", "STOP_NO_WINNER"), ("missing_pass", "STOP_INVALID_PANEL"), ("tamper", "ERROR"),
])
def test_substantive_stop_or_tamper_never_opens_replication(tiny_registration, tmp_path, case, expected):
    receipts = {}

    def execute(stage, reg, ancestors):
        receipt = receipts[stage] = _acquire(stage, reg, ancestors, case)
        if case == "tamper":
            receipt["signature"] = "00" * 64
        return receipt

    summary = empirical.run_empirical_batch_v1(tiny_registration, execute)
    assert list(receipts) == ["selection"]
    assert summary["status"] == expected and not summary["completed_stages"], summary
    if case == "harm":
        assert receipts["selection"]["incremental_harm_atoms"]
    assert _verify_cli(tmp_path, tiny_registration, receipts["selection"]) == (2 if case == "tamper" else 42)
