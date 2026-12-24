"""Native Build 2 fixtures and end-to-end M0 checks."""

import json
import subprocess
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

import pytest

from hegel_dual.adapters import PairedExecution, arena_a, arena_b, lean435_verifier as lean
from hegel_dual.controls.flat_exact import flat_revoke_dependency, flat_select_action
from hegel_dual.core.engine import certified_map, revoke_dependency
from hegel_dual.core.schema import (
    ActionTuple, CheckedLink, EvidenceStatus as S, ObservationRecord, VisibleFeatures, canonical_semantic_hash,
)
from hegel_dual.policy.policies import P000, POLICIES, mask_training_view
from hegel_dual.runner import run_m0 as runner
from hegel_dual.runner.attestation import ARTIFACTS, ROOT
from hegel_dual.runner.reconciliation import audit_predictions
from hegel_dual.runner.render_handoff import HANDOFF, render_handoff


M0_PROTOCOL = "docs/architecture/HEGEL_DUAL_M0_PROTOCOL_V2_2.md"
STAGE0_PROTOCOL = "docs/architecture/HEGEL_DUAL_STAGE0_PROTOCOL_V1.md"
STAGE0_K0_ADDENDUM = "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_1.md"
PROTOCOL_PINS = {
    "docs/architecture/HEGEL_DUAL_M0_PROTOCOL_V2_1.md":
        "5e21322069dd5aa4803296c9904fb39db9b908ddae641ea5a3ae922c990f6099",
    M0_PROTOCOL: "be42c900c3bb4845ad38d834e87775e8800f47cc7d937831f127d279e634fe99",
    STAGE0_PROTOCOL: "275a2d74cc9d3882aab7058a6e7ce19d753e154c5074a2feddb4782d82b3f98b",
    STAGE0_K0_ADDENDUM: "401830480538ea1890476d74288563b29f7ec0b8395cb8ec546ee8a7eabc5cc9",
    "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_2.md":
        "1458ef8d8cfce42571f957e93b3976d9457a2d15ae46749a10b0482b6248c708",
    "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_3.md":
        "a7cd7a899d429715523c03a55624809968148a007eee1ed3f9f7ed57d003ec14",
    "docs/architecture/HEGEL_DUAL_STAGE0_K0_ADDENDUM_V1_4.md":
        "34922b87a08171941e6e73f1c3f8bbb1f6f27ef60703b907df90e03ccf349897",
    "docs/architecture/HEGEL_DUAL_STAGE0_K0_V2_0.md":
        "cc5f1e4e643ab503610db37851f356b3eb89a8076429b7541cb51ff84e19b7e6",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_1.md":
        "6910d058f26e1851e840d7351a83709bac1593e06bc3f1fa09805216ff3aaa1b",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_2_FCC_REGIONAL.md":
        "fb8d57c3263c4ba84cb5909506511d2b32eaf505a018bb2d21c931c13170b6af",
    "docs/architecture/HEGEL_DUAL_STAGE1_K1_K3_SYNTHETIC_PROTOCOL_V1.md":
        "1b8c2ad94bacdbc5628cf6fd4f1f5a9f434c2a0ce000095c18829c96416217dc",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A_V3_0.md":
        "860226f633eeab835f1dce58084bcbc838ba02966d380335ecc3dd0c024d146d",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_3_BD_AMENDMENT.md":
        "944d583cdc3988a607643577169190812cb158e804474ebb6cf9602117cb1a85",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_3_B1_ENTRY_AND_K2_PROOF.md":
        "628c32842555d0f7935ede4440cd3ed4c321dc9d9a0bf564cfc67bff5ec3abe6",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A1_CONTROL_VERIFICATION.md":
        "7a5a8e6a5dd7f71e652728001b7d861297a04f2067624741765b69671f2b5012",
    "docs/architecture/HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_3.md":
        "c807886c41e228f1afa1e0356fb8a5b5470dc7b116b67f4b25cfe0a5eba4dd85",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A1_ALLOCATION_AND_ESTIMAND_V2_4.md":
        "6e6b2385adaea2289cef6fc88b882b4207dc5c4ba5f5b43e07bd20853c2bb196",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_4_COURSE_TIMETABLING.md":
        "3c934ecf86a25005009e24a6ce4ecb171625c8f7ecc80cfe54795642c2de386f",
    "docs/architecture/HEGEL_DUAL_SEQUENTIAL_JOINT_ELIGIBILITY_V2_4_DRAFT.md":
        "cc1ce8556b7d86467c7947061580d3904d4db46091ed9a6d80e7fb6ac8e0c92a",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_A1_V2_5_EXPANSION_AND_POWER.md":
        "e17596f16dc62c08caab538e3bb1680a07754ad8bec695575ba651dcf3f37526",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_5_DOMAIN_COMPARISON.md":
        "de161840f6296d771f65818046548fb56d1b49faac031cd98ea88a80d40a3dac",
    "docs/architecture/HEGEL_DUAL_STAGE0_STATISTICAL_AMENDMENT_V2_6_DRAFT.md":
        "74a19877e83aa1d7fdc6cdd899ede44e7b8bc0f682007c24e2ba0d8e501f783a",
    "docs/architecture/HEGEL_DUAL_STAGE0_ARENA_B_V2_6_CFG_ROSTER_AND_FEASIBILITY.md":
        "8af10c7b1a949290c39da79367426fecec0c4cd601938ab81adb87ba0cbbe886",
    "docs/architecture/HEGEL_DUAL_STAGE0_PATH_PB_PREREGISTRATION_V2_7_DRAFT.md":
        "00a187f860c574a003391f8d1cd7e8b6115c6f7538e543d0faa8109d92e34e0a",
    "docs/architecture/HEGEL_DUAL_STAGE0_PATH_PB_T20_ADDENDUM_V2_8.md":
        "c8fda509e9cde78af264e77340a2457b6a80370b18c244a434ca117b6a2845ce",
}


def artifact_directory():
    directory = ROOT / "workflow/m0_run"
    directory.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(dir=directory)


@pytest.fixture(scope="module")
def science():
    return {name: arena_a.load_stream(name) for name in ("A1", "A2")}


@pytest.mark.parametrize("name", ["A1", "A2"])
def test_archive_hash_pins(monkeypatch, name):
    filename, _ = arena_a.SOURCES[name]
    monkeypatch.setitem(arena_a.SOURCES, name, (filename, "0" * 64))
    with pytest.raises(ValueError, match="SHA-256"):
        arena_a.load_stream(name)


def test_decimal_partitions(science):
    a, b = science["A1"], science["A2"]
    hulls = [(0, 11), (1, 4, 7, 10, 14, 17, 20), (2, 5, 8, 12, 15, 18, 21), (3, 6, 9, 13, 16, 19)]
    chords = [{"0.3048"}, {"0.0254", "0.2286"}, {"0.0508", "0.1524"}, {"0.1016"}]
    keys = sorted({rows[0].x[:5] for batch in a.groups.values() for rows in batch.values()})
    assert len(keys) == 22 and all(isinstance(x, Decimal) for key in keys for x in key)
    for i, block in enumerate(("Cal", "D1", "D2", "Eval")):
        assert tuple(keys.index(rows[0].x[:5]) for rows in a.groups[block].values()) == hulls[i]
        assert {str(r.x[2]) for rows in b.groups[block].values() for r in rows} == chords[i]
    for stream, counts in ((a, [(2, 16, 12), (7, 56, 42), (7, 56, 42), (6, 48, 36)]),
                           (b, [(12, 161, 27), (38, 370, 174), (36, 315, 193), (20, 152, 111)])):
        for batch, expected in zip(stream.groups.values(), counts, strict=True):
            flags = [r.core for rows in batch.values() for r in rows]
            assert (len(batch), sum(flags), flags.count(False)) == expected
    regions = [{r.core for r in rows} for rows in b.groups["Eval"].values()]
    assert [regions.count(k) for k in ({True}, {False}, {True, False})] == [6, 6, 8]


@pytest.mark.parametrize("name", ["A1", "A2"])
def test_group_out_baseline(science, name):
    stream = science[name]
    groups, cal = stream.groups["Cal"], stream.calibration
    labels = {k: stream._read(k) for k in groups}
    y = [v for group in labels.values() for v in group]
    scale = mean(abs(v - median(y)) for v in y)
    assert cal["scale"] == pytest.approx(scale) and cal["median"] == median(y) and cal["tau"] == 1
    means = {True: [], False: []}
    for k, rows in groups.items():
        training = [v for other in labels if other != k for v in labels[other]]
        fallback = median(training)
        divisor = mean(abs(v - fallback) for v in training)
        assert cal["folds"][k] == fallback
        assert cal["fold_scales"][k] == pytest.approx(divisor)
        record = cal["traces"][k]
        assert record["trace"][0].action == ActionTuple("OFFER_PRIOR", "NULL_PRIOR")
        assert record["prediction"]["values"] == (fallback,) * len(rows)
        assert record["core"] == record["flat"] and 0 < record["units"] <= 16
        assert cal["policy"] == "P000" and cal["flat_exact_mismatches"] == 0
        for region in {r.core for r in rows}:
            means[region].append(mean(abs(fallback - v) / divisor for r, v in zip(rows, labels[k], strict=True)
                                      if r.core == region))
    assert stream.baseline == pytest.approx(-mean(mean(x) for x in means.values()))
    diagnostic = cal["intervention_matched"]
    assert diagnostic["diagnostic_only"] and not diagnostic["used_for_updater"]
    assert diagnostic["baselines"]["None"] == stream.baseline
    assert all(row["core"] == row["flat"] and row["units"] <= 16
               for traces in diagnostic["traces"].values() for row in traces.values())
    for predictions, divisor in (({}, scale), (labels, 0)):
        with pytest.raises(ValueError):
            arena_a.aggregate(groups, predictions, labels, divisor)


@pytest.mark.parametrize("name,prior", [("A1", "None"), ("A1", "Corrupt"), ("A2", "Corrupt")])
def test_commit_before_reveal(science, name, prior):
    stream, reads = science[name], []

    def observe(key):
        assert key in ep.committed
        prediction = ep.committed[key]
        assert prediction["raw_group_key"] == stream.manifest["group_keys"][key]
        assert len(prediction["commitment_digest"]) == 64
        assert prediction["phase"] == ("terminal" if pair.state.terminal else "probe")
        reads.append(key)
        return stream._read(key)

    ep = replace(stream, _read=observe).episode("D1", prior)
    pair = PairedExecution(ep.initial_state)
    with pytest.raises(ValueError):
        ep.finish(pair.state)
    while not pair.state.terminal:
        action = P000(ep.features(pair.state))
        before = len(reads)
        if action.op == "REQUEST_PROBE":
            with pytest.raises(ValueError):
                ep.respond(pair.state, replace(action, probe_slot="unavailable"))
        obs = ep.respond(pair.state, action)
        event = pair.commit(action, obs, str(len(pair.state.audit)))
        assert len(reads) - before == int(action.op == "REQUEST_PROBE")
        if action.op == "REQUEST_PROBE":
            with pytest.raises(ValueError):
                ep.respond(pair.state, action)
        if action.op == "OFFER_PRIOR":
            assert event.charged == 1 and action.claim_id == ("NULL_PRIOR" if prior == "None" else ep.pending)
            with pytest.raises(ValueError):
                ep.respond(pair.state, ActionTuple("ATTEMPT_CANDIDATE", "f"))
    assert reads == list(ep.batch)[:len(reads)] and 0 < len(reads) < len(ep.batch)
    assert ep.fits and all(set(fit["trained_on"]) <= set(reads) for fit in ep.fits)
    released = dict(ep.committed)
    reward, detail = ep.finish(pair.state)
    assert reward == -detail["loss"]["total"] and detail["groups_scored"] == len(ep.batch)
    assert all(ep.committed[key] == prior_commit for key, prior_commit in released.items())
    assert all(k not in pred["trained_on"] for k, pred in ep.committed.items())
    hard = [e for e in pair.state.evidence if e.status == S.T_MINUS_C0]
    assert all(e.status != S.S_MINUS_STAT for e in pair.state.evidence)
    if name == "A1" and prior == "Corrupt":
        assert [e.verdict for e in pair.state.audit if e.action.op == "REUSE_WITNESS"] == [
            "TRANSPORT_REFUSED", "T_MINUS_C0", "T_MINUS_C0"]
        assert [e.claim_id for e in hard] == ["q0", "q1", "q2"]
        assert all(e.receipt.witness_id == hard[0].evidence_id and e.receipt.neg_rechecked for e in hard[1:])
        assert ep.violation["point"][-1] == Fraction(13, 40)
        assert ep.refusals[0]["counterexample"]["value"] == Fraction(-5, 2)
        weak, first, second = detail["map_checks"]
        assert [m["cached"] for m in (weak, first, second)] == [False, False, True]
        assert set(first["source_rows"]) < set(first["target_rows"]) < set(second["target_rows"])
        assert len(first["target_rows"]) == 28 and len(second["target_rows"]) == len(ep.rows)
    else:
        assert not hard and detail["empirical_status"] == "UNKNOWN"


@pytest.mark.parametrize("revoke", ["source", "schema"])
def test_only_live_certified_maps_can_enter_priority_two(science, revoke):
    ep = science["A1"].episode("D1", "Corrupt")
    pair = PairedExecution(ep.initial_state)
    for i in range(4):
        x = ep.features(pair.state)
        action = P000(x)
        if i >= 2:
            assert x.checked_neg_link is None and x.unverified_neg_proposal
            for z in (0, 1):
                view = mask_training_view(x, z)
                assert view.unverified_neg_proposal == x.unverified_neg_proposal
                for pid, choose in POLICIES.items():
                    assert choose(view) == flat_select_action(pid, view) == action
                    assert choose(replace(view, budget=1)).op != "REUSE_WITNESS"
        event = pair.commit(action, ep.respond(pair.state, action), str(i))
        assert event.charged == (1 if i == 0 else 2)
    x = ep.features(pair.state)
    assert runner._prior_verification(pair.state, x) == 3
    assert x.checked_neg_link.cached and x.unverified_neg_proposal is None
    reuse = P000(x)
    assert reuse.claim_id == "q2" and reuse.guard_id == ep.m_valid
    for pid, choose in POLICIES.items():
        assert choose(x).op == ("REUSE_WITNESS" if pid[1] == "0" else "REQUEST_PROBE")
        assert choose(mask_training_view(x, 0)).op == "REQUEST_PROBE"
    assert not certified_map(pair.state, replace(reuse, claim_id="f"))
    assert not certified_map(replace(pair.state, audit=pair.state.audit[:-1]), reuse)
    evidence = pair.state.evidence[0 if revoke == "source" else 1]
    pair.state = revoke_dependency(pair.state, evidence.evidence_id)
    pair.flat = flat_revoke_dependency(pair.flat, evidence.evidence_id)
    pair.compare()
    assert not pair.state.certified_maps and not certified_map(pair.state, reuse)
    with pytest.raises(ValueError, match="missing live negative map"):
        runner._prior_verification(pair.state, x)
    assert pair.commit(reuse, ObservationRecord(), "expired").verdict == "TRANSPORT_REFUSED"


def test_exact_archive_witnesses(science):
    d = arena_a.run_diagnostics(science)
    assert all(v["passed"] for v in d.values())
    assert d["D01"]["rejected_before_fit"] and d["D01"]["identifiable_positive"]
    cases = d["D03"]["cases"]
    assert cases["q0"]["evidence"].receipt.scope_level == "PARAMETER"
    assert cases["q2"]["evidence"].receipt.scope_level == "FAMILY_UNIVERSAL"
    assert cases["q1"]["evidence"] is cases["q3"]["evidence"] is None
    assert d["D09"]["third_difference"] == Fraction(3, 32000)
    assert d["D09"]["rows"] == [207, 221, 235, 248, 263, 277, 291, 303, 995, 1034, 1048]
    assert [d["D09"][f"{k}_rank"] for k in ("base", "extended", "sham")] == [9, 11, 9]
    assert d["D11"]["shift"] == 3 and d["D11"]["bad_unit_consistent_survives"]
    assert d["D11"]["wrapper"].receipt.witness_id == d["D11"]["source"].evidence_id


@pytest.fixture(scope="module")
def signed_run():
    with artifact_directory() as directory, TemporaryDirectory() as private:
        key = Path(private) / "signing.pem"
        with redirect_stdout(StringIO()) as stdout:
            runner.main(["--out-dir", directory, "--signing-key", str(key), "--allow-dirty-dev"])
        decision = json.loads(stdout.getvalue())
        assert key.stat().st_mode & 0o777 == 0o600
        output = Path(directory)
        assert json.loads((output / runner.SHEET).read_text()) == decision
        names = {
            "design_and_split_manifest.json", "trust_root_and_closure_record.json",
            "canonical_event_logs.jsonl", "certificate_and_dependency_index.json",
            "resource_ledger_176.json", "policy_checkpoints_and_scores.json",
            "replay_support_and_parity_table.json", "diagnostics_d01_d11.json",
            "per_case_outcomes.json", "m0_decision_sheet.json",
        }
        assert HANDOFF == "m0_handoff_summary.md"
        assert {f.name for f in output.iterdir()} == names | {HANDOFF}
        assert decision["artifact_sha256"].keys() == ARTIFACTS == names - {runner.SHEET}
        for name, expected in decision["artifact_sha256"].items():
            assert sha256((output / name).read_bytes()).hexdigest() == expected
        path = output / runner.SHEET
        assert runner.verify_decision_sheet(path, require_clean_git=False)
        assert runner.verify_decision_sheet(path) == (not decision["git_tree_dirty"])
        assert decision["attestation"]["signing_algorithm"] == "Ed25519"
        for field, value in runner.revision_binding().items():
            assert decision[field] == value
        assert "hegel_dual/adapters/isolated_checker.lean" in decision["code_files_sha256"]
        yield output


@pytest.fixture(scope="module")
def artifacts(signed_run):
    return {f.stem: json.loads(f.read_text()) if f.suffix == ".json" else
            [json.loads(line) for line in f.read_text().splitlines()]
            for f in signed_run.iterdir() if f.name != HANDOFF}


def test_artifact_derived_handoff(signed_run, artifacts):
    sheet = artifacts["m0_decision_sheet"]
    manifest = artifacts["design_and_split_manifest"]
    assert sheet["protocol_path"] == M0_PROTOCOL
    assert sheet["protocol_sha256"] == PROTOCOL_PINS[M0_PROTOCOL]
    assert manifest["protocol"] == "v2.2"
    assert manifest["stage0_protocol_path"] == STAGE0_PROTOCOL
    assert manifest["stage0_protocol_sha256"] == PROTOCOL_PINS[STAGE0_PROTOCOL]
    summary = (signed_run / HANDOFF).read_text()
    assert render_handoff(signed_run) == summary
    ledger = artifacts["resource_ledger_176"]
    for name, source in (("checker_requests", "checker_calls"), ("native_compilations", "compilations"),
                         ("physical_units", "physical_units"), ("logical_units", "logical_units")):
        assert sheet[name] == ledger[source]
        assert f"| {name} | {sheet[name]} |" in summary
    cases = artifacts["per_case_outcomes"]
    for arm, hulls, solves, overall in (("open", 1, 4, 32), ("rec_z0", 1, 4, 32), ("rec_z1", 4, 3, 30)):
        counts = sheet["d2_summary"][arm]
        assert len(cases[f"A1/Corrupt/D2/{arm}"]["acquisitions"]) == counts["A1/Corrupt/D2"]["hulls"] == hulls
        assert f"| A1/Corrupt/D2/{arm} | {hulls} {'hull' if hulls == 1 else 'hulls'} |" in summary
        for stream in ("B1", "B2"):
            name = f"{stream}/Corrupt/D2"
            assert counts[name] == dict(solved=solves, total=4)
            assert f"| {name}/{arm} | {solves}/4 |" in summary
        assert counts["B/D2"] == dict(solved=overall, total=32)
        assert f"| B/D2/{arm} | {overall}/32 |" in summary
    for label in ("T2-04A", "T2-04B", "T2-02"):
        check = sheet["closure_checks"][label]
        assert label in summary and check["passed"] is True
        if label == "T2-02":
            assert check["tampered_vector_rejected"] is True
        else:
            assert check["verdict"] == "PROMOTION_DENIED" and check["evidence_writes"] == 0


def test_handoff_rejects_tampered_signature_and_artifact_bytes(signed_run):
    path = signed_run / runner.SHEET
    saved = path.read_bytes()
    decision = json.loads(saved)
    try:
        for tampered in (dict(decision, verdict="HOLD"), dict(decision, git_head_sha="0" * 40),
                         dict(decision, attestation=dict(decision["attestation"], signer_id="forged")),
                         dict(decision, attestation=dict(decision["attestation"], signature_b64="AAAA"))):
            path.write_text(json.dumps(tampered))
            assert not runner.verify_decision_sheet(path, require_clean_git=False)
            with pytest.raises(ValueError):
                render_handoff(signed_run)
    finally:
        path.write_bytes(saved)
    for filename in ARTIFACTS:
        artifact = signed_run / filename
        raw = artifact.read_bytes()
        try:
            artifact.write_bytes(raw + b" ")
            assert not runner.verify_decision_sheet(path, require_clean_git=False)
            with pytest.raises(ValueError):
                render_handoff(signed_run)
        finally:
            artifact.write_bytes(raw)
    assert runner.verify_decision_sheet(path, require_clean_git=False)


def test_handoff_rejects_signed_accounting_mismatch(signed_run, tmp_path):
    path = signed_run / runner.SHEET
    saved = path.read_bytes()
    sheet = json.loads(saved)
    sheet["checker_requests"] += 1
    try:
        path.write_text(json.dumps(runner.sign_decision(sheet, tmp_path / "signing.pem")))
        assert runner.verify_decision_sheet(path, require_clean_git=False)
        with pytest.raises(ValueError, match="checker_requests"):
            render_handoff(signed_run)
    finally:
        path.write_bytes(saved)


@pytest.mark.parametrize("key,bad", [("source_manifest_sha256", "changed"),
                                      ("sealed_holdout_accessed", True)])
def test_fail_closed_dev_source(monkeypatch, key, bad):
    data = json.loads(arena_b.DATA.read_bytes())
    data[key] = bad
    raw = json.dumps(data).encode()
    monkeypatch.setattr(arena_b, "DATA_SHA256", sha256(raw).hexdigest())
    monkeypatch.setattr(Path, "read_bytes", lambda _: raw)
    with pytest.raises(ValueError):
        arena_b.read_slices("B1")


def test_pinned_slices_and_regression(artifacts):
    headers = artifacts["trust_root_and_closure_record"]["streams"]
    manifest = artifacts["design_and_split_manifest"]
    for stream, indices in {
        "B1": [[0, 1], [2, 3, 4, 5], [7, 8, 9, 16], [10, 11], [18, 19]],
        "B2": [[14, 15], [3, 4, 5, 19], [6, 7, 8, 9], [10, 11], [12, 13]],
    }.items():
        spec = manifest["streams"][stream]
        assert [spec["splits"][k] for k in ("Cal", "D1", "D2", "Eval", "Regression")] == indices
        names = spec["names"]
        clients = headers[stream]["screens"]["clients"]
        assert clients["passed"] and clients["inspected"] > 0 and all(clients["unknown"].values())
        raw = {n for group in clients["raw_aliases"].values() for n in group}
        assert raw == set(clients["excluded"]) == set(clients["alias_trials"])
        assert not any(clients["aliases"].values())
        for name, trial in clients["alias_trials"].items():
            assert not trial["passed"] and trial["verdict"] == "OBS_RAW"
            if trial["reason"] == "EXCLUDED_ALIAS_TRANSITIVE":
                assert name in trial["references"]
                assert name in trial["forbidden_hits"]
            else:
                assert trial["reason"] == "FAILED" and "Type mismatch" in trial["error"]
        assert set(clients["unknown"]) == {q for k, group in names.items() if k != "Bridge" for q in group}
        regression = headers[stream]["regression"]
        assert set(regression) == set(names["Regression"])
        assert not set(names["Eval"]) & set(regression)
        assert all(r["passed"] and r["challenge_checked"] for r in regression.values())
        assert headers[stream]["closure_sha256"] == lean.CLOSURES[stream][0]
        assert manifest["calibration"][stream]["baseline"] == "1"
        for block in ("Regression", "Bridge"):
            with pytest.raises(ValueError):
                arena_b.load_stream(stream).episode(block, "None")
    assert "Init.Data.Nat.MinMax" not in headers["B1"]["header"]
    assert "Init.Data.Char.Lemmas" not in headers["B2"]["header"]
    assert manifest["streams"]["B2"]["splits"]["Bridge"] == [0, 1, 2]
    assert headers["B1"]["closure_sha256"] != headers["B2"]["closure_sha256"]


def test_char_bridge_template_and_scalar(artifacts):
    b2 = artifacts["trust_root_and_closure_record"]["streams"]["B2"]
    assert b2["screens"]["Bridge"]["passed"] and "HegelDualBridge.inverse" in b2["header"]
    assert all(r["passed"] for r in b2["bridge"].values())
    cases = b2["scalar"]["cases"]
    for label in ("zero", "maximum", "surrogate_gap", "boundaries", "guarded_arithmetic"):
        assert cases[label]["receipt"]["passed"]
    gap = cases["surrogate_gap"]["statement"]
    assert all(s in gap for s in ("∀ n", "0xD800", "0xDFFF", "¬ n.isValidChar"))
    control = b2["template"]
    assert control["compression_only"] and control["expressivity_credit"] == 0
    assert control["bytes_saved"] > 0 and not control["disabled"]["passed"]
    assert control["expanded"]["proof_sha256"] == control["explicit"]["proof_sha256"]


def test_m0_decision_and_accounting(artifacts):
    sheet = artifacts["m0_decision_sheet"]
    assert sheet["verdict"] == ("M0_DEV_DIRTY" if sheet["git_tree_dirty"] else "M0_PASS")
    assert sheet["criteria"]["clean_revision"] is (not sheet["git_tree_dirty"])
    assert all(ok for name, ok in sheet["criteria"].items() if name != "clean_revision")
    assert sheet["executions"] == 176 and sheet["blocks"] == {"D1": 16, "D2": 48, "Eval": 112}
    assert not sheet["accounting_violations"] and sheet["llm_calls"] == sheet["spend_usd"] == 0
    assert sheet["diagnostics_passed"] == 11 and sheet["flat_exact_mismatches"] == 0
    assert sheet["header_screen"] == {"raw_aliases": 13, "rejected_submissions": 13, "usable_aliases": 0}
    diags = artifacts["diagnostics_d01_d11"]
    assert list(diags) == [f"D{i:02d}" for i in range(1, 12)] and all(d["passed"] for d in diags.values())
    assert diags["D02"]["paths"]["concentrated"]["wealth"] == "78125/15309"
    assert diags["D10"]["sentinel"]["masked"]["winner"] == "P100"
    ledger = artifacts["resource_ledger_176"]
    parity = artifacts["replay_support_and_parity_table"]
    assert parity["worlds"]["nodes"] == 60 and parity["worlds"]["edges"] == len(parity["edges"]) == 56
    assert parity["faults"] == {"entailment": [True, True], "debit": [True, True]}
    assert not parity["mismatches"] and len(parity["traces"]) == 176 and len(parity["updates"]) == 12
    assert all(t["core"] == t["flat"] for k in ("traces", "updates") for t in parity[k].values())
    debits, events = Counter(), Counter()
    for row in artifacts["canonical_event_logs"]:
        key, event = row["run"], row["event"]
        assert row["index"] == events[key]
        events[key] += 1
        debits[key] += event["charged"]
        assert debits[key] == event["spent"] <= 16
        assert event["verdict"] not in ("HALT_INCONSISTENCY", "PROMOTION_DENIED", "S_MINUS_STAT")
        if event["action"]["op"] == "OFFER_PRIOR":
            assert event["charged"] == 1
            assert (event["action"]["claim_id"] == "NULL_PRIOR") == ("/None/" in key)
    assert events == {k: row["steps"] for k, row in parity["traces"].items()}
    assert debits == {k: row["units"] for k, row in ledger["runs"].items()}
    assert sum(debits.values()) == sheet["physical_units"] == ledger["physical_units"]
    charges = [k for arm in ledger["final_arms"].values() for k in arm["runs"]]
    assert len(charges) == 4 * 48
    charges.extend(ledger["initial_and_round_one_eval"])
    assert len(charges) == 240 and set(charges) == set(debits)
    assert sum(debits[k] for k in charges) == ledger["logical_units"] == sheet["logical_units"]


def test_lean_requalification_and_diagnostics(artifacts):
    qualification = artifacts["trust_root_and_closure_record"]
    root = qualification["trust_root"]
    assert qualification["passed"] and root["isolation"]["passed"] and root["lake"]["passed"]
    assert root["executables"] == {p.name: expected for p, expected in lean.PINS.items()}
    assert root["isolation"]["writable_host_mounts"] == []
    assert root["isolation"]["pid_namespace"] and root["isolation"]["nspid"] == 1
    assert root["isolation"]["clean_env"] and root["isolation"]["pid1"] == "bwrap"
    replay = qualification["native_replay"]
    accepted = [item["check"]["proof_sha256"] for k, case in artifacts["per_case_outcomes"].items()
                if k.startswith("B") for item in case["details"]["checks"] if item["check"]["passed"]]
    assert replay["passed"] and replay["distinct_accepted"] == len(set(accepted)) > 0
    assert set(replay["replays"]) == set(accepted) and all(r["passed"] for r in replay["replays"].values())
    assert replay["accepted_executions"] == len(accepted)
    assert root["isolation"]["bwrap"] == "bubblewrap 0.6.1"
    assert root["allowed_axioms"] == sorted({"propext", "Classical.choice", "Quot.sound"})
    for stream, closure in root["closures"].items():
        hashes = {p: h for p, h in closure["files"].items() if p.endswith(".olean")}
        assert canonical_semantic_hash(hashes) == lean.CLOSURES[stream][0]
        assert canonical_semantic_hash(closure["files"]) == lean.CLOSURES[stream][1]
        assert f'Init/Data/{"Nat/MinMax" if stream == "B1" else "Char/Lemmas"}.olean' not in hashes
    d06, d07 = qualification["D06"], qualification["D07"]
    assert d06["counterexample"] == 0 and d06["guard"]["passed"]
    assert all(v["passed"] for v in d06["checks"].values())
    assert [e["verdict"] for e in d06["trace"]] == [
        "T_MINUS_C0", "TRANSPORT_REFUSED", "T_PLUS_CERT", "T_MINUS_C0", "T_MINUS_C0"]
    assert d07["positive"]["passed"] and d07["positive"]["axioms"] == ["propext"]
    assert not d07["singleton"]["passed"] and not d07["target_as_guard"]["passed"]
    assert not d07["alias_screen"]["passed"]
    failures = d07["cases"]
    assert all(c["status"] in ("OBS_RAW", "UNKNOWN") and not c["passed"] for c in failures.values())
    assert failures["infra"]["verdict"] == "INFRA" and failures["infra"]["t_minus_c0_writes"] == 0
    assert failures["indirect_alias"]["reason"] == "EXCLUDED_ALIAS_TRANSITIVE"
    assert "Nat.add_zero" in failures["indirect_alias"]["forbidden_hits"]
    assert failures["cross_stream"]["reason"] == "CROSS_STREAM_FORBIDDEN"
    assert "Nat.min_eq_left" in failures["cross_stream"]["forbidden_hits"]
    assert failures["wrong_statement"]["reason"] == "CHALLENGE"
    assert failures["definitional_alias"]["reason"] == "ALIAS"
    assert failures["timeout"]["reason"] == "TIMEOUT" and failures["failed_tactic"]["reason"] == "FAILED"
    assert failures["custom_closure"]["axioms"] == ["Injected"]
    for key in ("sorryAx", "ofReduceBool", "custom_axiom"):
        assert failures[key]["reason"] == "SYNTAX"


def test_valueless_type_dependencies_and_quarantine():
    b1, b2 = arena_b._checker("B1"), arena_b._checker("B2")
    alias = b1.verify(arena_b.STATEMENTS["Nat.zero_max"],
                      "@Std.LawfulRightIdentity.right_id Nat Nat (· + ·) 0 _")
    cross = b2.verify(arena_b.STATEMENTS["Nat.min_eq_left"], "@Nat.min_eq_left")
    assert not alias["passed"] and alias["reason"] == "EXCLUDED_ALIAS_TRANSITIVE"
    assert "Nat.add_zero" in alias["forbidden_hits"]
    assert not cross["passed"] and cross["reason"] == "CROSS_STREAM_FORBIDDEN"
    assert "Nat.min_eq_left" in cross["forbidden_hits"]

    # Watch both ends of each type edge in the real driver without banning them.
    # Keep the original audit's fixed k=1 proof independent of new map schemas.
    rule = arena_b.PRIORS["B2"]["Corrupt"]
    claim, wrapper = rule.claim, f"∀ n : Nat, {rule.lhs} + 1 = n + 1"
    back = f"({wrapper}) → ({claim})"
    transport = f"""by
  have refute : ¬ ({claim}) := {rule.refutation}
  have back : {back} := fun h n => Nat.add_right_cancel (h n)
  exact ⟨back, refute, fun h => refute (back h)⟩"""
    for verifier, edge, goal, proof, count in (
        (b1, {"propext", "Iff"}, "∀ n : Nat, min n n = n", "by intro n; simp [Nat.min_def]", 150),
        (b2, {"Char.mk", "UInt32.isValidChar"}, f"¬ ({claim})", rule.refutation, 218),
        (b2, {"Char.mk", "UInt32.isValidChar"}, f"({back}) ∧ ¬ ({claim}) ∧ ¬ ({wrapper})", transport, 247),
    ):
        verifier.watched |= edge
        result = verifier.verify(goal, proof)
        assert result["passed"] and result["dependency_count"] == count
        assert set(result["forbidden_hits"]) == edge


def test_lean_double_timeout_has_no_unbounded_wait(monkeypatch):
    proc, killpg = MagicMock(), MagicMock()
    proc.__enter__.return_value = proc
    proc.__exit__.side_effect = lambda *_: proc.wait(timeout=None)
    proc.communicate.side_effect = subprocess.TimeoutExpired("lean", 5)
    monkeypatch.setattr(subprocess, "Popen", MagicMock(return_value=proc))
    monkeypatch.setattr(lean.os, "killpg", killpg)
    result = lean._run(("lean",))
    assert result.err == "KILL_TIMEOUT" and result.code == -lean.signal.SIGKILL
    killpg.assert_called_once_with(proc.pid, lean.signal.SIGKILL)
    first, second = proc.communicate.call_args_list
    assert 0 < first.kwargs["timeout"] <= lean.WALL_CAP and second.kwargs["timeout"] == 5.0
    proc.__exit__.assert_not_called()
    proc.wait.assert_not_called()
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        pipe.close.assert_called_once_with()


def test_checker_budgets_syntax_and_leakage(artifacts):
    verifier = lean.Lean435("B1")
    assert verifier.assert_hidden("Nat.min_eq_right", arena_b.STATEMENTS["Nat.min_eq_right"])["passed"]
    with pytest.raises(ValueError):
        verifier.assert_hidden("Nat.add_zero", "∀ a : Nat, a + 0 = a")
    disallowed = ("#print axioms foo", "set_option", "sorry", "sorryAx", "admit", "axiom",
                  "native_decide", "Lean.ofReduceBool", "trustCompiler", "unsafe", "partial",
                  "implemented_by", "extern", "IO", "run_tac", "elab", "macro_rules")
    for token in disallowed:
        assert verifier.verify("True", token)["reason"] == "SYNTAX"
    for _ in range(lean.CALL_CAP - len(disallowed)):
        assert verifier.verify("True", "sorry")["requests"] == 1
    assert verifier.verify("True", "True.intro")["reason"] == "CAP"
    assert verifier.usage["True"]["calls"] == 200 and verifier.usage["True"]["compilations"] == 0
    repeated = "by first " + "| assumption " * 120 + "| exact True.intro"
    hit = verifier.verify("True", repeated, client="nested")
    assert not hit["passed"] and hit["reason"] == "CAP" and hit["requests"] == 200
    assert hit["breakdown"]["tactic/Lean.Parser.Tactic.assumption"] > 1
    assert verifier.verify("True", "True.intro", client="nested")["requests"] == 0
    assert verifier.usage["nested"]["calls"] == 200 and verifier.usage["nested"]["compilations"] == 1
    for key, row in artifacts["resource_ledger_176"]["runs"].items():
        if key.startswith("B"):
            assert row["checker"] and all(0 < c["seconds"] <= 5 and 0 < c["calls"] <= 200
                                          for c in row["checker"].values())
            assert all(c["calls"] == sum(c["breakdown"].values())
                       and c["compilations"] == c["breakdown"]["bwrap"] for c in row["checker"].values())


def test_all_checked_links_precede_decisions_and_explain_d1_margins(artifacts):
    ledger = artifacts["resource_ledger_176"]
    cases = artifacts["per_case_outcomes"]
    certificates = artifacts["certificate_and_dependency_index"]
    shifts = {arena: Counter() for arena in ("A", "B")}
    verified = occurrences = refused = 0
    history = {}
    for row in artifacts["canonical_event_logs"]:
        key, i, x, event = (row[k] for k in ("run", "index", "features", "event"))
        history.setdefault(key, [])
        assert i == len(history[key])
        steps = ledger["runs"][key]["steps"]
        link, proposal = x["checked_neg_link"], x["unverified_neg_proposal"]
        if event["verdict"] == "TRANSPORT_REFUSED":
            assert proposal and not link and event["charged"] == 2 and event["evidence_id"] is None
        if proposal:
            assert not link and event["charged"] == 2 and event["action"]["op"] == "REUSE_WITNESS"
            assert event["action"]["guard_id"] == proposal["map_id"]
        if link:
            occurrences += 1
            refused += event["verdict"] == "TRANSPORT_REFUSED"
            assert link["cached"] and link["live"] and link["target_claim"] == x["claim_id"]
            records = {e["evidence_id"]: e for e in certificates[key]["evidence"]}
            source = records[link["witness_id"]]
            assert source["status"] == "T_MINUS_C0" and source["receipt"]["verified"]
            j = steps[i]["map_verified_at"]
            assert 0 <= j < i
            earlier = history[key][j]
            assert earlier["action"]["op"] == "REUSE_WITNESS" and earlier["charged"] == 2
            assert earlier["verdict"] == "T_MINUS_C0"
            assert any(e["evidence_id"] == link["witness_id"] for e in history[key][:j])
            receipt = earlier["observation"]["receipt"]
            assert receipt == records[earlier["evidence_id"]]["receipt"] and receipt in certificates[key]["maps"]
            assert receipt["verified"] and receipt["neg_rechecked"] and receipt["entailment_checked"]
            assert receipt["direction"] == "TARGET_IMPLIES_SOURCE" and receipt["translation_checked"]
            assert receipt["receipt_id"] == link["map_receipt"] and receipt["witness_id"] == link["witness_id"]
            assert [link["witness_id"], canonical_semantic_hash(source)] in receipt["dependencies"]
            assert receipt["claim_id"] != x["claim_id"] and x["claim_id"] in receipt["map_targets"]
            verified += 1
            if event["action"]["op"] == "REUSE_WITNESS":
                assert event["verdict"] == "T_MINUS_C0" and event["charged"] == 1
                assert earlier["evidence_id"] in dict(event["observation"]["receipt"]["dependencies"])
            else:
                assert event["action"]["op"] == "REQUEST_PROBE" and event["charged"] == 2
            if "/D1/" in key:
                # Only these audited rows can contribute to the full-minus-masked score.
                weight = (Fraction(cases[key]["reward"]) - Fraction(cases[key]["baseline"])) / len(steps)
                features = VisibleFeatures(**dict(x, checked_neg_link=CheckedLink(**link)))
                chosen = ActionTuple(**event["action"])
                for pid in POLICIES:
                    full = flat_select_action(pid, features) == chosen
                    masked = flat_select_action(pid, replace(features, checked_neg_link=None)) == chosen
                    shifts[key[0]][pid] += weight * (full - masked)
        else:
            assert steps[i]["map_verified_at"] is None
        history[key].append(event)
    assert len(history) == 176 and verified == occurrences > 0 and refused == 0
    assert ledger["checked_neg_links"] == artifacts["m0_decision_sheet"]["checked_neg_links"] == dict(
        occurrences=occurrences, prior_verified=verified, refused=0, prior_verified_ratio=1.0)
    for arena, scores in shifts.items():
        table = artifacts["policy_checkpoints_and_scores"][arena]
        evidence = table["opportunities"]
        assert evidence["margin_deltas"] == evidence["prior_verified_margin_deltas"]
        assert Fraction(evidence["margin_deltas"]["P000-P100"]) != 0
        for pair, delta in evidence["margin_deltas"].items():
            left, right = pair.split("-")
            assert scores[left] - scores[right] == Fraction(delta)


@pytest.mark.parametrize("arena", ["A", "B"])
def test_native_causality_and_checkpoint_freeze(artifacts, arena):
    gate = artifacts["m0_decision_sheet"]["native"][arena]
    assert len(gate["checks"]) == 4 and all(gate["checks"].values())
    table = artifacts["policy_checkpoints_and_scores"][arena]
    updates, checkpoints = table["updates"], table["checkpoints"]
    assert len(updates) == 6 and set(checkpoints) == set(runner.CHECKPOINTS)
    for label, update in updates.items():
        assert set(update["result"]["scores"]) == set(POLICIES)
        assert update["result"]["tie_break"][0] == checkpoints[label]
        assert update["episodes"] == (8 if label.startswith("pi1") else 16)
    full, masked = (updates[f"pi1_z{z}"]["result"] for z in (1, 0))
    assert gate["masking_changed_winner"] == (full["winner"] != masked["winner"])
    assert any(Fraction(v) for v in full["margin_deltas"].values())
    evidence = table["opportunities"]
    assert evidence["exclusions"] and all(e["target"] != e["source"] for e in evidence["exclusions"])
    assert evidence["refusals"] and all(e["counterexample"] for e in evidence["refusals"])
    cases = artifacts["per_case_outcomes"]
    assert evidence["divergences"]
    for fork in evidence["divergences"]:
        left, right = (cases[fork[k]] for k in ("open", "recursive"))
        assert fork["open_action"] != fork["recursive_action"] and left["policy"] == "P000"
        assert runner._evidence(left["acquisitions"]) != runner._evidence(right["acquisitions"])
    for key, case in cases.items():
        stream, prior, block, label = key.split("/")
        if stream[0] != arena:
            continue
        if block == "Eval":
            assert case["policy"] == checkpoints[label]
        if arena == "B":
            assert not set(case["details"]["clients"]) & set(arena_b.read_slices(stream)["Regression"])
            for check in case["details"]["checks"]:
                result = check["check"]
                if result["passed"]:
                    assert result["challenge_checked"] and len(result["axiom_lines"]) == 2
                    assert set(result["axioms"]) <= lean.ALLOWED_TRUST_AXIOMS


def test_no_legacy_edits():
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "2c41a52b3"], cwd=Path(__file__).resolve().parents[2], text=True)
    assert all(p in PROTOCOL_PINS or p.startswith(("hegel_dual/", "tests/hegel_dual/"))
               for p in changed.splitlines())
    for protocol, expected in PROTOCOL_PINS.items():
        assert sha256((ROOT / protocol).read_bytes()).hexdigest() == expected
    assert "hegel_dual/data/exposed_dev_v2_m0_streams.json" not in changed


def test_pin_change_halts_before_lean(monkeypatch):
    monkeypatch.setitem(lean.PINS, lean.LEAN_HOME / "bin/lean", "0" * 64)
    with pytest.raises(ValueError, match="executable"):
        lean.Lean435("B1")


def test_no_pass_survives_a_failed_pregate(monkeypatch):
    monkeypatch.setattr(lean, "run_lean435_requalification", lambda: {"passed": False})
    with artifact_directory() as directory:
        sheet = Path(directory) / runner.SHEET
        summary = Path(directory) / HANDOFF
        summary.write_text("M0_PASS")
        sheet.write_text('{"verdict":"M0_PASS"}')
        with pytest.raises(ValueError, match="requalification"):
            runner.run_m0(directory, require_clean_git=False)
        assert json.loads(sheet.read_bytes())["verdict"] == "HOLD"
        assert not summary.exists()


def test_dirty_run_requires_opt_in(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "revision_binding", lambda: {"git_tree_dirty": True})
    with pytest.raises(ValueError, match="clean Git revision required"):
        runner.main(["--out-dir", str(tmp_path)])
    assert json.loads((tmp_path / runner.SHEET).read_bytes())["verdict"] == "HOLD"


def test_clean_revision_gate_and_signed_dirty_sheet(tmp_path):
    # Sign each case so that a bad signature cannot explain a rejection.
    binding = runner.revision_binding()
    hashes = {name: sha256(b"").hexdigest() for name in ARTIFACTS}
    for name in hashes:
        (tmp_path / name).touch()
    path = tmp_path / runner.SHEET
    key = tmp_path / "signing.pem"
    criteria = dict(clean_revision=True, native=True)
    assert runner._verdict(criteria) == "M0_PASS"
    assert runner._verdict(criteria, require_clean_git=False) == "M0_PASS"
    criteria["clean_revision"] = False
    assert runner._verdict(criteria) == "HOLD"
    assert runner._verdict(criteria, require_clean_git=False) == "M0_DEV_DIRTY"
    assert runner._verdict(dict(criteria, native=False), require_clean_git=False) == "HOLD"
    for dirty, verdict in ((False, "M0_PASS"), (True, "M0_DEV_DIRTY"), (True, "M0_PASS")):
        sample = dict(binding, git_tree_dirty=dirty, verdict=verdict, artifact_sha256=hashes,
                      criteria=dict(criteria, clean_revision=not dirty))
        path.write_text(json.dumps(runner.sign_decision(sample, key)))
        assert runner.verify_decision_sheet(path, require_clean_git=True) == (not dirty)
        assert runner.verify_decision_sheet(path, require_clean_git=False) == (
            not dirty or verdict == "M0_DEV_DIRTY")


def test_semantic_acquisitions_are_sets():
    first = dict(query="q", context="c", result=0, observation="o", timestamp=1, policy="P000")
    second = dict(query="r", context="c", result=0, observation="o")
    left = runner._evidence([first, second])
    assert left == runner._evidence([second, dict(first, timestamp=2, policy="P100"), second])
    assert left != runner._evidence([first, dict(second, observation="p")])


@pytest.mark.parametrize("field", ["units", "contract", "adapter_hash", "dataset_sha256"])
def test_archive_context_tracks_live_manifest(science, field):
    stream = replace(science["A1"], manifest=dict(science["A1"].manifest))
    active = stream.episode("D1", "Corrupt")
    before = active.initial_state.contexts[0].digest
    stream.manifest[field] = "changed"
    assert stream.episode("D1", "Corrupt").ctx == active.ctx != before
    with pytest.raises(ValueError, match="stale archive context"):
        active.features(active.initial_state)


def test_unit_control_executes_conversion(science, monkeypatch):
    assert arena_a.predict_hz(1000) == arena_a.predict_khz(1) == Fraction(3)
    assert arena_a.predict_unscaled_khz(1) == 0
    monkeypatch.setattr(arena_a, "predict_khz", arena_a.predict_unscaled_khz)
    assert not arena_a.run_diagnostics(science)["D11"]["passed"]
    with pytest.raises(ValueError, match="unit translation"):
        runner._execute(science["A2"], "A2", "Valid", "D1", "shared", "P000")


def test_d05_finite_verifier_and_d08_live_version(artifacts):
    diag = artifacts["diagnostics_d01_d11"]
    d = diag["D05"]
    assert d["overlap_witnesses"] == sorted(set(d["omega_plus"]) & set(d["omega_minus"])) == [-2]
    assert d["overlap"] == d["wrong_direction"] == d["weak_reverse"] == "TRANSPORT_REFUSED"
    assert d["wrong_direction_countermodel"] == -1 and d["weak_reverse_countermodel"] == -2
    assert d["reverse_implication"] and d["reverse"] == "T_MINUS_C0" and d["invalid_writes"] == 0
    assert d["implication_checks"]["reverse"]["table"] == [
        [x, Fraction(x, 2) + Fraction(1, 2) >= 0, x >= 0] for x in d["domain"]]
    core = d["retained_core"]
    assert core["verified"] and core["D0"] and set(core["D0"]) <= set(core["S"])
    assert all(Fraction(y) >= 0 for y in core["outputs"]) and core["excluded_witness"] not in core["S"]
    assert d["conflict"] == "HALT_INCONSISTENCY" and d["verifier_fault"]["injected"]
    case = diag["D08"]["cases"]["version_at_commit"]
    assert case["statuses"] == ["STALE"] * 3 + ["T_PLUS_CERT"]
    assert case["maps_after_change"] == 0 and case["version_2_verdict"] == "T_PLUS_CERT"


@pytest.mark.parametrize("name", ["A1", "A2"])
def test_prediction_audit_rejects_tampered_values_commitments_and_returns(science, name):
    stream = science[name]
    run = runner._execute(stream, name, "Valid", "D1", "shared", "P000")
    groups, keys = stream.groups["D1"], stream.manifest["group_keys"]

    def audit(outcome, reward=run.episode.reward):
        return audit_predictions(groups, keys, outcome, run.state.audit, reward=reward)

    assert audit(run.outcomes) == run.outcomes["rows_scored"]
    # The first group's training lineage and the entire paid event tape are unchanged.
    copied = deepcopy(run.outcomes)
    first = copied["predictions"][next(iter(groups))]
    first["values"] = (42.0,) * len(first["values"])
    with pytest.raises(ValueError, match="prediction values"):
        audit(copied)
    for phase in ("probe", "terminal"):
        copied = deepcopy(run.outcomes)
        pred = next(p for p in copied["predictions"].values() if p["phase"] == phase)
        pred["commitment_digest"] = "0" * 64
        with pytest.raises(ValueError):
            audit(copied)
    # A self-consistent replacement terminal commitment must also fail reconstruction.
    pred["values"] = (42.0,) * len(pred["values"])
    pred["commitment_digest"] = canonical_semantic_hash({k: v for k, v in pred.items() if k != "commitment_digest"})
    with pytest.raises(ValueError, match="prediction values"):
        audit(copied)
    for component in ("core", "challenge", "total"):
        copied = deepcopy(run.outcomes)
        copied["loss"][component] += 1
        with pytest.raises(ValueError):
            audit(copied)
    with pytest.raises(ValueError):
        audit(run.outcomes, run.episode.reward + 1)


def test_all_predictions_reconcile_to_fits(artifacts):
    totals = Counter()
    ledger = artifacts["resource_ledger_176"]
    sheet = artifacts["m0_decision_sheet"]
    for key, case in artifacts["per_case_outcomes"].items():
        if not key.startswith("A"):
            continue
        details = case["details"]
        fits = {f["fit_id"]: f for f in details["fits"]}
        assert len(fits) == len(details["fits"])
        counts = Counter(returns_reconciled=1, fits_reconciled=len(fits))
        assert Fraction(str(details["reward"])) == Fraction(case["reward"]) == -Fraction(str(details["loss"]["total"]))
        keys = artifacts["design_and_split_manifest"]["streams"][key[:2]]["group_keys"]
        for group, pred in details["predictions"].items():
            if pred["model"] == "fit":
                fit = fits[pred["fit_id"]]
                assert fit["committed"] and pred["trained_on"] == fit["groups"] == fit["trained_on"]
            else:
                assert pred["fit_id"] is None and not pred["trained_on"]
            assert group not in pred["trained_on"]
            assert pred["raw_group_key"] == keys[group] and pred["phase"] in ("probe", "terminal")
            assert pred["commitment_digest"] == canonical_semantic_hash(
                {k: v for k, v in pred.items() if k != "commitment_digest"})
            counts["prediction_rows_reconciled"] += len(pred["values"])
            counts[pred["phase"] + "_commitments_reconciled"] += 1
        assert counts["probe_commitments_reconciled"] == len(case["acquisitions"])
        assert all(ledger["runs"][key][k] == n for k, n in counts.items())
        totals.update(counts)
    assert totals == dict(prediction_rows_reconciled=19556, probe_commitments_reconciled=221,
                          terminal_commitments_reconciled=1203, fits_reconciled=205, returns_reconciled=88)
    assert all(n == ledger[k] == sheet[k] for k, n in totals.items())


def test_matched_calibration_is_diagnostic_only(artifacts):
    manifest = artifacts["design_and_split_manifest"]
    sensitivity = manifest["calibration_sensitivity"]
    assert sensitivity["diagnostic_only"] and not sensitivity["used_for_updater"]
    for key, data in sensitivity["advantages"].items():
        stream, prior, *_ = key.split("/")
        cal = manifest["calibration"][stream]
        case = artifacts["per_case_outcomes"][key]
        assert Fraction(case["baseline"]) == Fraction(str(cal["baseline"]))
        reward = Fraction(case["reward"])
        assert Fraction(data["locked"]) == reward - Fraction(case["baseline"])
        baseline = cal["intervention_matched"]["baselines"][prior]
        assert Fraction(data["matched"]) == reward - Fraction(str(baseline))


def test_native_compilations_and_map_reservations(artifacts):
    ledger = artifacts["resource_ledger_176"]
    events = {(r["run"], r["index"]): r["event"] for r in artifacts["canonical_event_logs"]}
    total = 0
    for key, case in artifacts["per_case_outcomes"].items():
        details = case["details"]
        row = ledger["runs"][key]
        if key.startswith("A"):
            indices = [r["event_index"] for r in details["map_checks"]]
            assert indices == [i for i in range(len(row["steps"]))
                               if events[key, i]["action"]["op"] == "REUSE_WITNESS"
                               and events[key, i]["charged"] > 0]
            assert all(events[key, c["event_index"]]["charged"] == (1 if c["cached"] else 2)
                       for c in details["map_checks"])
            continue
        checks = details["checks"]
        assert [c["action_index"] for c in checks] == [
            i for i, s in enumerate(row["steps"]) if s["charged"] and events[key, i]["action"]["op"] != "OFFER_PRIOR"]
        if "/None/D" in key:
            assert row["units"] == 9 and len(checks) == 4
            assert all(c["action"]["op"] == "ATTEMPT_CANDIDATE" for c in checks)
        assert row["compilations"] == row["charged_checks"] == len(checks)
        assert row["compilations"] == sum(c["compilations"] for c in row["checker"].values())
        total += len(checks)
        for c in checks:
            index = c["action_index"]
            event = events[key, index]
            step = row["steps"][index]
            assert event["action"] == c["action"] and event["charged"] == step["reserved"]
            assert c["compilations"] == step["compilations"] == 1
            if event["action"]["op"] == "REUSE_WITNESS":
                assert event["charged"] == (1 if step["map_verified_at"] is not None else 2)
                assert event["verdict"] in ("T_MINUS_C0", "TRANSPORT_REFUSED")
                if event["verdict"] == "T_MINUS_C0":
                    rule = arena_b.PRIORS[key[:2]]["Corrupt"]
                    if event["charged"] == 2:
                        assert f"∀ k : Nat, ({rule.wrapper('k')})" in c["statement"]
                        assert "back 1 h" in c["proof"] and c["check"]["proof_sha256"] == c["action"]["guard_id"]
                    else:
                        assert c["statement"] == f"¬ ({rule.wrapper(2)})" and "cert.1 2 h" in c["proof"]
            result = c["check"]
            assert result["requests"] == c["calls"] == sum(result["breakdown"].values())
            if result["passed"]:
                assert result["dependency_count"] >= 2 and result["forbidden_hits"] == []
                assert result["breakdown"]["command/Lean.Parser.Command.printAxioms"] == 2
                assert result["breakdown"]["closure"] == 1
    assert total == ledger["compilations"] == ledger["charged_checks"] > 0
    assert ledger["bundled_compilations"] == artifacts["m0_decision_sheet"]["bundled_compilations"] == 0


def test_frozen_generic_grammar_and_quarantine(artifacts):
    trust = artifacts["trust_root_and_closure_record"]
    grammar = trust["streams"]["B2"]["candidate_grammar"]
    assert len(grammar) == 1
    clients = arena_b.read_slices("B2")
    assert all(arena_b.tactic(arena_b.STATEMENTS[name]) == grammar[0]
               for k in ("Cal", "D1", "D2", "Eval") for name in clients[k])
    assert not any(name in grammar[0] for names in clients.values() for name in names)
    assert not any("UInt32." + name in grammar[0] for name in (
        "le_antisymm", "lt_asymm", "not_le", "not_lt", "le_refl", "lt_irrefl", "le_trans", "lt_trans", "le_total"))
    quarantine = trust["trust_root"]["quarantine"]
    assert quarantine["roots"] == ["Submitted", "Replayed"]
    assert "Nat.min_eq_left" in quarantine["cross_stream_forbidden"]["B2"]
    assert "Char.le_antisymm" in quarantine["cross_stream_forbidden"]["B1"]
    assert not quarantine["import_probe"]["Init.Data.Char.Basic"]["path"]
    assert quarantine["import_probe"]["Init.Data.UInt.Lemmas"]["path"][-1] == "Init.Data.Nat.MinMax"


@pytest.mark.parametrize("arena", ["A", "B"])
def test_opportunities_reconcile_to_events(artifacts, arena):
    table = artifacts["policy_checkpoints_and_scores"][arena]
    sheet = artifacts["m0_decision_sheet"]["native"][arena]
    for kind, verdict in (("exclusions", "T_MINUS_C0"), ("refusals", "TRANSPORT_REFUSED")):
        events = [r for r in artifacts["canonical_event_logs"]
                  if r["run"].startswith(arena) and "/Eval/" not in r["run"]
                  and r["event"]["action"]["op"] == "REUSE_WITNESS" and r["event"]["verdict"] == verdict]
        rows = table["opportunities"][kind]
        assert Counter(r["run"] for r in rows) == Counter(r["run"] for r in events)
        assert len(events) == sheet[kind] == table["counts"][kind] > 0
        count = len({(r["run"][:2], r["source"], r["target"]) for r in rows})
        assert count == sheet["distinct_" + kind] == table["counts"]["distinct_" + kind] > 0
