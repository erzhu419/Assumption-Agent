"""Offline Turn 17 replay. Mutations are confined to temporary copies."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from hegel_machine.track_b import p0_closure as p0
from track_b.close_p0_offline import publish_closure


REGISTRY = "pilot_global_budget.json"
CHILD = p0.CHILD_DIR
PARENT = "live_lt_aeon_dlpv_c3_v4"
local_evidence = pytest.mark.skipif(
    not (p0.PILOT_DIR / REGISTRY).is_file(), reason="Sealed P0 evidence unavailable")


def _hashes():
    paths = [p0.PILOT_DIR / REGISTRY, *p0.PILOT_DIR.glob("live_*/*"), *p0.PILOT_DIR.glob("certificates/*")]
    for archive in (p0.ARCHIVE_DIR, p0.C3_V5_ARCHIVE_DIR):
        paths.extend(archive.rglob("*"))
    return {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in paths if f.is_file()}


@pytest.fixture
def copy_evidence(tmp_path):
    root = tmp_path / "pilot"
    root.mkdir()
    shutil.copyfile(p0.PILOT_DIR / REGISTRY, root / REGISTRY)
    shutil.copytree(p0.PILOT_DIR / "certificates", root / "certificates")
    for path in p0.PILOT_DIR.glob("live_*"):
        if path.is_dir():
            shutil.copytree(path, root / path.name)
    return root


@local_evidence
def test_runner_source_verified_from_historical_blob_or_snapshot(tmp_path):
    closure = p0.build_p0_closure()
    assert closure["runner_source_verified"] is True
    assert closure["runner_source_verification_status"] == "verified_git_blob"
    source = subprocess.check_output(
        ["git", "cat-file", "blob", f"{p0.EXECUTED_COMMIT}:Hegel Machine/src/hegel_machine/track_b/remote_pilot.py"],
        cwd=p0.PILOT_DIR.parents[1], env={"GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"})
    assert hashlib.sha256(source).hexdigest() == closure["runner_sha256"]
    snapshot = tmp_path / "runner.py"
    snapshot.write_bytes(source)
    replay = p0.build_p0_closure(runner_snapshot_path=snapshot)
    assert replay["runner_source_verified"] is True
    assert replay["runner_source_verification_status"] == "verified_snapshot"
    snapshot.write_bytes(source + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        p0.build_p0_closure(runner_snapshot_path=snapshot)


@local_evidence
def test_missing_executed_commit_is_unverified_even_with_archive(monkeypatch):
    expected_custody = p0.build_p0_closure()["archive_custody_verified"]
    monkeypatch.setattr(p0, "EXECUTED_COMMIT", "0" * 40)
    closure = p0.build_p0_closure()
    assert closure["archive_custody_verified"] is expected_custody
    assert closure["runner_source_verified"] is False
    assert closure["runner_source_verification_status"] == "unverified_missing_git_object"


@local_evidence
def test_wrong_runner_blob_fails_despite_correct_metadata(monkeypatch):
    def corrupt_source(command, **kwargs):
        assert kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
        assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
        return subprocess.CompletedProcess(command, 0, stdout=b"wrong runner")

    monkeypatch.setattr(subprocess, "run", corrupt_source)
    with pytest.raises(ValueError, match="SHA-256"):
        p0.build_p0_closure()


@local_evidence
def test_append_only_publication_and_sealed_identity(copy_evidence):
    before = _hashes()
    first = publish_closure(copy_evidence)
    output = copy_evidence / "closures"
    closure = output / "p0_optical_closure_v1.json"
    ledger = output / "p1_budget_ledger_inactive_v1.json"
    snapshot = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (closure, ledger)}
    second = publish_closure(copy_evidence)
    assert second == first == json.loads(closure.read_bytes()) == p0.build_p0_closure()
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in snapshot} == snapshot
    assert json.loads(ledger.read_bytes()) == p0.build_inactive_p1_ledger()
    assert first["executed_commit"] == p0.EXECUTED_COMMIT and first["session_id"] == p0.SESSION_ID
    assert first["pilot_global_budget_sha256"] == p0.REGISTRY_SHA256
    assert first["pre_child_registry_sha256"] == p0.PRE_CHILD_REGISTRY_SHA256
    assert first["software"]["runner_sha256"] == p0.RUNNER_SHA256
    assert first["generations"][CHILD]["calibration_sha256"] == p0.CALIBRATION_SHA256
    assert first["generations"][CHILD]["parent"] == PARENT
    assert len(first["generations"]) == 10 and len(first["certificates"]) == 3
    assert sum(row["file_count"] for row in first["generations"].values()) == 68
    complete = p0.ARCHIVE_DIR.is_dir() and p0.C3_V5_ARCHIVE_DIR.is_dir()
    assert first["archive_custody_verified"] is complete
    if complete:
        assert first["verified_file_count"] == 68
    for cert in first["certificates"].values():
        path = p0.PILOT_DIR / "certificates" / cert["file"]
        assert cert["file_sha256"] == before[path]
        assert cert["certificate_sha256"] == json.loads(path.read_bytes())["certificate_sha256"]
    assert first["L1"] == dict(original_acquisition_status="partial", total_raw_frames=248,
                               offline_certified=True, certificate="c3_v1_l1_cert_v1.json")
    assert first["L2"] == dict(original_gate_passed=False, qualified_reference=None)
    assert first["L3"]["authorized_illumination"] == "B255" and first["L3"]["l3_qualified"]
    assert not any(first[k] for k in ("l2_ready", "c3_v3_entry_check_passed", "paired_timing_acquired",
                                      "l4_full_complete", "qualified_for_p1"))
    assert first["status"] == "interrupted" and first["acquisition_status"] == "partial"
    assert first["l4a_status"] == "incomplete" and first["washout_s"] is None
    assert first["reset_design"] == "pending_review" and first["engineering_data_eligible"]
    assert first["calibration_status"] == "engineering_only"
    assert first["global_gross_reserved"] == 1000 and first["remaining_p0_gross"] == 0
    assert first["effective_gross_reserved"] == 880 and first["provider_reset_refunded_credits"] == 120
    assert first["global_net_spent"] == 516 and first["wallet_balance_reference"] == 484
    closure.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="Refusing to replace"):
        publish_closure(copy_evidence)
    assert closure.read_bytes() == b"conflict"
    assert _hashes() == before


@local_evidence
@pytest.mark.parametrize("fault", ["raw", "missing_parent", "duplicate", "missing_generation",
                                   "status", "ledger", "certificate", "manifest"])
def test_reject_corrupt_evidence(copy_evidence, fault):
    root = copy_evidence
    path = root / REGISTRY
    data = json.loads(path.read_bytes())
    entries = data["generations"]
    parent = next(k for k in entries if Path(k).name == PARENT)
    if fault == "raw":
        path = root / CHILD / "0001_L4A.csv"
        path.write_bytes(path.read_bytes() + b"!")
    elif fault == "missing_parent":
        (root / PARENT).rename(root / "missing")
    elif fault == "status":
        path = root / PARENT / "pilot_calibration.json"
        path.write_bytes(path.read_bytes().replace(b'"status": "complete"', b'"status": "partial"', 1))
    elif fault == "certificate":
        (root / "certificates/c3_v1_l1_cert_v1.json").write_bytes(b"{}")
    elif fault == "manifest":
        (root / "live_lt_aeon_dlpv_dc_v1/pilot_custody_manifest.json").write_bytes(b"{}")
    else:
        if fault == "duplicate":
            entries["different/" + PARENT] = entries[parent]
        elif fault == "missing_generation":
            del entries[parent]
        else:
            data["global_net_spent"] += 1
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        p0.build_p0_closure(root)


@local_evidence
def test_missing_archive_is_explicit_and_bad_mirror_is_rejected(tmp_path):
    absent = tmp_path / "absent"
    unverified = p0.build_p0_closure(archive_dir=absent, c3_v5_archive_dir=absent)
    assert unverified["archive_custody_verified"] is False and unverified["verified_file_count"] == 0
    assert unverified["archive_verification_status"] == "unverified_missing_archive"
    assert unverified["manifest_file_count"] == 68
    mirror = tmp_path / "mirror"
    shutil.copytree(p0.PILOT_DIR / CHILD, mirror / CHILD)
    shutil.copyfile(p0.PILOT_DIR / REGISTRY, mirror / REGISTRY)
    assert p0.build_p0_closure(archive_dir=absent, c3_v5_archive_dir=mirror)["verified_file_count"] == 6
    (mirror / CHILD / "events.jsonl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Archive mismatch"):
        p0.build_p0_closure(c3_v5_archive_dir=mirror)
    with pytest.raises(ValueError, match="separate archive"):
        p0.build_p0_closure(c3_v5_archive_dir=p0.PILOT_DIR)


def test_inactive_p1_ledger_has_no_spending_path():
    ledger = p0.build_inactive_p1_ledger()
    assert ledger["status"] == "inactive" and ledger["wallet_balance_reference"] == 484
    assert ledger["authorized_reservations"] == ledger["max_gross_credits"] == 0
    assert not ledger["wallet_balance_grants_spending_authority"] and not ledger["p0_gross_transfer_allowed"]
    p0.validate_inactive_p1_ledger(ledger)
    for key, value in (("status", "active"), ("authorized_reservations", 1), ("max_gross_credits", 484),
                       ("p0_gross_transfer_allowed", True), ("wallet_balance_grants_spending_authority", True)):
        with pytest.raises(ValueError):
            p0.validate_inactive_p1_ledger({**ledger, key: value})
    with pytest.raises(ValueError):
        p0.validate_inactive_p1_ledger(ledger, reservation=1)
    with pytest.raises(ValueError):
        p0.validate_inactive_p1_ledger(ledger, p0_gross_transfer=120)


@local_evidence
def test_fourth_request_exact_reconstruction_and_wait_pricing():
    before = _hashes()
    prices = p0.price_wait_variants()
    original = prices["original"]
    assert original["operations_sha256"] == "ba95d665e1331700934d7b333d8aa284817ae17ddd0e7e61b6333c0dda6e7a5a"
    assert original["plan_digest"] == "131ad786bee60eb13b5fbdc2643bcd61edfc2abd388f27593c4a462a30a28444"
    assert original["attribution"] == "unattributed_provider_error"
    for name, count, waits, seconds, positions in (
        ("original", 147, 6, 5.5, [20, 27, 60, 86, 119, 145]),
        ("split_500ms_waits", 152, 11, 5.5, [20, 27, 28, 61, 62, 88, 89, 122, 123, 149, 150]),
        ("no_recovery_waits", 142, 1, .5, [20]),
        ("zero_waits", 141, 0, 0., []),
    ):
        row = prices[name]
        assert row["planned_frames"] == 46 and row["measure_count"] == 21 and row["set_count"] == 120
        assert row["operation_count"] == count and row["wait_count"] == waits
        assert row["hot_challenge_altered"] is (name == "zero_waits")
        assert row["programmed_wait_s"] == seconds and row["travel_deg"] == pytest.approx(810.675)
        assert row["baseline_s"] == pytest.approx(26.0952558454863 + seconds - 5.5, abs=1e-11)
        assert row["stressed_s"] == pytest.approx(28.410598849354116 + seconds - 5.5, abs=1e-11)
        request, = row["requests"]
        assert request["wait_operation_indices"] == positions
        assert [w["first_return_row"] for w in request["score_windows"]] == [5, 16, 24, 35, 43]
        assert [i for i, w in enumerate(request["wire"]) if w.startswith("MSR,")] == [
            r["operation"] for r in request["response_indices"]]
        assert request["final_motor_positions"] == dict(pol_1=-1.9125, pol_2=0)
    singles = prices["five_single_history_splits"]
    requests = singles["requests"]
    assert len(requests) == 5 and singles["inter_history_timing_changed"]
    assert [r["planned_frames"] for r in requests] == [8, 11, 8, 11, 8]
    assert [r["score_windows"][0]["first_return_row"] for r in requests] == [5, 8, 5, 8, 5]
    assert [op for r in requests for op in r["wire"]] == original["requests"][0]["wire"]
    assert singles["baseline_s"] - original["baseline_s"] == pytest.approx(4 * 4.48349292103012)
    assert singles["stressed_s"] - original["stressed_s"] == pytest.approx(24.)
    assert _hashes() == before
