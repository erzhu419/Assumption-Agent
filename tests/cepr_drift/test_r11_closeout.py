"""Offline replay coverage and read-only archive verification."""
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from cepr_drift import preflight as pf
from scripts.cepr_drift import verify_r11_closeout as verify


def test_complete_competition_receipt():
    manifest = json.loads(verify.OUTPUT.read_bytes())
    replay = manifest["replay"]
    by_arm = replay["by_arm"]
    assert set(by_arm) == {*pf.ACTIVE_ARMS, *pf.ACTIVE_ABLATIONS, verify.arms.FORCED_INDEXED}
    assert len(by_arm) == 24 and replay["divergences"] == []
    for arm, entry in by_arm.items():
        assert entry["forks"] == (108 if arm == "native_2B" else 216)
        assert entry["decisions"] == entry["forks"] * 4
        assert entry["different"] == 0
    for field, n in (("forks", 5076), ("transitions", 71354), ("decisions", 20304)):
        assert replay[field] == sum(row[field] for row in by_arm.values()) == n
    other = set(by_arm) - set(verify.EXACT) - set(verify.AUDIT)
    assert len(other) == 18
    assert sum(by_arm[a]["transitions"] for a in other) == 52670
    assert sum(by_arm[a]["oracle"] for a in verify.EXACT) == 648
    assert sum(by_arm[a]["decisions"] for a in verify.AUDIT) == 4320


def test_native_dispatch_requires_paid_support_and_matching_confirmation():
    withdrawn = pf.PublicSourceRecord("R", "1", "withdrawn", None, "proof")
    proof = pf.SupportProof("p", "familiar", "lane", "old", (("R", "1"),))
    entry = pf.BankEntry("lane", "digest", 0, (), (), (proof,), ())
    bank = SimpleNamespace(entries=(entry,))
    records = dict(sources=[replace(withdrawn, status="active")], hypotheses=pf.HypothesisSet((1, 2), False),
                   candidate_rules=[dict(consumer_id="dispatch", bundle_sha256="lane",
                                         scope_hash="new", model_ids=[1])],
                   model_predictions={"S": {"branches": [("ok", [1]), ("other", [2])]}})
    receipts = []
    choose = verify.native_hook(bank, records, withdrawn, receipts)
    request = dict(request_id="D", successor_kind="masked", consumer_id="dispatch")
    assert not choose(dict(request, consumer_id="familiar")).execution_authorized
    reading = pf.ObservationReceipt("key", 0, "S", "request", "ok", (), 1, 56, "proof", "before", "after")
    confirmation = pf.ConfirmationReceipt("key2", "lane", "new", True, "ok", 56, 1, "proof", "after")
    receipts.append(confirmation)
    assert not choose(request).execution_authorized
    receipts[:] = [reading]
    assert not choose(request).execution_authorized
    receipts.append(replace(confirmation, scope_hash="wrong"))
    assert not choose(request).execution_authorized
    receipts[-1] = confirmation
    decision = choose(request)
    assert decision.execution_authorized and decision.used_native_solver
    assert (decision.artifact_hash, decision.scope_hash) == ("lane", "new")
    receipts[0] = replace(reading, response_code="other")
    assert not choose(request).execution_authorized


def test_warehouse_requotes_and_reserves_confirmation_and_return():
    template = pf.Action("S", "acquire", {"confirmation_steps": 3, "return_steps": 1}, 1, 56)
    records = dict(transit_steps={"A": {"S": 2}},
                   model_predictions={"S": {"branches": [("x", [1]), ("y", [2])]}})
    state = SimpleNamespace(budget=pf.PublicBudget(4, 1, 6, 0, 336, 30.),
                            hypotheses=pf.HypothesisSet((2,), False))
    (action,), predictions = verify.public_actions([template], records, state, ["A"])
    assert action == pf.Action("S", "acquire", template.payload, 2, 112)
    assert predictions["S"].branches == (("y", (2,)),)
    state.budget = replace(state.budget, steps_left=5)
    assert verify.public_actions([template], records, state, ["A"]) == ((), {})


@pytest.fixture
def archive(tmp_path, monkeypatch):
    output = tmp_path / "reference.json"
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    monkeypatch.setattr(verify, "OUTPUT", output)
    monkeypatch.setattr(verify, "reconstruct", lambda: dict(replay={"divergences": []}, reconstruction={}))
    return output, output.with_suffix(".sha256")


def test_manifest_roundtrip_and_verbatim_receipt(archive, capsys):
    output, checksum = archive
    verify.main(["--write-manifest"])
    capsys.readouterr()
    data = output.read_bytes()
    assert checksum.read_text() == f"{sha256(data).hexdigest()}  reference.json\n"
    stamp = output.stat().st_mtime_ns, checksum.stat().st_mtime_ns
    verify.main([])
    assert (output.stat().st_mtime_ns, checksum.stat().st_mtime_ns) == stamp
    receipt = json.loads(data)["reconstruction"]["isolated_verification"]
    assert receipt == {"command": verify.archive.CLEAN_COMMAND, "stdout": capsys.readouterr().out}


@pytest.mark.parametrize("option", ["--w", "--write"])
def test_abbreviated_write_option_rejected_before_staging(archive, monkeypatch, option):
    def reject_staging(*args, **kwargs):
        pytest.fail("abbreviated option reached manifest staging")

    monkeypatch.setattr(verify, "NamedTemporaryFile", reject_staging)
    with pytest.raises(SystemExit) as exc:
        verify.main([option])
    assert exc.value.code == 2
    assert not any(path.exists() for path in archive)


@pytest.mark.parametrize("drift", ["missing", "bytes", "checksum"])
def test_read_only_default_rejects_drift_without_repair(archive, drift):
    output, checksum = archive
    if drift != "missing":
        verify.main(["--write-manifest"])
        target = output if drift == "bytes" else checksum
        target.write_bytes(target.read_bytes() + b" ")
    before = {p: p.read_bytes() for p in output.parent.iterdir()}
    with pytest.raises(ValueError, match="archive manifest drift"):
        verify.main([])
    assert {p: p.read_bytes() for p in output.parent.iterdir()} == before


def test_divergence_precedes_any_manifest_write(archive, monkeypatch):
    output, checksum = archive
    output.write_bytes(b"original")
    checksum.write_bytes(b"original checksum")
    monkeypatch.setattr(verify, "reconstruct",
                        lambda: dict(replay={"divergences": [{"arm": "fixed_acquisition"}]}, reconstruction={}))
    with pytest.raises(ValueError, match="replay divergences.*fixed_acquisition"):
        verify.main(["--write-manifest"])
    assert output.read_bytes() == b"original" and checksum.read_bytes() == b"original checksum"


@pytest.mark.parametrize("existing_checksum", [True, False])
def test_failed_manifest_replace_preserves_reference_pair(archive, monkeypatch, existing_checksum):
    output, checksum = archive
    output.write_bytes(b"original")
    if existing_checksum:
        checksum.write_bytes(b"old checksum")
    before = {p: p.read_bytes() for p in output.parent.iterdir()}
    atomic_replace = verify.os.replace

    def fail_publication(source, destination):
        if destination == output:
            raise OSError("publication failed")
        atomic_replace(source, destination)

    monkeypatch.setattr(verify.os, "replace", fail_publication)
    with pytest.raises(OSError, match="publication failed"):
        verify.main(["--write-manifest"])
    assert {p: p.read_bytes() for p in output.parent.iterdir()} == before
