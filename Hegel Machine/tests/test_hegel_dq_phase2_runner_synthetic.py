"""No external inputs. Generate all release bytes, including the prior CSVs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shlex
import stat
import sys
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from hegel_machine.hegel_dq import phase2_custodian as custody
    from hegel_machine.hegel_dq import phase2_external_runner as runner
    from hegel_machine.hegel_dq import phase2_track_c as capacity
    from hegel_machine.hegel_dq import phase2_track_s as replay
finally:
    sys.path.pop(0)


CELLS = capacity.SOURCE_CELLS + capacity.AMBIENT_CELLS + capacity.HOT_CELLS
PROTOCOL = Path(__file__).resolve().parents[1] / "docs/hegel_dq/PREREGISTRATION_PHASE2_EXTERNAL.md"
W, L, CHANGES, WALKS = custody.ALLOWED_ETH_DATASETS


def test_public_manifest_matches_protocol():
    protocol = PROTOCOL.read_text()
    assert set(runner.SOURCE_URLS) == {*custody.CAMBRIDGE_SHA256, *custody.ALLOWED_ETH_DATASETS}
    assert set(runner.PUBLISHED_ETH_MD5) == set(custody.ALLOWED_ETH_DATASETS)
    for dataset, url in runner.SOURCE_URLS.items():
        digest = runner.PUBLISHED_ETH_MD5.get(dataset) or custody.CAMBRIDGE_SHA256[dataset]
        assert any(
            url in line and digest in line and dataset in line for line in protocol.splitlines()
        )
    assert runner.ETH_CATALOGUE_REVISION in protocol and runner._COMMAND in protocol


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def _wind(load=0.3, osr=4, n=2):
    rows = []
    for impulse in range(n):
        hatch = 35 if impulse % 2 else 10
        for i in range(50):
            rows.append(
                dict(
                    timestamp=(impulse * 50 + i) / 100,
                    counter=i,
                    flag=int(i == 0),
                    intervention=int(i == 0),
                    load_in=0.8 if i < 3 else 0.2,
                    hatch=hatch,
                    load_out=load,
                    osr_downwind=osr,
                    pressure_downwind=1000 + i / 10 + hatch / 5 + load,
                    pressure_ambient=1000,
                    rpm_out=1000 * load + i,
                )
            )
    return rows


def _light():
    rows = []
    for size in (1, 2):
        for red in range(0, 250, 12):
            for j in range(2):
                rows.append(
                    dict(
                        timestamp=len(rows) / 10,
                        red=red,
                        green=0,
                        blue=0,
                        ir_1=10 + red * size + j,
                        diode_ir_1=size,
                        t_ir_1=8,
                        current=red / 10 + j / 100,
                        v_c=5,
                        osr_c=4,
                        pol_1=30,
                        pol_2=15,
                        camera=0,
                        t_vis_1=3,
                        diode_vis_1=2,
                        l_11=1,
                        l_32=0,
                    )
                )
    return rows


def _eth():
    walks = _light()[:5]
    walks[2]["green"] = 25
    return {
        W: _zip(
            {
                "data/b.csv": _csv(_wind(0.5, 8, 20)),
                "data/a.csv": _csv(_wind(n=20)),
                "__MACOSX/foo.csv": b"ignored",
                "notes.txt": b"synthetic",
            }
        ),
        L: _zip({"other.csv": b"unselected", "lt_test_v1/ir_sensors.csv": _csv(_light())}),
        CHANGES: _zip({"experiment.csv": _csv(_wind())}),
        WALKS: _zip({"lt_walks_v1/actuators_white.csv": _csv(walks)}),
    }


def _cambridge(*, first=1, sequential=False, summary=False, half=False, n=2):
    eis = {"other/state.txt": b"not State V"}
    cap = {"metadata.txt": b"synthetic"}
    for j, cell in enumerate(CELLS):
        spectra = ["\ufeff freq/Hz \t Re(Z)/Ohm\t -Im(Z)/Ohm \t cycle number "]
        cycling = [
            (
                "cycle number   Capacity/mA.h"
                if summary
                else "time/s\tox/red\tQ discharge/mA.h\t"
                + ("half cycle" if half else "cycle number")
            )
        ]
        for i in range(n + 1):
            cycle = first + 2 * i
            if i:
                z = (
                    0.03
                    + j / 10000
                    + i / 100000
                    + 0.1 / (1 + (2j * np.pi * capacity.GRID_HZ) ** 0.8)
                )
                for freq, impedance in zip(capacity.GRID_HZ, z, strict=True):
                    spectra.append(
                        f"{freq}\t{impedance.real}\t{-impedance.imag}\t{i if sequential else cycle-1}"
                    )
            if summary:
                cycling.append(f"{cycle}  {100 - i}")
                continue
            for t in range(cycle if not half or i == 0 else cycle - 1, cycle + 1):
                a, b = (2 * t - 2, 2 * t - 1) if half else (t, t)
                cycling.extend(
                    [f"{t*3}\t1\t0\t{a}", f"{t*3+1}\t0\t150\t{b}", f"{t*3+2}\t0\t{100-i}\t{b}"]
                )
        eis[f"EIS/EIS_state_V_{cell}.txt"] = "\n".join(spectra)
        cap[f"cap/Data_Capacity_{cell}.txt"] = "\n".join(cycling)
    return eis, cap


@pytest.fixture(autouse=True)
def isolation(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("real network access is forbidden")

    monkeypatch.setattr(runner, "_fetch", no_network)
    monkeypatch.setattr(custody, "_CAMBRIDGE_DIR", tmp_path / "cambridge_eis")
    monkeypatch.setattr(custody, "_GRANTS", {})
    monkeypatch.setenv("HEGEL_DQ_REGISTRATION_KEY", "ac" * 32)
    monkeypatch.setenv("HEGEL_DQ_REGISTRY_ROOT", str(tmp_path / "registry"))
    monkeypatch.setenv("PYBAMM_DISABLE_TELEMETRY", "true")


def _verbose_transcript(nodes, root=runner._ROOT / "Hegel Machine"):
    count = len(nodes)
    progress = "".join(
        f"Hegel Machine/{node} PASSED [{100 * i // count:3}%]\n" for i, node in enumerate(nodes, 1)
    )
    return (
        f"=== test session starts ===\nrootdir: {root}\nconfigfile: pyproject.toml\n"
        f"collecting ... collected {count} items\n\n{progress}\n=== {count} passed in 0.24s ===\n"
    )


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    # Supply the clean registration checkout as fixture metadata. No commits,
    # staging or modifications to the real index. Hash actual code and exercise
    # the real ancestry, environment, manifest, HMAC, lock and release checks.
    git = custody._git

    def fixture_git(root, *args):
        if args[0] == "status":
            return ""
        return git(root, *args)

    monkeypatch.setattr(custody, "_git", fixture_git)
    receipt = tmp_path / "registration_receipt.json"
    output = tmp_path / "confirmation.json"
    command = shlex.split(runner._COMMAND)
    for option, value in (("--receipt", receipt), ("--output", output)):
        command[command.index(option) + 1] = str(value)
    monkeypatch.setattr(runner, "_COMMAND", shlex.join(command))
    log = tmp_path / "synthetic.log"
    log.write_text(_verbose_transcript(custody._synthetic_nodeids()))
    metadata = tmp_path / "chronology.json"
    metadata.write_text(
        json.dumps(
            dict(
                provenance="synthetic postconditioning schedule",
                cycle_ids_reset=True,
                discharge_definition="terminal_discharge_capacity",
            )
        )
    )
    register = [
        "--register-only",
        "--receipt",
        str(receipt),
        "--protocol",
        str(PROTOCOL),
        "--synthetic-log",
        str(log),
        "--cambridge-metadata",
        str(metadata),
    ]
    execute = [
        "--execute-preregistered-one-shot",
        "--receipt",
        str(receipt),
        "--output",
        str(output),
        "--staging-dir",
        str(tmp_path / "staged"),
    ]
    return SimpleNamespace(
        receipt=receipt,
        output=output,
        log=log,
        register=register,
        execute=execute,
        metadata=metadata,
    )


def _register_cambridge(cli, monkeypatch, tables):
    blobs = dict(zip(("EIS_data.zip", "Capacity_data.zip"), map(_zip, tables), strict=True))
    pins = {k: hashlib.sha256(b).hexdigest() for k, b in blobs.items()}
    monkeypatch.setattr(custody, "CAMBRIDGE_SHA256", pins)
    # Registration must even work when the staged ZIPs do not yet exist.
    runner.main(cli.register)
    custody._CAMBRIDGE_DIR.mkdir()
    for name, data in blobs.items():
        (custody._CAMBRIDGE_DIR / name).write_bytes(data)
    return pins


@pytest.fixture
def releases(checkout, tmp_path, monkeypatch):
    blobs = _eth()
    by_url = {runner.SOURCE_URLS[name]: value for name, value in blobs.items()}
    calls = []

    def fetch(url):
        calls.append(url)
        return by_url[url]

    monkeypatch.setattr(runner, "_fetch", fetch)
    # Generated bytes cannot share the public digests. Change only the fixture
    # pins, retaining the real digest comparisons and byte-for-byte verification.
    monkeypatch.setattr(
        runner,
        "PUBLISHED_ETH_MD5",
        {k: hashlib.md5(b, usedforsecurity=False).hexdigest() for k, b in blobs.items()},
    )
    root = tmp_path / "causal_chamber"
    for dataset, n in (
        ("lt_malus_v1", 12),
        ("lt_validate_v1", 29),
        ("lt_interventions_standard_v1", 59),
    ):
        directory = root / dataset
        directory.mkdir(parents=True)
        for i in range(n):
            (directory / f"{i}.csv").write_text(f"fake\n{dataset}{i}\n")
    pins = _register_cambridge(checkout, monkeypatch, _cambridge())
    assert not calls
    checkout.calls, checkout.blobs, checkout.by_url, checkout.pins = calls, blobs, by_url, pins
    return checkout


def test_synthetic_one_shot_and_replay_lock(releases, tmp_path):
    cli = releases
    registration = json.loads(cli.receipt.read_bytes())
    assert registration["cambridge_sha256"] == cli.pins
    assert registration["source_urls"] == runner.SOURCE_URLS
    assert any(p.endswith("/phase2_external_runner.py") for p in registration["code_sha256"])
    runner.main(cli.execute)
    checksum = Path(f"{cli.output}.sha256")
    for path in (cli.receipt, cli.output, checksum, tmp_path / "one_shot_lock"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o400
    data = cli.output.read_bytes()
    assert checksum.read_text().strip() == hashlib.sha256(data).hexdigest()
    report = json.loads(data)
    assert report["live_llm_calls_spent"] == 0 and report["registration"] == registration
    assert cli.calls == [runner.SOURCE_URLS[k] for k in custody.ALLOWED_ETH_DATASETS]
    assert len(report["phase0_csv_sha256"]) == 100
    assert len(report["cambridge"]["extracted_sha256"]) == 26
    for name, blob in cli.blobs.items():
        audit = report["eth"][name]
        assert audit["raw"]["sha256"] == audit["pin"]["sha256"] == hashlib.sha256(blob).hexdigest()
        assert audit["raw"]["md5"] == runner.PUBLISHED_ETH_MD5[name]
        assert all(audit["pin"]["checks"].values())
        assert (tmp_path / "staged" / f"{name}.zip").read_bytes() == blob
    tracks = report["tracks"]
    assert set(tracks) == {"W", "L1", "L2", "C", "S"}
    assert tracks["W"]["partition"]["test"] == 2 and tracks["W"]["prefix_invariant"]
    assert isinstance(tracks["W"]["gamma"], float)
    assert tracks["L1"]["prefix_verified"] and len(tracks["L2"]["cells"]) == 24
    assert len(tracks["C"]["rows"]) == 16 and tracks["C"]["prefix_verified"]
    for name in ("W", "L1", "L2"):
        track = tracks[name]
        assert runner.CommitmentLedger.verify_entries(track["ledger"], track["commitment_hash"])
    assert all(v["passed"] for v in report["ancillary"].values())
    assert report["ancillary"]["L"]["receipts"][0]["index"] == 2
    assert set(report["ancillary"]) == {"W", "L"}
    native = tracks["S"]["native_replay"]
    assert native["passed"] and not native["failures"]
    counts = native["events_by_track"]
    assert counts["W"]["read"] == 16 + 8 and counts["C"]["invalidate"] == 8
    heads = {name: tracks[name]["commitment_hash"] for name in ("W", "L1", "L2")}
    for name in heads:
        issues = [row for row in native["events"][name] if row["event"] == "issue"]
        entries = [dict(row["commitment"], hash=row["receipt_id"]) for row in issues]
        assert entries == tracks[name]["ledger"]
    assert replay.audit_native_replay(
        [
            *native["events"]["W"],
            *native["events"]["L1"],
            *native["events"]["L2"],
            *tracks["C"]["native_events"],
        ],
        expected_log_sha256=native["event_log_sha256"],
        expected_ledger_heads=heads,
    )["passed"]
    for name in ("W", "L1", "L2", "C"):
        events = tracks["C"]["native_events"] if name == "C" else native["events"][name]
        assert replay.audit_native_replay(events)["passed"]
        issue = next(row for row in events if row["event"] == "issue")
        issue["action"] = "disagrees"
        assert not replay.audit_native_replay(events)["passed"]
    assert counts["L"]["threshold_changes"] == sum(
        sum(panel["changes"]) for cell in tracks["L2"]["cells"] for panel in cell["panels"]
    )
    nonlinear = tracks["S"]["cambridge_nonlinear"]
    assert set(nonlinear["fit_log"]) == set(CELLS)
    assert nonlinear["fit_attempts"] == 72 and not nonlinear["failed_fits"]
    assert set(nonlinear["median_seconds"]) == set(replay.DEMANDS)
    dfn = tracks["S"]["dfn_portability"]
    assert dfn["Chen2020"]["exposure"] == "v2_holdout" and dfn["Chen2020"]["dfn_calls"] > 0
    assert dfn["Marquis2019"]["exposure"] == "newly_evaluated_after_exposure_check"
    with pytest.raises(custody.CustodyViolationError, match="One-shot"):
        runner.main(cli.execute)
    assert cli.output.read_bytes() == data and len(cli.calls) == 4


@pytest.fixture
def fast_secondary(monkeypatch):
    # The complete one-shot test above runs the full nonlinear and DFN replays.
    monkeypatch.setattr(replay, "run_track_s_dfn_portability", lambda: {"executed": True})
    monkeypatch.setattr(
        replay, "run_track_s_cambridge_nonlinear", lambda *a, **kw: {"executed": True}
    )


def _confirmation(cli):
    runner.main(cli.execute)
    assert stat.S_IMODE(cli.output.stat().st_mode) == 0o400
    data = cli.output.read_bytes()
    assert Path(f"{cli.output}.sha256").read_text().strip() == hashlib.sha256(data).hexdigest()
    return json.loads(data)


def test_format_correction_has_independent_one_shot_and_preserves_initial_run(
    releases, tmp_path, fast_secondary
):
    initial = _confirmation(releases)
    original = initial["registration"]
    assert original["registry_id"] == runner._REGISTRY == "HEGEL-DQ-PHASE2-EXTERNAL-20261218"
    assert original["scoring_command"] == runner._COMMAND
    assert "format_correction_tag" not in initial and "initial_disposition_sha256" not in initial
    protected = [
        releases.receipt,
        releases.output,
        Path(f"{releases.output}.sha256"),
        Path(original["registry_lock"]),
        Path(original["one_shot_lock"]),
    ]
    snapshot = {path: path.read_bytes() for path in protected}

    receipt = tmp_path / "correction fc1" / "registration_receipt.json"
    output = receipt.parent / "phase2_external_confirmation_report.json"
    register = releases.register + ["--format-correction", "fc1"]
    register[register.index("--receipt") + 1] = str(receipt)
    with pytest.raises(SystemExit):
        runner.main([*register, "--output", str(output)])
    runner.main(register)
    registration = json.loads(receipt.read_bytes())
    assert registration["registry_id"] == runner._REGISTRY + "-FC1"
    registry_lock = Path(registration["registry_lock"])
    local_lock = Path(registration["one_shot_lock"])
    assert registry_lock != Path(original["registry_lock"])
    assert local_lock == receipt.parent / "one_shot_lock"
    execute = [
        "--execute-preregistered-one-shot",
        "--format-correction",
        "fc1",
        "--receipt",
        str(receipt),
        "--output",
        str(output),
    ]
    command = shlex.split(runner._COMMAND)
    prefix = command[: command.index(execute[0])]
    assert shlex.split(registration["scoring_command"]) == prefix + execute
    with pytest.raises(custody.CustodyViolationError, match="scoring paths"):
        runner.main([*execute[:-1], str(tmp_path / "other.json")])
    with pytest.raises(custody.CustodyViolationError, match="Scoring command mismatch"):
        runner.main([*execute[:2], "fc2", *execute[3:]])
    assert not registry_lock.exists() and not local_lock.exists() and len(releases.calls) == 4

    report = _confirmation(SimpleNamespace(execute=execute, output=output))
    assert report["registration"] == registration and report["live_llm_calls_spent"] == 0
    assert report["format_correction_tag"] == "fc1"
    assert report["initial_disposition_sha256"] == (
        "efacbe17fd12f4c5fffbc76dab50e5333161b932aca613c35f1d4456b6c0c128"
    )
    for lock in (registry_lock, local_lock):
        reservation = json.loads(lock.read_bytes())
        assert reservation["registration"] == registration["signature_hmac_sha256"]
    with pytest.raises(custody.CustodyViolationError, match="One-shot output"):
        runner.main(execute)
    # A fresh output directory still cannot reuse the consumed correction tag.
    register[register.index("--receipt") + 1] = str(tmp_path / "retry" / receipt.name)
    with pytest.raises(custody.CustodyViolationError, match="already reserved or completed"):
        runner.main(register)
    assert releases.calls == [runner.SOURCE_URLS[k] for k in custody.ALLOWED_ETH_DATASETS] * 2
    assert {path: path.read_bytes() for path in protected} == snapshot


@pytest.mark.parametrize("tag", ["", "FC1", "a/b", "a b", "a" * 17])
def test_format_correction_rejects_invalid_tag(checkout, tag):
    with pytest.raises(SystemExit) as error:
        runner.main([*checkout.register, "--format-correction", tag])
    assert error.value.code == 2 and not checkout.receipt.exists()


@pytest.mark.parametrize(
    "tamper", ["setting_used", "dwell", "delete_reads", "rehash", "rehash_tail"]
)
def test_native_replay_rejects_modified_l2_projection(
    releases, fast_secondary, monkeypatch, tamper
):
    project = runner._native_events

    def modified(name, result):
        rows = project(name, result)
        if name != "L2":
            return rows
        if tamper == "delete_reads":
            return [row for row in rows if row["event"] != "read"]
        if tamper == "dwell":
            next(row for row in rows if row["event"] == "read")["dwell"] = 999
        elif tamper == "setting_used":
            for row in rows:
                if row["event"] == "update":
                    row["setting_used"] = not row["setting_used"]
        else:
            # Change an arm consistently in the issue, update, and local receipt.
            # An interior rewrite breaks the next link. A tail rewrite leaves
            # every link intact and must fail against the original ledger head.
            issues = [r for r in rows if r["event"] == "issue" and isinstance(r["action"], dict)]
            issue = issues[-1 if tamper == "rehash_tail" else 0]
            old = issue["receipt_id"]
            after = 0 if issue["action"]["always"][0] == 1 else 1
            issue["action"]["always"][0] = issue["commitment"]["action"]["always"][0] = after
            new = hashlib.sha256(replay._canonical(issue["commitment"])).hexdigest()
            for row in rows:
                if row.get("receipt_id") == old:
                    row["receipt_id"] = new
                    if row["event"] == "update" and row["dwell"] == 0:
                        row["after"] = after
        return rows

    monkeypatch.setattr(runner, "_native_events", modified)
    audit = _confirmation(releases)["tracks"]["S"]["native_replay"]
    assert not audit["missing_tracks"]
    assert audit["passed"] is False and audit["receipt_violations"] > 0
    if tamper == "rehash_tail":
        assert replay.audit_native_replay(audit["events"]["L2"])["passed"]


def test_md5_conflict_consumes_lock_before_zip_access(releases, tmp_path, fast_secondary):
    releases.by_url[runner.SOURCE_URLS[W]] = b"not even a ZIP"
    report = _confirmation(releases)
    assert report["tracks"]["W"]["status"] == "checksum_conflict"
    assert "MD5" in report["eth"][W]["reason"] and "pin" not in report["eth"][W]
    assert report["tracks"]["S"]["native_replay"]["missing_tracks"] == ["W"]
    assert report["tracks"]["S"]["dfn_portability"]["executed"]
    assert report["tracks"]["S"]["cambridge_nonlinear"]["executed"]
    assert report["tracks"]["C"]["prefix_verified"] and report["tracks"]["L1"]["prefix_verified"]
    assert len(report["tracks"]["L2"]["cells"]) == 24
    assert all(r["passed"] for r in report["ancillary"].values())
    assert (tmp_path / f"one_shot_lock.{W}.raw.json").exists()
    with pytest.raises(custody.CustodyViolationError, match="One-shot"):
        runner.main(releases.execute)
    assert releases.calls == [runner.SOURCE_URLS[k] for k in custody.ALLOWED_ETH_DATASETS]


def test_prior_duplicate_in_ignored_csv_stops_before_scoring(releases, tmp_path, fast_secondary):
    (tmp_path / "causal_chamber/lt_malus_v1/0.csv").write_bytes(b"ignored")
    report = _confirmation(releases)
    assert "Phase 0 duplicate" in report["tracks"]["W"]["reason"]
    assert not report["eth"][W]["pin"]["checks"]["no_prior_duplicates"]
    assert report["tracks"]["C"]["prefix_verified"]


def test_phase0_single_row_overlap_stops_only_affected_release(releases, tmp_path, fast_secondary):
    # Rename physical identifiers, reorder fields and reformat a numeric value.
    row = dict(reversed(list(_wind(n=20)[813].items())))
    row.update(session_id="other", timestamp="8.130")
    (tmp_path / "causal_chamber/lt_validate_v1/15.csv").write_bytes(_csv([row]))
    report = _confirmation(releases)
    assert report["tracks"]["W"]["status"] == "failed"
    assert "duplicate record" in report["tracks"]["W"]["reason"]
    assert report["eth"][W]["pin"]["checks"]["no_prior_duplicates"] is False
    assert report["tracks"]["L1"]["prefix_verified"]


def test_fetch_scoring_and_cambridge_failures_are_independent(
    releases, monkeypatch, fast_secondary
):
    del releases.by_url[runner.SOURCE_URLS[W]]
    (custody._CAMBRIDGE_DIR / "EIS_data.zip").write_bytes(b"broken pin")

    def crash(records):
        raise RuntimeError("scoring crashed")

    monkeypatch.setattr(runner.light, "run_track_l1", crash)
    report = _confirmation(releases)
    tracks = report["tracks"]
    assert tracks["W"]["status"] == tracks["L1"]["status"] == "failed"
    assert "scoring crashed" in tracks["L1"]["reason"]
    assert len(tracks["L2"]["cells"]) == 24
    assert (
        tracks["C"]["status"] == tracks["S"]["cambridge_nonlinear"]["status"] == "checksum_conflict"
    )
    assert tracks["S"]["dfn_portability"]["executed"]
    assert report["ancillary"]["W"]["passed"] and not report["ancillary"]["L"]["passed"]


def test_unsupported_schema_and_secondary_crash_still_report(releases, monkeypatch, fast_secondary):
    bad = _zip({"ir_sensors.csv": _csv([{"red": 12}])})
    releases.by_url[runner.SOURCE_URLS[L]] = bad
    runner.PUBLISHED_ETH_MD5[L] = hashlib.md5(bad, usedforsecurity=False).hexdigest()

    def crash(*args, **kwargs):
        raise RuntimeError("nonlinear test failure")

    monkeypatch.setattr(replay, "run_track_s_cambridge_nonlinear", crash)
    report = _confirmation(releases)
    tracks = report["tracks"]
    assert tracks["L1"]["status"] == tracks["L2"]["status"] == "failed"
    assert not report["eth"][L]["pin"]["checks"]["schema"]
    assert tracks["W"]["prefix_invariant"] and tracks["C"]["prefix_verified"]
    assert tracks["S"]["cambridge_nonlinear"]["status"] == "failed"
    assert tracks["S"]["dfn_portability"]["executed"]


@pytest.mark.parametrize("option", ["--receipt", "--output"])
def test_actual_command_paths_checked_before_consuming_lock(releases, tmp_path, option):
    args = releases.execute.copy()
    args[args.index(option) + 1] = str(tmp_path / "other.json")
    with pytest.raises(custody.CustodyViolationError, match="scoring paths"):
        runner.main(args)
    assert not releases.calls and not (tmp_path / "one_shot_lock").exists()
    assert not (tmp_path / "registry").exists()


@pytest.mark.parametrize("collision", ["file", "dangling_symlink", "checksum"])
def test_existing_output_refused_before_issuing_grant(releases, tmp_path, monkeypatch, collision):
    output = releases.output
    if collision == "dangling_symlink":
        output.symlink_to(tmp_path / "absent")
    else:
        if collision == "checksum":
            output = Path(f"{output}.sha256")
        output.write_bytes(b"existing")

    def unexpected_grant(*args, **kwargs):
        pytest.fail("output collision reached token issuance")

    monkeypatch.setattr(custody, "issue_custodian_token", unexpected_grant)
    with pytest.raises(custody.CustodyViolationError, match="output already exists"):
        runner.main(releases.execute)
    assert not releases.calls and not (tmp_path / "one_shot_lock").exists()
    assert not (tmp_path / "registry").exists()
    if collision == "dangling_symlink":
        assert output.readlink() == tmp_path / "absent"
    else:
        assert output.read_bytes() == b"existing"


def test_unsupported_eth_keeps_negative_pin(releases, tmp_path):
    rows = _wind()
    rows[-1]["hatch"] = 3
    broken = _zip({"ambiguous.csv": _csv(rows)})
    releases.by_url[runner.SOURCE_URLS[W]] = broken
    runner.PUBLISHED_ETH_MD5[W] = hashlib.md5(broken, usedforsecurity=False).hexdigest()
    token = custody.issue_custodian_token(
        releases.receipt, runner._ROOT, execute_one_shot=True, requested_eth_datasets=[W]
    )
    result, audit = runner._release(token, W, set(runner._prior_csv_hashes().values()), None)
    assert result["status"] == "unsupported" and "hatch" in result["reason"]
    assert not audit["pin"]["supported"] and not audit["pin"]["checks"]["schema"]
    assert audit["pin"]["checks"]["no_prior_duplicates"]
    assert audit["pin"]["sha256"] == audit["raw"]["sha256"]
    assert audit["pin"] == json.loads((tmp_path / f"one_shot_lock.{W}.json").read_bytes())


@pytest.mark.parametrize("dataset", ["wt_pressure_control_v1", "lt_proximal_v1"])
def test_excluded_datasets_never_delivered(releases, dataset):
    with pytest.raises(custody.CustodyViolationError, match="Excluded"):
        custody.issue_custodian_token(
            releases.receipt, runner._ROOT, execute_one_shot=True, requested_eth_datasets=[dataset]
        )
    assert not releases.calls and not releases.receipt.with_name("one_shot_lock").exists()


def test_registration_refuses_missing_key_failure_and_dirty_checkout(checkout, monkeypatch):
    with monkeypatch.context() as patch:
        patch.delenv("HEGEL_DQ_REGISTRATION_KEY")
        with pytest.raises(custody.CustodyViolationError, match="key"):
            runner.main(checkout.register)
    valid = checkout.log.read_text()
    checkout.log.write_text("10 passed, 1 failed")
    with pytest.raises(custody.CustodyViolationError, match="transcript"):
        runner.main(checkout.register)
    checkout.log.write_text(valid)
    git = custody._git
    monkeypatch.setattr(
        custody,
        "_git",
        lambda root, *args: (
            " M phase2_external_runner.py" if args[0] == "status" else git(root, *args)
        ),
    )
    with pytest.raises(custody.CustodyViolationError, match="Dirty"):
        runner.main(checkout.register)
    assert not checkout.receipt.exists()


def test_registration_rejects_subset_and_repeated_verbose_nodeids(checkout):
    nodes = custody._synthetic_nodeids()
    valid = checkout.log.read_text()
    partial = "".join(
        f"Hegel Machine/tests/{name} {'.' * count}\n"
        for name, count in zip(custody._SUITES, (32, 32, 36), strict=True)
    )
    for invalid in (
        f"collected 100 items\n{partial}=== 100 passed in 1s ===",
        "\n".join(line for line in valid.splitlines() if f"{nodes[0]} PASSED" not in line),
        valid.replace(nodes[0] + " PASSED", nodes[1] + " PASSED"),
        valid.replace(f"Hegel Machine/{nodes[0]} PASSED", "tests/other.py::test_other PASSED"),
        valid.replace("Hegel Machine/tests/", "", 1),
        f"{nodes[0]} PASSED\n{valid}",
        valid.replace("Hegel Machine/", "tests/other.py::test_extra PASSED\nHegel Machine/", 1),
        valid.replace(f"rootdir: {runner._ROOT / 'Hegel Machine'}\n", ""),
    ):
        checkout.log.write_text(invalid)
        with pytest.raises(custody.CustodyViolationError, match="transcript"):
            runner.main(checkout.register)
        assert not checkout.receipt.exists()


@pytest.mark.parametrize("count", [212, None], ids=["original-212", "full-checkout"])
def test_registration_requires_verbose_repository_nodes_and_rootdir(monkeypatch, tmp_path, count):
    nodes = custody._synthetic_nodeids()
    if count is not None:
        # Reproduce the original item count without letting a count mismatch reject the fake.
        nodes = nodes[:count]
        assert len(nodes) == count
        monkeypatch.setattr(custody, "_synthetic_nodeids", lambda: nodes)
    foreign = tmp_path / "unrelated"
    unrelated = tuple(
        f"{node.partition('::')[0]}::test_standin_{i}" for i, node in enumerate(nodes)
    )
    counts = Counter(node.partition("::")[0] for node in nodes)
    dots = "".join(f"Hegel Machine/{name} {'.' * n}\n" for name, n in counts.items())
    for root in (foreign, runner._ROOT / "Hegel Machine"):
        for transcript in (
            f"=== test session starts ===\nrootdir: {root}\ncollected {len(nodes)} items\n\n"
            f"{dots}\n=== {len(nodes)} passed in 0.24s ===\n",
            _verbose_transcript(unrelated, root),
        ):
            with pytest.raises(custody.CustodyViolationError, match="transcript"):
                custody._check_transcript(transcript)
    with pytest.raises(custody.CustodyViolationError, match="transcript"):
        custody._check_transcript(_verbose_transcript(nodes, foreign))
    for root in (runner._ROOT, runner._ROOT / "Hegel Machine"):
        custody._check_transcript(_verbose_transcript(nodes, root))


def test_cambridge_grant_and_sha_checked_before_zip_access(releases):
    paths = [custody._CAMBRIDGE_DIR / k for k in releases.pins]
    with pytest.raises(custody.CustodyViolationError, match="token"):
        runner.decode_cambridge_zips_authorized(*paths, token=object())
    token = custody.issue_custodian_token(releases.receipt, runner._ROOT, execute_one_shot=True)
    paths[0].write_bytes(b"mismatch")
    with pytest.raises(custody.CustodyViolationError, match="SHA-256"):
        runner.decode_cambridge_zips_authorized(*paths, token=token)


def _decode(checkout, monkeypatch, tables):
    pins = _register_cambridge(checkout, monkeypatch, tables)
    token = custody.issue_custodian_token(checkout.receipt, runner._ROOT, execute_one_shot=True)
    paths = [custody._CAMBRIDGE_DIR / k for k in pins]
    result = runner.decode_cambridge_zips_authorized(*paths, token=token)
    with pytest.raises(custody.CustodyViolationError):
        runner.decode_cambridge_zips_authorized(*paths, token=token)
    return result


@pytest.mark.parametrize(
    "first,summary,half", [(1, False, False), (31, True, False), (1, False, True)]
)
def test_state_v_cycle_conventions_and_terminal_discharge(
    checkout, monkeypatch, first, summary, half
):
    metadata = json.loads(checkout.metadata.read_text())
    metadata["cycle_ids_reset"] = first == 1
    if summary:
        metadata["discharge_definition"] = "odd_cycle_discharge_capacity"
    checkout.metadata.write_text(json.dumps(metadata))
    result = _decode(
        checkout,
        monkeypatch,
        _cambridge(first=first, summary=summary, half=half),
    )
    assert result["status"] == "ok"
    for cell, record in result["cell_records"].items():
        assert list(record.visits) == [first + 1, first + 3]
        assert record.capacities == {first: 100, first + 2: 99, first + 4: 98}
        spectrum = record.spectra[first + 1]
        assert spectrum.imaginary_sign == -1 and spectrum.unit == "ohm"
        assert np.all(capacity.interpolate_spectrum(spectrum).imag < 0)
        log = result["audit"]["cells"][cell]
        assert log["mapping"] == "direct_even" and log["last_even_cycle"] == first + 3
        assert log["early_end_of_life"] is False


@pytest.mark.parametrize("first", [1, 31])
def test_sequential_eis_never_renumbered(checkout, monkeypatch, first):
    metadata = json.loads(checkout.metadata.read_text())
    metadata["cycle_ids_reset"] = first == 1
    checkout.metadata.write_text(json.dumps(metadata))
    result = _decode(checkout, monkeypatch, _cambridge(first=first, sequential=True))
    assert result["status"] == "unsupported" and len(result["diagnostics"]) == len(CELLS)
    for log in result["audit"]["cells"].values():
        assert log["eis"]["cycle_ids"] == [1, 2] and log["capacity"]["cycle_ids"][0] == first
        assert "freq/Hz" in log["eis"]["header"] and "ox/red" in log["capacity"]["header"]
        assert "mapping" not in log
    with pytest.raises(ValueError, match="origin"):
        runner._pair_cell("25C01", {1: object(), 2: object()}, {1: 100, 3: 90, 5: 80}, {})


@pytest.mark.parametrize("field", ["cycle_ids_reset", "discharge_definition"])
def test_cambridge_chronology_requires_explicit_registration(checkout, field):
    metadata = json.loads(checkout.metadata.read_text())
    del metadata[field]
    checkout.metadata.write_text(json.dumps(metadata))
    with pytest.raises(custody.CustodyViolationError, match="metadata"):
        runner.main(checkout.register)
    assert not checkout.receipt.exists()


@pytest.mark.parametrize("mode", ["reset", "definition"])
def test_cambridge_registered_meaning_must_match_columns(checkout, monkeypatch, mode):
    result = _decode(
        checkout,
        monkeypatch,
        _cambridge(first=31 if mode == "reset" else 1, summary=mode == "definition"),
    )
    assert result["status"] == "unsupported" and "conflict" in result["reason"]


@pytest.mark.parametrize(
    "key,member",
    [
        ("eis_member", "EIS/EIS_state_V_25C01.txt"),
        ("capacity_member", "cap/Data_Capacity_25C01.txt"),
    ],
)
def test_cambridge_registration_rejects_invalid_or_duplicate_members(checkout, key, member):
    metadata = json.loads(checkout.metadata.read_text())
    for invalid in (member, "./" + member, "", "  ", "../data.txt", "sub/../data.txt"):
        metadata["cells"] = {"25C01": {key: member}, "35C01": {key: invalid}}
        checkout.metadata.write_text(json.dumps(metadata))
        with pytest.raises(custody.CustodyViolationError, match=key):
            runner.main(checkout.register)
        assert not checkout.receipt.exists()


@pytest.mark.parametrize("key", ["eis_member", "capacity_member"])
@pytest.mark.parametrize("fault", ["missing", "ambiguous", "alias"])
def test_cambridge_signed_members_never_fall_back(checkout, monkeypatch, key, fault):
    eis, cap = _cambridge()
    tables, other = (
        (eis, "EIS/EIS_state_V_25C01.txt")
        if key == "eis_member"
        else (cap, "cap/Data_Capacity_25C01.txt")
    )
    # The default for 35C01 is still present. A basename in another directory
    # cannot satisfy an exact path, and a signed path can alias an implicit one.
    tables["other/custom.txt"] = tables[other]
    declared = "signed/custom.txt"
    if fault == "ambiguous":
        declared = "custom.txt"
        tables["second/custom.txt"] = tables[other]
    elif fault == "alias":
        declared = other
    metadata = json.loads(checkout.metadata.read_text())
    metadata["cells"] = {"35C01": {key: declared}}
    checkout.metadata.write_text(json.dumps(metadata))
    result = _decode(checkout, monkeypatch, (eis, cap))
    assert result["status"] == "unsupported" and "cell_records" not in result
    diagnostic = "duplicate resolved" if fault == "alias" else "missing or ambiguous"
    assert diagnostic in result["reason"]


def test_cambridge_reads_signed_exact_path_and_unique_basename(checkout, monkeypatch):
    eis, cap = _cambridge()
    extra_eis, extra_cap = _cambridge(n=3)
    eis["other/custom.txt"] = "wrong directory"
    eis["signed/custom.txt"] = extra_eis["EIS/EIS_state_V_35C01.txt"]
    cap["signed/Data_Capacity_25C09.txt"] = extra_cap["cap/Data_Capacity_35C01.txt"]
    metadata = json.loads(checkout.metadata.read_text())
    metadata["cells"] = {
        "35C01": {"eis_member": "signed/./custom.txt", "capacity_member": "Data_Capacity_25C09.txt"}
    }
    checkout.metadata.write_text(json.dumps(metadata))
    result = _decode(checkout, monkeypatch, (eis, cap))
    assert result["status"] == "ok"
    log = result["audit"]["cells"]["35C01"]
    assert log["eis"]["member"] == "signed/custom.txt"
    assert log["capacity"]["member"] == "signed/Data_Capacity_25C09.txt"
    record = result["cell_records"]["35C01"]
    assert 6 in record.spectra and record.capacities[7] == 97


def test_eol_observed_last_cycle_and_truncation_are_separate(checkout, monkeypatch):
    eis, cap = _cambridge()
    key = "cap/Data_Capacity_25C01.txt"
    cap[key] = cap[key].replace("\t98\t5", "\t80\t5")
    metadata = json.loads(checkout.metadata.read_text())
    metadata["scheduled_last_even_cycle"] = {"25C02": 6}
    metadata["cells"] = {
        "25C03": {"last_even_cycle": 30, "early_end_of_life": False},
        "25C04": {"early_end_of_life": True},
        "25C05": {"early_end_of_life": False},
    }
    for cell in ("25C05", "25C06"):
        key = f"cap/Data_Capacity_{cell}.txt"
        cap[key] = cap[key].replace("\t98\t5", "\t79\t5")
    checkout.metadata.write_text(json.dumps(metadata))
    result = _decode(checkout, monkeypatch, (eis, cap))
    assert result["status"] == "ok"
    logs = result["audit"]["cells"]
    assert logs["25C01"]["schedule_source"] == "observed_archive_span"
    assert not logs["25C01"]["early_end_of_life"] and logs["25C01"]["final_retention"] == 0.8
    assert logs["25C02"]["truncated"] and not logs["25C02"]["early_end_of_life"]
    assert logs["25C02"]["observed_last_even_cycle"] == 4 and logs["25C02"]["last_even_cycle"] == 6
    assert logs["25C03"]["schedule_source"] == "registered"
    assert logs["25C03"]["last_even_cycle"] == 30 and logs["25C03"]["truncated"]
    assert list(result["cell_records"]["25C03"].visits) == list(range(2, 31, 2))
    assert not logs["25C03"]["early_end_of_life"]
    assert logs["25C04"]["early_end_of_life"] and not logs["25C05"]["early_end_of_life"]
    assert logs["25C06"]["early_end_of_life"] and logs["25C06"]["first_eol_cycle"] == 5


def test_cambridge_rejects_conflicting_registered_endpoints(checkout):
    metadata = json.loads(checkout.metadata.read_text())
    metadata["scheduled_last_even_cycle"] = {"25C01": 20}
    metadata["cells"] = {"25C01": {"last_even_cycle": 30}}
    checkout.metadata.write_text(json.dumps(metadata))
    with pytest.raises(custody.CustodyViolationError, match="conflicting scheduled ends"):
        runner.main(checkout.register)
    assert not checkout.receipt.exists()


def test_cambridge_explicit_truncation_requires_registered_endpoint(checkout, monkeypatch):
    metadata = json.loads(checkout.metadata.read_text())
    metadata["cells"] = {
        "35C01": {"truncated": True},
        "35C02": {"truncated": False},
    }
    checkout.metadata.write_text(json.dumps(metadata))
    with pytest.raises(custody.CustodyViolationError, match="truncated cell requires registered"):
        runner.main(checkout.register)
    assert not checkout.receipt.exists()

    metadata["cells"]["35C01"]["last_even_cycle"] = 30
    metadata["cells"]["45C01"] = {"truncated": True}
    metadata["scheduled_last_even_cycle"] = {"45C01": 30}
    checkout.metadata.write_text(json.dumps(metadata))
    result = _decode(checkout, monkeypatch, _cambridge())
    assert result["status"] == "ok"
    logs = result["audit"]["cells"]
    for cell in ("35C01", "45C01"):
        assert logs[cell]["truncated"] and logs[cell]["schedule_source"] == "registered"
        assert logs[cell]["observed_last_even_cycle"] == 4
        assert list(result["cell_records"][cell].visits) == list(range(2, 31, 2))
    assert logs["35C02"]["schedule_source"] == "observed_archive_span"


@pytest.mark.parametrize("timestamp", [False, True])
def test_biologic_summary_trailing_tabs(timestamp):
    prefix = "time/s\t" if timestamp else ""
    table = prefix + "cycle number\tCapacity/mA.h\t\r\n"
    for i, t in enumerate((1, 3, 5)):
        table += (f"{i}\t" if timestamp else "") + f"{t}\t{100-i}\t\r\n"
    log = {}
    assert runner._discharges(io.BytesIO(table.encode()), log) == {1: 100, 3: 99, 5: 98}
    assert log["raw"] is False


@pytest.mark.parametrize("padding", ["", "\t", "\t\t", "\t ", "\t\t  "])
def test_biologic_empty_terminal_capacity_preserves_column(padding):
    table = f"cycle number\tCapacity/mA.h{padding}\r\n1\t100{padding}\r\n3\t{padding}\r\n5\t\r\n"
    values = runner._discharges(io.BytesIO(table.encode()), {})
    assert values[1] == 100 and np.isnan(values[3]) and np.isnan(values[5])
    ragged = f"cycle number\tCapacity/mA.h{padding}\r\n1\t100\t{padding}\r\n"
    with pytest.raises(ValueError, match="expected 2 fields"):
        runner._discharges(io.BytesIO(ragged.encode()), {})


@pytest.mark.parametrize(
    "fault,diagnostic",
    [
        ("sign", "header"),
        ("units", "header"),
        ("pairing", "pairing"),
        ("duplicate", "ambiguous"),
        ("discharge", "multiple discharge"),
        ("time", "timestamp"),
        ("reset", "origin"),
        ("dual", "cycle columns"),
        ("charge_only", "origin"),
        ("other_cell", "unscheduled"),
    ],
)
def test_cambridge_ambiguity_is_logged_and_unsupported(checkout, monkeypatch, fault, diagnostic):
    eis, cap = _cambridge()
    e, q = "EIS/EIS_state_V_25C01.txt", "cap/Data_Capacity_25C01.txt"
    if fault == "sign":
        eis[e] = eis[e].replace("-Im(Z)/Ohm", "Im(Z)/Ohm")
    if fault == "units":
        eis[e] = eis[e].replace("freq/Hz", "freq/kHz")
    if fault == "pairing":
        eis[e] = eis[e].replace("\t2\n", "\t1\n")
    if fault == "duplicate":
        eis["other/EIS_state_V_25C01.txt"] = eis[e]
    if fault == "discharge":
        cap[q] += "\n18\t1\t0\t5\n19\t0\t110\t5"
    if fault == "time":
        cap[q] += "\n17\t0\t10\t5"
    if fault == "reset":
        cap[q] = cap[q].replace("\t1\n", "\t2\n")
    if fault == "dual":
        cap[q] = cap[q].replace("cycle number", "cycle number\thalf cycle")
    if fault == "charge_only":
        cap[q] = cap[q].replace("cycle number\n", "cycle number\n0\t1\t0\t0\n")
    if fault == "other_cell":
        cap["Data_Capacity_25C09.txt"] = cap[q]
    result = _decode(checkout, monkeypatch, (eis, cap))
    assert result["status"] == "unsupported" and diagnostic in result["diagnostics"][0]
    assert len(result["audit"]["input_receipt"]["extracted_sha256"]) == len(eis) + len(cap)
    assert "cell_records" not in result


@pytest.mark.parametrize("mode", ["explicit", "counter", "marker", "pulse", "both_edges"])
def test_impulse_schedule_and_content_order(mode):
    rows = _wind()
    for i, row in enumerate(rows):
        if mode == "explicit":
            row.update(impulse_id=i // 50, sample_index=i % 50)
        if mode in ("marker", "pulse"):
            row["counter"] = i
        if mode in ("counter", "pulse"):
            row["flag"] = row["intervention"] = 0
        if mode == "both_edges":
            row["intervention"] = int(i % 50 in (0, 3))
    files = {
        "a/z.csv": _csv(rows),
        "b/a.csv": _csv(_wind(0.5, 8)),
        "readme": b"none",
        "__MACOSX/info.csv": b"ignored",
    }
    result = runner.decode_eth_wt_intake_impulse_zip(_zip(files))
    assert result["status"] == "ok"
    assert result["audit"]["members"] == list(files)
    assert [e["experiment_id"] for e in result["experiments"]] == ["z", "a"]
    for exp in result["experiments"]:
        assert [i["hatch"] for i in exp["impulses"]] == [10, 35]
        assert all(len(i["rpm_out"]) == 50 for i in exp["impulses"])


def _firmware_impulses(n=3):
    rows = _wind(n=n)
    for i, row in enumerate(rows):
        impulse, offset = divmod(i, 50)
        # SET(flag, hatch, load), MSR(5), SET(load), MSR(20), SET(load), MSR(25).
        row.update(
            counter=(99_980 + i) % 100_001,
            flag=impulse,
            load_in=1 if 5 <= offset < 25 else 0.01,
            intervention=int(offset in (0, 5, 25)),
        )
    return rows


@pytest.mark.parametrize("n", [2, 3])
def test_wind_firmware_wrap_impulse_indices_and_three_set_markers(n):
    # Two impulses have only 0/1 flags, but these are still indices.
    rows = _firmware_impulses(n)
    name = "wt_intake_impulse_v1/ood.csv"
    result = runner.decode_eth_wt_intake_impulse_zip(_zip({name: _csv(rows)}))
    assert result["status"] == "ok"
    log = result["audit"]["experiments"][name]
    assert log["flag_mode"] == "impulse_index" and log["pulse_samples"] == [5, 25]
    assert {"flag", "intervention"} <= set(log["boundaries"].split("+"))
    impulses = result["experiments"][0]["impulses"]
    assert len(impulses) == n
    for i, impulse in enumerate(impulses):
        block = rows[i * 50 : (i + 1) * 50]
        assert impulse["hatch"] == block[0]["hatch"]
        assert impulse["start_timestamp"] == block[0]["timestamp"]
        assert impulse["end_timestamp"] == block[-1]["timestamp"]
        for key in ("pressure_downwind", "pressure_ambient", "rpm_out"):
            assert impulse[key] == [row[key] for row in block]


@pytest.mark.parametrize(
    "key,start,stop,delta",
    [
        ("flag", 49, 50, 1),  # early impulse boundary
        ("flag", 100, 150, -1),  # duplicate index
        ("flag", 100, 150, 1),  # skipped index
        ("counter", 21, 150, 1),  # 100000 -> 1
        ("intervention", 10, 11, 1),  # spurious SET
        ("intervention", 25, 26, -1),  # missing SET
    ],
)
def test_wind_firmware_rejects_contradictory_markers_and_wrap(key, start, stop, delta):
    rows = _firmware_impulses()
    for row in rows[start:stop]:
        row[key] += delta
    result = runner.decode_eth_wt_intake_impulse_zip(_zip({"ood.csv": _csv(rows)}))
    assert result["status"] == "unsupported" and key in result["reason"]


@pytest.mark.parametrize("key", ["flag", "intervention"])
def test_wind_firmware_rejects_repeated_zero_index_or_missing_set_markers(key):
    rows = _firmware_impulses(n=2)
    for row in rows:
        row[key] = 0
    result = runner.decode_eth_wt_intake_impulse_zip(_zip({"ood.csv": _csv(rows)}))
    assert result["status"] == "unsupported" and key in result["reason"]


@pytest.mark.parametrize("mode", ["absent", "explicit_counter", "explicit_flag", "wrong_edge"])
def test_boundary_evidence_required_and_cross_checked(mode):
    rows = _wind()
    for i, row in enumerate(rows):
        row["hatch"] = 10
        if mode == "absent":
            for key in ("counter", "flag", "intervention", "load_in"):
                del row[key]
        elif mode.startswith("explicit"):
            row.update(impulse_id=i // 50, sample_index=i % 50)
            if i == 12:
                row[mode.removeprefix("explicit_")] = 1
        else:
            row["intervention"] = int(i % 50 in (0, 4))
    result = runner.decode_eth_wt_intake_impulse_zip(_zip({"wind.csv": _csv(rows)}))
    assert result["status"] == "unsupported"


@pytest.mark.parametrize("mode", ["records", "time", "prior", "renamed"])
def test_wind_overlapping_slices_fail_before_partition(mode):
    rows = [dict(row, session_id="S") for row in _wind(n=35)]
    late = [row.copy() for row in rows[750:]]
    if mode == "time":
        for row in late:
            row["rpm_out"] += 100
            row["timestamp"] += 0.001
    if mode == "renamed":
        for row in late:
            row["session_id"] = "T"
    prior = {hashlib.sha256(_csv(rows[750:1000])).hexdigest()} if mode == "prior" else set()
    files = {"early.csv": _csv(rows[:1000]), "late.csv": _csv(late)}
    result = runner.decode_eth_wt_intake_impulse_zip(_zip(files), prior=prior)
    assert result["status"] == "unsupported" and "experiments" not in result
    assert result["audit"]["no_prior_duplicates"] is False
    assert {"records": "record", "time": "timestamp", "prior": "Phase 0", "renamed": "record"}[
        mode
    ] in result["reason"]


@pytest.mark.parametrize("mutation", ["hatch", "nonpilot_rpm"])
def test_final_null_impulse_cannot_change_sham_donors_or_w_verdict(mutation):
    # At equal start times the old digests swapped the two null files on a
    # command or nonpilot RPM edit. Moving the exceptional donor from rank 0
    # to rank 1 changed the sham bound from 0 to 0.1 and reversed W.passed.
    settings = [(0.25, 4), (0.75, 4), (0.5, 2), (0.5, 8), (0.5, 4), (0.5, 4)]

    def experiment(i, *, altered=False):
        load, osr = settings[i]
        groups = (80, 80, 80, 80, 84, 4)[i]
        ambient = (100, 101, 102, 103, 106, 105)[i]
        rows = []
        for g in range(groups):
            held_out = g >= 3 * groups // 4
            # Only the first scored pilot of the long null file has RPM
            # corresponding to the reversed load response.
            channel = min(i, 4)
            if held_out:
                channel = 0 if i == 4 and g == 63 else 1
            for j in range(5):
                sign = (-1) ** (g + j)
                curve = np.zeros(50)
                curve[:16] = -3 if i < 2 else 3
                if j == 0:
                    curve[16:26] = sign
                else:
                    curve[26:46] = -sign if i == 0 and not held_out else sign
                if i in (2, 3):
                    curve[46:] = np.array([0, 1, 0, -1]) * sign / osr
                hatch = 45 if sign > 0 else 0
                for k in range(50):
                    rows.append(
                        dict(
                            timestamp=len(rows),
                            counter=k,
                            hatch=hatch,
                            load_out=load,
                            osr_downwind=osr,
                            pressure_downwind=ambient + curve[k],
                            pressure_ambient=ambient,
                            rpm_out=1100 if k // 8 == channel else 1000,
                        )
                    )
        if altered:
            if mutation == "hatch":
                for row in rows[-50:]:
                    row["hatch"] = 1
            else:
                assert rows[-49]["rpm_out"] == 1000
                rows[-49]["rpm_out"] = 1002
        return _csv(rows)

    files = {f"{i}.csv": experiment(i) for i in range(6) if i != 4}

    def replay_null(altered):
        files["4.csv"] = experiment(4, altered=altered)
        experiments = runner.decode_eth_wt_intake_impulse_zip(_zip(files))["experiments"]
        order = [e["experiment_id"] for e in experiments]
        groups = runner.wind._partition(experiments)[0]["test"]
        donors = runner.wind._shams(groups)

        def pilot(group):
            return group.session, group.impulses[0]["start_timestamp"]

        pairs = [(pilot(g), pilot(donors[id(g)])) for g in groups]
        report = runner.wind.run_track_w(experiments)
        assert report["status"] == "ok" and report["prefix_invariant"]
        assert all(v for k, v in report["passes"].items() if k != "coupling")
        forecasts = [
            (
                r["pilot_p"],
                r["predicted_benefit"],
                r["predicted_changes"],
                r["estimated_losses"],
                r["buy"],
                {arm: b["probabilities"] for arm, b in r["branches"].items()},
            )
            for r in report["campaigns"]
        ]
        return dict(
            order=order,
            pairs=pairs,
            forecasts=forecasts,
            sham_lower=report["sham"]["lower"],
            passed=report["passed"],
            commitment_hash=report["commitment_hash"],
        )

    assert replay_null(False) == replay_null(True)


def test_intervening_setting_in_same_session_requires_another_purchase():
    def segment(load, start):
        rows = _wind(load, n=40)
        for row in rows:
            row.update(session_id="S", timestamp=start + row["timestamp"])
        return _csv(rows)

    files = {"z.csv": segment(0.3, 40), "a.csv": segment(0.3, 0), "b.csv": segment(0.7, 20)}
    experiments = runner.decode_eth_wt_intake_impulse_zip(_zip(files))["experiments"]
    assert [e["experiment_id"] for e in experiments] == ["a", "b", "z"]
    report = runner.wind.run_track_w(experiments)
    rows = report["campaigns"]
    assert [r["setting"][0] for r in rows] == [0.3, 0.3, 0.7, 0.7, 0.3, 0.3]
    assert all(r["session"] == "S" for r in rows)
    assert [r["branches"]["continuous_session"]["fee"] for r in rows] == [0.125, 0] * 3
    assert replay.audit_native_replay(runner._native_events("W", report))["passed"]


def test_swapping_filenames_preserves_all_tied_forecasts_and_session_dependencies():
    def data(load, osr, high):
        rows = _wind(load, osr, n=600)
        for i, row in enumerate(rows):
            impulse = i // 50
            # Constant pressure and opposite setting-specific fitting labels.
            # On calibration, query earns +1 per A group and -1 per B group.
            opposite = not high and 300 <= impulse < 450 and impulse % 5 in (1, 2)
            row.update(pressure_downwind=1001, hatch=35 if high or opposite else 10)
        return _csv(rows)

    a, b = data(0.3, 4, True), data(0.5, 8, False)

    def score(left, right):
        result = runner.decode_eth_wt_intake_impulse_zip(_zip({"a.csv": left, "b.csv": right}))
        assert [runner.wind._setting(e["impulses"][0]) for e in result["experiments"]] == [
            (0.3, 4),
            (0.5, 8),
        ]
        report = runner.wind.run_track_w(result["experiments"])
        forecasts = [r["predicted_benefit"] for r in report["campaigns"]]
        purchases = sum(r["buy"] for r in report["campaigns"])
        return forecasts, purchases, report

    first, second = score(a, b), score(b, a)
    # The first 50 tied pilots are 30 from A, then 20 from B.
    assert first[:2] == second[:2] == ([0.2] * 60, 60)
    assert first[2]["commitment_hash"] == second[2]["commitment_hash"]
    events = runner._native_events("W", first[2])
    assert replay.audit_native_replay(events)["passed"]
    session = [e for e in events if e["scope"] == "continuous_session"]
    updates = [e for e in session if e["event"] == "update"]
    reads = [e for e in session if e["event"] == "read"]
    assert len(updates) == 2 and len(reads) == 240
    assert all(r["receipt_id"] == updates[i // 120]["receipt_id"] for i, r in enumerate(reads))
    reads[5]["receipt_id"] = updates[1]["receipt_id"]
    assert not replay.audit_native_replay(events)["passed"]


@pytest.mark.parametrize(
    "fault", ["tail", "counter", "time", "hatch", "pulse", "flag", "setting", "explicit"]
)
def test_wind_ambiguous_boundaries_never_realigned(fault):
    rows = _wind()
    if fault == "tail":
        rows.pop(1)
    elif fault == "explicit":
        for i, row in enumerate(rows):
            row.update(impulse_id=i // 50, sample_index=i % 50)
        rows[10]["sample_index"] = 12
    else:
        key, value = {
            "counter": ("counter", 0),
            "time": ("timestamp", 0),
            "hatch": ("hatch", 12),
            "pulse": ("load_in", 0.8),
            "flag": ("flag", 1),
            "setting": ("load_out", 0.6),
        }[fault]
        rows[15][key] = value
    result = runner.decode_eth_wt_intake_impulse_zip(_zip({"e.csv": _csv(rows)}))
    assert result["status"] == "unsupported" and "e.csv" in result["reason"]


def test_changepoint_receipts_match_commands_and_never_cross_files():
    data = _csv(_wind())
    decoded = runner.decode_eth_wt_changepoints_zip(_zip({"a.csv": data, "b.csv": data}))
    report = runner._ancillary_w(decoded["experiments"])
    assert report["passed"]
    for log in report["experiments"].values():
        assert [r["at"] for r in log["receipts"]] == [3, 50, 53]
        assert log["cross_boundary_citations"] == 0


@pytest.mark.parametrize("field", ["green", "blue", "pol_1", "diode_vis_1", "l_32", "camera"])
def test_ir_ambiguous_subprotocol_or_fixed_actuator(field):
    rows = _light()
    rows[-1][field] += 1
    result = runner.decode_eth_lt_test_ir_zip(_zip({"ir_sensors.csv": _csv(rows)}))
    assert result["status"] == "unsupported"


def test_ir_lexicographic_current_settings_and_gap():
    rows = _light()
    rows[1]["v_c"], rows[1]["osr_c"] = 6, 1
    result = runner.decode_eth_lt_test_ir_zip(_zip({"ir_sensors.csv": _csv(rows)}))
    assert result["status"] == "ok"
    a, b = result["records"][:2]
    assert len(result["records"]) == len(rows) - 1 and a["session"] != b["session"]
    assert a["reference_voltage"] == a["vref_current"] == 5
    assert a["osr"] == a["osr_current"] == 4
    assert (a["polarizer_1"], a["polarizer_2"]) == (30, 15)
    assert a["photodiode_size"] == 1 and a["integration_time"] == 8
    for row in rows:
        if row["diode_ir_1"] == 2:
            row["v_c"] = 7
    result = runner.decode_eth_lt_test_ir_zip(_zip({"ir_sensors.csv": _csv(rows)}))
    assert result["status"] == "unsupported"


def test_ir_adjudication_and_saturation_reach_l1():
    rows = _light()
    for row in rows:
        row.update(saturated=int(row["red"] == 48), adjudicated=int(row["red"] != 48))
    result = runner.decode_eth_lt_test_ir_zip(_zip({"ir_sensors.csv": _csv(rows)}))
    track = runner.light.run_track_l1(result["records"])
    assert track["saturation_count"] == track["missing"] == 2


def test_declared_ir_max_reaches_l1_for_clipped_readings():
    rows = _light()
    for row in rows:
        row.update(ir_1=min(106, row["ir_1"]), ir_max=106)
    result = runner.decode_eth_lt_test_ir_zip(_zip({"ir_sensors.csv": _csv(rows)}))
    assert all(row["ir_max"] == 106 for row in result["records"])
    assert runner.light.run_track_l1(result["records"])["saturation_count"] == 30


def test_prior_light_record_survives_renamed_session_and_file():
    original = dict(_light()[1], session_id="A", filename="old.csv")
    prior = {runner._record_digest(original)}
    renamed = dict(original, session_id="B", filename="new.csv", timestamp="0.100")
    for key in ("timestamp", "red", "ir_1", "current", "camera", "l_11", "pol_1"):
        changed = dict(renamed, **{key: float(renamed[key]) + 1})
        assert runner._record_digest(changed) not in prior
    result = runner.decode_eth_lt_test_ir_zip(
        _zip({"ir_sensors.csv": _csv([renamed])}), prior=prior
    )
    assert result["status"] == "unsupported" and "duplicate record" in result["reason"]
    assert result["audit"]["no_prior_duplicates"] is False


def test_ir_firmware_zero_based_register_grid_reaches_both_light_tracks():
    settings = [(diode, exposure) for diode in range(3) for exposure in range(4)]
    template = _light()[0]
    rows = []
    for diode, exposure in settings:
        for red in range(0, 256, 6):
            rows.append(
                dict(
                    template,
                    timestamp=len(rows),
                    diode_ir_1=diode,
                    t_ir_1=exposure,
                    red=red,
                    ir_1=2 ** (diode + exposure) * red,
                    current=red / 255,
                )
            )
    decoded = runner.decode_eth_lt_test_ir_zip(_zip({"lt_test_v1/ir_sensors.csv": _csv(rows)}))
    assert decoded["status"] == "ok"
    for track in (runner.light.run_track_l1, runner.light.run_track_l2):
        report = track(decoded)
        assert report["status"] == "ok"
        assert report["settings"] == settings and report["samples"] == len(rows)


@pytest.mark.parametrize(
    "key,value",
    [
        ("t_ir_1", -1),
        ("diode_ir_1", -1),
        ("osr_c", 0),
        ("osr_c", -1),
        ("ir_max", 0),
        ("ir_max", -1),
    ],
)
def test_ir_invalid_units_fail_before_release(key, value):
    rows = _light()
    for row in rows:
        row[key] = value
    checks = runner._ReleaseChecks(
        lambda: runner.decode_eth_lt_test_ir_zip(_zip({"ir_sensors.csv": _csv(rows)}), prior=set())
    )
    assert not checks.get("units") and checks.decoded["status"] == "unsupported"


@pytest.mark.parametrize(
    "decoder,filename",
    [
        (runner.decode_eth_lt_test_ir_zip, "ir_sensors.csv"),
        (runner.decode_eth_lt_walks_zip, "actuators_white.csv"),
    ],
)
def test_exact_light_experiment_required(decoder, filename):
    data = _csv(_light())
    for files in ({"other.csv": data}, {filename: data, f"duplicate/{filename}": data}):
        result = decoder(_zip(files))
        assert result["status"] == "unsupported" and filename in result["reason"]
