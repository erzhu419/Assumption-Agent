"""No external inputs. Generate all release bytes, including the prior CSVs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import stat
import sys
import zipfile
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
    monkeypatch.setenv("PYBAMM_DISABLE_TELEMETRY", "true")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    # Supply the clean registration checkout as fixture metadata. No commits,
    # staging or modifications to the real index. Hash actual code and exercise
    # the real ancestry, environment, manifest, HMAC, lock and release checks.
    git = custody._git

    def fixture_git(root, *args):
        if args[0] == "status":
            return ""
        if args[0] == "ls-files":
            tracked = set(git(root, *args).split("\0"))
            tracked.update(
                str(Path(p).resolve().relative_to(root)) for p in (runner.__file__, __file__)
            )
            return "\0".join(sorted(tracked))
        return git(root, *args)

    monkeypatch.setattr(custody, "_git", fixture_git)
    receipt = tmp_path / "registration_receipt.json"
    output = tmp_path / "confirmation.json"
    log = tmp_path / "synthetic.log"
    log.write_text("=== 3 passed in 0.24s ===\n")
    register = [
        "--register-only",
        "--receipt",
        str(receipt),
        "--protocol",
        str(PROTOCOL),
        "--synthetic-log",
        str(log),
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
        receipt=receipt, output=output, log=log, register=register, execute=execute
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
    assert tracks["L1"]["prefix_verified"] and len(tracks["L2"]["cells"]) == 24
    assert len(tracks["C"]["rows"]) == 16 and tracks["C"]["prefix_verified"]
    for name in ("W", "L1", "L2"):
        track = tracks[name]
        assert runner.CommitmentLedger.verify_entries(track["ledger"], track["commitment_hash"])
    assert all(v["passed"] for v in report["ancillary"].values())
    assert set(report["ancillary"]) == {"W", "L"}
    native = tracks["S"]["native_replay"]
    assert native["passed"] and not native["failures"]
    counts = native["events_by_track"]
    assert counts["W"]["read"] == 16 and counts["C"]["invalidate"] == 8
    assert replay.audit_native_replay(
        [
            *native["events"]["W"],
            *native["events"]["L1"],
            *native["events"]["L2"],
            *tracks["C"]["native_events"],
        ],
        expected_log_sha256=native["event_log_sha256"],
    )["passed"]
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


def test_md5_conflict_consumes_lock_before_zip_access(releases, tmp_path):
    releases.by_url[runner.SOURCE_URLS[W]] = b"not even a ZIP"
    with pytest.raises(custody.CustodyViolationError, match="MD5"):
        runner.main(releases.execute)
    assert (tmp_path / f"one_shot_lock.{W}.raw.json").exists()
    assert not releases.output.exists()
    with pytest.raises(custody.CustodyViolationError, match="One-shot"):
        runner.main(releases.execute)
    assert releases.calls == [runner.SOURCE_URLS[W]]


def test_prior_duplicate_in_ignored_csv_stops_before_scoring(releases, tmp_path):
    (tmp_path / "causal_chamber/lt_malus_v1/0.csv").write_bytes(b"ignored")
    with pytest.raises(custody.CustodyViolationError, match="Phase 0 duplicate"):
        runner.main(releases.execute)
    assert not releases.output.exists()
    assert releases.calls == [runner.SOURCE_URLS[W]]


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
    checkout.log.write_text("10 passed, 1 failed")
    with pytest.raises(custody.CustodyViolationError, match="transcript"):
        runner.main(checkout.register)
    checkout.log.write_text("10 passed")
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
    "first,sequential,summary,half",
    [
        (1, False, False, False),
        (31, False, True, False),
        (1, True, True, False),
        (31, True, False, False),
        (1, False, False, True),
    ],
)
def test_state_v_cycle_conventions_and_terminal_discharge(
    checkout, monkeypatch, first, sequential, summary, half
):
    result = _decode(
        checkout,
        monkeypatch,
        _cambridge(first=first, sequential=sequential, summary=summary, half=half),
    )
    assert result["status"] == "ok"
    for cell, record in result["cell_records"].items():
        assert list(record.visits) == [first + 1, first + 3]
        assert record.capacities == {first: 100, first + 2: 99, first + 4: 98}
        spectrum = record.spectra[first + 1]
        assert spectrum.imaginary_sign == -1 and spectrum.unit == "ohm"
        assert np.all(capacity.interpolate_spectrum(spectrum).imag < 0)
        expected = "sequential_sweep" if sequential else "direct_even"
        assert result["audit"]["cells"][cell]["mapping"] == expected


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


@pytest.mark.parametrize("mode", ["explicit", "counter", "marker", "contiguous"])
def test_impulse_schedule_and_stem_order(mode):
    rows = _wind()
    for i, row in enumerate(rows):
        if mode == "explicit":
            row.update(impulse_id=i // 50, sample_index=i % 50)
        if mode in ("marker", "contiguous"):
            row["counter"] = i
        if mode in ("counter", "contiguous"):
            row["flag"] = row["intervention"] = 0
    files = {
        "a/z.csv": _csv(rows),
        "b/a.csv": _csv(rows),
        "readme": b"none",
        "__MACOSX/info.csv": b"ignored",
    }
    result = runner.decode_eth_wt_intake_impulse_zip(_zip(files))
    assert result["status"] == "ok"
    assert result["audit"]["members"] == list(files)
    assert [e["experiment_id"] for e in result["experiments"]] == ["a", "z"]
    for exp in result["experiments"]:
        assert [i["hatch"] for i in exp["impulses"]] == [10, 35]
        assert all(len(i["rpm_out"]) == 50 for i in exp["impulses"])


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
