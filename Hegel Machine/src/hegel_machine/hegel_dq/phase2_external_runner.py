"""One-shot Phase 2 external confirmation. Import and registration are data-free.

The ETH decoders take bytes, never paths or URLs. Only the execution custodian
fetches archives. Optional staging stores immutable copies of those deliveries.
All file names and raw command logs remain on the evaluator side.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import urllib.request
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from fractions import Fraction
from itertools import groupby
from pathlib import Path, PurePosixPath

import numpy as np

from . import phase2_custodian as custody
from . import phase2_track_c as capacity
from . import phase2_track_l as light
from . import phase2_track_s as replay
from . import phase2_track_w as wind
from .phase2_common import CommitmentLedger
from .phase2_custodian import ALLOWED_ETH_DATASETS, CustodyViolationError

ETH_CATALOGUE_REVISION = "2026-11-24"
SOURCE_URLS = {
    "EIS_data.zip": "https://zenodo.org/api/records/3633835/files/EIS%20data.zip/content",
    "Capacity_data.zip": "https://zenodo.org/api/records/3633835/files/Capacity%20data.zip/content",
    "wt_intake_impulse_v1": "https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/wt_intake_impulse_v1.zip",
    "lt_test_v1": "https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_test_v1.zip",
    "wt_changepoints_v1": "https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/wt_changepoints_v1.zip",
    "lt_walks_v1": "https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_walks_v1.zip",
}
PUBLISHED_ETH_MD5 = {
    "wt_intake_impulse_v1": "8b7a0e587d3e9a804b380d96f14a1b12",
    "lt_test_v1": "16755c741755c795f609d2e42ea9ee18",
    "wt_changepoints_v1": "7e9f26d192674f2aaa6481f4415007eb",
    "lt_walks_v1": "dcad019186661a56de7a2d1db97fc2f0",
}
_ROOT = Path(__file__).resolve().parents[4]
_REGISTRY = "HEGEL-DQ-PHASE2-EXTERNAL-20261218"
_LEAD = "Yifan Zhang (erzhu419@gmail.com, Central South University)"
_COMMAND = (
    'PYTHONPATH="Hegel Machine/src:Hegel Machine/scripts" '
    "/home/erzhu419/venvs/hegel_dq/bin/python -W error -m hegel_machine.hegel_dq.phase2_external_runner "
    '--execute-preregistered-one-shot --receipt "/home/erzhu419/mine_code/Asumption Agent/data/hegel_dq/phase2_custody/registration_receipt.json" '
    '--output "/home/erzhu419/mine_code/Asumption Agent/data/hegel_dq/phase2_custody/phase2_external_confirmation_report.json"'
)
_CELLS = capacity.SOURCE_CELLS + capacity.AMBIENT_CELLS + capacity.HOT_CELLS
_FORMAT_ERRORS = (ValueError, csv.Error, zipfile.BadZipFile, EOFError, OSError, OverflowError)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _unsupported(reason, **details):
    return dict(
        status="unsupported", passed=False, reason=str(reason), diagnostics=[str(reason)], **details
    )


def _number(value, label):
    try:
        x = float(value)
    except ValueError as exc:
        raise ValueError(f"{label}: invalid number {value!r}") from exc
    _check(math.isfinite(x), f"{label}: nonfinite value {value!r}")
    return x


def _int(value, label):
    x = _number(value, label)
    _check(x.is_integer(), f"{label}: expected integer, got {value!r}")
    return int(x)


def _reading(value):
    x = float(value or "nan")
    _check(not math.isinf(x), "infinite reading")
    return x


def _unique(names, basename):
    matches = [n for n in names if PurePosixPath(n).name == basename]
    _check(len(matches) == 1, f"missing or ambiguous {basename}: {matches}")
    return matches[0]


def _csv_rows(data, required, log):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = [k.strip() for k in next(reader, [])]
    log["header"] = header
    _check(all(header) and len(header) == len(set(header)), f"ambiguous header {header}")
    _check(required <= set(header), f"missing columns {sorted(required - set(header))}")
    rows, clocks = [], {}
    for values in reader:
        line = reader.line_num
        _check(len(values) == len(header), f"line {line}: ragged CSV")
        row = dict(zip(header, (v.strip() for v in values), strict=True))
        session = row.get("session_id", "0")
        t = _number(row["timestamp"], f"line {line} timestamp")
        _check(
            session and t > clocks.get(session, -math.inf),
            f"line {line}: invalid session or non-increasing timestamp {t}",
        )
        clocks[session] = t
        rows.append(row)
    log["rows"] = len(rows)
    _check(rows, "empty experiment")
    return rows


def _eth_zip(blob, adapter, *, target=None, prior=None):
    """Hash even unselected CSVs, including sidecars, before reading any rows."""
    audit = dict(members=[], csv_sha256={}, experiments={})
    files = {}
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            audit["members"] = archive.namelist()
            _check(len(set(audit["members"])) == len(audit["members"]), "duplicate ZIP member name")
            for item in archive.infolist():
                path = PurePosixPath(item.filename)
                if item.is_dir() or path.suffix.lower() != ".csv":
                    continue
                with archive.open(item) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                audit["csv_sha256"][item.filename] = digest
                if "__MACOSX" not in path.parts:
                    files[item.filename] = path.stem
            if prior:
                overlap = {n: d for n, d in audit["csv_sha256"].items() if d in prior}
                if overlap:
                    raise CustodyViolationError(f"Phase 0 duplicate CSV: {overlap}")
            audit["no_prior_duplicates"] = prior is not None
            _check(files, "no CSV experiment")
            if target:
                names = [_unique(files, target + ".csv")]
            else:
                _check(len(files) == len(set(files.values())), "ambiguous experiment stems")
                names = sorted(files, key=files.get)
            experiments = []
            for name in names:
                log = audit["experiments"][name] = {}
                try:
                    experiments.append(adapter(archive.read(name), files[name], log))
                except _FORMAT_ERRORS as exc:
                    raise ValueError(f"{name}: {exc}") from exc
        result = {"records": experiments[0]} if target else {"experiments": experiments}
        return dict(status="ok", audit=audit, **result)
    except _FORMAT_ERRORS as exc:
        return _unsupported(exc, audit=audit)


_WIND = {"timestamp", "hatch", "load_out", "osr_downwind", "pressure_downwind", "pressure_ambient"}


def _boundaries(rows):
    """Accept only boundaries aligned to the original first sample, with no tail."""
    _check(len(rows) % 50 == 0, f"{len(rows)} rows, incomplete 50-sample impulse")
    fields = rows[0].keys()
    ids = {"impulse_id", "sample_index"}
    if ids & fields:
        _check(ids <= fields, "partial impulse_id/sample_index metadata")
        seen = set()
        for i, row in enumerate(rows):
            key = row.get("session_id"), row["impulse_id"]
            if i % 50 == 0:
                _check(key[1] and key not in seen, f"row {i}: missing/repeated impulse_id {key}")
                seen.add(key)
                current = key
            _check(
                key == current and _int(row["sample_index"], "sample_index") == i % 50,
                f"row {i}: contradictory impulse_id/sample_index",
            )
        return "impulse_id/sample_index"

    evidence = []
    if "counter" in fields:
        counter = [_int(r["counter"], "counter") for r in rows]
        if all(x == i % 50 for i, x in enumerate(counter)):
            evidence.append("counter")
        elif len(set(counter)) > 1:
            _check(
                all(x == counter[0] + i for i, x in enumerate(counter)),
                "counter is neither consecutive nor repeated 0..49",
            )
    for key in ("flag", "intervention"):
        if key in fields:
            flags = [_int(r[key], key) for r in rows]
            _check(set(flags) <= {0, 1}, f"nonbinary {key}")
            if len(set(flags)) > 1:
                starts = [i for i, flag in enumerate(flags) if flag]
                _check(starts == list(range(0, len(rows), 50)), f"ambiguous {key} markers {starts}")
                evidence.append(key)
    return "+".join(evidence) or "contiguous blocks"


def _impulses(data, stem, log):
    rows = _csv_rows(data, _WIND | {"rpm_out"}, log)
    log["boundaries"] = _boundaries(rows)
    impulses = []
    for start in range(0, len(rows), 50):
        block = rows[start : start + 50]
        where = f"rows {start}..{start + 49}"
        sessions = {r.get("session_id", "0") for r in block}
        settings = {wind._setting(r) for r in block}
        _check(len(sessions) == len(settings) == 1, f"{where}: session or setting change")
        hatch = [_number(r["hatch"], "hatch") for r in block]
        _check(
            len(set(hatch)) == 1 and 0 <= hatch[0] <= 45,
            f"{where}: nonconstant or invalid hatch {hatch}",
        )
        if "load_in" in block[0]:
            intake = [_number(r["load_in"], "load_in") for r in block]
            lo, hi = min(intake), max(intake)
            # One positive pulse and a return to baseline. No pressure-derived alignment.
            first = intake.index(hi)
            end = first + intake.count(hi)
            _check(
                0 <= lo < hi <= 1
                and end < 50
                and intake == [lo] * first + [hi] * (end - first) + [lo] * (50 - end),
                f"{where}: ambiguous load_in pulse {intake}",
            )
            _check(
                log.setdefault("pulse_samples", [first, end]) == [first, end],
                f"{where}: inconsistent load_in pulse interval {[first, end]}",
            )
        load, osr = settings.pop()
        impulses.append(
            dict(
                session_id=f"{stem}/{sessions.pop()}",
                load_out=load,
                osr_downwind=osr,
                hatch=hatch[0],
                **{k: [_reading(r[k]) for r in block] for k in wind.SIGNALS},
            )
        )
    log["impulses"] = len(impulses)
    return dict(experiment_id=stem, impulses=impulses)


def decode_eth_wt_intake_impulse_zip(zip_bytes, *, prior=None):
    return _eth_zip(zip_bytes, _impulses, prior=prior)


def _changes(data, stem, log):
    rows = _csv_rows(data, _WIND | {"load_in"}, log)
    for row in rows:
        wind._setting(row)
        wind._command(row["hatch"], allow_missing=False)
        load = row["load_in"] = _number(row["load_in"], "load_in")
        _check(0 <= load <= 1, "invalid intake command")
        for key in ("pressure_downwind", "pressure_ambient"):
            row[key] = _reading(row[key])
    return dict(experiment_id=stem, records=rows)


def decode_eth_wt_changepoints_zip(zip_bytes, *, prior=None):
    return _eth_zip(zip_bytes, _changes, prior=prior)


_LIGHT = {
    "timestamp",
    "red",
    "green",
    "blue",
    "pol_1",
    "pol_2",
    "ir_1",
    "diode_ir_1",
    "t_ir_1",
    "current",
    "v_c",
    "osr_c",
}


def _light_rows(data, stem, log):
    rows = _csv_rows(data, _LIGHT, log)
    fixed = [key for key in rows[0] if re.fullmatch(r"l_\d\d|camera|(?:t|diode)_vis_\d+", key)]
    log["fixed_columns"] = fixed
    records = []
    for row in rows:
        v, osr = (_number(row[k], k) for k in ("v_c", "osr_c"))
        record = dict(
            experiment=stem,
            session=row.get("session_id", "0"),
            time=float(row["timestamp"]),
            photodiode_size=_number(row["diode_ir_1"], "diode_ir_1"),
            integration_time=_number(row["t_ir_1"], "t_ir_1"),
            reference_voltage=v,
            osr=osr,
            vref_current=v,
            osr_current=osr,
            polarizer_1=_number(row["pol_1"], "pol_1"),
            polarizer_2=_number(row["pol_2"], "pol_2"),
            fixed_actuators={key: _number(row[key], key) for key in fixed},
            ir_1=_reading(row["ir_1"]),
            current=_reading(row["current"]),
        )
        for key in ("red", "green", "blue"):
            value = record[key] = _int(row[key], key)
            _check(0 <= value <= 255, f"invalid {key} command")
        records.append(record)
    if stem == "actuators_white":
        return records

    # The published experiment supplies no separate sub-protocol identifier.
    # Never partition on the sensor values or splice separated dwells.
    for i, row in enumerate(records):
        _check(row["green"] == row["blue"] == 0, f"row {i}: ambiguous green/blue sub-protocol")
        for field in ("polarizer_1", "polarizer_2", "fixed_actuators"):
            _check(row[field] == records[0][field], f"row {i}: changing {field}")
    reference = min((r["vref_current"], r["osr_current"]) for r in records)
    log["reference_pair"] = reference
    selected = []
    segment = 0
    for row in records:
        if (row["vref_current"], row["osr_current"]) != reference:
            segment += 1
            continue
        row["session"] = f"{row['session']}/{segment}"
        selected.append(row)
    log["excluded_samples"] = len(records) - len(selected)

    def settings(samples):
        return {(r["photodiode_size"], r["integration_time"]) for r in samples}

    _check(
        settings(selected) == settings(records),
        "first current pair not common to all detector settings",
    )
    return selected


def decode_eth_lt_test_ir_zip(zip_bytes, *, prior=None):
    return _eth_zip(zip_bytes, _light_rows, target="ir_sensors", prior=prior)


def decode_eth_lt_walks_zip(zip_bytes, *, prior=None):
    return _eth_zip(zip_bytes, _light_rows, target="actuators_white", prior=prior)


# Cambridge State V ------------------------------------------------------------


def _biologic(stream, log, *, eis):
    """Read the header before interpreting any field. Keep multiword column names."""
    lines = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    header = next(lines, "").strip()
    tabs = "\t" in header
    if tabs:
        fields = [" ".join(k.split()) for k in header.split("\t")]
    else:
        fields = re.findall(r"cycle\s+number|half\s+cycle|Q\s+discharge/mA\.h|\S+", header)
        fields = [" ".join(k.split()) for k in fields]
    log.update(header=fields, cycle_ids=[])
    _check(all(fields) and len(fields) == len(set(fields)), f"ambiguous header {fields}")
    columns = set(fields)
    cycle = "cycle number"
    if eis:
        required = {cycle, "freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm"}
        _check("Im(Z)/Ohm" not in columns, f"ambiguous imaginary sign in header {fields}")
    else:
        raw = bool({"ox/red", "time/s", "half cycle"} & columns)
        q = columns & {"Capacity/mA.h", "Q discharge/mA.h"}
        _check(len(q) == 1, f"ambiguous capacity header {fields}")
        _check(not {cycle, "half cycle"} <= columns, f"ambiguous cycle columns in header {fields}")
        if raw and cycle not in columns:
            cycle = "half cycle"
        required = {cycle}
        if raw:
            required.update(("ox/red", "time/s", "Q discharge/mA.h"))
        log.update(raw=raw, capacity_column=q.pop(), cycle_column=cycle)
    _check(required <= columns, f"missing header {sorted(required - columns)} in {fields}")
    previous = -1
    for line, text in enumerate(lines, 2):
        values = [v.strip() for v in text.rstrip("\n\r").split("\t")] if tabs else text.split()
        _check(
            len(values) == len(fields),
            f"line {line}: expected {len(fields)} fields, got {len(values)}",
        )
        row = dict(zip(fields, values, strict=True))
        t = _int(row[cycle], f"line {line} {cycle}")
        _check(t >= 0 and t >= previous, f"line {line}: reversed or invalid {cycle} {t}")
        if previous != t:
            log["cycle_ids"].append(t)
            previous = t
        yield t, row
    _check(log["cycle_ids"], "no cycles")


def _spectra(stream, log):
    samples = defaultdict(list)
    for t, row in _biologic(stream, log, eis=True):
        samples[t].append(tuple(_reading(row[k]) for k in ("freq/Hz", "Re(Z)/Ohm", "-Im(Z)/Ohm")))
    return {
        t: capacity.Spectrum(*zip(*points), unit="ohm", imaginary_sign=-1)
        for t, points in samples.items()
    }


def _discharges(stream, log):
    values, ended = {}, set()
    previous_time = -math.inf
    previous_cycle = None
    half_start = None
    for index, row in _biologic(stream, log, eis=False):
        t = index
        if log["raw"]:
            step = _int(row["ox/red"], "ox/red")
            _check(step in (0, 1), f"invalid ox/red {step}")
            if log["cycle_column"] == "half cycle":
                # The origin must be evidenced by a charge then a discharge,
                # with no missing, repeated or mixed half-cycle identifiers.
                if half_start is None:
                    half_start = index
                    _check(index in (0, 1, 60, 61), f"ambiguous initial half cycle {index}")
                offset = index - half_start
                _check(
                    len(log["cycle_ids"]) == offset + 1 and step == 1 - offset % 2,
                    f"ambiguous half cycle {index} ox/red {step}",
                )
                t = (1 if half_start < 2 else 31) + offset // 2
            if t != previous_cycle:
                previous_time = -math.inf
                previous_cycle = t
            time = _number(row["time/s"], "time/s")
            _check(time > previous_time, f"cycle {t}: reversed or duplicate timestamp {time}")
            previous_time = time
            if step == 1:
                if t in values:
                    ended.add(t)
                continue
            _check(t not in ended, f"cycle {t}: multiple discharge legs")
        else:
            _check(t % 2 and t not in values, f"duplicate or non-odd summary cycle {t}")
        # Only the last chronological sample of the single discharge leg survives.
        values[t] = _reading(row[log["capacity_column"]])
    if half_start is not None:
        _check(len(log["cycle_ids"]) % 2 == 0, "incomplete half cycle pair")
    elif values:
        _check(log["cycle_ids"][0] == min(values), "missing initial discharge at cycle origin")
    _check(values and min(values) in (1, 31), "ambiguous postconditioning cycle origin")
    return {t: value for t, value in values.items() if t % 2}


def _pair_cell(cell, sweeps, discharge, log):
    first = min(discharge)
    expected = [t - 1 for t in discharge if t != first]
    ids = list(sweeps)
    log.update(first_odd_cycle=first, expected_even_cycles=expected)
    if ids == expected:
        mapping = "direct_even"
    elif ids == list(range(1, len(ids) + 1)) and [first - 1 + 2 * i for i in ids] == expected:
        mapping = "sequential_sweep"
    else:
        raise ValueError(f"ambiguous pairing: State V {ids}, odd discharge {list(discharge)}")
    spectra = dict(zip(expected, sweeps.values(), strict=True))
    record = capacity.CellRecord(spectra, discharge, expected[-1], first)
    capacity._check_schedule(cell, record)
    log["mapping"] = mapping
    return record


def decode_cambridge_zips_authorized(eis_zip, cap_zip, *, token):
    """Consume the Cambridge grant before any I/O, including member discovery."""
    metadata = custody.require_custodian_token(token, eis_zip, cap_zip)
    hashes, logs, records = {}, {}, {}
    audit = dict(cells=logs, extracted_sha256=hashes)
    try:
        with ExitStack() as stack:
            archives = []
            try:
                for path in (eis_zip, cap_zip):
                    path = Path(path)
                    stream = stack.enter_context(path.open("rb"))
                    # Bind the handle actually used by ZipFile, even across a path replacement.
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    custody._require(
                        digest == custody.CAMBRIDGE_SHA256[path.name],
                        f"Cambridge SHA-256 mismatch: {path.name}",
                    )
                    stream.seek(0)
                    archive = stack.enter_context(zipfile.ZipFile(stream))
                    archives.append(archive)
                    for item in archive.infolist():
                        if item.is_dir():
                            continue
                        key = f"{path.name}/{item.filename}"
                        _check(key not in hashes, f"duplicate member {key}")
                        with archive.open(item) as member:
                            hashes[key] = hashlib.file_digest(member, "sha256").hexdigest()
            finally:
                if hashes:
                    audit["input_receipt"] = custody.record_extracted_inputs(token, hashes)
            eis, cap = archives
            for archive, prefix in ((eis, "EIS_state_V_"), (cap, "Data_Capacity_")):
                for name in archive.namelist():
                    match = re.fullmatch(prefix + r"(\d+C\d+)\.txt", PurePosixPath(name).name)
                    _check(not match or match[1] in _CELLS, f"unscheduled cell in {name}")
            errors = []
            for cell in _CELLS:
                state, cycling = {}, {}
                log = logs[cell] = dict(eis=state, capacity=cycling)
                try:
                    state["member"] = _unique(eis.namelist(), f"EIS_state_V_{cell}.txt")
                    cycling["member"] = _unique(cap.namelist(), f"Data_Capacity_{cell}.txt")
                    with eis.open(state["member"]) as member:
                        sweeps = _spectra(member, state)
                    with cap.open(cycling["member"]) as member:
                        discharges = _discharges(member, cycling)
                    records[cell] = _pair_cell(cell, sweeps, discharges, log)
                except _FORMAT_ERRORS as exc:
                    errors.append(f"{cell}: {exc}")
            if errors:
                return {**_unsupported(errors[0], audit=audit), "diagnostics": errors}
            conventions = {(log["first_odd_cycle"], log["mapping"]) for log in logs.values()}
            _check(len(conventions) == 1, f"conflicting cycle conventions: {sorted(conventions)}")
            if "cycle_ids_reset" in metadata:
                reset = records[_CELLS[0]].first_odd_cycle == 1
                _check(
                    metadata["cycle_ids_reset"] is reset, "cycle origin conflicts with registration"
                )
        return dict(status="ok", cell_records=records, audit=audit, diagnostics=[])
    except _FORMAT_ERRORS as exc:
        return _unsupported(exc, audit=audit)


def _interpolate(records):
    streams = {}
    for cell, record in records.items():
        stream = streams[cell] = []
        for cycle in record.visits:
            spectrum = record.spectra.get(cycle)
            try:
                with np.errstate(over="raise", invalid="raise"):
                    stream.append(
                        None if spectrum is None else capacity.interpolate_spectrum(spectrum)
                    )
            except (ValueError, FloatingPointError):
                # Track C records the interpolation diagnostic. A gap revokes S's scope.
                stream.append(None)
    return streams


# Native replay ---------------------------------------------------------------


def _native_events(name, result):
    """Project verified disclosure commitments, in issue order, onto the S audit."""
    if "native_events" in result:
        return result["native_events"]
    if "ledger" not in result:
        return []
    ledger = result["ledger"]
    entries = ledger.entries
    custody._require(
        CommitmentLedger.verify_entries(entries, result["commitment_hash"]),
        f"Invalid {name} ledger",
    )
    events = []
    width = 6 if name == "W" else 2
    custody._require(len(entries) % width == 0, f"Incomplete {name} disclosure")
    for i in range(0, len(entries), width):
        group = entries[i : i + width]
        scope = dict(track=name[0], scope=name, epoch=i // width)
        for entry in group:
            body = dict(entry)
            rid = body.pop("hash")
            events.append(
                dict(scope, event="issue", receipt_id=rid, action=body["action"], commitment=body)
            )
            if name == "W":
                field = body["scope"]
                if field == "trace" and body["explanation_dist"]["query"] is not None:
                    events.append(dict(scope, event="update", receipt_id=rid))
                elif isinstance(field, dict) and "lag" in field:
                    if body["explanation_dist"]["query"] is not None:
                        events.append(dict(scope, event="read", receipt_id=group[1]["hash"]))
                    if field["expired_citation"]:
                        events.append(dict(scope, event="read", source_scope="expired"))
        if name == "L2" and isinstance(group[0]["scope"], dict):
            actions = group[1]["action"]
            routes = group[0]["diagnostic_request"]["always"][1]
            for j, (before, after, route) in enumerate(
                zip(actions["never"], actions["always"], routes, strict=True)
            ):
                events.append(
                    dict(
                        scope,
                        event="update",
                        receipt_id=rid,
                        dwell=j,
                        before=before,
                        after=after,
                        setting_used=bool(route & 2),
                    )
                )
                if route & 2:
                    events.append(dict(scope, event="read", receipt_id=rid, dwell=j))
        events.append(dict(scope, event="expire"))
    return events


def _native_replay(tracks):
    events = {k: _native_events(k, tracks[k]) for k in ("W", "L1", "L2", "C")}
    audit = replay.audit_native_replay(
        {"W": events["W"], "L": events["L1"] + events["L2"], "C": events["C"]}
    )
    audit["missing_tracks"] = [k for k, rows in events.items() if not rows]
    if audit["missing_tracks"]:
        audit.update(status="unsupported", passed=False)
    # Keep C's original events in C, with the projected W/L log alongside its audit.
    audit["events"] = {k: events[k] for k in ("W", "L1", "L2")}
    return audit


def _ancillary_w(experiments):
    # A file break is not a logged change in intake command.
    checks = {
        e["experiment_id"]: wind.run_ancillary_wt_changepoints(e["records"]) for e in experiments
    }
    return dict(
        status="ok" if all(r["status"] == "ok" for r in checks.values()) else "unsupported",
        passed=all(r["passed"] for r in checks.values()),
        experiments=checks,
    )


def _json_value(value):
    """Expose committed snapshots and make missing estimates explicit JSON nulls."""
    if isinstance(value, CommitmentLedger):
        return value.entries
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return [_json_value(v) for v in sorted(value)]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    return value


# Registration and execution --------------------------------------------------


def _register(receipt, protocol, synthetic_log):
    custody._require(
        re.fullmatch("[0-9a-fA-F]{64}", os.environ.get("HEGEL_DQ_REGISTRATION_KEY", "")),
        "Missing custodian authentication key",
    )
    transcript = synthetic_log.read_text(encoding="utf-8")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    # The frozen builder always invokes _archives, even for registration. Give
    # only the offline builder a private namespace with the published digests.
    # The real verifier and both grant checks retain the original file hashing.
    offline = importlib.util.module_from_spec(custody.__spec__)
    custody.__spec__.loader.exec_module(offline)
    offline.CustodyViolationError = CustodyViolationError
    offline._git = custody._git
    offline._archives = lambda: dict(custody.CAMBRIDGE_SHA256)
    return offline.build_registration_receipt(
        receipt,
        _ROOT,
        protocol_path=protocol,
        authors=[_LEAD],
        custodian=_LEAD,
        registry_id=_REGISTRY,
        marquis2019_exposure="§10 exposure audit at d80b64979: sealed identifier only, no prior evaluation",
        synthetic_test_output=transcript,
        scoring_command=_COMMAND,
        eth_catalogue_revision=ETH_CATALOGUE_REVISION,
        source_urls=SOURCE_URLS,
        cambridge_metadata=dict(
            provenance="Zhang et al. 2020, Zenodo 3633835, §6",
            state="V",
            conditioning_cycles=30,
            frequency_unit="Hz",
            impedance_unit="ohm",
            imaginary_sign=-1,
            capacity_unit="mAh",
        ),
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise CustodyViolationError("ETH release redirect refused")


def _fetch(url):
    custody._require(url in {SOURCE_URLS[k] for k in ALLOWED_ETH_DATASETS}, "Unregistered ETH URL")
    with urllib.request.build_opener(_NoRedirect()).open(url, timeout=120) as response:
        custody._require(
            response.status == 200 and response.geturl() == url, "Unexpected ETH response"
        )
        return response.read()


def _prior_csv_hashes():
    root = custody._CAMBRIDGE_DIR.parent / "causal_chamber"
    prior = {}
    for release in ("lt_malus_v1", "lt_validate_v1", "lt_interventions_standard_v1"):
        directory = root / release
        custody._require(
            directory.is_dir() and not directory.is_symlink(), f"Missing Phase 0 {release}"
        )
        paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() == ".csv")
        custody._require(paths, f"No Phase 0 CSVs for {release}")
        for path in paths:
            prior[str(path.relative_to(root))] = custody._file_hash(path)
    return prior


def _write_once(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        raise CustodyViolationError(f"Cannot create immutable {path.name}") from exc


_DECODERS = {
    "wt_intake_impulse_v1": decode_eth_wt_intake_impulse_zip,
    "lt_test_v1": decode_eth_lt_test_ir_zip,
    "wt_changepoints_v1": decode_eth_wt_changepoints_zip,
    "lt_walks_v1": decode_eth_lt_walks_zip,
}


class _ReleaseChecks(dict):
    """Resolve the content checks when the frozen pin asks for attestations.

    pin_eth_release accepts a dict and calls get() after validating the grant,
    release ID and opaque bytes. Defer ZIP access to that point. The signed raw
    digest already exists, and the final pin records the actual audit results.
    """

    def __init__(self, decode):
        super().__init__(provenance=True, release=True)
        self.decode = decode
        self.decoded = None

    def get(self, key, default=None):
        if self.decoded is None and key not in self:
            self.decoded = self.decode()
            ok = self.decoded["status"] == "ok"
            self.update(
                no_prior_duplicates=self.decoded["audit"].get("no_prior_duplicates", False),
                schema=ok,
                units=ok,
                chronology=ok,
            )
        return super().get(key, default)


def _release(token, name, prior, staging):
    registration, releases = custody._grant(token)
    custody._require(name in ALLOWED_ETH_DATASETS and name in releases, f"Excluded release {name}")
    url = registration["source_urls"][name]
    blob = _fetch(url)
    md5 = hashlib.md5(blob, usedforsecurity=False).hexdigest()
    sha256 = hashlib.sha256(blob).hexdigest()
    expected = registration["published_eth_sha256"].get(name)
    lock = Path(registration["one_shot_lock"])
    # The frozen final pin requires completed schema and duplicate attestations.
    # Bind raw bytes first, including failed deliveries, before opening any ZIP.
    raw = custody._deposit(
        lock.with_suffix(f".{name}.raw.json"),
        dict(
            registration=registration["signature_hmac_sha256"],
            release=name,
            source_url=url,
            received_utc=datetime.now(timezone.utc).isoformat(),
            size=len(blob),
            md5=md5,
            published_md5=PUBLISHED_ETH_MD5[name],
            sha256=sha256,
        ),
    )
    custody._require(md5 == PUBLISHED_ETH_MD5[name], f"{name} published MD5 mismatch")
    custody._require(expected is None or sha256 == expected, f"{name} SHA-256 mismatch")
    if staging:
        _write_once(staging / f"{name}.zip", blob)
    checks = _ReleaseChecks(lambda: _DECODERS[name](blob, prior=prior))
    try:
        pin = custody.pin_eth_release(
            token,
            name,
            blob,
            source_url=url,
            catalogue_revision=ETH_CATALOGUE_REVISION,
            checks=checks,
        )
    except CustodyViolationError as exc:
        # An unsupported format also gets an immutable negative pin. Never
        # absorb a lock collision, authentication failure, or checksum error.
        if (
            checks.decoded is None
            or checks.decoded["status"] != "unsupported"
            or not str(exc).startswith(f"Release {name} failed ")
        ):
            raise
        pin = json.loads(lock.with_suffix(f".{name}.json").read_bytes())
        signature = pin.pop("signature_hmac_sha256")
        custody._require(
            signature == custody._signature(pin)
            and pin["registration"] == raw["registration"]
            and pin["release"] == name
            and pin["sha256"] == sha256
            and not pin["supported"]
            and pin["checks"]["checksum"]
            and pin["checks"]["source_url"]
            and pin["checks"]["catalogue_revision"],
            "Invalid negative release pin",
        )
        pin["signature_hmac_sha256"] = signature
    decoded = checks.decoded
    audit = decoded.pop("audit")
    audit.update(raw=raw, pin=pin, status=decoded["status"])
    return decoded, audit


def _execute(receipt, output, staging):
    token = custody.issue_custodian_token(
        receipt, _ROOT, execute_one_shot=True, requested_eth_datasets=ALLOWED_ETH_DATASETS
    )
    try:
        registration, _ = custody._grant(token)
        custody._require(
            registration["source_urls"] == SOURCE_URLS
            and registration["eth_catalogue_revision"] == ETH_CATALOGUE_REVISION
            and registration["registry_id"] == _REGISTRY
            and registration["scoring_command"] == _COMMAND
            and str(Path(__file__).resolve().relative_to(_ROOT)) in registration["code_sha256"],
            "Registration differs from the Phase 2 runner manifest",
        )
        prior = _prior_csv_hashes()
        tracks, ancillary, eth = {}, {}, {}
        handlers = {
            "wt_intake_impulse_v1": (tracks, "experiments", {"W": wind.run_track_w}),
            "lt_test_v1": (tracks, "records", {"L1": light.run_track_l1, "L2": light.run_track_l2}),
            "wt_changepoints_v1": (ancillary, "experiments", {"W": _ancillary_w}),
            "lt_walks_v1": (ancillary, "records", {"L": light.run_ancillary_lt_walks}),
        }
        for name in ALLOWED_ETH_DATASETS:
            records, eth[name] = _release(token, name, set(prior.values()), staging)
            target, key, methods = handlers[name]
            for label, method in methods.items():
                target[label] = method(records[key]) if records["status"] == "ok" else records
            del records

        directory = custody._CAMBRIDGE_DIR
        decoded = decode_cambridge_zips_authorized(
            directory / "EIS_data.zip", directory / "Capacity_data.zip", token=token
        )
        cambridge = decoded.pop("audit")
        if decoded["status"] == "ok":
            cells = decoded["cell_records"]
            tracks["C"] = capacity.run_track_c(cells)
            nonlinear = replay.run_track_s_cambridge_nonlinear(
                _interpolate(cells), measure_timing=True
            )
        else:
            tracks["C"] = nonlinear = decoded
        tracks["S"] = dict(
            native_replay=_native_replay(tracks),
            cambridge_nonlinear=nonlinear,
            dfn_portability=replay.run_track_s_dfn_portability(),
        )
        spent = sum(
            result.get("live_llm_calls_spent", 0)
            for result in (
                *tracks.values(),
                *ancillary.values(),
                *tracks["S"].values(),
                *tracks["S"]["dfn_portability"].values(),
            )
        )
        report = dict(
            registration=registration,
            phase0_csv_sha256=prior,
            eth=eth,
            cambridge=cambridge,
            tracks=tracks,
            ancillary=ancillary,
            completed_utc=datetime.now(timezone.utc).isoformat(),
            live_llm_calls_spent=spent,
        )
        custody._require(report["live_llm_calls_spent"] == 0, "Live inference is prohibited")
        payload = custody._canonical(_json_value(report)) + b"\n"
        digest = hashlib.sha256(payload).hexdigest()
        _write_once(output, payload)
        _write_once(Path(f"{output}.sha256"), (digest + "\n").encode())
        return digest
    finally:
        custody._GRANTS.pop(token, None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register-only", action="store_true")
    mode.add_argument("--execute-preregistered-one-shot", action="store_true")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--synthetic-log", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--staging-dir", type=Path, help="Deposit immutable copies of received ETH ZIPs"
    )
    args = parser.parse_args(argv)
    if args.register_only:
        if not args.protocol or not args.synthetic_log or args.output or args.staging_dir:
            parser.error("registration requires --protocol and --synthetic-log only with --receipt")
        _register(args.receipt, args.protocol, args.synthetic_log)
        print(f"Registered {args.receipt}")
    else:
        if not args.output or args.protocol or args.synthetic_log:
            parser.error("execution requires --output with --receipt and optional --staging-dir")
        print(_execute(args.receipt, args.output, args.staging_dir))


if __name__ == "__main__":
    main()
