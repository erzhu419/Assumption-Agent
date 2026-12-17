"""One-shot Phase 2 external confirmation. Import and registration are data-free.

The ETH decoders take bytes, never paths or URLs. Only the execution custodian
fetches archives. Optional staging stores immutable copies of those deliveries.
All file names and raw command logs remain on the evaluator side.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shlex
import urllib.request
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from fractions import Fraction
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
_INITIAL_DISPOSITION_SHA256 = "efacbe17fd12f4c5fffbc76dab50e5333161b932aca613c35f1d4456b6c0c128"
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


def _record_digest(row):
    """Exclude mutable identifiers, column order and redundant boundary markers.

    The timestamp is part of the measurement. Repeated readings at distinct
    sampling instants do not by themselves constitute duplicate observations.
    """
    if _WIND_RECORD <= row.keys():
        keys = _WIND_RECORD
    elif {"timestamp", "red", "green", "blue", "ir_1", "current"} <= row.keys():
        keys = (_LIGHT & row.keys()) | set(_fixed_light_columns(row))
    else:
        keys = row.keys()
    values = {}
    for key in sorted(keys):
        value = row[key]
        try:
            number = float(value)
            value = number.hex() if number else "0"
        except ValueError:
            pass
        values[key] = value
    return hashlib.sha256(custody._canonical(values)).hexdigest()


class _OverlapCheck:
    """One index for an entire release, before splitting any experiments."""

    def __init__(self, prior, audit):
        self.prior = prior if prior is not None else set()
        self.audit = audit
        self.seen = set()
        self.sessions = defaultdict(list)

    def reject(self, reason):
        self.audit["no_prior_duplicates"] = False
        raise ValueError(reason)

    def records(self, rows, data, *, wind_impulses):
        hashes = []
        spans = {}
        for i, row in enumerate(rows):
            digest = _record_digest(row)
            if digest in self.prior:
                self.reject(f"Phase 0 duplicate record at row {i}")
            if wind_impulses:
                if digest in self.seen:
                    self.reject(f"overlapping wind record at row {i}")
                self.seen.add(digest)
                hashes.append(bytes.fromhex(digest))
                if "session_id" in row:
                    t = float(row["timestamp"])
                    spans.setdefault(row["session_id"], [t, t])[1] = t
        for session, (start, end) in spans.items():
            if any(start <= hi and lo <= end for lo, hi in self.sessions[session]):
                self.reject(f"overlapping timestamp ranges in physical session {session}")
            self.sessions[session].append((start, end))
        if wind_impulses:
            # Also honor previously pinned, standalone impulse/campaign CSVs
            # when an offline caller supplies only the digest of a slice.
            lines = data.splitlines(keepends=True)
            if self.prior and len(lines) == len(rows) + 1:
                for width in (50, 250):
                    for i in range(1, len(lines) - width + 1, width):
                        block = lines[0] + b"".join(lines[i : i + width])
                        if hashlib.sha256(block).hexdigest() in self.prior:
                            self.reject(f"Phase 0 duplicate wind block at row {i - 1}")
        return hashes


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
            checks = _OverlapCheck(prior, audit)
            if prior:
                overlap = {n: d for n, d in audit["csv_sha256"].items() if d in prior}
                if overlap:
                    checks.reject(f"Phase 0 duplicate CSV: {overlap}")
            audit["no_prior_duplicates"] = prior is not None
            _check(files, "no CSV experiment")
            if target:
                names = [_unique(files, target + ".csv")]
            else:
                _check(len(files) == len(set(files.values())), "ambiguous experiment stems")
                names = list(files)
            experiments = []
            for name in names:
                log = audit["experiments"][name] = {}
                try:
                    experiments.append(adapter(archive.read(name), files[name], log, checks))
                except _FORMAT_ERRORS as exc:
                    raise ValueError(f"{name}: {exc}") from exc
            if adapter is _impulses:
                wind._order_experiments(experiments, infer_sessions=True)
        result = {"records": experiments[0]} if target else {"experiments": experiments}
        return dict(status="ok", audit=audit, **result)
    except _FORMAT_ERRORS as exc:
        return _unsupported(exc, audit=audit)


_WIND = {"timestamp", "hatch", "load_out", "osr_downwind", "pressure_downwind", "pressure_ambient"}
_WIND_RECORD = _WIND | {"rpm_out"}


def _boundaries(rows, log):
    """Accept only boundaries aligned to the original first sample, with no tail."""
    _check(len(rows) % 50 == 0, f"{len(rows)} rows, incomplete 50-sample impulse")
    fields = rows[0].keys()
    evidence = []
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
        evidence.append("impulse_id/sample_index")

    if "counter" in fields:
        counter = [_int(r["counter"], "counter") for r in rows]
        if all(x == i % 50 for i, x in enumerate(counter)):
            evidence.append("counter")
        else:
            # The Mk1 observation counter includes 100000 before returning to zero.
            consecutive = all(x == counter[0] + i for i, x in enumerate(counter)) or (
                0 <= counter[0] <= 100000
                and all(x == (counter[0] + i) % 100001 for i, x in enumerate(counter))
            )
            _check(
                consecutive and (not ids <= fields or counter[0] % 50 == 0),
                "counter is neither consecutive nor repeated 0..49",
            )
    starts = list(range(0, len(rows), 50))
    edges = []
    if "load_in" in fields:
        for start in starts:
            intake = [_number(r["load_in"], "load_in") for r in rows[start : start + 50]]
            lo, hi = min(intake), max(intake)
            first = intake.index(hi)
            end = first + intake.count(hi)
            _check(
                0 <= lo < hi <= 1
                and end < 50
                and intake == [lo] * first + [hi] * (end - first) + [lo] * (50 - end),
                f"row {start}: ambiguous load_in pulse {intake}",
            )
            _check(
                log.setdefault("pulse_samples", [first, end]) == [first, end],
                f"row {start}: inconsistent load_in pulse interval {[first, end]}",
            )
            edges.extend((start + first, start + end))
        if log["pulse_samples"][0] == 0:
            evidence.append("load_in")
    markers = []
    if "intervention" in fields:
        interventions = [_int(r["intervention"], "intervention") for r in rows]
        _check(set(interventions) <= {0, 1}, "nonbinary intervention")
        markers = [i for i, value in enumerate(interventions) if value]
    indexed = False
    if "flag" in fields:
        flags = [_int(r["flag"], "flag") for r in rows]
        # Two consecutive impulse indices can also use only 0 and 1.
        indexed = flags[0] >= 0 and all(x == flags[0] + i // 50 for i, x in enumerate(flags))
        if indexed:
            log["flag_mode"] = "impulse_index"
            evidence.append("flag")
        elif markers or ids <= fields or any(flags):
            # Legacy exports can leave both marker channels unused (all zeros).
            _check(
                all(x == int(i % 50 == 0) for i, x in enumerate(flags)),
                "ambiguous flag markers",
            )
            evidence.append("flag")
    if markers or (indexed and "intervention" in fields):
        _check(
            markers == starts
            or (
                "load_in" in fields
                and (markers == edges or markers == sorted(set(starts) | set(edges)))
            ),
            f"ambiguous intervention markers {markers}",
        )
        evidence.append("intervention")
    _check(evidence, "no documented boundary evidence for 50-sample impulses")
    return "+".join(evidence)


def _impulses(data, stem, log, checks):
    rows = _csv_rows(data, _WIND_RECORD, log)
    hashes = checks.records(rows, data, wind_impulses=True)
    digest = hashlib.sha256(b"".join(hashes)).hexdigest()
    log["boundaries"] = _boundaries(rows, log)
    impulses = []
    for start in range(0, len(rows), 50):
        block = rows[start : start + 50]
        where = f"rows {start}..{start + 49}"
        sessions = {r.get("session_id") for r in block}
        settings = {wind._setting(r) for r in block}
        _check(len(sessions) == len(settings) == 1, f"{where}: session or setting change")
        hatch = [_number(r["hatch"], "hatch") for r in block]
        _check(
            len(set(hatch)) == 1 and 0 <= hatch[0] <= 45,
            f"{where}: nonconstant or invalid hatch {hatch}",
        )
        impulse_digest = hashlib.sha256(b"".join(hashes[start : start + 50])).hexdigest()
        if impulse_digest in checks.prior:
            checks.reject(f"Phase 0 duplicate impulse at row {start}")
        load, osr = settings.pop()
        impulses.append(
            dict(
                session_id=sessions.pop(),
                start_timestamp=float(block[0]["timestamp"]),
                end_timestamp=float(block[-1]["timestamp"]),
                content_sha256=impulse_digest,
                load_out=load,
                osr_downwind=osr,
                hatch=hatch[0],
                **{k: [_reading(r[k]) for r in block] for k in wind.SIGNALS},
            )
        )
    log["impulses"] = len(impulses)
    return dict(experiment_id=stem, content_sha256=digest, impulses=impulses)


def decode_eth_wt_intake_impulse_zip(zip_bytes, *, prior=None):
    return _eth_zip(zip_bytes, _impulses, prior=prior)


def _changes(data, stem, log, checks):
    rows = _csv_rows(data, _WIND | {"load_in"}, log)
    checks.records(rows, data, wind_impulses=False)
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


def _fixed_light_columns(row):
    return [key for key in row if re.fullmatch(r"l_\d\d|camera|(?:t|diode)_vis_\d+", key)]


def _light_rows(data, stem, log, checks):
    rows = _csv_rows(data, _LIGHT, log)
    checks.records(rows, data, wind_impulses=False)
    fixed = _fixed_light_columns(rows[0])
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
        for key in ("integration_time", "photodiode_size"):
            _check(record[key] >= 0, f"negative {key}")
        _check(osr > 0, "non-positive osr")
        if "ir_max" in row:
            record["ir_max"] = _number(row["ir_max"], "ir_max")
            _check(record["ir_max"] > 0, "non-positive ir_max")
        for key in ("saturated", "adjudicated"):
            if key in row:
                record[key] = light._flag(row[key])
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
    header = next(lines, "").rstrip("\r\n")
    tabs = "\t" in header
    if tabs:
        header = re.sub(r"[^\S\t]+$", "", header)
        unpadded = header.rstrip("\t")
        pad_tabs = len(header) - len(unpadded)
        fields = [" ".join(k.split()) for k in unpadded.split("\t")]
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
        raw = bool({"ox/red", "half cycle"} & columns)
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
        if tabs:
            values = [v.strip() for v in text.rstrip("\r\n").split("\t")]
            # Preserve a blank measurement in the last named column.
            for _ in range(pad_tabs):
                if len(values) <= len(fields) or values[-1]:
                    break
                values.pop()
        else:
            values = text.split()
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


def _pair_cell(cell, sweeps, discharge, log, metadata=None):
    """Only documented, direct even t / odd t+1 pairs are interpretable."""
    log.update(state_v_cycles=list(sweeps), odd_discharge_cycles=list(discharge))
    _check(
        metadata and type(metadata.get("cycle_ids_reset")) is bool,
        "missing registered cycle origin",
    )
    first = 1 if metadata["cycle_ids_reset"] else 31
    _check(min(discharge) == first, "cycle origin conflicts with registration")
    definition = (
        "terminal_discharge_capacity" if log["capacity"]["raw"] else "odd_cycle_discharge_capacity"
    )
    _check(metadata.get("discharge_definition") == definition, "discharge definition conflict")
    _check(
        all(t > first and t % 2 == 0 for t in sweeps)
        and all(t >= first and t % 2 for t in discharge)
        and any(t + 1 in discharge for t in sweeps),
        f"ambiguous pairing: State V {list(sweeps)}, odd discharge {list(discharge)}",
    )
    record = capacity._scheduled_record(cell, sweeps, discharge, metadata)
    log.update(mapping="direct_even", **capacity.cell_provenance(record))
    return record


def _cambridge_members(archive, cells, key, prefix):
    """Resolve the signed mapping one-to-one before interpreting any cell."""
    names = [name for name in archive.namelist() if not name.endswith("/")]
    resolved = {}
    for cell in _CELLS:
        declared = cells.get(cell, {}).get(key, f"{prefix}{cell}.txt")
        if "/" in declared:
            path = PurePosixPath(declared)
            matches = [name for name in names if PurePosixPath(name) == path]
            _check(len(matches) == 1, f"{cell}: missing or ambiguous {key} {declared}")
            resolved[cell] = matches[0]
        else:
            resolved[cell] = _unique(names, declared)
    selected = set(resolved.values())
    _check(len(selected) == len(_CELLS), f"duplicate resolved {key} across cells")
    for name in names:
        if name not in selected:
            match = re.fullmatch(prefix + r"(\d+C\d+)\.txt", PurePosixPath(name).name)
            _check(not match or match[1] in _CELLS, f"unscheduled cell in {name}")
    return resolved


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
                    if digest != custody.CAMBRIDGE_SHA256[path.name]:
                        raise custody.ChecksumConflictError(
                            f"Cambridge SHA-256 mismatch: {path.name}"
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
            cells = (metadata or {}).get("cells", {})
            eis_members = _cambridge_members(eis, cells, "eis_member", "EIS_state_V_")
            cap_members = _cambridge_members(cap, cells, "capacity_member", "Data_Capacity_")
            errors = []
            for cell in _CELLS:
                state = {"member": eis_members[cell]}
                cycling = {"member": cap_members[cell]}
                log = logs[cell] = dict(eis=state, capacity=cycling)
                try:
                    with eis.open(state["member"]) as member:
                        sweeps = _spectra(member, state)
                    with cap.open(cycling["member"]) as member:
                        discharges = _discharges(member, cycling)
                    records[cell] = _pair_cell(cell, sweeps, discharges, log, metadata)
                except _FORMAT_ERRORS as exc:
                    errors.append(f"{cell}: {exc}")
            if errors:
                return {**_unsupported(errors[0], audit=audit), "diagnostics": errors}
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
    if name == "C":
        return result.get("native_events", [])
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
        session = None
        if name == "W" and "session_epoch" in group[0]["scope"]:
            session = dict(
                track="W", scope="continuous_session", epoch=group[0]["scope"]["session_epoch"]
            )
        for entry in group:
            # Keep every hashed field, including the ledger's 'previous' link.
            body = dict(entry)
            rid = body.pop("hash")
            events.append(
                dict(scope, event="issue", receipt_id=rid, action=body["action"], commitment=body)
            )
            if name == "W":
                field = body["scope"]
                if field == "trace" and body["explanation_dist"]["query"] is not None:
                    events.append(dict(scope, event="update", receipt_id=rid))
                    if session and group[2]["scope"]["session_trace_index"] == i + 1:
                        events.append(dict(session, event="update", receipt_id=rid))
                elif isinstance(field, dict) and "lag" in field:
                    if body["explanation_dist"]["query"] is not None:
                        events.append(dict(scope, event="read", receipt_id=group[1]["hash"]))
                    if session and field["session_trace_index"] is not None:
                        source = entries[field["session_trace_index"]]["hash"]
                        events.append(
                            dict(session, event="read", receipt_id=source, request_id=rid)
                        )
                    if field["expired_citation"]:
                        events.append(dict(scope, event="read", source_scope="expired"))
        if name == "L2" and isinstance(group[0]["scope"], dict):
            actions = group[1]["action"]
            routes = group[0]["diagnostic_request"]["always"][1]
            for j, (before, after, route) in enumerate(
                zip(actions["never"], actions["always"], routes, strict=True)
            ):
                dwell = dict(scope, receipt_id=group[1]["hash"], dwell=j)
                events.append(
                    dict(
                        dwell,
                        event="update",
                        before=before,
                        after=after,
                        setting_used=bool(route & 2),
                    )
                )
                if route & 2:
                    events.append(dict(dwell, event="read"))
        events.append(dict(scope, event="expire"))
        if session and (
            i + width == len(entries)
            or entries[i + width]["scope"].get("session_epoch") != session["epoch"]
        ):
            events.append(dict(session, event="expire"))
    return events


def _native_replay(tracks):
    events = {k: _native_events(k, tracks[k]) for k in ("W", "L1", "L2", "C")}
    audit = replay.audit_native_replay(
        {"W": events["W"], "L": events["L1"] + events["L2"], "C": events["C"]},
        expected_cells=capacity.AMBIENT_CELLS + capacity.HOT_CELLS,
        expected_ledger_heads={
            k: tracks[k]["commitment_hash"] for k in ("W", "L1", "L2") if "ledger" in tracks[k]
        },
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
        # Comparisons have already used exact amounts. Keep ordinary report
        # metrics numeric for existing readers, with rational bootstrap bounds
        # retained alongside their floating-point presentation.
        return float(value)
    if isinstance(value, (set, frozenset)):
        return [_json_value(v) for v in sorted(value)]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if k in ("lower_exact", "upper_exact"):
                result[k] = list(map(str, v)) if isinstance(v, list) else str(v)
            else:
                result[str(k)] = _json_value(v)
        return result
    return value


# Registration and execution --------------------------------------------------


def _scoring_spec(receipt, tag):
    if tag is None:
        return _REGISTRY, _COMMAND
    receipt = receipt.absolute()
    output = receipt.parent / "phase2_external_confirmation_report.json"
    prefix = _COMMAND.partition(" --receipt ")[0]
    # argparse needs the equals form for values that look like options.
    separator = "=" if tag.startswith("-") else " "
    paths = shlex.join(["--receipt", str(receipt), "--output", str(output)])
    return f"{_REGISTRY}-{tag.upper()}", f"{prefix} --format-correction{separator}{tag} {paths}"


def _register(receipt, protocol, synthetic_log, cambridge_metadata, format_correction=None):
    custody._require(
        re.fullmatch("[0-9a-fA-F]{64}", os.environ.get("HEGEL_DQ_REGISTRATION_KEY", "")),
        "Missing custodian authentication key",
    )
    transcript = synthetic_log.read_text(encoding="utf-8")
    chronology = json.loads(cambridge_metadata.read_text(encoding="utf-8"))
    custody._require(
        isinstance(chronology, dict)
        and chronology.keys()
        <= {
            "provenance",
            "cycle_ids_reset",
            "discharge_definition",
            "scheduled_last_even_cycle",
            "cells",
        },
        "Expected Cambridge chronology declaration",
    )
    registry_id, command = _scoring_spec(receipt, format_correction)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    return custody.build_registration_receipt(
        receipt,
        _ROOT,
        protocol_path=protocol,
        authors=[_LEAD],
        custodian=_LEAD,
        registry_id=registry_id,
        marquis2019_exposure="§10 exposure audit at d80b64979: sealed identifier only, no prior evaluation",
        synthetic_test_output=transcript,
        scoring_command=command,
        eth_catalogue_revision=ETH_CATALOGUE_REVISION,
        source_urls=SOURCE_URLS,
        cambridge_metadata=dict(
            **chronology,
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


def _prior_csv_hashes(*, record_hashes=None):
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
            if record_hashes is not None:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.reader(stream, strict=True)
                    fields = [k.strip() for k in next(reader, [])]
                    _check(
                        fields and all(fields) and len(fields) == len(set(fields)),
                        f"ambiguous Phase 0 CSV {path.name}",
                    )
                    for values in reader:
                        row = dict(zip(fields, (v.strip() for v in values), strict=True))
                        record_hashes.add(_record_digest(row))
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
    if md5 != PUBLISHED_ETH_MD5[name] or (expected is not None and sha256 != expected):
        which = "published MD5" if md5 != PUBLISHED_ETH_MD5[name] else "SHA-256"
        reason = f"{name} {which} mismatch"
        result = dict(status="checksum_conflict", reason=reason, passed=False)
        return result, dict(result, raw=raw)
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


def _failure(exc):
    status = "checksum_conflict" if isinstance(exc, custody.ChecksumConflictError) else "failed"
    return dict(status=status, passed=False, reason=f"{type(exc).__name__}: {exc}")


def _score(method, *args, **kwargs):
    """A failed endpoint cannot cancel independent tests on the same release."""
    try:
        result = method(*args, **kwargs)
        _check(isinstance(result, dict), "missing track result")
        return result
    except Exception as exc:
        return _failure(exc)


def _evaluate(token, staging):
    tracks, ancillary, eth = {}, {}, {}
    prior, hashes = {}, set()
    prior_failure = None
    try:
        prior = _prior_csv_hashes(record_hashes=hashes)
        hashes.update(prior.values())
    except Exception as exc:
        # Every ETH release requires the complete Phase 0 duplicate check.
        prior_failure = _failure(exc)

    handlers = {
        "wt_intake_impulse_v1": (tracks, "experiments", {"W": wind.run_track_w}),
        "lt_test_v1": (tracks, "records", {"L1": light.run_track_l1, "L2": light.run_track_l2}),
        "wt_changepoints_v1": (ancillary, "experiments", {"W": _ancillary_w}),
        "lt_walks_v1": (ancillary, "records", {"L": light.run_ancillary_lt_walks}),
    }
    for name, (target, key, methods) in handlers.items():
        if prior_failure:
            records = eth[name] = prior_failure
        else:
            try:
                records, eth[name] = _release(token, name, hashes, staging)
                if records["status"] == "ok":
                    _check(key in records, f"missing decoded {key}")
                elif records["status"] == "unsupported":
                    records = dict(records, status="failed", release_status="unsupported")
            except Exception as exc:
                records = eth[name] = _failure(exc)
        for label, method in methods.items():
            if records["status"] != "ok":
                target[label] = records
            elif name == "lt_walks_v1":
                target[label] = _score(
                    method, records[key], fixed_scope=tracks["L1"].get("fixed_scope")
                )
            else:
                target[label] = _score(method, records[key])
        del records

    directory = custody._CAMBRIDGE_DIR
    try:
        decoded = decode_cambridge_zips_authorized(
            directory / "EIS_data.zip", directory / "Capacity_data.zip", token=token
        )
        cambridge = decoded.pop("audit")
        cambridge["status"] = decoded["status"]
        if decoded["status"] == "ok":
            cells = decoded["cell_records"]
            tracks["C"] = _score(capacity.run_track_c, cells)
            nonlinear = _score(
                lambda: replay.run_track_s_cambridge_nonlinear(
                    _interpolate(cells), measure_timing=True
                )
            )
        else:
            tracks["C"] = nonlinear = decoded
    except Exception as exc:
        tracks["C"] = nonlinear = cambridge = _failure(exc)

    tracks["S"] = dict(
        native_replay=_score(_native_replay, tracks),
        cambridge_nonlinear=nonlinear,
        dfn_portability=_score(replay.run_track_s_dfn_portability),
    )
    return dict(
        phase0_csv_sha256=prior, eth=eth, cambridge=cambridge, tracks=tracks, ancillary=ancillary
    )


def _execute(receipt, output, staging, format_correction=None):
    registry_id, command = _scoring_spec(receipt, format_correction)
    for path in (output, Path(f"{output}.sha256")):
        custody._require(not os.path.lexists(path), f"One-shot output already exists: {path}")
    token = custody.issue_custodian_token(
        receipt,
        _ROOT,
        execute_one_shot=True,
        requested_eth_datasets=ALLOWED_ETH_DATASETS,
        expected_command=command,
        output_path=output,
    )
    try:
        registration, _ = custody._grant(token)
        custody._require(
            registration["source_urls"] == SOURCE_URLS
            and registration["eth_catalogue_revision"] == ETH_CATALOGUE_REVISION
            and registration["registry_id"] == registry_id
            and registration["scoring_command"] == command
            and str(Path(__file__).resolve().relative_to(_ROOT)) in registration["code_sha256"],
            "Registration differs from the Phase 2 runner manifest",
        )
        report = _evaluate(token, staging)
        tracks = report["tracks"]
        results = (
            *tracks.values(),
            *report["ancillary"].values(),
            *tracks["S"].values(),
            *tracks["S"]["dfn_portability"].values(),
        )
        report.update(
            registration=registration,
            completed_utc=datetime.now(timezone.utc).isoformat(),
            live_llm_calls_spent=sum(
                r.get("live_llm_calls_spent", 0) for r in results if isinstance(r, dict)
            ),
        )
        if format_correction is not None:
            report.update(
                initial_disposition_sha256=_INITIAL_DISPOSITION_SHA256,
                format_correction_tag=format_correction,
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
    parser.add_argument(
        "--format-correction",
        metavar="TAG",
        help="Section 2.5 rerun in a fresh receipt directory, with output named "
        "phase2_external_confirmation_report.json beside the receipt",
    )
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--synthetic-log", type=Path)
    parser.add_argument(
        "--cambridge-metadata",
        type=Path,
        help="Registration JSON with provenance, cycle_ids_reset (boolean), discharge_definition "
        "(terminal_discharge_capacity or odd_cycle_discharge_capacity) and optional "
        "scheduled_last_even_cycle by cell or cells with last_even_cycle and/or early_end_of_life",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--staging-dir", type=Path, help="Deposit immutable copies of received ETH ZIPs"
    )
    args = parser.parse_args(argv)
    tag = args.format_correction
    if tag is not None and not re.fullmatch("[a-z0-9_-]{1,16}", tag):
        parser.error("--format-correction requires 1 to 16 lowercase letters, digits, '_' or '-'")
    if args.register_only:
        if (
            not all((args.protocol, args.synthetic_log, args.cambridge_metadata))
            or args.output
            or args.staging_dir
        ):
            parser.error(
                "registration requires --protocol, --cambridge-metadata and --synthetic-log with --receipt"
            )
        _register(args.receipt, args.protocol, args.synthetic_log, args.cambridge_metadata, tag)
        print(f"Registered {args.receipt}")
    else:
        if not args.output or args.protocol or args.synthetic_log or args.cambridge_metadata:
            parser.error("execution requires --output with --receipt and optional --staging-dir")
        print(_execute(args.receipt, args.output, args.staging_dir, tag))


if __name__ == "__main__":
    main()
