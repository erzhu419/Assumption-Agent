"""Isolated Turn-10 Step B admission. Only the CLI initiates acquisition.

evaluate_admission_inventory accepts an in-memory mapping keyed by SOURCE_URLS.
The CLI writes only the canonical inventory and prints its detached Ed25519
signature. Supply a trusted raw 32-byte signing key with --signing-key to bind
the receipt to an operator. The default one-shot key attests no prior identity.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import tarfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

SATFC_REPO_URL = "https://github.com/newmanne/SATFC"
SATFC_PINNED_COMMIT = "13d57ca964a0f255550d654e5c567a5953e4791c"
SATFC_RAW_BASE = f"https://raw.githubusercontent.com/newmanne/SATFC/{SATFC_PINNED_COMMIT}"
_FCC = f"{SATFC_RAW_BASE}/simulator/src/dist/simulator_data/interference_data/nov2015"
_JAVA = f"{SATFC_RAW_BASE}/satfc/src/main/java/ca/ubc/cs/beta/stationpacking"
_ENCODER = f"{_JAVA}/solvers/sat/cnfencoder"
_UBC = "https://www.cs.ubc.ca/labs/algorithms/Projects/SATFC/data"
FRAME_ORDER = ("cacm", "feasibility_checker", "multiple_stages", "scoring")
_PRIMARY = "feasibility_checker"
CNF_PREFIX_BYTES = 4 * 1024 * 1024
EXTRA_PREFIX_BYTES = 262_144
SOURCE_URLS = {
    "license": f"{SATFC_RAW_BASE}/LICENSE",
    "license_full": f"{SATFC_RAW_BASE}/satfc/src/dist/license.txt",
    "domain": f"{_FCC}/Domain.csv",
    "interference": f"{_FCC}/Interference_Paired.csv",
    "sat_compressor": f"{_ENCODER}/SATCompressor.java",
    "compression_bijection": f"{_ENCODER}/base/CompressionBijection.java",
    "station_packing_instance": f"{_JAVA}/base/StationPackingInstance.java",
    "instance_deserializer": f"{_JAVA}/base/StationPackingInstanceDeserializer.java",
    "cacm_metadata": f"{_UBC}/cacm_results.csv",
    "cacm_extra": f"{_UBC}/extra_cacm_problem_info.csv",
    "cacm_cnf": f"{_UBC}/cacm_cnfs.tar.gz",
}
for _frame in FRAME_ORDER[1:]:
    SOURCE_URLS[f"{_frame}_metadata"] = f"{_UBC}/new_benchmarks/{_frame}.csv"
    SOURCE_URLS[f"{_frame}_cnf"] = f"{_UBC}/new_benchmarks/{_frame}_cnfs.tar.gz"
_PREFIX_LIMITS = {"cacm_extra": EXTRA_PREFIX_BYTES,
                  **{f"{frame}_cnf": CNF_PREFIX_BYTES for frame in FRAME_ORDER}}
_REPORTED_STATIONS = 2990
_REPORTED_CONSTRAINTS = 2_575_466

SCHEMA_VERSION = "hegel_dual.b_v21.admission_inventory.v1"
AUTHORIZATION_SCOPE = "TURN10_B_V21_ADMISSION_PROBE_HEADERS_AND_METADATA_ONLY"
STOP = "STOP_IRRECOVERABLE_PROVENANCE"
PENDING = "PENDING_SEPARATE_BODY_AND_LINEAGE_AUTHORIZATION"
INCOMPLETE = "INCOMPLETE_FETCH"
_LIMIT_NOTE = (
    "Headers alone cannot certify semantic variable identity. SATCompressor uses a fresh "
    "CompressionBijection<>() with first-encounter numbering. Opposite singleton-domain "
    "requests A=1 B=2 and A=2 B=1 can share station lists, channel unions and p cnf 2 2 "
    "headers while variable 1 has different physical meanings."
)


class AdmissionSanitizationError(ValueError):
    """No inventory may be released after a failed export check."""


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def _digest(data: bytes) -> dict:
    return {"file_bytes": len(data), "file_sha256": _sha(data)}


def _normalize(name: str) -> str:
    return re.sub(r"[ _-]+", "", name.strip().lower())


def _positive(token: str) -> int:
    if not (token.isascii() and token.isdecimal() and len(token) <= 10):
        raise ValueError("invalid coordinate")
    value = int(token)
    if value == 0:
        raise ValueError("zero coordinate")
    return value


def _fcc_rows(data, kind, stats):
    """Recognize headers by schema only. Never discard an arbitrary first row."""
    stats[f"{kind}_format"] = "headerless"
    malformed = f"malformed_{kind}_rows"
    stats[malformed] = 0
    with io.TextIOWrapper(io.BytesIO(data), "utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        first = True
        domain_prefix = None
        while True:
            try:
                row = [field.strip() for field in next(reader)]
            except StopIteration:
                return
            except csv.Error:
                stats[malformed] += 1
                first = False
                continue
            while row and not row[-1]:
                row.pop()
            if not row:
                stats[malformed] += 1
                continue
            prefixed = kind == "domain" and row[0].lower() in ("", "domain")
            if prefixed:
                row.pop(0)
            if first:
                first = False
                if row and _normalize(row[0]) in (
                    ("station", "stationid", "facilityid", "id") if kind == "domain"
                    else ("type", "constrainttype", "interferencetype")
                ):
                    stats[f"{kind}_format"] = "headered"
                    if kind == "domain" and (len(row) < 2 or any(
                            not re.fullmatch(r"(?:(?:ch|channels?|domain)[0-9]*|[0-9]+)", _normalize(label))
                            for label in row[1:])):
                        stats[malformed] += 1
                    if kind == "interference" and (
                        len(row) < 5 or _normalize(row[1]) not in ("ch1", "channel1", "sourcechannel")
                        or _normalize(row[2]) not in ("ch2", "channel2", "targetchannel")
                        or _normalize(row[3]) not in ("st1", "station1", "stationid1", "sourcestation")
                        or _normalize(row[4]) not in ("st2", "station2", "stationid2", "targetstation")
                    ):
                        stats[malformed] += 1
                    continue
            if kind == "domain":
                if domain_prefix is None:
                    domain_prefix = prefixed
                    stats["domain_has_prefix_column"] = prefixed
                elif domain_prefix != prefixed:
                    stats[malformed] += 1
                    continue
            if row:
                yield row
            else:
                stats[malformed] += 1


_DELTAS = {
    "CO": (0,), "COCHANNEL": (0,), "CO-CHANNEL": (0,),
    "ADJ": (-1, 1), "ADJ1": (-1, 1), "ADJ2": (-2, 2),
    "ADJ+1": (1,), "ADJ-1": (-1,), "ADJ+2": (2,), "ADJ-2": (-2,),
}
_FCC_ERRORS = (
    "empty_domain_stations", "duplicate_station_rows", "duplicate_domain_channels",
    "malformed_domain_rows", "malformed_interference_rows", "unknown_station_references",
    "self_interference_count", "asymmetric_pair_count",
)
_FCC_INFORMATIONAL = ("zero_neighbor_interference_rows", "out_of_domain_channel_references")


def inspect_fcc_tables(domain_bytes: bytes, interference_bytes: bytes) -> dict:
    """Count each anchor-to-neighbor constraint and audit its reverse orientation."""
    stats = dict.fromkeys(_FCC_ERRORS + _FCC_INFORMATIONAL, 0)
    stats.update(domain=_digest(domain_bytes), interference=_digest(interference_bytes),
                 domain_has_prefix_column=False, interference_row_count=0,
                 interference_constraint_pairs_count=0)
    domains = {}
    coordinates = 0
    for row in _fcc_rows(domain_bytes, "domain", stats):
        try:
            station = _positive(row[0])
            channels = [_positive(field) for field in row[1:]]
        except ValueError:
            stats["malformed_domain_rows"] += 1
            continue
        if station in domains:
            stats["duplicate_station_rows"] += 1
            continue
        stats["empty_domain_stations"] += int(not channels)
        stats["duplicate_domain_channels"] += len(channels) - len(set(channels))
        domains[station] = {}
        for channel in set(channels):
            domains[station][channel] = coordinates
            coordinates += 1
    all_channels = {ch for domain in domains.values() for ch in domain}
    stats.update(station_count=len(domains), domain_entry_count=coordinates,
                 min_channel=min(all_channels, default=None), max_channel=max(all_channels, default=None))

    def reference(station, channel):
        if station not in domains:
            stats["unknown_station_references"] += 1
        elif channel not in domains[station]:
            stats["out_of_domain_channel_references"] += 1
        else:
            return domains[station][channel]
        return None

    # One compact integer key per unordered pair, two bits for observed directions.
    directions = {}
    for row in _fcc_rows(interference_bytes, "interference", stats):
        stats["interference_row_count"] += 1
        try:
            ch1, ch2, anchor, *others = map(_positive, row[1:])
            if ch2 - ch1 not in _DELTAS.get(row[0].upper(), ()):
                raise ValueError
        except ValueError:
            stats["malformed_interference_rows"] += 1
            continue
        left = reference(anchor, ch1)
        if not others:
            stats["zero_neighbor_interference_rows"] += 1
            continue
        stats["interference_constraint_pairs_count"] += len(others)
        for station in others:
            right = reference(station, ch2)
            if anchor == station:
                stats["self_interference_count"] += 1
            elif left is not None and right is not None:
                key = min(left, right) * coordinates + max(left, right)
                directions[key] = directions.get(key, 0) | (1 if left < right else 2)
    stats.update(symmetry_checked=True, unique_undirected_pairs=len(directions),
                 asymmetric_pair_count=sum(bits != 3 for bits in directions.values()),
                 reported_stations=_REPORTED_STATIONS, reported_constraints=_REPORTED_CONSTRAINTS,
                 matches_reported_stations=len(domains) == _REPORTED_STATIONS,
                 matches_reported_constraints=len(directions) == _REPORTED_CONSTRAINTS)
    stats["valid"] = bool(coordinates) and not any(stats[key] for key in _FCC_ERRORS)
    return stats


# Only these structural labels may cross the boundary. Even a denied column's
# header can itself contain a path, an answer or a solver identifier.
_SCHEMA_FIELDS = {
    "timestamp": ("timestamp", "request timestamp", "trajectory timestamp"),
    "trajectory_id": ("trajectory id", "trajectory identifier"),
    "profile_ancestry": ("profile ancestry", "parent profile id", "profile lineage"),
    "per_request_domains": ("per request domains", "per request domain", "request domains",
                            "request domain", "station domains", "per request station domains"),
    "clearing_policy": ("clearing policy", "clearing policy id"),
    "variable_dictionary": ("variable dictionary", "var dictionary", "var dict", "variable map",
                            "variable mapping", "variable bijection", "variable dictionary id"),
}
ALLOWLISTED_METADATA_COLUMNS = frozenset({
    "test name", "uhfonly", "popvalues", "seed", "test subtype", "problemnumber", "stations",
    "request id", "original request id", "profile id", "interference model", "encoder settings",
    *(label for fields in _SCHEMA_FIELDS.values() for label in fields),
})
FORBIDDEN_SEALED_COLUMNS = frozenset({
    "result", "cputime", "walltime", "greedy", "assignment", "previous assignment",
    "retained assignment", "name", "filename", "path", "solver", "solver name", "status",
    "outcome", "runtime", "time", "sat", "unsat", "solved", "answer", "solution",
    "model", "witness", "score", "cost", "certificate", "conflicts", "decisions",
    "timeout", "memory", "label", "objective", "filepath", "url",
})
_LABELS = {_normalize(label): label for label in
           ALLOWLISTED_METADATA_COLUMNS | FORBIDDEN_SEALED_COLUMNS}
_PROFILE = ("uhfonly", "popvalues", "seed")
_PROBLEM = _PROFILE + ("problemnumber",)
_MISSING = frozenset(("", "-", "na", "n/a", "none", "null", "nan", "unknown", "[]", "{}"))


def _columns(row):
    keys = [_normalize(field) for field in row]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("ambiguous CSV schema")
    return [_LABELS.get(key, f"sealed_column_{i:02d}") for i, key in enumerate(keys, 1)]


def _denial(frame, source, column, reason, rows):
    return dict(frame=frame, source_name=source, column_name=column, reason=reason, rows_sealed=rows)


def _column_denials(frame, source, columns, count):
    def reason(label):
        if label in FORBIDDEN_SEALED_COLUMNS:
            return "SEALED_OUTCOME_OR_IDENTIFIER"
        if label == "stations":
            return "RAW_STATION_LIST"
        return "DEFAULT_DENY"

    return [_denial(frame, source, label, reason(label), count) for label in columns]


def _schema_flags(columns):
    return {f"has_explicit_{key}": bool(set(columns).intersection(fields))
            for key, fields in _SCHEMA_FIELDS.items()}


def _opaque(values):
    return _sha(canonical_json(values)) if all(values) else None


def _structural_value(field):
    value = field.strip()
    return "" if value.lower() in _MISSING else value


def _strata_row_counts(sizes, prefix=""):
    return {f"{prefix}stratum_{i:02d}": n for i, n in enumerate(sorted(sizes, reverse=True), 1)}


def inspect_metadata_csv(frame: str, csv_bytes: bytes, *, has_extra_problem_info_file=False) -> dict:
    """Compute aggregate counts in isolation. No identifier or per-row hash is released."""
    if frame not in FRAME_ORDER or type(has_extra_problem_info_file) is not bool:
        raise ValueError("unrecognized frame")
    if has_extra_problem_info_file and frame != "cacm":
        raise ValueError("unexpected companion")
    reader = csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"), newline=""), strict=True)
    columns = _columns(next(reader, []))
    allowed = [key for key in columns if key in ALLOWLISTED_METADATA_COLUMNS]
    indexes = {key: columns.index(key) for key in allowed}
    # Select by schema, never by the labels or observed frequencies.
    has_subtype = "test subtype" in indexes
    missing = dict.fromkeys(allowed, 0)
    counts = Counter()
    name_counts = Counter()
    joint_counts = Counter()
    profiles = {keys: defaultdict(set) for keys in (_PROFILE, ("seed",), _PROBLEM)}
    numbers = set()
    rows = joint_basis = 0
    for row in reader:
        if len(row) != len(columns):
            raise ValueError("ragged metadata")
        rows += 1
        if "stations" in indexes and not re.fullmatch(r"[0-9]*", row[indexes["stations"]].strip()):
            # One non-count seals the entire column, including its missingness.
            indexes.pop("stations")
            missing.pop("stations")
            allowed.remove("stations")
        fields = {k: _structural_value(row[i]) for k, i in indexes.items()}
        for key in indexes:
            missing[key] += int(not fields[key])
        name = _opaque([fields.get("test name", "")])
        if name:
            name_counts[name] += 1
        stratum = _opaque([fields["test subtype"]]) if has_subtype else name
        if stratum:
            counts[stratum] += 1
            if name and has_subtype:
                joint_counts[name, stratum] += 1
            if (any(fields.get(k) for k in _SCHEMA_FIELDS["per_request_domains"])
                    and any(fields.get(k) for k in _SCHEMA_FIELDS["variable_dictionary"])):
                joint_basis += 1
        number = _opaque([fields.get("problemnumber", "")])
        if number:
            numbers.add(number)
        for keys, groups in profiles.items():
            token = _opaque([fields.get(key, "") for key in keys])
            if token:
                strata = groups[token]
                if stratum:
                    strata.add(stratum)

    def shared(keys):
        return sum(len(s) >= 2 for s in profiles[keys].values())

    sealed = [key for key in columns if key not in allowed]
    return {
        **_digest(csv_bytes), "row_count": rows, "allowlisted_columns": allowed,
        "sealed_columns": sealed, "missingness_by_allowlisted_column": missing,
        "opaque_strata_count": len(counts),
        "opaque_strata_row_counts": _strata_row_counts(counts.values()),
        "opaque_test_name_strata_count": len(name_counts),
        "opaque_test_name_strata_row_counts": _strata_row_counts(name_counts.values(), "name_"),
        "opaque_joint_treatment_strata_count": len(joint_counts),
        "opaque_joint_treatment_strata_row_counts": _strata_row_counts(joint_counts.values(), "joint_"),
        "candidate_frame": frame == _PRIMARY, "distinct_opaque_seed_count": len(profiles[("seed",)]),
        "distinct_opaque_problem_number_count": len(numbers),
        "distinct_opaque_profile_tuple_count": len(profiles[_PROFILE]),
        "cross_stratum_shared_profile_overlap": {
            "uhfonly_popvalues_seed": shared(_PROFILE), "seed_only": shared(("seed",)),
        },
        "cross_stratum_shared_problem_overlap": shared(_PROBLEM),
        "rows_with_domain_and_dictionary": joint_basis,
        **_schema_flags(allowed), "has_extra_problem_info_file": has_extra_problem_info_file,
        "denial_log": _column_denials(frame, f"{frame}_metadata", sealed, rows),
    }


def _check_prefix(data, total, limit):
    if type(total) is not int or len(data) > min(limit, total):
        raise ValueError("invalid prefix extent")


def inspect_extra_cacm_problem_info(prefix_bytes: bytes, total_bytes: int) -> dict:
    """Seal all fields, including counts, on this companion source."""
    _check_prefix(prefix_bytes, total_bytes, EXTRA_PREFIX_BYTES)
    data = prefix_bytes
    partial = len(data) < total_bytes
    if partial:
        data = data[:data.rfind(b"\n") + 1]
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    labels = _columns(next(reader, []))
    rows = 0
    try:
        for row in reader:
            if len(row) != len(labels):
                raise ValueError("ragged companion metadata")
            rows += 1
    except csv.Error as error:
        # A cut through a multi-line quoted field can survive the newline trim.
        if not partial or str(error) != "unexpected end of data":
            raise
    return {
        "prefix_bytes_fetched": len(prefix_bytes), "total_bytes": total_bytes,
        "prefix_rows_checked": rows, "sealed_columns": labels,
        "has_stations_column": "stations" in labels,
        "has_assignment_column_sealed": "assignment" in labels,
        "has_per_request_domain_column": _schema_flags(labels)["has_explicit_per_request_domains"],
        "denial_log": _column_denials("cacm", "cacm_extra", labels, rows),
    }


class _GzipPrefix(io.RawIOBase):
    """Inflate bounded chunks. Exhausting a range mid-block is normal EOF."""

    def __init__(self, data):
        self.data = memoryview(data)
        self.inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self.remaining = 512 * 1024 * 1024  # secondary bound on expansion

    def readable(self):
        return True

    def readinto(self, buffer):
        while not self.inflater.eof:
            chunk = self.inflater.unconsumed_tail
            if not chunk:
                chunk, self.data = self.data[:16384], self.data[16384:]
            out = self.inflater.decompress(chunk, len(buffer))
            if not out and not chunk:
                break
            if out:
                self.remaining -= len(out)
                if self.remaining < 0:
                    raise ValueError("excessive archive expansion")
                buffer[:len(out)] = out
                return len(out)
        return 0


def _skip(stream, remaining):
    """Displace opaque compressed member data by size only, never by line."""
    while remaining:
        part = stream.read(min(65536, remaining))
        if not part:
            return False
        remaining -= len(part)
    return True


_ANSWER = re.compile(rb"(?<![a-z0-9])(?:unsat|sat|infeasible|feasible|true|false)(?![a-z0-9])")
_EXTENSIONS = {".cnf", ".dimacs", ".txt", ".gz", ".bz2", ".xz"}
_DIMACS = re.compile(rb"p[ \t]+cnf[ \t]+([0-9]{1,19})[ \t]+([0-9]{1,19})[ \t]*")
_VAR_DICT = re.compile(
    rb"c\s+(?:var(?:iable)?(?:_?id)?[ :=\t]+[1-9]\d*[ ,\t]+station(?:_?id)?[ :=\t]+[1-9]\d*"
    rb"[ ,\t]+channel(?:_?id)?[ :=\t]+[1-9]\d*|(?:var[ \t]+)?[1-9]\d*\s*(?:=|->)\s*"
    rb"\(\s*[1-9]\d*\s*,\s*[1-9]\d*\s*\))\s*", re.I)
_DOMAIN_COMMENT = re.compile(
    rb"c\s+per_request_domain\s+station(?:_?id)?[ :=\t]+[1-9]\d*\s+channels[ :=\t]+"
    rb"[1-9]\d*(?:,[1-9]\d*)*\s*", re.I)
_CNF_COUNTS = (
    "members_inspected_in_prefix", "gzipped_cnf_members_in_prefix",
    "cnf_members_with_p_cnf_header", "clause_body_lines_read",
    "members_with_comment_lines", "total_comment_lines_sealed",
    "members_with_structured_var_dict_comment", "members_with_answer_bearing_filename_tokens",
    "members_with_explicit_per_request_domain_comment", "members_with_domain_and_dictionary",
)
_BOUNDS = ("vars_min", "vars_max", "clauses_min", "clauses_max")
_GZIP_HEADER_LIMIT = 128 * 1024


class _GzipMemberHeader(io.RawIOBase):
    """Track unread compressed tar bytes while emitting one DIMACS byte at a time."""

    def __init__(self, stream, remaining, magic):
        self.stream = stream
        self.remaining = remaining
        self.inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self.inflater.decompress(magic, 1)

    def readable(self):
        return True

    def readinto(self, buffer):
        while not self.inflater.eof:
            chunk = self.inflater.unconsumed_tail
            if not chunk and self.remaining:
                chunk = self.stream.read(min(4096, self.remaining))
                self.remaining -= len(chunk)
            # Never inflate ahead of the parser, even within a DEFLATE block.
            byte = self.inflater.decompress(chunk, 1)
            if byte:
                buffer[:1] = byte
                return 1
            if not chunk:
                break
        return 0


def _header_tail(stream, size, initial):
    """Consume one header line only, including on CR-only or mixed line endings."""
    line = bytearray(initial)
    raw = getattr(stream, "raw", None)
    while size:
        byte = stream.read(1)
        if not byte:
            if isinstance(raw, _GzipMemberHeader) and raw.inflater.eof:
                break  # Complete gzip member ending without a newline.
            return None, size
        size -= 1
        if byte in (b"\n", b"\r"):
            if byte == b"\r" and initial == b"c" and size and stream.peek(1)[:1] == b"\n":
                stream.read(1)
                size -= 1
            break
        # Oversized lines are sealed and cannot provide structured evidence.
        if len(line) <= 65536:
            line.extend(byte)
    else:
        if isinstance(raw, _GzipMemberHeader) and not raw.inflater.eof:
            return None, size  # Output limit, not a line ending.
    return (bytes(line) if len(line) <= 65536 else initial), size


def _inspect_member(stream, size, stats):
    """Return the compressed or plain tar bytes still to skip, excluding padding."""
    first = stream.read(1) if size else b""
    if size < 2 or first != b"\x1f":
        return _inspect_header(stream, size, first, stats)
    magic = first + stream.read(1)
    if magic != b"\x1f\x8b":
        return size - len(magic)
    stats["gzipped_cnf_members_in_prefix"] += 1
    raw = _GzipMemberHeader(stream, size - len(magic), magic)
    with io.BufferedReader(raw, buffer_size=1) as header:
        _inspect_header(header, _GZIP_HEADER_LIMIT, header.read(1), stats)
    return raw.remaining


def _inspect_header(stream, size, initial, stats):
    """No line operation is possible after p or a non-header byte."""
    comments = 0
    mapping = domains = False
    while initial:
        size -= 1
        if initial not in (b"c", b"p"):
            break
        line, size = _header_tail(stream, size, initial)
        if line is None:
            break
        if initial == b"p":
            match = _DIMACS.fullmatch(line)
            if match:
                stats["cnf_members_with_p_cnf_header"] += 1
                stats["members_with_structured_var_dict_comment"] += int(mapping)
                stats["members_with_explicit_per_request_domain_comment"] += int(domains)
                stats["members_with_domain_and_dictionary"] += int(mapping and domains)
                for label, number in zip(("vars", "clauses"), map(int, match.groups())):
                    lo, hi = f"{label}_min", f"{label}_max"
                    stats[lo] = number if stats[lo] is None else min(stats[lo], number)
                    stats[hi] = number if stats[hi] is None else max(stats[hi], number)
            break
        comments += 1
        mapping |= bool(_VAR_DICT.fullmatch(line))
        domains |= bool(_DOMAIN_COMMENT.fullmatch(line))
        initial = stream.read(1) if size else b""
    stats["members_with_comment_lines"] += int(comments > 0)
    stats["total_comment_lines_sealed"] += comments
    return size


def _pax_fields(data):
    """Accept ordinary POSIX path/size overrides. Sparse layouts are unsupported."""
    fields = {}
    while data:
        length, _, _ = data.partition(b" ")
        if not re.fullmatch(rb"[0-9]{1,7}", length) or not 0 < int(length) <= len(data):
            raise ValueError("invalid pax length")
        record, data = data[:int(length)], data[int(length):]
        key, sep, value = record[len(length) + 1:-1].partition(b"=")
        if not sep or not record.endswith(b"\n") or b"sparse" in key.lower():
            raise ValueError("unsupported pax record")
        if key in (b"path", b"size"):
            fields[key] = value
    return fields


def _cnf_denials(frame, stats):
    return [
        _denial(frame, f"{frame}_cnf", "filename", "SEALED_MEMBER_PATH",
                stats["members_inspected_in_prefix"]),
        _denial(frame, f"{frame}_cnf", "comment", "SEALED_FREE_TEXT",
                stats["total_comment_lines_sealed"]),
    ]


def inspect_cnf_archive_header_prefix(frame: str, prefix_bytes: bytes, total_bytes: int) -> dict:
    """Scan tar blocks directly. No filesystem extraction or member iterator."""
    if frame not in FRAME_ORDER:
        raise ValueError("unrecognized frame")
    _check_prefix(prefix_bytes, total_bytes, CNF_PREFIX_BYTES)
    stats = dict.fromkeys(_CNF_COUNTS, 0)
    stats.update(dict.fromkeys(_BOUNDS))
    depths = Counter()
    extensions = Counter()
    overrides = {}
    with io.BufferedReader(_GzipPrefix(prefix_bytes)) as stream:
        while True:
            block = stream.read(512)
            if len(block) < 512 or not any(block):
                break
            info = tarfile.TarInfo.frombuf(block, "utf-8", "surrogateescape")
            if info.size < 0 or info.type == tarfile.GNUTYPE_SPARSE:
                raise ValueError("unsupported tar layout")
            if info.type in (tarfile.GNUTYPE_LONGNAME, tarfile.XHDTYPE, tarfile.XGLTYPE):
                if info.size > 262144:
                    raise ValueError("oversized tar metadata")
                data = stream.read(info.size)
                if len(data) != info.size or not _skip(stream, -info.size % 512):
                    break
                if info.type == tarfile.GNUTYPE_LONGNAME:
                    overrides[b"path"] = data.rstrip(b"\0")
                else:
                    fields = _pax_fields(data)
                    if fields and info.type == tarfile.XGLTYPE:
                        raise ValueError("unsupported global path or size")
                    overrides.update(fields)
                continue
            path = overrides.get(b"path", info.name.encode("utf-8", "surrogateescape"))
            size = info.size
            if b"size" in overrides:
                if not re.fullmatch(rb"\d{1,19}", overrides[b"size"]):
                    raise ValueError("invalid pax size")
                size = int(overrides[b"size"])
            overrides.clear()
            remaining = size
            if info.type in (tarfile.REGTYPE, tarfile.AREGTYPE):
                stats["members_inspected_in_prefix"] += 1
                path = path.lower().replace(b"\\", b"/")
                stats["members_with_answer_bearing_filename_tokens"] += int(bool(_ANSWER.search(path)))
                depth = sum(component not in (b"", b".") for component in path.split(b"/"))
                depths[f"depth_{depth}"] += 1
                suffix = path.split(b"/")[-1].rpartition(b".")
                ext = (suffix[1] + suffix[2]).decode("ascii", "replace") if suffix[1] else ""
                extensions[ext if ext in _EXTENSIONS else "other" if ext else "none"] += 1
                remaining = _inspect_member(stream, size, stats)
            if not _skip(stream, remaining + (-size % 512)):
                break
    return {
        **stats, "prefix_bytes_fetched": len(prefix_bytes), "total_bytes": total_bytes,
        "path_depth_histogram": dict(depths), "extension_histogram": dict(extensions),
        "comment_text_sealed": True, "filenames_sealed": True,
        "sampling_scope": "BOUNDED_HEADER_PREFIX_ONLY", "denial_log": _cnf_denials(frame, stats),
    }


@dataclass(frozen=True)
class FetchedSource:
    data: bytes
    total_bytes: int


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch(opener, alias):
    limit = _PREFIX_LIMITS.get(alias)
    headers = {"Accept-Encoding": "identity"}
    if limit:
        headers["Range"] = f"bytes=0-{limit - 1}"
    url = SOURCE_URLS[alias]
    with opener.open(Request(url, headers=headers), timeout=60) as response:
        if (response.geturl() != url or response.status != (206 if limit else 200)
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
            raise ValueError("unexpected response")
        length = response.headers.get("Content-Length")
        if limit:
            match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise ValueError("missing range identity")
            last, total = map(int, match.groups())
            expected = min(total, limit)
            if not total or last + 1 != expected or (length is not None and int(length) != expected):
                raise ValueError("incorrect prefix extent")
            data = response.read(expected)
        else:
            if response.headers.get("Content-Range") is not None:
                raise ValueError("unexpected partial resource")
            data = response.read()
            expected = total = int(length) if length is not None else len(data)
        if not data or len(data) != expected:
            raise ValueError("incomplete response")
        return FetchedSource(data, total)


def fetch_pinned_sources() -> dict[str, FetchedSource]:
    """One pass, in protocol order. Missing aliases force INCOMPLETE_FETCH."""
    opener = build_opener(_NoRedirect())
    sources = {}
    for alias in SOURCE_URLS:
        try:
            sources[alias] = _fetch(opener, alias)
        except HTTPError as error:
            error.close()
        except (HTTPException, OSError, ValueError):
            pass  # never propagate response content, URLs or failure text into the inventory
    return sources


# Standard GPL v3 text with whitespace collapsed and FSF link schemes normalized.
# Both pinned license files also have separate byte-for-byte source digests.
_GPL3_SHA256 = "0366f6619935ba5e41cf905e400e53d1a491751f103d3739d9e0aec22e171d92"
_LICENSE_SOURCES = ("license_full", "license")


def _allowlist_digest():
    return _sha(canonical_json({
        "allowlisted_columns": sorted(ALLOWLISTED_METADATA_COLUMNS),
        "sealed_columns": sorted(FORBIDDEN_SEALED_COLUMNS),
        "schema_fields": _SCHEMA_FIELDS, "extensions": sorted(_EXTENSIONS),
        "mapping_pattern": _VAR_DICT.pattern.decode(), "domain_pattern": _DOMAIN_COMMENT.pattern.decode(),
        "default": "DENY", "stations": "INTEGER_COUNT_ONLY", "missing_tokens": sorted(_MISSING),
    }))


def _disposition(fcc, frames, licensed, missing, failed):
    meta = frames[_PRIMARY]["metadata"] or {}
    cnf = frames[_PRIMARY]["cnf_header_prefix"] or {}
    unresolved = [
        "certified_two_way_semantic_bijection", "body_level_clause_reproduction",
        "authenticated_exporter_order_and_encoder_settings", "auxiliary_or_preprocessing_translation",
        "original_query_identity", "active_station_identity", "request_interference_model",
        "per_request_basis_alignment_and_coverage", "clearing_policy_authentication",
        "predeclared_treatment_identity",
        "trajectory_chronology", "profile_ancestry_authentication",
        "cross_treatment_lineage_independence", "dependency_and_near_duplicate_grouping",
        "fold_feasibility", "treatment_substitution_for_families", "data_rights_confirmation",
    ]
    if not licensed:
        unresolved.append("code_license_confirmation")
    if not fcc or not fcc["valid"]:
        unresolved.append("fcc_table_consistency")
    if not fcc or not (fcc["matches_reported_stations"] and fcc["matches_reported_constraints"]):
        unresolved.append("fcc_nov2015_inventory")
    if missing:
        unresolved.append("required_source_fetch")
    if failed:
        unresolved.append("source_schema_or_archive_integrity")

    def populated(field):
        rows = meta.get("row_count", 0)
        missingness = meta.get("missingness_by_allowlisted_column", {})
        return any(missingness.get(key, rows) < rows for key in _SCHEMA_FIELDS[field])

    for key, label in (("timestamp", "explicit_trajectory_timestamps"),
                       ("trajectory_id", "explicit_trajectory_id"),
                       ("profile_ancestry", "explicit_profile_ancestry"),
                       ("clearing_policy", "explicit_clearing_policy")):
        if not populated(key):
            unresolved.append(label)
    strata = meta.get("opaque_strata_count", 0)
    if strata != 5 and meta.get("opaque_joint_treatment_strata_count", 0) != 5:
        unresolved.append("five_predeclared_treatments")
    header_domains = cnf.get("members_with_explicit_per_request_domain_comment", 0) > 0
    header_map = cnf.get("members_with_structured_var_dict_comment", 0) > 0
    has_domains = populated("per_request_domains") or header_domains
    has_map = populated("variable_dictionary") or header_map
    # A complementary pair of source schemas is only a lead for a later
    # authorized replay. Never join requests or infer cross-source identity.
    basis = (meta.get("rows_with_domain_and_dictionary", 0)
             or cnf.get("members_with_domain_and_dictionary", 0)
             or (populated("per_request_domains") and header_map)
             or (populated("variable_dictionary") and header_domains))
    if not has_domains:
        unresolved.append("per_request_domain_provenance_in_feasibility_checker")
    if not has_map:
        unresolved.append("variable_dictionary_in_feasibility_checker")
    if has_domains and has_map and not basis:
        unresolved.append("cooccurring_domain_and_dictionary_provenance")
    if missing:
        return INCOMPLETE, unresolved
    if (failed or not licensed or not fcc or not fcc["valid"] or not fcc["matches_reported_stations"]
            or not fcc["matches_reported_constraints"] or not 1 <= strata <= 5
            or not has_map or not has_domains or not basis):
        return STOP, unresolved
    return PENDING, unresolved


def _assemble(digests, licensed, fcc, frames):
    _require(type(licensed) is bool and (not licensed or any(key in digests for key in _LICENSE_SOURCES)))
    missing = [key for key in SOURCE_URLS if key not in digests]
    failed = []
    denials = []
    for frame in FRAME_ORDER:
        sections = frames[frame]
        for kind, alias in _sections(frame):
            section = sections[kind]
            if section is None:
                if alias in digests:
                    failed.append(alias)
            elif kind == "cnf_header_prefix":
                denials.extend(_cnf_denials(frame, section))
            else:
                count = section["row_count" if kind == "metadata" else "prefix_rows_checked"]
                denials.extend(_column_denials(frame, alias, section["sealed_columns"], count))
    status, unresolved = _disposition(fcc, frames, licensed, missing, failed)
    inventory = {
        "schema_version": SCHEMA_VERSION, "authorization_scope": AUTHORIZATION_SCOPE,
        "prohibited_actions_confirmed_zero": dict.fromkeys((
            "clause_body_analysis", "client_matching", "opportunity_mining", "scoring",
            "solver_calls", "manifest_freeze", "census", "custody_reservation", "real_k1_k3",
        ), 0),
        "exposure_history": [
            "Public satfc_benchmark.pdf aggregate outcome distributions previously exposed.",
            "Turn-10 isolated FCC tables, allowlisted metadata and bounded CNF headers only.",
        ],
        "satfc_pinned_commit": SATFC_PINNED_COMMIT,
        "rights": {"code_license": "GPL-3.0" if licensed else "UNVERIFIED",
                   "code_license_verified": licensed, "data_rights_require_separate_verification": True,
                   "data_rights": "REQUIRES_SEPARATE_VERIFICATION"},
        "frame_order": list(FRAME_ORDER), "fcc_tables": fcc, "frames": frames,
        "digests": {"parser_sha256": _sha(Path(__file__).read_bytes()),
                    "allowlist_sha256": _allowlist_digest(), "source_digests": digests},
        "asymmetric_header_limit_note": _LIMIT_NOTE, "custodian_status": status,
        "unresolved_fields": unresolved, "denial_log": denials,
        "fetch_failures": missing, "inspection_failures": failed,
    }
    inventory["digests"]["extraction_sha256"] = _sha(canonical_json(inventory))
    return inventory


def _sections(frame):
    yield "metadata", f"{frame}_metadata"
    if frame == "cacm":
        yield "extra_problem_info", "cacm_extra"
    yield "cnf_header_prefix", f"{frame}_cnf"


def evaluate_admission_inventory(resources: Mapping[str, bytes | FetchedSource]) -> dict:
    """Purely offline entry point. Bare bytes denote a complete synthetic resource."""
    sources = {}
    digests = {}
    for alias in SOURCE_URLS:
        item = resources.get(alias)
        if type(item) is bytes:
            item = FetchedSource(item, len(item))
        if (isinstance(item, FetchedSource) and item.data and type(item.total_bytes) is int
                and len(item.data) == min(_PREFIX_LIMITS.get(alias, item.total_bytes), item.total_bytes)):
            sources[alias] = item
            digests[alias] = {**_digest(item.data), "total_bytes": item.total_bytes}
    licensed = any(
        _sha(b" ".join(sources[key].data.replace(b"https:", b"http:").split())) == _GPL3_SHA256
        for key in _LICENSE_SOURCES if key in sources
    )
    fcc = None
    if "domain" in sources and "interference" in sources:
        fcc = inspect_fcc_tables(sources["domain"].data, sources["interference"].data)
    frames = {}
    for frame in FRAME_ORDER:
        sections = {}
        for kind, alias in _sections(frame):
            sections[kind] = None
            if alias not in sources:
                continue
            item = sources[alias]
            try:
                if kind == "metadata":
                    report = inspect_metadata_csv(
                        frame, item.data, has_extra_problem_info_file=frame == "cacm" and "cacm_extra" in sources)
                elif kind == "extra_problem_info":
                    report = inspect_extra_cacm_problem_info(item.data, item.total_bytes)
                else:
                    report = inspect_cnf_archive_header_prefix(frame, item.data, item.total_bytes)
            except (csv.Error, ValueError, tarfile.TarError, zlib.error):
                continue  # malformed source fails closed, without reflecting its contents
            report.pop("denial_log")  # reconstructed once at the export boundary
            sections[kind] = report
        frames[frame] = sections
    inventory = _assemble(digests, licensed, fcc, frames)
    verify_export_sanitization(inventory)
    return inventory


# Closed export grammar. All free text, including errors, is forbidden. Only
# numeric aggregates and the following finite vocabularies can vary by source.
def _require(condition):
    if not condition:
        raise AdmissionSanitizationError("unsafe admission inventory")


def _counts(report, keys, other=()):
    _require(type(report) is dict and set(report) == set(keys).union(other))
    for key in keys:
        _require(type(report[key]) is int and report[key] >= 0)


def _check_digest(record, source):
    _counts(record, ("file_bytes",), ("file_sha256",))
    _require(record == {key: source[key] for key in ("file_sha256", "file_bytes")})


def _check_fcc(fcc, sources):
    if not {"domain", "interference"}.issubset(sources):
        _require(fcc is None)
        return
    flags = ("domain_has_prefix_column", "symmetry_checked", "valid", "matches_reported_stations",
             "matches_reported_constraints")
    _counts(fcc, (*_FCC_ERRORS, *_FCC_INFORMATIONAL, "station_count", "domain_entry_count",
                  "unique_undirected_pairs", "interference_row_count", "interference_constraint_pairs_count",
                  "reported_constraints", "reported_stations"),
            (*flags, "domain", "interference", "domain_format", "interference_format",
             "min_channel", "max_channel"))
    _require(all(type(fcc[key]) is bool for key in flags) and fcc["symmetry_checked"])
    for key in ("min_channel", "max_channel"):
        _require(fcc[key] is None or (type(fcc[key]) is int and fcc[key] > 0))
    for kind in ("domain", "interference"):
        _check_digest(fcc[kind], sources[kind])
        _require(fcc[f"{kind}_format"] in ("headerless", "headered"))
    _require(fcc["zero_neighbor_interference_rows"] <= fcc["interference_row_count"])
    _require(fcc["out_of_domain_channel_references"] + fcc["unknown_station_references"]
             <= fcc["interference_row_count"] + fcc["interference_constraint_pairs_count"])
    _require(fcc["reported_stations"] == _REPORTED_STATIONS
             and fcc["reported_constraints"] == _REPORTED_CONSTRAINTS
             and fcc["matches_reported_stations"] == (fcc["station_count"] == _REPORTED_STATIONS)
             and fcc["matches_reported_constraints"] ==
             (fcc["unique_undirected_pairs"] == _REPORTED_CONSTRAINTS)
             and fcc["valid"] == (bool(fcc["domain_entry_count"]) and not any(fcc[k] for k in _FCC_ERRORS)))


def _check_labels(labels, allowed):
    _require(type(labels) is list and len(labels) == len(set(labels)))
    for label in labels:
        _require(label in allowed or re.fullmatch(r"sealed_column_[0-9]{2,6}", label))


def _check_strata(meta, field, prefix=""):
    sizes = meta[f"{field}_row_counts"]
    _require(type(sizes) is dict and len(sizes) == meta[f"{field}_count"])
    _require(all(type(n) is int and n > 0 for n in sizes.values()))
    _require(sizes == _strata_row_counts(sizes.values(), prefix))
    return sum(sizes.values())


def _check_meta(meta, frame, sources):
    flags = _schema_flags(meta["allowlisted_columns"])
    _counts(meta, ("file_bytes", "row_count", "opaque_strata_count", "distinct_opaque_seed_count",
                   "opaque_test_name_strata_count", "opaque_joint_treatment_strata_count",
                   "distinct_opaque_problem_number_count", "distinct_opaque_profile_tuple_count",
                   "cross_stratum_shared_problem_overlap", "rows_with_domain_and_dictionary"),
            (*flags, "file_sha256", "allowlisted_columns", "sealed_columns",
             "missingness_by_allowlisted_column", "opaque_strata_row_counts", "candidate_frame",
             "opaque_test_name_strata_row_counts", "opaque_joint_treatment_strata_row_counts",
             "cross_stratum_shared_profile_overlap", "has_extra_problem_info_file"))
    _check_digest({k: meta[k] for k in ("file_bytes", "file_sha256")}, sources[f"{frame}_metadata"])
    allowed = meta["allowlisted_columns"]
    _require(type(allowed) is list and len(set(allowed)) == len(allowed)
             and set(allowed) <= ALLOWLISTED_METADATA_COLUMNS)
    _check_labels(meta["sealed_columns"], FORBIDDEN_SEALED_COLUMNS | {"stations"})
    _require(not set(allowed).intersection(meta["sealed_columns"]))
    _require(all(meta[key] is value for key, value in flags.items()))
    _require(meta["candidate_frame"] is (frame == _PRIMARY))
    _require(meta["has_extra_problem_info_file"] is (frame == "cacm" and "cacm_extra" in sources))
    _counts(meta["missingness_by_allowlisted_column"], allowed)
    _counts(meta["cross_stratum_shared_profile_overlap"], ("seed_only", "uhfonly_popvalues_seed"))
    primary = _check_strata(meta, "opaque_strata")
    named = _check_strata(meta, "opaque_test_name_strata", "name_")
    joint = _check_strata(meta, "opaque_joint_treatment_strata", "joint_")
    missing = meta["missingness_by_allowlisted_column"]
    rows = meta["row_count"]
    _require(all(value <= rows for value in missing.values()))
    typed = rows - missing.get("test subtype", rows)
    _require(named == rows - missing.get("test name", rows))
    if "test subtype" in allowed:
        _require(primary == typed)
    else:
        _require(meta["opaque_test_name_strata_row_counts"]
                 == _strata_row_counts(meta["opaque_strata_row_counts"].values(), "name_"))
    # Only rows with both fields contribute. Their missingness can overlap.
    _require(max(0, named + typed - rows) <= joint <= min(named, typed))
    _require(meta["opaque_joint_treatment_strata_count"]
             <= meta["opaque_test_name_strata_count"] * meta["opaque_strata_count"])
    _require(meta["rows_with_domain_and_dictionary"] <= primary)
    for field in ("per_request_domains", "variable_dictionary"):
        available = sum(rows - missing[k] for k in _SCHEMA_FIELDS[field] if k in missing)
        _require(meta["rows_with_domain_and_dictionary"] <= available)
    for key in ("distinct_opaque_seed_count", "distinct_opaque_problem_number_count",
                "distinct_opaque_profile_tuple_count", "cross_stratum_shared_problem_overlap"):
        _require(meta[key] <= rows)
    overlap = meta["cross_stratum_shared_profile_overlap"]
    _require(overlap["seed_only"] <= meta["distinct_opaque_seed_count"])
    _require(overlap["uhfonly_popvalues_seed"] <= meta["distinct_opaque_profile_tuple_count"])


def _check_extra(extra):
    labels = extra["sealed_columns"]
    _check_labels(labels, set(_LABELS.values()))
    _counts(extra, ("prefix_rows_checked", "prefix_bytes_fetched", "total_bytes"),
            ("sealed_columns", "has_stations_column", "has_assignment_column_sealed",
             "has_per_request_domain_column"))
    _require(extra["has_stations_column"] is ("stations" in labels)
             and extra["has_assignment_column_sealed"] is ("assignment" in labels)
             and extra["has_per_request_domain_column"] is _schema_flags(labels)["has_explicit_per_request_domains"])


def _check_cnf(cnf):
    _counts(cnf, (*_CNF_COUNTS, "prefix_bytes_fetched", "total_bytes"),
            (*_BOUNDS, "path_depth_histogram", "extension_histogram", "comment_text_sealed",
             "filenames_sealed", "sampling_scope"))
    _require(cnf["sampling_scope"] == "BOUNDED_HEADER_PREFIX_ONLY" and cnf["filenames_sealed"] is True
             and cnf["comment_text_sealed"] is True and cnf["clause_body_lines_read"] == 0)
    members = cnf["members_inspected_in_prefix"]
    _require(cnf["gzipped_cnf_members_in_prefix"] <= members)
    _require(cnf["cnf_members_with_p_cnf_header"] <= members)
    _require(cnf["members_with_answer_bearing_filename_tokens"] <= members)
    _require(cnf["members_with_comment_lines"] <= min(members, cnf["total_comment_lines_sealed"]))
    _require(cnf["members_with_domain_and_dictionary"]
             <= min(cnf["members_with_structured_var_dict_comment"],
                    cnf["members_with_explicit_per_request_domain_comment"])
             and max(cnf["members_with_structured_var_dict_comment"],
                     cnf["members_with_explicit_per_request_domain_comment"])
             <= min(cnf["cnf_members_with_p_cnf_header"], cnf["members_with_comment_lines"]))
    for key in _BOUNDS:
        if cnf["cnf_members_with_p_cnf_header"]:
            _require(type(cnf[key]) is int and cnf[key] >= 0)
        else:
            _require(cnf[key] is None)
    depths, extensions = cnf["path_depth_histogram"], cnf["extension_histogram"]
    for histogram in (depths, extensions):
        _counts(histogram, histogram.keys())
        _require(sum(histogram.values()) == cnf["members_inspected_in_prefix"])
    _require(all(re.fullmatch(r"depth_[0-9]{1,6}", k) for k in depths))
    _require(set(extensions) <= _EXTENSIONS | {"other", "none"})


def verify_export_sanitization(inventory) -> None:
    """Check the grammar first, then regenerate logs, decisions and the body digest."""
    try:
        sources = inventory["digests"]["source_digests"]
        _require(type(sources) is dict and set(sources) <= SOURCE_URLS.keys())
        for alias, receipt in sources.items():
            _counts(receipt, ("file_bytes", "total_bytes"), ("file_sha256",))
            _require(re.fullmatch("[a-f0-9]{64}", receipt["file_sha256"]))
            total = receipt["total_bytes"]
            _require(0 < receipt["file_bytes"] == min(_PREFIX_LIMITS.get(alias, total), total))
        licensed = inventory["rights"]["code_license_verified"]
        fcc = inventory["fcc_tables"]
        _check_fcc(fcc, sources)
        frames = inventory["frames"]
        _require(set(frames) == set(FRAME_ORDER))
        for frame in FRAME_ORDER:
            sections = frames[frame]
            _require(set(sections) == set(dict(_sections(frame))))
            for kind, alias in _sections(frame):
                section = sections[kind]
                if section is None:
                    continue
                source = sources[alias]
                if kind == "metadata":
                    _check_meta(section, frame, sources)
                else:
                    _require(section["prefix_bytes_fetched"] == source["file_bytes"]
                             and section["total_bytes"] == source["total_bytes"])
                    if kind == "extra_problem_info":
                        _check_extra(section)
                    else:
                        _check_cnf(section)
        expected = _assemble(sources, licensed, fcc, frames)
        _require(canonical_json(inventory) == canonical_json(expected))
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError, RecursionError):
        raise AdmissionSanitizationError("unsafe admission inventory") from None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Turn-10 isolated admission custodian")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--signing-key", type=Path, help="operator's raw Ed25519 private key (32 bytes)")
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("output requires a new file in an existing directory")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = (Ed25519PrivateKey.from_private_bytes(args.signing_key.read_bytes())
           if args.signing_key else Ed25519PrivateKey.generate())
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    inventory = evaluate_admission_inventory(fetch_pinned_sources())
    payload = canonical_json(inventory)
    receipt = {"algorithm": "Ed25519", "public_key_hex": public.hex(),
               "signature_hex": key.sign(payload).hex(), "one_shot_key": args.signing_key is None}
    with args.output.open("xb") as output:
        output.write(payload)
    print(canonical_json(receipt).decode())
    return 1 if inventory["custodian_status"] == INCOMPLETE else 0


if __name__ == "__main__":
    raise SystemExit(main())
