"""Turn 12 §3. Aggregate inventory only, with no path to the census readers.

Canonical frozen objects are authenticated as bytes. The projection below
tokenizes delimiters to skip sealed values without deserializing them. The
CLI has a fixed input inventory and no switch to relax production pins.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import monotonic_ns

SCHEMA_VERSION = "hegel_dual.a_v2.partition_audit_receipt.v1"
AUTHORIZATION_SCOPE = "TURN12_ARENA_A_OUTCOME_BLIND_PARTITION_AUDIT"
REVIEWED_GIT_HEAD = "1ebc0a7d30ad896753b3f86e0df53c73c491f9a4"
DOC_SUCCESSOR_GIT_HEAD = "66d85d88e316fa055882aeea2df63da02f86d1f7"
TURN12_RULING_SHA256 = "dac7265ee3f384d99c85f7671439f3b121121681ec1dd58702e3f28a29743e49"
STAGE1_PROTOCOL_SHA256 = "1b8c2ad94bacdbc5628cf6fd4f1f5a9f434c2a0ce000095c18829c96416217dc"
_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW = _ROOT / "workflow"
_SCREENING = "k0_2_arena_a_screening.json"
_MANIFEST = "k0_v2_frozen_panel_manifest.json"
_REPORT = "k0_v2_census_report.json"
_MASKS = "k0_v2_eligibility_masks.json"
_CATALOG = "AnonDB.csv"
_CATALOG_URL = "https://data.openei.org/files/8378/AnonDB.csv"
_PINS = {
    _SCREENING: "f50e8f465f8e83c480abae44d16be90c1d739a63c4bc8fe38fd0783fda7bf2ae",
    _MANIFEST: "f4d0e02f07c573be13184365b5c14d3a725a594ee4456f48e6a658e577c0f6b1",
    _REPORT: "aa58f4b25ea4886732e71e0e390144b78dd36f0a38b64c6a0ec90f2a1cd8e60d",
    _MASKS: "02dff5cab3f8f182662296be6f8bad702ade0998efece727fc08993824151f43",
}
_CODE = {
    "k0_v2_manifest.py": "53a1f65f6e138dc0fb971914df7086bb57adc8f6e43c6f63a3a65993742bfb89",
    "k0_v2_census.py": "108994d4cea2866a92bdcb7c729f52d6c6ef2c682b2431ce29b3c5345237e6b5",
    "k0_3_manifest.py": "440bcf5cbb3bfe9d17ae06f281ccaf8507e57ec659c94c172acc388daf7a2312",
    "arena_a_parsers.py": "2b579ecef07389ab656102a0f4406437bd5e6734dd074c127a4bd62806681456",
    "k0_admission.py": "690f6e67f943b43b5c4d209c7f3dabb186ec60daef40a3ef49bca269e35380cc",
}
# Canonical [name, license, grouping_key, challenge_regime] from the frozen
# catalog. Even a rehashed synthetic receipt cannot export arbitrary text.
_DESCRIPTORS = {
    "1": "da3df51bc44b9ac0b5abe98104e79aafb8a1fe0dd66438fb20ed317c444660af",
    "3": "76fac238270d05507c81b9533f5fa8b7fff72bde30a9d63e2641a50f225b88b8",
    "4": "adebda2803e6584d92fbca5444e35b59328c3babf8a1acd3d90a23d5e7760ffc",
    "5": "4c39e0c4aca5a61a477ffcd50bf915f0cc5fb8d10beb8f5fb167c0364cbe374c",
    "6": "86c01eddf4807689b1525b4304509ef344422a0b9b917b20b7e14e06fb455f34",
    "7": "e0f3a8a612e0e8ad8830c7f24c04f22b53e5657d566fea39df10aef804557c91",
    "8": "de7a646b4fe12929fb4af04f46ea40e22324a8e3b21b90da9a57cf2235163134",
    "R1": "91d6c544c72026e64e8e7d315568b82e97fe72268759e72b0a946584405a31f3",
}
_CAL = {"1": 17173, "3": 266, "4": 599, "5": 3275, "6": 390, "7": 3423, "8": 56020, "R1": 14306}
_RANKS = tuple(_CAL)
_FOLDS = ("R1", "7", "4", "1", "6", "5", "3", "8")
_SPLITS = {"Cal": 95452, "D1": 75571, "D2": 155036, "Eval": 205777}
_MONTHS = {"7": (11, 12, 1, 2), "8": (11, 12, 1, 2, 3), "R1": (6, 7, 8, 12, 1, 2)}
_ROLES = ("R1", "R2", "nested_tuning", "unseen_eval")
_WITNESS = "K0_C0_WITNESS_VIEW"
_CONFIRMATION = "CONFIRMATION_STAT_VIEW"
_VIEWS = (_WITNESS, _CONFIRMATION, "ADAPTIVE_DISCOVERY_VIEW", "UNSEEN_EVAL_VIEW")
_COUNTS = {_WITNESS: 115394, _CONFIRMATION: 279697}
_PLAN = dict(budget=51, fixed_cost=1, probe_cost=2)
_FROZEN = dict(
    protocol_version="v2.0", git_head="c3832ce123a1a23affb31e86c5a2f8c368c3344b",
    pre_randomization_commitment_sha256="7c0464468db4b1bf1ab903fe8986facd51936082633f29f94a7e569aa6b1d5cd",
    randomization_entropy_hex="1978ac84a0fd305412c6319acce25a54c83b27bd3620fe37104ab7a866519b3a",
    randomization_mode="INDEPENDENT_ENTROPY_COMMITTED", cost_plan=_PLAN,
)
_CENSUS = dict(opportunities_total=49, distinct_groups=4, unmodified_opportunities=8, transition_candidates=1)
_STREAMS = {"base_bundles": 40, "unmodified": 10, "transition_clients": 8,
            "impossible_twins": 10, "resolvable_twins": 10}
_COUNTERS = (
    "responses_read", "cal_responses_read", "covariates_read", "witness_records_read",
    "confirmation_records_read", "non_cal_residual_rows_read", "d1_d2_eval_records_read",
    "power_audit_schedules_read", "reveal_orders_read", "ctmr_holdout_reads",
    "eligibility_mask_exporter_reruns", "live_role_assignments", "custody_reservations",
    "live_llm_calls", "scoring_operations", "live_spend", "learner_selections",
)
_MANIFEST_FIELDS = (*_FROZEN, "manifest_sha256", "eligibility_masks_file_sha256",
                    "eligibility_masks_sha256", "arena_a", "evidence_views")
_ARENA_FIELDS = ("selected", "folds", "outer_folds", *_STREAMS, "total_rows", "total_groups", "sources")
_SOURCE_FIELDS = ("rows", "groups", "units", "splits", "bundles", "exclusions", "license",
                  "grouping_key", "challenge_regime")
_OPAQUE_BUNDLES = ("4", "6")
_POLICY = dict(
    scope=AUTHORIZATION_SCOPE, ruling=TURN12_RULING_SHA256, stage1=STAGE1_PROTOCOL_SHA256,
    pins=_PINS, code=_CODE, cal_rows=_CAL, roles=_ROLES, minimum_per_role=1,
    descriptors=_DESCRIPTORS, frozen=_FROZEN, census=_CENSUS, stream_counts=_STREAMS,
    folds=_FOLDS, split_rows=_SPLITS, historical_views=_COUNTS, challenge_months=_MONTHS,
    permitted_fields=dict(manifest=_MANIFEST_FIELDS, arena_a=_ARENA_FIELDS,
                          sources=(*_SOURCE_FIELDS, "eligible_dates_sha256"),
                          screening_extra=["name", "station_members", "assets.receipt",
                                           "audit.cal_modules", "audit.input_clients"],
                          evidence_views=["count", "sha256"], census=list(_CENSUS),
                          masks=["7:2013", "8:Cal drainage regions", "R1:2011"],
                          catalog=["Mod_ID", "Make", "Model", "Cell_Wafer_Type"]),
    excluded=["all outcomes and predictors", "raw covariates and value-derived proxies",
              "protected records and residuals", "statistical designs and orders", "CTMR holdout"],
    opaque_bundle_keys=_OPAQUE_BUNDLES, prohibited_actions=_COUNTERS,
)


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _sha(data):
    return sha256(data).hexdigest()


def _digest(value):
    return _sha(canonical_json(value))


def _require(condition, reason="inconsistent frozen metadata"):
    if not condition:
        raise ValueError(reason)


def _hex(value):
    _require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "invalid digest")
    return value


def _count(value, minimum=0, maximum=531836):
    _require(type(value) is int and minimum <= value <= maximum, "invalid count")
    return value


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate key")
    return result


def _load(raw):
    return json.loads(raw, object_pairs_hook=_unique)


# Lexical boundaries only. Do not give a JSON decoder a whole input document,
# a manifest source, a calendar unit list, or any unrequested subtree.
_TOKEN = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"|[][{},]')
_MEMBER = re.compile(rb'("[^"\\]*(?:\\.[^"\\]*)*")\s*:\s*')


def _parts(raw, brackets, *, canonical=False):
    _require(raw[:1] == brackets[:1] and raw[-1:] == brackets[1:], "invalid container")
    start, depth = 1, 0
    for match in _TOKEN.finditer(raw, 1, len(raw) - 1):
        char = raw[match.start()]
        if char == ord('"'):  # Quoted token, including escaped delimiters.
            continue
        if char == ord(",") and depth == 0:
            part = raw[start:match.start()]
            if canonical:
                _require(part == part.strip(), "noncanonical member")
            yield part.strip()
            start = match.end()
        elif char != ord(","):
            depth += 1 if char in b"[{" else -1
            _require(depth >= 0, "invalid nesting")
    _require(depth == 0, "invalid nesting")
    if start != 1 or raw[1:-1].strip():
        part = raw[start:-1]
        if canonical:
            _require(part == part.strip(), "noncanonical member")
        yield part.strip()


def _members(raw, fields=None, *, body_hash=None, opaque_keys=False):
    """Project raw values by key. Hash unselected members without decoding."""
    result, seen = {}, set()
    previous = None
    if body_hash is not None:
        _require(raw == raw.strip(), "noncanonical manifest")
        body_hash.update(b"{")
    for part in _parts(raw.strip(), b"{}", canonical=body_hash is not None):
        match = _MEMBER.match(part)
        _require(match, "invalid object member")
        if opaque_keys:
            # These raw identifiers require no JSON escapes. Reject alternate
            # encodings so one client cannot acquire two commitments.
            _require(b"\\" not in match[1], "escaped bundle identifier")
            key = _sha(match[1])
        else:
            key = _load(match[1])
        _require(key not in seen, "duplicate key")
        if body_hash is not None:
            _require(part[:match.end()] == canonical_json(key) + b":" and
                     (previous is None or key > previous), "noncanonical manifest key")
            previous = key
        if body_hash is not None and key != "manifest_sha256":
            if seen - {"manifest_sha256"}:
                body_hash.update(b",")
            body_hash.update(part)
        seen.add(key)
        if fields is None or key in fields:
            result[key] = part[match.end():]
    if body_hash is not None:
        body_hash.update(b"}")
    if fields is not None:
        _require(result.keys() == set(fields), "missing metadata field")
    return result


def _select(raw, fields):
    return {key: _load(value) for key, value in _members(raw, fields).items()}


def _validate_views(views):
    _require(views.keys() == _COUNTS.keys())
    for name, expected in _COUNTS.items():
        entry = views[name]
        _require(entry.keys() == {"count", "sha256"} and _count(entry["count"]) == expected)
        _require(_hex(entry["sha256"]) != _digest([]))
    _require(views[_WITNESS]["sha256"] != views[_CONFIRMATION]["sha256"])


def _view_commitments(raw):
    values = _members(raw)
    _require(values.keys() == _COUNTS.keys())
    views = {}
    for name, value in values.items():
        entry = _members(value)
        _require(entry.keys() == {"count", "sha256"}, "aggregate view required")
        _require(re.fullmatch(rb'[0-9]+', entry["count"]) and
                 re.fullmatch(rb'"[0-9a-f]{64}"', entry["sha256"]), "invalid view commitment")
        views[name] = {key: _load(data) for key, data in entry.items()}
    _validate_views(views)
    return views


def _manifest_projection(raw, pins, production):
    body = sha256()
    fields = _members(raw, _MANIFEST_FIELDS, body_hash=body)
    anchor = body.hexdigest()
    _require(fields["manifest_sha256"] == canonical_json(anchor) and
             (not production or anchor == _PINS[_MANIFEST]), "manifest digest mismatch")
    pins[_MANIFEST] = anchor
    _require(canonical_json({key: _load(fields[key]) for key in _FROZEN}) == canonical_json(_FROZEN))
    for key in ("eligibility_masks_file_sha256", "eligibility_masks_sha256"):
        _require(_load(fields[key]) == pins[_MASKS], "mask commitment mismatch")
    return _view_commitments(fields["evidence_views"]), _members(fields["arena_a"], _ARENA_FIELDS)


def _check_report(raw, anchor):
    report = _members(raw, ("manifest_sha256", "verdict", "arena_a"))
    _require(_load(report["manifest_sha256"]) == anchor and _load(report["verdict"]) == "HOLD")
    _require(canonical_json(_select(report["arena_a"], _CENSUS)) == canonical_json(_CENSUS),
             "historical opportunity receipt changed")


def _check_assignment(arena, sources):
    """Check client ownership across all five uses without reconstructing designs."""
    owned, strata, slots, transitions, natural = set(), Counter(), Counter(), Counter(), Counter()
    generators = {rank: set() for rank in _RANKS}
    owners = {
        rank: source["bundles"] if rank in _OPAQUE_BUNDLES else
        {_sha(canonical_json(key)): split for key, split in source["bundles"].items()}
        for rank, source in sources.items()
    }
    for use, count in _STREAMS.items():
        records = list(_parts(arena[use], b"[]"))
        _require(len(records) == count)
        for index, raw in enumerate(records):
            fields = _members(raw)
            token = fields.pop("client")
            record = {key: _load(value) for key, value in fields.items()}
            rank, split = record["group"], record["split"]
            client = _sha(token)
            _require(split in ("D1", "D2", "Eval") and owners[rank].get(client) == split
                     and (rank, client) not in owned, "invalid client ownership")
            owned.add((rank, client))
            kind = {"unmodified": "unmodified", "transition_clients": "reserved"}.get(use, "intervened")
            # Reproduce the canonical identity array with its original quoted
            # client token. Hydraulic and Fan labels never enter a decoder.
            identity = _sha(b'["A",%s,%s,%s,%s]' % (
                canonical_json(rank), canonical_json(split), token, canonical_json(kind)))
            expected = dict(id=identity, group=rank, split=split, stream_kind=kind)
            if use == "base_bundles":
                stratum = "C0" if index % 2 == 0 else "S-"
                strata[stratum] += 1
                slots[rank, split] += 1
                partition = _digest(["A", rank, split])
                generators[rank].add(partition)
                expected.update(stratum=stratum, generator_partition=partition,
                                generator_seed=_digest([identity, "corruption"]),
                                interventions={arm: _digest([identity, arm])
                                               for arm in ("Valid", "Scope", "Corrupt", "None")})
                if stratum == "S-":
                    expected["j"] = index // 2 + 1
            elif use == "transition_clients":
                _require(split == "Eval")
                transitions[rank] += 1
            elif use == "unmodified":
                _require(split != "Eval")
                natural[rank, split] += 1
            else:
                expected.update(worlds=[_digest([identity, bit]) for bit in (0, 1)],
                                probe_allowed=use == "resolvable_twins")
            _require(canonical_json(record) == canonical_json(expected), "assignment metadata changed")
    _require(transitions == dict.fromkeys(_RANKS, 1) and strata == {"C0": 20, "S-": 20})
    _require(len(natural) == 5 and set(natural.values()) == {2})
    _require(slots == {(r, s): n for r in _RANKS for s, n in (("D1", 2), ("D2", 2), ("Eval", 1))})
    folds = _load(arena["outer_folds"])
    _require([fold["held_out"] for fold in folds] == list(_FOLDS))
    for fold in folds:
        rank = fold["held_out"]
        _require(len(fold["training"]) == 7 and set(fold["training"]) == set(_RANKS) - {rank}
                 and fold["held_out_generator_partitions"] == sorted(generators[rank]))


def _receipts(raw):
    result = {}
    for item in _parts(raw, b"[]"):
        receipt = _select(_members(item, ("receipt",))["receipt"], ("url", "sha256", "bytes", "code"))
        url = receipt["url"]
        _require(url not in result and receipt["code"] == "FETCH_OK")
        _hex(receipt["sha256"])
        result[url] = receipt
    _require(result)
    return result


def _check_splits(rank, source):
    buckets, bundles = source["splits"], source["bundles"]
    _require(buckets.keys() == _SPLITS.keys() and _count(source["groups"]) == len(bundles))
    _require(_count(source["units"], 1) <= _count(source["rows"], 1))
    _require(Counter(bundles.values()) == {s: _count(v["groups"], 1) for s, v in buckets.items()})
    previous = None
    for name in _SPLITS:
        bucket = buckets[name]
        _require(_count(bucket["rows"], 1) == _count(bucket["core"]) + _count(bucket["challenge"]))
        if rank in _MONTHS or rank == "5":
            start, end = bucket["first"], bucket["last"]
            if rank in _MONTHS:
                start, end = date.fromisoformat(start), date.fromisoformat(end)
            _require(start <= end and (previous is None or previous < start), "invalid chronology")
            previous = end
    _require(source["rows"] == sum(bucket["rows"] for bucket in buckets.values()))
    _require(buckets["Cal"]["rows"] == _CAL[rank], "Cal denominator changed")


def _source_metadata(rank, fields, keys):
    source = {}
    for key in keys:
        if key == "bundles" and rank in _OPAQUE_BUNDLES:
            owners = _members(fields[key], opaque_keys=True)
            source[key] = {digest: _load(split) for digest, split in owners.items()}
        else:
            source[key] = _load(fields[key])
    return source


def _screened_sources(raw, arena):
    screen = _members(raw, ("selected", "folds", "sources"))
    for key, expected in (("selected", _RANKS), ("folds", _FOLDS)):
        _require(_load(screen[key]) == _load(arena[key]) == list(expected))
    admitted = _members(screen["sources"], _RANKS)  # Skip rejected rank 2.
    frozen = _members(arena["sources"])
    _require(frozen.keys() == _CAL.keys())
    sources = {}
    for rank in _RANKS:
        extra = ["name"]
        if rank == "1" or rank in _MONTHS:
            extra.append("assets")
        if rank in ("1", "R1"):
            extra.append("audit")
        if rank == "7":
            extra.append("station_members")
        fields = _members(admitted[rank], (*_SOURCE_FIELDS, *extra))
        source = _source_metadata(rank, fields, _SOURCE_FIELDS)
        keys = (*_SOURCE_FIELDS, "eligible_dates_sha256") if rank in _MONTHS else _SOURCE_FIELDS
        other = _source_metadata(rank, _members(frozen[rank], keys), keys)
        if rank in _MONTHS:
            source["eligible_dates_sha256"] = _hex(other["eligible_dates_sha256"])
        _require(canonical_json(source) == canonical_json(other), "screening and panel disagree")
        _check_splits(rank, source)
        source["name"] = _load(fields["name"])
        if "assets" in extra:
            source["receipts"] = _receipts(fields["assets"])
        if rank == "1":
            _require(_select(fields["audit"], ("cal_modules",))["cal_modules"] == 110)
        if rank == "R1":
            _require(_select(fields["audit"], ("input_clients",))["input_clients"] == 370
                     and source["units"] == 304)
        if rank == "7":
            members = _load(fields["station_members"])
            stations = set()
            for member, digest in members.items():
                _require(Path(member).match("PRSA_Data_*.csv") and _hex(digest))
                stations.add(Path(member).stem.split("_")[2])
            _require(len(members) == len(stations) == source["units"] == 12)
            source["stations"] = stations
        sources[rank] = source
    for field, target in (("groups", 388), ("rows", 531836)):
        _require(sum(s[field] for s in sources.values()) == _count(_load(arena["total_" + field])) == target)
    for split, target in _SPLITS.items():
        _require(sum(s["splits"][split]["rows"] for s in sources.values()) == target)
    _check_assignment(arena, sources)
    return sources


def _cal_keys(source):
    return {key for key, split in source["bundles"].items() if split == "Cal"}


def _cal_dates(raw, year):
    """Only decode Cal tokens. Other years remain opaque even in a mixed list."""
    previous = None
    for token in _parts(raw, b"[]"):
        if year and not token.startswith(year):
            continue
        _require(re.fullmatch(rb'"\d{4}-\d\d-\d\d"', token), "invalid Cal date")
        day = date.fromisoformat(token[1:-1].decode("ascii"))
        _require(previous is None or day > previous, "unordered or duplicate Cal date")
        previous = day
        yield day


def _calendar(rank, raw, source):
    cal = _cal_keys(source)
    if rank == "7":
        _require(source["bundles"] == {f"{i}:{2013+j}": split
                                       for i in range(3) for j, split in enumerate(_SPLITS)})
    if rank == "R1":
        _require(source["bundles"] == {f"cluster_{(7+i) % 16}": split
                                       for j, split in enumerate(_SPLITS) for i in range(4*j, 4*j+4)})
    if rank == "8":
        _require(len(cal) == 25 and all(re.fullmatch(r"0|[1-9][0-9]*", key) for key in source["bundles"]))
        cal_prefixes = {key.encode("ascii") for key in cal}
    prefix = {"7": b'"2013-', "R1": b'"2011-', "8": None}[rank]
    units, gauges, seasons = set(), Counter(), set()
    rows = challenge = 0
    first, last = date.max, date.min
    for part in _parts(raw, b"{}"):
        match = _MEMBER.match(part)
        _require(match)
        region = None
        if rank == "8":
            # The gauge prefix alone is sufficient to reject all other lists.
            _require(re.fullmatch(rb'"[1-9]\d*"', match[1]))
            raw_gauge = match[1][1:-1]
            region_bytes = b"0" if len(raw_gauge) <= 3 else raw_gauge[:-3]
            if region_bytes not in cal_prefixes:
                continue
            region = region_bytes.decode("ascii")
        if rank == "R1" and part.find(prefix, match.end()) < 0:
            continue
        active = False
        for day in _cal_dates(part[match.end():], prefix):
            if not active:
                unit = _load(match[1])
                _require(unit and unit not in units)
                units.add(unit)
                if region is not None:
                    gauges[region] += 1
                active = True
            first, last = min(first, day), max(last, day)
            seasonal = day.month in _MONTHS[rank]
            rows += 1
            challenge += seasonal
            if region is not None:
                seasons.add((region, seasonal))
        if region is not None:
            _require(active)
    bucket = source["splits"]["Cal"]
    _require((rows, challenge, first.isoformat(), last.isoformat()) ==
             (bucket["rows"], bucket["challenge"], bucket["first"], bucket["last"]),
             "Cal calendar reconciliation failed")
    if rank == "7":
        _require(units == source["stations"])
    if rank == "8":
        _require(gauges.keys() == cal and len(seasons) == 2 * len(cal), "missing regional season")
    # Only the ordered counts leave custody. No gauge or client keys are exported.
    return len(units), [gauges[g] for g in sorted(gauges, key=int)]


def _calendars(raw, sources, pins):
    payload = _members(raw)
    _require(payload.keys() == {"protocol_version", "source_screening_sha256", "raw_archive_sha256s",
                                "masks", "masks_sha256"})
    _require(_load(payload["protocol_version"]) == "v2.0"
             and _load(payload["source_screening_sha256"]) == pins[_SCREENING]
             and _sha(payload["masks"]) == _load(payload["masks_sha256"]), "mask provenance mismatch")
    archives = {rank: {url: r["sha256"] for url, r in sources[rank]["receipts"].items()}
                for rank in _MONTHS}
    _require(_load(payload["raw_archive_sha256s"]) == archives, "archive receipt mismatch")
    masks = _members(payload["masks"])
    _require(masks.keys() == _MONTHS.keys())
    for rank, raw_mask in masks.items():
        _require(_sha(raw_mask) == sources[rank]["eligible_dates_sha256"], "source mask changed")
    return {rank: _calendar(rank, masks[rank], sources[rank]) for rank in _MONTHS}


def _identifier(cell):
    text = cell.strip(b'"').decode("utf-8").strip()
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text):
        number = Decimal(text)
        _require(abs(number.adjusted()) <= 4096)
        if not number:
            return "0"
        text = format(number, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
    return text


def _catalog(data, source):
    receipt = source["receipts"][_CATALOG_URL]
    if data is None:
        return None, None, None
    _require(_sha(data) == receipt["sha256"] and len(data) == receipt["bytes"], "catalog digest mismatch")
    lines = iter(data.splitlines())
    header = [v.strip(b'"').decode("ascii") for v in next(lines, b"").removeprefix(b"\xef\xbb\xbf").split(b",")]
    _require(sorted(header) == sorted(_POLICY["permitted_fields"]["catalog"]), "nonstatic catalog schema")
    module, make, model, wafer = (header.index(k) for k in _POLICY["permitted_fields"]["catalog"])
    modules, cal = {}, _cal_keys(source)
    for line in lines:
        # The static catalog has four scalar fields. Decode identifiers and
        # wafer types only after the composite model passes the Cal gate.
        cells = line.split(b",")
        _require(len(cells) == 4, "invalid catalog record")
        brand, label = _identifier(cells[make]), _identifier(cells[model])
        key = "_".join(v for v in (brand, label) if v)
        if key not in cal:
            continue
        item = _identifier(cells[module])
        kind = cells[wafer].strip(b'"').decode("utf-8").strip()
        identity = (key, brand, kind)
        _require(item and modules.setdefault(item, identity) == identity, "inconsistent Cal module")
    _require(len(modules) == 110 and {v[0] for v in modules.values()} == cal, "Cal catalog incomplete")
    return len(modules), len({v[1] for v in modules.values()}), len({v[2] for v in modules.values()})


def _project_facts(rank, source, calendars, catalog):
    """Reduce the permitted group labels to counts before building any export."""
    bucket = source["splits"]["Cal"]
    facts = dict(project_name=source["name"], license=source["license"],
                 grouping_key=source["grouping_key"], challenge_regime=source["challenge_regime"],
                 cal_core_rows=bucket["core"], cal_challenge_rows=bucket["challenge"],
                 cal_groups_raw=bucket["groups"], cal_units_verified=calendars.get(rank, (None,))[0],
                 cal_time_window=({k: bucket[k] for k in ("first", "last")} if "first" in bucket else None))
    if rank == "1":
        cal = _cal_keys(source)
        makes = {key.split("_", 1)[0] for key in cal}
        others = {key.split("_", 1)[0] for key in source["bundles"].keys() - cal}
        modules, brands, wafers = catalog
        facts.update(shared_make_count=len(makes & others), cal_units_verified=modules,
                     cal_make_count=brands, cal_cell_wafer_type_count=wafers)
    elif rank == "3":
        _require(source["rows"] == 1030 and source["groups"] == 24)
    elif rank == "4":
        _require(source["rows"] == 2205 and source["groups"] == 144)
        _require(bucket["core"] > 0 and all(source["splits"][s]["core"] == 0 for s in ("D1", "D2", "Eval")))
        _require(source["exclusions"] == ["Seconds 20..59 of all channels", "virtual efficiency (CE, CP, SE)",
                                           "overlapping windows"])
    elif rank == "5":
        _require(source["bundles"] == {str(i+1): tuple(_SPLITS)[i*4//10] for i in range(10)})
    elif rank == "6":
        _require("single-fan scope (no cross-device claim)" in source["exclusions"])
    elif rank == "8":
        facts["cal_gauges_per_region"] = calendars[rank][1]
    return facts


# The physical scope is a conservative dependency definition. Counts below
# are conditional on that scope, never a grant of access or proof of freshness.
_FLAGS = {
    "1": ["CAL_EXPOSED_FOR_KNEE_AND_ROW_SELECTION"],
    "3": ["FULL_PANEL_WARD_CLUSTERING", "RAW_COVARIATE_COUPLED_NO_CAL_SIDECAR", "LIMITED_CAL_GROUPS"],
    "4": ["SINGLE_PHYSICAL_RIG_ACROSS_SPLITS", "CORE_ROWS_ONLY_IN_CAL_ZERO_IN_D1_D2_EVAL",
          "RAW_COVARIATE_COUPLED_NO_CAL_SIDECAR"],
    "5": ["ZERO_CHALLENGE_ROWS_IN_CAL", "CAL_ONLY_BATCHES_1_TO_3_NO_DRIFT_GE_7",
          "SINGLE_SENSOR_ARRAY_ACROSS_SPLITS", "FEWER_THAN_4_GROUPS_FOR_4_ROLES",
          "RAW_COVARIATE_COUPLED_NO_CAL_SIDECAR"],
    "6": ["SINGLE_PHYSICAL_FAN_ACROSS_SPLITS", "RAW_COVARIATE_COUPLED_NO_CAL_SIDECAR"],
    "7": ["STATION_CLUSTERS_RECUR_ACROSS_ALL_SPLITS_BY_GROUPING_DESIGN", "CAL_ONLY_FIRST_RETAINED_YEAR_2013",
          "FEWER_THAN_4_GROUPS_FOR_4_ROLES"],
    "8": ["DISJOINT_REGIONS_AND_DECADE_1980_1990"],
    "R1": ["SYNCHRONOUS_CALENDAR_YEAR_2011_ACROSS_4_CAL_CLUSTERS", "MINIMAL_4_GROUPS_1_PER_ROLE"],
}
_DEPENDENCY = {
    "1": "Group sweeps by physical module, model and Make. The common knee affects all splits.",
    "3": "All 1,030 specimens share a compilation and full-panel Ward clustering. Lab ancestry is unknown.",
    "4": "All 144 component states and 2,205 cycles share one physical rig.",
    "5": "One 16-sensor array spans the ten chronological batches. Drift begins at batch 7.",
    "6": "Group configurations, lag windows and trajectories by the single physical fan.",
    "7": ("Three station clusters recur across 2013 through 2016 by grouping design. "
          "Only Cal station presence is verified. Non-Cal station records remain sealed. "
          "Group lag and target windows."),
    "8": "Clear at drainage region by decade only. Cal precedes the later water years starting in 1990.",
    "R1": "Clear at client cluster by year only. All four 2011 clusters share the Portuguese grid and calendar.",
}
_UNRESOLVED = {
    "1": ["Shared production lots, repeated sweeps and derived features"],
    "3": ["Laboratory and specimen provenance, duplicate and near-duplicate mixtures across ages"],
    "4": ["Run boundaries, cycle ancestry and overlapping sensor windows"],
    "5": ["Campaign ancestry, repeated samples and sensor calibration history"],
    "6": ["Acquisition runs, trajectory duplicates and lag boundaries"],
    "7": ["Shared campaigns, spatial dependence and overlapping history windows"],
    "8": ["Nested basins, common gauging campaigns and shared derived hydrological features"],
    "R1": ["Common grid shocks, client ancestry and per-cluster season coverage without the original client map"],
}
_FACT_KEYS = ("project_name", "license", "grouping_key", "challenge_regime", "cal_core_rows",
              "cal_challenge_rows", "cal_groups_raw", "cal_units_verified", "cal_time_window")


def _project(rank, facts, has_catalog):
    """A closed aggregate schema shared by construction and export replay."""
    project = {key: facts[key] for key in _FACT_KEYS}
    _require(_digest([project[key] for key in _FACT_KEYS[:4]]) == _DESCRIPTORS[rank], "unexpected descriptor")
    groups = _count(project["cal_groups_raw"], 1)
    expected = {"1": 9, "3": 6, "4": 36, "5": 3, "7": 3, "8": 25, "R1": 4}
    _require(groups == expected[rank] if rank in expected else 4 <= groups <= 51)
    core, challenge = _count(project["cal_core_rows"], 1), _count(project["cal_challenge_rows"])
    _require(core + challenge == _CAL[rank] and (challenge == 0) == (rank == "5"))
    units, window = project["cal_units_verified"], project["cal_time_window"]
    flags = list(_FLAGS[rank])
    lineage = "overlapping"
    exposure = "No prior Cal group deduction identified."
    if rank not in _MONTHS:
        _require(units is None or (rank == "1" and has_catalog))
        _require(window == ({"first": 1, "last": 3} if rank == "5" else None))
    else:
        _require(window.keys() == {"first", "last"})
        first, last = date.fromisoformat(window["first"]), date.fromisoformat(window["last"])
        _require(first <= last and window == dict(first=first.isoformat(), last=last.isoformat()))
    if rank == "1":
        shared = _count(facts["shared_make_count"], 0, groups)
        if shared:
            flags.append("SHARED_MAKE_ACROSS_SPLITS")
        else:
            lineage = "unknown"
        brands, wafers = facts["cal_make_count"], facts["cal_cell_wafer_type_count"]
        if has_catalog:
            _require(_count(units) == 110)
            _count(brands, max(1, shared), groups)
            _count(wafers, 1, units)
        else:
            _require(brands is wafers is units is None)
        project.update(shared_make_count=shared, cal_module_count=units, cal_make_count=brands,
                       cal_cell_wafer_type_count=wafers)
        exposure = ("k0_v2_census.py:307-323 used all 110 Cal modules for the global knee "
                    "(3/4 of median Cal peak voltage) and row selection.")
    elif rank == "3":
        lineage = "unknown"
        project.update(compilation_lineage_status="overlapping")
        exposure = "Full-panel Ward clustering used the ingredient matrix before splitting."
    elif rank == "4":
        project.update(d1_d2_eval_core_rows=0, physical_rigs=1)
    elif rank == "5":
        project.update(cal_batches=[1, 2, 3], cal_drift_groups=0, physical_sensor_arrays=1)
    elif rank == "6":
        project.update(physical_fans=1)
    elif rank == "7":
        _require(_count(units) == 12 and first.year == last.year == 2013)
        project.update(cal_verified_stations=units, archive_station_files=12,
                       station_clusters_in_all_splits=groups,
                       non_cal_station_recurrence_basis=(
                           "implied_by_3_cluster_x_4_year_grouping_design_and_12_archive_station_files_non_cal_sealed"))
    elif rank == "8":
        _require((first, last) == (date(1980, 10, 2), date(1990, 9, 27)))
        gauges = facts["cal_gauges_per_region"]
        _require(type(gauges) is list and len(gauges) == groups and
                 sum(_count(n, 1, 671) for n in gauges) == _count(units, 1, 671))
        project.update(cal_gauges_per_region=gauges, region_order="ascending numeric Cal region",
                       cal_regions_with_both_seasons=groups)
        lineage = "clear"
    else:
        _require((first, last) == (date(2011, 1, 2), date(2011, 12, 31)))
        _count(units, 40, 92)
        project.update(synchronous_calendar_year_caveat=True, cal_client_clusters=groups)
        lineage = "clear"
    exposed = groups if rank == "1" else 0
    unresolved = list(_UNRESOLVED[rank])
    if units is None:
        unresolved.append("Unit inventory unresolved_without_raw_access" if rank != "1"
                          else "Module inventory unresolved without the optional static catalog")
    deductions = dict(exposed_cal_groups=exposed, unexposed_cal_groups=groups - exposed,
                      exposed_cal_rows=_CAL[rank] if exposed else 0, basis=exposure)
    if rank == "1":
        deductions["exposed_cal_modules"] = 110
    project.update(
        project_rank=rank, cal_rows=core + challenge,
        cal_units_status="verified" if units is not None else "unresolved_without_raw_access",
        prior_exposure_deductions=deductions,
        structural_constraints_and_deficits=flags, dependency_grouping=_DEPENDENCY[rank],
        lineage_status=lineage, unresolved_checks_requiring_raw_access=unresolved,
    )
    return project


def _historical_pair(anchor, views, *, attestation=None, trusted_sha256=None):
    """Review the legacy pair first. The frozen allowlist has no lineage certificate.

    The optional arguments exercise the decision rule on independently anchored
    hypothetical evidence. Neither the public audit nor its CLI accepts them.
    """
    _validate_views(views)
    lineage = "unknown"
    if attestation is not None:
        _require(_digest(attestation) == _hex(trusted_sha256), "untrusted lineage evidence")
        lineage = attestation["lineage_status"]
        _require(lineage in ("clear", "overlapping", "unknown") and
                 attestation == dict(manifest_sha256=anchor, evidence_views=views,
                                     dependency_definition_sha256=_digest(_DEPENDENCY),
                                     lineage_status=lineage), "unbound lineage evidence")
    return dict(
        views=list(_VIEWS[:2]), scope="historical_frozen", prospective_capacity_only=False,
        row_status="clear", lineage_status=lineage, has_authenticated_lineage_attestation=attestation is not None,
        blocks_real_release_under_stage1_s2=lineage != "clear",
        manifest_sha256=anchor,
        basis=("k0_v2_manifest.py:113-144 partition_evidence_views rejects duplicate (rank, index). "
               "row_view hashes (rank, split, client, unit_id, index), including the parser ordinal. "
               "Distinct D1/D2 rows of a multi-row (client, unit_id) can have different views. "
               "The row check cannot certify parent separation."),
        attestation_basis=("Independent aggregate commitment" if attestation is not None else
                           "No independently authenticated lineage exclusion in the frozen input inventory. "
                           "The two aggregate row commitments alone leave lineage unknown."),
    )


def _matrix(legacy, projects):
    statuses = {rank: p["lineage_status"] for rank, p in projects.items()}
    portfolio = next(label for label in ("overlapping", "unknown", "clear") if label in statuses.values())
    pairs = [legacy.copy()]
    for a, b in combinations(_VIEWS, 2):
        if b == _CONFIRMATION:
            continue
        crosses = a in _COUNTS
        pair = dict(views=[a, b], scope="prospective_cal_backed", prospective_capacity_only=True,
                    row_status="clear" if crosses else "unknown",
                    lineage_status=portfolio if crosses else "unknown",
                    basis=("row_view excludes Cal. Row separation is conditional on Cal-only binding."
                           if crosses else "Both memberships are unbound. No allocation was performed."))
        if crosses:
            pair["per_project_lineage_status"] = statuses.copy()
        pairs.append(pair)
    for pair in pairs:
        pair.update(row_separation_status=pair["row_status"], lineage_separation_status=pair["lineage_status"])
    return pairs


def _capacity(project):
    available = project["prior_exposure_deductions"]["unexposed_cal_groups"]
    both = project["cal_core_rows"] > 0 and project["cal_challenge_rows"] > 0
    nominal = available if both else 0
    strict = nominal if project["lineage_status"] == "clear" else 0
    need = len(_ROLES)
    return dict(
        usable_independent_families_strict=strict,
        usable_independent_families_nominal_grouping=nominal,
        core_and_challenge_present=both,
        strict_capacity_by_role_if_considered_alone=dict.fromkeys(_ROLES, strict),
        nominal_capacity_by_role_if_considered_alone=dict.fromkeys(_ROLES, nominal),
        jointly_supportable_roles_strict=min(strict, need),
        jointly_supportable_roles_nominal=min(nominal, need),
        strict_family_shortfall=max(0, need - strict), nominal_family_shortfall=max(0, need - nominal),
        strict_4_roles=strict >= need, nominal_4_roles=nominal >= need,
        synchronous_calendar_year_caveat=project.get("synchronous_calendar_year_caveat", False),
    )


def _assess(legacy, projects):
    """Intersect the four incompatible demands with a single pool per project.

    These counts are prospective bounds at the stated grouping resolution.
    Each disjoint family can cover at most one role. There is no pooling of
    surplus across projects, reuse across roles or replacement of clients.
    """
    capacity = {rank: _capacity(p) for rank, p in projects.items()}
    summary = {}
    for mode in ("strict", "nominal"):
        passing = [r for r, c in capacity.items() if c[f"{mode}_4_roles"]]
        summary[f"projects_passing_{mode}_4_roles"] = passing
        summary[f"projects_failing_{mode}_4_roles"] = [r for r in capacity if r not in passing]
    failed = summary["projects_failing_strict_4_roles"]
    old_block = legacy["lineage_status"] != "clear"
    if old_block and failed:
        disposition = "HOLD_LEGACY_LINEAGE_UNRESOLVED_AND_CAL_INSUFFICIENT"
    elif old_block:
        disposition = "HOLD_LEGACY_LINEAGE_UNRESOLVED"
    elif failed:
        disposition = "HOLD_CAL_INSUFFICIENT_REQUIRE_NEW_INDEPENDENT_COHORTS"
    else:
        disposition = "PROSPECTIVE_CAL_CAPACITY_SUFFICIENT_FOR_DESIGN_REVIEW"
    recommendations = []
    if old_block:
        recommendations.append("Require a separately reviewed design resolving witness versus confirmation "
                               "lineage before real release. Fresh Cal rows alone cannot resolve it.")
    if failed:
        recommendations.append("Cal is insufficient. Seek independently acquired measured cohorts, preferably "
                               "within the same eight projects, with rights, physical units, predeclared response "
                               "and challenge, separate campaigns, time and parent provenance for every role.")
    else:
        recommendations.append("Cal capacity suffices for prospective design review only.")
    recommendations.append("Keep K0 frozen. Require separate adaptive funding and release review. "
                           "Changes to projects, challenges, ancestry or estimands require amendment.")
    folds = []
    for held in _FOLDS:
        training = [r for r in _RANKS if r != held]
        bottlenecks = {r: dict(strict_family_shortfall=capacity[r]["strict_family_shortfall"],
                               nominal_family_shortfall=capacity[r]["nominal_family_shortfall"],
                               constraints=projects[r]["structural_constraints_and_deficits"])
                       for r in failed}
        folds.append(dict(held_out=held, training=training, **summary,
                          held_out_strict_4_roles=capacity[held]["strict_4_roles"],
                          training_projects_failing_strict_4_roles=[r for r in failed if r in training],
                          fold_level_bottlenecks=bottlenecks, per_project=capacity))
    return dict(
        disposition=disposition, recommendation=" ".join(recommendations),
        capacity=dict(scope="prospective_capacity_only", minimum_disjoint_families_per_role=dict.fromkeys(_ROLES, 1),
                      minimum_total_per_project=len(_ROLES), cal_sufficient=not failed,
                      interpretation=("Single-role counts draw on the same pool. Joint capacity consumes "
                                      "one distinct family per role and requires core and challenge in Cal. "
                                      "Cluster counts cannot certify chronological independence or finer ancestry."),
                      **summary, per_project=capacity, outer_folds=folds),
    )


def _inventory(views, anchor):
    total = sum(_SPLITS.values())
    counts = {name: v["count"] for name, v in views.items()}
    remainder = total - sum(counts.values()) - sum(_CAL.values())
    _require(total == 531836 and remainder == 41293)
    probes = (_PLAN["budget"] - _PLAN["fixed_cost"]) // _PLAN["probe_cost"]
    slack = _PLAN["budget"] - _PLAN["fixed_cost"] - probes * _PLAN["probe_cost"]
    return dict(
        total_rows=total, total_groups=388, split_rows=_SPLITS, evidence_views=views,
        reconciliation={**counts, "Cal": sum(_CAL.values()), "non_cal_excluded_remainder": remainder},
        cal_rows_by_project=_CAL, selected=list(_RANKS), folds=list(_FOLDS), outer_folds=len(_FOLDS),
        **_STREAMS, base_bundles_per_project=dict(D1=2, D2=2, Eval=1),
        strata={"C0": 20, "S-": 20}, reserved_eval_clients=8,
        **_FROZEN, confirmation_designs=20, probes_per_design=probes, slack_per_design=slack,
        common_statistical_ledger_preserved=True, adaptive_budget_authorized=False,
        census=dict(**_CENSUS, manifest_sha256=anchor, verdict="HOLD"),
    )


def _read_regular(path, *, key=False):
    """Never follow input links or use a receipt-supplied path."""
    path = Path(path).absolute()
    if key:
        _require(not {"workflow", "stage0_k0", "stage0_k0_v2", "raw_cache"}.intersection(path.parts)
                 and path.suffix.lower() not in {".csv", ".zip", ".json", ".jsonl"},
                 "signing keys must be outside data custody")
    _require(path.resolve(strict=True) == path, "input links prohibited")
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and (not key or (info.st_size == 32 and info.st_nlink == 1)),
             "expected a regular file of the required size")
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        _require(os.path.samestat(info, os.fstat(stream.fileno())), "input changed")
        return stream.read()


def _verify_code(code_root):
    # Exact file pins bind the reviewed row_view and partition_evidence_views
    # implementations without importing or executing either census module.
    for name, expected in _CODE.items():
        _require(_sha(_read_regular(Path(code_root) / "hegel_dual/stage0" / name)) == expected,
                 "reviewed source changed")


def _assemble(pins, production, views, legacy, projects, start, finish):
    _require(type(production) is bool and _PINS.keys() <= pins.keys() <= _PINS.keys() | {_CATALOG})
    for key, value in pins.items():
        _hex(value)
        if production and key in _PINS:
            _require(_PINS[key] == value, "frozen digest mismatch")
    times = [datetime.fromisoformat(stamp) for stamp in (start, finish)]
    for stamp, instant in zip((start, finish), times, strict=True):
        _require(instant.tzinfo == timezone.utc and stamp == instant.isoformat(timespec="microseconds"))
    elapsed = (times[1] - times[0]).total_seconds()
    _require(elapsed >= 0)
    receipt = dict(
        schema_version=SCHEMA_VERSION, authorization_scope=AUTHORIZATION_SCOPE,
        reviewed_git_head=REVIEWED_GIT_HEAD, doc_successor_git_head=DOC_SUCCESSOR_GIT_HEAD,
        turn12_ruling_sha256=TURN12_RULING_SHA256, stage1_protocol_sha256=STAGE1_PROTOCOL_SHA256,
        reader_sha256=_sha(_read_regular(__file__)), policy_sha256=_digest(_POLICY),
        code_sha256=_CODE, production_pins_enforced=production, input_sha256=pins,
        permitted_fields=_POLICY["permitted_fields"], exclusions=_POLICY["excluded"],
        started_at_utc=start, finished_at_utc=finish, elapsed_seconds=elapsed,
        clock_basis="UTC start plus monotonic elapsed time",
        frozen_inventory=_inventory(views, pins[_MANIFEST]),
        separation_matrix=_matrix(legacy, projects), projects=projects,
        project_aggregates_sha256=_digest(projects), **_assess(legacy, projects),
        prohibited_actions=dict.fromkeys(_COUNTERS, 0), real_release_authorized=False,
    )
    receipt["body_sha256"] = _digest(receipt)
    return receipt


def verify_export_sanitization(receipt) -> None:
    """Replay every aggregate and fixed field. Reject even rehashed extensions."""
    try:
        _require(type(receipt) is dict)
        body = receipt.copy()
        _require(_hex(body.pop("body_sha256")) == _digest(body), "body digest mismatch")
        pins = body["input_sha256"]
        views = body["frozen_inventory"]["evidence_views"]
        legacy = _historical_pair(pins[_MANIFEST], views)
        projects = {r: _project(r, body["projects"][r], _CATALOG in pins) for r in _RANKS}
        expected = _assemble(pins, body["production_pins_enforced"], views, legacy, projects,
                             body["started_at_utc"], body["finished_at_utc"])
        _require(canonical_json(receipt) == canonical_json(expected))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError, RecursionError):
        raise ValueError("unsafe partition audit export") from None


def audit_arena_a_partition(screening_bytes, manifest_bytes, report_bytes, masks_bytes,
                            anondb_bytes=None, *, enforce_production_pins=True, code_root=_ROOT):
    """Audit immutable byte snapshots. Unpinned mode is only for synthetic fixtures."""
    started = datetime.now(timezone.utc)
    tick = monotonic_ns()
    try:
        production = enforce_production_pins
        _require(type(production) is bool)
        inputs = {_SCREENING: screening_bytes, _REPORT: report_bytes, _MASKS: masks_bytes}
        if anondb_bytes is not None:
            inputs[_CATALOG] = anondb_bytes
        _require(type(manifest_bytes) is bytes and all(type(v) is bytes for v in inputs.values()))
        pins = {key: _sha(value) for key, value in inputs.items()}
        if production:
            for key in (_SCREENING, _REPORT, _MASKS):
                _require(pins[key] == _PINS[key], "frozen digest mismatch")
        _verify_code(code_root)
        views, arena = _manifest_projection(manifest_bytes, pins, production)
        legacy = _historical_pair(pins[_MANIFEST], views)
        _check_report(report_bytes, pins[_MANIFEST])
        sources = _screened_sources(screening_bytes, arena)
        catalog = _catalog(anondb_bytes, sources["1"])
        calendars = _calendars(masks_bytes, sources, pins)
        projects = {
            r: _project(r, _project_facts(r, sources[r], calendars, catalog), _CATALOG in pins)
            for r in _RANKS
        }
        finished = started + timedelta(microseconds=(monotonic_ns() - tick) // 1000)
        result = _assemble(pins, production, views, legacy, projects,
                           started.isoformat(timespec="microseconds"), finished.isoformat(timespec="microseconds"))
        # Detach the result from policy constants and repeated fold summaries.
        receipt = _load(canonical_json(result))
        verify_export_sanitization(receipt)
        return receipt
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError, OSError):
        raise ValueError("invalid or missing partition metadata") from None


def _inputs():
    # Production CLI reads only the four authenticated Stage-0 metadata JSON
    # files; raw_cache archives (including AnonDB.csv, which contains extra
    # columns beyond the 4-column static catalog schema) remain completely
    # sealed unless an independently separated static Cal sidecar is supplied.
    admission = _WORKFLOW / "stage0_k0"
    panel = _WORKFLOW / "stage0_k0_v2"
    screening = _read_regular(admission / _SCREENING)
    _require(_sha(screening) == _PINS[_SCREENING], "frozen screening mismatch")
    return (screening, _read_regular(panel / _MANIFEST), _read_regular(panel / _REPORT),
            _read_regular(panel / _MASKS), None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Turn 12 outcome-blind Arena A partition audit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signature-output", type=Path)
    parser.add_argument("--signing-key", type=Path, help="Raw 32-byte Ed25519 private key outside custody")
    args = parser.parse_args(argv)
    output = args.output
    signature = args.signature_output or output.with_suffix(".sig.json")
    if output.resolve() == signature.resolve() or any(
            os.path.lexists(path) or not path.parent.is_dir() for path in (output, signature)):
        parser.error("two distinct new files in existing directories are required")

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    key = (Ed25519PrivateKey.from_private_bytes(_read_regular(args.signing_key, key=True))
           if args.signing_key else Ed25519PrivateKey.generate())
    receipt = audit_arena_a_partition(*_inputs())
    _require(receipt["production_pins_enforced"] is True)
    verify_export_sanitization(receipt)
    payload = canonical_json(receipt)
    detached = dict(algorithm="Ed25519", public_key_hex=key.public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw).hex(), signature_hex=key.sign(payload).hex(),
        receipt_sha256=_sha(payload), one_shot_key=args.signing_key is None)
    with output.open("xb") as body, signature.open("xb") as proof:
        proof.write(canonical_json(detached))
        body.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
