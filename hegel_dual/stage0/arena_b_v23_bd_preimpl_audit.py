"""Turn 15 section 4. Static B2 evidence, with implementation and execution held.

The operator's separately authorized CLI run uses read-only HTTPS GETs of
public GitHub raw blobs at one revision. Public access grants neither
permission to redistribute nor any assumption of third-party data rights.
No checkout, upstream execution, valuation, region selection or raw export.
The offline evaluator takes bytes keyed by exact repository-relative paths.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import time
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from hashlib import sha1, sha256
from http.client import HTTPException
from pathlib import Path
from types import MappingProxyType
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from . import arena_b_v21_admission_custodian as _v21
from . import arena_b_v22_fcc_topology_probe as _v22


SATFC_PINNED_COMMIT = "13d57ca964a0f255550d654e5c567a5953e4791c"
RAW_BASE = f"https://raw.githubusercontent.com/newmanne/SATFC/{SATFC_PINNED_COMMIT}/"
MAX_WALL_SECONDS = 180.0
_NoRedirect = _v21._NoRedirect
JAVA_ROOT = "simulator/src/main/java/ca/ubc/cs/beta/fcc/"
_NOTICES = {
    "LICENSE": (739, "17bc72a8cca55862496dc5b04fe8607e8503cf69"),
    "README.md": (4017, "4ea627743e61db80041a656a9414ddd75a501ff8"),
    "build.gradle": (3319, "360008cfc83ba4eccaffca757bf4fc0e6a0c4c20"),
    "simulator/build.gradle": (2975, "ea92246ce947767f543b5e5368430d099ed89645"),
    "simulator/README.md": (11755, "f708504561616243d361c141795907fc09fc23cf"),
    "simulator/src/dist/replication/README.md": (5025, "80f23a5b2efbae6abc224ac77214b5267f1a777e"),
    "satfc/src/dist/license.txt": (35147, "94a9ed024d3859793618152ea559a168bbcbb5e2"),
}
_JAVA = {
    "simulator/parameters/SimulatorParameters.java": (35406, "b5d34ee3613dc649f54514dac728729cc5480347"),
    "simulator/parameters/MultiBandSimulatorParameters.java": (2469, "b586cd74f3ad9e2aa4ac48921426483b20e8a9ab"),
    "simulator/station/CSVStationDB.java": (3883, "3507b7789833969ad35bd4b908779bafd998be00"),
    "simulator/station/StationInfo.java": (5715, "01a998ca8b440e220d1f13b9fdafdd9b87ae28c8"),
    "simulator/station/IStationInfo.java": (2247, "37a2b9fcb8099be2f44998fe19a63c40d0c165c9"),
    "simulator/station/IStationDB.java": (619, "f1e13e2c00cc8b06012174499d554092b55cccf3"),
    "simulator/station/Nationality.java": (136, "86a47d60995755d1ec0abd0ade4ba38b3b22a549"),
    "simulator/valuations/PopValueModel2.java": (2848, "ea9445fc4beafef3a280f3cec7642a587da67103"),
    "simulator/valuations/PopValueModel.java": (2626, "2cc6c4f1626327634bb08ba7c7fa30d2f1a49822"),
    "simulator/utils/SimulatorUtils.java": (24351, "0f292329905c1ae7f3d8afc3213b484f070d2bd9"),
    "simulator/MultiBandAuctioneer.java": (37808, "a72bb020feba83ec2a377b71df9ab09d9b17eb55"),
    "vcg/VCGMip.java": (24225, "a7ee528ef04a4c29aa84c30cf45c88cb5851c0d6"),
}
NOTICE_PATHS = tuple(_NOTICES)
JAVA_PATHS = tuple(JAVA_ROOT + path for path in _JAVA)
STATION_PATH, DOMAIN_PATH, INTERFERENCE_PATH = (
    _v22.PINNED_INPUTS[name]["path"] for name in ("station_info", "domain", "interference")
)
_DIST_SHA256 = "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903"
_SHA256_REQUIRED = frozenset({NOTICE_PATHS[-1], STATION_PATH, DOMAIN_PATH, INTERFERENCE_PATH})


def _pins():
    # The tree supplies size and Git identity. Section 4 independently binds
    # the distribution text. Only section 2.2 and the probe bind the tables.
    pins = {
        path: dict(file_bytes=size, git_blob_sha1=blob,
                   sha256=_DIST_SHA256 if path == NOTICE_PATHS[-1] else None)
        for path, (size, blob) in {**_NOTICES, **dict(zip(JAVA_PATHS, _JAVA.values()))}.items()
    }
    for name in ("station_info", "domain", "interference"):
        pin = _v22.PINNED_INPUTS[name]
        pins[pin["path"]] = dict(file_bytes=pin["file_bytes"], git_blob_sha1=pin["git_blob_sha1"],
                                 sha256=pin["file_sha256"])
    return MappingProxyType({path: MappingProxyType(pin) for path, pin in pins.items()})


PINNED_INPUTS = _pins()
TARGETS = MappingProxyType(dict(station_count=2990, domain_entry_count=101868,
                                unique_undirected_pairs=2575466,
                                out_of_domain_channel_references=200827, eligible_count=1407))
_ACCESS = "READ_ONLY_PUBLIC_GITHUB_RAW_BLOBS_NO_EXECUTION_NO_REDISTRIBUTION_NO_DATA_GRANT_ASSUMED"
_PROHIBITED = (
    "java_invocations", "gradle_invocations", "simulator_runs", "scip_invocations", "solver_calls",
    "downloaded_code_executions", "historical_bids_files_read", "historical_participation_files_read",
    "valuation_files_read", "pop_values_csv_reads", "sealed_fields_decoded", "sealed_column_projections",
    "sealed_column_hashes", "raw_records_exported", "stations_imputed", "valuation_drops",
    "panels_selected", "profiles_sampled", "real_requests_generated", "outside_allowlist_fetches",
)
_PARSERS = {
    "auditor": sha256(Path(__file__).read_bytes()).hexdigest(),
    "topology": sha256(Path(_v22.__file__).read_bytes()).hexdigest(),
    "fcc_csv": sha256(Path(_v21.__file__).read_bytes()).hexdigest(),
}


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _digest(raw: bytes) -> dict:
    blob = sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0")
    blob.update(raw)
    return dict(file_bytes=len(raw), sha256=_sha(raw), git_blob_sha1=blob.hexdigest())


def _require(condition):
    if not condition:
        raise ValueError("invalid or unsafe audit evidence")


def _hashes(record):
    _require(type(record["file_bytes"]) is int and record["file_bytes"] >= 0
             and re.fullmatch("[a-f0-9]{64}", record["sha256"])
             and re.fullmatch("[a-f0-9]{40}", record["git_blob_sha1"]))


class _PinMismatch(ValueError):
    """No unverified bytes may reach the evidence extractors."""


def _verify_parsers():
    if (_PARSERS["topology"] != "84d4d378e2ea3f2a6067d822aa9c3fda4214baa450190c229d79837db1c301f8"
            or _PARSERS["fcc_csv"] != "20bb335038447ec82b60ece56632758a56384bf75de9f96b87e02f4e2595ca87"):
        raise _PinMismatch("unrecognized table parser")


def _verify_pin(path, digest):
    pin = PINNED_INPUTS[path]
    # Only the 18 tree-only files lack an independently supplied SHA-256.
    # Never silently weaken a mandatory pin if a table entry is incomplete.
    if (digest["file_bytes"] != pin["file_bytes"] or digest["git_blob_sha1"] != pin["git_blob_sha1"]
            or ((path in _SHA256_REQUIRED or pin["sha256"] is not None)
                and digest["sha256"] != pin["sha256"])):
        raise _PinMismatch("source identity mismatch")


def _authenticate(path, raw):
    if type(raw) is not bytes or len(raw) != PINNED_INPUTS[path]["file_bytes"]:
        raise _PinMismatch("missing or incomplete source")
    digest = _digest(raw)
    _verify_pin(path, digest)
    # Count only whole-file framing. Never decode the station file as text.
    crlf = raw.count(b"\r\n")
    cr, lf = raw.count(b"\r") - crlf, raw.count(b"\n") - crlf
    bom = raw.startswith(b"\xef\xbb\xbf")
    final = raw.endswith((b"\r", b"\n"))
    lines = crlf + cr + lf + int(len(raw) > 3 * bom and not final)
    return dict(**digest, bom=bom, crlf=crlf, cr=cr, lf=lf, final_newline=final, line_count=lines)


_REQUIRED = frozenset((*_v22._ALLOWED, "Population"))
_COMMERCIAL = frozenset({
    "Commercial", "NonCommercial", "Noncommercial", "Non-Commercial", "NCE", "Status",
    "IsCommercial", "IsNonCommercial", "CommercialStatus", "Commercial_Status", "IsNCE",
})
_PERMITTED = _REQUIRED | _COMMERCIAL
_REASONS = _v22._EXCLUSIONS
_POP_STOP = "STOP_POPULATION_INCOMPLETE_OR_INVALID"
_POP_OK = "PASS_POPULATION_COMPLETE"
_MAX_POPULATION = (1 << 31) - 1
_CSV_POLICY = dict(
    station_encoding="UTF-8_STRICT_PROJECTED_FIELDS_ONLY", bom="OPTIONAL_INITIAL_UTF8",
    station_dialect="COMMA_DOUBLE_QUOTE_DOUBLED_QUOTES_CR_LF_CRLF_FIXED_WIDTH_NO_TRIM",
    ordinal_base=1, null_grammar="NO_COERCION_EMPTY_OR_WHITESPACE_IS_BLANK",
    population_grammar="[1-9][0-9]*", maximum_population=_MAX_POPULATION,
    overflow_policy="CONSERVATIVE_SIGNED_32_BIT", population_required_units="PERSONS",
    projection="UTF8_COMPACT_JSON_ARRAYS_LF_HEADER_THEN_INTEGER_ID_RAW_STRING",
    id_set="UTF8_COMPACT_JSON_SORTED_INTEGER_ARRAY", tables="V22_V21_FCC_CSV",
    exclusion_order=list(_REASONS), uhf_channels=sorted(_v22.UHF_CHANNELS),
)
_COLUMN_PURPOSE = {
    "FacID": "STATION_DOMAIN_JOIN_AND_PROJECTION_KEY", "Country": "NATIONALITY_FILTER",
    "City": "STATION_METADATA_VALIDATION", "DMA": "MAINLAND_FILTER",
    "Eligible": "US_ELIGIBILITY_FILTER", "Channel": "HOME_BAND_VALIDATION_ONLY",
    "Population": "PERSON_COUNT_VALIDATION_ONLY",
}


def _station_records(raw):
    """Scan CSV delimiters, decoding only the header and authorized fields.

    In particular, no sealed field is sliced out of the parent blob. Its
    contents need not be valid UTF-8. Unknown header names are also masked.
    """
    pos = 3 if raw.startswith(b"\xef\xbb\xbf") else 0
    header = None
    while pos < len(raw):
        fields = {}
        index = 0
        while True:
            match = _v22._FIELD.match(raw, pos)
            _require(match is not None)
            if header is None or index in selected:
                token = raw[pos:match.start(1)]
                if token.startswith(b'"'):
                    token = token[1:-1].replace(b'""', b'"')
                fields[index] = token.decode("utf-8")
            pos = match.end()
            index += 1
            if match[1] != b",":
                break
        if header is None:
            header = list(fields.values())
            _require(0 < index <= 100 and all(header) and len(set(header)) == index
                     and _REQUIRED <= set(header))
            selected = {i: name for i, name in enumerate(header) if name in _PERMITTED}
            yield [selected.get(i, f"sealed_column_{i + 1:02d}") for i in range(index)]
        else:
            _require(index == len(header))
            yield {name: fields[i] for i, name in selected.items()}
    _require(header is not None)


def _id_digest(ids):
    return _sha(canonical_json(sorted(ids)))


def _projection(name, rows, ids):
    _require(name in _PERMITTED)
    payload = bytearray(canonical_json(["FacID", name]) + b"\n")
    for station in sorted(ids):
        payload.extend(canonical_json([station, rows[station][name]]) + b"\n")
    return dict(row_count=len(ids), **_digest(payload))


def _column_binding(name, ordinal, parent):
    return dict(parent_path=STATION_PATH, parent_sha256=parent["sha256"],
                parent_git_blob_sha1=parent["git_blob_sha1"], ordinal=ordinal,
                consumer=_COLUMN_PURPOSE.get(name, "COMMERCIAL_METADATA_REVIEW"),
                derivation="RAW_DECODED_FIELD", reference_vintage="UNRESOLVED",
                upstream_units="UNRESOLVED")


def _population_value(token):
    # Interoperate conservatively with both Java int and long consumers.
    if len(token) > 10 or not re.fullmatch(r"[1-9][0-9]*", token):
        return None
    value = int(token)
    return value if 0 < value <= _MAX_POPULATION and str(value) == token else None


def _population_passes(info, eligible_count, invalid):
    return (not invalid and eligible_count == TARGETS["eligible_count"]
            and info["unique_facids"] == TARGETS["station_count"]
            and not info["station_info_missing_from_domain"]
            and not info["domain_missing_from_station_info"])


def _population(rows, eligible, info):
    valid = []
    excluded_invalid = blank = zero = negative = missing = 0
    for station, row in rows.items():
        token = row["Population"]
        value = _population_value(token)
        if station in eligible:
            if value is not None:
                valid.append(value)
        elif value is None:
            excluded_invalid += 1
            blank += int(not token.strip())
            missing += int(token.strip().casefold() in {"", "na", "n/a", "null", "none", "nan"})
            zero += int(bool(re.fullmatch(r"[+-]?0+", token)))
            negative += int(bool(re.fullmatch(r"-0*[1-9][0-9]*", token)))
    invalid = len(eligible) - len(valid)
    passed = _population_passes(info, len(eligible), invalid)
    bounds = dict.fromkeys(("min", "median", "max", "sum"))
    if passed and valid:
        valid.sort()
        mid = len(valid) // 2
        median = valid[mid] if len(valid) % 2 else (valid[mid - 1] + valid[mid]) / 2
        bounds.update(min=valid[0], median=median, max=valid[-1], sum=sum(valid))
    return dict(verdict=_POP_OK if passed else _POP_STOP, eligible_count=len(eligible),
                eligible_valid_positive_integer_count=len(valid), eligible_invalid_count=invalid,
                excluded_count=len(rows) - len(eligible), excluded_missing_or_invalid_count=excluded_invalid,
                excluded_missing_count=missing, excluded_blank_count=blank, excluded_zero_count=zero,
                excluded_negative_count=negative, excluded_non_positive_count=zero + negative, **bounds)


def _station_audit(raw, domains, parent):
    records = _station_records(raw)
    header = next(records)
    ordinals = {name: i for i, name in enumerate(header, 1) if name in _PERMITTED}
    commercial = [name for name in ordinals if name in _COMMERCIAL]
    groups = {kind: {reason: set() for reason in _REASONS} for kind in ("disjoint", "overlapping")}
    rows = {}
    eligible = set()
    for row in records:
        station = _v21._positive(row["FacID"])
        _require(str(station) == row["FacID"] and station not in rows)
        country, dma = row["Country"], row["DMA"]
        flag = _v22._ELIGIBLE.get(row["Eligible"].lower())
        _require(country in ("US", "CA") and flag is not None)
        _require(country == "CA" or (dma.strip() and row["City"].strip()))
        channel = row["Channel"]
        _v22._home_band(country, 0 if channel == "0" else _v21._positive(channel))
        rows[station] = row
        if station not in domains:
            continue
        flags = (dma in _v22.NON_MAINLAND_DMAS, country == "US" and not flag,
                 country == "CA", domains[station].isdisjoint(_v22.UHF_CHANNELS))
        reasons = [name for name, excluded in zip(_REASONS, flags) if excluded]
        if not reasons:
            eligible.add(station)
        else:
            groups["disjoint"][reasons[0]].add(station)
            for reason in reasons:
                groups["overlapping"][reason].add(station)
    exclusions = {
        kind: {reason: dict(count=len(ids), id_set_sha256=_id_digest(ids))
               for reason, ids in group.items()} for kind, group in groups.items()
    }
    info = dict(
        unique_facids=len(rows), joined_stations=len(rows.keys() & domains.keys()),
        station_info_missing_from_domain=len(rows.keys() - domains.keys()),
        domain_missing_from_station_info=len(domains.keys() - rows.keys()),
        full_id_set_sha256=_id_digest(rows), domain_id_set_sha256=_id_digest(domains),
        eligible_id_set_sha256=_id_digest(eligible), column_count=len(header), header_order=header,
        permitted_column_ordinals=ordinals, commercial_columns=commercial,
        eligible_commercial_blank_counts={
            name: sum(not rows[i][name].strip() for i in eligible) for name in commercial},
    )
    projections = {
        name: dict(**_column_binding(name, ordinal, parent),
                   full=_projection(name, rows, rows), eligible=_projection(name, rows, eligible))
        for name, ordinal in ordinals.items()
    }
    return dict(station_info=info, exclusions=exclusions, projections=projections,
                population=_population(rows, eligible, info))


def _data_audit(sources, files):
    # v2.2 interns coordinates and retains the union of both orientations.
    # Stop at the national pre-cap join. Never invoke its region enumeration.
    domains, directions, tables = _v22._tables(sources[DOMAIN_PATH], sources[INTERFERENCE_PATH], math.inf)
    orientation = Counter(directions.values())
    del directions
    tables.update(forward_only=orientation[1], reverse_only=orientation[2], bidirectional=orientation[3])
    return dict(fcc_tables=tables, **_station_audit(sources[STATION_PATH], domains, files[STATION_PATH]))


# Java evidence is lexical. A line citation always refers to the authenticated
# original. Neither absence of a match nor a local guard proves reachability.
_J_LEXEME = re.compile(r'''//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''', re.S | re.X)
_REVIEW_LINES = {
    "SimulatorParameters": ((107, 129, "valuation_inputs"), (423, 435, "factory"),
                            (829, 837, "historical_loader")),
    "CSVStationDB": ((44, 59, "station_record"),),
    "PopValueModel2": ((48, 74, "population_law"),),
    "SimulatorUtils": ((210, 254, "dispatch"), (244, 275, "unvalued_stations"),
                       (370, 377, "removal")),
    "MultiBandAuctioneer": ((561, 578, "initial_clearing"),),
    "VCGMip": ((275, 280, "solver_binding"),),
}
_J_COLUMNS = {name.replace("-", "_DASH_"): name for name in _PERMITTED}
_J_FLAGS = {"-POP-VALUES": "POP_VALUES_FLAG", "-VALUE-FILE": "VALUE_FILE_FLAG",
            "-VALUES-FILE": "VALUES_FILE_FLAG", "-VALUES-SEED": "VALUES_SEED_FLAG",
            "-HISTORICAL-PARTICIPATION": "HISTORICAL_PARTICIPATION_FLAG",
            "-RAISE-CLOCK-TO-FULL-PARTICIPATION": "FULL_PARTICIPATION_FLAG"}
_J_MODELS = {"PopValueModel", "PopValueModel2"}
_J_STATIONS = {"CSVStationDB", "IStationInfo", "StationInfo", "IStationDB"}
_J_PARAMS = {"SimulatorParameters", "MultiBandSimulatorParameters"}
_J_RESERVED = re.compile(r"\b(?:CSV_\w+|SEALED_FIELD|POP_VALUES_CSV|PRIVATE_INPUT|REMOVAL_WARNING|"
                         r"SATFC_VALUE_FILE|" + "|".join(_J_FLAGS.values()) + r")\b", re.I)


def _java_code(owner, raw):
    """Project literal arguments at specific use sites before matching code."""
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    parts, tail, start = [], "", 0
    records = {"record", "csvRecord", "row", "rec", "csv", "r", "line"}
    for match in _J_LEXEME.finditer(text):
        # A similarly named Java identifier cannot stand in for a literal.
        fragment = _J_RESERVED.sub("_", text[start:match.start()])
        records.update(re.findall(r"\bCSVRecord\s+(\w+)\b", fragment))
        tail = (tail + fragment)[-384:]
        token = match.group()
        value = token[1:-1]
        projected = "_"
        if token.startswith("/"):
            projected = " " + "\n" * token.count("\n")
        elif token.startswith('"'):
            accessor = re.search(r"\b(\w+)\s*\.\s*(?:get|getString)\s*\(\s*$", tail)
            if owner == "CSVStationDB" and accessor and accessor[1] in records:
                if value in _PERMITTED:
                    projected = "CSV_" + value.replace("-", "_DASH_")
                elif value in {"Call", "Lat", "Lon"}:
                    projected = "SEALED_FIELD"
            elif owner in _J_PARAMS and value in _J_FLAGS and re.search(
                    r"@Parameter\s*\([^)]*\bnames\s*=\s*\{?\s*(?:\w+\s*,\s*)*$", tail):
                projected = _J_FLAGS[value]
            elif value == "SATFC_VALUE_FILE" and re.search(
                    r"\b(?:getenv|getProperty|env|getEnvironmentVariable)\s*\(\s*$|"
                    r"\bSystem\.getenv\(\)\.(?:get|getOrDefault)\s*\(\s*$|"
                    r"@Parameter\s*\([^)]*\b(?:env|environmentVariable|variable)\s*=\s*$", tail):
                projected = value
            elif re.search(r"\b(?:File|FileInputStream|FileReader|Paths\.get|\w*(?:read|open|load|"
                           r"resource|resolve)\w*)\s*\([^);]*$", tail, re.I):
                if value.rsplit("/", 1)[-1] == "popValues.csv":
                    projected = "POP_VALUES_CSV"
                elif re.search(r"(?:^|/)(?:historical|participation|bids?|max[-_]?cf|stick)[^/]*\.csv$",
                               value, re.I):
                    projected = "PRIVATE_INPUT"
            elif owner == "SimulatorUtils" and re.search(r"\b(?:log|logger)\.warn\s*\(\s*$", tail, re.I):
                if re.search(r"\bstations?\b", value, re.I) and re.search(
                        r"\b(?:remov\w+|drop\w*|exclud\w+|no value|unvalued|without value)", value, re.I):
                    projected = "REMOVAL_WARNING"
        parts.extend((fragment, projected))
        tail = (tail + projected)[-384:]
        start = match.end()
    return "".join(parts) + _J_RESERVED.sub("_", text[start:])


_J_NUMBER = re.compile(
    r"(?<![\w$.])(?:0[xX][0-9a-fA-F_]+[Ll]?|(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9][0-9_]*)"
    r"(?:[Ee][+-]?[0-9][0-9_]*)?[FfDdLl]?)(?![\w$])")
_J_RNG = re.compile(r"\b((?:LogNormal|Normal|Uniform(?:Real|Integer)?|Gaussian|Exponential|"
                    r"Binomial|Beta|Gamma)(?:Distribution)?|Random|Well19937c|MersenneTwister|"
                    r"next(?:Double|Int|Float|Long|Gaussian|Uniform|Boolean)|sample|random)\s*\(")
_J_PARSE = re.compile(r"\b((?:Integer|Long|Double|Float|Boolean)\.(?:parseInt|parseLong|"
                      r"parseDouble|parseFloat|parseBoolean|valueOf))\s*\(")
_J_PUBLIC = frozenset("""
    public private protected abstract static final class interface enum extends implements void
    int long float double boolean true false null new if else return this super while for do
    String File Math StrictMath min max pow log exp abs sqrt round floor ceil rint toIntExact
    Integer Long Double Float Boolean parseInt parseLong parseDouble parseFloat parseBoolean valueOf
    Random LogNormal Normal Uniform UniformReal UniformInteger Gaussian Beta Gamma Exponential Binomial
    LogNormalDistribution NormalDistribution UniformRealDistribution UniformIntegerDistribution
    GaussianDistribution ExponentialDistribution BinomialDistribution BetaDistribution GammaDistribution
    MersenneTwister Well19937c random rng seed sample setSeed nextGaussian nextUniform nextDouble
    nextBoolean nextInt nextFloat nextLong distribution draw mean mu sigma sd scale shape minimum maximum
    Population population getPopulation setPopulation getId getID id facID facId getFacID getFacId
    commercial isCommercial nonCommercial isNonCommercial isNCE getCommercial getStatus
    IStationInfo StationInfo IStationDB CSVStationDB station stationDB stations record row get getString
    getStation getStations getStationById getStationByID getAllStations getNationality getCountry
    getEligible isEligible getChannel getCity getDMA
    PopValueModel2 PopValueModel IValueModel model valueModel getValueModel getPopValueModel
    getPopValueModel2 popValues isPopValues getPopValues setValues getValue getValues hasValues
    value values generateValues generateValue valueFile getValueFile valuesFile getValuesFile
    System getenv getProperty Parameter names SATFC_VALUE_FILE POP_VALUES_FLAG VALUE_FILE_FLAG
    VALUES_FILE_FLAG VALUES_SEED_FLAG POP_VALUES_CSV PRIVATE_INPUT SEALED_FIELD REMOVAL_WARNING
    parameters params SimulatorParameters MultiBandSimulatorParameters SimulatorUtils
    historicalParticipation isHistoricalParticipation loadHistoricalData getHistoricalData
    HistoricalData HistoricalParticipation participation probability remove removeAll removeIf removeStation
    UHF HVHF LVHF OFF Band band getBand getHomeBand volume getVolume setVolume openingPrice
    getOpeningPrice bandWeight getBandWeight getBenchmarkPrice price cap target clearingTarget
    VCGMip MultiBandAuctioneer performInitialClearing initialClearing solve import ilog cplex IloCplex
    Getter Setter RequiredArgsConstructor AllArgsConstructor Data US CA USA CANADA UNITED_STATES Nationality
""".split()) | {"CSV_" + name for name in _J_COLUMNS} | set(_J_FLAGS.values())
_J_WORD = re.compile(r"(?<![\w$])[A-Za-z_$][\w$]*")


def _java_signature(owner, code):
    modifiers = r"\b(?:(?:public|protected|private|static|final|abstract|synchronized)\s+)*"
    java_type = r"[A-Za-z_$][\w$.]*(?:<[\w ,<>.]+>)?(?:\[\])*"
    patterns = {"type_signature": rf"(?:class|interface|enum)\s+{owner}\b(?:<[^>]+>)?"
                rf"(?: (?:extends|implements) {java_type}(?:, *{java_type})*)*"}
    if owner in _J_MODELS:
        argument = rf"(?:@\w+ )*(?:final )?{java_type} \w+"
        patterns["constructor_signature"] = (rf"{owner} *\( *(?:{argument}(?:, *{argument})*)? *\)"
                                             rf"(?: throws {java_type}(?:, *{java_type})*)?")
    if owner in _J_STATIONS:
        patterns["getter_signature"] = (
            r"(?:[A-Z][\w<>.,\[\]]*|long|int|double|boolean|float)\s+"
            r"(?:get(?:Population|Id|ID|FacID|FacId|Country|Nationality|Channel|"
            r"HomeBand|Commercial|Status|Volume|Values?)|is(?:Eligible|Commercial|NonCommercial|NCE))\s*\(\s*\)")
    for kind, pattern in patterns.items():
        match = re.search(modifiers + pattern + r"$", code)
        if match and not re.search(r"\b(?:new|return|throw)\s+$", code[:match.start()]) and not re.search(
                r"\b(?:Call|Lat|Lon)\b", match.group()):
            return kind, match.group()
    return None, None


def _java_expression(code, names):
    # Preserve operand identity across evidence rows, without disclosing arbitrary
    # variable names, log messages, file paths or other string contents.

    def replace(match):
        name = match.group()
        if name in _J_PUBLIC or name == "_":
            return name
        return names.setdefault(name, f"local{len(names) + 1}")

    return _J_WORD.sub(replace, code)


_J_FACTS = {
    "pop_values_csv": r"\bPOP_VALUES_CSV\b",
    "pop_values_flag": r"\bPOP_VALUES_FLAG\b",
    "explicit_value_file": r"\b(?:VALUES?_FILE_FLAG|SATFC_VALUE_FILE|(?:get)?values?File)\b",
    "satfc_value_file": r"\bSATFC_VALUE_FILE\b",
    "population_mode": r"\b(?:is|get)?popValues\b",
    "constructs_pop_value_model2": r"\bnew\s+PopValueModel2\s*\(",
    "population": r"\b(?:get|set|CSV_)?population\b",
    "participation": r"\b\w*participat\w*\b",
    "historical_reference": r"\b\w*historical\w*\b",
    "external_input": r"\b(?:PRIVATE_INPUT|\w*(?:maxCF|stickValues|bidFile|participationFile)\w*)\b",
    "volume": r"\b\w*volume\w*\b",
    "opening_price": r"\b\w*(?:openingPrice|benchmarkPrice|initialPrice|baseClockPrice)\w*\b",
    "band_weight": r"\b\w*(?:bandWeight|bandFactor|bandMultiplier|vhfDiscount)\w*\b",
    "target": r"\b\w*(?:clearingTarget|maxChannel|targetBand)\w*\b",
    "noise": r"\b\w*(?:noise|redraw|reject|truncat)\w*\b",
    "quantization": r"\b(?:round|floor|ceil|rint|toIntExact)\s*\(|\((?:long|int)\)",
    "randomness": r"\b\w*(?:Random|Seed|RNG)\w*\b",
}
_J_FACTS = {name: re.compile(pattern, re.I) for name, pattern in _J_FACTS.items()}
_J_KINDS = set(_J_FACTS) | set("""
    type_signature constructor_signature getter_signature generated_accessor constructor_annotation csv_read conversion
    population_product population_factory nationality_definition station_db_contract
    sealed_read commercial_branch model_arithmetic distribution random_draw clamp band_factor
    model_dispatch value_file_precedes_model historical_loader historical_loader_independent_of_participation
    station_removal unvalued_station_removal removal_warning initial_clearing cplex_binding cplex_import
""".split())


def _java_kinds(owner, code, context):
    """Classify only syntactic evidence in the appropriate static consumer."""
    kinds = set()
    if code.startswith("import "):
        if owner in {"MultiBandAuctioneer", "VCGMip"} and re.match(r"import (?:static )?ilog\.cplex\.", code):
            kinds.add("cplex_import")
        return kinds
    if re.match(r"(?:log|logger)\.", code, re.I):
        return {"removal_warning"} if "REMOVAL_WARNING" in code else set()
    kinds.update(name for name, pattern in _J_FACTS.items() if pattern.search(code))
    if re.search(r"\b(?:if|while)\s*\(|\?|&&|\|\|", code) and re.search(
            r"\b(?:\w*commercial\w*|(?:is|get)?NCE|(?:get)?Status)\b", code, re.I):
        kinds.add("commercial_branch")
    if owner in _J_MODELS:
        if _J_RNG.search(code):
            kinds.add("random_draw")
        if re.search(r"\b\w*Distribution\b|\b(?:LogNormal|Normal|Uniform)\s*\(", code):
            kinds.add("distribution")
        if _J_NUMBER.search(code) or re.search(r"[*+/\-]|\b(?:if|while|return|Math|setValues)\b", code):
            kinds.add("model_arithmetic")
        if re.search(r"\b(?:min|max|clamp|truncate)\s*\(", code):
            kinds.add("clamp")
        if "population" in kinds and "*" in code:
            kinds.add("population_product")
        if re.search(r"\b(?:UHF|HVHF|LVHF|Band|\w*band\w*)\b", code, re.I):
            kinds.add("band_factor")
    if owner in _J_STATIONS:
        if re.search(r"\bCSV_\w+", code):
            kinds.add("csv_read")
        if "SEALED_FIELD" in code:
            kinds.add("sealed_read")
        if _J_PARSE.search(code):
            kinds.add("conversion")
        if re.search(r"@(?:Getter|Data)\b", code):
            kinds.add("generated_accessor")
        if owner in {"IStationDB", "CSVStationDB"} and re.search(
                r"\b(?:removeStation|getStation|getAllStations|getStations|getStationByI[dD])\s*\(", code):
            kinds.add("station_db_contract")
    if owner == "Nationality" and re.fullmatch(r"(?:US|CA|USA|CANADA|UNITED_STATES)(?:\s*,\s*"
                                               r"(?:US|CA|USA|CANADA|UNITED_STATES)),?", code):
        kinds.add("nationality_definition")
    if (owner in _J_PARAMS and "constructs_pop_value_model2" in kinds
            and "population_guard" in context):
        kinds.add("population_factory")
    if owner in _J_PARAMS and re.search(
            r"\b(?:new\s+\w*Historical\w*|(?:load|read|init|get)\w*Historical\w*|"
            r"\w*Historical\w*\.(?:load|read|from|create)\w*)\s*\(", code, re.I):
        if not re.search(r"\b[\w<>]+\s+(?:load|read|init|get)\w*Historical\w*\s*\([^)]*\)$", code, re.I):
            kinds.add("historical_loader")
            if "history_guard" not in context:
                kinds.add("historical_loader_independent_of_participation")
    if owner == "SimulatorUtils":
        if re.search(r"\b\w*(?:popValues?|values?Model|valueGenerator|generateValues)\w*\b", code, re.I):
            kinds.add("model_dispatch")
            if "fallback" in context:
                kinds.add("value_file_precedes_model")
        if re.search(r"\b(?:removeStation\w*|\w*station\w*(?:\(\))?\.remove\w*)\s*\(", code, re.I):
            kinds.add("station_removal")
            if "values" in context or re.search(r"value", code, re.I):
                kinds.add("unvalued_station_removal")
    if owner in {"MultiBandAuctioneer", "VCGMip"}:
        if re.search(r"\b(?:\w*initial\w*clear\w*|\w*clear\w*initial\w*|"
                     r"VCGMip(?:\.\w+)?|\w*clearing\w*mip\w*)\s*\(", code, re.I):
            kinds.add("initial_clearing")
        if re.search(r"\b(?:IloCplex|cplex)\b", code, re.I):
            kinds.add("cplex_binding")
    return kinds


def _literal_type(token):
    if token[-1] in "Ll":
        return "long"
    if token.lower().startswith("0x"):
        return "int"
    if token[-1] in "Ff":
        return "float"
    return "double" if re.search(r"[.eEdD]", token) else "int"


def _java_evidence(owner, raw):
    code = _java_code(owner, raw)
    rows, scopes, closed = [], [set()], set()
    names = {}
    start = depth = 0
    for boundary in re.finditer(r"[(){};]", code):
        marker = boundary.group()
        depth += (marker == "(") - (marker == ")")
        if depth or marker in "()":
            continue
        fragment = code[start:boundary.start()]
        offset = start + len(fragment) - len(fragment.lstrip())
        start = boundary.end()
        statement = " ".join(fragment.split())
        context = scopes[-1] - {"file_check", "file_return"}
        declaration = re.search(r"\b(?:class|interface|enum) (\w+)", statement)
        if len(scopes) == 1 and declaration and declaration[1] != owner:
            context.add("unrelated_type")
        if "file_return" in closed:
            scopes[-1].add("fallback")
            context.add("fallback")
        elif statement.startswith("else") and "file_check" in closed:
            context.add("fallback")
        closed = set()
        if re.search(r"\bif\s*\(.*(?:get)?values?File(?:\(\))?\s*(?:!=\s*null|\.isPresent\()|"
                     r"\bif\s*\(.*(?:nonNull\(|null\s*!=).*values?File", statement, re.I):
            context.add("file_check")
            if marker == ";":
                closed.add("file_check")
                if re.search(r"\)\s*return\b", statement):
                    closed.add("file_return")
        if "file_check" in scopes[-1] and re.match(r"return\b", statement):
            scopes[-1].add("file_return")
        if re.search(r"\b(?:if|while)\s*\([^)]*historical|historical\w*.*\?", statement, re.I):
            context.add("history_guard")
        if re.search(r"\bif\s*\(\s*(?:\w+\.)*(?:is|get)?popValues(?:\(\))?\s*(?:==\s*true\s*)?\)"
                     r"|\bpopValues\s*\?", statement, re.I):
            context.add("population_guard")
        if re.search(r"value", statement, re.I):
            context.add("values")
        if marker == "{":
            scopes.append(context)
        elif marker == "}":
            _require(len(scopes) > 1)
            closed = scopes.pop()
        if not statement or "unrelated_type" in context:
            continue
        signature, expression = _java_signature(owner, statement)
        if signature:
            kinds = {signature}
            if "@Data" in statement or "@Getter" in statement:
                kinds.add("generated_accessor")
            if re.search(r"@(?:AllArgs|RequiredArgs|NoArgs)Constructor\b", statement):
                kinds.add("constructor_annotation")
        else:
            kinds = _java_kinds(owner, statement, context)
            if not kinds:
                continue
            expression = _java_expression(statement, names)
        literals = _J_NUMBER.findall(expression)
        first = code.count("\n", 0, offset) + 1
        rows.append(dict(start_line=first, end_line=first + fragment.strip().count("\n"),
                         kinds=sorted(kinds), expression=expression, literals=literals,
                         literal_types=list(map(_literal_type, literals))))
    _require(len(scopes) == 1 and depth == 0)
    return rows


def _java_summary(rows):
    kinds = {kind for row in rows for kind in row["kinds"]}
    expressions = "\n".join(row["expression"] for row in rows)
    summary = {name: name in kinds for name in (
        "population_product", "population_factory", "constructs_pop_value_model2",
        "explicit_value_file", "satfc_value_file", "historical_loader", "removal_warning",
        "historical_loader_independent_of_participation", "value_file_precedes_model",
        "unvalued_station_removal", "cplex_import", "initial_clearing", "external_input")}
    columns = set(re.findall(r"\bCSV_(\w+)", expressions)) & _J_COLUMNS.keys()
    flags = [flag for flag, symbol in _J_FLAGS.items() if re.search(rf"\b{symbol}\b", expressions)]
    return dict(summary, csv_columns=sorted(_J_COLUMNS[key] for key in columns), parameter_flags=flags,
                pop_values_csv_input="DIRECT_REFERENCE" if "pop_values_csv" in kinds else "NO_DIRECT_REFERENCE",
                conversions=sorted(set(_J_PARSE.findall(expressions))),
                rng_calls=sorted(set(_J_RNG.findall(expressions))),
                reads_sealed_columns="sealed_read" in kinds, commercial_status_branch="commercial_branch" in kinds,
                pop_values_csv_referenced="pop_values_csv" in kinds)


def _review_ranges(owner, rows, line_count):
    # A reference in the amendment is not by itself a positive source finding.
    return [
        dict(consumer=consumer, start_line=first, end_line=last,
             observed_kinds=sorted({kind for row in rows
                                    if row["start_line"] <= last and row["end_line"] >= first
                                    for kind in row["kinds"]}))
        for first, last, consumer in _REVIEW_LINES.get(owner, ()) if last <= line_count
    ]


def _java_trace(sources):
    result = {}
    for path in JAVA_PATHS:
        owner = Path(path).stem
        rows = _java_evidence(owner, sources[path])
        ranges = _review_ranges(owner, rows, len(sources[path].splitlines()))
        result[path] = dict(_digest(sources[path]), evidence=rows, summary=_java_summary(rows),
                            review_ranges=ranges)
    return result


def _verify_java(trace, files):
    _require(type(trace) is dict and set(trace) == set(JAVA_PATHS))
    for path, entry in trace.items():
        keys = {"sha256", "git_blob_sha1", "file_bytes"}
        _require(type(entry) is dict and set(entry) == keys | {"evidence", "summary", "review_ranges"})
        _require(all(entry[k] == files[path][k] for k in keys))
        rows = entry["evidence"]
        _require(type(rows) is list and len(rows) <= 384)
        names = {}
        previous = 1
        for row in rows:
            _require(type(row) is dict and set(row) == {
                "start_line", "end_line", "expression", "kinds", "literals", "literal_types"})
            first, last = row["start_line"], row["end_line"]
            _require(type(first) is type(last) is int and previous <= first <= last <= files[path]["line_count"])
            previous = last
            kinds, expression = row["kinds"], row["expression"]
            _require(type(kinds) is list and kinds and kinds == sorted(set(kinds)) and set(kinds) <= _J_KINDS)
            _require(type(expression) is str and 0 < len(expression) <= 1024 and re.fullmatch(
                r"[a-zA-Z0-9_$@<>\[\](){}., !~%&|?=:+*/^;\-]+", expression))
            if any(k.endswith("_signature") for k in kinds):
                signature, text = _java_signature(Path(path).stem, expression)
                _require(signature in kinds and text == expression)
            else:
                _require(expression == _java_expression(expression, names))
            literals = _J_NUMBER.findall(expression)
            _require(row["literals"] == literals and row["literal_types"] == list(map(_literal_type, literals)))
        _require(canonical_json(entry["summary"]) == canonical_json(_java_summary(rows)))
        ranges = _review_ranges(Path(path).stem, rows, files[path]["line_count"])
        _require(canonical_json(entry["review_ranges"]) == canonical_json(ranges))


def _source_blockers(trace):
    """Require positive evidence for the pinned trace. Runtime review stays open."""
    models = {Path(path).stem: entry for path, entry in trace.items()}
    model = models["PopValueModel2"]
    params, utils = models["SimulatorParameters"]["summary"], models["SimulatorUtils"]["summary"]
    observed = {kind for row in model["evidence"] for kind in row["kinds"]}
    station = models["CSVStationDB"]["summary"]
    checks = {
        "SOURCE_DEFINITIONS": all(any("type_signature" in row["kinds"] for row in source["evidence"])
                                  for source in models.values()),
        "BD_MODEL_TRACE": {"type_signature", "population", "random_draw", "model_arithmetic"} <= observed
        and any(row["literals"] for row in model["evidence"]),
        "BD_POPULATION_PRODUCT": model["summary"]["population_product"],
        "BD_EXTERNAL_INPUT": not (model["summary"]["pop_values_csv_referenced"]
                                  or model["summary"]["external_input"] or model["summary"]["explicit_value_file"]),
        "STATION_CSV_TRACE": {"FacID", "Population"} <= set(station["csv_columns"]) and bool(station["conversions"]),
        "STATION_POPULATION_ACCESS": all(
            any(("getPopulation" in row["expression"] and "getter_signature" in row["kinds"])
                or ("generated_accessor" in row["kinds"] and ("type_signature" in row["kinds"]
                                                              or "population" in row["kinds"]))
                for row in models[owner]["evidence"])
            for owner in ("StationInfo", "IStationInfo")),
        "SEALED_READ_DEPENDENCY": not any(entry["summary"]["reads_sealed_columns"] for entry in models.values()),
        "POPULATION_FACTORY": params["population_factory"] and "-POP-VALUES" in params["parameter_flags"],
        "VALUE_FILE_PARAMETER": params["explicit_value_file"],
        "HISTORICAL_LOADER": params["historical_loader_independent_of_participation"],
        "VALUE_FILE_PRECEDENCE": utils["value_file_precedes_model"],
        "STATION_REMOVAL": utils["unvalued_station_removal"],
        "CLEARING_TRACE": models["MultiBandAuctioneer"]["summary"]["initial_clearing"],
        "CLEARING_EXTERNAL_INPUT": not any(models[m]["summary"]["external_input"]
                                           for m in ("MultiBandAuctioneer", "VCGMip")),
        "CPLEX_TRACE": models["VCGMip"]["summary"]["cplex_import"],
    }
    return [name for name, satisfied in checks.items() if not satisfied]


# Notice evidence describes text at the pin. It never adjudicates a grant.
_OPEN = "OPEN_REQUIRES_LEGAL_SIGN_OFF"
_README_PATHS = (NOTICE_PATHS[1], *NOTICE_PATHS[4:6])
_BUILD_PATHS = NOTICE_PATHS[2:4]
_LICENSE_FAMILIES = {
    "MIT": r"\bpermission is hereby granted, free of charge, to any person obtaining a copy"
           r".{0,180}\bto deal in the software without restriction\b",
    "Apache-2.0": r"\bapache license,? version 2\.0\b",
    "GPL-3.0": r"\bgnu general public license(?: as published by the free software foundation)?"
               r"[,;: ]+(?:either )?(?:version 3\b|v3\b)",
    "BSD": r"\bredistribution and use in source and binary forms, with or without modification,"
           r" are permitted provided that the following conditions are met\b",
}
_PROVENANCE_PATTERNS = {
    "FCC": r"\b(?:FCC|Federal Communications Commission)\b",
    "data_origin": r"\b(?:data(?:sets?)?|stations?|population|interference|domains?|constraints?|inputs?)\b"
                   r".{0,100}\b(?:provided|obtained|released|published|derived|sourced|downloaded|from|by)\b"
                   r"|\b(?:provided|released|published|supplied|download)\b.{0,60}\b(?:datasets?|data)\b",
    "third_party": r"\b(?:third[- ]party|contractors?|Canadian|Canada|Nielsen)\b",
    "redistribution_terms": r"\b(?:redistribut\w+|public domain|attribution|copyright|licen[cs]ed? under)\b",
    "redistribution_restricted": r"\b(?:no|cannot|(?:can|may|must|do|shall) not) (?:be )?(?:re)?distribut\w*"
                                 r"|\b(?:re)?distribution (?:is )?(?:prohibited|restricted|forbidden|not permitted)",
    "restricted_use": r"\b(?:non[- ]?commercial|research|academic|personal|internal) (?:(?:use|purposes?) )?only\b"
                      r"|\ball rights reserved\b",
}
_SUBJECTS = {
    "station_metadata": r"\b(?:stations?|population|DMA|commercial status)\b",
    "domains": r"\bdomains?\b",
    "interference": r"\b(?:interference|constraints?|OET[- ]?69)\b",
    "simulator": r"\b(?:simulator|SATFC|software|code)\b",
    "data": r"\b(?:data|datasets?|inputs?)\b",
    "FCC": _PROVENANCE_PATTERNS["FCC"],
    "third_party": _PROVENANCE_PATTERNS["third_party"],
}


def _notice_prose(raw, markdown):
    """Keep prose separate from examples, file lists, markup and JSON metadata."""
    fence = None
    comment = False
    for line, original in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        stripped = original.strip()
        if comment or stripped.startswith("<!--"):
            comment = "-->" not in stripped
            continue
        if stripped.startswith(("```", "~~~")):
            fence = None if fence == stripped[:3] else fence or stripped[:3]
            continue
        if fence or "|" in original or (markdown and original.startswith(("    ", "\t"))):
            continue
        if stripped.startswith(("{", "[{", '"')) or re.match(r"(?i)^(?:file(?:name)?|path)\s*[:=]", stripped):
            continue
        prose = re.sub(r'`[^`]*`|"[^"]*"|\{[^}]*\}|\]\([^)]*\)|https?://\S+|<!--.*?-->', " ", stripped)
        if markdown:
            prose = re.sub(r"\S*(?:/[\w.-]+|\.[a-zA-Z0-9]{1,10})\b\S*", " ", prose)
        yield line, " ".join(prose.split())


def _license_notice(path, raw):
    lines = [line.lower() for _, line in _notice_prose(raw, markdown=False)]
    text = " ".join(" ".join(lines).split())
    identifiers = re.findall(r"(?m)^spdx-license-identifier: ([\w.-]+)$", "\n".join(lines))
    matches = [family for family, pattern in _LICENSE_FAMILIES.items()
               if re.search(pattern, text) or family.lower() in identifiers
               or (family == "GPL-3.0" and {"gpl-3.0-only", "gpl-3.0-or-later"}.intersection(identifiers))]
    family = matches[0] if len(matches) == 1 else "UNRESOLVED"
    if not matches and re.search(r"\b(?:permission|licen[cs]ed under|copyright|redistribution)\b", text):
        family = "custom"
    restricted = any(re.search(_PROVENANCE_PATTERNS[kind], text)
                     for kind in ("redistribution_restricted", "restricted_use"))
    return dict(path=path, **_digest(raw), family=family, restrictive=restricted)


def _provenance(raw):
    """Index the subject and kind of a clause without copying uncontrolled prose."""
    findings = []
    for line, prose in _notice_prose(raw, markdown=True):
        subjects = sorted(key for key, pattern in _SUBJECTS.items() if re.search(pattern, prose, re.I))
        for kind, pattern in _PROVENANCE_PATTERNS.items():
            if re.search(pattern, prose, re.I):
                findings.append(dict(kind=kind, line_start=line, line_end=line, subjects=subjects))
    return findings


# Only dependency arguments at the beginning of a declaration are projected.
# Do not evaluate Gradle, expand interpolation, resolve local files or emit paths.
_CONFIGS = {"compile", "implementation", "api", "classpath", "runtime", "runtimeOnly",
            "compileOnly", "testCompile", "testImplementation", "testRuntime", "testRuntimeOnly",
            "annotationProcessor", "provided", "providedCompile"}
_GRADLE_TOKEN = re.compile(
    r"""(?P<comment>//[^\n]*|/\*.*?\*/|'''(.*?)'''|\"\"\"(.*?)\"\"\")"""
    r"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|[\w.$]+|\n|[^\s]""", re.S)
_PART = r"[\w.+${}-]{1,80}"
_DEP_GRAMMAR = {
    "module": rf"{_PART}:{_PART}(?::{_PART}){{0,2}}(?:@jar)?",
    "project": r"(?::[\w.-]{1,64}){1,4}",
    "jar": r"[\w.-]{1,100}\.jar",
    "reference": r"(?i:(?:cplex|ilog)(?:Jar|Path|File)?)",
}


def _gradle_declarations(raw):
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    tokens, line = [], 1
    for match in _GRADLE_TOKEN.finditer(text):
        token = match[0]
        if match["comment"] is not None:
            line += token.count("\n")
            continue
        if token in ("\n", ";", "{", "}"):
            if tokens and tokens[0] in _CONFIGS:
                yield start, line, tokens
            tokens = []
            line += int(token == "\n")
            continue
        if not tokens:
            start = line
        tokens.append(token)
    if tokens and tokens[0] in _CONFIGS:
        yield start, line, tokens


def _gradle_names(tokens):
    args = [t for t in tokens[1:] if t not in ("(", ")", ",")]
    if not args:
        return
    if args[0] == "group":
        fields = {}
        for key, colon, value in zip(args[::3], args[1::3], args[2::3]):
            if colon == ":" and key in ("group", "name", "version"):
                fields[key] = value.strip("'\"")
        if {"group", "name"} <= fields.keys():
            yield "module", ":".join(fields[k] for k in ("group", "name", "version") if k in fields)
        return
    if args[0] == "fileTree" and "include" in args:
        args = args[args.index("include") + 1:]
        for token in args:
            if token[0] in ("'", '"'):
                yield "jar", token[1:-1].rsplit("/", 1)[-1]
            elif token not in (":", "["):
                break
        return
    kind = {"files": "jar", "file": "jar", "project": "project"}.get(args[0], "module")
    for token in args[int(kind != "module"):]:
        if token[0] not in ("'", '"'):
            if re.fullmatch(_DEP_GRAMMAR["reference"], token):
                yield "reference", token
            break
        name = token[1:-1]
        yield kind, name.rsplit("/", 1)[-1] if kind == "jar" else name


def _dependency(kind, name, config, start, end):
    _require(config in _CONFIGS and kind in _DEP_GRAMMAR
             and re.fullmatch(_DEP_GRAMMAR[kind], name, re.ASCII))
    cplex = kind == "reference" or bool(re.search(r"(?:^|[.:-])(?:ilog|cplex)(?:[0-9.:-]|$)", name, re.I))
    commercial = cplex or "gurobi" in name.lower()
    open_candidate = kind == "module" and re.match(
        r"(?:org\.apache\.|com\.google\.(?:guava|inject|code\.gson):|org\.slf4j:|org\.projectlombok:"
        r"|com\.fasterxml\.|junit:|org\.junit\.|commons-[\w.-]+:|ch\.qos\.logback:)", name)
    family = ("COMMERCIAL" if commercial else
              "OPEN_SOURCE_CANDIDATE_REVIEW_TERMS" if open_candidate else "UNRESOLVED")
    return dict(kind=kind, name=name, configuration=config, line_start=start, line_end=end,
                cplex_or_ilog=cplex, commercial=commercial, family=family)


def _gradle_audit(raw):
    dependencies, unresolved = [], []
    for start, end, tokens in _gradle_declarations(raw):
        names = list(_gradle_names(tokens))
        if not names or any(kind == "reference" for kind, _ in names):
            unresolved.append(start)
        for kind, name in names:
            if re.fullmatch(_DEP_GRAMMAR[kind], name, re.ASCII):
                dependencies.append(_dependency(kind, name, tokens[0], start, end))
            else:
                unresolved.append(start)
    return dict(dependencies=dependencies, unresolved_lines=sorted(set(unresolved)),
                cplex_or_ilog=any(dep["cplex_or_ilog"] for dep in dependencies))


def _rights_report(root, distribution, gradle, provenance):
    restriction = any(entry["kind"] in ("redistribution_restricted", "restricted_use")
                      for entries in provenance.values() for entry in entries)
    redistribution = "STOP" if restriction else _OPEN
    origins = {
        "domains": "SATFC_NOV2015_VERIFY_FCC_CANADIAN_CONTRIBUTIONS_AND_TRANSFORMATIONS",
        "interference": "SATFC_NOV2015_VERIFY_FCC_OET69_CONTRACTORS_AND_CROSS_BORDER_INPUTS",
        "station_metadata": "SATFC_VERIFY_FCC_VINTAGE_GRIDS_CONTOURS_DMA_AND_COMMERCIAL_STATUS",
        "simulator_and_resources": "SATFC_VERIFY_HEADERS_SUBMODULES_SCOPE_AND_LINKAGE",
        "solver_proof_runtime_adapters": "PROPOSED_ONLY_VERIFY_DEPENDENCIES_AND_NOTICES",
        "cplex": "COMMERCIAL_EXCLUDED_FROM_PROPOSED_BUILD_AND_USE",
        "derived_artifacts": "INHERITED_RESTRICTIONS_VERIFY_RECONSTRUCTIBILITY_SEALED_BY_DEFAULT",
    }
    uses = ("acquisition", "private_computation", "transformation", "retention", "publication",
            "redistribution", "attribution", "deletion")
    clearances = {}
    for key, origin in origins.items():
        decisions = dict.fromkeys(uses, "STOP" if key == "cplex" else _OPEN)
        if key in ("domains", "interference", "station_metadata", "derived_artifacts"):
            decisions["redistribution"] = redistribution
        if key == "simulator_and_resources" and (root["restrictive"] or distribution["restrictive"]):
            decisions["redistribution"] = "STOP"
        clearances[key] = dict(origin_review=origin, legal_clearance="STOP" if "STOP" in decisions.values() else _OPEN,
                               per_use=decisions)
    # Different text families flag a potential scope conflict for human review.
    families = {root["family"], distribution["family"]}
    return dict(root_license=root, distribution_license=distribution, gradle=gradle,
                provenance=provenance, license_scope_ambiguous=True,
                license_conflict=len(families) > 1 and families <= _LICENSE_FAMILIES.keys(),
                code_license_does_not_confer_data_rights=True,
                data_redistribution_rights=redistribution, clearances=clearances,
                reviewer_identity_and_authority="UNVERIFIED_SEPARATE_DATED_LEGAL_RECEIPT_REQUIRED",
                implementation_and_redistribution="HOLD")


def _rights_audit(sources):
    return _rights_report(
        *(_license_notice(path, sources[path]) for path in (NOTICE_PATHS[0], NOTICE_PATHS[-1])),
        {path: _gradle_audit(sources[path]) for path in _BUILD_PATHS},
        {path: _provenance(sources[path]) for path in _README_PATHS})


def _verify_rights(rights, files):
    root, distribution = rights["root_license"], rights["distribution_license"]
    for path, notice in ((NOTICE_PATHS[0], root), (NOTICE_PATHS[-1], distribution)):
        _require(notice.keys() == {"path", "file_bytes", "git_blob_sha1", "sha256", "family", "restrictive"}
                 and notice["path"] == path and type(notice["restrictive"]) is bool
                 and notice["family"] in (*_LICENSE_FAMILIES, "custom", "UNRESOLVED")
                 and all(notice[key] == files[path][key] for key in ("file_bytes", "sha256", "git_blob_sha1")))
    gradle, provenance = rights["gradle"], rights["provenance"]
    _require(gradle.keys() == set(_BUILD_PATHS) and provenance.keys() == set(_README_PATHS))
    for path, evidence in provenance.items():
        _require(type(evidence) is list and len(evidence) <= 512)
        for item in evidence:
            line = item["line_start"]
            _require(item.keys() == {"kind", "line_start", "line_end", "subjects"}
                     and item["kind"] in _PROVENANCE_PATTERNS
                     and item["subjects"] == sorted(set(item["subjects"])) and set(item["subjects"]) <= _SUBJECTS.keys()
                     and type(line) is type(item["line_end"]) is int and 1 <= line == item["line_end"]
                     and line <= files[path]["line_count"])
    for path, build in gradle.items():
        deps, unresolved = build["dependencies"], build["unresolved_lines"]
        _require(build.keys() == {"dependencies", "unresolved_lines", "cplex_or_ilog"}
                 and type(deps) is type(unresolved) is list and len(deps) + len(unresolved) <= 256
                 and all(type(n) is int and 1 <= n <= files[path]["line_count"] for n in unresolved)
                 and unresolved == sorted(set(unresolved))
                 and build["cplex_or_ilog"] is any(dep["cplex_or_ilog"] for dep in deps))
        for dep in deps:
            start, end = dep["line_start"], dep["line_end"]
            _require(type(start) is type(end) is int and 1 <= start <= end <= files[path]["line_count"])
            expected = _dependency(dep["kind"], dep["name"], dep["configuration"], start, end)
            _require(canonical_json(dep) == canonical_json(expected))
    expected = _rights_report(root, distribution, gradle, provenance)
    _require(canonical_json(rights) == canonical_json(expected))


_COMPLETE = "AUDIT_COMPLETE_OPEN_LEGAL_AND_NUMERICAL_REVIEW"
_STOP = "STOP_SOURCE_OR_POPULATION_BLOCKER"
_INCONCLUSIVE = "INCONCLUSIVE_FETCH_OR_TIMEOUT"
_FAILURES = ("PIN_MISMATCH", "ANALYSIS_ERROR", "FETCH_ERROR", "TIMEOUT")
_EVIDENCE = ("files", "fcc_tables", "station_info", "exclusions", "projections",
             "population", "java_trace", "rights")


def _keys(record, names):
    _require(type(record) is dict and set(record) == set(names))


def _counts(record, names, extra=()):
    _keys(record, (*names, *extra))
    _require(all(type(record[key]) is int and record[key] >= 0 for key in names))


def _verify_files(files):
    _keys(files, PINNED_INPUTS)
    for path, item in files.items():
        _counts(item, ("file_bytes", "crlf", "lf", "cr", "line_count"),
                ("sha256", "git_blob_sha1", "bom", "final_newline"))
        _hashes(item)
        _verify_pin(path, item)
        _require(type(item["bom"]) is bool and type(item["final_newline"]) is bool)
        breaks = item["crlf"] + item["lf"] + item["cr"]
        content_size = item["file_bytes"] - 3 * item["bom"]
        _require(breaks + item["crlf"] <= content_size)
        _require(not item["final_newline"] or breaks > 0)
        _require(item["line_count"] == breaks + int(content_size > 0 and not item["final_newline"]))


def _verify_tables(tables):
    _counts(tables, (*_v22._TABLE_COUNTS, "forward_only", "reverse_only", "bidirectional"),
            ("domain_has_prefix_column", "domain_format", "interference_format"))
    _require(type(tables["domain_has_prefix_column"]) is bool)
    _require(all(tables[key] in ("headered", "headerless")
                 for key in ("domain_format", "interference_format")))
    rows = tables["interference_row_count"]
    pairs = tables["interference_constraint_pairs_count"]
    one = tables["forward_only"] + tables["reverse_only"]
    two = tables["bidirectional"]
    _require(one == tables["asymmetric_pair_count"]
             and one + two == tables["unique_undirected_pairs"]
             and one + 2 * two + tables["self_interference_count"] <= pairs
             and tables["zero_neighbor_interference_rows"] <= rows
             and tables["empty_domain_stations"] <= tables["station_count"]
             and tables["unknown_station_references"] + tables["out_of_domain_channel_references"]
             <= rows + pairs)


def _verify_population(pop, info):
    _counts(pop, ("eligible_count", "eligible_valid_positive_integer_count", "eligible_invalid_count",
                  "excluded_count", "excluded_missing_or_invalid_count", "excluded_blank_count",
                  "excluded_missing_count", "excluded_zero_count", "excluded_negative_count",
                  "excluded_non_positive_count"), ("min", "median", "max", "sum", "verdict"))
    n, invalid = pop["eligible_count"], pop["eligible_invalid_count"]
    _require(pop["eligible_valid_positive_integer_count"] + invalid == n
             and n + pop["excluded_count"] == info["unique_facids"]
             and pop["excluded_blank_count"] <= pop["excluded_missing_count"]
             and pop["excluded_non_positive_count"] == pop["excluded_negative_count"] + pop["excluded_zero_count"]
             and pop["excluded_non_positive_count"] + pop["excluded_missing_count"]
             <= pop["excluded_missing_or_invalid_count"] <= pop["excluded_count"])
    passed = _population_passes(info, n, invalid)
    _require(pop["verdict"] == (_POP_OK if passed else _POP_STOP))
    low, mid, high, total = (pop[k] for k in ("min", "median", "max", "sum"))
    if passed and n:
        _require(all(type(v) is int for v in (low, high, total)))
        _require(type(mid) is int or (n % 2 == 0 and type(mid) is float and (2 * mid).is_integer()))
        _require(0 < low <= mid <= high <= _MAX_POPULATION and low * n <= total <= high * n)
        if n % 2 and n > 1:
            half = n // 2
            _require(half * (low + mid) + high <= total <= half * (high + mid) + low)
    else:
        _require(low is mid is high is total is None)


def _verify_data(evidence):
    tables, info = evidence["fcc_tables"], evidence["station_info"]
    _verify_tables(tables)
    _counts(info, ("unique_facids", "joined_stations", "station_info_missing_from_domain",
                   "domain_missing_from_station_info", "column_count"),
            ("header_order", "permitted_column_ordinals", "commercial_columns",
             "full_id_set_sha256", "domain_id_set_sha256", "eligible_id_set_sha256",
             "eligible_commercial_blank_counts"))
    joined = info["joined_stations"]
    _require(joined + info["station_info_missing_from_domain"] == info["unique_facids"]
             and joined + info["domain_missing_from_station_info"] == tables["station_count"])
    for key in ("full_id_set_sha256", "eligible_id_set_sha256", "domain_id_set_sha256"):
        _require(re.fullmatch("[a-f0-9]{64}", info[key]))
    _require((info["full_id_set_sha256"] == info["domain_id_set_sha256"])
             == (joined == info["unique_facids"] == tables["station_count"]))
    header = info["header_order"]
    _require(type(header) is list and 0 < len(header) == info["column_count"] <= 100
             and len(set(header)) == len(header) and _REQUIRED <= set(header))
    _require(all(name in _PERMITTED or name == f"sealed_column_{i:02d}"
                 for i, name in enumerate(header, 1)))
    columns = {name: i for i, name in enumerate(header, 1) if name in _PERMITTED}
    _require(canonical_json(info["permitted_column_ordinals"]) == canonical_json(columns))
    _require(info["commercial_columns"] == [name for name in columns if name in _COMMERCIAL])
    pop = evidence["population"]
    _verify_population(pop, info)
    n = pop["eligible_count"]
    blanks = info["eligible_commercial_blank_counts"]
    _counts(blanks, info["commercial_columns"])
    _require(all(count <= n for count in blanks.values()))
    groups = evidence["exclusions"]
    _keys(groups, ("disjoint", "overlapping"))
    for group in groups.values():
        _keys(group, _REASONS)
        for item in group.values():
            _counts(item, ("count",), ("id_set_sha256",))
            _require(re.fullmatch("[a-f0-9]{64}", item["id_set_sha256"]))
            _require((item["count"] == 0) == (item["id_set_sha256"] == _id_digest([])))
    _require(sum(item["count"] for item in groups["disjoint"].values()) == joined - n)
    for name in _REASONS:
        first, all_matches = (groups[kind][name] for kind in ("disjoint", "overlapping"))
        _require(first["count"] <= all_matches["count"] <= joined - n
                 and (first["count"] == all_matches["count"])
                 == (first["id_set_sha256"] == all_matches["id_set_sha256"]))
    projections = evidence["projections"]
    _keys(projections, columns)
    parent = evidence["files"][STATION_PATH]
    for name, ordinal in columns.items():
        item = projections[name]
        binding = _column_binding(name, ordinal, parent)
        _keys(item, (*binding, "full", "eligible"))
        _require(canonical_json({k: item[k] for k in binding}) == canonical_json(binding))
        for subset, size in (("full", info["unique_facids"]), ("eligible", n)):
            projection = item[subset]
            _counts(projection, ("file_bytes", "row_count"), ("sha256", "git_blob_sha1"))
            _hashes(projection)
            _require(projection["row_count"] == size and projection["file_bytes"] >= 7 * size + len(name))
        _require(item["eligible"]["file_bytes"] <= item["full"]["file_bytes"])


def _blockers(evidence):
    reasons = _source_blockers(evidence["java_trace"])
    tables = evidence["fcc_tables"]
    if any(tables[key] != count for key, count in TARGETS.items() if key != "eligible_count"):
        reasons.append("TABLE_TARGET_MISMATCH")
    if any(tables[key] for key in _v21._FCC_ERRORS if key != "asymmetric_pair_count"):
        reasons.append("TABLE_INTEGRITY")
    if evidence["population"]["verdict"] != _POP_OK:
        reasons.append(_POP_STOP)
    active = evidence["java_trace"][JAVA_ROOT + "simulator/valuations/PopValueModel2.java"]["summary"]
    info = evidence["station_info"]
    csv_reads = evidence["java_trace"][JAVA_ROOT + "simulator/station/CSVStationDB.java"]["summary"]
    status_reads = set(csv_reads["csv_columns"]) & _COMMERCIAL
    if active["commercial_status_branch"] and (
            len(status_reads) != 1 or status_reads != set(info["commercial_columns"])
            or any(info["eligible_commercial_blank_counts"].values())):
        reasons.append("COMMERCIAL_METADATA_UNRESOLVED")
    rights = evidence["rights"]
    if (rights["data_redistribution_rights"] == "STOP" or rights["root_license"]["restrictive"]
            or rights["distribution_license"]["restrictive"]):
        reasons.append("EXPLICIT_RIGHTS_RESTRICTION")
    return reasons


def _receipt(evidence=None, failure=None):
    if failure is None:
        blockers = _blockers(evidence)
        disposition = _STOP if blockers else _COMPLETE
    else:
        blockers = [failure]
        disposition = _INCONCLUSIVE if failure in ("FETCH_ERROR", "TIMEOUT") else _STOP
    body = dict(
        schema_version="hegel_dual.b_v23.bd_preimpl_static_audit.v1",
        turn15_ruling_sha256="75332ee70338c126749ead6565e5e69e1de7f553aa4e1446d2683eafab241fe3",
        amendment_sha256="944d583cdc3988a607643577169190812cb158e804474ebb6cf9602117cb1a85",
        upstream="newmanne/SATFC", upstream_commit=SATFC_PINNED_COMMIT, access_basis=_ACCESS,
        parser_sha256=_PARSERS, csv_policy=_CSV_POLICY, acceptance_targets=dict(TARGETS),
        allowlist_sha256=_sha(canonical_json({p: dict(pin) for p, pin in PINNED_INPUTS.items()})),
        prior_sha256_pins=sorted(p for p, pin in PINNED_INPUTS.items() if pin["sha256"] is not None),
        prohibited_actions_confirmed_zero=dict.fromkeys(_PROHIBITED, 0),
        failure_reason=failure, blockers=blockers, overall_disposition=disposition,
        independent_review="REQUIRED", implementation="HOLD", simulator_execution="HOLD",
        real_request_generation="HOLD", numerical_contract="OPEN_REQUIRES_INDEPENDENT_REVIEW",
        static_trace="LEXICAL_EVIDENCE_ONLY_NO_RUNTIME_OR_CALL_GRAPH_PROOF",
        numerical_review_required=[
            "distribution_parameterization_and_library_defaults", "draw_order_noise_tails_and_correlation",
            "currency_units_year_scaling_and_rounding", "commercial_mapping_and_vintage",
            "participation_volume_weights_and_opening_prices", "stream_and_artifact_isolation",
        ],
        runtime_isolation="UNVERIFIED", regional_selection="OUT_OF_SCOPE",
        **(evidence or {}),
    )
    return dict(body, body_sha256=_sha(canonical_json(body)))


def verify_export_sanitization(receipt: dict) -> None:
    """Validate the closed export grammar. Attestation also requires the detached signature."""
    try:
        _require(type(receipt) is dict)
        payload = canonical_json(receipt)
        _require(json.loads(payload) == receipt)
        failure = receipt["failure_reason"]
        evidence = None
        if failure is None:
            evidence = {name: receipt[name] for name in _EVIDENCE}
            files = evidence["files"]
            _verify_files(files)
            _verify_data(evidence)
            _verify_java(evidence["java_trace"], files)
            _verify_rights(evidence["rights"], files)
        else:
            _require(failure in _FAILURES)
        _require(payload == canonical_json(_receipt(evidence, failure)))
    except (ValueError, TypeError, LookupError, AttributeError, RecursionError, OverflowError):
        raise ValueError("unsafe or inconsistent B2 receipt") from None


def evaluate_b2_preimpl_audit(sources: Mapping[str, bytes]) -> dict:
    """Authenticate the complete closed mapping before any field or source analysis."""
    _verify_parsers()
    if not isinstance(sources, Mapping) or set(sources) != set(PINNED_INPUTS):
        raise _PinMismatch("expected exactly the pinned SATFC paths")
    # Snapshot each immutable byte string once, including for lazy mappings.
    inputs = {path: sources[path] for path in PINNED_INPUTS}
    files = {path: _authenticate(path, raw) for path, raw in inputs.items()}
    evidence = dict(files=files, **_data_audit(inputs, files),
                    java_trace=_java_trace(inputs), rights=_rights_audit(inputs))
    receipt = _receipt(evidence)
    verify_export_sanitization(receipt)
    # Return a fresh JSON value so a caller cannot mutate policy constants.
    return json.loads(canonical_json(receipt))


def fetch_pinned_sources(deadline) -> dict[str, bytes]:
    """CLI only. Each exact path gets at most one bounded, redirect-free GET."""
    _verify_parsers()
    opener = build_opener(_NoRedirect())
    sources = {}
    for path, pin in PINNED_INPUTS.items():
        url = RAW_BASE + path
        request = Request(url, headers={"Accept-Encoding": "identity"})
        try:
            with opener.open(request, timeout=_v22._remaining(deadline)) as response:
                headers = response.headers
                length = headers.get("Content-Length")
                if (response.status != 200 or response.geturl() != url
                        or headers.get("Content-Encoding", "identity").lower() != "identity"
                        or headers.get("Content-Range") is not None
                        or (length is not None and str(length) != str(pin["file_bytes"]))):
                    raise OSError("unexpected raw blob response")
                raw = response.read(pin["file_bytes"] + 1)
        except HTTPError as error:
            error.close()
            raise
        _v22._remaining(deadline)
        _authenticate(path, raw)
        sources[path] = raw
    return sources


def _run(seconds):
    deadline = time.monotonic() + seconds
    try:
        with _v22._wall_alarm(deadline):
            sources = fetch_pinned_sources(deadline)
            _v22._remaining(deadline)
            result = evaluate_b2_preimpl_audit(sources)
            _v22._remaining(deadline)
            return result
    except (_v22._DeadlineExpired, TimeoutError):
        return _receipt(failure="TIMEOUT")
    except _PinMismatch:
        return _receipt(failure="PIN_MISMATCH")
    except (HTTPException, OSError):
        return _receipt(failure="FETCH_ERROR")
    except ValueError:
        return _receipt(failure="ANALYSIS_ERROR")


@contextmanager
def _directory(path):
    # Keep a handle to the checked directory across acquisition. Do not
    # resolve names again through mutable symlinks when creating the outputs.
    absolute = path.absolute()
    if (not absolute.name or ".." in absolute.parts or
            {"stage0_k0", "stage0_k0_v2", "raw_cache"}.intersection(absolute.parts)):
        raise ValueError("refusing custody or ambiguous paths")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(absolute.anchor, flags)
    try:
        for part in absolute.parts[1:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read_signing_key(path):
    if path.suffix.lower() in (".csv", ".json", ".jsonl", ".zip"):
        raise ValueError("expected a raw signing key")
    with _directory(path) as parent:
        info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != 32:
            raise ValueError("expected a single regular 32-byte key")
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb", buffering=0) as stream:
            current = os.fstat(fd)
            _require(os.path.samestat(info, current) and current.st_nlink == 1 and current.st_size == 32)
            key = stream.read(33)
            _require(len(key) == 32)
            return key


def _output_handles(stack, paths):
    handles = []
    seen = set()
    for path in paths:
        parent = stack.enter_context(_directory(path))
        info = os.fstat(parent)
        identity = (info.st_dev, info.st_ino, path.name)
        if identity in seen:
            raise ValueError("outputs must be distinct")
        seen.add(identity)
        try:
            os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            handles.append((parent, path.name))
        else:
            raise ValueError("output already exists")
    return handles


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signature-output", type=Path, help="defaults to standard output")
    parser.add_argument("--signing-key", type=Path, help="raw 32-byte Ed25519 key, otherwise one-shot")
    parser.add_argument("--timeout-seconds", type=float, default=MAX_WALL_SECONDS)
    args = parser.parse_args(argv)
    if not 0 < args.timeout_seconds <= MAX_WALL_SECONDS:
        parser.error("timeout must be positive and at most 180 seconds")

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    with ExitStack() as stack:
        paths = [args.output] + ([args.signature_output] if args.signature_output else [])
        try:
            handles = _output_handles(stack, paths)
            key = (Ed25519PrivateKey.from_private_bytes(_read_signing_key(args.signing_key))
                   if args.signing_key else Ed25519PrivateKey.generate())
        except (OSError, ValueError):
            parser.error("use distinct new outputs and a regular raw key outside custody, without links")
        public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        receipt = _run(args.timeout_seconds)
        verify_export_sanitization(receipt)
        payload = canonical_json(receipt)
        signature = canonical_json(dict(
            algorithm="Ed25519", public_key_hex=public.hex(), signature_hex=key.sign(payload).hex(),
            receipt_sha256=_sha(payload), one_shot_key=args.signing_key is None,
        ))
        streams = []
        for parent, name in handles:
            fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600, dir_fd=parent)
            streams.append(stack.enter_context(os.fdopen(fd, "wb")))
        streams[0].write(payload)
        if args.signature_output:
            streams[1].write(signature)
        else:
            print(signature.decode("ascii"))
    return int(receipt["overall_disposition"] != _COMPLETE)


if __name__ == "__main__":
    raise SystemExit(main())
