"""Offline Turn 15 audit controls. Every upstream byte used here is invented."""

import csv
import io
import json
import signal
import socket
import time
import urllib.request
from copy import deepcopy
from hashlib import sha1, sha256
from types import SimpleNamespace

import pytest

from hegel_dual.stage0 import arena_b_v23_bd_preimpl_audit as audit
from hegel_dual.stage0 import arena_b_v22_fcc_topology_probe as topology


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Network access is forbidden during the B2 audit tests")

    for target, name in (
        (socket, "getaddrinfo"), (socket, "create_connection"),
        (socket.socket, "connect"), (socket.socket, "connect_ex"),
        (urllib.request, "build_opener"), (urllib.request, "urlopen"),
        (audit, "build_opener"), (topology, "build_opener"),
    ):
        monkeypatch.setattr(target, name, deny)


ROOT = "simulator/src/main/java/ca/ubc/cs/beta/fcc/"
SIM = ROOT + "simulator/"
DATA = "simulator/src/dist/simulator_data/"
STATIONS = DATA + "station_info.csv"
DOMAIN = DATA + "interference_data/nov2015/Domain.csv"
RULES = DATA + "interference_data/nov2015/Interference_Paired.csv"
LICENSE = "satfc/src/dist/license.txt"
REPLICATION = "simulator/src/dist/replication/README.md"
MODEL = SIM + "valuations/PopValueModel2.java"
OLD_MODEL = SIM + "valuations/PopValueModel.java"
DATABASE = SIM + "station/CSVStationDB.java"
PARAMS = SIM + "parameters/SimulatorParameters.java"
UTILS = SIM + "utils/SimulatorUtils.java"
AUCTION = SIM + "MultiBandAuctioneer.java"
VCG = ROOT + "vcg/VCGMip.java"
TREE = {
    "LICENSE": (739, "17bc72a8cca55862496dc5b04fe8607e8503cf69"),
    "README.md": (4017, "4ea627743e61db80041a656a9414ddd75a501ff8"),
    "build.gradle": (3319, "360008cfc83ba4eccaffca757bf4fc0e6a0c4c20"),
    "simulator/build.gradle": (2975, "ea92246ce947767f543b5e5368430d099ed89645"),
    "simulator/README.md": (11755, "f708504561616243d361c141795907fc09fc23cf"),
    REPLICATION: (5025, "80f23a5b2efbae6abc224ac77214b5267f1a777e"),
    LICENSE: (35147, "94a9ed024d3859793618152ea559a168bbcbb5e2"),
    PARAMS: (35406, "b5d34ee3613dc649f54514dac728729cc5480347"),
    SIM + "parameters/MultiBandSimulatorParameters.java": (2469, "b586cd74f3ad9e2aa4ac48921426483b20e8a9ab"),
    DATABASE: (3883, "3507b7789833969ad35bd4b908779bafd998be00"),
    SIM + "station/StationInfo.java": (5715, "01a998ca8b440e220d1f13b9fdafdd9b87ae28c8"),
    SIM + "station/IStationInfo.java": (2247, "37a2b9fcb8099be2f44998fe19a63c40d0c165c9"),
    SIM + "station/IStationDB.java": (619, "f1e13e2c00cc8b06012174499d554092b55cccf3"),
    SIM + "station/Nationality.java": (136, "86a47d60995755d1ec0abd0ade4ba38b3b22a549"),
    MODEL: (2848, "ea9445fc4beafef3a280f3cec7642a587da67103"),
    OLD_MODEL: (2626, "2cc6c4f1626327634bb08ba7c7fa30d2f1a49822"),
    UTILS: (24351, "0f292329905c1ae7f3d8afc3213b484f070d2bd9"),
    AUCTION: (37808, "a72bb020feba83ec2a377b71df9ab09d9b17eb55"),
    VCG: (24225, "a7ee528ef04a4c29aa84c30cf45c88cb5851c0d6"),
    STATIONS: (234166, "941cb67b12ea5a5b9758e6d3da6676fa1721a018"),
    DOMAIN: (326806, "ef8deaeaa397218568004647595028e0e5727be7"),
    RULES: (36700958, "3667ba2ef2d2167104d9ec4be79a5001a24ff1e1"),
}


def _json(item):
    return json.dumps(item, ensure_ascii=False, separators=(",", ":"), sort_keys=True,
                      allow_nan=False).encode()


def _digest(raw):
    return dict(file_bytes=len(raw), sha256=sha256(raw).hexdigest(),
                git_blob_sha1=sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest())


def _java():
    return {
        MODEL: b"""public class PopValueModel2 {
    public PopValueModel2(Random random) {
        this.random = random;
    }
    public double getValue(IStationInfo station) {
        if (station.isCommercial()) {
            double draw = new LogNormalDistribution(
                0.75, 1.25).sample();
            return station.getPopulation() * Math.max(0.12, draw) * 1_000;
        }
        return random.nextDouble() * station.getPopulation();
    }
}
""",
        OLD_MODEL: b"""class PopValueModel {
    PopValueModel() {
        File file = new File("popValues.csv");
    }
}
""",
        DATABASE: b"""class CSVStationDB {
    void read(CSVRecord record) {
        int id = Integer.parseInt(record.get("FacID"));
        long population = Long.parseLong(record.get("Population"));
        String commercial = record.get("Commercial");
    }
}
""",
        SIM + "station/IStationInfo.java": b"interface IStationInfo { long getPopulation(); }\n",
        SIM + "station/StationInfo.java": (
            b"class StationInfo { public long getPopulation() { return population; } }\n"),
        SIM + "station/IStationDB.java": b"interface IStationDB { void removeStation(int id); }\n",
        SIM + "station/Nationality.java": b"enum Nationality { US, CA }\n",
        PARAMS: b"""class SimulatorParameters {
    @Parameter(names = "-POP-VALUES")
    boolean popValues = false;
    @Parameter(names = "-VALUE-FILE")
    String valueFile = System.getenv("SATFC_VALUE_FILE");
    void initialize() {
        if (popValues) {
            model = new PopValueModel2(random);
        }
        loadHistoricalData();
    }
}
""",
        SIM + "parameters/MultiBandSimulatorParameters.java": (
            b"class MultiBandSimulatorParameters extends SimulatorParameters {}\n"),
        UTILS: b"""class SimulatorUtils {
    void values() {
        if (params.getValueFile() != null) {
            loadValues(params.getValueFile());
        } else if (params.isPopValues()) {
            model = new PopValueModel2(random);
        }
        if (!station.hasValues()) {
            stationDB.removeStation(station);
        }
    }
}
""",
        AUCTION: b"""class MultiBandAuctioneer {
    void start() {
        performInitialClearing(stations);
        double openingPrice = station.getVolume() * bandWeight;
    }
}
""",
        VCG: b"""import ilog.cplex.IloCplex;
class VCGMip {
    void solve() {
        IloCplex solver = new IloCplex();
    }
}
""",
    }


def _notices():
    return {
        "LICENSE": (b"MIT License\nPermission is hereby granted, free of charge, to any person obtaining "
                    b"a copy of this software and associated documentation files (the Software), to "
                    b"deal in the Software without restriction.\n"),
        LICENSE: b"GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
        "README.md": b"Data provided by the FCC.\n",
        "simulator/README.md": b"# Usage\n",
        REPLICATION: b"# Replication\n",
        "build.gradle": b"dependencies {\n    compile 'org.demo:lib:1.0'\n}\n",
        "simulator/build.gradle": b"dependencies {\n    implementation files('libs/cplex.jar')\n}\n",
    }


HEADER = ("FacID", "Call", "Country", "City", "DMA", "Lat", "Eligible", "Lon", "Population",
          "Channel", "Commercial", "unknown_private_header")
ROWS = (
    (10, "hidden-call", "US", 'King’s Bay, "East"', "Alpha, XY", "hidden-lat", "yes",
     "hidden-lon", "43", 7, "Y", "opaque"),
    (2, "s", "US", "City", "Area", "s", "1", "s", "12", 14, "N", "s"),
    (4, "s", "US", "City", "Honolulu, HI", "s", "0", "s", "", 14, "N", "s"),
    (3, "s", "US", "City", "Area", "s", "0", "s", "0", 14, "N", "s"),
    (5, "s", "CA", "", "", "s", "0", "s", "-5", 52, "N", "s"),
    (6, "s", "US", "City", "Area", "s", "1", "s", "NaN", 14, "N", "s"),
    (7, "s", "US", "City", "Area", "s", "1", "s", "39", 14, "N", "s"),
)
# 2 and 10 interfere in both directions. The 2--7 and 7--10 bans are one-sided.
INVENTED_COUNTS = dict(station_count=7, domain_entry_count=10, unique_undirected_pairs=3,
                       out_of_domain_channel_references=1, eligible_count=3)


def _csv(rows):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\r\n").writerows(rows)
    return buffer.getvalue().encode()


def _synthetic():
    return {
        **_java(), **_notices(),
        STATIONS: _csv((HEADER, *ROWS)),
        DOMAIN: b"2,14,15\n3,14\n4,37\n5,13\n6,37\n7,15,51\n10,14,51\n",
        RULES: (b"CO,14,14,2,10\nCO,14,14,10,2\nCO,14,14,2,10\n"
                b"CO,15,15,2,7\nCO,51,51,10,7\nCO,14,14,2,7\n"),
    }


def _pin(monkeypatch, sources):
    monkeypatch.setattr(audit, "PINNED_INPUTS", {p: _digest(raw) for p, raw in sources.items()})


@pytest.fixture
def invented(monkeypatch):
    sources = _synthetic()
    _pin(monkeypatch, sources)
    monkeypatch.setattr(audit, "TARGETS", INVENTED_COUNTS)
    return sources


def _evaluate(monkeypatch, sources):
    _pin(monkeypatch, sources)
    return audit.evaluate_b2_preimpl_audit(sources)


def test_pinned_tree_contract():
    assert audit.SATFC_PINNED_COMMIT == "13d57ca964a0f255550d654e5c567a5953e4791c"
    assert len(audit.PINNED_INPUTS) == 22
    assert {path: (pin["file_bytes"], pin["git_blob_sha1"])
            for path, pin in audit.PINNED_INPUTS.items()} == TREE
    for pin in topology.PINNED_INPUTS.values():
        assert audit.PINNED_INPUTS[pin["path"]]["sha256"] == pin["file_sha256"]
    assert audit.PINNED_INPUTS[LICENSE]["sha256"] == (
        "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903")
    assert audit.TARGETS == dict(station_count=2990, eligible_count=1407, domain_entry_count=101868,
                                 unique_undirected_pairs=2575466, out_of_domain_channel_references=200827)
    with pytest.raises(ValueError):
        audit.evaluate_b2_preimpl_audit(_synthetic())


@pytest.mark.parametrize("fault", ["missing", "extra", "alias", "mutated", "wrong_size",
                                   "wrong_blob", "wrong_sha256", "wrong_type"])
def test_fail_before_extracting_unverified_sources(invented, fault):
    if fault == "missing":
        invented.pop(VCG)
    elif fault == "extra":
        invented[DATA + "popValues.csv"] = b"must never be read"
    elif fault == "alias":
        invented["./" + STATIONS] = invented.pop(STATIONS)
    elif fault == "mutated":
        invented[MODEL] = b"X" + invented[MODEL][1:]
    elif fault == "wrong_size":
        audit.PINNED_INPUTS[DOMAIN]["file_bytes"] += 1
    elif fault == "wrong_blob":
        audit.PINNED_INPUTS[MODEL]["git_blob_sha1"] = sha1(invented[MODEL]).hexdigest()
    elif fault == "wrong_sha256":
        audit.PINNED_INPUTS[RULES]["sha256"] = "0" * 64
    else:
        invented[PARAMS] = bytearray(invented[PARAMS])
    with pytest.raises(ValueError):
        audit.evaluate_b2_preimpl_audit(invented)


@pytest.mark.parametrize("path", [STATIONS, DOMAIN, RULES, LICENSE])
def test_mandatory_sha256_cannot_be_downgraded_to_an_observation(invented, path):
    audit.PINNED_INPUTS[path]["sha256"] = None
    with pytest.raises(ValueError):
        audit.evaluate_b2_preimpl_audit(invented)


def test_parser_drift_fails_before_acquisition(monkeypatch):
    monkeypatch.setitem(audit._PARSERS, "topology", "0" * 64)
    with pytest.raises(ValueError):
        audit.fetch_pinned_sources(time.monotonic() + 10)


def _projection(rows, column):
    index = HEADER.index(column)
    records = [["FacID", column], *[[r[0], str(r[index])] for r in sorted(rows)]]
    return _digest(b"".join(_json(record) + b"\n" for record in records))


def test_raw_projections_header_order_ids_and_byte_diagnostics(invented, monkeypatch):
    invented[STATIONS] = b"\xef\xbb\xbf" + invented[STATIONS]
    receipt = _evaluate(monkeypatch, invented)
    assert receipt == audit.evaluate_b2_preimpl_audit(dict(reversed(invented.items())))
    assert receipt["files"].keys() == TREE.keys()
    for path, raw in invented.items():
        assert _digest(raw).items() <= receipt["files"][path].items()
    parent = receipt["files"][STATIONS]
    assert parent["bom"] is True and parent["crlf"] == 8 and parent["cr"] == parent["lf"] == 0
    assert parent["final_newline"] is True
    info = receipt["station_info"]
    columns = {"FacID": 1, "Country": 3, "City": 4, "DMA": 5, "Eligible": 7, "Population": 9,
               "Channel": 10, "Commercial": 11}
    assert info["permitted_column_ordinals"] == columns
    assert info["header_order"] == [
        name if name in columns else f"sealed_column_{i:02d}" for i, name in enumerate(HEADER, 1)]
    assert info["column_count"] == len(HEADER)
    assert info["commercial_columns"] == ["Commercial"]
    assert info["full_id_set_sha256"] == sha256(b"[2,3,4,5,6,7,10]").hexdigest()
    assert info["eligible_id_set_sha256"] == sha256(b"[2,7,10]").hexdigest()
    assert set(receipt["projections"]) == set(columns)
    for name, projection in receipt["projections"].items():
        assert projection["parent_path"] == STATIONS and projection["ordinal"] == columns[name]
        assert projection["parent_sha256"] == parent["sha256"]
        assert projection["parent_git_blob_sha1"] == parent["git_blob_sha1"]
        for kind, rows in (("full", ROWS), ("eligible", [ROWS[0], ROWS[1], ROWS[-1]])):
            assert projection[kind]["row_count"] == len(rows)
            assert _projection(rows, name).items() <= projection[kind].items()
    for token in (b"hidden-", b"opaque", b"unknown_private_header", b'"Call"', b'"Lat"', b'"Lon"',
                  b"Alpha, XY", "King’s Bay".encode()):
        assert token not in _json(receipt)


def test_sealed_payloads_are_not_decoded_or_projected(invented, monkeypatch):
    expected = audit.evaluate_b2_preimpl_audit(invented)
    raw = invented[STATIONS]
    for token in (b"hidden-call", b"hidden-lat", b"hidden-lon", b"opaque"):
        raw = raw.replace(token, b'"\xff,\n""SATFC_VALUE_FILE popValues.csv"""')
    invented[STATIONS] = raw
    actual = _evaluate(monkeypatch, invented)
    for field in ("station_info", "population", "exclusions", "fcc_tables"):
        assert actual[field] == expected[field]
    for column, binding in expected["projections"].items():
        assert actual["projections"][column] == dict(
            binding, parent_sha256=actual["files"][STATIONS]["sha256"],
            parent_git_blob_sha1=actual["files"][STATIONS]["git_blob_sha1"])
    assert actual["files"][STATIONS] != expected["files"][STATIONS]


def test_station_row_permutation_changes_only_parent_bindings(invented, monkeypatch):
    before = audit.evaluate_b2_preimpl_audit(invented)
    invented[STATIONS] = _csv([HEADER, *reversed(ROWS)])
    after = _evaluate(monkeypatch, invented)
    for key in ("station_info", "exclusions", "population"):
        assert before[key] == after[key]
    for column, item in after["projections"].items():
        prior = before["projections"][column]
        assert item["parent_sha256"] != prior["parent_sha256"]
        assert item["full"] == prior["full"] and item["eligible"] == prior["eligible"]


@pytest.mark.parametrize("replacement", [b"Status", b"Unused"])
def test_commercial_branch_needs_the_actual_column_read_by_the_database(invented, monkeypatch, replacement):
    invented[STATIONS] = invented[STATIONS].replace(b"Commercial", replacement)
    result = _evaluate(monkeypatch, invented)
    assert result["overall_disposition"] == STOP
    assert "COMMERCIAL_METADATA_UNRESOLVED" in result["blockers"]


@pytest.mark.parametrize("header", ["NonCommercial", "NCE", "Status", "CommercialNotes"])
def test_only_exact_status_headers_are_projected(invented, monkeypatch, header):
    invented[STATIONS] = invented[STATIONS].replace(b"Commercial", header.encode())
    result = _evaluate(monkeypatch, invented)
    permitted = header != "CommercialNotes"
    assert result["station_info"]["commercial_columns"] == ([header] if permitted else [])
    assert (header in result["projections"]) is permitted
    if not permitted:
        assert b"CommercialNotes" not in _json(result)
        assert result["overall_disposition"] == "STOP_SOURCE_OR_POPULATION_BLOCKER"
        assert "COMMERCIAL_METADATA_UNRESOLVED" in result["blockers"]


@pytest.mark.parametrize("old,new", [
    (b"FacID", b"Wrong"), (b"Population", b"Email"), (b"unknown_private_header", b"FacID"),
    (b"opaque", b"two,fields"), (b"hidden-call", b'"unterminated'), (b"Alpha", b"\xff"),
    (b"\n10,", b"\n2,"), (b"\n10,", b"\n0,"),
])
def test_malformed_station_records_fail_closed(invented, monkeypatch, old, new):
    invented[STATIONS] = invented[STATIONS].replace(old, new, 1)
    with pytest.raises(ValueError):
        _evaluate(monkeypatch, invented)


STOP = "STOP_SOURCE_OR_POPULATION_BLOCKER"
INVALID = "STOP_POPULATION_INCOMPLETE_OR_INVALID"
COMPLETE = "AUDIT_COMPLETE_OPEN_LEGAL_AND_NUMERICAL_REVIEW"


def test_ordered_disjoint_exclusions_intersections_and_orientations(invented):
    receipt = audit.evaluate_b2_preimpl_audit(invented)
    info, tables = receipt["station_info"], receipt["fcc_tables"]
    assert info["unique_facids"] == info["joined_stations"] == 7
    assert info["station_info_missing_from_domain"] == info["domain_missing_from_station_info"] == 0
    assert tables["station_count"] == 7 and tables["domain_entry_count"] == 10
    assert tables["out_of_domain_channel_references"] == 1
    assert tables["unique_undirected_pairs"] == 3 and tables["asymmetric_pair_count"] == 2
    assert tables["bidirectional"] == tables["forward_only"] == tables["reverse_only"] == 1
    disjoint = dict(non_mainland=[4], ineligible_us=[3], canada=[5], no_uhf=[6])
    overlapping = dict(disjoint, ineligible_us=[3, 4], no_uhf=[4, 5, 6])
    for name, sets in (("disjoint", disjoint), ("overlapping", overlapping)):
        assert receipt["exclusions"][name] == {
            reason: dict(count=len(ids), id_set_sha256=sha256(_json(ids)).hexdigest())
            for reason, ids in sets.items()}
    p = receipt["population"]
    assert p["eligible_count"] == p["eligible_valid_positive_integer_count"] == 3
    assert p["eligible_invalid_count"] == 0
    assert p["excluded_count"] == p["excluded_missing_or_invalid_count"] == 4
    assert p["excluded_blank_count"] == p["excluded_zero_count"] == 1
    assert p["excluded_negative_count"] == 1 and p["excluded_missing_count"] == 2
    assert p["excluded_non_positive_count"] == 2
    assert [p[key] for key in ("min", "median", "max", "sum")] == [12, 39, 43, 94]
    assert p["verdict"] == "PASS_POPULATION_COMPLETE"
    assert receipt["overall_disposition"] == COMPLETE


def _national_fixture():
    sources = _synthetic()
    stations, domains = [HEADER], []
    for sid in range(2990, 0, -1):
        stations.append((sid, "", "US" if sid <= 1407 else "CA", "Test", "Place", "", "1", "",
                         str(sid) if sid <= 1407 else "", 7, "N", ""))
        domains.append((sid, *range(14, 48 + int(sid <= 208))))
    sources[STATIONS], sources[DOMAIN] = _csv(stations), _csv(domains)
    return sources


def test_actual_population_thresholds_with_invented_full_size_inventory(monkeypatch):
    sources = _national_fixture()
    result = _evaluate(monkeypatch, sources)
    p = result["population"]
    assert result["station_info"]["unique_facids"] == 2990
    assert result["fcc_tables"]["domain_entry_count"] == 101868
    assert p["eligible_count"] == p["eligible_valid_positive_integer_count"] == 1407
    assert p["excluded_blank_count"] == p["excluded_count"] == 1583
    assert p["verdict"] == "PASS_POPULATION_COMPLETE"
    assert [p[key] for key in ("min", "median", "max", "sum")] == [1, 704, 1407, 1407 * 704]
    # A successful population check cannot rescue the deliberately undersized interference ledger.
    assert result["overall_disposition"] == STOP


def test_all_national_targets_together_without_changing_acceptance_counts(monkeypatch):
    sources = _national_fixture()
    # Forward arcs shorter than half the circle give distinct undirected bans.
    # Channel 13 lies outside every invented domain, including at the anchor.
    ids = [str(i).encode() for i in range(1, 2991)]
    ring = ids * 2
    degree, remainder = divmod(2_575_466, len(ids))
    assert degree + 1 < len(ids) // 2
    rules = io.BytesIO()
    for i in range(len(ids)):
        end = i + 1 + degree + (i < remainder)
        rules.write(b"CO,14,14," + b",".join(ring[i:end]) + b"\n")
    remaining = 200_827
    for i in range(len(ids)):
        width = min(len(ids), remaining)
        rules.write(b"CO,13,13," + b",".join(ring[i:i + width]) + b"\n")
        remaining -= width
        if not remaining:
            break
    sources[RULES] = rules.getvalue()
    result = _evaluate(monkeypatch, sources)
    tables = result["fcc_tables"]
    assert tables["unique_undirected_pairs"] == tables["asymmetric_pair_count"] == 2_575_466
    assert tables["out_of_domain_channel_references"] == 200_827
    assert result["overall_disposition"] == COMPLETE and not result["blockers"]
    audit.verify_export_sanitization(result)


@pytest.mark.parametrize("token", [
    "", " ", "0", "-1", "00", "001", " 4", "4 ", "+1", "4.0", "3.1", "1,000", "1e3",
    "NaN", "inf", "N/A", "23\n", "\u0664", "2147483648", "9" * 5000,
], ids=lambda token: token if len(token) < 32 else "very-long")
def test_invalid_eligible_population_never_imputed_or_dropped(invented, monkeypatch, token):
    altered = list(ROWS[0])
    altered[HEADER.index("Population")] = token
    invented[STATIONS] = _csv([HEADER, altered, *ROWS[1:]])
    result = _evaluate(monkeypatch, invented)
    p = result["population"]
    assert p["eligible_count"] == 3 and p["eligible_valid_positive_integer_count"] == 2
    assert p["eligible_invalid_count"] == 1 and p["verdict"] == INVALID
    assert result["overall_disposition"] == STOP
    assert all(p.get(key) is None for key in ("min", "median", "max", "sum"))
    assert result["projections"]["Population"]["eligible"]["row_count"] == 3
    audit.verify_export_sanitization(result)


@pytest.mark.parametrize("field", ["station_count", "eligible_count"])
def test_population_acceptance_requires_both_exact_cardinalities(invented, monkeypatch, field):
    monkeypatch.setattr(audit, "TARGETS", dict(INVENTED_COUNTS, **{field: INVENTED_COUNTS[field] + 1}))
    result = audit.evaluate_b2_preimpl_audit(invented)
    assert result["population"]["verdict"] == INVALID
    assert result["overall_disposition"] == STOP


def test_non_bijection_fails_even_when_both_tables_have_equal_counts(invented, monkeypatch):
    invented[DOMAIN] = invented[DOMAIN].replace(b"3,14\n", b"8,14\n")
    receipt = _evaluate(monkeypatch, invented)
    info = receipt["station_info"]
    assert info["station_info_missing_from_domain"] == info["domain_missing_from_station_info"] == 1
    assert receipt["overall_disposition"] == STOP
    assert receipt["population"]["verdict"] == INVALID


@pytest.mark.parametrize("path,extra", [
    (DOMAIN, b"2,14\n"), (RULES, b"CO,14,14,2,99999\n"),
    (RULES, b"CO,14,14,2,2\n"), (RULES, b"ADJ+1,14,14,2,10\n"),
])
def test_table_integrity_errors_survive_matching_target_counts(invented, monkeypatch, path, extra):
    invented[path] += extra
    result = _evaluate(monkeypatch, invented)
    assert result["overall_disposition"] == STOP
    assert "TABLE_INTEGRITY" in result["blockers"]


def test_java_model_literals_line_ranges_and_legacy_source_are_separate():
    sources = _java()
    trace = audit._java_trace(sources)
    assert set(trace) == set(sources)
    for path, source in sources.items():
        assert _digest(source).items() <= trace[path].items()
        for entry in trace[path]["evidence"]:
            assert 1 <= entry["start_line"] <= entry["end_line"] <= len(source.splitlines())
    model = trace[MODEL]
    assert model["summary"]["commercial_status_branch"] is True
    assert model["summary"]["pop_values_csv_referenced"] is False
    assert trace[OLD_MODEL]["summary"]["pop_values_csv_referenced"] is True
    assert {"LogNormalDistribution", "sample", "nextDouble"} <= set(model["summary"]["rng_calls"])
    entries = model["evidence"]
    assert {"type_signature", "constructor_signature", "distribution", "population"} <= {
        kind for item in entries for kind in item["kinds"]}
    assert any(item["start_line"] == 7 and item["end_line"] == 8 and
               item["literals"] == ["0.75", "1.25"] for item in entries)
    assert any(item["start_line"] == 9 and item["literals"] == ["0.12", "1_000"]
               for item in entries)
    assert not audit._source_blockers(trace)


def test_java_station_csv_readers_getters_and_sealed_references():
    sources = _java()
    trace = audit._java_trace(sources)
    db = trace[DATABASE]["summary"]
    assert db["csv_columns"] == ["Commercial", "FacID", "Population"]
    assert db["conversions"] == ["Integer.parseInt", "Long.parseLong"]
    assert db["reads_sealed_columns"] is False
    for name in ("IStationInfo", "StationInfo"):
        assert any("getter_signature" in e["kinds"] and "getPopulation" in e["expression"]
                   for e in trace[SIM + "station/" + name + ".java"]["evidence"])
    for name, kind in (("IStationDB", "station_db_contract"), ("Nationality", "nationality_definition")):
        assert any(kind in e["kinds"] for e in trace[SIM + "station/" + name + ".java"]["evidence"])
    sources[DATABASE] = sources[DATABASE].replace(
        b'String commercial = record.get("Commercial");',
        b'double x = Double.parseDouble(record.get("Lat"));')
    altered = audit._java_trace(sources)[DATABASE]
    assert altered["summary"]["reads_sealed_columns"] is True
    assert "Double.parseDouble" in altered["summary"]["conversions"]
    assert "Lat" not in altered["summary"]["csv_columns"]


def test_java_factory_precedence_startup_removal_and_clearing():
    sources = _java()
    trace = audit._java_trace(sources)
    factory = trace[PARAMS]["summary"]
    assert set(factory["parameter_flags"]) == {"-POP-VALUES", "-VALUE-FILE"}
    assert factory["constructs_pop_value_model2"] and factory["explicit_value_file"]
    assert factory["satfc_value_file"] and factory["historical_loader"]
    assert factory["historical_loader_independent_of_participation"] is True
    utils = trace[UTILS]["summary"]
    assert utils["value_file_precedes_model"] and utils["unvalued_station_removal"]
    assert trace[AUCTION]["summary"]["initial_clearing"] and trace[VCG]["summary"]["cplex_import"]
    assert {"volume", "opening_price", "band_weight"} <= {
        kind for entry in trace[AUCTION]["evidence"] for kind in entry["kinds"]}
    sources[PARAMS] = sources[PARAMS].replace(
        b"loadHistoricalData();", b"if (historicalParticipation) { loadHistoricalData(); }")
    sources[UTILS] = sources[UTILS].replace(b"params.getValueFile() != null", b"params.isPopValues()")
    guarded = audit._java_trace(sources)
    assert guarded[PARAMS]["summary"]["historical_loader"] is True
    assert not guarded[PARAMS]["summary"]["historical_loader_independent_of_participation"]
    assert not guarded[UTILS]["summary"]["value_file_precedes_model"]
    assert audit._source_blockers(guarded)


@pytest.mark.parametrize("path,old,new,blocker", [
    (PARAMS, b"if (popValues)", b"if (!popValues)", "POPULATION_FACTORY"),
    (PARAMS, b"-POP-VALUES", b"-NOISE", "POPULATION_FACTORY"),
    (SIM + "station/IStationInfo.java", b"getPopulation", b"getUnrelated", "STATION_POPULATION_ACCESS"),
    (MODEL, b"this.random = random;", b'new File("popValues.csv");', "BD_EXTERNAL_INPUT"),
    (DATABASE, b'record.get("Commercial")', b'record.get("Call")', "SEALED_READ_DEPENDENCY"),
    (AUCTION, b"performInitialClearing(stations);", b'load("bids.csv");', "CLEARING_EXTERNAL_INPUT"),
    (VCG, b"import ilog.cplex.IloCplex;", b"// import ilog.cplex.IloCplex;", "CPLEX_TRACE"),
])
def test_source_prerequisites_cannot_be_substituted(invented, monkeypatch, path, old, new, blocker):
    invented[path] = invented[path].replace(old, new)
    result = _evaluate(monkeypatch, invented)
    assert result["overall_disposition"] == STOP
    assert blocker in result["blockers"]


def test_early_return_and_removal_warning_are_line_bound(invented, monkeypatch):
    lines = [b""] * 378
    lines[0] = b"class SimulatorUtils { void values() {"
    lines[209] = b"if (params.getValueFile() != null) { return loadValues(); }"
    lines[243] = b"if (params.isPopValues()) { model = new PopValueModel2(random); }"
    lines[248] = b'log.warn("Removing unvalued stations, private log message");'
    lines[369] = b"if (!station.hasValues()) { stationDB.removeStation(station); }"
    lines[377] = b"} }"
    invented[UTILS] = b"\r\n".join(lines)
    result = _evaluate(monkeypatch, invented)
    entry = result["java_trace"][UTILS]
    assert entry["summary"]["value_file_precedes_model"] and entry["summary"]["removal_warning"]
    windows = {(r["start_line"], r["end_line"]): r["observed_kinds"] for r in entry["review_ranges"]}
    assert "explicit_value_file" in windows[210, 254]
    assert "removal_warning" in windows[244, 275]
    assert "unvalued_station_removal" in windows[370, 377]
    assert b"private log message" not in _json(result)


def test_unrelated_literals_comments_and_log_messages_cannot_supply_java_evidence():
    sources = _java()
    clean = audit._java_trace(sources)
    suffix = b"""
// import ilog.cplex.IloCplex; stationDB.removeStation(station);
/* if (station.isCommercial()) { loadHistoricalData(); } */
class Noise {
    String filename = "popValues.csv";
    String note = "SATFC_VALUE_FILE";
    String json = "{\\"Population\\":123456789}";
    void logNoise() { log.warn("unrelated-secret new PopValueModel2(random)"); }
}
"""
    noisy = audit._java_trace({path: source + suffix for path, source in sources.items()})
    for path in sources:
        assert noisy[path]["summary"] == clean[path]["summary"]
        assert noisy[path]["evidence"] == clean[path]["evidence"]
    assert b"unrelated-secret" not in _json(noisy)


def test_irrelevant_string_fields_inside_the_audited_class_cannot_create_findings():
    sources = _java()
    clean = audit._java_trace(sources)
    noise = (b'String filename = "popValues.csv"; String label = "SATFC_VALUE_FILE"; '
             b'String note = "Population"; /* loadHistoricalData(); */ ')
    for path in (MODEL, PARAMS, DATABASE, UTILS):
        sources[path] = sources[path].replace(b"{", b"{" + noise, 1)
    noisy = audit._java_trace(sources)
    for path in (MODEL, PARAMS, DATABASE, UTILS):
        assert noisy[path]["summary"] == clean[path]["summary"]
        assert noisy[path]["evidence"] == clean[path]["evidence"]


def test_independent_license_scopes_jar_dependencies_and_data_restrictions():
    sources = _notices()
    rights = audit._rights_audit(sources)
    assert rights["root_license"]["family"] == "MIT"
    assert rights["distribution_license"]["family"] == "GPL-3.0"
    assert rights["root_license"]["sha256"] == sha256(sources["LICENSE"]).hexdigest()
    assert rights["distribution_license"]["sha256"] == sha256(sources[LICENSE]).hexdigest()
    assert rights["license_scope_ambiguous"] and rights["license_conflict"]
    assert rights["code_license_does_not_confer_data_rights"] is True
    assert rights["data_redistribution_rights"] == "OPEN_REQUIRES_LEGAL_SIGN_OFF"
    build, sim = (rights["gradle"][path] for path in ("build.gradle", "simulator/build.gradle"))
    assert not build["cplex_or_ilog"] and sim["cplex_or_ilog"]
    assert any(d["name"] == "org.demo:lib:1.0" and not d["commercial"] for d in build["dependencies"])
    assert any(d["commercial"] and d["line_start"] == 2 for d in sim["dependencies"])
    assert any(d["kind"] == "FCC" for d in rights["provenance"]["README.md"])
    sources[REPLICATION] = b"Data provided by the FCC. Redistribution is prohibited.\n"
    restricted = audit._rights_audit(sources)
    assert restricted["data_redistribution_rights"] == "STOP"
    assert any(d["kind"] == "redistribution_restricted" for d in restricted["provenance"][REPLICATION])


def test_unrelated_filenames_json_and_comments_do_not_affect_rights():
    sources = _notices()
    sources["build.gradle"] += (
        b"// compile files('cplex.jar')\nString filename = 'ilog.cplex.jar'\n")
    sources[REPLICATION] = (
        b'| file | name |\n|---|---|\n| FCC | cplex.jar |\n'
        b'{"note":"FCC data. Redistribution is prohibited."}\n')
    result = audit._rights_audit(sources)
    assert not result["gradle"]["build.gradle"]["cplex_or_ilog"]
    assert result["provenance"][REPLICATION] == []
    assert result["data_redistribution_rights"] == "OPEN_REQUIRES_LEGAL_SIGN_OFF"


def test_dependency_scope_provenance_subjects_and_rights_conflicts(invented, monkeypatch):
    invented["build.gradle"] = b"""dependencies {
    compile group: 'org.apache.commons', name: 'commons-math3', version: '3.6.1'
    implementation files('libs/ilog.jar')
    runtime fileTree(dir: 'lib', include: ['*.jar'])
}
"""
    invented[REPLICATION] = (
        b"<!--\nRedistribution is prohibited.\n-->\n"
        b"Filename: Third-party FCC claims\n"
        b"Interference data provided by the FCC and Canadian contractors.\n")
    rights = _evaluate(monkeypatch, invented)["rights"]
    build = rights["gradle"]["build.gradle"]
    assert build["cplex_or_ilog"] and build["unresolved_lines"] == [4]
    assert [d["family"] for d in build["dependencies"]] == ["OPEN_SOURCE_CANDIDATE_REVIEW_TERMS", "COMMERCIAL"]
    assert rights["data_redistribution_rights"] == "OPEN_REQUIRES_LEGAL_SIGN_OFF"
    assert all(row["line_start"] == 5 for row in rights["provenance"][REPLICATION])
    assert any({"FCC", "third_party", "interference"} <= set(row["subjects"])
               for row in rights["provenance"][REPLICATION])
    invented[REPLICATION] += b"No redistribution of station data.\n"
    result = _evaluate(monkeypatch, invented)
    assert result["overall_disposition"] == STOP
    assert result["rights"]["clearances"]["station_metadata"]["legal_clearance"] == "STOP"


def test_unresolved_root_license_cannot_borrow_distribution_grant():
    sources = _notices()
    sources["LICENSE"] = b"No statement of terms.\n"
    rights = audit._rights_audit(sources)
    assert rights["root_license"]["family"] == "UNRESOLVED"
    assert rights["distribution_license"]["family"] == "GPL-3.0"
    assert rights["implementation_and_redistribution"] == "HOLD"
    assert set(rights["clearances"]) == {
        "domains", "interference", "station_metadata", "simulator_and_resources",
        "solver_proof_runtime_adapters", "cplex", "derived_artifacts"}
    for clearance in rights["clearances"].values():
        assert set(clearance["per_use"].values()) <= {"OPEN_REQUIRES_LEGAL_SIGN_OFF", "STOP"}


def test_canonical_body_commitment_and_integer_zeros(invented):
    receipt = audit.evaluate_b2_preimpl_audit(invented)
    assert audit.verify_export_sanitization(json.loads(_json(receipt))) is None
    zeros = receipt["prohibited_actions_confirmed_zero"]
    assert {"java_invocations", "gradle_invocations", "simulator_runs", "sealed_column_projections",
            "solver_calls", "profiles_sampled", "real_requests_generated"} <= zeros.keys()
    assert all(type(v) is int and v == 0 for v in zeros.values())
    assert receipt.pop("body_sha256") == sha256(_json(receipt)).hexdigest()
    with pytest.raises(ValueError):
        audit.verify_export_sanitization(dict(receipt, body_sha256="0" * 64))


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(raw_rows=[[2, "secret"]]),
    lambda r: r.update(overall_disposition=STOP),
    lambda r: r["prohibited_actions_confirmed_zero"].update(java_invocations=False),
    lambda r: r["prohibited_actions_confirmed_zero"].update(sealed_column_projections=1),
    lambda r: r["files"][DOMAIN].update(sha256="f" * 64),
    lambda r: r["files"][DOMAIN].update(git_blob_sha1="0" * 40),
    lambda r: r["files"].pop(MODEL),
    lambda r: r["station_info"]["header_order"].__setitem__(1, "Call"),
    lambda r: r["station_info"]["permitted_column_ordinals"].update(Lon=8),
    lambda r: r["projections"].update(Lat=r["projections"]["Population"]),
    lambda r: r["projections"]["Population"]["eligible"].update(row_count=2),
    lambda r: r["projections"]["City"].update(parent_sha256="1" * 64),
    lambda r: r["projections"]["Country"]["full"].update(git_blob_sha1="private"),
    lambda r: r["population"].update(eligible_invalid_count=1),
    lambda r: r["population"].update(verdict=INVALID),
    lambda r: r["population"].update(sum=-1),
    lambda r: r["fcc_tables"].update(forward_only=9),
    lambda r: r["exclusions"]["disjoint"]["canada"].update(count=9),
    lambda r: r["java_trace"][MODEL].update(source="unreviewed source"),
    lambda r: r["java_trace"][MODEL]["evidence"][0].update(start_line=0),
    lambda r: r["java_trace"][MODEL]["evidence"][0].update(expression='log("private");'),
    lambda r: r["java_trace"][PARAMS]["summary"].update(historical_loader=False),
    lambda r: r["rights"].update(code_license_does_not_confer_data_rights=False),
    lambda r: r["rights"]["root_license"].update(sha256="0" * 64),
    lambda r: r["rights"]["clearances"]["domains"]["per_use"].update(redistribution="AUTHORIZED"),
    lambda r: r["rights"]["gradle"]["build.gradle"]["dependencies"][0].update(name="../secret"),
])
def test_rehash_cannot_hide_unsafe_exports(invented, mutate):
    receipt = deepcopy(audit.evaluate_b2_preimpl_audit(invented))
    mutate(receipt)
    del receipt["body_sha256"]
    receipt["body_sha256"] = sha256(_json(receipt)).hexdigest()
    with pytest.raises(ValueError):
        audit.verify_export_sanitization(receipt)


def _verify_signature(payload, detached):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    assert detached["algorithm"] == "Ed25519"
    assert detached["receipt_sha256"] == sha256(payload).hexdigest()
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(detached["public_key_hex"]))
    signed = bytes.fromhex(detached["signature_hex"])
    public.verify(signed, payload)
    with pytest.raises(InvalidSignature):
        public.verify(signed, payload + b"\n")


def test_operator_signing_without_network_and_refusal_to_overwrite(invented, monkeypatch, tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    output, signature, key = (tmp_path / item for item in ("receipt", "signature", "operator.key"))
    key.write_bytes(bytes(range(32)))
    calls = []

    def fetch(deadline):
        assert 0 < deadline - time.monotonic() <= 180
        calls.append(deadline)
        return invented

    monkeypatch.setattr(audit, "fetch_pinned_sources", fetch)
    args = ["--output", str(output), "--signature-output", str(signature),
            "--signing-key", str(key), "--timeout-seconds", "180"]
    assert audit.main(args) == 0
    payload = output.read_bytes()
    assert payload == _json(audit.evaluate_b2_preimpl_audit(invented))
    detached = json.loads(signature.read_bytes())
    assert detached["one_shot_key"] is False and signature.read_bytes() == _json(detached)
    _verify_signature(payload, detached)
    Ed25519PrivateKey.from_private_bytes(key.read_bytes()).public_key().verify(
        bytes.fromhex(detached["signature_hex"]), payload)
    with pytest.raises(SystemExit):
        audit.main(args)
    assert len(calls) == 1 and output.read_bytes() == payload


@pytest.mark.parametrize("failure", [TimeoutError, OSError])
def test_cli_sanitizes_and_signs_failed_fetch(monkeypatch, tmp_path, capsys, failure):
    def fetch(deadline):
        raise failure("private transport detail")

    monkeypatch.setattr(audit, "fetch_pinned_sources", fetch)
    output = tmp_path / "receipt"
    assert audit.main(["--output", str(output)]) == 1
    raw = output.read_bytes()
    assert b"private transport detail" not in raw
    result = json.loads(raw)
    assert result["overall_disposition"] == "INCONCLUSIVE_FETCH_OR_TIMEOUT"
    audit.verify_export_sanitization(result)
    detached = json.loads(capsys.readouterr().out)
    assert detached["one_shot_key"] is True
    _verify_signature(raw, detached)


def test_wall_alarm_interrupts_blocked_fetch_and_restores_handler(monkeypatch, tmp_path, capsys):
    previous = signal.getsignal(signal.SIGALRM)

    def blocked_fetch(deadline):
        handler = signal.getsignal(signal.SIGALRM)
        assert handler is not previous
        handler(signal.SIGALRM, None)
        pytest.fail("Wall timeout was swallowed")

    monkeypatch.setattr(audit, "fetch_pinned_sources", blocked_fetch)
    output = tmp_path / "receipt"
    assert audit.main(["--output", str(output)]) == 1
    assert signal.getsignal(signal.SIGALRM) is previous
    result = json.loads(output.read_bytes())
    assert result["overall_disposition"] == "INCONCLUSIVE_FETCH_OR_TIMEOUT"
    assert result["failure_reason"] == "TIMEOUT"
    _verify_signature(output.read_bytes(), json.loads(capsys.readouterr().out))


@pytest.mark.parametrize("mismatch", [False, True])
def test_signed_stop_receipts_on_identity_or_population_failure(invented, monkeypatch, tmp_path,
                                                               capsys, mismatch):
    invented[STATIONS] = invented[STATIONS].replace(b",43,", b",00,")
    if not mismatch:
        _pin(monkeypatch, invented)
    monkeypatch.setattr(audit, "fetch_pinned_sources", lambda deadline: invented)
    output = tmp_path / "receipt"
    assert audit.main(["--output", str(output)]) == 1
    result = json.loads(output.read_bytes())
    assert result["overall_disposition"] == STOP
    if mismatch:
        assert result["failure_reason"] == "PIN_MISMATCH" and "projections" not in result
    else:
        assert result["population"]["verdict"] == INVALID
    _verify_signature(output.read_bytes(), json.loads(capsys.readouterr().out))


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf", "180.001"])
def test_invalid_budgets_are_refused_before_fetch(tmp_path, seconds):
    with pytest.raises(SystemExit):
        audit.main(["--output", str(tmp_path / "report"), "--timeout-seconds", seconds])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("path_kind", [
    "stage0_k0", "stage0_k0_v2", "raw_cache", "symlink", "linked_parent", "existing",
])
@pytest.mark.parametrize("role", ["output", "signature-output", "signing-key"])
def test_cli_paths_checked_before_acquisition(tmp_path, role, path_kind):
    path = tmp_path / "operator.key"
    if path_kind == "symlink":
        path.symlink_to(tmp_path / "missing")
    elif path_kind == "linked_parent":
        linked = tmp_path / "link"
        linked.symlink_to(tmp_path, target_is_directory=True)
        path = linked / path.name
    elif path_kind == "existing":
        path.write_bytes(b"preserved")
    else:
        path = tmp_path / path_kind / path.name
        path.parent.mkdir()
    if role == "signing-key" and path_kind not in ("symlink", "existing"):
        path.write_bytes(bytes(32))
    args = ["--output", str(path if role == "output" else tmp_path / "report")]
    if role != "output":
        args += ["--" + role, str(path)]
    with pytest.raises(SystemExit):
        audit.main(args)
    assert not (tmp_path / "report").exists()
    if path_kind == "existing":
        assert path.read_bytes() == b"preserved"


def test_distinct_output_paths_required(tmp_path):
    path = str(tmp_path / "same")
    with pytest.raises(SystemExit):
        audit.main(["--output", path, "--signature-output", path])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", [
    None, "redirect", "status", "compressed", "partial", "bad_length", "extra", "truncated", "modified",
])
def test_only_mocked_raw_https_gets_no_redirects_or_body_substitution(invented, monkeypatch, fault):
    base = "https://raw.githubusercontent.com/newmanne/SATFC/13d57ca964a0f255550d654e5c567a5953e4791c/"
    requests, responses = [], []

    def fake_open(request, timeout):
        assert request.full_url.startswith(base) and request.get_method() == "GET"
        assert request.get_header("Accept-encoding") == "identity" and 0 < timeout <= 180
        path = request.full_url[len(base):]
        assert path in TREE and path not in requests
        requests.append(path)
        raw = invented[path]

        class Response(io.BytesIO):
            status = 302 if fault == "status" else 200
            headers = {"Content-Length": str(len(raw))}

            def geturl(self):
                return "https://invalid.example/redirect" if fault == "redirect" else request.full_url

            def read(self, size=-1):
                assert 0 < size <= len(raw) + 1
                return super().read(size)

        body = {"extra": raw + b"x", "truncated": raw[:-1], "modified": b"!" + raw[1:]}.get(fault, raw)
        response = Response(body)
        if fault == "bad_length":
            response.headers["Content-Length"] = "1"
        elif fault == "compressed":
            response.headers["Content-Encoding"] = "gzip"
        elif fault == "partial":
            response.headers["Content-Range"] = "bytes 0-0/10"
        responses.append(response)
        return response

    def fake_opener(handler):
        assert isinstance(handler, audit._NoRedirect)
        assert handler.redirect_request(None, None, 302, "", {}, "https://invalid.example") is None
        return SimpleNamespace(open=fake_open)

    monkeypatch.setattr(audit, "build_opener", fake_opener)
    deadline = time.monotonic() + 180
    if fault:
        with pytest.raises((OSError, ValueError)):
            audit.fetch_pinned_sources(deadline)
        assert len(requests) == 1
    else:
        assert audit.fetch_pinned_sources(deadline) == invented
        assert set(requests) == set(TREE)
    assert all(response.closed for response in responses)
