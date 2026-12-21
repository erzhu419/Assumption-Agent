"""Offline only. All source bytes and HTTP responses are synthetic."""

import gzip
import io
import json
import tarfile
import zlib
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from hegel_dual.stage0 import arena_b_v21_admission_custodian as custodian


PRIMARY = "feasibility_checker"
DOMAIN = b"101,1,2\n102,1,2\n103,1\n"
INTERFERENCE = b"CO,1,1,101,102,103\nCO,1,1,102,101\nCO,1,1,103,101\n"
LICENSE = b"GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\nSynthetic fixture\n"
META = (b"Test Name,UHFOnly,PopValues,Seed,Test Subtype,ProblemNumber,Result\n"
        b"internalSolver,yes,on,seedSecret,solverSecret,problemSecret,unsatSecret\n")
EXTRA = b'stations,assignment,name\n"101,102",assignmentSecret,pathSecret\n'


@pytest.fixture(autouse=True)
def no_live_http(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("HTTP must be mocked")
    monkeypatch.setattr(custodian, "build_opener", deny)


def _tar(*entries, fmt=tarfile.PAX_FORMAT):
    output = io.BytesIO()
    with tarfile.open(mode="w", fileobj=output, format=fmt) as archive:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            else:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    return output.getvalue()


def _archive(*entries, **kwargs):
    return gzip.compress(_tar(*entries, **kwargs), mtime=0)


def _sha(data):
    return sha256(data).hexdigest()


def _dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def resources(monkeypatch):
    # Pin the synthetic license and inventory, leaving all validation paths active.
    monkeypatch.setattr(custodian, "_GPL3_SHA256", _sha(b" ".join(LICENSE.split())))
    monkeypatch.setattr(custodian, "_REPORTED_STATIONS", 3)
    monkeypatch.setattr(custodian, "_REPORTED_CONSTRAINTS", 2)
    items = dict.fromkeys(custodian.SOURCE_URLS, b"synthetic source code\n")
    items.update(license=LICENSE, domain=DOMAIN, interference=INTERFERENCE, cacm_extra=EXTRA)
    for frame in custodian.FRAME_ORDER:
        items[f"{frame}_metadata"] = META
        items[f"{frame}_cnf"] = _archive(("secretDir/true/pathSecret.cnf",
                                          b"c confidentialSecret\np cnf 2 2\n1 0\n2 0\n"))
    return items


def test_fcc_headerless_one_to_many_and_digest_binding():
    report = custodian.inspect_fcc_tables(DOMAIN, INTERFERENCE)
    assert report["domain"] == {"file_bytes": len(DOMAIN), "file_sha256": _sha(DOMAIN)}
    assert report["interference"] == {"file_bytes": len(INTERFERENCE),
                                      "file_sha256": _sha(INTERFERENCE)}
    assert report["valid"] and report["symmetry_checked"] and report["asymmetric_pair_count"] == 0
    assert report["domain_format"] == report["interference_format"] == "headerless"
    assert (report["station_count"], report["domain_entry_count"]) == (3, 5)
    assert (report["min_channel"], report["max_channel"]) == (1, 2)
    assert report["interference_row_count"] == 3
    assert report["zero_neighbor_interference_rows"] == 0
    assert report["interference_constraint_pairs_count"] == 4
    assert report["unique_undirected_pairs"] == 2
    assert (report["reported_stations"], report["reported_constraints"]) == (2990, 2_575_466)
    assert not report["matches_reported_stations"] and not report["matches_reported_constraints"]


def test_fcc_empty_neighbors_and_pruned_channels_are_informational(resources):
    resources["interference"] += (
        b"co,2,2,101\nADJ+1,2,3,103\nCO,2,2,101,103\nCO,2,2,103,101\n")
    resources["feasibility_checker_metadata"] = BASIS
    inventory = custodian.evaluate_admission_inventory(resources)
    report = inventory["fcc_tables"]
    assert report["valid"] and report["matches_reported_constraints"]
    assert report["malformed_interference_rows"] == report["asymmetric_pair_count"] == 0
    assert report["interference_row_count"] == 7
    assert report["zero_neighbor_interference_rows"] == 2
    assert report["out_of_domain_channel_references"] == 3
    assert report["interference_constraint_pairs_count"] == 6
    assert report["unique_undirected_pairs"] == report["reported_constraints"] == 2
    assert inventory["custodian_status"] == custodian.PENDING


def test_fcc_four_column_rows_still_validate_coordinates_type_and_anchor():
    report = custodian.inspect_fcc_tables(
        DOMAIN, b"bad,1,1,101\nCO,1,2,101\nADJ,1,1,101\nCO,0,0,101\nADJ-1,1,0,101\n"
        b"CO,1,1,0\nCO,1,1\nCO,1,1,999\n")
    assert report["malformed_interference_rows"] == 7
    assert report["zero_neighbor_interference_rows"] == 1
    assert report["unknown_station_references"] == 1 and not report["valid"]


def test_fcc_headers_prefix_and_swapped_adjacent_coordinates():
    report = custodian.inspect_fcc_tables(
        b"\xef\xbb\xbfStation ID,ch1,ch2\r\nDOMAIN,101,1,2\r\nDOMAIN,102,1,2\r\n",
        b"type,ch1,ch2,st1,st2\nADJ+1,1,2,101,102\nADJ-1,2,1,102,101\n")
    assert report["domain_format"] == report["interference_format"] == "headered"
    assert report["domain_has_prefix_column"] and report["valid"]
    wrong_reverse = b"ADJ+1,1,2,101,102\nADJ+1,1,2,102,101\n"
    assert custodian.inspect_fcc_tables(DOMAIN, wrong_reverse)["asymmetric_pair_count"] == 2


def test_fcc_malformed_headers_and_mixed_layout_do_not_pass():
    report = custodian.inspect_fcc_tables(
        b"station_id,solver\n101,1,2\nDOMAIN,102,1,2\n", b"type,wrong,ch2,st1,st2\n")
    assert not report["valid"]
    assert report["malformed_domain_rows"] == 2 and report["malformed_interference_rows"] == 1


def test_fcc_malformed_unknown_self_reference_and_missing_reverse():
    report = custodian.inspect_fcc_tables(
        b"malformed,2\n101,1,2\n101,1\n102,1,1\n103,\n104,x\n",
        b"bad,1,1,101,102\nCO,1,2,101,102\nCO,1,1,101\nCO,1,1,101,102,999\n"
        b"CO,2,2,102,101\nCO,1,1,101,101\n")
    assert not report["valid"]
    assert report["malformed_domain_rows"] == 2
    assert report["malformed_interference_rows"] == 2
    assert report["zero_neighbor_interference_rows"] == 1
    for field in ("unknown_station_references", "out_of_domain_channel_references",
                  "self_interference_count", "duplicate_domain_channels", "empty_domain_stations",
                  "duplicate_station_rows", "asymmetric_pair_count"):
        assert report[field] == 1
    assert b"malformed," not in _dump(report)


def test_deny_columns_and_encode_strata_and_overlap():
    columns = ("Test Name,UHFOnly,PopValues,Seed,TEST_SUBTYPE,ProblemNumber,Stations,"
               "Result,CPUTime,WallTime,Greedy,assignment,Filename,Solver,otherSecret,"
               "solverSecret/bad.cnf,Path\n")
    data = (columns + "".join(
        f"solverSecret,UHFSecret,popSecret,{seed},{label},{number},{stations},"
        "resultSecret,18391.23,29492.34,greedySecret,witnessSecret,unsafe.cnf,solverSecret,"
        "otherSecret,pathSecret,rootSecret\n"
        for seed, label, number, stations in [
            ("seedSecret", "alphaSecret", "nSecret", "13"),
            ("seedSecret", "betaSecret", "nSecret", '"1234,3456"'),
            ("otherSeedSecret", "alphaSecret", "numberSecret", "15"),
            ("", "alphaSecret", "numberSecret", "16"),
        ])).encode()
    report = custodian.inspect_metadata_csv(PRIMARY, data)
    assert report["file_sha256"] == _sha(data) and report["file_bytes"] == len(data)
    assert report["row_count"] == 4 and report["candidate_frame"]
    assert report["distinct_opaque_seed_count"] == report["distinct_opaque_problem_number_count"] == 2
    assert report["distinct_opaque_profile_tuple_count"] == 2
    assert report["opaque_strata_count"] == 2
    assert report["opaque_strata_row_counts"] == {"stratum_01": 3, "stratum_02": 1}
    assert report["opaque_test_name_strata_count"] == 1
    assert report["opaque_test_name_strata_row_counts"] == {"name_stratum_01": 4}
    assert report["opaque_joint_treatment_strata_count"] == 2
    assert report["opaque_joint_treatment_strata_row_counts"] == {
        "joint_stratum_01": 3, "joint_stratum_02": 1}
    assert report["cross_stratum_shared_profile_overlap"] == {"seed_only": 1, "uhfonly_popvalues_seed": 1}
    assert report["cross_stratum_shared_problem_overlap"] == 1
    assert report["missingness_by_allowlisted_column"]["seed"] == 1
    assert "stations" not in report["allowlisted_columns"]
    assert set(report["sealed_columns"]) == {
        "stations", "result", "cputime", "walltime", "greedy", "assignment", "filename", "solver",
        "sealed_column_15", "sealed_column_16", "path",
    }
    assert [r["column_name"] for r in report["denial_log"]] == report["sealed_columns"]
    assert all(r["frame"] == PRIMARY and r["source_name"] == "feasibility_checker_metadata"
               and r["rows_sealed"] == 4 and r["reason"] for r in report["denial_log"])
    assert all(s not in _dump(report) for s in (b"Secret", b"unsafe.cnf", b"18391.23", b"29492.34",
                                               b"bad.cnf", b"1234,3456"))


def test_schema_flags_are_explicit_and_incomplete_identifiers_never_join():
    report = custodian.inspect_metadata_csv(
        "scoring", b"Test Name,Seed,Stations,Timestamp,TrajectoryID,Profile Ancestry,"
        b"Per_Request_Domains,Clearing Policy,Variable Dictionary\n"
        b"aSecret,seedSecret,7,,,,,,\nbSecret,seedSecret,8,,,,,,\n")
    assert "stations" in report["allowlisted_columns"]
    assert report["opaque_strata_count"] == 2 and not report["candidate_frame"]
    assert report["opaque_test_name_strata_count"] == 2
    assert report["opaque_joint_treatment_strata_count"] == 0
    assert report["opaque_joint_treatment_strata_row_counts"] == {}
    assert report["cross_stratum_shared_profile_overlap"] == {"seed_only": 1, "uhfonly_popvalues_seed": 0}
    assert report["cross_stratum_shared_problem_overlap"] == 0
    assert report["distinct_opaque_profile_tuple_count"] == 0
    assert all(report[f"has_explicit_{key}"] for key in (
        "timestamp", "trajectory_id", "profile_ancestry", "per_request_domains",
        "clearing_policy", "variable_dictionary"))
    assert not report["has_extra_problem_info_file"]
    assert b"Secret" not in _dump(report)
    for data in (b"Solver,TimestampProxy,Seed,ProfileID,ProblemNumber,Stations\na,b,c,d,e,7\n", META):
        basic = custodian.inspect_metadata_csv(PRIMARY, data)
        assert not any(value for key, value in basic.items() if key.startswith("has_explicit_"))


def test_joint_strata_exclude_missing_values_without_rowwise_fallback(resources):
    resources["feasibility_checker_metadata"] = (
        b"Test Name,Test Subtype\nASecret,XSecret\nBSecret,XSecret\nASecret,NA\n"
        b",YSecret\nnull,\n")
    inventory = custodian.evaluate_admission_inventory(resources)
    meta = inventory["frames"][PRIMARY]["metadata"]
    assert meta["missingness_by_allowlisted_column"] == {"test name": 2, "test subtype": 2}
    assert meta["opaque_strata_row_counts"] == {"stratum_01": 2, "stratum_02": 1}
    assert meta["opaque_test_name_strata_row_counts"] == {"name_stratum_01": 2, "name_stratum_02": 1}
    assert meta["opaque_joint_treatment_strata_row_counts"] == {
        "joint_stratum_01": 1, "joint_stratum_02": 1}
    assert b"Secret" not in _dump(inventory)


@pytest.mark.parametrize("first,second,expected", [
    (b",", b",", custodian.STOP), (b"domainSecret,", b",", custodian.STOP),
    (b",mapSecret", b",", custodian.STOP), (b"domainSecret,", b",mapSecret", custodian.STOP),
    (b"domainSecret,mapSecret", b",", custodian.PENDING),
])
def test_five_joint_treatments_still_require_provenance(resources, first, second, expected):
    resources["feasibility_checker_metadata"] = (
        b"Test Name,Test Subtype,Per Request Domains,Variable Dictionary\n"
        b"ASecret,XSecret," + first + b"\nASecret,XSecret," + second + b"\nBSecret,XSecret,,\n"
        b"ASecret,YSecret,,\nBSecret,YSecret,,\n" + b"BSecret,ZSecret,,\n" * 3)
    inventory = custodian.evaluate_admission_inventory(resources)
    meta = inventory["frames"][PRIMARY]["metadata"]
    assert meta["opaque_strata_count"] == 3
    assert meta["opaque_strata_row_counts"] == {"stratum_01": 3, "stratum_02": 3, "stratum_03": 2}
    assert meta["opaque_test_name_strata_count"] == 2
    assert meta["opaque_test_name_strata_row_counts"] == {"name_stratum_01": 5, "name_stratum_02": 3}
    assert meta["opaque_joint_treatment_strata_count"] == 5
    assert meta["opaque_joint_treatment_strata_row_counts"] == {
        "joint_stratum_01": 3, "joint_stratum_02": 2, "joint_stratum_03": 1,
        "joint_stratum_04": 1, "joint_stratum_05": 1}
    assert "five_predeclared_treatments" not in inventory["unresolved_fields"]
    assert "predeclared_treatment_identity" in inventory["unresolved_fields"]
    assert inventory["custodian_status"] == expected
    assert b"Secret" not in _dump(inventory)


def test_five_subtypes_without_names_still_recognized(resources):
    resources["feasibility_checker_metadata"] = b"Test Subtype\na\nb\nc\nd\ne\n"
    inventory = custodian.evaluate_admission_inventory(resources)
    meta = inventory["frames"][PRIMARY]["metadata"]
    assert meta["opaque_test_name_strata_count"] == meta["opaque_joint_treatment_strata_count"] == 0
    assert "five_predeclared_treatments" not in inventory["unresolved_fields"]
    assert inventory["custodian_status"] == custodian.STOP


@pytest.mark.parametrize("data", [b"Seed,SEED\n1,2\n", b"Seed,Test Name\n1\n", b"Seed\n1,2\n"])
def test_malformed_metadata_is_never_shifted(data):
    with pytest.raises(ValueError):
        custodian.inspect_metadata_csv(PRIMARY, data)


def test_extra_companion_prefix_discards_partial_quoted_row():
    prefix = EXTRA + b'"4567,9876","solutionSecret\npartial'
    report = custodian.inspect_extra_cacm_problem_info(prefix, len(prefix) + 30)
    assert report["prefix_rows_checked"] == 1
    assert report["prefix_bytes_fetched"] == len(prefix)
    assert report["total_bytes"] == len(prefix) + 30
    assert report["has_stations_column"] and report["has_assignment_column_sealed"]
    assert not report["has_per_request_domain_column"]
    assert [d["column_name"] for d in report["denial_log"]] == ["stations", "assignment", "name"]
    assert all(d["rows_sealed"] == 1 for d in report["denial_log"])
    assert b"Secret" not in _dump(report) and b"101,102" not in _dump(report)


@pytest.mark.parametrize("fmt", [tarfile.PAX_FORMAT, tarfile.GNU_FORMAT])
def test_stream_stops_at_header_or_first_other_byte_and_seals_paths(fmt, monkeypatch):
    archive = _archive(
        ("folder", None),
        ("infeasible/" + "a" * 110 + ".cnf", b"c solverSecret\nc var_id=1 station_id=101 channel_id=2\n"
         b"p cnf 2 2\n1 0\nc var 2 station 1 channel 1\np cnf 914 888\n"),
        ("nested/TRUE-input.cnf", b"p cnf 7 10\nc var 7 station 5 channel 6\n2 0\n"),
        ("saturn/name.secretSolver", b"c unrelated 1 2 3\n1 0\nc var 7 station 5 channel 6\np cnf 55 99\n"),
        ("dir/UNSAT.cnf", b"p malformed\nc solverSecret\np cnf 888 999\n"), fmt=fmt)
    real_header = custodian._header_tail
    line_reads = []

    def audited_header(stream, size, initial):
        line, remaining = real_header(stream, size, initial)
        line_reads.append(line)
        return line, remaining

    monkeypatch.setattr(custodian, "_header_tail", audited_header)
    report = custodian.inspect_cnf_archive_header_prefix(PRIMARY, archive, len(archive))
    assert line_reads == [b"c solverSecret", b"c var_id=1 station_id=101 channel_id=2",
                          b"p cnf 2 2", b"p cnf 7 10", b"c unrelated 1 2 3", b"p malformed"]
    assert report["members_inspected_in_prefix"] == 4
    assert report["gzipped_cnf_members_in_prefix"] == 0
    assert report["cnf_members_with_p_cnf_header"] == 2
    assert report["clause_body_lines_read"] == 0
    assert report["members_with_comment_lines"] == 2 and report["total_comment_lines_sealed"] == 3
    assert report["members_with_structured_var_dict_comment"] == 1
    assert report["members_with_answer_bearing_filename_tokens"] == 3
    assert (report["vars_min"], report["vars_max"]) == (2, 7)
    assert (report["clauses_min"], report["clauses_max"]) == (2, 10)
    assert report["extension_histogram"] == {".cnf": 3, "other": 1}
    assert report["path_depth_histogram"] == {"depth_2": 4}
    assert report["sampling_scope"] == "BOUNDED_HEADER_PREFIX_ONLY"
    assert report["filenames_sealed"] and report["comment_text_sealed"]
    assert [d["rows_sealed"] for d in report["denial_log"]] == [4, 3]
    for text in (b"solverSecret", b"secretSolver", b"UNSAT", b"TRUE-input", b"saturn", b"station_id="):
        assert text not in _dump(report)


@pytest.mark.parametrize("end", [b"\n", b"\r\n", b"\r"])
def test_nested_gzip_emits_only_header_bytes_and_preserves_tar_alignment(monkeypatch, end):
    header = end.join([b"c commentSecret " + b"x" * 4300, b"c var 1 station 101 channel 2",
                       b"c per_request_domain station=101 channels=1,2", b"p cnf 7 10"])
    body = b"1 0\nc var 2 station 3 channel 4\np cnf 900 900\n" + b"1 0\n" * 5000
    # Force multiple compressed reads before p, and full chunks left for _skip.
    member = gzip.compress(header + end + body, compresslevel=0, mtime=0)
    archive = _archive(
        ("pathSecret.cnf.gz", member),
        ("plain.cnf", b"p cnf 2 3\n1 0\n"),
        ("no-extension", gzip.compress(b"c sealed\n" + body, mtime=0)),
        ("last.cnf.gz", gzip.compress(b"p cnf 4 5", mtime=0)))
    real_inflater = zlib.decompressobj
    emitted = []

    class AuditedInflater:
        def __init__(self, wbits):
            self.inner = real_inflater(wbits)
            self.output = bytearray()
            self.is_member = bool(emitted)  # The first inflater is the outer tar stream.
            emitted.append(self.output)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def decompress(self, chunk, max_length=0):
            if self.is_member:
                assert len(chunk) <= 4096 and max_length == 1
            data = self.inner.decompress(chunk, max_length)
            self.output.extend(data)
            return data

    monkeypatch.setattr(zlib, "decompressobj", AuditedInflater)
    report = custodian.inspect_cnf_archive_header_prefix(PRIMARY, archive, len(archive))
    # No speculative output beyond the p terminator or first non-header byte.
    assert emitted[1:] == [header + end[:1], b"c sealed\n1", b"p cnf 4 5"]
    assert report["members_inspected_in_prefix"] == 4
    assert report["gzipped_cnf_members_in_prefix"] == 3
    assert report["cnf_members_with_p_cnf_header"] == 3
    assert report["members_with_structured_var_dict_comment"] == 1
    assert report["members_with_domain_and_dictionary"] == 1
    assert report["total_comment_lines_sealed"] == 4
    assert (report["vars_min"], report["vars_max"]) == (2, 7)
    assert (report["clauses_min"], report["clauses_max"]) == (3, 10)
    assert report["clause_body_lines_read"] == 0
    assert report["sampling_scope"] == "BOUNDED_HEADER_PREFIX_ONLY"
    assert report["filenames_sealed"] and report["comment_text_sealed"]
    assert b"Secret" not in _dump(report)


@pytest.mark.parametrize("complete_header", [False, True])
@pytest.mark.parametrize("cut_outer_prefix", [False, True])
def test_nested_gzip_cut_inside_member(complete_header, cut_outer_prefix):
    first = b"c commentSecret\np cnf 2 2" + (b"\n" if complete_header else b"")
    inner = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
    partial = inner.compress(first) + inner.flush(zlib.Z_SYNC_FLUSH)
    rest = inner.compress(b"1 0\n" if complete_header else b"5\n1 0\n") + inner.flush()
    if cut_outer_prefix:
        raw = _tar(("pathSecret.cnf.gz", partial + rest))
        extent = 512 + len(partial)
        outer = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
        prefix = outer.compress(raw[:extent]) + outer.flush(zlib.Z_SYNC_FLUSH)
        total = len(prefix) + len(outer.compress(raw[extent:]) + outer.flush())
    else:
        prefix = _archive(("pathSecret.cnf.gz", partial), ("next.cnf", b"p cnf 7 8\n"))
        total = len(prefix)
    report = custodian.inspect_cnf_archive_header_prefix(PRIMARY, prefix, total)
    assert report["gzipped_cnf_members_in_prefix"] == 1
    assert report["cnf_members_with_p_cnf_header"] == int(complete_header) + int(not cut_outer_prefix)
    assert report["total_comment_lines_sealed"] == 1
    assert report["clause_body_lines_read"] == 0
    assert b"Secret" not in _dump(report)


def test_nested_gzip_output_limit_cannot_complete_a_partial_header(monkeypatch):
    monkeypatch.setattr(custodian, "_GZIP_HEADER_LIMIT", len(b"p cnf 1 2"))
    archive = _archive(
        ("a.cnf.gz", gzip.compress(b"p cnf 1 23\n1 0\n", mtime=0)),
        ("b.cnf.gz", gzip.compress(b"c " + b"x" * 100_000 + b"\np cnf 3 4\n", mtime=0)),
        ("next.cnf", b"p cnf 5 6\n"))
    report = custodian.inspect_cnf_archive_header_prefix(PRIMARY, archive, len(archive))
    assert report["gzipped_cnf_members_in_prefix"] == 2
    assert report["cnf_members_with_p_cnf_header"] == 1
    assert report["vars_min"] == report["vars_max"] == 5
    assert report["clause_body_lines_read"] == 0


@pytest.mark.parametrize("body_lines", [1, 5000])
def test_member_skip_count_excludes_already_buffered_compressed_bytes(body_lines):
    member = gzip.compress(b"p cnf 1 1\n" + b"1 0\n" * body_lines, compresslevel=0, mtime=0)
    stream = io.BytesIO(member + b"next tar block")
    stats = dict.fromkeys(custodian._CNF_COUNTS, 0)
    stats.update(dict.fromkeys(custodian._BOUNDS))
    remaining = custodian._inspect_member(stream, len(member), stats)
    assert remaining == len(member) - stream.tell()
    assert (remaining > 0) == (body_lines == 5000)
    assert custodian._skip(stream, remaining)
    assert stream.read() == b"next tar block"
    assert stats["cnf_members_with_p_cnf_header"] == 1
    assert stats["clause_body_lines_read"] == 0


@pytest.mark.parametrize("extent,headers", [(200, 0), (512 + 9, 0), (512 + 16, 0), (8192, 1)])
def test_truncated_gzip_inside_member(extent, headers):
    raw = _tar(("sat/pathSecret.cnf", b"c private\np cnf 2 2\n" + b"1 0\n" * 10_000))
    compressor = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
    prefix = compressor.compress(raw[:extent]) + compressor.flush(zlib.Z_SYNC_FLUSH)
    tail = compressor.compress(raw[extent:]) + compressor.flush()
    report = custodian.inspect_cnf_archive_header_prefix(PRIMARY, prefix, len(prefix) + len(tail))
    assert report["clause_body_lines_read"] == 0
    assert report["cnf_members_with_p_cnf_header"] == headers
    assert report["vars_min"] == (2 if headers else None)
    assert b"pathSecret" not in _dump(report)


def test_prefix_limits_enforced_in_library():
    data = bytes(custodian.CNF_PREFIX_BYTES + 1)
    with pytest.raises(ValueError):
        custodian.inspect_cnf_archive_header_prefix(PRIMARY, data, len(data))
    with pytest.raises(ValueError):
        custodian.inspect_extra_cacm_problem_info(data, len(data))
    with pytest.raises(ValueError):
        custodian.inspect_cnf_archive_header_prefix(PRIMARY, b"a", 0)


@pytest.mark.parametrize("end", [b"\n", b"\r\n", b"\r"])
def test_long_comments_and_line_endings_never_cross_header(end):
    content = end.join([b"c " + b"s" * 80_000, b"c var 1 = (101,2)", b"p cnf 2 2",
                        b"1 0", b"c var 41 station 42 channel 43", b"p cnf 45 49"])
    data = _archive(("usat.cnf", content), ("nested/FALSE.cnf", b"p cnf 1 1"))
    report = custodian.inspect_cnf_archive_header_prefix(PRIMARY, data, len(data))
    assert report["members_with_answer_bearing_filename_tokens"] == 1
    assert report["members_with_structured_var_dict_comment"] == 1
    assert report["total_comment_lines_sealed"] == 2
    assert report["cnf_members_with_p_cnf_header"] == 2
    assert report["vars_max"] == 2 and report["clause_body_lines_read"] == 0


def test_separate_archive_members_cannot_supply_joint_provenance(resources):
    domain = b"c per_request_domain station=101 channels=1,2\n"
    mapping = b"c var 1 station 101 channel 2\n"
    p = b"p cnf 2 2\n"
    resources["feasibility_checker_cnf"] = _archive(("a", domain + p), ("b", mapping + p))
    assert custodian.evaluate_admission_inventory(resources)["custodian_status"] == custodian.STOP
    resources["feasibility_checker_cnf"] = _archive(("a", domain + mapping + p))
    assert custodian.evaluate_admission_inventory(resources)["custodian_status"] == custodian.PENDING



def test_opposite_singleton_domains_are_indistinguishable(resources):
    requests = ({"A": {1}, "B": {2}}, {"A": {2}, "B": {1}})
    assert requests[0] != requests[1]
    visible = []
    for request in requests:
        stations = sorted(request)
        union = set.union(*request.values())
        anonymous = _archive(("private.cnf", b"p cnf 2 2\n1 0\n2 0\n"))
        visible.append((stations, union, custodian.inspect_cnf_archive_header_prefix(
            PRIMARY, anonymous, len(anonymous))))
        resources["feasibility_checker_cnf"] = anonymous
        inventory = custodian.evaluate_admission_inventory(resources)
        assert inventory["custodian_status"] == "STOP_IRRECOVERABLE_PROVENANCE"
        assert "p cnf 2 2" in inventory["asymmetric_header_limit_note"]
        assert "certified_two_way_semantic_bijection" in inventory["unresolved_fields"]
        assert "per_request_domain_provenance_in_feasibility_checker" in inventory["unresolved_fields"]
    assert visible[0] == visible[1]


BASIS = b"Test Subtype,Per Request Domains,Variable Dictionary\nsolverSecret,domainSecret,mapSecret\n"


@pytest.mark.parametrize("metadata", [
    META, b"Test Name,Variable Dictionary\na,b\n", b"Test Name,Per Request Domains\na,b\n",
    b"Test Name,Per Request Domains,Variable Dictionary\na,,b\n",
    b"Test Name,Per Request Domains,Variable Dictionary\na,N/A,b\n",
    b"Test Name,Per Request Domains,Variable Dictionary\n,x,y\n",
    b"Test Name,Per Request Domains,Variable Dictionary\na,x,\nb,,y\n",
    b"Test Name,Per Request Domains,Variable Dictionary\n" + b"".join(
        f"label{i},d,v\n".encode() for i in range(6)),
])
def test_neither_partial_provenance_nor_other_frames_can_rescue_primary(resources, metadata):
    for frame in custodian.FRAME_ORDER:
        resources[f"{frame}_metadata"] = metadata if frame == PRIMARY else BASIS
    inventory = custodian.evaluate_admission_inventory(resources)
    assert inventory["custodian_status"] == custodian.STOP
    assert [key for key, frame in inventory["frames"].items()
            if frame["metadata"]["candidate_frame"]] == [PRIMARY]


@pytest.mark.parametrize("header,expected", [
    (b"c var 1 station 101 channel 2\np cnf 2 2\n", custodian.PENDING),
    (b"c var 1 station 101 channel 2\n", custodian.STOP),
    (b"c var 1 station 101 channel 2\np invalid\n", custodian.STOP),
    (b"c free 1 101 2\np cnf 2 2\n", custodian.STOP),
    (b"c (1,101,2)\np cnf 2 2\n", custodian.STOP),
    (b"c var 0 station 101 channel 2\np cnf 2 2\n", custodian.STOP),
    (b"p cnf 2 2\nc var 1 station 101 channel 2\n", custodian.STOP),
])
def test_header_dictionary_only_counts_with_p_line(resources, header, expected):
    resources["feasibility_checker_metadata"] = b"Seed,Test Name,Per Request Domains\ns,t,d\n"
    resources["feasibility_checker_cnf"] = _archive(("README", header))
    inventory = custodian.evaluate_admission_inventory(resources)
    assert inventory["custodian_status"] == expected


def test_pending_never_certifies_and_reports_all_remaining_boundaries(resources):
    resources["feasibility_checker_metadata"] = BASIS
    inventory = custodian.evaluate_admission_inventory(resources)
    assert inventory["custodian_status"] == "PENDING_SEPARATE_BODY_AND_LINEAGE_AUTHORIZATION"
    assert set(inventory["unresolved_fields"]) >= {
        "body_level_clause_reproduction", "data_rights_confirmation", "cross_treatment_lineage_independence",
        "explicit_trajectory_timestamps", "certified_two_way_semantic_bijection",
    }
    assert inventory["rights"] == {
        "code_license": "GPL-3.0", "code_license_verified": True,
        "data_rights_require_separate_verification": True, "data_rights": "REQUIRES_SEPARATE_VERIFICATION",
    }
    assert set(inventory["prohibited_actions_confirmed_zero"].values()) == {0}
    assert inventory["frames"]["cacm"]["metadata"]["has_extra_problem_info_file"]
    assert {row["column_name"] for row in inventory["denial_log"]} >= {
        "assignment", "name", "stations", "result", "filename", "comment"}
    assert all(s not in _dump(inventory) for s in (b"Secret", b"internalSolver", b"secretDir", b".tar.gz"))
    assert len(inventory["digests"]["source_digests"]) == 17


def test_gzipped_headers_in_all_frames_pass_export_checks(resources):
    data = gzip.compress(b"c var_id=1 station_id=101 channel_id=2\np cnf 2 2\n1 0\n2 0\n", mtime=0)
    for frame in custodian.FRAME_ORDER:
        resources[f"{frame}_cnf"] = _archive(("pathSecret.cnf.gz", data))
    resources["feasibility_checker_metadata"] = b"Test Name,Per Request Domains\na,d\n"
    inventory = custodian.evaluate_admission_inventory(resources)
    assert inventory["inspection_failures"] == inventory["fetch_failures"] == []
    assert inventory["custodian_status"] == custodian.PENDING
    for frame in inventory["frames"].values():
        cnf = frame["cnf_header_prefix"]
        assert cnf["gzipped_cnf_members_in_prefix"] == cnf["cnf_members_with_p_cnf_header"] == 1
        assert cnf["members_with_structured_var_dict_comment"] == 1
        assert cnf["clause_body_lines_read"] == 0
    custodian.verify_export_sanitization(json.loads(_dump(inventory)))


def test_full_distribution_license_and_short_template_have_separate_receipts(resources):
    resources["license"] = b"This file is part of ${name}.\n"
    resources["license_full"] = LICENSE.replace(b"\n", b"\r\n")
    resources["feasibility_checker_metadata"] = BASIS
    inventory = custodian.evaluate_admission_inventory(resources)
    assert inventory["rights"]["code_license_verified"] is True
    assert inventory["rights"]["data_rights_require_separate_verification"] is True
    assert inventory["custodian_status"] == custodian.PENDING
    for key in ("license", "license_full"):
        assert inventory["digests"]["source_digests"][key]["file_sha256"] == _sha(resources[key])
    del resources["license"]
    inventory = custodian.evaluate_admission_inventory(resources)
    assert inventory["rights"]["code_license_verified"] is True
    assert inventory["fetch_failures"] == ["license"]
    assert inventory["custodian_status"] == custodian.INCOMPLETE


def test_verdict_priority_and_failed_inspection(resources):
    resources["feasibility_checker_metadata"] = BASIS
    resources["domain"] += b"999,1,2\n"
    assert custodian.evaluate_admission_inventory(resources)["custodian_status"] == custodian.STOP
    resources["domain"] = DOMAIN + b"101,2\n"
    assert custodian.evaluate_admission_inventory(resources)["custodian_status"] == custodian.STOP
    resources["domain"] = DOMAIN
    resources["license"] = LICENSE + b"modified\n"
    report = custodian.evaluate_admission_inventory(resources)
    assert not report["rights"]["code_license_verified"]
    assert report["custodian_status"] == custodian.STOP
    resources["license"] = LICENSE
    resources["scoring_metadata"] = b"a,b\nrawSecret\n"
    report = custodian.evaluate_admission_inventory(resources)
    assert report["inspection_failures"] == ["scoring_metadata"]
    assert report["custodian_status"] == custodian.STOP and b"rawSecret" not in _dump(report)
    del resources["instance_deserializer"]
    report = custodian.evaluate_admission_inventory(resources)
    assert report["custodian_status"] == "INCOMPLETE_FETCH"
    assert report["fetch_failures"] == ["instance_deserializer"]


def test_digests_reproducible_and_bound_to_exact_source_and_inventory(resources):
    inventory = custodian.evaluate_admission_inventory(resources)
    assert inventory == custodian.evaluate_admission_inventory(dict(reversed(list(resources.items()))))
    assert inventory["schema_version"] == "hegel_dual.b_v21.admission_inventory.v1"
    assert inventory["authorization_scope"] == "TURN10_B_V21_ADMISSION_PROBE_HEADERS_AND_METADATA_ONLY"
    custodian.verify_export_sanitization(json.loads(_dump(inventory)))
    digests = inventory["digests"]
    assert digests["parser_sha256"] == _sha(Path(custodian.__file__).read_bytes())
    assert digests["allowlist_sha256"] == custodian._allowlist_digest()
    for alias, data in resources.items():
        assert digests["source_digests"][alias] == {
            "file_sha256": _sha(data), "file_bytes": len(data), "total_bytes": len(data)}
    assert digests.pop("extraction_sha256") == _sha(_dump(inventory))
    with pytest.raises(custodian.AdmissionSanitizationError):
        custodian.verify_export_sanitization(inventory)


@pytest.mark.parametrize("inject", [
    lambda doc: doc.update(assignment="solutionSecret"),
    lambda doc: doc["fcc_tables"].update(zero_neighbor_interference_rows=4),
    lambda doc: doc["fcc_tables"].update(zero_neighbor_interference_rows=False),
    lambda doc: doc["fcc_tables"].update(out_of_domain_channel_references=-1),
    lambda doc: doc["fcc_tables"].update(out_of_domain_channel_references=8),
    lambda doc: doc["fcc_tables"].update(unique_undirected_pairs=4),
    lambda doc: doc["rights"].update(data_rights_require_separate_verification=False),
    lambda doc: doc["frames"][PRIMARY]["metadata"].update(raw_rows=["internalSolver"]),
    lambda doc: doc["frames"][PRIMARY]["metadata"].update(opaque_test_name_strata_count=True),
    lambda doc: doc["frames"][PRIMARY]["metadata"].update(opaque_test_name_strata_row_counts={"rawSecret": 1}),
    lambda doc: doc["frames"][PRIMARY]["metadata"].update(opaque_joint_treatment_strata_count=2),
    lambda doc: doc["frames"][PRIMARY]["metadata"].update(
        opaque_joint_treatment_strata_row_counts={"joint_stratum_02": 1}),
    lambda doc: doc["frames"][PRIMARY]["metadata"].update(
        opaque_joint_treatment_strata_row_counts={"joint_stratum_01": True}),
    lambda doc: doc["frames"][PRIMARY]["metadata"].update(
        opaque_joint_treatment_strata_count=0, opaque_joint_treatment_strata_row_counts={}),
    lambda doc: doc["frames"]["cacm"]["metadata"]["sealed_columns"].append("nameSecret.cnf"),
    lambda doc: doc["frames"][PRIMARY]["cnf_header_prefix"].update(gzipped_cnf_members_in_prefix=2),
    lambda doc: doc["frames"][PRIMARY]["cnf_header_prefix"].update(gzipped_cnf_members_in_prefix=False),
    lambda doc: doc["frames"][PRIMARY]["cnf_header_prefix"].update(clause_body_lines_read=1),
    lambda doc: doc["frames"][PRIMARY]["cnf_header_prefix"].update(clause_body_lines_read=False),
    lambda doc: doc["frames"][PRIMARY]["cnf_header_prefix"].update(vars_min="c freeSecret"),
    lambda doc: doc["frames"][PRIMARY]["cnf_header_prefix"].update(extension_histogram={".SAT": 1}),
    lambda doc: doc["frames"]["cacm"]["extra_problem_info"].update(has_assignment_column_sealed=False),
    lambda doc: doc["denial_log"][0].update(column_name="leakedSecret"),
    lambda doc: doc["denial_log"].pop(),
    lambda doc: doc["exposure_history"].append("c solverSecret"),
    lambda doc: doc["digests"].update(parser_sha256="0" * 64),
    lambda doc: doc.update(custodian_status="CERTIFIED"),
    lambda doc: doc["prohibited_actions_confirmed_zero"].update(client_matching=1),
])
def test_export_rejects_tampering_even_after_rehash(resources, inject):
    doc = deepcopy(custodian.evaluate_admission_inventory(resources))
    inject(doc)
    doc["digests"].pop("extraction_sha256")
    doc["digests"]["extraction_sha256"] = _sha(_dump(doc))
    with pytest.raises(custodian.AdmissionSanitizationError):
        custodian.verify_export_sanitization(doc)


class _Response(io.BytesIO):
    def __init__(self, url, data, limit=None):
        super().__init__(data)
        self.url = url
        self.status = 206 if limit else 200
        self.headers = {"Content-Length": str(len(data))}
        if limit:
            self.headers["Content-Range"] = f"bytes 0-{len(data)-1}/{len(data)}"
        self.reads = []

    def geturl(self):
        return self.url

    def read(self, size=-1):
        self.reads.append(size)
        return super().read(size)


class _Opener:
    def __init__(self, resources):
        self.urls = []
        self.responses = {
            url: _Response(url, resources[alias], custodian._PREFIX_LIMITS.get(alias))
            for alias, url in custodian.SOURCE_URLS.items()
        }

    def open(self, request, timeout):
        url = request.full_url
        self.urls.append(url)
        assert timeout > 0
        assert request.get_header("Accept-encoding") == "identity"
        if url.endswith(".tar.gz"):
            assert request.get_header("Range") == "bytes=0-4194303"
        elif url.endswith("extra_cacm_problem_info.csv"):
            assert request.get_header("Range") == "bytes=0-262143"
        else:
            assert not request.has_header("Range")
        return self.responses[url]


@pytest.mark.parametrize("fault", ["ignored", "offset", "short", "encoded", "redirect", "truncated"])
def test_range_faults_fail_closed_without_unbounded_reads(resources, monkeypatch, fault):
    opener = _Opener(resources)
    alias = "feasibility_checker_cnf"
    response = opener.responses[custodian.SOURCE_URLS[alias]]
    if fault == "ignored":
        response.status = 200
    elif fault == "offset":
        response.headers["Content-Range"] = "bytes 1-999/1000"
    elif fault == "short":
        response.headers["Content-Range"] = "bytes 0-15/9999999"
    elif fault == "encoded":
        response.headers["Content-Encoding"] = "gzip"
    elif fault == "redirect":
        response.url = "https://invalid.example/rawSecret"
    elif fault == "truncated":
        response.truncate(3)
    monkeypatch.setattr(custodian, "build_opener", lambda handler: opener)
    sources = custodian.fetch_pinned_sources()
    assert alias not in sources and response.closed
    assert response.reads == ([len(resources[alias])] if fault == "truncated" else [])
    inventory = custodian.evaluate_admission_inventory(sources)
    assert inventory["custodian_status"] == custodian.INCOMPLETE
    assert b"rawSecret" not in _dump(inventory)


def test_full_range_reads_never_probe_an_extra_byte(resources, monkeypatch):
    opener = _Opener(resources)
    for alias in ("scoring_cnf", "cacm_extra"):
        limit = custodian._PREFIX_LIMITS[alias]
        url = custodian.SOURCE_URLS[alias]
        response = _Response(url, bytes(limit + 1), limit)
        response.headers = {"Content-Range": f"bytes 0-{limit - 1}/{limit + 500}"}
        opener.responses[url] = response
    monkeypatch.setattr(custodian, "build_opener", lambda handler: opener)
    sources = custodian.fetch_pinned_sources()
    for alias in ("scoring_cnf", "cacm_extra"):
        limit = custodian._PREFIX_LIMITS[alias]
        assert len(sources[alias].data) == limit and sources[alias].total_bytes == limit + 500
        assert opener.responses[custodian.SOURCE_URLS[alias]].reads == [limit]


def test_existing_output_is_rejected_before_http():
    with pytest.raises(SystemExit, match="2"):
        custodian.main(["--output", __file__])


@pytest.mark.parametrize("one_shot", [True, False])
def test_cli_exact_fixed_order_canonical_bytes_and_detached_signature(
        resources, monkeypatch, capsys, one_shot):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

    opener = _Opener(resources)
    monkeypatch.setattr(custodian, "build_opener", lambda handler: opener)
    output = io.BytesIO()
    path = Path("mocked-output-never-written.json")
    signing_key = Path("memory-only-synthetic-key")
    real_open = Path.open

    def mocked_open(self, mode="r", *args, **kwargs):
        if self == path:
            assert mode == "xb"
            return output
        if self == signing_key:
            assert mode == "rb"
            return io.BytesIO(bytes(range(32)))
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", mocked_open)
    monkeypatch.setattr(output, "close", lambda: None)
    args = ["--output", str(path)]
    if not one_shot:
        args.extend(["--signing-key", str(signing_key)])
    assert custodian.main(args) == 0
    assert opener.urls == list(custodian.SOURCE_URLS.values())
    assert opener.urls[:2] == [f"{custodian.SATFC_RAW_BASE}/LICENSE",
                               f"{custodian.SATFC_RAW_BASE}/satfc/src/dist/license.txt"]
    assert [url.split("/")[-1] for url in opener.urls[8:]] == [
        "cacm_results.csv", "extra_cacm_problem_info.csv", "cacm_cnfs.tar.gz",
        "feasibility_checker.csv", "feasibility_checker_cnfs.tar.gz",
        "multiple_stages.csv", "multiple_stages_cnfs.tar.gz", "scoring.csv", "scoring_cnfs.tar.gz"]
    assert all(url.startswith("https://raw.githubusercontent.com/newmanne/SATFC/"
                              "13d57ca964a0f255550d654e5c567a5953e4791c/") for url in opener.urls[:8])
    assert all(r.closed for r in opener.responses.values())
    payload = output.getvalue()
    assert payload == _dump(custodian.evaluate_admission_inventory(resources))
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["one_shot_key"] is one_shot
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(receipt["public_key_hex"]))
    public.verify(bytes.fromhex(receipt["signature_hex"]), payload)
    if not one_shot:
        expected = Ed25519PrivateKey.from_private_bytes(bytes(range(32))).public_key()
        expected.verify(bytes.fromhex(receipt["signature_hex"]), payload)
