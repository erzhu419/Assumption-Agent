"""Offline checks for the outcome-blind Turn 14 Arena A metadata custodian."""

import io
import json
import os
import signal
import socket
import time
import urllib.request
from copy import deepcopy
from datetime import datetime, timedelta
from fractions import Fraction
from hashlib import sha256
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from hegel_dual.stage0 import arena_a_v3_metadata_custodian as custodian


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("The custodian tests must stay offline")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(urllib.request, "build_opener", deny)
    monkeypatch.setattr(custodian, "build_opener", deny)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _reject_after_rehash(receipt):
    body = {k: v for k, v in receipt.items() if k != "body_sha256"}
    receipt["body_sha256"] = sha256(_canonical(body)).hexdigest()
    with pytest.raises(ValueError):
        custodian.verify_export_sanitization(receipt)


_ZENODO = "https://zenodo.org/api/records/"
_GITHUB = "https://raw.githubusercontent.com/buds-lab/building-data-genome-project-2/"
_URLS = {
    "eidc": "https://catalogue.ceh.ac.uk/documents/9a46d428-958f-4ac1-86eb-94eee70c0955",
    "bdg2": _ZENODO + "3887306",
    "bdg2_v1_license": _GITHUB + "v1.0/LICENSE",
    "bdg2_master_license": _GITHUB + "master/LICENSE",
    "pvdaq": "https://data.openei.org/submissions/4568",
    "matr": "https://data.matr.io/1/projects/5c48dd2bc625d700019f3204",
    "battery_faq": "https://batteryarchive.org/faq.html",
    "ukds_info": "https://doc.ukdataservice.ac.uk/doc/9050/mrdoc/UKDA/UKDA_Study_9050_Information.htm",
    "ukds_catalog": "https://datacatalogue.ukdataservice.ac.uk/studies/study/9050",
    "epa_airdata": "https://aqs.epa.gov/aqsweb/airdata/download_files.html",
    "epa_rights": "https://www.epa.gov/outdoor-air-quality-data/"
                  "do-i-need-request-permission-use-monitoring-data-and-graphics-airdata",
    "uscrn": "https://www.ncei.noaa.gov/access/crn/overview.html",
    "stations": "https://www.ncei.noaa.gov/pub/data/uscrn/products/stations.tsv",
    "noaa_rights": "https://library.noaa.gov/blogs/news-research-highlights/question-of-the-quarter-noaacopyright",
    "quant": _ZENODO + "10775692",
    "care_v6": _ZENODO + "15846963",
    "kelmarsh": _ZENODO + "16807551",
    "penmanshiel": _ZENODO + "16807304",
    "hill_of_towie": _ZENODO + "22662930",
    "aurn": "https://www.gov.uk/guidance/air-pollution-monitoring-automatic-urban-and-rural-network-aurn",
    "defra_rights": "https://uk-air.defra.gov.uk/data/gis-licences",
    "pangaea": "https://doi.pangaea.de/10.1594/PANGAEA.894885",
    "ucar": "https://data.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-for-large-sample-studies",
    "engie": "https://opendata-renewables.engie.com/",
    "xjtu": "https://biaowang.tech/xjtu-sy-bearing-datasets/",
    "pcoe": "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/"
            "pcoe-data-set-repository/",
}


def test_exact_frozen_endpoints():
    pins = custodian.PINNED_CATALOG_ENDPOINTS
    assert {name: pin["url"] for name, pin in pins.items()} == _URLS
    assert {name for entry in custodian.CATALOG.values() for name in entry.sources} == set(_URLS)
    for name, url in _URLS.items():
        pin = pins[name]
        assert pin["method"] == "GET" and 0 < pin["max_bytes"] <= 512 * 1024
        expected = ({"text/plain", "text/csv", "text/tab-separated-values"} if name == "stations" else
                    {"application/json"} if url.startswith(_ZENODO) else
                    {"text/plain"} if url.startswith(_GITHUB) else {"text/html"})
        assert set(pin["content_types"]) == expected
        with pytest.raises(TypeError):
            pin["url"] = "https://example.invalid/"
    with pytest.raises(TypeError):
        pins["extra"] = pins["eidc"]


@pytest.mark.parametrize("suffix", [
    ".zip", ".tar", ".tgz", ".gz", ".parquet", ".hdf5", ".mat", ".nc", ".csv", ".html",
    "?download=1", "/observations", "/%2e%2e/series%2Ezip",
])
def test_forged_policy_refused_before_building_opener(monkeypatch, suffix):
    pins = {name: dict(pin) for name, pin in custodian.PINNED_CATALOG_ENDPOINTS.items()}
    pins["quant"]["url"] += suffix
    monkeypatch.setattr(custodian, "PINNED_CATALOG_ENDPOINTS", pins)
    with pytest.raises(ValueError):
        dict(custodian.fetch_pinned_sources(time.monotonic() + 30))


@pytest.mark.parametrize("fault", [
    None, "redirect", "http_error", "location", "partial", "compressed", "attachment", "missing_mime",
    "csv", "duplicate_length", "excess_length", "ambiguous_transfer", "unknown_oversize", "short", "gzip",
])
def test_transport_reads_only_bounded_pinned_metadata(monkeypatch, fault):
    by_url = {url: name for name, url in _URLS.items()}
    responses = {}
    target = _URLS["quant"] + "/files/measurements.zip/content"
    limit = 512 * 1024

    def fake_open(request, timeout):
        url = request.full_url
        name = by_url[url]
        assert name not in responses and request.get_method() == "GET" and 0 < timeout <= 30
        assert request.get_header("Accept-encoding") == "identity" and request.get_header("Range") is None
        error = fault if name == "quant" else None

        class Response(io.BytesIO):
            status = 200

            def geturl(self):
                return target if error == "redirect" else url

            def read(self, size=-1):
                assert error in (None, "unknown_oversize", "short", "gzip")
                assert 0 < size <= limit - self.tell()
                return super().read(size)

        raw = b"x" * (limit + 1) if error == "unknown_oversize" else b"\x1f\x8b" if error == "gzip" else b"{}"
        response = responses[name] = Response(raw)
        mime = "text/csv" if name == "stations" else custodian.PINNED_CATALOG_ENDPOINTS[name]["content_types"][0]
        headers = response.headers = {"Content-Type": mime + "; charset=utf-8", "Content-Length": "2"}
        if error == "http_error":
            raise HTTPError(url, 302, "redirect", {"Location": target}, response)
        if error == "missing_mime":
            del headers["Content-Type"]
        if error == "unknown_oversize":
            del headers["Content-Length"]
        headers.update({
            "location": {"Location": target},
            "partial": {"Content-Range": "bytes 0-1/99"},
            "compressed": {"Content-Encoding": "gzip"},
            "attachment": {"Content-Disposition": "attachment; filename*=UTF-8''data%2Ecsv"},
            "csv": {"Content-Type": "text/csv"},
            "duplicate_length": {"content-length": "2"},
            "excess_length": {"Content-Length": str(limit + 1)},
            "ambiguous_transfer": {"Transfer-Encoding": "chunked"},
            "short": {"Content-Length": "3"},
        }.get(error, {}))
        return response

    def fake_opener(handler):
        for url in (target, _URLS["stations"] + "/observations.csv"):
            assert handler.redirect_request(None, None, 302, "", {}, url) is None
        return SimpleNamespace(open=fake_open)

    monkeypatch.setattr(custodian, "build_opener", fake_opener)
    fetched = dict(custodian.fetch_pinned_sources(time.monotonic() + 30))
    assert fetched == {name: None if fault and name == "quant" else b"{}" for name in _URLS}
    assert responses.keys() == _URLS.keys() and all(response.closed for response in responses.values())


@pytest.mark.parametrize("location", [
    "workflow/key", "stage0_k0/key", "stage0_k0_v2/key", "raw_cache/key", "data.csv", "data.zip",
    "data.parquet", "data.hdf5", "data.mat", "data.nc", "symlink", "hardlink", "directory", "short", "long",
])
def test_reject_unsafe_key_before_fetch(tmp_path, monkeypatch, location):
    key = tmp_path / location
    key.parent.mkdir(parents=True, exist_ok=True)
    if location in ("symlink", "hardlink"):
        target = tmp_path / "target.key"
        target.write_bytes(bytes(32))
        if location == "symlink":
            key.symlink_to(target)
        else:
            key.hardlink_to(target)
    elif location == "directory":
        key.mkdir()
    else:
        key.write_bytes(bytes({"short": 31, "long": 33}.get(location, 32)))
    monkeypatch.setattr(custodian, "fetch_pinned_sources", lambda deadline: pytest.fail("fetch reached"))
    output = tmp_path / "receipt"
    with pytest.raises(ValueError):
        custodian.main(["--output", str(output), "--signing-key", str(key)])
    assert not output.exists()


@pytest.mark.parametrize("substitute", [False, True])
def test_operator_key_nofollow_and_descriptor_identity(tmp_path, monkeypatch, substitute):
    key, other = tmp_path / "operator.key", tmp_path / "other.key"
    key.write_bytes(bytes(32))
    other.write_bytes(bytes(range(32)))
    original = os.open
    flags_seen = []

    def checked_open(name, flags, *args, **kwargs):
        flags_seen.append(flags)
        return original(other if substitute else name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", checked_open)
    if substitute:
        with pytest.raises(ValueError):
            custodian._read_signing_key(key)
    else:
        assert custodian._read_signing_key(key) == bytes(32)
    assert len(flags_seen) == 1 and flags_seen[0] & os.O_NOFOLLOW


@pytest.mark.parametrize("seconds", ["-1", "180.01", "nan", "inf"])
def test_cli_rejects_invalid_timeouts_before_fetch(tmp_path, seconds):
    with pytest.raises(SystemExit):
        custodian.main(["--output", str(tmp_path / "receipt"), "--timeout-seconds", seconds])


@pytest.mark.parametrize("one_shot", [False, True])
def test_cli_signs_exact_canonical_bytes(tmp_path, monkeypatch, capsys, one_shot):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

    previous = signal.getsignal(signal.SIGALRM)

    def acquire(deadline):
        assert signal.getsignal(signal.SIGALRM) is not previous
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 180
        documents = {
            "ukds_info": b"<p>Data licence: Open Government Licence v2.0</p>",
            "quant": _canonical({"id": 10775692, "metadata": {
                "license": {"id": "cc-by-4.0"}, "description": "Systems co-located in three UK cities.",
            }}),
        }
        return iter((name, documents.get(name)) for name in _URLS)

    monkeypatch.setattr(custodian, "fetch_pinned_sources", acquire)
    output, signature, key = tmp_path / "receipt.json", tmp_path / "signature.json", tmp_path / "operator.key"
    args = ["--output", str(output), "--timeout-seconds", "180"]
    if not one_shot:
        key.write_bytes(bytes(range(32)))
        args += ["--signature-output", str(signature), "--signing-key", str(key)]
    assert custodian.main(args) == 0
    assert signal.getsignal(signal.SIGALRM) is previous and signal.getitimer(signal.ITIMER_REAL)[0] == 0
    payload = output.read_bytes()
    receipt = json.loads(payload)
    assert receipt["disposition"] == "STOP_OPTIMISTIC_UPPER_BOUND_BELOW_8"
    assert _canonical(receipt) == payload == custodian.canonical_json(receipt)
    custodian.verify_export_sanitization(receipt)
    detached = json.loads(capsys.readouterr().out if one_shot else signature.read_bytes())
    assert set(detached) == {"algorithm", "receipt_sha256", "public_key_hex", "signature_hex", "one_shot_key"}
    assert detached["algorithm"] == "Ed25519" and detached["one_shot_key"] is one_shot
    assert detached["receipt_sha256"] == sha256(payload).hexdigest()
    public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(detached["public_key_hex"]))
    signed = bytes.fromhex(detached["signature_hex"])
    public.verify(signed, payload)
    if not one_shot:
        assert signature.read_bytes() == _canonical(detached)
        Ed25519PrivateKey.from_private_bytes(key.read_bytes()).public_key().verify(signed, payload)
    with pytest.raises(InvalidSignature):
        public.verify(signed, payload + b"\n")
    with pytest.raises(SystemExit):
        custodian.main(args)
    assert output.read_bytes() == payload


_ORDER = (
    "P1_CAMELS_GB", "P2_BDG2", "P3_NREL_PVDAQ", "P4_MIT_BATTERY", "P5_UK_EOH",
    "P6_EPA_AQS", "P7_NOAA_USCRN", "P8A_QUANT", "P8B_CARE_FED", "R1_UK_AURN",
    "R2A_CAMELS_CL", "R2B_CAMELS_US", "R3_WIND_FED_ALT", "R4_BEARINGS",
)
_ZERO = (
    "response_files_downloaded", "measurement_archives_opened", "covariate_series_read",
    "outcome_summaries_parsed", "v1_4_or_v2_0_views_opened", "k0_census_runs", "live_llm_calls",
    "candidates_added_outside_catalog", "sites_split_below_parent",
)
_STOP = "STOP_OPTIMISTIC_UPPER_BOUND_BELOW_8"
_HOLD = "HOLD_UNRESOLVED_METADATA_OR_RIGHTS"
_PASS = "METADATA_FEASIBILITY_CANDIDATE_FOR_GLOBAL_GRAPH_AUDIT"
_INCONCLUSIVE = "INCONCLUSIVE_FETCH_OR_TIMEOUT"
_UNKNOWN = "CONFLICTING_OR_UNRESOLVED_LICENSE"

_UKDS_HEADING = (
    b'<h2>Energy Systems Catapult. (2024). <i>Electrification of Heat Demonstration Project: '
    b'Heat Pump Performance Cleansed Data, 2020-2023</i>. [data collection]. <i>2nd Edition. </i>'
    b'UK Data Service. SN: 9050, <a href="http://doi.org/10.5255/UKDA-SN-9050-2">'
    b'DOI: http://doi.org/10.5255/UKDA-SN-9050-2</a>. Contains public sector information licensed under the '
    b'<a href="http://www.nationalarchives.gov.uk/doc/open-government-licence/version/2.0">'
    b'Open Government Licence v2.0</a></h2>'
)
_QUANT_DESCRIPTION = (
    "The QUANT dataset embodies a thorough initiative to assess the performance of commercial air quality "
    "sensors relative to reference measurements over three years (December 2019 to October 2022), "
    "across three UK urban sites: London, Manchester, and York."
)


def _zenodo(alias, description="", license_id="cc-by-4.0", **metadata):
    record = int(_URLS[alias].rsplit("/", 1)[1])
    return _canonical(dict(
        id=record, doi=f"10.5281/zenodo.{record}",
        metadata=dict(license={"id": license_id}, description=description, title="DO_NOT_PUBLISH",
                      creators=[{"name": "HIDDEN_CREATOR"}], **metadata),
        files=[{"key": "response_FAILURE_97.csv", "size": 1200}],
    ))


def _stations(n, divisions=True):
    text = "WBAN\tSTATE\tLOCATION" + ("\tCLIMATE_DIVISION" if divisions else "")
    for i in range(n):
        text += f"\n{i + 10}\tCA\tPRIVATE_LOCATION" + (f"\t{i + 1}" if divisions else "")
    return text.encode("ascii")


@pytest.fixture
def catalog():
    return {
        "eidc": b"<p>License: OGL v3.0</p><p>671 catchments in 98 hydrometric drainage regions.</p>",
        "bdg2": _zenodo("bdg2"), "bdg2_v1_license": b"MIT License\n",
        "bdg2_master_license": b"Attribution-ShareAlike 4.0 International",
        "pvdaq": b'<meta name="dc.license" content="CC BY 4.0"><p>PV Fleet research has 1,000 systems</p>',
        "matr": b"<p>Release license: CC BY 4.0</p><p>124 commercial LFP cells</p>",
        "battery_faq": b"<title>Paper license: OGL v2.0</title>",
        "ukds_info": b'<p>Study 9050</p><p>Data licence: Open Government Licence v2.0</p>',
        "ukds_catalog": b"<p>742 residential heat pumps across 3 regions</p>",
        "epa_airdata": b"<p>Site metadata</p><p>Monitor metadata</p><a href='unused.zip'>DO_NOT_PUBLISH</a>",
        "epa_rights": b"<p>Monitoring data are in the public domain.</p>",
        "uscrn": b"<p>USCRN data are produced by NOAA.</p>", "stations": _stations(114),
        "noaa_rights": b"<p>Federal works are in the public domain.</p>",
        "quant": _zenodo("quant", "Sensors co-located with reference analysers in three UK cities. "
                         "Reference streams licensed under OGL v3.0."),
        "care_v6": _zenodo("care_v6", license_id="cc-by-sa-4.0"),
        "kelmarsh": _zenodo("kelmarsh"), "penmanshiel": _zenodo("penmanshiel"),
        "hill_of_towie": _zenodo("hill_of_towie"), "engie": b"<p>Terms unresolved</p>",
        "aurn": b"<p>200 monitoring sites</p>", "defra_rights": b"<p>Data licence: OGL v3.0</p>",
        "pangaea": b"<p>License: CC BY 4.0</p><p>516 catchments</p>",
        "ucar": b"<p>Data license: Public Domain</p><p>671 catchments across 18 HUC-02 regions.</p>",
        "xjtu": b"<p>License: CC BY 4.0</p><p>15 bearings</p>", "pcoe": b"<p>17 bearings</p>",
    }


def _rows(receipt):
    return {row["candidate_id"]: row for row in receipt["candidates"]}


def test_exact_design_and_priority():
    assert custodian.CATALOG_ORDER == _ORDER
    groups = {c: () for c in _ORDER}
    groups[_ORDER[7]] = ("P8_INDUSTRIAL_SENSOR",)
    groups[_ORDER[8]] = ("P8_INDUSTRIAL_SENSOR", "WIND_SCADA_FEDERATION")
    groups[_ORDER[10]] = groups[_ORDER[11]] = ("R2_HYDROLOGY_RESERVE",)
    groups[_ORDER[12]] = ("WIND_SCADA_FEDERATION",)
    assert custodian.EXCLUSIVE_GROUPS == groups
    assert custodian.K_MIN == 8
    assert custodian.CONFIRMATION_PLAN == custodian.design.CostPlan(25, 1, 2)
    assert custodian.POSITION_FLOORS == (44, 55, 40, 51, 40, 51, 40, 51)
    assert (custodian.MIN_COMPONENTS, custodian.TOTAL_COMPONENTS) == (40, 372)
    assert custodian.MAX_WALL_SECONDS == 180.0


@pytest.mark.parametrize(("indices", "count"), [
    ((7, 8), 1), ((8, 12), 1), ((10, 11), 1), ((7, 8, 12), 2), ((7, 12), 2),
    ((10, 10, 11, 7, 8, 12), 3), (range(14), 12),
])
def test_overlapping_exclusivity_is_not_a_physical_lineage(indices, count):
    candidates = [_ORDER[i] for i in indices]
    assert custodian.lineage_upper_bound(candidates) == count
    assert custodian.lineage_upper_bound(reversed(candidates)) == count


def test_first_cheap_impossibility_certificate(catalog, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Seven lineages cannot trigger project selection")

    monkeypatch.setattr(custodian.design, "audit_v3_portfolio_design", forbidden)
    monkeypatch.setattr(custodian.design, "verify_six_pool_allocation_witness", forbidden)
    receipt = custodian.evaluate_metadata_inventory(catalog)
    custodian.verify_export_sanitization(json.loads(_canonical(receipt)))
    rows = _rows(receipt)
    assert tuple(rows) == _ORDER
    assert receipt["disposition"] == _STOP
    assert receipt["optimistic_possible_lineages_count"] == 7
    assert receipt["certified_metadata_ready_lineages_count"] == 0
    assert receipt["optimistic_possible_candidates"] == [_ORDER[i] for i in (0, 2, 3, 5, 6, 9, 10, 11)]
    assert receipt["exclusive_group_conflicts"] == {
        "R2_HYDROLOGY_RESERVE": {"reason": "EXCLUSIVE_GROUP_CONFLICT", "alternatives": list(_ORDER[10:12])}}
    for i, limit in ((1, 19), (7, 3), (8, 6), (12, 6), (13, 32)):
        row = rows[_ORDER[i]]
        assert row["optimistic_component_upper_bound"] == limit
        assert "BELOW_40_COMPONENT_FLOOR" in row["optimistic_exclusion_reasons"]
    assert rows[_ORDER[4]]["optimistic_exclusion_reasons"] == ["INELIGIBLE_LICENSE"]
    assert rows[_ORDER[4]]["license_status"] == "BLOCKED_INELIGIBLE_LICENSE"
    assert rows[_ORDER[1]]["license_status"] == _UNKNOWN
    assert rows[_ORDER[8]]["license_status"] == "ELIGIBLE"
    assert rows[_ORDER[12]]["license_status"] == rows[_ORDER[13]]["license_status"] == _UNKNOWN
    assert rows[_ORDER[10]]["license_status"] == rows[_ORDER[11]]["license_status"] == "ELIGIBLE"
    assert receipt["prohibited_actions_confirmed_zero"] == dict.fromkeys(_ZERO, 0)
    assert receipt["global_graph_audit"] == "NOT_RUN"


def test_ukds_heading_and_quant_deployment_stop_at_seven_lineages(catalog):
    catalog["ukds_info"] = _UKDS_HEADING
    catalog["quant"] = _zenodo("quant", _QUANT_DESCRIPTION)
    receipt = custodian.evaluate_metadata_inventory(catalog)
    custodian.verify_export_sanitization(receipt)
    assert receipt["disposition"] == _STOP
    assert receipt["optimistic_possible_lineages_count"] == 7
    rows = _rows(receipt)
    for candidate, limit in (("P2_BDG2", 19), ("P8B_CARE_FED", 6),
                             ("R3_WIND_FED_ALT", 6), ("R4_BEARINGS", 32)):
        assert rows[candidate]["optimistic_component_upper_bound"] == limit
    assert rows["P5_UK_EOH"]["license_status"] == "BLOCKED_INELIGIBLE_LICENSE"
    quant = rows["P8A_QUANT"]
    assert quant["optimistic_component_upper_bound"] == 3
    assert quant["optimistic_exclusion_reasons"] == [
        "BELOW_40_COMPONENT_FLOOR", "COMMON_SHOCK_COLLAPSE_BELOW_40"]
    assert receipt["prohibited_actions_confirmed_zero"] == dict.fromkeys(_ZERO, 0)
    assert b"Catapult" not in _canonical(receipt) and b"Manchester" not in _canonical(receipt)


@pytest.mark.parametrize("alias", ["ukds_info", "ukds_catalog"])
def test_ukds_public_sector_grant_uri_and_text(alias):
    for raw in (_UKDS_HEADING, _UKDS_HEADING.replace(b"Open Government Licence v2.0", b"grant"),
                _UKDS_HEADING.replace(b"/version/2.0", b"/plain")):
        assert custodian._observe(alias, raw)["license_codes"] == ["OGL_V2_0"]
    conflict = _UKDS_HEADING.replace(b"v2.0", b"v3.0")
    assert custodian._observe(alias, conflict)["license_codes"] == ["OGL_V2_0", "OGL_V3_0"]


@pytest.mark.parametrize("prefix", [
    b"The study is released under the", b"This collection is distributed under the",
    b"Public-sector information is available under the", b"The data are licensed under the",
])
def test_ukds_scoped_grant_verbs(prefix):
    raw = b"<p>" + prefix + b" <a>Open Government Licence v3.0</a></p>"
    assert custodian._observe("ukds_catalog", raw)["license_codes"] == ["OGL_V3_0"]


@pytest.mark.parametrize("prefix", [
    b"Contains public sector information not licensed under the",
    b"Except for public sector information licensed under the",
    b"Other public sector information available under the",
    b"An article distributed under the", b"Released under the",
])
def test_ukds_unscoped_or_negated_public_sector_grant(prefix):
    raw = _UKDS_HEADING.replace(b"Contains public sector information licensed under the", prefix)
    assert custodian._observe("ukds_info", raw)["license_codes"] == []


@pytest.mark.parametrize("description", [
    _QUANT_DESCRIPTION, "Sensors deployed across 3 British urban sites.",
    "Three UK cities with reference monitors.", "Reference instruments at three sites.",
    "Co-located in three UK cities.", "Colocated at 3 urban sites.",
])
def test_quant_deployment_phrasing(description):
    assert custodian._observe("quant", _zenodo("quant", description))["markers"] == ["THREE_CITY_COLOCATION"]


@pytest.mark.parametrize("description", [
    "Not deployed across three UK urban sites.", "A subset was deployed across three UK urban sites.",
    "Deployed across more than three UK urban sites.", "Deployed across at least 3 British cities.",
    "Deployed across three UK urban sites and four other locations.",
    "Sensors across three UK urban sites. Additional sites were added.",
    "Sensors across three UK urban sites. Other UK sites also participated.",
    "Sensors outside three UK urban sites used reference measurements.",
    "Sensors across three UK urban sites. The deployment expanded to four UK urban sites.",
    "Not deployed across three UK urban sites. Reference monitors in three UK urban sites.",
])
def test_quant_uncertain_deployment_keeps_eighth_slot(catalog, description):
    catalog["quant"] = _zenodo("quant", description)
    receipt = custodian.evaluate_metadata_inventory(catalog)
    assert "SCOPE_UNRESOLVED" in receipt["source_observations"]["quant"]["markers"]
    assert _rows(receipt)["P8A_QUANT"]["optimistic_component_upper_bound"] is None
    assert receipt["disposition"] == _HOLD


def test_quant_site_mention_without_deployment_is_insufficient():
    raw = _zenodo("quant", "Reference measurements were reviewed. Three UK urban sites were proposed.")
    assert custodian._observe("quant", raw)["markers"] == []


def test_p5_fetch_unavailable_remains_possible(catalog):
    del catalog["ukds_info"]
    receipt = custodian.evaluate_metadata_inventory(catalog)
    assert receipt["disposition"] == _HOLD
    assert receipt["optimistic_possible_lineages_count"] == 8
    assert receipt["certified_metadata_ready_lineages_count"] < 8
    assert _ORDER[4] in receipt["optimistic_possible_candidates"]
    assert "FETCH_UNAVAILABLE" in receipt["unresolved_blockers"][_ORDER[4]]
    assert "LICENSE_UNRESOLVED" in receipt["unresolved_blockers"][_ORDER[4]]
    assert not _rows(receipt)[_ORDER[4]]["optimistic_exclusion_reasons"]


def test_p5_requires_documented_shocks_or_scoped_licence(catalog):
    catalog["ukds_info"] = b"<footer>License: OGL v2.0</footer><p>742 installations across 3 regions</p>"
    assert custodian.evaluate_metadata_inventory(catalog)["disposition"] == _HOLD
    catalog["ukds_info"] += b"<p>Three shared regional cold-snap blocks.</p>"
    receipt = custodian.evaluate_metadata_inventory(catalog)
    assert receipt["disposition"] == _STOP
    assert "COMMON_SHOCK_COLLAPSE_BELOW_40" in _rows(receipt)[_ORDER[4]]["optimistic_exclusion_reasons"]


@pytest.mark.parametrize("term, expected", [
    ("OGL v2.0", "BLOCKED_INELIGIBLE_LICENSE"), ("CC BY-NC 4.0", "BLOCKED_INELIGIBLE_LICENSE"),
    ("CC BY-ND 4.0", "BLOCKED_INELIGIBLE_LICENSE"), ("MIT", "BLOCKED_INELIGIBLE_LICENSE"),
    ("OGL v3.0", "ELIGIBLE"), ("CC BY 4.0", "ELIGIBLE"), ("CC BY-SA 4.0", "ELIGIBLE"),
    ("Public Domain", "ELIGIBLE"), ("CC BY 3.0", _UNKNOWN), ("not CC BY 4.0", _UNKNOWN),
])
def test_closed_rights_codes(term, expected):
    receipt = custodian.evaluate_metadata_inventory({"ukds_info": f"<p>Data licence: {term}</p>".encode()})
    assert _rows(receipt)[_ORDER[4]]["license_status"] == expected


def test_conflicting_terms_cannot_certify_a_block(catalog):
    catalog["ukds_catalog"] += b'<p>Data licence: <a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/">grant</a></p>'
    receipt = custodian.evaluate_metadata_inventory(catalog)
    assert _rows(receipt)[_ORDER[4]]["license_status"] == _UNKNOWN
    assert receipt["disposition"] == _HOLD


@pytest.mark.parametrize("identifier, code", [
    ("OGL-UK-3.0", "OGL_V3_0"), ("OGL-UK-2.0", "OGL_V2_0"),
    ("CC-BY-4.0", "CC_BY_4_0"), ("CC-BY-SA-4.0", "CC_BY_SA_4_0"),
])
def test_spdx_license_identifiers_and_urls(identifier, code):
    assert custodian._term(identifier) == code
    assert custodian._term("https://spdx.org/licenses/" + identifier) == code
    assert custodian._term("https://example.invalid/licenses/" + identifier) == "UNKNOWN"


def _json_ld(value):
    return b'<script type="application/ld+json">' + _canonical(value) + b'</script>'


def test_eidc_dataset_license_and_unversioned_anchor():
    uri = "https://spdx.org/licenses/OGL-UK-3.0"
    raw = _json_ld({"@graph": [
        {"@type": "Dataset", "license": {"@id": uri}, "description": "PRIVATE_DESCRIPTION",
         "distribution": {"license": "MIT", "contentUrl": "unused.zip"}},
        {"@id": uri, "@type": "CreativeWork", "name": "Open Government Licence v3",
         "alternateName": "OGL-UK-3.0",
         "sameAs": "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"},
        {"@type": "Article", "license": "OGL-UK-2.0"},
    ]}) + (b'<a rel="license" href="https://eidc.ac.uk/licences/ogl/plain">'
           b'This dataset is available under the terms of the Open Government Licence</a>')
    receipt = custodian.evaluate_metadata_inventory({"eidc": raw})
    assert receipt["source_observations"]["eidc"]["license_codes"] == ["OGL_V3_0"]
    assert _rows(receipt)["P1_CAMELS_GB"]["license_status"] == "ELIGIBLE"
    for token in (b"PRIVATE_DESCRIPTION", b"unused.zip", b"spdx.org", b"Open Government Licence"):
        assert token not in _canonical(receipt)
    unknown = raw + b'<meta name="dcterms.license" content="Unknown license">'
    assert custodian._observe("eidc", unknown)["license_codes"] == ["OGL_V3_0", "UNKNOWN"]


@pytest.mark.parametrize("text, codes", [
    (b"License: Open Government Licence", ["OGL_V3_0"]),
    (b"Open Government Licence v2.0", ["OGL_V2_0", "OGL_V3_0"]),
    (b"CC BY 3.0", ["OGL_V3_0", "UNKNOWN"]),
])
def test_eidc_rel_license_preserves_explicit_conflicts(text, codes):
    raw = (_json_ld({"@type": "Dataset", "license": "OGL-UK-3.0"})
           + b'<a rel="license" href="/plain">' + text + b'</a>')
    assert custodian._observe("eidc", raw)["license_codes"] == codes


@pytest.mark.parametrize("grant, codes", [
    ("OGL-UK-2.0", ["OGL_V2_0"]),
    ({"name": "Open Government Licence v3"}, ["OGL_V3_0"]),
    ({"sameAs": "https://creativecommons.org/licenses/by/4.0/"}, ["CC_BY_4_0"]),
    ({"@id": "OGL-UK-3.0", "name": "OGL v2.0"}, ["OGL_V2_0", "OGL_V3_0"]),
    (["CC-BY-SA-4.0", "CC BY 3.0"], ["CC_BY_SA_4_0", "UNKNOWN"]),
])
def test_json_ld_top_level_dataset_license(grant, codes):
    raw = _json_ld({"@type": "https://schema.org/Dataset", "license": grant})
    assert custodian._observe("eidc", raw)["license_codes"] == codes


def test_json_ld_ignores_malformed_and_unrelated_grants():
    raw = (b'<script type="application/ld+json">{"@type":"Dataset","license":"MIT",}</script>'
           b'<script type="application/ld+json">{"@type":"Dataset","license":"MIT","license":"MIT"}</script>'
           + _json_ld({"license": "MIT", "subject": {"@type": "Dataset", "license": "OGL-UK-2.0"}})
           + b'<footer>' + _json_ld({"@type": "Dataset", "license": "MIT"}) + b'</footer>'
           + b'<meta name="DC.license" content="CC BY 4.0">')
    assert custodian._observe("eidc", raw)["license_codes"] == ["CC_BY_4_0"]


def test_pangaea_only_open_access_dc_rights_is_neutral():
    raw = (b'<meta name="DCTERMS.license" scheme="DCTERMS.URI" '
           b'content="https://creativecommons.org/licenses/by/4.0/" />'
           b'<meta name="DC.rights" scheme="DCTERMS.URI" content="info:eu-repo/semantics/openAccess" />')
    assert custodian._observe("pangaea", raw)["license_codes"] == ["CC_BY_4_0"]
    for other in (raw.replace(b"openAccess", b"restrictedAccess"), raw.replace(b"DC.rights", b"DC.license"),
                  raw.replace(b"info:eu-repo/semantics/openAccess", b"Unknown terms")):
        assert custodian._observe("pangaea", other)["license_codes"] == ["CC_BY_4_0", "UNKNOWN"]


def test_bdg2_unported_license_preserves_three_way_conflict(catalog):
    catalog["bdg2_master_license"] = b"Attribution-ShareAlike 4.0 Unported\n\nLicense text"
    receipt = custodian.evaluate_metadata_inventory(catalog)
    docs = receipt["source_observations"]
    assert docs["bdg2"]["license_codes"] == ["CC_BY_4_0"]
    assert docs["bdg2_v1_license"]["license_codes"] == ["MIT"]
    assert docs["bdg2_master_license"]["license_codes"] == ["CC_BY_SA_4_0"]
    assert _rows(receipt)["P2_BDG2"]["license_status"] == _UNKNOWN


@pytest.mark.parametrize("header", [
    b"<th>License</th>", b"<th>License<span>:</span></th>\n<!-- field -->",
    b'<th><a href="/help">License</a></th>',
])
def test_ucar_license_table_cell(header):
    cell = b'<td><pre><code> Creative Commons Attribution 4.0 International License. </code></pre></td>'
    raw = b"<tr>" + header + cell + b"</tr>"
    assert custodian._observe("ucar", raw)["license_codes"] == ["CC_BY_4_0"]
    for unrelated in (b"<footer>" + raw + b"</footer>", b"<tr><th>Article</th>" + cell + b"</tr>",
                      b"<tr><th>License</th><td></td>" + cell + b"</tr>"):
        assert custodian._observe("ucar", unrelated)["license_codes"] == []


@pytest.mark.parametrize("bad", [
    b"{}", b'{"id":1,"metadata":{}}', b'{"id":10775692,"id":10775692,"metadata":{}}',
    _zenodo("bdg2", "Co-located in three UK cities"), _zenodo("quant", "Not co-located in three UK cities"),
    _zenodo("quant", "City counts are unavailable"), _zenodo("quant", "Co-located in at least 3 UK cities."),
    _zenodo("quant", "Co-located in three UK cities and elsewhere."),
    _zenodo("quant", "A subset was co-located in three UK cities."),
], ids=["empty", "wrong-id", "duplicate", "wrong-release", "negation", "unknown", "minimum", "elsewhere", "subset"])
def test_unverified_quant_cannot_remove_eighth_slot(catalog, bad):
    catalog["quant"] = bad
    receipt = custodian.evaluate_metadata_inventory(catalog)
    assert receipt["disposition"] == _HOLD
    assert _rows(receipt)[_ORDER[7]]["optimistic_component_upper_bound"] is None


def test_no_credit_from_scale_or_historical_exposure(catalog):
    receipt = custodian.evaluate_metadata_inventory(catalog)
    rows = _rows(receipt)
    assert rows[_ORDER[0]]["optimistic_component_upper_bound"] == 671
    assert rows[_ORDER[0]]["separate_metadata_status"] == "METADATA_BUNDLED_OR_UNRESOLVED"
    assert rows[_ORDER[2]]["optimistic_component_upper_bound"] is None
    assert rows[_ORDER[3]]["optimistic_component_upper_bound"] == 124
    assert rows[_ORDER[11]]["optimistic_component_upper_bound"] == 671
    assert receipt["source_observations"]["ucar"]["counts"]["huc02"] == 18
    assert all(r["certified_component_upper_bound"] is None for r in rows.values())


def test_station_cluster_count_and_missing_division_fallback():
    raw = _stations(40, False) + b"\n10\tCA\tPRIVATE_LOCATION\n90\tAK\tNorth\n91\tHI\tSouth"
    receipt = custodian.evaluate_metadata_inventory({"stations": raw})
    assert receipt["source_observations"]["stations"]["counts"] == dict(
        contiguous=40, alaska=1, hawaii=1, states=3, climate_divisions=None)
    row = _rows(receipt)[_ORDER[6]]
    assert row["optimistic_component_upper_bound"] == 42
    assert row["separate_metadata_status"] == "SEPARATE_METADATA_VERIFIED"
    assert not row["optimistic_exclusion_reasons"]
    raw = _stations(37) + b"\n93\tCA\tOther\t01"
    assert _rows(custodian.evaluate_metadata_inventory({"stations": raw}))[_ORDER[6]]["optimistic_component_upper_bound"] is None
    raw += b"".join(f"\n{i}\tCA\tOther\t01".encode() for i in range(100, 180))
    raw += b"\n900\tAK\tNorth\t01\n901\tHI\tSouth\t01"
    receipt = custodian.evaluate_metadata_inventory({"stations": raw})
    row = _rows(receipt)[_ORDER[6]]
    assert row["optimistic_component_upper_bound"] == 39
    assert "COMMON_SHOCK_COLLAPSE_BELOW_40" in row["optimistic_exclusion_reasons"]
    raw += b"\n93\tAK\tAlias\t01"
    row = _rows(custodian.evaluate_metadata_inventory({"stations": raw}))[_ORDER[6]]
    assert row["optimistic_component_upper_bound"] is None


def test_noaa_station_tsv_uses_wban_and_filters_countries():
    raw = (b"WBAN\tCOUNTRY\tSTATE\tLOCATION\tVECTOR\tNAME\tLATITUDE\tLONGITUDE\tELEVATION\tSTATUS\t"
           b"COMMISSIONING\tCLOSING\tOPERATION\tPAIRING\tNETWORK\tSTATION_ID\n")
    for wban, country, state, status, station in (
        ("1", "US", "CA", "Commissioned", "a"), ("1", "US", "CA", "Experimental", "b"),
        ("2", " us ", "AK", "Non-comissioned", "c"), ("3", "US", "HI", "Test-site", "d"),
        ("4", "CA", "AB", "Test-site", "e"), ("5", "RS", "ZZ", "Experimental", "f"),
        ("6", "US", "PR", "Commissioned", "g"),
    ):
        raw += f"{wban}\t{country}\t{state}\tPRIVATE_LOCATION\t\t\t\t\t\t{status}\t\t\t\t\t\t{station}\n".encode()
    response = io.BytesIO(raw)
    response.status = 200
    response.geturl = lambda: _URLS["stations"]
    response.headers = {"Content-Type": "text/tab-separated-values", "Content-Length": str(len(raw))}
    receipt = custodian.evaluate_metadata_inventory({"stations": custodian._read_document(response, "stations")})
    assert receipt["source_observations"]["stations"]["counts"] == dict(
        contiguous=1, alaska=1, hawaii=1, states=3, climate_divisions=None)
    assert b"PRIVATE_LOCATION" not in _canonical(receipt)


def test_noaa_station_identifier_fallbacks():
    raw = b"STATION_NUMBER\tSTATION_ID\tSTATE\n1\tA\tCA\n1\tB\tCA"
    assert custodian._station_counts(raw)["contiguous"] == 2
    assert custodian._station_counts(b"STATION_NUMBER\tSTATE\n1\tCA")["contiguous"] == 1


@pytest.mark.parametrize("raw", [
    b"WBAN\tWBAN\tSTATION_ID\tSTATE\n1\t2\t3\tCA",
    b"COUNTRY\tSTATE\tWBAN\nUS\tZZ\t1",
    b"COUNTRY\tSTATE\tWBAN\nUS\tCA\t1\nCA\tAB",
    b"COUNTRY\tSTATE\tWBAN\nCA\tAB\t1",
    b"COUNTRY\tSTATE\tWBAN\n",
    b"WBAN\tSTATION_ID\tSTATE\n1\tA\tCA\n1\tB\tAK",
    b"STATION_NUMBER\tSTATION_ID\tSTATE\n1\tA\tCA\n2\tA\tAK",
])
def test_noaa_station_tsv_still_rejects_invalid_tables(raw):
    assert custodian._observe("stations", raw)["status"] == "REJECTED_METADATA"


def test_exact_one_paid_probe_sensitivity():
    twelve, eleven = custodian.power_sensitivity()
    assert twelve["j"] == eleven["j"] == 20
    assert (twelve["usable_probes"], eleven["usable_probes"]) == (12, 11)
    a, b = [Fraction(case["numerator"], case["denominator"]) for case in (twelve, eleven)]
    assert a == Fraction(228651008, 244140625) and b == Fraction(8613888, 9765625)
    assert round(float(a * 100), 4) == 93.6555 and round(float(b * 100), 4) == 88.2062
    assert twelve["passes_90_percent"] and not eleven["passes_90_percent"]


def test_never_export_free_text_or_remote_file_list(catalog):
    catalog["pvdaq"] += b"<script>failure='ALARM_LABEL'</script><p>OUTCOME_SCORE</p>"
    receipt = custodian.evaluate_metadata_inventory(catalog)
    payload = _canonical(receipt)
    for token in (b"PRIVATE_LOCATION", b"DO_NOT_PUBLISH", b"HIDDEN_CREATOR", b"FAILURE", b".csv",
                  b"unused.zip", b"OUTCOME_SCORE", b"ALARM_LABEL", b"analysers", b"heat pumps"):
        assert token not in payload
    for alias, raw in catalog.items():
        assert receipt["source_observations"][alias]["sha256"] == sha256(raw).hexdigest()
    body = {k: v for k, v in receipt.items() if k != "body_sha256"}
    assert receipt["body_sha256"] == sha256(_canonical(body)).hexdigest()


@pytest.mark.parametrize("inputs", [
    {"unknown": b"x"}, {"quant": b"PK\x03\x04anything"}, {"stations": b"x" * (512 * 1024 + 1)},
    {"stations": "/path/to/file"}, {"quant": b"\x89HDF"}, {"ukds_info": b""},
])
def test_invalid_offline_source_refused(inputs):
    with pytest.raises(ValueError):
        custodian.evaluate_metadata_inventory(inputs)


@pytest.mark.parametrize("key", _ZERO)
def test_rehashed_counters_must_be_exact_integer_zero(catalog, key):
    receipt = custodian.evaluate_metadata_inventory(catalog)
    receipt["prohibited_actions_confirmed_zero"][key] = False
    _reject_after_rehash(receipt)


@pytest.mark.parametrize("path, value", [
    (("optimistic_possible_lineages_count",), 8), (("certified_metadata_ready_lineages_count",), 8),
    (("disposition",), _PASS), (("global_graph_audit",), "VERIFIED"), (("position_floors", 0), 40),
    (("candidates", 1, "optimistic_component_upper_bound"), 400),
    (("candidates", 4, "license_status"), "ELIGIBLE"),
    (("candidates", 7, "optimistic_exclusion_reasons"), []),
    (("candidates", 10, "exclusive_groups"), []), (("candidates", 0, "candidate_id"), "NEW"),
    (("source_observations", "ukds_info", "license_codes"), ["OGL_V3_0"]),
    (("source_observations", "quant", "private_title"), "sensitive"),
    (("source_observations", "stations", "counts", "states"), True),
    (("source_observations", "matr", "sha256"), "F" * 64),
    (("timed_out",), True), (("timeout_seconds",), 0.0), (("clock_basis",), "UTC"),
    (("elapsed_seconds",), -1.0), (("iid_power_sensitivity", 1, "passes_90_percent"), True),
])
def test_rehash_cannot_bypass_replay(catalog, path, value):
    receipt = custodian.evaluate_metadata_inventory(catalog)
    target = receipt
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    _reject_after_rehash(receipt)


def test_clock_and_alarm_consistency(monkeypatch, catalog):
    result = custodian.evaluate_metadata_inventory(catalog, max_wall_seconds=0)
    assert result["timed_out"] and result["disposition"] == _INCONCLUSIVE
    receipt = custodian.evaluate_metadata_inventory(catalog)
    finish = datetime.fromisoformat(receipt["finished_at_utc"])
    receipt["finished_at_utc"] = (finish + timedelta(microseconds=1)).isoformat(timespec="microseconds")
    _reject_after_rehash(receipt)
    previous = signal.getsignal(signal.SIGALRM)

    def interrupt(deadline):
        signal.raise_signal(signal.SIGALRM)

    monkeypatch.setattr(custodian, "fetch_pinned_sources", interrupt)
    result = custodian._run(None, 20, live=True)
    assert result["disposition"] == _INCONCLUSIVE and result["timed_out"]
    assert signal.getsignal(signal.SIGALRM) is previous and signal.getitimer(signal.ITIMER_REAL)[0] == 0



def _digest(token):
    return sha256(token.encode()).hexdigest()


def _inventory(alias, n):
    parents = []
    for i in range(n):
        label = f"private-{alias}-{i}"
        parent = dict(id=label, source=alias, owner=alias + "-owner", provenance_sha256=_digest(label),
                      start_day=2 * i, end_day=2 * i, core_rows=[label + "-a"], challenge_rows=[label + "-b"],
                      links={k: [label] for k in sorted(custodian.design.EDGE_REASONS)})
        if alias in {"eidc", "pangaea", "ucar"}:
            parent["drainage"] = label
        if alias == "eidc":
            parent["non_v2_provenance_sha256"] = _digest(label + "-independent-registry")
        parents.append(parent)
    return dict(parents=parents, coverage_sha256=_digest(alias), calibration_required=alias == "pvdaq",
                lag_embargo_days=int(alias in {"matr", "quant", "xjtu"}), funded_probes=12)


def _attach(catalog, alias, inventory):
    if _URLS[alias].startswith(_ZENODO):
        obj = json.loads(catalog[alias])
        obj["metadata"]["parent_catalog"] = inventory
        catalog[alias] = _canonical(obj)
    else:
        catalog[alias] = (catalog[alias].split(b"<script")[0]
                          + b'<script type="application/json" id="parent-catalog">'
                          + _canonical(inventory) + b"</script>")


@pytest.fixture
def roster(catalog):
    # Both R2 releases have independently sufficient metadata. Only one can count.
    catalog["ukds_info"] = b"<p>Data licence: OGL v3.0</p>"
    for name in ("eidc", "pvdaq", "matr", "ukds_info", "epa_airdata", "uscrn", "aurn", "pangaea", "ucar"):
        _attach(catalog, name, _inventory(name, 56))
    for name in ("bdg2", "quant", "care_v6", "engie", "xjtu"):
        _attach(catalog, name, _inventory(name, 1))
    return catalog


def test_full_blinded_roster_closure_power_and_replay(roster, monkeypatch):
    actual = custodian.design.verify_six_pool_allocation_witness
    checked = set()

    def inspect(spec, assignment, floors, *, projects):
        assert tuple(p.project_id for p in projects) == _ORDER
        assert spec.exclusive_groups == custodian.EXCLUSIVE_GROUPS[spec.project_id]
        if spec.project_id == "P3_NREL_PVDAQ":
            assert "calibration" in assignment.pools
        checked.add(spec.project_id)
        return actual(spec, assignment, floors, projects=projects)

    monkeypatch.setattr(custodian.design, "verify_six_pool_allocation_witness", inspect)
    receipt = custodian.evaluate_metadata_inventory(roster)
    assert receipt["disposition"] == _PASS
    assert receipt["global_graph_audit"] == "VERIFIED"
    assert receipt["certified_metadata_ready_lineages_count"] == 8
    assert len(receipt["certified_metadata_ready_candidates"]) == 9
    assert len(checked) == 8 and _ORDER[10] in checked and _ORDER[11] not in checked
    assert b"private-" not in _canonical(receipt)
    custodian.verify_export_sanitization(json.loads(_canonical(receipt)))
    altered = deepcopy(receipt)
    altered["source_observations"]["pvdaq"]["inventory"]["parents"][0]["owner"] = "private-owner"
    _reject_after_rehash(altered)


def test_one_missing_probe_at_last_position_holds(roster):
    for name in ("pangaea", "ucar"):
        inventory = _inventory(name, 56)
        inventory["funded_probes"] = 11
        _attach(roster, name, inventory)
    result = custodian.evaluate_metadata_inventory(roster)
    assert result["certified_metadata_ready_lineages_count"] == 8
    assert result["global_graph_audit"] == "FUNDED_POWER_UNVERIFIED"
    assert result["disposition"] == _HOLD


@pytest.mark.parametrize("problem", [
    "omitted_reserve", "prior_exposure_unknown", "calibration_shortfall", "shared_drainage",
    "rejected_bridge", "missing_edge_type", "aliased_rows", "no_funding", "failed_witness",
])
def test_global_graph_fail_closed(roster, problem, monkeypatch):
    if problem == "omitted_reserve":
        del roster["engie"]
    elif problem == "prior_exposure_unknown":
        inventory = _inventory("eidc", 56)
        del inventory["parents"][0]["non_v2_provenance_sha256"]
        _attach(roster, "eidc", inventory)
    elif problem == "calibration_shortfall":
        _attach(roster, "pvdaq", _inventory("pvdaq", 55))
    elif problem == "shared_drainage":
        for name in ("pangaea", "ucar"):
            inventory = _inventory(name, 56)
            inventory["parents"][0]["drainage"] = "private-eidc-0"
            _attach(roster, name, inventory)
    elif problem == "rejected_bridge":
        inventory = _inventory("bdg2", 1)
        inventory["parents"][0]["links"]["physical_site_or_farm"] = ["private-eidc-0", "private-matr-0"]
        _attach(roster, "bdg2", inventory)
    elif problem == "failed_witness":
        monkeypatch.setattr(custodian.design, "verify_six_pool_allocation_witness", lambda *a, **k: False)
    else:
        inventory = _inventory("matr", 56)
        if problem == "aliased_rows":
            inventory["parents"][0]["core_rows"] = ["private-eidc-0-a"]
        elif problem == "missing_edge_type":
            del inventory["parents"][0]["links"]["duplicate_record"]
        else:
            del inventory["funded_probes"]
        _attach(roster, "matr", inventory)
    receipt = custodian.evaluate_metadata_inventory(roster)
    assert receipt["disposition"] == _HOLD
    assert receipt["global_graph_audit"] != "VERIFIED"
    if problem in {"shared_drainage", "rejected_bridge"}:
        assert receipt["certified_metadata_ready_lineages_count"] == 7
        assert receipt["global_graph_audit"] == "SHARED_PROJECT_LINEAGE"



@pytest.mark.parametrize("unscoped", [
    b'<a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/">OGL v2.0</a>',
    b'<p>These data are not available under <a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/">OGL v2.0</a></p>',
    b'<meta name="citation_license" content="OGL v2.0">',
    b'<p>Paper licence: OGL v2.0</p><footer>Data licence: OGL v2.0</footer>',
])
def test_unrelated_license_links_cannot_change_theorem(catalog, unscoped):
    catalog["ukds_info"] = unscoped
    result = custodian.evaluate_metadata_inventory(catalog)
    assert _rows(result)[_ORDER[4]]["license_status"] == _UNKNOWN
    assert result["disposition"] == _HOLD


def test_scoped_access_condition_link(catalog):
    catalog["ukds_info"] = (b'<p>The data are available under the '
                            b'<a href="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/">'
                            b'Open Government Licence</a></p>')
    assert custodian.evaluate_metadata_inventory(catalog)["disposition"] == _STOP


def test_api_projection_skips_unreviewed_values(catalog, monkeypatch):
    original = custodian._json

    def check(raw):
        assert all(token not in raw for token in (b"FAILURE", b"DO_NOT_PUBLISH", b"HIDDEN_CREATOR"))
        return original(raw)

    monkeypatch.setattr(custodian, "_json", check)
    assert custodian.evaluate_metadata_inventory(catalog)["disposition"] == _STOP


def test_unapproved_array_claim_cannot_remove_the_three_city_cap(catalog):
    inventory = _inventory("quant", 55)
    catalog["quant"] = _zenodo("quant", "Independent arrays co-located in 3 cities.",
                                parent_catalog=inventory)
    receipt = custodian.evaluate_metadata_inventory(catalog)
    assert receipt["disposition"] == _STOP
    inventory["separation_sha256"] = _digest("approved conditioning and independent deployment proof")
    _attach(catalog, "quant", inventory)
    assert custodian.evaluate_metadata_inventory(catalog)["disposition"] == _HOLD
    for p in inventory["parents"]:
        p["links"]["common_shock_block"] = ["one shared site"]
    _attach(catalog, "quant", inventory)
    assert custodian.evaluate_metadata_inventory(catalog)["disposition"] == _STOP


@pytest.mark.parametrize("pivotal", [True, False])
def test_alarm_preserves_completed_facts(catalog, monkeypatch, pivotal):
    def stalled(deadline):
        yield "ukds_info", catalog["ukds_info"]
        if not pivotal:
            yield "quant", catalog["quant"]
        signal.raise_signal(signal.SIGALRM)

    monkeypatch.setattr(custodian, "fetch_pinned_sources", stalled)
    receipt = custodian._run(None, 30, live=True)
    assert receipt["timed_out"]
    assert receipt["source_observations"]["ukds_info"]["license_codes"] == ["OGL_V2_0"]
    assert receipt["disposition"] == (_INCONCLUSIVE if pivotal else _STOP)
    custodian.verify_export_sanitization(receipt)


def test_missing_endpoints_never_supply_positive_evidence():
    result = custodian.evaluate_metadata_inventory({})
    assert result["disposition"] == _INCONCLUSIVE
    assert result["optimistic_possible_lineages_count"] == 9
    assert result["certified_metadata_ready_lineages_count"] == 0
    assert all(r["license_status"] == "FETCH_UNAVAILABLE" for r in result["candidates"])


def test_only_submitted_open_pvdaq_systems_count(catalog):
    catalog["pvdaq"] += b"<p>62 open PVDAQ systems</p>"
    row = _rows(custodian.evaluate_metadata_inventory(catalog))[_ORDER[2]]
    assert row["optimistic_component_upper_bound"] == 62
    assert row["certified_component_upper_bound"] is None


def test_opaque_evidence_cannot_smuggle_text_even_if_both_hashes_are_recomputed(catalog):
    receipt = custodian.evaluate_metadata_inventory(catalog)
    receipt["source_observations"]["quant"]["markers"] = ["RAW_REMOTE_OUTCOME"]
    evidence = {k: receipt[k] for k in ("source_observations", "ordered_clock_sha256")}
    receipt["evidence_sha256"] = sha256(_canonical(evidence)).hexdigest()
    _reject_after_rehash(receipt)



@pytest.mark.parametrize("magic", [b"PK\x03\x04", b"\x1f\x8b", b"\x89HDF", b"PAR1", b"MATLAB "])
def test_mislabeled_binary_response_stops_at_prefix(magic):
    raw = magic + b"X" * 2048
    response = io.BytesIO(raw)
    response.status = 200
    response.geturl = lambda: _URLS["ukds_info"]
    response.headers = {"Content-Type": "text/html", "Content-Length": str(len(raw))}
    with pytest.raises(ValueError):
        custodian._read_document(response, "ukds_info")
    assert response.tell() <= 512


def test_byte_ceiling_is_inclusive_only_for_known_length():
    raw = b" " * (512 * 1024)
    response = io.BytesIO(raw)
    response.status = 200
    response.geturl = lambda: _URLS["ukds_info"]
    response.headers = {"Content-Type": "text/html", "Content-Length": str(len(raw))}
    assert custodian._read_document(response, "ukds_info") == raw
    response.seek(0)
    del response.headers["Content-Length"]
    with pytest.raises(ValueError):
        custodian._read_document(response, "ukds_info")
    assert response.tell() == len(raw)


def test_small_structural_bound_precedes_even_graph_construction(monkeypatch, catalog):
    _attach(catalog, "pvdaq", _inventory("pvdaq", 56))
    monkeypatch.setattr(custodian, "_roster", lambda *args: pytest.fail("graph reached after STOP"))
    assert custodian.evaluate_metadata_inventory(catalog)["disposition"] == _STOP


def test_shared_campaign_tightens_preliminary_bound(catalog):
    catalog["ukds_info"] = b"<p>Data licence: OGL v3.0</p>"
    inv = _inventory("pvdaq", 55)
    for parent in inv["parents"]:
        parent["links"]["acquisition_campaign"] = ["one campaign"]
    _attach(catalog, "pvdaq", inv)
    receipt = custodian.evaluate_metadata_inventory(catalog)
    assert receipt["disposition"] == _STOP
    assert _rows(receipt)[_ORDER[2]]["optimistic_component_upper_bound"] == 1


def test_agency_and_constituent_rights_require_independent_support(catalog):
    catalog["uscrn"] = b"<p>General overview</p>"
    catalog["defra_rights"] += b"<p>Subject to third-party exclusions</p>"
    catalog["care_v6"] = _zenodo("care_v6", license_id="cc-by-nc-4.0")
    rows = _rows(custodian.evaluate_metadata_inventory(catalog))
    assert rows[_ORDER[6]]["license_status"] == rows[_ORDER[9]]["license_status"] == _UNKNOWN
    assert rows[_ORDER[8]]["license_status"] == rows[_ORDER[12]]["license_status"] == "BLOCKED_INELIGIBLE_LICENSE"


def test_transport_timeout_prevents_pivotal_evidence(monkeypatch, catalog):
    aliases = {url: name for name, url in _URLS.items()}

    def fake_open(request, timeout):
        name = aliases[request.full_url]
        if name == "quant":
            raise TimeoutError("PRIVATE_TIMEOUT")
        raw = catalog[name]
        response = io.BytesIO(raw)
        response.status = 200
        response.geturl = lambda: request.full_url
        mime = custodian.PINNED_CATALOG_ENDPOINTS[name]["content_types"][0]
        response.headers = {"Content-Type": mime, "Content-Length": str(len(raw))}
        return response

    monkeypatch.setattr(custodian, "build_opener", lambda handler: SimpleNamespace(open=fake_open))
    receipt = custodian._run(None, 60, live=True)
    assert receipt["timed_out"] and receipt["disposition"] == _INCONCLUSIVE
    assert receipt["source_observations"]["quant"] == {"status": "TIMEOUT"}
    assert b"PRIVATE_TIMEOUT" not in _canonical(receipt)

