"""Offline CUDF inventory tests using in-memory fixtures and public documentation excerpts."""

import io
import json
import signal
import socket
import time
import zlib
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from hegel_dual.stage0 import arena_b_v22_cudf_inventory as inventory


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("The inventory tests must stay offline")

    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(inventory, "build_opener", deny)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def _reject_after_rehash(receipt):
    body = {k: v for k, v in receipt.items() if k != "body_sha256"}
    receipt["body_sha256"] = sha256(_canonical(body)).hexdigest()
    with pytest.raises(ValueError):
        inventory.verify_export_sanitization(receipt)


_RECORD = "https://zenodo.org/api/records/3556644"
_ARCHIVE = _RECORD + "/files/data.mancoosi.org.tgz/content"
_SITE = "https://www.mancoosi.org"
_PINS = {
    "zenodo_record_json": ("GET", _RECORD, 256),
    "zenodo_archive_head": ("HEAD", _ARCHIVE, 0),
    "deliverable_d53_pdf": ("GET", _SITE + "/reports/d5.3.pdf", 2048),
    "spec_tr3_pdf": ("GET", _SITE + "/reports/tr3.pdf", 2048),
    "cudf_primer_html": ("GET", _SITE + "/cudf/primer/", 256),
    "cudf_portal_html": ("GET", _SITE + "/cudf/", 256),
    "misc_index_html": ("GET", _SITE + "/misc/", 256),
    **{f"misc_{year}_html": ("GET", f"{_SITE}/misc-{year}/", 256) for year in range(2010, 2013)},
    "libcudf_copying": ("GET", "https://gitlab.com/irill/cudf/-/raw/master/COPYING", 64),
    "legacy_debian_dudf": ("HEAD", "http://mancoosi.debian.net/dudf/list", 0),
    "legacy_misc2012_zack": ("HEAD", "http://mancoosi.org/~zack/misc-2012/", 0),
}


def test_exact_allowlist():
    assert inventory.PINNED_SOURCES.keys() == _PINS.keys()
    for name, pin in inventory.PINNED_SOURCES.items():
        method, url, kib = _PINS[name]
        assert (pin["method"], pin["url"], pin["max_bytes"]) == (method, url, kib * 1024)
        assert "/results/" not in url
        if method == "GET":
            assert not any(ext in url for ext in (".cudf", ".dudf", ".bz2", ".tgz"))


@pytest.mark.parametrize("url", [
    *[f"{_SITE}/misc-{year}/results/" for year in range(2010, 2013)],
    _SITE + "/test.cudf", _SITE + "/test.cudf.bz2", _SITE + "/test.dudf", _ARCHIVE,
    _SITE + "/cudf/?file=scoreboard", _SITE + ".example.org/cudf/",
])
def test_reject_forged_get_before_any_request(monkeypatch, url):
    forged = {k: dict(v) for k, v in inventory.PINNED_SOURCES.items()}
    forged["misc_2012_html"]["url"] = url
    monkeypatch.setattr(inventory, "PINNED_SOURCES", forged)
    with pytest.raises(ValueError):
        inventory.fetch_pinned_sources(time.monotonic() + 30)


@pytest.mark.parametrize("fault", [
    None, "redirect", "compressed", "partial", "oversize", "excess_length", "truncated", "http_error",
    "archive_disposition", "unexpected_type", "ambiguous_length", "encoded_transfer", "gzip_magic",
])
def test_http_boundaries_and_zero_head_reads(bundle, monkeypatch, fault):
    sources, heads = bundle
    by_url = {url: name for name, (_, url, _) in _PINS.items()}
    responses = {}

    def fake_open(request, timeout):
        url = request.full_url
        name = by_url[url]
        method, _, kib = _PINS[name]
        assert name not in responses and 0 < timeout <= 30
        assert request.get_method() == method
        assert request.get_header("Accept-encoding") == "identity"
        assert request.get_header("Range") is None
        error = fault if name == "zenodo_record_json" else None
        limit = kib * 1024

        class Response(io.BytesIO):
            status = 200

            def geturl(self):
                return _SITE + "/misc-2012/results/" if error == "redirect" else url

            def read(self, size=-1):
                assert method == "GET", "No HEAD body may be read"
                assert error not in ("redirect", "compressed", "partial", "excess_length", "http_error",
                                     "archive_disposition", "unexpected_type", "ambiguous_length", "encoded_transfer")
                assert 0 < size <= limit + 1 - self.tell()
                return super().read(size)

        data = sources.get(name, b"")
        if error == "gzip_magic":
            data = b"\x1f\x8b" + data
        response = responses[name] = Response(b"x" * (limit + 2) if error == "oversize" else data)
        if method == "HEAD":
            response.headers = heads[name]["headers"].copy()
        else:
            mime = {"pdf": "application/pdf", "json": "application/json", "html": "text/html"}
            response.headers = {"Content-Length": str(len(data)),
                                "Content-Type": mime.get(name.split("_")[-1], "text/plain")}
            if error == "compressed":
                response.headers["Content-Encoding"] = "gzip"
            elif error == "archive_disposition":
                response.headers["Content-Disposition"] = 'attachment; filename="data.mancoosi.org.tgz"'
            elif error == "unexpected_type":
                response.headers["Content-Type"] = "application/octet-stream"
            elif error == "ambiguous_length":
                response.headers["content-length"] = "15"
            elif error == "encoded_transfer":
                response.headers["Transfer-Encoding"] = "gzip"
            elif error == "partial":
                response.headers["Content-Range"] = "bytes 0-8/99"
            elif error == "excess_length":
                response.headers["Content-Length"] = str(limit + 1)
            elif error == "oversize":
                del response.headers["Content-Length"]
            elif error == "truncated":
                response.truncate(len(data) - 1)
            elif error == "http_error":
                raise HTTPError(url, 403, "forbidden", response.headers, response)
        return response

    def fake_opener(handler):
        assert handler.redirect_request(None, None, 302, "", {}, _ARCHIVE) is None
        return SimpleNamespace(open=fake_open)

    monkeypatch.setattr(inventory, "build_opener", fake_opener)
    fetched, observed_heads = inventory.fetch_pinned_sources(time.monotonic() + 30)
    assert responses.keys() == _PINS.keys() and all(r.closed for r in responses.values())
    assert fetched == {k: v for k, v in sources.items() if not fault or k != "zenodo_record_json"}
    assert observed_heads.keys() == heads.keys()
    assert observed_heads["zenodo_archive_head"]["status"] == 200


@pytest.mark.parametrize("status", [302, 410])
def test_legacy_dns_and_http_errors_are_informational(bundle, monkeypatch, status):
    sources, heads = bundle
    by_url = {url: name for name, (_, url, _) in _PINS.items()}

    def fake_open(request, timeout):
        url = request.full_url
        name = by_url[url]
        if name == "legacy_debian_dudf":
            raise URLError(socket.gaierror(socket.EAI_NONAME, "private DNS detail"))
        if name == "legacy_misc2012_zack":
            raise HTTPError(url, status, "private HTTP detail", {"Location": _ARCHIVE}, io.BytesIO())
        response = io.BytesIO(sources.get(name, b""))
        response.status = 200
        response.headers = heads[name]["headers"] if name in heads else {}
        response.geturl = lambda: url
        return response

    monkeypatch.setattr(inventory, "build_opener", lambda handler: SimpleNamespace(open=fake_open))
    fetched, observed_heads = inventory.fetch_pinned_sources(time.monotonic() + 30)
    assert observed_heads["legacy_debian_dudf"].get("status") is None
    assert observed_heads["legacy_debian_dudf"]["error"] == "DNS_ERROR"
    assert observed_heads["legacy_misc2012_zack"]["status"] == status
    receipt = inventory.evaluate_cudf_metadata_inventory(fetched, observed_heads)
    assert receipt["disposition"] == "METADATA_VIABLE_PENDING_STREAMING_MANIFEST_AUDIT"
    assert b"private DNS detail" not in _canonical(receipt)
    assert b"private HTTP detail" not in _canonical(receipt)


@pytest.mark.parametrize("one_shot", [False, True])
def test_cli_detached_signature_over_exact_bytes(bundle, monkeypatch, tmp_path, capsys, one_shot):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

    monkeypatch.setattr(inventory, "fetch_pinned_sources", lambda deadline: bundle)
    output = tmp_path / "cudf_metadata_inventory_receipt.json"
    signature = tmp_path / "signature.json"
    key = tmp_path / "operator.key"
    args = ["--output", str(output), "--timeout-seconds", "180"]
    if not one_shot:
        key.write_bytes(bytes(range(32)))
        args += ["--signature-output", str(signature), "--signing-key", str(key)]
    assert inventory.main(args) == 0
    payload = output.read_bytes()
    receipt = json.loads(payload)
    assert receipt["complete"] and not receipt["timed_out"]
    assert receipt["acquisition_mode"] == "PINNED_CLI"
    assert receipt["disposition"] == "METADATA_VIABLE_PENDING_STREAMING_MANIFEST_AUDIT"
    assert payload == _canonical(receipt) == inventory.canonical_json(receipt)
    inventory.verify_export_sanitization(receipt)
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
        inventory.main(args)
    assert output.read_bytes() == payload


@pytest.mark.parametrize("location", [
    "workflow/key", "stage0_k0/key", "stage0_k0_v2/key", "stage0_k0_v21/key", "stage0_k0_v22/key",
    "raw_cache/key", "key.json", "instance.cudf", "instance.cudf.bz2", "instance.dudf",
    "data.mancoosi.org.tgz", "symlink", "hardlink", "oversized", "short", "directory",
])
def test_cli_rejects_unsafe_signing_keys_before_access(tmp_path, monkeypatch, location):
    path = tmp_path / location
    path.parent.mkdir(parents=True, exist_ok=True)
    if location in ("symlink", "hardlink"):
        target = tmp_path / "other.key"
        target.write_bytes(bytes(32))
        if location == "symlink":
            path.symlink_to(target)
        else:
            path.hardlink_to(target)
    elif location == "directory":
        path.mkdir()
    else:
        path.write_bytes(bytes({"oversized": 33, "short": 31}.get(location, 32)))
    monkeypatch.setattr(inventory, "open", lambda *a, **kw: pytest.fail("key opened"), raising=False)
    monkeypatch.setattr(inventory, "fetch_pinned_sources", lambda deadline: pytest.fail("fetch reached"))
    output = tmp_path / "receipt"
    with pytest.raises(ValueError):
        inventory.main(["--output", str(output), "--signing-key", str(path)])
    assert not output.exists()


def test_key_descriptor_must_match_checked_file(tmp_path, monkeypatch):
    path, other = tmp_path / "operator.key", tmp_path / "other.key"
    path.write_bytes(bytes(32))
    other.write_bytes(bytes(range(32)))

    def substitute(name, *args, **kwargs):
        assert name == path
        return open(other, *args, **kwargs)

    monkeypatch.setattr(inventory, "open", substitute, raising=False)
    with pytest.raises(ValueError):
        inventory._read_signing_key(path)


def test_signature_path_already_exists(tmp_path):
    output = tmp_path / "receipt"
    with pytest.raises(SystemExit):
        inventory.main(["--output", str(output), "--signature-output", __file__])
    assert not output.exists()


@pytest.mark.parametrize("seconds", ["-1", "180.01", "nan", "inf"])
def test_invalid_timeouts_refused_before_access(tmp_path, seconds):
    with pytest.raises(ValueError):
        inventory.evaluate_cudf_metadata_inventory({}, {}, max_wall_seconds=float(seconds))
    with pytest.raises(SystemExit):
        inventory.main(["--output", str(tmp_path / "receipt"), "--timeout-seconds", seconds])


def test_monotonic_microseconds_reject_one_microsecond_drift(monkeypatch, bundle):
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz):
            assert tz == timezone.utc
            return started

    ticks = iter((10_000_000_000, 11_234_567_999))
    monkeypatch.setattr(inventory, "datetime", FrozenClock)
    monkeypatch.setattr(inventory, "time", SimpleNamespace(monotonic=lambda: 10.0, monotonic_ns=lambda: next(ticks)))
    receipt = inventory.evaluate_cudf_metadata_inventory(*bundle)
    assert receipt["clock_basis"] == "UTC start plus monotonic elapsed time"
    assert receipt["started_at_utc"] == started.isoformat(timespec="microseconds")
    finished = datetime.fromisoformat(receipt["finished_at_utc"])
    assert (finished - started).total_seconds() == receipt["elapsed_seconds"] == 1.234567
    receipt["finished_at_utc"] = (finished + timedelta(microseconds=1)).isoformat(timespec="microseconds")
    _reject_after_rehash(receipt)


def test_expired_budget_cannot_issue_a_positive_decision(bundle):
    receipt = inventory.evaluate_cudf_metadata_inventory(*bundle, max_wall_seconds=0)
    assert receipt["timed_out"] and not receipt["complete"]
    assert receipt["disposition"] == "INCONCLUSIVE_FETCH_OR_TIMEOUT"
    inventory.verify_export_sanitization(receipt)


@pytest.mark.parametrize("failure", ["alarm", "timeout", "transport"])
def test_cli_fetch_failure_and_alarm_restoration(monkeypatch, tmp_path, failure):
    previous = signal.getsignal(signal.SIGALRM)

    def stalled_fetch(deadline):
        handler = signal.getsignal(signal.SIGALRM)
        assert handler is not previous and 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 180
        if failure == "alarm":
            try:
                handler(signal.SIGALRM, None)
            except OSError:
                pytest.fail("Transport error handling could swallow this alarm")
        raise (TimeoutError if failure == "timeout" else OSError)("private transport detail")

    monkeypatch.setattr(inventory, "fetch_pinned_sources", stalled_fetch)
    path = tmp_path / "receipt"
    assert inventory.main(["--output", str(path)]) == 1
    assert signal.getsignal(signal.SIGALRM) is previous
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert b"private transport detail" not in path.read_bytes()
    receipt = json.loads(path.read_bytes())
    assert receipt["timed_out"] is (failure != "transport")
    assert not receipt["complete"] and receipt["disposition"] == "INCONCLUSIVE_FETCH_OR_TIMEOUT"
    inventory.verify_export_sanitization(receipt)


def _pdf(text, *, compressed=True):
    """Build a single-page PDF with a real cross-reference table, entirely in memory."""
    stream = bytearray(b"BT /F1 8 Tf 12 TL 30 760 Td\n")
    for line in text.splitlines():
        escaped = _escape_pdf_literal(line)
        stream.extend(b"(" + escaped + b") Tj T*\n")
    stream.extend(b"ET")
    payload = zlib.compress(stream) if compressed else bytes(stream)
    encoding = b"/Filter /FlateDecode " if compressed else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1600 800] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< " + encoding + b"/Length " + str(len(payload)).encode() + b" >>\nstream\n"
        + payload + b"\nendstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(pdf)


def _escape_pdf_literal(line):
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)").encode("latin-1")


_D53 = """Mancoosi D5.3. Ubuntu and Caixa Mágica participated in the wider project in 2008.
Between May 2009 and July 2010 we collected 434 authentic community DUDF reports from two distributions: Debian and Mandriva.
Users submitted DUDF reports using a client. The DUDF documents were translated to CUDF.
Synthetic benchmark problems were generated separately for Ubuntu."""
_TR3 = """CUDF 2.0 formal specification. A preamble and package stanza for every package in the complete universe.
The version is a positive integer. Version constraints use =, !=, <, <=, >, >=.
The installed flag is boolean. The depends formula and conflicts list are hard constraints.
The provides property declares virtual packages. The keep enumeration is (version, package, feature, none).
The request specifies install, remove and upgrade."""
_PRIMER = b"""<html><body><h1>CUDF primer</h1><p>A package universe contains all packages.
The request can install, remove or upgrade. Use depends, conflicts and provides.</p></body></html>"""
_SIZE = 17_250_123_456
_MD5 = "0123456789abcdef" * 2
_PENDING = "METADATA_VIABLE_PENDING_STREAMING_MANIFEST_AUDIT"
_INCONCLUSIVE = "INCONCLUSIVE_FETCH_OR_TIMEOUT"
_INCOMPATIBLE = "INCOMPATIBLE_RIGHTS_OR_SEMANTICS"
_ESTABLISHED = "FIVE_INDEPENDENT_LINEAGES_ESTABLISHED"
_SEMANTICS = ("complete_package_universe", "installed_state", "hard_dependencies", "hard_conflicts",
              "virtual_provides", "keep_obligations", "version_ordering_semantics",
              "user_request_install_remove_upgrade", "all_core_cudf_semantics_specified")
_PROHIBITED = ("instance_bodies_read", "cudf_files_parsed", "solution_logs_read", "results_pages_fetched",
               "solver_runs", "transfer_matches_computed", "opportunities_counted", "census_runs",
               "tgz_body_bytes_downloaded", "live_llm_calls")


@pytest.fixture
def bundle():
    record = {
        "doi": "10.5281/zenodo.3556644",
        "metadata": {"title": "Invented Mancoosi archive", "publication_date": "2019-12-01",
                     "creators": [{"name": "Invented Author", "affiliation": "Example"}],
                     "access_right": "open", "license": {"id": "cc-by-4.0"}},
        "files": [{"key": "data.mancoosi.org.tgz", "size": _SIZE, "checksum": "md5:" + _MD5}],
    }
    sources = {
        "zenodo_record_json": _canonical(record),
        "deliverable_d53_pdf": _pdf(_D53),
        "spec_tr3_pdf": _pdf(_TR3),
        "cudf_primer_html": _PRIMER,
        "cudf_portal_html": b'<p>CUDF <a href="https://zenodo.org/record/3556644">archive</a></p>',
        "misc_index_html": b"<p>MISC competitions in 2010, 2011 and 2012.</p>",
        **{f"misc_{year}_html": (f"<h1>MISC {year}</h1><p>Tracks and criteria: paranoid, trendy.</p>"
                                '<a href="results/">hidden</a>').encode() for year in range(2010, 2013)},
        "libcudf_copying": b"GNU LESSER GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007",
    }
    heads = {
        "zenodo_archive_head": {"status": 200, "headers": {"Content-Length": str(_SIZE),
                                "Accept-Ranges": "bytes", "Content-Type": "application/gzip"}},
        "legacy_debian_dudf": {"status": 200, "headers": {}},
        "legacy_misc2012_zack": {"status": 200, "headers": {}},
    }
    return sources, heads


def _evaluate(bundle, expected=_PENDING):
    receipt = inventory.evaluate_cudf_metadata_inventory(*bundle)
    assert receipt["disposition"] == expected
    assert receipt["acquisition_mode"] == "OFFLINE_SUPPLIED"
    assert receipt["prohibited_actions_confirmed_zero"] == dict.fromkeys(_PROHIBITED, 0)
    assert receipt["fcc_remains_primary_while_viable"] is True
    assert receipt["streaming_manifest_scan_authorized"] is False
    body = {k: v for k, v in receipt.items() if k != "body_sha256"}
    assert sha256(_canonical(body)).hexdigest() == receipt["body_sha256"]
    inventory.verify_export_sanitization(json.loads(_canonical(receipt)))
    return receipt


def test_inventory_binds_authority_documents_and_projections(bundle):
    sources, _ = bundle
    receipt = _evaluate(bundle)
    policy = inventory.frozen_policy()
    assert policy["reviewed_git_head"] == "80a1208190a2c90a75e9506fa767da74d1f1cd9c"
    assert policy["portability_successor_git_head"] == "bf7786237ecec99aa437c6a48c8a939c5f48b1c9"
    assert policy["turn13_ruling_sha256"] == "a026fb01e8dbf5bf79aad338268d1e9dfed5efdb67f69e26430a907f9f4ca9b2"
    assert policy["schema_version"] == "hegel_dual.b_v22.cudf_metadata_inventory_receipt.v1"
    assert policy["authorization_scope"] == "TURN13_MANCOOSI_CUDF_OUTCOME_STRIPPED_METADATA_INVENTORY"
    assert policy["reader_sha256"] == sha256(Path(inventory.__file__).read_bytes()).hexdigest()
    assert policy["max_wall_seconds"] == 180.0
    assert receipt["policy_sha256"] == sha256(_canonical(policy)).hexdigest()
    assert all(receipt[k] == v for k, v in policy.items())
    policy["pinned_sources"]["zenodo_archive_head"]["method"] = "GET"
    assert inventory.frozen_policy()["pinned_sources"]["zenodo_archive_head"]["method"] == "HEAD"
    assert receipt["source_digests"] == {
        k: {"file_bytes": len(v), "file_sha256": sha256(v).hexdigest()} for k, v in sources.items()}
    obs = receipt["source_observations"]
    assert obs["zenodo_record_json"] == json.loads(sources["zenodo_record_json"])
    rights = receipt["availability_and_rights"]
    assert rights["doi"] == "10.5281/zenodo.3556644" and rights["open_access"]
    assert rights["archive_license"] == "CC BY 4.0" and rights["libcudf_code_license"] == "LGPL-3.0"
    assert rights["archive_size_bytes"] == _SIZE and rights["archive_md5"] == _MD5
    assert rights["accepts_ranges"] and not rights["byte_range_central_directory_indexing_supported"]
    assert rights["archive_head"] == dict(status=200, error=None, accept_ranges="bytes",
                                         content_length=_SIZE, content_type="application/gzip",
                                         accepts_ranges=True, reachable=True)
    assert rights["monolithic_archive_only"] and not rights["unbundled_file_manifest_available"]
    assert receipt["semantic_recoverability"] == dict.fromkeys(_SEMANTICS, True)
    assert obs["spec_tr3_pdf"]["operators"] == ["=", "!=", "<", "<=", ">", ">="]
    assert obs["cudf_portal_html"]["zenodo_record_referenced"]
    assert obs["misc_index_html"]["editions"] == ["2010", "2011", "2012"]
    for year in range(2010, 2013):
        misc = obs[f"misc_{year}_html"]
        assert misc["editions"] == [str(year)] and misc["tracks_or_criteria_described"]
        assert misc["criteria"] == ["paranoid", "trendy"] and not misc["manifest_link_present"]
    origin = receipt["authenticity_and_provenance"]
    assert origin["real_community_reports_documented"] and origin["generated_benchmark_problems_documented"]
    assert origin["documented_authentic_report_count"] == 434
    assert origin["contributing_distributions"] == ["Debian", "Mandriva"]
    assert origin["prose_only_distributions"] == ["Caixa Mágica", "Ubuntu"]
    assert origin["collection_window_evidence"] == ["2009-05", "2010-07"]
    assert origin["dudf_client_submission_documented"] and origin["dudf_to_cudf_translation_documented"]
    folds = receipt["five_fold_feasibility"]
    assert folds["documented_authentic_distributions_count"] == 2
    assert not folds["five_independent_distribution_lineages_established"]
    assert folds["monolithic_archive_manifest_audit_still_required"]
    assert len(folds["unresolved_fields"]) >= 4 and "Turn 14" in folds["next_review"]


@pytest.mark.parametrize("compressed", [True, False])
def test_bounded_python_pdf_fallback_without_external_tools(monkeypatch, bundle, compressed):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(inventory.subprocess, "run", missing)
    sources, _ = bundle
    sources["deliverable_d53_pdf"] = _pdf(_D53, compressed=compressed)
    sources["spec_tr3_pdf"] = _pdf(_TR3, compressed=compressed)
    receipt = _evaluate(bundle)
    assert receipt["authenticity_and_provenance"]["documented_authentic_report_count"] == 434
    assert receipt["semantic_recoverability"] == dict.fromkeys(_SEMANTICS, True)


def test_flate_expansion_bound(monkeypatch, bundle):
    monkeypatch.setattr(inventory, "_poppler", lambda *args: None)
    monkeypatch.setattr(inventory, "_TEXT", 1024)
    bundle[0]["spec_tr3_pdf"] = _pdf(_TR3 + " " * 5000)
    assert _evaluate(bundle, _INCONCLUSIVE)["missing_required_sources"] == ["spec_tr3_pdf"]


@pytest.mark.parametrize("source,fault", tuple(product(
    ("zenodo_record_json", "deliverable_d53_pdf", "spec_tr3_pdf", "cudf_primer_html"),
    ("missing", "empty", "oversize"),
)))
def test_required_sources_are_mandatory_and_bounded(bundle, source, fault):
    sources, _ = bundle
    if fault == "missing":
        del sources[source]
    else:
        sources[source] = b"" if fault == "empty" else b"x" * (_PINS[source][2] * 1024 + 1)
    receipt = _evaluate(bundle, _INCONCLUSIVE)
    assert not receipt["complete"] and receipt["missing_required_sources"] == [source]


@pytest.mark.parametrize("field,change", [
    ("license", None), ("license", {}), ("license", {"id": "lgpl-3.0"}),
    ("license", {"id": "cc-by-nc-4.0"}), ("access_right", "restricted"), ("access_right", None),
])
def test_only_archive_rights_can_satisfy_the_rights_gate(bundle, field, change):
    sources, _ = bundle
    record = json.loads(sources["zenodo_record_json"])
    if change is None:
        del record["metadata"][field]
    else:
        record["metadata"][field] = change
    sources["zenodo_record_json"] = _canonical(record)
    assert _evaluate(bundle, _INCOMPATIBLE)["availability_and_rights"]["libcudf_code_license"] == "LGPL-3.0"


@pytest.mark.parametrize("omit,flag", [
    ("preamble", "complete_package_universe"), ("package", "complete_package_universe"),
    ("installed", "installed_state"), ("depends", "hard_dependencies"), ("conflicts", "hard_conflicts"),
    ("provides", "virtual_provides"), ("keep", "keep_obligations"), ("none", "keep_obligations"),
    ("feature", "keep_obligations"), ("positive integer", "version_ordering_semantics"),
    ("version", "version_ordering_semantics"), ("request", "user_request_install_remove_upgrade"),
    ("install,", "user_request_install_remove_upgrade"), ("remove", "user_request_install_remove_upgrade"),
    ("upgrade", "user_request_install_remove_upgrade"), ("2.0", "all_core_cudf_semantics_specified"),
    *[(token, "version_ordering_semantics") for token in (" =,", "!=", " <,", "<=", " >,", ">=")],
])
def test_tr3_is_required_even_when_primer_mentions_the_field(bundle, omit, flag):
    bundle[0]["spec_tr3_pdf"] = _pdf(_TR3.replace(omit, "unknown"))
    semantics = _evaluate(bundle, _INCOMPATIBLE)["semantic_recoverability"]
    assert not semantics[flag] and not semantics["all_core_cudf_semantics_specified"]


def test_closure_requires_explicit_documentation(bundle):
    sources, _ = bundle
    sources["spec_tr3_pdf"] = _pdf(_TR3.replace("every package in the complete", "a partial"))
    sources["cudf_primer_html"] = b"<p>A package universe and a request.</p>"
    assert not _evaluate(bundle, _INCOMPATIBLE)["semantic_recoverability"]["complete_package_universe"]


@pytest.mark.parametrize("before,after", [
    ("a positive integer", "not a positive integer"),
    ("are hard constraints", "are unsupported"),
    ("declares virtual packages", "is not specified"),
    ("version, package, feature, none", "package, feature, none"),
    ("version, package, feature, none", "version, feature, none"),
])
def test_negations_and_incomplete_keep_domain_fail_closed(bundle, before, after):
    bundle[0]["spec_tr3_pdf"] = _pdf(_TR3.replace(before, after))
    _evaluate(bundle, _INCOMPATIBLE)


def test_tr3_unspecified_order_and_fulfillment_preserve_defined_fields(bundle):
    spec = _TR3.replace("The keep enumeration is (version, package, feature, none)",
                        "The keep property has as possible values version, package, feature, or none")
    bundle[0]["spec_tr3_pdf"] = _pdf(
        spec + "\nthe order of all other properties in a package description stanza is not specified.\n"
        "note that it is not specified how the requirements of the keep feature have to be fulfilled.")
    assert _evaluate(bundle)["semantic_recoverability"] == dict.fromkeys(_SEMANTICS, True)


@pytest.mark.parametrize("denial,denied", [
    ("keep is not supported", {"keep"}),
    ("depends is undefined", {"depends"}),
    ("depends is not defined", {"depends"}),
    ("conflicts is unsupported", {"conflicts"}),
    ("the specification does not specify keep", {"keep"}),
    ("the keep property is undefined", {"keep"}),
    ("the tools do not provide the upgrade operation", {"upgrade"}),
    ("unsupported field conflicts", {"conflicts"}),
    ("the depends formula and conflicts list are unsupported", {"depends", "conflicts"}),
])
def test_tr3_direct_denials_only_remove_the_denied_fields(bundle, denial, denied):
    bundle[0]["spec_tr3_pdf"] = _pdf(_TR3 + "\nIn a package stanza, " + denial + ".")
    receipt = _evaluate(bundle, _INCOMPATIBLE)
    fields = receipt["source_observations"]["spec_tr3_pdf"]["fields"]
    assert set(fields) == set(inventory._FIELDS) - denied
    assert not receipt["semantic_recoverability"]["all_core_cudf_semantics_specified"]


def test_mathematical_glyphs_survive_text_normalization():
    text = inventory._normalize(_TR3.replace("!=, <, <=, >, >=", "≠, <, ≤, >, ≥"))
    assert inventory._schema(text)["operators"] == ["=", "!=", "<", "<=", ">", ">="]


@pytest.mark.parametrize("prose", [
    "The Mancoosi project mentions Debian and Ubuntu. Users can submit DUDF reports.",
    "No real community DUDF reports were collected from Debian.",
    "Users provided 434 synthetic DUDF reports from five distributions.",
    "We collected 434 community feedback reports from Debian users.",
    "Community requests for Debian are possible. Benchmark problems were generated.",
    "We expect that 434 real user DUDF submissions will be collected.",
    "Zero authentic DUDF reports were submitted by users.",
])
def test_project_mentions_synthetic_or_hypothetical_reports_do_not_establish_authenticity(bundle, prose):
    bundle[0]["deliverable_d53_pdf"] = _pdf(prose)
    receipt = _evaluate(bundle, _INCONCLUSIVE)
    assert receipt["failure_reason"] == "COMMUNITY_ORIGIN_UNRESOLVED"
    origin = receipt["authenticity_and_provenance"]
    assert not origin["real_community_reports_documented"]
    assert origin["contributing_distributions"] == []


def test_d53_section_2_3_user_reports_and_collection_date(bundle):
    bundle[0]["deliverable_d53_pdf"] = _pdf(
        "Mancoosi D5.3. May 9, 2011.\n"
        "the specific goal of workpackage 5 is to to build a data base of problem reports generated "
        "from such user requests to a meta-installer.\n"
        "different vendors have set up the tools and infrastructure to collect upgrade problem reports "
        "from their respective users.\n"
        "follows a general project-wide scheme called dudf (distribution upgradeability description format) "
        "... infrastructure from end-users to distribution editors and the translation from dudf to cudf.\n"
        "2.3 State of the data base.\n"
        "as of february 3, 2011, the data base contains 434 problem reports, coming from caixa magica and debian users.")
    receipt = _evaluate(bundle, _PENDING)
    origin = receipt["authenticity_and_provenance"]
    assert origin["real_community_reports_documented"]
    assert origin["stated_report_counts"] == [434]
    assert origin["documented_authentic_report_count"] == 434
    assert origin["contributing_distributions"] == ["Caixa Mágica", "Debian"]
    assert origin["documented_authentic_distributions_count"] == 2
    assert origin["collection_date_mentions"] == origin["collection_window_evidence"] == ["2011-02-03"]
    assert origin["dudf_client_submission_documented"] and origin["dudf_to_cudf_translation_documented"]
    assert not origin["generated_benchmark_problems_documented"]
    assert not receipt["availability_and_rights"]["unbundled_file_manifest_available"]


@pytest.mark.parametrize("prose,submitted", [
    ("Vendors set up tools and infrastructure to collect upgrade problem reports from their respective users.", True),
    ("DUDF infrastructure from end-users to distribution editors.", True),
    ("Vendors might set up tools to collect upgrade problem reports from users.", False),
    ("There is no DUDF infrastructure from end-users to distribution editors.", False),
    ("Clients could submit DUDF reports.", False),
])
def test_d53_collection_infrastructure_alone_does_not_establish_reports(prose, submitted):
    evidence = inventory._d53(inventory._normalize(prose))
    assert evidence["dudf_client_submission_documented"] is submitted
    assert not evidence["real_community_reports_documented"]


@pytest.mark.parametrize("prose,generated", [
    ("Problem reports generated from user requests.", False),
    ("Synthetic benchmarks.", True),
    ("Artificial problems.", True),
    ("Randomly generated instances.", True),
    ("We generated 500 benchmark problems.", True),
])
def test_d53_distinguishes_user_requests_from_generated_problems(prose, generated):
    evidence = inventory._d53(inventory._normalize(prose))
    assert evidence["generated_benchmark_problems_documented"] is generated
    assert not evidence["real_community_reports_documented"]


def test_d53_collection_dates_preserve_precision_and_reject_impossible_days(bundle):
    bundle[0]["deliverable_d53_pdf"] = _pdf(
        "As of 2012-02-29, the database contains 434 problem reports from Debian users. "
        "The report collection period ran from May 2009 to February 29, 2012. "
        "The report collection period included February 29, 2011 and 2011-04-31.")
    origin = _evaluate(bundle)["authenticity_and_provenance"]
    assert origin["collection_date_mentions"] == ["2009-05", "2012-02-29"]


@pytest.mark.parametrize("value", ["2011-02-29", "2011-2-03", "2011-02-03T00:00:00", "February 3, 2011"])
def test_rehashed_invalid_collection_dates_rejected(clean_receipt, value):
    clean_receipt["source_observations"]["deliverable_d53_pdf"]["collection_date_mentions"] = [value]
    origin = clean_receipt["authenticity_and_provenance"]
    origin["collection_date_mentions"] = origin["collection_window_evidence"] = [value]
    _reject_after_rehash(clean_receipt)


def test_anonymous_distribution_count_is_preserved_without_assigning_names(bundle):
    bundle[0]["deliverable_d53_pdf"] = _pdf(
        "The project partners include Ubuntu and Debian. The community submitted 527 upgrade problem "
        "reports from two different distributions in 2010. We generated 500 benchmark problems.")
    receipt = _evaluate(bundle)
    origin = receipt["authenticity_and_provenance"]
    assert origin["documented_authentic_report_count"] == 527
    assert origin["documented_authentic_distributions_count"] == 2
    assert origin["contributing_distributions"] == [] and origin["prose_only_distributions"] == ["Debian", "Ubuntu"]
    assert origin["collection_window_evidence"] == ["2010"]


def test_conflicting_provenance_totals_remain_unresolved(bundle):
    bundle[0]["deliverable_d53_pdf"] = _pdf(_D53 + " Users submitted 24 DUDF reports from one distribution.")
    receipt = _evaluate(bundle)
    origin = receipt["authenticity_and_provenance"]
    assert origin["documented_authentic_report_count"] is None
    assert origin["documented_authentic_distributions_count"] is None
    assert not origin["distribution_evidence_consistent"]


def _five_distribution_bundle(bundle, *, derivative=False, fault=None):
    """Invent the positive evidence format without consulting any real provenance table."""
    sources, _ = bundle
    distributions = ["Debian", "Mandriva", "Gentoo", "Slackware", "Ubuntu" if derivative else "Arch Linux"]
    record = json.loads(sources["zenodo_record_json"])
    sources["deliverable_d53_pdf"] = _pdf(
        "In 2010 users submitted 5 genuine community DUDF reports from five distributions: "
        + ", ".join(distributions) + ". The DUDF reports were converted to CUDF.")
    columns = ["File", "MD5", "Distribution", "Ancestry", "Origin", "Submitted", "License"]
    rows = [columns]
    for index, distro in enumerate(distributions, 1):
        key = f"example{index}.cudf.bz2"
        md5 = f"{index:032x}" if fault != "duplicate" else "0" * 32
        record["files"].append(dict(key=key, size=1000, checksum="md5:" + md5))
        rows.append([key, md5, distro, "Debian" if distro == "Ubuntu" else distro, "community",
                     f"2010-01-0{index}T12:00:00Z", "cc-by-4.0"])
    if fault == "missing_row":
        rows.pop()
    elif fault == "mismatched_md5":
        rows[1][1] = "a" * 32
    elif fault == "synthetic":
        rows[1][4] = "generated"
    elif fault == "rights":
        rows[1][-1] = "restricted"
    elif fault == "unverified_parent":
        rows[1][3] = "unknown"
    elif fault == "unknown_date":
        rows[1][5] = "2010-02-30T00:00:00Z"
    elif fault == "unmentioned":
        rows[1][2:4] = ["SUSE", "SUSE"]
    elif fault == "archive_rights":
        del record["metadata"]["license"]
    html = '<table id="cudf-provenance">'
    for row in rows:
        html += "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
    if fault != "link_only":
        sources["cudf_portal_html"] += (html + "</table>").encode()
    else:
        sources["cudf_portal_html"] += b'<a href="manifest.csv">Manifest</a>'
    sources["zenodo_record_json"] = _canonical(record)
    return bundle


def test_five_verified_independent_community_lineages(bundle):
    receipt = _evaluate(_five_distribution_bundle(bundle), _ESTABLISHED)
    folds = receipt["five_fold_feasibility"]
    assert folds["documented_authentic_distributions_count"] == 5
    assert folds["verified_manifest_ancestry_roots"] == ["Arch Linux", "Debian", "Gentoo", "Mandriva", "Slackware"]
    assert folds["five_independent_distribution_lineages_established"]
    assert not folds["monolithic_archive_manifest_audit_still_required"]
    assert folds["unresolved_fields"] == []
    assert receipt["availability_and_rights"]["unbundled_file_manifest_available"]
    assert receipt["availability_and_rights"]["per_instance_provenance_manifest_verified"]


@pytest.mark.parametrize("fault", [
    "missing_row", "duplicate", "mismatched_md5", "synthetic", "rights", "unverified_parent",
    "unknown_date", "unmentioned", "link_only", "archive_rights",
])
def test_five_community_names_alone_cannot_certify_lineages(bundle, fault):
    receipt = _evaluate(_five_distribution_bundle(bundle, fault=fault),
                        _INCOMPATIBLE if fault == "archive_rights" else _PENDING)
    folds = receipt["five_fold_feasibility"]
    assert folds["documented_authentic_distributions_count"] == 5
    assert not folds["five_independent_distribution_lineages_established"]
    if fault == "link_only":
        assert receipt["source_observations"]["cudf_portal_html"]["manifest_link_present"]


def test_debian_ubuntu_do_not_inflate_independent_ancestry_count(bundle):
    receipt = _evaluate(_five_distribution_bundle(bundle, derivative=True))
    folds = receipt["five_fold_feasibility"]
    assert folds["documented_authentic_distributions_count"] == 5
    assert len(folds["verified_manifest_ancestry_roots"]) == 4
    assert not folds["five_independent_distribution_lineages_established"]


def test_misc_criteria_include_distant_labels_only_within_the_description_window(bundle):
    for year, spelling in ((2010, "optimization"), (2011, "optimisation"), (2012, "optimization")):
        bundle[0][f"misc_{year}_html"] = (
            f"<h1>MISC {year}</h1><h2>{spelling} criteria</h2>"
            + "Package selection. " * 10 + "<p>paranoid : minimize removals.</p>"
            + "Version preference. " * 16 + "<p>trendy : prefer recent versions.</p>"
            + "Further information. " * 8 + "<p>Custom software.</p>").encode()
    observations = _evaluate(bundle)["source_observations"]
    for year in range(2010, 2013):
        assert observations[f"misc_{year}_html"]["criteria"] == ["paranoid", "trendy"]


def test_ordinary_tables_links_scripts_and_unprojected_fields_cannot_supply_evidence(bundle):
    sources, _ = bundle
    sources["misc_2010_html"] = (
        b'<h1>MISC 2010</h1><table><tr><td>secret 2011</td></tr></table>'
        b'<script>secret tracks paranoid</script><a href="/misc-2012/results/">secret 2012</a>')
    record = json.loads(sources["zenodo_record_json"])
    record["metadata"]["description"] = "secret"
    record["metadata"]["creators"][0]["email"] = "secret"
    record["files"][0]["links"] = {"self": "secret"}
    sources["zenodo_record_json"] = _canonical(record)
    receipt = _evaluate(bundle)
    page = receipt["source_observations"]["misc_2010_html"]
    assert page["editions"] == ["2010"] and not page["criteria"]
    assert b"secret" not in _canonical(receipt)


def test_optional_sources_cannot_block_or_confer_data_rights(bundle):
    sources, _ = bundle
    required = {k: v for k, v in sources.items() if k in inventory.frozen_policy()["required_sources"]}
    receipt = _evaluate((required, {}))
    rights = receipt["availability_and_rights"]
    assert rights["archive_license"] == "CC BY 4.0" and rights["libcudf_code_license"] is None
    assert not rights["accepts_ranges"] and rights["archive_head"]["error"] == "NOT_OBSERVED"
    assert not any(x["reachable"] for x in rights["legacy_portals"].values())


@pytest.mark.parametrize("raw,expected", [(b"LGPL", "LGPL"), (b"LGPL-3.0", "LGPL-3.0"),
                                           (b"GNU GENERAL PUBLIC LICENSE Version 3", None)])
def test_library_license_detection_is_independent(bundle, raw, expected):
    bundle[0]["libcudf_copying"] = raw
    assert _evaluate(bundle)["availability_and_rights"]["libcudf_code_license"] == expected


@pytest.mark.parametrize("fault", ["invalid_json", "wrong_doi", "duplicate_key", "missing_archive",
                                    "invalid_size", "invalid_md5", "duplicate_file"])
def test_malformed_or_unrelated_record_is_inconclusive(bundle, fault):
    sources, _ = bundle
    record = json.loads(sources["zenodo_record_json"])
    if fault == "wrong_doi":
        record["doi"] = "10.5281/zenodo.0"
    elif fault == "missing_archive":
        record["files"] = []
    elif fault == "invalid_size":
        record["files"][0]["size"] = True
    elif fault == "invalid_md5":
        record["files"][0]["checksum"] = "md5:missing"
    elif fault == "duplicate_file":
        record["files"] *= 2
    raw = _canonical(record)
    if fault == "invalid_json":
        raw = raw[:-1]
    elif fault == "duplicate_key":
        raw = b'{"doi":"other",' + raw[1:]
    sources["zenodo_record_json"] = raw
    assert _evaluate(bundle, _INCONCLUSIVE)["missing_required_sources"] == ["zenodo_record_json"]


def test_head_record_size_contradiction_cannot_pass(bundle):
    bundle[1]["zenodo_archive_head"]["headers"]["Content-Length"] = "12"
    assert _evaluate(bundle, _INCONCLUSIVE)["failure_reason"] == "ARCHIVE_SIZE_MISMATCH"


@pytest.mark.parametrize("source,data", [
    ("deliverable_d53_pdf", b"434 submitted DUDF reports"),
    ("spec_tr3_pdf", b"%PDF-1.4\ninvalid\n%%EOF"), ("cudf_primer_html", b"<![bad[attack]]>"),
])
def test_malformed_documents_fail_closed(bundle, source, data):
    bundle[0][source] = data
    assert source in _evaluate(bundle, _INCONCLUSIVE)["missing_required_sources"]


def test_offline_caller_cannot_switch_on_live_or_supply_an_archive_body(bundle, monkeypatch):
    monkeypatch.setattr(inventory, "fetch_pinned_sources", lambda *a: pytest.fail("live fetch"))
    _evaluate((None, None), _INCONCLUSIVE)
    bundle[0]["zenodo_archive_head"] = b"not a GET"
    _evaluate(bundle, _INCONCLUSIVE)


@pytest.fixture
def clean_receipt(bundle):
    return _evaluate(bundle)


@pytest.mark.parametrize("key", _PROHIBITED)
def test_each_prohibited_counter_is_nonnegotiable_even_after_rehash(clean_receipt, key):
    clean_receipt["prohibited_actions_confirmed_zero"][key] = 1
    _reject_after_rehash(clean_receipt)


@pytest.mark.parametrize("path,value", [
    (("five_fold_feasibility", "documented_authentic_distributions_count"), 5),
    (("authenticity_and_provenance", "documented_authentic_report_count"), 435),
    (("availability_and_rights", "archive_size_bytes"), _SIZE - 1),
    (("availability_and_rights", "accepts_ranges"), False),
    (("five_fold_feasibility", "five_independent_distribution_lineages_established"), True),
    (("five_fold_feasibility", "unresolved_fields"), []),
    (("semantic_recoverability", "installed_state"), False),
    (("source_observations", "spec_tr3_pdf", "operators"), ["=", "!="]),
    (("source_observations", "deliverable_d53_pdf", "contributing_distributions"), ["Unsupported"]),
    (("source_observations", "zenodo_record_json", "metadata", "extra"), "secret"),
    (("source_digests", "spec_tr3_pdf", "file_bytes"), 2097153),
    (("pinned_sources", "zenodo_archive_head", "method"), "GET"),
    (("elapsed_seconds",), 181.0), (("clock_basis",), "wall clock"),
    (("prohibited_actions_confirmed_zero", "live_llm_calls"), False),
    (("fcc_remains_primary_while_viable",), False), (("streaming_manifest_scan_authorized",), True),
    (("disposition",), _ESTABLISHED), (("unexpected",), "secret"),
])
def test_rehashed_unsafe_or_inconsistent_receipts_rejected(clean_receipt, path, value):
    target = clean_receipt
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    _reject_after_rehash(clean_receipt)


def test_broken_body_sha_and_forged_deadline_rejected(clean_receipt):
    receipt = deepcopy(clean_receipt)
    receipt["body_sha256"] = "0" * 64
    with pytest.raises(inventory.InventorySanitizationError):
        inventory.verify_export_sanitization(receipt)
    start = datetime.fromisoformat(clean_receipt["started_at_utc"])
    clean_receipt["finished_at_utc"] = (start + timedelta(seconds=180)).isoformat(timespec="microseconds")
    clean_receipt["elapsed_seconds"] = 180.0
    _reject_after_rehash(clean_receipt)


def test_counts_and_chronology_in_adjacent_collection_sentences(bundle):
    bundle[0]["deliverable_d53_pdf"] = _pdf(
        "The number of community DUDF reports received so far is 423. "
        "These reports came from Debian and Mandriva. The DUDF collection period ran from 2009-03 to 2010-07. "
        "Ubuntu was a project partner in 2011. We converted CUDF examples to DUDF.")
    origin = _evaluate(bundle)["authenticity_and_provenance"]
    assert origin["documented_authentic_report_count"] == 423
    assert origin["contributing_distributions"] == ["Debian", "Mandriva"]
    assert origin["collection_window_evidence"] == ["2009-03", "2010-07"]
    assert not origin["dudf_to_cudf_translation_documented"]


def test_schema_index_without_field_meanings_cannot_pass(bundle):
    bundle[0]["spec_tr3_pdf"] = _pdf(
        "CUDF 2.0. The preamble and complete package universe. Version: positive integer. "
        "Version constraints = != < > <= >=. Index: installed depends conflicts provides. "
        "Keep: version package feature none. Request: install remove upgrade.")
    semantics = _evaluate(bundle, _INCOMPATIBLE)["semantic_recoverability"]
    assert not any(semantics[k] for k in ("installed_state", "hard_dependencies", "hard_conflicts", "virtual_provides"))


def test_late_assessment_cannot_pass_on_a_new_deadline(monkeypatch, bundle):
    now = 12.0
    real_assessment = inventory._assessment

    def assessment(*args):
        nonlocal now
        now = 192.000001
        return real_assessment(*args)

    monkeypatch.setattr(inventory, "_assessment", assessment)
    monkeypatch.setattr(inventory, "time", SimpleNamespace(monotonic=lambda: now,
                                                          monotonic_ns=lambda: round(now * 1e9)))
    receipt = _evaluate(bundle, _INCONCLUSIVE)
    assert receipt["elapsed_seconds"] == 180.000001 and receipt["timed_out"]
    assert not receipt["complete"] and receipt["failure_reason"] == "TIMEOUT"


@pytest.mark.parametrize("status,advertised,expected", [(200, "bytes", True), (200, "none", False),
                                                        (200, None, False), (403, "bytes", False)])
def test_archive_range_support_requires_successful_head(bundle, status, advertised, expected):
    bundle[1]["zenodo_archive_head"] = dict(status=status, accept_ranges=advertised,
                                            content_length=_SIZE, content_type="application/gzip")
    rights = _evaluate(bundle)["availability_and_rights"]
    assert rights["archive_head"]["status"] == status and rights["accepts_ranges"] is expected
    assert not rights["byte_range_central_directory_indexing_supported"]


def test_no_follow_and_descriptor_checks_for_operator_key(tmp_path, monkeypatch):
    path = tmp_path / "key"
    path.write_bytes(bytes(range(32)))
    original = inventory.os.open
    flags_seen = []

    def checked_open(name, flags):
        flags_seen.append(flags)
        return original(name, flags)

    monkeypatch.setattr(inventory.os, "open", checked_open)
    assert inventory._read_signing_key(path) == bytes(range(32))
    assert len(flags_seen) == 1 and flags_seen[0] & inventory.os.O_NOFOLLOW
