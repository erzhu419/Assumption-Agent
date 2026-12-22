"""Turn 13 §3.C. Inventory public Mancoosi documentation and provenance only.

The offline evaluator takes a mapping of GET aliases to bytes and a separate
mapping of HEAD aliases to {status, headers} records. Only the CLI acquires
documents. Links in documents and file names in catalogs are never followed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import stat
import subprocess
import time
import unicodedata
import zlib
from contextlib import contextmanager, nullcontext
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from types import MappingProxyType
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

SCHEMA_VERSION = "hegel_dual.b_v22.cudf_metadata_inventory_receipt.v1"
AUTHORIZATION_SCOPE = "TURN13_MANCOOSI_CUDF_OUTCOME_STRIPPED_METADATA_INVENTORY"
REVIEWED_GIT_HEAD = "80a1208190a2c90a75e9506fa767da74d1f1cd9c"
PORTABILITY_SUCCESSOR_GIT_HEAD = "bf7786237ecec99aa437c6a48c8a939c5f48b1c9"
TURN13_RULING_SHA256 = "a026fb01e8dbf5bf79aad338268d1e9dfed5efdb67f69e26430a907f9f4ca9b2"
MAX_WALL_SECONDS = 180.0
_CLOCK_BASIS = "UTC start plus monotonic elapsed time"
_DOI = "10.5281/zenodo.3556644"
_ARCHIVE = "data.mancoosi.org.tgz"
_ZENODO = "https://zenodo.org/api/records/3556644"
_SITE = "https://www.mancoosi.org"
_PAGE = 256 * 1024
_PDF = 2 * 1024 * 1024
_TEXT = 8 * 1024 * 1024

# Keep the transport authority independent of the exported policy snapshot.
_ROUTES = (
    ("zenodo_record_json", "GET", _ZENODO, _PAGE),
    ("zenodo_archive_head", "HEAD", f"{_ZENODO}/files/{_ARCHIVE}/content", 0),
    ("deliverable_d53_pdf", "GET", f"{_SITE}/reports/d5.3.pdf", _PDF),
    ("spec_tr3_pdf", "GET", f"{_SITE}/reports/tr3.pdf", _PDF),
    ("cudf_primer_html", "GET", f"{_SITE}/cudf/primer/", _PAGE),
    ("cudf_portal_html", "GET", f"{_SITE}/cudf/", _PAGE),
    ("misc_index_html", "GET", f"{_SITE}/misc/", _PAGE),
    ("misc_2010_html", "GET", f"{_SITE}/misc-2010/", _PAGE),
    ("misc_2011_html", "GET", f"{_SITE}/misc-2011/", _PAGE),
    ("misc_2012_html", "GET", f"{_SITE}/misc-2012/", _PAGE),
    ("libcudf_copying", "GET", "https://gitlab.com/irill/cudf/-/raw/master/COPYING", 65536),
    ("legacy_debian_dudf", "HEAD", "http://mancoosi.debian.net/dudf/list", 0),
    ("legacy_misc2012_zack", "HEAD", "http://mancoosi.org/~zack/misc-2012/", 0),
)
PINNED_SOURCES = MappingProxyType({
    name: MappingProxyType(dict(method=method, url=url, max_bytes=limit))
    for name, method, url, limit in _ROUTES
})
_GET = tuple(name for name, method, _, _ in _ROUTES if method == "GET")
_HEAD = tuple(name for name, method, _, _ in _ROUTES if method == "HEAD")
_REQUIRED = ("zenodo_record_json", "deliverable_d53_pdf", "spec_tr3_pdf", "cudf_primer_html")
_PROHIBITED = (
    "instance_bodies_read", "cudf_files_parsed", "solution_logs_read", "results_pages_fetched",
    "solver_runs", "transfer_matches_computed", "opportunities_counted", "census_runs",
    "tgz_body_bytes_downloaded", "live_llm_calls",
)
_INCONCLUSIVE = "INCONCLUSIVE_FETCH_OR_TIMEOUT"
_INCOMPATIBLE = "INCOMPATIBLE_RIGHTS_OR_SEMANTICS"
_PENDING = "METADATA_VIABLE_PENDING_STREAMING_MANIFEST_AUDIT"
_ESTABLISHED = "FIVE_INDEPENDENT_LINEAGES_ESTABLISHED"


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(raw):
    return sha256(raw).hexdigest()


def frozen_policy() -> dict:
    """Return a fresh snapshot of the full authority, including all byte ceilings."""
    return dict(
        schema_version=SCHEMA_VERSION, authorization_scope=AUTHORIZATION_SCOPE,
        reviewed_git_head=REVIEWED_GIT_HEAD, portability_successor_git_head=PORTABILITY_SUCCESSOR_GIT_HEAD,
        turn13_ruling_sha256=TURN13_RULING_SHA256, reader_sha256=_sha(Path(__file__).read_bytes()),
        max_wall_seconds=MAX_WALL_SECONDS, required_sources=list(_REQUIRED),
        pinned_sources={k: dict(v) for k, v in PINNED_SOURCES.items()},
        fcc_remains_primary_while_viable=True, streaming_manifest_scan_authorized=False,
        required_independent_lineages=5, redirects_allowed=False,
    )


def _require(ok):
    if not ok:
        raise ValueError("invalid inventory evidence")


class _DeadlineExpired(Exception):
    """A wall alarm must escape transport handlers for socket timeouts."""


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _DeadlineExpired
    return remaining


@contextmanager
def _wall_alarm(deadline):
    def expire(signum, frame):
        raise _DeadlineExpired

    if not hasattr(signal, "setitimer") or signal.getitimer(signal.ITIMER_REAL)[0]:
        raise OSError("wall timer unavailable")
    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, _remaining(deadline))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _header(headers, name):
    values = ([v for k, v in headers.items() if k.lower() == name.lower()]
              if headers is not None else [])
    _require(len(values) <= 1)
    return values[0] if values else None


def _length(headers):
    value = _header(headers, "Content-Length")
    if value is None:
        return None
    _require(re.fullmatch(r"[0-9]{1,19}", str(value)))
    return int(value)


def _read_document(response, name, limit):
    headers = response.headers
    length = _length(headers)
    encoding = _header(headers, "Content-Encoding")
    transfer = _header(headers, "Transfer-Encoding")
    disposition = _header(headers, "Content-Disposition") or ""
    _require(response.status == 200 and (encoding is None or encoding.lower() == "identity")
             and _header(headers, "Content-Range") is None
             and not re.search(r"\.(?:dudf|cudf|bz2|tgz|tar|gz|zip)\b|results|scoreboard|solution", disposition, re.I)
             and (transfer is None or (transfer.lower() == "chunked" and length is None))
             and (length is None or 0 < length <= limit))
    mime = _header(headers, "Content-Type")
    if mime:
        allowed = (("application/pdf",) if name.endswith("_pdf") else
                   ("application/json",) if name.endswith("_json") else
                   ("text/plain",) if name == "libcudf_copying" else
                   ("text/html", "application/xhtml+xml"))
        _require(mime.partition(";")[0].strip().lower() in allowed)
    raw = response.read(limit + 1)
    _require(0 < len(raw) <= limit and (length is None or len(raw) == length))
    _require(not raw.startswith((b"\x1f\x8b", b"BZh", b"PK\x03\x04")))
    return raw


def _head_response(status, headers):
    return dict(status=status, headers={key: _header(headers, key)
                                       for key in ("Content-Type", "Content-Length", "Accept-Ranges")})


def fetch_pinned_sources(deadline) -> tuple[dict, dict]:
    """Acquire only the literal routes. A HEAD never enters a body reader, even on error."""
    expected = {name: dict(method=method, url=url, max_bytes=limit)
                for name, method, url, limit in _ROUTES}
    if PINNED_SOURCES != expected:
        raise ValueError("unauthorized source policy")
    opener = build_opener(_NoRedirect())
    sources, heads = {}, {}
    for name, method, url, limit in _ROUTES:
        request = Request(url, method=method, headers={"Accept-Encoding": "identity"})
        try:
            with opener.open(request, timeout=min(20.0, _remaining(deadline))) as response:
                _require(response.geturl() == url)
                if method == "HEAD":
                    heads[name] = _head_response(response.status, response.headers)
                else:
                    sources[name] = _read_document(response, name, limit)
        except HTTPError as exc:
            with exc:
                if method == "HEAD":
                    try:
                        heads[name] = _head_response(exc.code, exc.headers)
                    except ValueError:
                        heads[name] = dict(status=exc.code, headers={})
        except (OSError, HTTPException, ValueError) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(reason, TimeoutError) and name in _REQUIRED:
                raise _DeadlineExpired from None
            if method == "HEAD":
                error = ("DNS_ERROR" if isinstance(reason, socket.gaierror) else
                         "TIMEOUT" if isinstance(reason, TimeoutError) else "TRANSPORT_ERROR")
                heads[name] = dict(status=None, error=error)
        _remaining(deadline)
    return sources, heads


def _head(raw):
    """Only export bounded header values and fixed transport error categories."""
    status = raw.get("status")
    error = raw.get("error")
    if status is None:
        _require(error in ("DNS_ERROR", "TIMEOUT", "TRANSPORT_ERROR", "NOT_OBSERVED"))
    else:
        _require(type(status) is int and 100 <= status <= 599 and error is None)
    headers = raw["headers"] if "headers" in raw else {k.replace("_", "-"): v for k, v in raw.items()}
    ranges = _header(headers, "Accept-Ranges")
    mime = _header(headers, "Content-Type")
    length = _length(headers)
    _require(ranges is None or re.fullmatch(r"[a-zA-Z0-9-]{1,32}", ranges))
    _require(mime is None or re.fullmatch(r"[\w.+-]{1,64}/[\w.+-]{1,96}(?:; *charset=[\w-]{1,32})?",
                                         mime, re.ASCII | re.I))
    _require(status is not None or (ranges is None and length is None and mime is None))
    reachable = status is not None and 200 <= status < 300
    return dict(status=status, error=error, content_length=length, accept_ranges=ranges,
                content_type=mime, reachable=reachable,
                accepts_ranges=reachable and (ranges or "").lower() == "bytes")


# PDF text is untrusted. Limit both a native renderer and the aggregate Flate
# expansion in the fallback. Never save input, output or diagnostics on disk.
def _poppler(raw, deadline):
    if not hasattr(os, "memfd_create"):
        return None
    try:
        with os.fdopen(os.memfd_create("cudf-doc"), "w+b") as output:
            proc = subprocess.run(
                ["/usr/bin/prlimit", "--as=268435456", "--cpu=8", "--core=0",
                 f"--fsize={_TEXT + 1}", "--", "/usr/bin/pdftotext", "-enc", "UTF-8", "-", "-"],
                input=raw, stdout=output, stderr=subprocess.DEVNULL,
                env={"LC_ALL": "C", "HOME": "/nonexistent", "XDG_CACHE_HOME": "/nonexistent"},
                timeout=min(10, _remaining(deadline)),
                check=False,
            )
            output.seek(0)
            data = output.read(_TEXT + 1)
            _require(len(data) <= _TEXT)
            if proc.returncode == 0 and data.strip():
                return data.decode("utf-8")
    except (FileNotFoundError, PermissionError):
        return None
    except subprocess.TimeoutExpired:
        _remaining(deadline)
        raise ValueError("PDF rendering exceeded the resource limit") from None
    return None


_PDF_ESCAPE = re.compile(rb"\\([0-7]{1,3}|\r\n|.)", re.S)
_STREAM = re.compile(rb"\bstream(?:\r\n|\r|\n)")
_TEXT_START = re.compile(rb"\bBT\b")
_TEXT_TOKEN = re.compile(rb"\(|\bET\b")
_PDF_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b",
                b"f": b"\f", b"\r": b"", b"\n": b"", b"\r\n": b""}


def _unescape(match):
    char = match[1]
    if char[:1] in b"01234567":
        return bytes([int(char, 8) % 256])
    return _PDF_ESCAPES.get(char, char)


def _pdf_literals(stream):
    """Read literal strings in basic PDF text objects, including TJ arrays."""
    pos = 0
    while start := _TEXT_START.search(stream, pos):
        pos = start.end()
        while token := _TEXT_TOKEN.search(stream, pos):
            pos = token.end()
            if token[0] == b"ET":
                break
            left, depth = pos, 1
            while pos < len(stream) and depth:
                char = stream[pos]
                pos += 1
                if char == 92:
                    pos += 1
                elif char == 40:
                    depth += 1
                elif char == 41:
                    depth -= 1
            _require(depth == 0)
            yield _PDF_ESCAPE.sub(_unescape, stream[left:pos - 1])
        else:
            raise ValueError("unterminated PDF text object")


def _stream_text(raw):
    parts = bytearray()
    pos, budget = 0, _TEXT
    while match := _STREAM.search(raw, pos):
        start = match.end()
        header = raw[max(pos, start - 1024):start]
        end = raw.find(b"endstream", start)
        _require(end >= 0)
        pos = end + len(b"endstream")
        if b"/Image" in header or b"/FontFile" in header:
            continue
        data = raw[start:end]
        if b"/FlateDecode" in header:
            inflater = zlib.decompressobj()
            data = inflater.decompress(data, budget + 1)
            _require(inflater.eof and not inflater.unused_data.strip())
        elif b"/Filter" in header:
            continue
        budget -= len(data)
        _require(budget >= 0)
        for part in _pdf_literals(data):
            parts.extend(part)
            parts.append(32)
    try:
        return parts.decode("utf-8")
    except UnicodeDecodeError:
        return parts.decode("latin-1")


def _pdf_text(raw, deadline):
    _require(raw.startswith(b"%PDF-") and b"%%EOF" in raw[-1024:])
    text = _poppler(raw, deadline) or _stream_text(raw)
    _require(text.strip())
    return text


def _normalize(text):
    text = text.translate(str.maketrans({"≤": "<=", "≥": ">=", "≠": "!=", "–": "-", "—": "-"}))
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)
    return " ".join(text.split())


def _decode(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _words(text, choices):
    return [w for w in choices if re.search(r"\b" + re.escape(w) + r"\b", text)]


_EDITIONS = ("2010", "2011", "2012")
_CRITERIA = ("paranoid", "trendy", "user", "custom", "removed", "notuptodate", "unsat_recommends", "new")
_ZENODO_LINK = re.compile(r"\bzenodo\.org/records?/3556644\b")
_MANIFEST_COLUMNS = ["file", "md5", "distribution", "ancestry", "origin", "submitted", "license"]


class _Page(HTMLParser):
    """Project prose and link indicators only. Skip all ordinary tables and active content."""

    def __init__(self, raw, portal=False):
        super().__init__()
        self.portal = portal
        self.parts = []
        self.zenodo = self.manifest_link = False
        self.rows = []
        self.depth = 0
        self.manifest = False
        self.cell = None
        self.skip = None
        self.feed(_decode(raw))
        self.close()
        self.text = _normalize(" ".join(self.parts))
        _require(self.text or self.rows)

    def handle_starttag(self, tag, attrs):
        if self.skip:
            return
        attrs = dict(attrs)
        if tag in ("script", "style", "noscript", "template", "iframe", "svg", "pre"):
            self.skip = tag
        elif tag == "table":
            self.depth += 1
            if self.depth == 1 and self.portal and attrs.get("id") == "cudf-provenance":
                self.manifest = True
        elif self.depth:
            if self.manifest and self.depth == 1:
                if tag == "tr":
                    self.rows.append([])
                elif tag in ("td", "th") and self.rows:
                    self.cell = []
        elif tag == "a":
            href = (attrs.get("href") or "").lower()
            if re.search(r"results?|scoreboard|ranking|solution|timing|\.cudf|\.dudf|\.bz2", href):
                self.skip = tag
                return
            self.zenodo |= bool(_ZENODO_LINK.search(href))
            self.manifest_link |= bool(re.search(r"manifest|provenance\.(?:json|csv|tsv)", href))

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip:
                self.skip = None
        elif tag == "table" and self.depth:
            self.depth -= 1
            if not self.depth:
                self.manifest = False
        elif tag in ("td", "th") and self.cell is not None:
            self.rows[-1].append("".join(self.cell).strip())
            self.cell = None

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif not self.depth:
            self.parts.append(data)


def _portal(page):
    text = page.text
    tracks = list(_windows(text, r"\b(?:tracks?|criteri(?:on|a)|objectives?|optimi[sz]ation)\b", 650))
    criteria = _words(" ".join(tracks), _CRITERIA)
    return dict(editions=_words(text, _EDITIONS),
                zenodo_record_referenced=page.zenodo or bool(_ZENODO_LINK.search(text)),
                tracks_or_criteria_described=bool(tracks), criteria=criteria,
                manifest_link_present=page.manifest_link)


def _code_license(raw):
    text = _normalize(_decode(raw))
    if re.search(r"\b(?:not|without) (?:licensed under )?(?:the )?(?:gnu lesser general public license|lgpl)\b", text):
        return None
    label = re.search(r"\b(?:gnu lesser general public license|lgpl)\b", text)
    if not label:
        return None
    if re.match(r"[ ,:-]*(?:version\s*|v)?3(?:\.0)?\b", text[label.end():]):
        return "LGPL-3.0"
    return "LGPL"


def _unique_object(items):
    obj = dict(items)
    _require(len(items) == len(obj))
    return obj


def _label(value, limit):
    _require(type(value) is str and 0 < len(value) <= limit and value.isprintable()
             and value.strip() and not re.search(r"https?://|[<>]|/results/", value, re.I))
    return value


def _record(record):
    """Project the legacy Zenodo API fields. Discard descriptions, links and other payloads."""
    _require(record["doi"] == _DOI)
    meta = record["metadata"]
    creators = meta["creators"]
    _require(type(creators) is list and 1 <= len(creators) <= 128)
    people = [{k: _label(person[k], 256) for k in ("name", "affiliation", "orcid") if person.get(k)}
              for person in creators]
    _require(all("name" in person for person in people))
    license_id = meta["license"].get("id") if isinstance(meta.get("license"), dict) else None
    license_id = license_id or None
    access = meta.get("access_right") or None
    for field in (license_id, access):
        if field is not None:
            _require(re.fullmatch(r"[a-zA-Z0-9.+_-]{1,64}", field))
    files = []
    _require(type(record["files"]) is list)
    for item in record["files"]:
        key, size, checksum = item["key"], item["size"], item["checksum"]
        _require(re.fullmatch(r"[\w.-][\w. +_-]{0,254}", key) and key not in (".", "..")
                 and type(size) is int and 0 < size < 2**63 and re.fullmatch(r"md5:[0-9a-f]{32}", checksum))
        files.append(dict(key=key, size=size, checksum=checksum))
    keys = {f["key"] for f in files}
    _require(len(keys) == len(files) and _ARCHIVE in keys)
    return dict(doi=_DOI, metadata=dict(title=_label(meta["title"], 512),
                publication_date=date.fromisoformat(meta["publication_date"]).isoformat(),
                access_right=access, license=dict(id=license_id), creators=people), files=files)


_FIELDS = ("preamble", "package", "version", "installed", "depends", "conflicts", "provides",
           "keep", "request", "install", "remove", "upgrade")
_OPS = ("=", "!=", "<", "<=", ">", ">=")
_SCHEMA_FLAGS = ("cudf_2_0", "universe_closure", "positive_integer_versions",
                 "all_keep_values", "request_operations")
_OPERATOR = re.compile(r"!=|<=|>=|=|<|>")
_FIELD_NAME = r"\b(?:" + "|".join(_FIELDS) + r")\b"
_FIELD_KIND = r"(?:property|field|stanza|feature|operation|obligation|semantics|formula|list)"
_FIELD_REF = rf"{_FIELD_NAME}(?: {_FIELD_KIND})?"
_DENIAL = re.compile(
    rf"{_FIELD_REF}(?: (?:and|or) (?:the )?{_FIELD_REF})? (?:is|are) "
    r"(?:unsupported|undefined|not (?:supported|specified|defined|provided))\b"
    rf"|\b(?:does|do) not (?:support|specify|define|provide) (?:the )?{_FIELD_NAME}"
    rf"|\b(?:unsupported|undefined) (?:{_FIELD_KIND} )?{_FIELD_NAME}")
_PROPERTY_EVIDENCE = {
    "installed": r"bool(?:ean)?|true|false|state|status|installation|flag",
    "depends": r"vpkgformula|formula|dependenc(?:y|ies)|requires?|conjunction|hard",
    "conflicts": r"vpkglist|incompatib\w*|mutual\w*|conflicting|exclu\w*|hard",
    "provides": r"veqpkglist|vpkglist|virtual|features?|capabilit\w*",
}


def _windows(text, pattern, radius):
    for match in re.finditer(pattern, text):
        yield text[max(0, match.start() - radius):match.end() + radius]


def _schema(text):
    """Require field names and local evidence for types, domains and operations."""
    # Unspecified ordering or implementation details can mention supported fields.
    denied = {word for match in _DENIAL.finditer(text) for word in re.findall(_FIELD_NAME, match[0])}
    fields = [word for word in _words(text, _FIELDS) if word not in denied]
    supported = set()
    for clause in re.split(r"[.;]\s+", text):
        # Keep a type or meaning in the same clause as the property it describes.
        for field, hints in _PROPERTY_EVIDENCE.items():
            if field in clause and any(re.search(rf"\b(?:{hints})\b", window)
                                       for window in _windows(clause, rf"\b{field}\b", 115)):
                supported.add(field)
    properties = [field for field in _PROPERTY_EVIDENCE if field in fields and field in supported]
    universe = any(re.search(r"\b(?:all|entire|whole|complete|full|every|each)\b", window)
                   and re.search(r"\bpackages?\b", window)
                   and not re.search(r"\b(?:incomplete|partial|not (?:all|complete))\b", window)
                   for window in _windows(text, r"\buniverse\b", 100))
    integer = r"\b(?:posint|positive integers?|integers? greater than zero)\b"
    versions = any(not re.search(r"\b(?:not|non[- ]positive)\b", match[0]) for match in re.finditer(
        rf"\bversions?\b[^.;]{{0,100}}?{integer}|{integer}[^.;]{{0,60}}?\bversions?\b", text))
    operators = set()
    for window in _windows(text, r"\b(?:versions?|relop|v?pkg|constraints?|operators?)\b", 160):
        tokens = _OPERATOR.findall(window)
        if len(tokens) >= 3:
            operators.update(tokens)
    keep = {"version", "package", "keep"} <= set(fields) and any(
        len(_words(text[m.end():m.end() + 220], ("version", "package", "feature", "none"))) == 4
        for m in re.finditer(r"\bkeep\b", text))
    request = {"request", "install", "remove", "upgrade"} <= set(fields) and any(
        len(_words(window, ("install", "remove", "upgrade"))) == 3
        for window in _windows(text, r"\brequest\b", 450))
    return dict(fields=fields, typed_properties=properties, operators=[op for op in _OPS if op in operators],
                cudf_2_0=bool(re.search(r"\bcudf\b.{0,90}\b2\.0\b", text)),
                universe_closure=universe, positive_integer_versions=versions,
                all_keep_values=keep, request_operations=request)


def _semantics(spec, primer):
    fields = spec.get("fields", [])
    typed = set(fields).intersection(spec.get("typed_properties", []) + primer.get("typed_properties", []))
    checklist = dict(
        complete_package_universe=all(k in fields for k in ("preamble", "package"))
        and (spec.get("universe_closure", False) or primer.get("universe_closure", False)),
        installed_state="installed" in typed, hard_dependencies="depends" in typed,
        hard_conflicts="conflicts" in typed, virtual_provides="provides" in typed,
        keep_obligations=spec.get("all_keep_values", False),
        version_ordering_semantics="version" in fields and spec["positive_integer_versions"]
        and spec["operators"] == list(_OPS),
        user_request_install_remove_upgrade=spec.get("request_operations", False),
    )
    checklist["all_core_cudf_semantics_specified"] = (
        all(checklist.values()) and spec["cudf_2_0"] and fields == list(_FIELDS)
        and all(word in primer.get("fields", []) for word in ("package", "request")))
    return checklist


_DISTRIBUTIONS = ("Arch Linux", "Caixa Mágica", "CentOS", "Debian", "Fedora", "Gentoo", "Mageia",
                  "Mandriva", "openSUSE", "Red Hat", "Slackware", "SUSE", "Ubuntu")
_NAMES = {_normalize(d): d for d in _DISTRIBUTIONS}
_DIST = r"\b(?:" + "|".join(map(re.escape, _NAMES)) + r")\b"
_GROUP = _DIST + r"(?:(?:\s*(?:,|/|and|&)\s*(?:and )?)" + _DIST + r")*"
_CONTRIBUTORS = re.compile(
    r"(?:\b(?:by|from|on|among|running|using) (?:the )?(?:users of )?"
    r"(?:(?:[a-z0-9]+ ){0,3}distributions?[: ,(]+)?|\bdistributions?[: ,(]+)"
    r"(" + _GROUP + r")|(" + _GROUP + r") (?:users? |communities |clients? )?"
    r"(?:contribut\w*|submit\w*|sent|supplied|provided|reported|dudfs?\b)"
)
_REPORT = re.compile(r"\b(?:dudfs?|problem reports?|cudf (?:reports?|requests?|instances?)|"
                     r"upgrade (?:problem|request|report)s?)\b")
_COUNT = re.compile(r"\b([1-9]\d{0,7}) (?:authentic |genuine |real |community |user |submitted |upgrade |"
                    r"problem |historical |collected |different |distinct |cudf )*"
                    r"(?:dudfs?|reports?|requests?|problems?|descriptions?|submissions?)\b")
_TOTAL = re.compile(r"\b(?:dudfs?|reports?|submissions?|upgrade problems?) "
                    r"(?:(?:received|collected|submitted|so far|to date) )*"
                    r"(?:is|was|total(?:led)?|reached|amounted to) ([1-9]\d{0,7})\b")
_NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_DIST_COUNT = re.compile(r"\b(" + "|".join(_NUMBERS[1:]) +
                         r"|[1-9]\d?) (?:different |distinct |linux |foss |contributing )*distributions?\b")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december")
_ISO_DATE = r"(?:19|20)[0-9]{2}(?:-[0-9]{2}){0,2}"
_DATE = re.compile(r"\b(?:(" + "|".join(_MONTHS) + r") (?:([0-9]{1,2}), )?)?(" + _ISO_DATE + r")\b(?!-[0-9])")
_GENERATED = re.compile(r"\b(?:synthetic\w*|artificial\w*|randomly generated|generator|"
                        r"generated(?! from (?:such )?user requests?\b))\b")
_SUBMITTED = re.compile(r"\b(?:submitted|contributed|collected|gathered|received|sent|uploaded|provided)\b")
_COLLECTION_TOOLS = re.compile(
    r"\b(?:tools?|clients?|infrastructure) (?:to collect|for collecting) "
    r"(?:dudfs?(?: reports?)?|upgrade problem reports?) from (?:their )?(?:respective )?(?:end[- ])?users?\b")
_REAL = re.compile(r"\b(?:authentic|genuine|real(?:-world)?|community|communities|actual|users?|end-users?|historical)\b")
_TRANSLATION = re.compile(
    r"\b(?:translat|convert|transform)\w* (?:\w+ ){0,4}dudfs?\b.{0,60}\b(?:to|into) (?:\w+ ){0,4}cudf\b"
    r"|\bdudfs?\b.{0,80}\b(?:translat|convert|transform)\w*.{0,60}\b(?:to|into) (?:\w+ ){0,4}cudf\b"
    r"|\bdudf[- ]to[- ]cudf\b")


def _valid_collection_date(value):
    if not re.fullmatch(_ISO_DATE, value):
        return False
    try:
        date.fromisoformat(value + "-01" * (2 - value.count("-")))
    except ValueError:
        return False
    return True


def _collection_dates(clause):
    for month, day, value in _DATE.findall(clause):
        if month and len(value) == 4:
            value += f"-{_MONTHS.index(month) + 1:02d}"
            if day:
                value += f"-{int(day):02d}"
        if _valid_collection_date(value):
            yield value


def _d53(text):
    """Attribute totals, dates and contributors only in affirmative collection statements."""
    mentioned = sorted({_NAMES[x] for x in re.findall(_DIST, text)})
    contributors, counts, totals, dates = set(), set(), set(), set()
    periods = set()
    authentic = generated = submitted = translated = False
    previous_collection = False
    for clause in re.split(r"[.!?;]\s+|\s+(?:whereas|but|while)\s+", text):
        continuation = previous_collection and re.match(
            r"^(?:these|those|the submitted) (?:dudfs?|reports?|requests?|submissions?|upgrade problems?) "
            r"(?:came|come|originated|were received|were submitted|were collected) (?:from|by|in) ", clause)
        previous_collection = False
        if len(clause) > 1200:
            continue
        if re.search(r"\b(?:no|not|never|without|neither|hypothetical|zero|(?<!\.)0)\b", clause):
            continue
        dudf = re.search(r"\bdudfs?\b", clause)
        if dudf and _TRANSLATION.search(clause):
            translated = True
        if _GENERATED.search(clause):
            if re.search(r"\b(?:problems?|benchmarks?|instances?|requests?|misc|cudf)\b", clause):
                generated = True
            continue
        if re.search(r"\b(?:can|could|would|will|should|might|may(?! [0-9])|possible|planned|expected|needed|target)\b",
                     clause):
            continue
        submission = _SUBMITTED.search(clause)
        if _COLLECTION_TOOLS.search(clause) or (dudf and re.search(
                r"\bfrom end[- ]users? to distribution editors?\b", clause)):
            submitted = True
        if (dudf and re.search(r"\b(?:submi\w*|upload\w*|sent|send\w*)\b", clause)
                and re.search(r"\b(?:clients?|tools?)\b", clause)):
            submitted = True
        if re.search(r"\b(?:dudf|report|submission) collection (?:window|period)\b", clause):
            periods.update(_collection_dates(clause))
        numbers = _COUNT.findall(clause) + _TOTAL.findall(clause)
        if not continuation:
            if not _REPORT.search(clause) or not (_REAL.search(clause) or (dudf and submission)):
                continue
            if not (submission or numbers):
                continue
            previous_collection = True
        authentic = True
        totals.update(map(int, numbers))
        for first, second in _CONTRIBUTORS.findall(clause):
            contributors.update(_NAMES[name] for name in re.findall(_DIST, first or second))
        for n in _DIST_COUNT.findall(clause):
            counts.add(int(n) if n.isdigit() else _NUMBERS.index(n))
        dates.update(_collection_dates(clause))
    if authentic:
        dates.update(periods)
    return dict(mentioned_distributions=mentioned, contributing_distributions=sorted(contributors),
                stated_distribution_counts=sorted(counts), stated_report_counts=sorted(totals),
                collection_date_mentions=sorted(dates), real_community_reports_documented=authentic,
                dudf_client_submission_documented=submitted, dudf_to_cudf_translation_documented=translated,
                generated_benchmark_problems_documented=generated)


def _provenance(d53):
    if not d53:
        return None
    totals = d53["stated_report_counts"]
    names = d53["contributing_distributions"]
    counts = d53["stated_distribution_counts"]
    compatible = not counts or (len(counts) == 1 and counts[0] >= len(names))
    documented = counts[0] if counts and compatible else len(names)
    if len(totals) == 1 and totals[0] < documented:
        compatible = False
    return dict(**d53, documented_authentic_report_count=totals[0] if len(totals) == 1 else None,
                documented_authentic_distributions_count=documented if compatible else None,
                distribution_evidence_consistent=compatible,
                prose_only_distributions=sorted(set(d53["mentioned_distributions"]) - set(names)),
                collection_window_evidence=d53["collection_date_mentions"],
                independence_warning="File counts, mirrors, shared releases, derivatives and optimization "
                                     "criteria such as paranoid and trendy cannot certify independent lineages. "
                                     "Debian and Ubuntu may share packages and cloned requests.")


_INSTANCE = re.compile(r"\.(?:cudf|dudf)(?:\.bz2)?$", re.I)
_SHARED_ROOTS = {"Ubuntu": "Debian", "Mageia": "Mandriva", "openSUSE": "SUSE",
                 "Fedora": "Red Hat", "CentOS": "Red Hat"}


def _manifest(rows, record, provenance):
    """Accept only a complete, independently cross-referenced public provenance table.

    The optional CUDF portal table must explicitly identify each unbundled
    Zenodo file, its origin, ancestry and rights. This is a positive evidence
    format, never an assumption that the portal publishes such a table.
    """
    if not rows or [v.casefold() for v in rows[0]] != _MANIFEST_COLUMNS or not record or not provenance:
        return []
    files = {f["key"]: f["checksum"][4:] for f in record["files"] if _INSTANCE.search(f["key"])}
    if not files or len(files) != len(rows) - 1:
        return []
    observations = []
    seen = set()
    for row in rows[1:]:
        if len(row) != len(_MANIFEST_COLUMNS):
            return []
        key, md5, distro, ancestry, origin, submitted, license_id = row
        if (files.pop(key, None) != md5 or md5 in seen or distro not in provenance["contributing_distributions"]
                or ancestry != _SHARED_ROOTS.get(distro, distro) or origin != "community"
                or license_id != "cc-by-4.0" or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", submitted)):
            return []
        try:
            datetime.fromisoformat(submitted[:-1])
        except ValueError:
            return []
        seen.add(md5)
        observations.append(dict(zip(_MANIFEST_COLUMNS, row)))
    return observations


def _availability(record, heads, code, manifest):
    metadata = record["metadata"] if record else {}
    files = record["files"] if record else []
    archive = next((f for f in files if f["key"] == _ARCHIVE), None)
    head = heads["zenodo_archive_head"]
    license_id = metadata.get("license", {}).get("id")
    unbundled = any(_INSTANCE.search(f["key"]) or re.search(
        r"(?:^|[._ -])manifest\.(?:csv|tsv|json|jsonl|txt)$", f["key"], re.I) for f in files)
    return dict(doi=record["doi"] if record else None, access_right=metadata.get("access_right"),
                open_access=metadata.get("access_right") == "open",
                archive_license="CC BY 4.0" if license_id == "cc-by-4.0" else license_id,
                libcudf_code_license=code, code_license_does_not_confer_data_rights=True,
                archive_size_bytes=archive["size"] if archive else None,
                archive_md5=archive["checksum"][4:] if archive else None,
                archive_head=head, accepts_ranges=head["accepts_ranges"],
                byte_range_central_directory_indexing_supported=False,
                archive_index_note="A gzip-compressed tar stream has no ZIP-style central directory.",
                head_size_matches_record=(head["content_length"] == archive["size"]
                                          if archive and head["reachable"] and head["content_length"] is not None
                                          else None),
                monolithic_archive_only=bool(archive and len(files) == 1),
                unbundled_file_manifest_available=unbundled,
                per_instance_provenance_manifest_verified=bool(manifest),
                legacy_portals={name: heads[name] for name in _HEAD if name.startswith("legacy_")},
                availability_scope="Only the pinned endpoints were examined. A failed HEAD cannot prove "
                                   "permanent closure or exclude other surviving archives.")


_UNRESOLVED = (
    "Per-file duplicate and near-duplicate hashes",
    "Exact authentic versus generated file counts per MISC edition and track",
    "Exact per-request submission timestamps and release chronology",
    "Shared Debian/Ubuntu package ancestry, derivatives, mirrors and cloned requests",
    "Independent acquisition parents and cross-fold separation",
)


def _assessment(observed, heads, timeout):
    record = observed.get("zenodo_record_json")
    provenance = _provenance(observed.get("deliverable_d53_pdf"))
    manifest = observed.get("provenance_manifest", [])
    rights = _availability(record, heads, observed.get("libcudf_copying"), manifest)
    semantics = _semantics(observed.get("spec_tr3_pdf", {}), observed.get("cudf_primer_html", {}))
    missing = [name for name in _REQUIRED if name not in observed]
    count = provenance["documented_authentic_distributions_count"] if provenance else 0
    roots = sorted({r["ancestry"] for r in manifest})
    failure = None
    if timeout or missing:
        disposition = _INCONCLUSIVE
        failure = "TIMEOUT" if timeout else "REQUIRED_SOURCE_UNAVAILABLE"
    elif (not rights["open_access"] or rights["archive_license"] != "CC BY 4.0"
          or not semantics["all_core_cudf_semantics_specified"]):
        disposition = _INCOMPATIBLE
    elif not provenance["real_community_reports_documented"]:
        disposition, failure = _INCONCLUSIVE, "COMMUNITY_ORIGIN_UNRESOLVED"
    elif rights["head_size_matches_record"] is False:
        disposition, failure = _INCONCLUSIVE, "ARCHIVE_SIZE_MISMATCH"
    elif (count is not None and count >= 5 and len(roots) >= 5 and provenance["distribution_evidence_consistent"]
          and rights["unbundled_file_manifest_available"]):
        disposition = _ESTABLISHED
    else:
        disposition = _PENDING
    established = disposition == _ESTABLISHED
    feasibility = dict(
        documented_authentic_distributions_count=count,
        verified_manifest_ancestry_roots=roots,
        five_independent_distribution_lineages_established=established,
        monolithic_archive_manifest_audit_still_required=not established,
        unresolved_fields=[] if established else list(_UNRESOLVED),
        next_review=("Separate admission review required." if established else
                     "Turn 14 must rule on within-distribution temporal or release folds and authorize "
                     "any remote streaming manifest-only pass. A tar listing alone cannot establish "
                     "near-duplicates or shared ancestry. Instance access remains prohibited."),
    )
    return dict(availability_and_rights=rights, semantic_recoverability=semantics,
                authenticity_and_provenance=provenance, five_fold_feasibility=feasibility,
                missing_required_sources=missing, disposition=disposition, timed_out=timeout,
                failure_reason=failure, complete=failure is None)


def _empty_heads():
    return {name: _head(dict(status=None, error="NOT_OBSERVED")) for name in _HEAD}


_INPUT_ERRORS = (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, AssertionError,
                 RecursionError, zlib.error)


def _observe(sources, head_responses, deadline):
    _require(type(sources) is dict and sources.keys() <= set(_GET)
             and type(head_responses) is dict and head_responses.keys() <= set(_HEAD))
    heads = _empty_heads()
    for name, raw in head_responses.items():
        try:
            heads[name] = _head(raw)
        except _INPUT_ERRORS:
            heads[name] = _head(dict(status=None, error="TRANSPORT_ERROR"))
    observed, digests = {}, {}
    rows = []
    for name in _GET:
        _remaining(deadline)
        raw = sources.get(name)
        if type(raw) is not bytes or not 0 < len(raw) <= PINNED_SOURCES[name]["max_bytes"]:
            continue
        try:
            if name == "zenodo_record_json":
                item = _record(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object))
            elif name.endswith("_pdf"):
                text = _normalize(_pdf_text(raw, deadline))
                item = _d53(text) if name == "deliverable_d53_pdf" else _schema(text)
            elif name == "libcudf_copying":
                item = _code_license(raw)
            else:
                page = _Page(raw, portal=name == "cudf_portal_html")
                item = _schema(page.text) if name == "cudf_primer_html" else _portal(page)
                if page.rows:
                    rows = page.rows
        except _INPUT_ERRORS:
            continue
        observed[name] = item
        digests[name] = dict(file_bytes=len(raw), file_sha256=_sha(raw))
    observed["provenance_manifest"] = _manifest(rows, observed.get("zenodo_record_json"),
                                               observed.get("deliverable_d53_pdf"))
    return observed, digests, heads


def _receipt(policy, observed, digests, assessment, timing, mode):
    body = dict(**policy, policy_sha256=_sha(canonical_json(policy)),
                prohibited_actions_confirmed_zero=dict.fromkeys(_PROHIBITED, 0),
                acquisition_mode=mode, source_digests=digests, source_observations=observed,
                **timing, **assessment)
    return dict(body, body_sha256=_sha(canonical_json(body)))


def _run(sources, head_responses, seconds, *, live):
    if type(seconds) not in (int, float) or not 0 <= seconds <= MAX_WALL_SECONDS:
        raise ValueError("the time budget must be between 0 and 180 seconds")
    policy = frozen_policy()
    started = datetime.now(timezone.utc)
    tick = time.monotonic_ns()
    deadline = tick / 1_000_000_000 + seconds
    timeout = False
    assessment = None
    observed, digests, heads = {"provenance_manifest": []}, {}, _empty_heads()
    try:
        _remaining(deadline)
        with _wall_alarm(deadline) if live else nullcontext():
            if live:
                sources, head_responses = fetch_pinned_sources(deadline)
            observed, digests, heads = _observe(sources, head_responses, deadline)
            assessment = _assessment(observed, heads, False)
            _remaining(deadline)
    except (_DeadlineExpired, TimeoutError):
        timeout = True
    except (HTTPException, OSError, ValueError, TypeError):
        pass  # Export only the missing source categories, never exception text.
    elapsed_us = (time.monotonic_ns() - tick) // 1000
    elapsed = elapsed_us / 1_000_000
    finished = started + timedelta(microseconds=elapsed_us)
    timeout |= elapsed >= seconds
    timing = dict(clock_basis=_CLOCK_BASIS, started_at_utc=started.isoformat(timespec="microseconds"),
                  finished_at_utc=finished.isoformat(timespec="microseconds"),
                  elapsed_seconds=elapsed, timeout_seconds=float(seconds))
    if timeout or assessment is None:
        assessment = _assessment(observed, heads, timeout)
    result = _receipt(policy, observed, digests, assessment, timing, "PINNED_CLI" if live else "OFFLINE_SUPPLIED")
    verify_export_sanitization(result)
    return result


def evaluate_cudf_metadata_inventory(sources, head_responses, *, max_wall_seconds=MAX_WALL_SECONDS) -> dict:
    """Evaluate only caller-supplied documents and headers. Missing inputs never enable acquisition."""
    return _run(sources, head_responses, max_wall_seconds, live=False)


class InventorySanitizationError(ValueError):
    """The export fails the closed evidence grammar or its derived checks."""


def _subset(values, choices):
    _require(type(values) is list and values == [item for item in choices if item in values])


def _flags(item, flags, other):
    _require(type(item) is dict and item.keys() == set(flags).union(other))
    _require(all(type(item[k]) is bool for k in flags))


def _check_d53(item):
    flags = ("real_community_reports_documented", "dudf_client_submission_documented",
             "dudf_to_cudf_translation_documented", "generated_benchmark_problems_documented")
    _flags(item, flags, ("mentioned_distributions", "contributing_distributions",
                         "stated_distribution_counts", "stated_report_counts", "collection_date_mentions"))
    _subset(item["mentioned_distributions"], sorted(_DISTRIBUTIONS))
    _subset(item["contributing_distributions"], item["mentioned_distributions"])
    for key, limit in (("stated_distribution_counts", 99), ("stated_report_counts", 99999999)):
        numbers = item[key]
        _require(numbers == sorted(set(numbers)) and all(type(n) is int and 1 <= n <= limit for n in numbers))
    dates = item["collection_date_mentions"]
    _require(dates == sorted(set(dates)) and all(_valid_collection_date(d) for d in dates))
    if not item["real_community_reports_documented"]:
        _require(not any(item[k] for k in ("stated_distribution_counts", "stated_report_counts",
                                           "contributing_distributions", "collection_date_mentions")))


def _check_sources(observed, digests):
    _require(type(observed) is dict and type(digests) is dict and digests.keys() <= set(_GET)
             and observed.keys() == digests.keys() | {"provenance_manifest"})
    for name, digest in digests.items():
        _require(digest.keys() == {"file_bytes", "file_sha256"} and type(digest["file_bytes"]) is int
                 and 0 < digest["file_bytes"] <= PINNED_SOURCES[name]["max_bytes"]
                 and re.fullmatch("[0-9a-f]{64}", digest["file_sha256"]))
        item = observed[name]
        if name == "zenodo_record_json":
            _require(canonical_json(_record(item)) == canonical_json(item))
        elif name == "deliverable_d53_pdf":
            _check_d53(item)
        elif name in ("spec_tr3_pdf", "cudf_primer_html"):
            _flags(item, _SCHEMA_FLAGS, ("fields", "typed_properties", "operators"))
            _subset(item["fields"], _FIELDS)
            _subset(item["typed_properties"], _PROPERTY_EVIDENCE)
            _require(set(item["typed_properties"]) <= set(item["fields"]))
            _subset(item["operators"], _OPS)
            _require(not item["all_keep_values"] or {"keep", "package", "version"} <= set(item["fields"]))
            _require(not item["request_operations"] or {"request", "install", "remove", "upgrade"} <= set(item["fields"]))
        elif name == "libcudf_copying":
            _require(item in (None, "LGPL", "LGPL-3.0"))
        else:
            _flags(item, ("zenodo_record_referenced", "tracks_or_criteria_described", "manifest_link_present"),
                   ("editions", "criteria"))
            _subset(item["editions"], _EDITIONS)
            _subset(item["criteria"], _CRITERIA)
            _require(not item["criteria"] or item["tracks_or_criteria_described"])
    manifest = observed["provenance_manifest"]
    _require(type(manifest) is list)
    if manifest:
        _require("cudf_portal_html" in observed)
        rows = [_MANIFEST_COLUMNS, *[[row[k] for k in _MANIFEST_COLUMNS] for row in manifest]]
        _require(_manifest(rows, observed["zenodo_record_json"], observed["deliverable_d53_pdf"]) == manifest)


def _replay_head(head):
    return _head(dict(status=head["status"], error=head["error"], headers={
        "Content-Length": head["content_length"], "Content-Type": head["content_type"],
        "Accept-Ranges": head["accept_ranges"],
    }))


def verify_export_sanitization(receipt) -> None:
    """Rebuild the decision and exact canonical body from a closed set of observations.

    The detached signature authenticates these observations. This check alone
    cannot authenticate remote documents or independently attest host activity.
    """
    try:
        _require(type(receipt) is dict)
        timing = {k: receipt[k] for k in ("clock_basis", "started_at_utc", "finished_at_utc",
                                          "elapsed_seconds", "timeout_seconds")}
        _require(timing["clock_basis"] == _CLOCK_BASIS)
        started = datetime.fromisoformat(timing["started_at_utc"])
        finished = datetime.fromisoformat(timing["finished_at_utc"])
        for stamp, key in ((started, "started_at_utc"), (finished, "finished_at_utc")):
            _require(stamp.tzinfo == timezone.utc and stamp.isoformat(timespec="microseconds") == timing[key])
        budget, elapsed = timing["timeout_seconds"], timing["elapsed_seconds"]
        timeout = receipt["timed_out"]
        _require(type(budget) is float and 0 <= budget <= MAX_WALL_SECONDS
                 and type(elapsed) is float and (finished - started).total_seconds() == elapsed >= 0
                 and type(timeout) is bool and (elapsed < budget or timeout))
        observed, digests = receipt["source_observations"], receipt["source_digests"]
        _check_sources(observed, digests)
        rights = receipt["availability_and_rights"]
        heads = {"zenodo_archive_head": _replay_head(rights["archive_head"])}
        heads.update({name: _replay_head(rights["legacy_portals"][name]) for name in _HEAD[1:]})
        mode = receipt["acquisition_mode"]
        _require(mode in ("PINNED_CLI", "OFFLINE_SUPPLIED"))
        expected = _receipt(frozen_policy(), observed, digests, _assessment(observed, heads, timeout), timing, mode)
        _require(canonical_json(receipt) == canonical_json(expected))
    except _INPUT_ERRORS:
        raise InventorySanitizationError("unsafe CUDF inventory receipt") from None


def _read_signing_key(path):
    """Read a single-link raw key only after path and descriptor identity checks."""
    path = Path(path).absolute()
    custody = {"workflow", "stage0_k0", "stage0_k0_v2", "stage0_k0_v21", "stage0_k0_v22", "raw_cache"}
    suffixes = (".csv", ".zip", ".json", ".jsonl", ".tgz", ".tar", ".gz", ".bz2", ".dudf", ".cudf")
    if custody.intersection(part.lower() for part in path.parts) or path.name.lower().endswith(suffixes):
        raise ValueError("signing keys must be outside data custody")
    if path.resolve(strict=True) != path:
        raise ValueError("signing key links prohibited")

    def check_file(info):
        if not stat.S_ISREG(info.st_mode) or info.st_size != 32 or info.st_nlink != 1:
            raise ValueError("expected a single regular 32-byte signing key file")

    info = path.lstat()
    check_file(info)
    with open(path, "rb", buffering=0,
              opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        opened = os.fstat(stream.fileno())
        check_file(opened)
        if not os.path.samestat(info, opened):
            raise ValueError("signing key changed before opening")
        key = stream.read(33)
        if len(key) != 32:
            raise ValueError("signing key size changed")
        return key


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Turn 13 outcome-stripped Mancoosi metadata inventory")
    parser.add_argument("--output", required=True, type=Path, help="new cudf_metadata_inventory_receipt.json")
    parser.add_argument("--signature-output", type=Path, help="new detached signature file (default stdout)")
    parser.add_argument("--signing-key", type=Path, help="operator's raw 32-byte Ed25519 private key")
    parser.add_argument("--timeout-seconds", type=float, default=MAX_WALL_SECONDS)
    args = parser.parse_args(argv)
    if not 0 <= args.timeout_seconds <= MAX_WALL_SECONDS:
        parser.error("timeout must be between 0 and 180 seconds")
    paths = [args.output] + ([args.signature_output] if args.signature_output else [])
    if (any(p.exists() or p.is_symlink() or not p.parent.is_dir() for p in paths)
            or len({p.resolve() for p in paths}) != len(paths)):
        parser.error("each output requires a distinct new file in an existing directory")

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = (Ed25519PrivateKey.from_private_bytes(_read_signing_key(args.signing_key))
           if args.signing_key else Ed25519PrivateKey.generate())
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    receipt = _run(None, None, args.timeout_seconds, live=True)
    payload = canonical_json(receipt)
    signature = canonical_json(dict(algorithm="Ed25519", public_key_hex=public.hex(),
                                    signature_hex=key.sign(payload).hex(), receipt_sha256=_sha(payload),
                                    one_shot_key=args.signing_key is None))
    with args.output.open("xb") as output:
        output.write(payload)
    if args.signature_output:
        with args.signature_output.open("xb") as detached:
            detached.write(signature)
    else:
        print(signature.decode("ascii"))
    return int(receipt["disposition"] == _INCONCLUSIVE)


if __name__ == "__main__":
    raise SystemExit(main())
