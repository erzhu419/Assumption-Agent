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
from calendar import monthrange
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
    """Only export recognized header values and fixed transport error categories."""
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
    ranges = ranges.lower() if ranges and ranges.lower() in ("bytes", "none") else None
    mime = mime.partition(";")[0].lower() if mime else None
    if mime not in ("application/gzip", "application/x-gzip", "application/x-tar", "application/octet-stream",
                    "text/html", "text/plain", "application/json"):
        mime = None
    reachable = status is not None and 200 <= status < 300
    return dict(status=status, error=error, content_length=length, accept_ranges=ranges,
                content_type=mime, reachable=reachable,
                accepts_ranges=reachable and ranges == "bytes")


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
_LINEAGE_IDS = ("parent_id", "release_id", "near_dup_cluster_id")
_MANIFEST_COLUMNS = ["file", "md5", "distribution", "ancestry", "origin", "submitted", "license",
                     *_LINEAGE_IDS, "near_dup_hash_audit", "mirror_or_derivative_excluded"]


class _Page(HTMLParser):
    """Project prose and link indicators only. Skip all ordinary tables and active content."""

    _BLOCK_TAGS = {"p", "div", "li", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6",
                   "br", "section", "article"}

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
        self.blocks = [_normalize(block) for block in " ".join(self.parts).split("\n") if block.strip()]
        self.text = " ".join(self.blocks)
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
        elif tag in self._BLOCK_TAGS:
            self.parts.append("\n")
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
        elif not self.depth and tag in self._BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif not self.depth:
            # HTML source line breaks are whitespace within a structural block.
            self.parts.append(data.replace("\n", " "))


_GENERIC_TRACK = r"(?:(?:basic |full )?user|custom)"
# Bare "user" and "custom" can start ordinary prose even after a heading.
_LIST_ITEM = rf"(?:paranoid|trendy|{_GENERIC_TRACK}(?=$|[.,:;/&]| and | [/&]))\b"
_NAMED_UTILITY = r"(?:removed|notuptodate|unsat_recommends)"
_UTILITY_LIST_ITEM = re.compile(rf"(?:^|[,;:/&]| and ) *([+-]?{_NAMED_UTILITY}|new utility)\b")
_CRITERION_LABEL = re.compile(
    r"\b(?:paranoid|trendy)\b(?= *(?:\([^()]*\) *)?:)"
    rf"|\b{_GENERIC_TRACK}\b(?= *\([^()]*\btrack\b[^()]*\) *:| (?:track|criteri(?:on|a))\b"
    r"| *: *[^.!?;]{0,80}\b(?:requests?|solutions?|optimi[sz]\w*|criteri(?:on|a)|tracks?|packages?|upgrades?)\b)"
    rf"|\b(?:tracks|criteria) *: *{_LIST_ITEM}"
    rf"(?: *(?:, *(?:and )?|and |/|&) *{_LIST_ITEM})*"
    rf"|(?<!\w)[+-](?:{_NAMED_UTILITY}|new)\b|\b{_NAMED_UTILITY}\b(?= (?:criterion|utility|function)\b)"
)


def _portal(page):
    text = page.text
    labels = []
    for block in page.blocks:
        labels.extend(_CRITERION_LABEL.findall(block))
        # Unsigned "new" needs a companion utility in the same list.
        if "new utility" in block:
            for sentence in re.split(r"[.!?]", block):
                utilities = set(_UTILITY_LIST_ITEM.findall(sentence))
                if "new utility" in utilities and len(utilities) > 1:
                    labels.append("new")
    criteria = _words(" ".join(labels), _CRITERIA)
    tracks = re.search(r"\b(?:tracks?|criteri(?:on|a)|objectives?|optimi[sz]ation)\b", text)
    return dict(editions=_words(text, _EDITIONS),
                zenodo_record_referenced=page.zenodo or bool(_ZENODO_LINK.search(text)),
                tracks_or_criteria_described=bool(tracks or criteria), criteria=criteria,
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
             and value.strip() and not re.search(r"https?://|[<>]", value, re.I))
    return value


_SHA256 = re.compile(r"[0-9a-f]{64}")
_LICENSE_IDS = (None, "cc-by-4.0", "cc-by-sa-4.0", "cc-by-nc-4.0", "cc-by-nc-sa-4.0",
                "cc-by-nd-4.0", "cc-by-nc-nd-4.0", "cc0-1.0", "lgpl-3.0")
_INSTANCE = re.compile(r"\.(?:cudf|dudf)(?:\.bz2)?$", re.I)
_MANIFEST_FILE = re.compile(r"(?:^|[._ -])manifest\.(?:csv|tsv|json|jsonl|txt)$", re.I)
_OUTCOME = re.compile(
    r"\b(?:results?|solutions?|scoreboard|rank(?:ing|ed|s)?|winner|won|timing|runtime|"
    r"benchmark(?:ing)?\s+scores?|scores?|seconds?|milliseconds?|\d+(?:\.\d+)?\s*(?:ms|s)|(?:un)?sat|solvers?)\b"
)


def _tokens(text):
    """Normalize separators for outcome checks without changing the committed text."""
    return re.sub(r"[\s_./:,;()\[\]-]+", " ", _normalize(text).casefold()).strip()


def _check_record(record):
    """Validate the exact blinded projection at acquisition and on receipt replay."""
    _require(record.keys() == {"doi", "metadata", "files"} and record["doi"] == _DOI)
    meta = record["metadata"]
    _require(meta.keys() == {"title_sha256", "creators_sha256", "creator_count", "publication_date",
                             "access_right", "license"})
    _require(_SHA256.fullmatch(meta["title_sha256"]) and _SHA256.fullmatch(meta["creators_sha256"]))
    _require(type(meta["creator_count"]) is int and 1 <= meta["creator_count"] <= 128)
    _require(date.fromisoformat(meta["publication_date"]).isoformat() == meta["publication_date"])
    _require(meta["access_right"] in (None, "open", "embargoed", "restricted", "closed"))
    _require(meta["license"].keys() == {"id"} and meta["license"]["id"] in _LICENSE_IDS)

    files = record["files"]
    counts = ("total_file_count", "other_files_count", "unbundled_instance_file_count",
              "unbundled_manifest_file_count")
    _require(files.keys() == {*counts, "archive_file", "other_files_sha256", "instance_files_manifest_sha256",
                              "prohibited_outcome_filename_detected"})
    archive = files["archive_file"]
    _require(archive.keys() == {"key", "size", "checksum"} and archive["key"] == _ARCHIVE
             and type(archive["size"]) is int and 0 < archive["size"] < 2**63
             and re.fullmatch(r"md5:[0-9a-f]{32}", archive["checksum"]))
    _require(all(type(files[k]) is int and 0 <= files[k] <= _PAGE for k in counts))
    others = files["other_files_count"]
    _require(files["total_file_count"] == others + 1
             and files["unbundled_instance_file_count"] + files["unbundled_manifest_file_count"] <= others)
    digest = files["other_files_sha256"]
    _require(_SHA256.fullmatch(digest) if others else digest is None)
    instances = files["instance_files_manifest_sha256"]
    _require(_SHA256.fullmatch(instances) if files["unbundled_instance_file_count"] else instances is None)
    _require(type(files["prohibited_outcome_filename_detected"]) is bool)


def _record(record):
    """Commit to the remote text and catalog without exposing either in the receipt."""
    meta = record["metadata"]
    title = _normalize(_label(meta["title"], 512))
    # Only titles may use the official competition wording. Check the rest of the title.
    title_terms = re.sub(r"\bsolver competition\b", " ", _tokens(title))
    creators = meta["creators"]
    _require(type(creators) is list and 1 <= len(creators) <= 128)
    creator_labels = []
    for person in creators:
        creator_labels.append(_label(person["name"], 256))
        for field in ("affiliation", "orcid"):
            if person.get(field):
                creator_labels.append(_label(person[field], 256))
    license_id = meta["license"].get("id") if isinstance(meta.get("license"), dict) else None
    metadata = dict(title_sha256=_sha(title.encode()), creators_sha256=_sha(canonical_json(creators)),
                    creator_count=len(creators), publication_date=meta["publication_date"],
                    access_right=meta.get("access_right"), license=dict(id=license_id))
    catalog = {}
    _require(type(record["files"]) is list)
    for item in record["files"]:
        key, size, checksum = item["key"], item["size"], item["checksum"]
        _require(re.fullmatch(r"[\w.-][\w. +_-]{0,254}", key) and key not in (".", "..") and key not in catalog
                 and type(size) is int and 0 < size < 2**63 and re.fullmatch(r"md5:[0-9a-f]{32}", checksum))
        catalog[key] = (size, checksum)
    size, checksum = catalog.pop(_ARCHIVE)
    others = sorted((key, *values) for key, values in catalog.items())
    # Retain the filename/checksum join after discarding the raw catalog.
    instances = sorted([_sha(key.encode("utf-8")), checksum[4:]]
                       for key, (_, checksum) in catalog.items() if _INSTANCE.search(key))
    files = dict(
        archive_file=dict(key=_ARCHIVE, size=size, checksum=checksum),
        total_file_count=1 + len(others), other_files_count=len(others),
        other_files_sha256=_sha(canonical_json(others)) if others else None,
        unbundled_instance_file_count=len(instances),
        instance_files_manifest_sha256=_sha(canonical_json(instances)) if instances else None,
        unbundled_manifest_file_count=sum(bool(_MANIFEST_FILE.search(key)) for key in catalog),
        prohibited_outcome_filename_detected=bool(_OUTCOME.search(title_terms)) or any(
            _OUTCOME.search(_tokens(value)) for value in (*creator_labels, *catalog)),
    )
    projection = dict(doi=record["doi"], metadata=metadata, files=files)
    _check_record(projection)
    return projection


_FIELDS = ("preamble", "package", "version", "installed", "depends", "conflicts", "provides",
           "keep", "request", "install", "remove", "upgrade")
_OPS = ("=", "!=", "<", "<=", ">", ">=")
_SCHEMA_FLAGS = ("cudf_2_0", "universe_closure", "positive_integer_versions",
                 "all_keep_values", "request_operations")
_OPERATOR = re.compile(r"!=|<=|>=|=|<|>")
_FIELD_NAME = r"\b(?:" + "|".join(_FIELDS) + r")\b"
_FIELD_KIND = r"(?:property|field|stanza|feature|operation|obligation|semantics|formula|list|flag|type)"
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
_PROPERTY_TYPES = {
    "installed": ("bool", "boolean"),
    "depends": ("vpkgformula",),
    "conflicts": ("vpkglist", "list"),
    "provides": ("veqpkglist", "vpkglist", "list"),
}
_DECLARED_TYPE = re.compile(
    rf"\b({'|'.join(_PROPERTY_TYPES)})\b(?: (?:property|field|flag|formula|list|type))?"
    r"(?: (?:is(?: of type)?|has type))?:? (?:an? )?"
    r"(bool(?:ean)?|string|int(?:eger)?|posint|nat|float|list|v(?:eq)?pkg\w*|enum|ident|text)\b"
)
_CONTRACTIONS = {
    "aren't": "are not", "isn't": "is not", "doesn't": "does not",
    "don't": "do not", "can't": "cannot", "won't": "will not",
}
_CONTRACTION = re.compile(r"\b(?:" + "|".join(_CONTRACTIONS) + r")\b")
_NEGATION = r"\b(?:not|no|never|cannot|forbid\w*|disallow\w*|prohibit\w*|unsupported|undefined)\b"
_NEGATED_TYPE = re.compile(rf"{_NEGATION}|\b(?:optional|soft|non[- ]boolean)\b")
_NEGATED_DOMAIN = rf"(?:{_NEGATION}|\bexclude[ds]?\b)"
_PROPERTY_REF = rf"\b(?:{'|'.join(_PROPERTY_EVIDENCE)})\b(?: {_FIELD_KIND})?"
_PROPERTY_DENIAL = re.compile(
    rf"{_PROPERTY_REF}(?: (?:and|or) (?:the )?{_PROPERTY_REF})? "
    r"(?:(?:is|are|do|does|must|may|has|have|declares?|requires?) )?(?:an? )?"
    r"(?:\b(?:optional|soft|non[- ]boolean|unsupported|undefined|forbid\w*|disallow\w*|prohibit\w*)\b"
    r"|\b(?:not|no|never|cannot)\b (?:\w+ ){0,2}"
    r"\b(?:hard|constraint\w*|bool(?:ean)?|supported|specified|defined|provided|virtual|dependenc\w*|conflict\w*|required|enforced)\b)"
)
_WHETHER_INSTALLED = re.compile(
    r"\bwhether (?:or not )?[^.;]{0,60}?\binstalled(?: or not)?\b"
    r"|\binstalled or not\b"
)
_DENIED_MEANING = {
    field: re.compile(
        rf"(?:{_NEGATION}|\bnon[- ]boolean\b) (?:\w+ ){{0,3}}(?:{hints})\b"
        if field == "installed" else
        rf"(?:{_NEGATED_TYPE.pattern}) (?:\w+ ){{0,3}}(?:{hints})\b"
    )
    for field, hints in _PROPERTY_EVIDENCE.items()
}
_KEEP_VALUES = ("version", "package", "feature", "none")
_REQUEST_OPERATIONS = ("install", "remove", "upgrade")


def _windows(text, pattern, radius):
    for match in re.finditer(pattern, text):
        yield text[max(0, match.start() - radius):match.end() + radius]


def _declares_domain(text, field, values, evidence, limit):
    """Require a local declaration and veto contradictory declarations of any member."""
    supported = False
    member = rf"\b(?:{'|'.join(values)})\b"
    value_denial = (
        r"\b(?:unsupported|undefined|forbid\w*|disallow\w*|prohibit\w*|exclude[ds]?"
        r"|not (?:a )?(?:valid|supported|allowed|permitted|specified|defined))\b"
    )
    denial = re.compile(
        r"(?:\b(?:forbid\w*|disallow\w*|prohibit\w*|exclud(?:e[ds]?|ing)|except|without"
        r"|unsupported|undefined|cannot)\b"
        rf"|\b(?:does|do) not (?:allow|permit|support|specify|define|include)\b"
        rf"|\bnot (?:allowed|permitted|supported|valid)\b) (?:\w+ ){{0,4}}{member}"
        rf"|{member} (?:(?:is|are|operation|value|request) ){{0,3}}{value_denial}"
    )
    members = rf"{member}(?:,? {member})*(?:,? (?:and|or|&) {member})?"
    restricted = re.compile(rf"\bonly (?:the )?{members}|{members}(?: (?:values?|operations?))? only\b")
    for match in re.finditer(rf"\b{field}\b", text):
        after = re.split(r"[.;]\s+", text[match.end():match.end() + limit], maxsplit=1)[0]
        before = re.split(r"[.;]\s+", text[max(0, match.start() - limit):match.start()])[-1]
        scope = before + field + after
        # A denial of a member overrides any other declaration. Negations about
        # fulfillment or effects cannot supply evidence or cancel a valid list.
        if denial.search(scope):
            return False
        declaration = scope if field == "request" else after
        # A later mention outside an "only" list cannot add a missing operation.
        if any(len(_words(m[0], values)) < len(values) for m in restricted.finditer(declaration)):
            return False
        if (not re.search(_NEGATED_DOMAIN, scope) and re.search(evidence, declaration)
                and len(_words(declaration, values)) == len(values)):
            supported = True
    return supported


def _schema(text):
    """Require field names and local evidence for types, domains and operations."""
    text = _CONTRACTION.sub(lambda m: _CONTRACTIONS[m[0]], text.replace("’", "'"))
    # A default value and the two states of a Boolean flag are not denials.
    cleaned = text.replace("installed bool optional false", "installed bool default false")
    cleaned = _WHETHER_INSTALLED.sub("installed boolean flag", cleaned)
    denied = {word for pattern in (_DENIAL, _PROPERTY_DENIAL) for match in pattern.finditer(cleaned)
              for word in re.findall(_FIELD_NAME, match[0])}
    denied.update(field for field, kind in _DECLARED_TYPE.findall(text)
                  if kind not in _PROPERTY_TYPES[field])
    supported = set()
    for clause in re.split(r"[.;]\s+", cleaned):
        # Keep a type or meaning in the same clause as the property it describes.
        for field, hints in _PROPERTY_EVIDENCE.items():
            if field not in clause:
                continue
            for window in _windows(clause, rf"\b{field}\b", 115):
                if _NEGATED_TYPE.search(window):
                    if _DENIED_MEANING[field].search(window):
                        denied.add(field)
                elif re.search(rf"\b(?:{hints})\b", window):
                    supported.add(field)
    fields = [word for word in _words(text, _FIELDS) if word not in denied]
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
    keep = {"version", "package", "keep"} <= set(fields) and _declares_domain(
        text, "keep", _KEEP_VALUES, r":|\b(?:enum(?:eration)?|values?|allows?|accepts?|one of)\b", 220)
    request = {"request", *_REQUEST_OPERATIONS} <= set(fields) and _declares_domain(
        text, "request", _REQUEST_OPERATIONS,
        r":|\b(?:specifies|allows?|permits?|supports?|includes?|contains?|can|operations|properties)\b", 450)
    return dict(fields=fields, typed_properties=properties, operators=[op for op in _OPS if op in operators],
                cudf_2_0=bool(re.search(r"\bcudf\b.{0,90}\b2\.0\b", text)),
                universe_closure=universe, positive_integer_versions=versions,
                all_keep_values=keep, request_operations=request)


def _semantics(spec, primer):
    fields = spec.get("fields", [])
    typed = set(spec.get("typed_properties", []))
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
_DATE_RANGE = re.compile(
    rf"\bfrom {_DATE.pattern} to {_DATE.pattern}|\bbetween {_DATE.pattern} and {_DATE.pattern}")
_BENCHMARK = r"(?:problems?|benchmarks?|instances?)"
_CREATED = r"(?:generated|created|constructed|synthesized)"
_ARTIFICIAL = rf"(?:synthetic\w*|artificial\w*|random(?:ly)? {_CREATED})"
_ARTIFICIAL_ORIGIN = re.compile(
    rf"\b(?:{_ARTIFICIAL}|simulators?|simulated|generators?|auto[- ]?generated|"
    r"random(?:ly)? (?:submitted|sources?|dudfs?|reports?)|fuzz(?:ers?|ed)?|scripted|bots?)\b")
_EXCLUDED_GENERATION = re.compile(
    r"\b(?:excludes?|excluding|omits?|omitting|free of|contains? no|without|no)\b.{0,40}"
    rf"(?:{_ARTIFICIAL_ORIGIN.pattern}|\b(?:generated|random\w*)\b)")
_GENERATED = re.compile(
    rf"\b(?:{_ARTIFICIAL} (?:(?:{_CREATED}|[0-9]+|cudf|misc|upgrade) ){{0,3}}{_BENCHMARK}"
    rf"|{_BENCHMARK} (?:(?:are|were|is|was|have|been|{_CREATED}) ){{1,4}}{_ARTIFICIAL}"
    r"|(?:benchmark|problem) generators?)\b")
_GENERATED_FROM_SOURCE = re.compile(
    r"\bgenerated (?:and collected )?(?:from|by)\b.*?\b"
    r"(?:users?|communit(?:y|ies)|distributions?|editors?|dudfs?|meta[- ]installers?)\b"
    r"|\b(?:user|community) requests?\b")
_SUBMITTED = re.compile(r"\b(?:submitted|contributed|collected|gathered|received|sent|uploaded|provided)\b")
_COLLECTION_TOOLS = re.compile(
    r"\b(?:tools?|clients?|infrastructure) (?:to collect|for collecting) "
    r"(?:dudfs?(?: reports?)?|upgrade problem reports?) from (?:their )?(?:respective )?(?:end[- ])?users?\b")
_REAL = re.compile(
    r"\b(?:authentic|genuine|real(?:-world)?|community|communities|actual|humans?|users?|historical"
    r"|(?:vendors?|distribution editors?) (?:have )?(?:collected|gathered|received)"
    r"|(?:collected|gathered|received) by (?:the |all )?(?:vendors?|distribution editors?))\b")
_TRANSLATION = re.compile(
    r"\b(?:translat|convert|transform)\w* (?:\w+ ){0,4}dudfs?\b.{0,60}\b(?:to|into) (?:\w+ ){0,4}cudf\b"
    r"|\bdudfs?\b.{0,80}\b(?:translat|convert|transform)\w*.{0,60}\b(?:to|into) (?:\w+ ){0,4}cudf\b"
    r"|\bdudf[- ]to[- ]cudf\b")


def _collection_day(value, *, end=False):
    """Expand a stated year or month only when comparing inclusive bounds."""
    day = date.fromisoformat(value + "-01" * (2 - value.count("-")))
    if end and len(value) == 4:
        return day.replace(month=12, day=31)
    if end and len(value) == 7:
        return day.replace(day=monthrange(day.year, day.month)[1])
    return day


def _valid_collection_date(value):
    if not re.fullmatch(_ISO_DATE, value):
        return False
    try:
        _collection_day(value)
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


def _collection_windows(clause, *, explicit_period):
    """Separate declared intervals from incidental dates in collection prose."""
    for interval in _DATE_RANGE.finditer(clause):
        if not explicit_period:
            # Without a period label, require a collection verb next to the range.
            before, after = clause[:interval.start()], clause[interval.end():]
            verb = r"\b(?:submitted|received|collected|gathered)\b"
            if not (re.search(verb + r" $", before) or re.match(r",? (?:we |users? )?" + verb, after)):
                continue
        bounds = list(_collection_dates(interval[0]))
        _require(len(bounds) == 2)
        yield bounds


def _d53(text):
    """Attribute totals, dates and contributors only in affirmative collection statements."""
    mentioned = sorted({_NAMES[x] for x in re.findall(_DIST, text)})
    contributors, counts, totals, dates = set(), set(), set(), set()
    periods = set()
    window = None
    authentic = generated = submitted = translated = False
    previous_collection = False
    for clause in re.split(r"[.!?;]\s+|\s+(?:whereas|but|while)\s+", text):
        continuation = previous_collection and re.match(
            r"^(?:these|those|the submitted) (?:dudfs?|reports?|requests?|submissions?|upgrade problems?) "
            r"(?:came|come|originated|were received|were submitted|were collected) (?:from|by|in) ", clause)
        previous_collection = False
        if len(clause) > 1200:
            continue
        # A trailing exclusion does not negate a preceding collection statement.
        exclusion = _EXCLUDED_GENERATION.search(clause)
        if exclusion:
            clause = clause[:exclusion.start()]
        if re.search(r"n['’]t\b|\b(?:no|not|never|cannot|without|neither|hypothetical|zero|(?<!\.)0"
                     r"|non[- ]?(?:community|human|user))\b", clause):
            continue
        dudf = re.search(r"\bdudfs?\b", clause)
        translation = dudf and _TRANSLATION.search(clause)
        if translation:
            translated = True
        if re.search(r"\b(?:can|could|would|will|should|might|may(?! [0-9])|possible|planned|expected|needed|target)\b",
                     clause):
            continue
        if _ARTIFICIAL_ORIGIN.search(clause):
            # An automated submission is never community evidence, even when
            # the clause also mentions users or names the distributions.
            artificial_reports = re.search(r"\b(?:dudfs?|reports?|submissions?)\b", clause)
            benchmark = _GENERATED.search(clause) or _REPORT.search(clause)
            if artificial_reports or (benchmark and not translation and not _GENERATED_FROM_SOURCE.search(clause)):
                generated = True
            continue
        submission = _SUBMITTED.search(clause)
        if _COLLECTION_TOOLS.search(clause) or (dudf and re.search(
                r"\bfrom end[- ]users? to distribution editors?\b", clause)):
            submitted = True
        if (dudf and re.search(r"\b(?:submi\w*|upload\w*|sent|send\w*)\b", clause)
                and re.search(r"\b(?:clients?|tools?)\b", clause)):
            submitted = True
        numbers = _COUNT.findall(clause) + _TOTAL.findall(clause)
        community = bool(_REPORT.search(clause) and _REAL.search(clause) and (submission or numbers))
        period = bool(re.search(r"\bcollection (?:window|period)\b", clause))
        if period:
            periods.update(_collection_dates(clause))
        if period or (community and submission):
            for bounds in _collection_windows(clause, explicit_period=period):
                # Do not silently select one of several contradictory windows.
                _require(window is None or window == bounds)
                window = bounds
        if not (continuation or community):
            continue
        previous_collection = not continuation
        authentic = True
        totals.update(map(int, numbers))
        for first, second in _CONTRIBUTORS.findall(clause):
            contributors.update(_NAMES[name] for name in re.findall(_DIST, first or second))
        for n in _DIST_COUNT.findall(clause):
            counts.add(int(n) if n.isdigit() else _NUMBERS.index(n))
        dates.update(_collection_dates(clause))
    if authentic:
        dates.update(periods)
    elif window:
        dates.update(window)
    return dict(mentioned_distributions=mentioned, contributing_distributions=sorted(contributors),
                stated_distribution_counts=sorted(counts), stated_report_counts=sorted(totals),
                collection_date_mentions=sorted(dates), collection_window_bounds=window,
                real_community_reports_documented=authentic,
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


_SHARED_ROOTS = {"Ubuntu": "Debian", "Mageia": "Mandriva", "openSUSE": "SUSE",
                 "Fedora": "Red Hat", "CentOS": "Red Hat"}


def _check_manifest(manifest, observed, acquired_on):
    """Require a complete attestation for each instance, including opaque lineage IDs."""
    _require(type(manifest) is list)
    if not manifest:
        return
    record = observed["zenodo_record_json"]
    d53 = observed["deliverable_d53_pdf"]
    contributors = d53["contributing_distributions"]
    _require("cudf_portal_html" in observed and len(manifest) == record["files"]["unbundled_instance_file_count"])
    publication = date.fromisoformat(record["metadata"]["publication_date"])
    earliest = date(2005, 1, 1)
    _require(earliest <= publication <= acquired_on)
    latest = publication
    bounds = d53["collection_window_bounds"]
    if bounds is not None:
        start, end = _collection_day(bounds[0]), _collection_day(bounds[1], end=True)
        _require(start <= end <= publication)
        earliest, latest = max(earliest, start), end
    columns = {"file_sha256", *_MANIFEST_COLUMNS[1:]}
    for row in manifest:
        _require(row.keys() == columns)
        _require(_SHA256.fullmatch(row["file_sha256"]) and re.fullmatch(r"[0-9a-f]{32}", row["md5"]))
        distro = row["distribution"]
        _require(distro in contributors and row["ancestry"] == _SHARED_ROOTS.get(distro, distro))
        _require(row["origin"] == "community" and row["license"] == "cc-by-4.0")
        _require(all(_SHA256.fullmatch(row[k]) for k in _LINEAGE_IDS))
        _require(row["near_dup_hash_audit"] == row["mirror_or_derivative_excluded"] == "verified")
        submitted = row["submitted"]
        _require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", submitted))
        # All timestamps are UTC. Both ends of the admissible interval are inclusive.
        stamp = datetime.fromisoformat(submitted[:-1] + "+00:00")
        _require(earliest <= stamp.date() <= latest)
    for key in ("file_sha256", "md5"):
        _require(len({row[key] for row in manifest}) == len(manifest))
    pairs = sorted([row["file_sha256"], row["md5"]] for row in manifest)
    _require(_sha(canonical_json(pairs)) == record["files"]["instance_files_manifest_sha256"])


def _manifest(rows, catalog, observed, acquired_on):
    """Join the optional portal table to the raw catalog before blinding filenames."""
    if not rows or [v.casefold() for v in rows[0]] != _MANIFEST_COLUMNS:
        return []
    files = {f["key"]: f["checksum"][4:] for f in catalog if _INSTANCE.search(f["key"])}
    observations = []
    for row in rows[1:]:
        _require(len(row) == len(_MANIFEST_COLUMNS) and files.pop(row[0], None) == row[1])
        observations.append(dict(zip(_MANIFEST_COLUMNS[1:], row[1:]), file_sha256=_sha(row[0].encode())))
    _require(not files)
    _check_manifest(observations, observed, acquired_on)
    return observations


def _independent_lineages(manifest):
    """Multiple instances may share evidence only within one distribution."""
    owners = {}
    for row in manifest:
        for field in ("ancestry", *_LINEAGE_IDS):
            if owners.setdefault((field, row[field]), row["distribution"]) != row["distribution"]:
                return False
    return True


def _availability(record, heads, code, manifest):
    metadata = record["metadata"] if record else {}
    files = record["files"] if record else {}
    archive = files.get("archive_file")
    head = heads["zenodo_archive_head"]
    license_id = metadata.get("license", {}).get("id")
    unbundled = bool(files.get("unbundled_instance_file_count") or files.get("unbundled_manifest_file_count"))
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
                monolithic_archive_only=files.get("total_file_count") == 1,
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


def _assessment(observed, heads, timeout, acquired_on):
    record = observed.get("zenodo_record_json")
    provenance = _provenance(observed.get("deliverable_d53_pdf"))
    manifest = observed["provenance_manifest"]
    _check_manifest(manifest, observed, acquired_on)
    rights = _availability(record, heads, observed.get("libcudf_copying"), manifest)
    semantics = _semantics(observed.get("spec_tr3_pdf", {}), observed.get("cudf_primer_html", {}))
    missing = [name for name in _REQUIRED if name not in observed]
    count = provenance["documented_authentic_distributions_count"] if provenance else 0
    roots = sorted({r["ancestry"] for r in manifest})
    failure = None
    if timeout or missing:
        disposition = _INCONCLUSIVE
        failure = "TIMEOUT" if timeout else "REQUIRED_SOURCE_UNAVAILABLE"
    elif record["files"]["prohibited_outcome_filename_detected"]:
        disposition, failure = _INCONCLUSIVE, "PROHIBITED_OUTCOME_METADATA"
    elif (not rights["open_access"] or rights["archive_license"] != "CC BY 4.0"
          or not semantics["all_core_cudf_semantics_specified"]):
        disposition = _INCOMPATIBLE
    elif not provenance["real_community_reports_documented"]:
        disposition, failure = _INCONCLUSIVE, "COMMUNITY_ORIGIN_UNRESOLVED"
    elif rights["head_size_matches_record"] is False:
        disposition, failure = _INCONCLUSIVE, "ARCHIVE_SIZE_MISMATCH"
    elif (count is not None and count >= 5 and len(roots) >= 5 and provenance["distribution_evidence_consistent"]
          and rights["unbundled_file_manifest_available"] and _independent_lineages(manifest)):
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


def _observe(sources, head_responses, deadline, acquired_on):
    _require(type(sources) is dict and sources.keys() <= set(_GET)
             and type(head_responses) is dict and head_responses.keys() <= set(_HEAD))
    heads = _empty_heads()
    for name, raw in head_responses.items():
        try:
            heads[name] = _head(raw)
        except _INPUT_ERRORS:
            heads[name] = _head(dict(status=None, error="TRANSPORT_ERROR"))
    observed, digests = {}, {}
    rows, catalog = [], []
    for name in _GET:
        _remaining(deadline)
        raw = sources.get(name)
        if type(raw) is not bytes or not 0 < len(raw) <= PINNED_SOURCES[name]["max_bytes"]:
            continue
        try:
            if name == "zenodo_record_json":
                record = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
                item = _record(record)
                catalog = record["files"]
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
    try:
        observed["provenance_manifest"] = _manifest(rows, catalog, observed, acquired_on)
    except _INPUT_ERRORS:
        observed["provenance_manifest"] = []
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
            observed, digests, heads = _observe(sources, head_responses, deadline, started.date())
            assessment = _assessment(observed, heads, False, started.date())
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
        assessment = _assessment(observed, heads, timeout, started.date())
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
                         "stated_distribution_counts", "stated_report_counts", "collection_date_mentions",
                         "collection_window_bounds"))
    _subset(item["mentioned_distributions"], sorted(_DISTRIBUTIONS))
    _subset(item["contributing_distributions"], item["mentioned_distributions"])
    for key, limit in (("stated_distribution_counts", 99), ("stated_report_counts", 99999999)):
        numbers = item[key]
        _require(numbers == sorted(set(numbers)) and all(type(n) is int and 1 <= n <= limit for n in numbers))
    dates = item["collection_date_mentions"]
    _require(dates == sorted(set(dates)) and all(_valid_collection_date(d) for d in dates))
    bounds = item["collection_window_bounds"]
    if bounds is not None:
        _require(type(bounds) is list and len(bounds) == 2 and all(d in dates for d in bounds))
    if not item["real_community_reports_documented"]:
        _require(dates == sorted(set(bounds or [])))
        _require(not any(item[k] for k in ("stated_distribution_counts", "stated_report_counts",
                                           "contributing_distributions")))


def _check_sources(observed, digests):
    _require(type(observed) is dict and type(digests) is dict and digests.keys() <= set(_GET)
             and observed.keys() == digests.keys() | {"provenance_manifest"})
    for name, digest in digests.items():
        _require(digest.keys() == {"file_bytes", "file_sha256"} and type(digest["file_bytes"]) is int
                 and 0 < digest["file_bytes"] <= PINNED_SOURCES[name]["max_bytes"]
                 and _SHA256.fullmatch(digest["file_sha256"]))
        item = observed[name]
        if name == "zenodo_record_json":
            _check_record(item)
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
        assessment = _assessment(observed, heads, timeout, started.date())
        expected = _receipt(frozen_policy(), observed, digests, assessment, timing, mode)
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
