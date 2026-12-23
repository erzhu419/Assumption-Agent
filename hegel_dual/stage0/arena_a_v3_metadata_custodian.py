"""Turn 14 §3. Screen the locked Arena A catalog without acquiring observations.

Only main() initiates acquisition. evaluate_metadata_inventory() accepts in-memory
documents by endpoint alias. Links, file lists and references never define inputs.
Catalog scale is an upper bound, never affirmative evidence of independence.
The screen cannot release data, select a panel or spend statistical error.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import stat
import time
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from types import MappingProxyType
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import arena_a_v3_partition_design as design

TURN14_RULING_SHA256 = "3d11643531610b9be01f4a24f5f3545c06a4ed0930ad06ce239aaebf20a33af7"
SPEC_SHA256 = "860226f633eeab835f1dce58084bcbc838ba02966d380335ecc3dd0c024d146d"
SCHEMA_VERSION = "hegel_dual.arena_a_v3.metadata_custodian.v1"
MAX_WALL_SECONDS = 180.0
MAX_BYTES = 512 * 1024
K_MIN = design.K_MIN
CONFIRMATION_PLAN = design.CONFIRMATION_PLAN
_MINIMUM = design.PoolRequirements()
_CLOCK = "UTC start plus monotonic elapsed time"
_STOP = "STOP_OPTIMISTIC_UPPER_BOUND_BELOW_8"
_HOLD = "HOLD_UNRESOLVED_METADATA_OR_RIGHTS"
_INCONCLUSIVE = "INCONCLUSIVE_FETCH_OR_TIMEOUT"
_PASS = "METADATA_FEASIBILITY_CANDIDATE_FOR_GLOBAL_GRAPH_AUDIT"
_UNRESOLVED = "CONFLICTING_OR_UNRESOLVED_LICENSE"
_BLOCKED = "BLOCKED_INELIGIBLE_LICENSE"
_MISSING = "FETCH_UNAVAILABLE"
_VERIFIED = "SEPARATE_METADATA_VERIFIED"
_BUNDLED = "METADATA_BUNDLED_OR_UNRESOLVED"
_PROHIBITED = (
    "response_files_downloaded", "measurement_archives_opened", "covariate_series_read",
    "outcome_summaries_parsed", "v1_4_or_v2_0_views_opened", "k0_census_runs",
    "live_llm_calls", "candidates_added_outside_catalog", "sites_split_below_parent",
)


def _position_floor(position):
    # Use the allocator's own role and bundle reservations before calibration.
    empty = design.ProjectDesignSpec("floor", ("floor",), ())
    floors = design._portfolio_floors(empty, _MINIMUM, position)
    return sum(max(r.min_components, r.min_paired) for r in floors.values())


POSITION_FLOORS = tuple(_position_floor(i) for i in range(1, K_MIN + 1))
MIN_COMPONENTS = min(POSITION_FLOORS)
TOTAL_COMPONENTS = sum(POSITION_FLOORS)


@lru_cache(maxsize=260)
def _iid_power(j, usable):
    plan = CONFIRMATION_PLAN
    result = design.prospective_crossing_power(
        distribution={0: Fraction(1, 5), 1: Fraction(4, 5)}, j=j, m_j=1,
        p=Fraction(1, 10), stake=Fraction(40, 9), budget=plan.budget,
        fixed_cost=plan.fixed_cost, probe_cost=plan.probe_cost,
        unavailable=plan.max_probes - usable,
    )
    if result.power is None or result.n != usable:
        raise ValueError("exact funded power unavailable")
    return result.power


def power_sensitivity():
    """Illustrative IID sensitivity only. A paid missing probe consumes its price."""
    result = []
    for n in (CONFIRMATION_PLAN.max_probes, CONFIRMATION_PLAN.max_probes - 1):
        power = _iid_power(20, n)
        result.append(dict(j=20, usable_probes=n, numerator=power.numerator,
                           denominator=power.denominator, passes_90_percent=power >= Fraction(9, 10)))
    return result


@dataclass(frozen=True, slots=True)
class Candidate:
    sources: tuple[str, ...]
    exclusive_groups: tuple[str, ...] = ()
    structural_ceiling: int | None = None
    temporal: bool = False


_P8 = "P8_INDUSTRIAL_SENSOR"
_WIND = "WIND_SCADA_FEDERATION"
_R2 = "R2_HYDROLOGY_RESERVE"
_FARMS = ("care_v6", "kelmarsh", "penmanshiel")
CATALOG = MappingProxyType({
    "P1_CAMELS_GB": Candidate(("eidc",)),
    "P2_BDG2": Candidate(("bdg2", "bdg2_v1_license", "bdg2_master_license"), structural_ceiling=19),
    "P3_NREL_PVDAQ": Candidate(("pvdaq",)),
    "P4_MIT_BATTERY": Candidate(("matr", "battery_faq"), temporal=True),
    "P5_UK_EOH": Candidate(("ukds_info", "ukds_catalog")),
    "P6_EPA_AQS": Candidate(("epa_airdata", "epa_rights")),
    "P7_NOAA_USCRN": Candidate(("uscrn", "stations", "noaa_rights")),
    "P8A_QUANT": Candidate(("quant",), (_P8,), temporal=True),
    "P8B_CARE_FED": Candidate((*_FARMS, "hill_of_towie"), (_P8, _WIND), 6),
    "R1_UK_AURN": Candidate(("aurn", "defra_rights")),
    "R2A_CAMELS_CL": Candidate(("pangaea",), (_R2,)),
    "R2B_CAMELS_US": Candidate(("ucar",), (_R2,)),
    "R3_WIND_FED_ALT": Candidate((*_FARMS, "engie"), (_WIND,), 6),
    "R4_BEARINGS": Candidate(("xjtu", "pcoe"), structural_ceiling=15 + 17, temporal=True),
})
CATALOG_ORDER = tuple(CATALOG)
EXCLUSIVE_GROUPS = MappingProxyType({k: v.exclusive_groups for k, v in CATALOG.items()})

_HTML = ("text/html",)
_JSON = ("application/json",)
_TEXT = ("text/plain",)
_ZENODO = "https://zenodo.org/api/records/"
_BDG = "https://raw.githubusercontent.com/buds-lab/building-data-genome-project-2/"
# Keep literal authority independent of any policy snapshot or caller-supplied mapping.
_ROUTES = (
    ("eidc", "https://catalogue.ceh.ac.uk/documents/9a46d428-958f-4ac1-86eb-94eee70c0955", _HTML),
    ("bdg2", _ZENODO + "3887306", _JSON),
    ("bdg2_v1_license", _BDG + "v1.0/LICENSE", _TEXT),
    ("bdg2_master_license", _BDG + "master/LICENSE", _TEXT),
    ("pvdaq", "https://data.openei.org/submissions/4568", _HTML),
    ("matr", "https://data.matr.io/1/projects/5c48dd2bc625d700019f3204", _HTML),
    ("battery_faq", "https://batteryarchive.org/faq.html", _HTML),
    ("ukds_info", "https://doc.ukdataservice.ac.uk/doc/9050/mrdoc/UKDA/UKDA_Study_9050_Information.htm", _HTML),
    ("ukds_catalog", "https://datacatalogue.ukdataservice.ac.uk/studies/study/9050", _HTML),
    ("epa_airdata", "https://aqs.epa.gov/aqsweb/airdata/download_files.html", _HTML),
    ("epa_rights", "https://www.epa.gov/outdoor-air-quality-data/do-i-need-request-permission-use-monitoring-data-and-graphics-airdata", _HTML),
    ("uscrn", "https://www.ncei.noaa.gov/access/crn/overview.html", _HTML),
    ("stations", "https://www.ncei.noaa.gov/pub/data/uscrn/products/stations.tsv",
     ("text/plain", "text/csv", "text/tab-separated-values")),
    ("noaa_rights", "https://library.noaa.gov/blogs/news-research-highlights/question-of-the-quarter-noaacopyright", _HTML),
    ("quant", _ZENODO + "10775692", _JSON),
    ("care_v6", _ZENODO + "15846963", _JSON),
    ("kelmarsh", _ZENODO + "16807551", _JSON),
    ("penmanshiel", _ZENODO + "16807304", _JSON),
    ("hill_of_towie", _ZENODO + "22662930", _JSON),
    ("aurn", "https://www.gov.uk/guidance/air-pollution-monitoring-automatic-urban-and-rural-network-aurn", _HTML),
    ("defra_rights", "https://uk-air.defra.gov.uk/data/gis-licences", _HTML),
    ("pangaea", "https://doi.pangaea.de/10.1594/PANGAEA.894885", _HTML),
    ("ucar", "https://data.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-for-large-sample-studies", _HTML),
    ("engie", "https://opendata-renewables.engie.com/", _HTML),
    ("xjtu", "https://biaowang.tech/xjtu-sy-bearing-datasets/", _HTML),
    ("pcoe", "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/", _HTML),
)


def _pins():
    return {name: MappingProxyType(dict(url=url, method="GET", max_bytes=MAX_BYTES,
                                        content_types=types)) for name, url, types in _ROUTES}


PINNED_CATALOG_ENDPOINTS = MappingProxyType(_pins())


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _sha(raw):
    return sha256(raw).hexdigest()


def _require(ok):
    if not ok:
        raise ValueError("invalid public metadata evidence")


def _integer(n, low=0, high=MAX_BYTES):
    return type(n) is int and low <= n <= high


def _digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


class _DeadlineExpired(Exception):
    """Escape handlers for ordinary per-endpoint transport errors."""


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
        raise OSError("exclusive wall timer unavailable")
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
    matches = [v for k, v in headers.items() if k.lower() == name.lower()]
    _require(len(matches) <= 1)
    return matches[0].strip() if matches else None


def _check_bytes(raw):
    _require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES and b"\0" not in raw
             and not raw.startswith((b"PK\x03\x04", b"PK\x05\x06", b"\x1f\x8b", b"BZh", b"\xfd7zXZ",
                                     b"PAR1", b"\x89HDF", b"MATLAB ", b"CDF\x01", b"CDF\x02"))
             and raw[257:262] != b"ustar")


def _read_document(response, name):
    pin = PINNED_CATALOG_ENDPOINTS[name]
    _require(response.status == 200 and response.geturl() == pin["url"])
    h = response.headers
    mime = _header(h, "Content-Type")
    length = _header(h, "Content-Length")
    transfer = _header(h, "Transfer-Encoding")
    limit = pin["max_bytes"]
    _require(mime and mime.partition(";")[0].lower().strip() in pin["content_types"]
             and re.fullmatch(r'[^;,]+(?:;\s*charset\s*=\s*(?:"[\w-]+"|[\w-]+))?', mime, re.I)
             and _header(h, "Content-Disposition") in (None, "inline")
             and _header(h, "Content-Range") is None and _header(h, "Location") is None
             and _header(h, "Content-Encoding") in (None, "identity")
             and (transfer is None or (length is None and transfer.lower() == "chunked"))
             and (length is None or (re.fullmatch("[0-9]{1,10}", length) and 0 < int(length) <= limit)))
    # Never read even one sentinel byte over the ceiling. Saturation without a
    # length cannot distinguish a complete record from a truncated prefix.
    # Stop at the prefix on a mislabeled binary response, before requesting
    # the rest of the body. Never decompress or inspect archive members.
    prefix = response.read(min(512, int(length) if length else limit))
    _check_bytes(prefix)
    raw = prefix
    if len(prefix) == 512:
        raw += response.read(limit - len(prefix))
    _require(len(raw) == int(length) if length is not None else len(raw) < limit)
    _check_bytes(raw)
    return raw


def fetch_pinned_sources(deadline):
    """Single pass over distinct pinned URLs. No retries, archive probes or link traversal."""
    _require(PINNED_CATALOG_ENDPOINTS == _pins())
    _remaining(deadline)
    opener = build_opener(_NoRedirect())
    for name, url, types in _ROUTES:
        request = Request(url, method="GET", headers={"Accept-Encoding": "identity",
                                                      "Accept": ", ".join(types)})
        try:
            with opener.open(request, timeout=min(12.0, _remaining(deadline))) as response:
                raw = _read_document(response, name)
        except HTTPError as exc:
            exc.close()
            raw = None
        except (OSError, HTTPException, ValueError) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            raw = _TIMEOUT if isinstance(reason, TimeoutError) else None
        yield name, raw
        _remaining(deadline)


_TIMEOUT = object()


# Public data terms only. A web page footer, article or software license is
# never sufficient to establish a data grant.
_ALLOWED = frozenset(("CC_BY_4_0", "CC_BY_SA_4_0", "OGL_V3_0", "PUBLIC_DOMAIN"))
_DENIED = frozenset(("OGL_V2_0", "NC", "ND", "MIT"))
_TERMS = _ALLOWED | _DENIED | {"UNKNOWN"}
_LICENSE_PATTERNS = (
    ("NC", r"(?:cc |creative commons )?(?:by nc(?: sa| nd)?|attribution noncommercial(?: sharealike| noderivatives)?)(?: [1-4]\.0)?"),
    ("ND", r"(?:cc |creative commons )?(?:by nd|attribution noderivatives)(?: [1-4]\.0)?"),
    ("CC_BY_SA_4_0", r"(?:cc |creative commons )?(?:by sa|attribution sharealike|attribution share alike) 4\.0"),
    ("CC_BY_4_0", r"(?:cc |creative commons )?(?:by|attribution) 4\.0"),
    ("OGL_V2_0", r"(?:uk )?(?:ogl|open government licen[cs]e)(?: for public sector information)? (?:v(?:ersion)? ?)?2(?:\.0)?"),
    ("OGL_V3_0", r"(?:uk )?(?:ogl|open government licen[cs]e)(?: for public sector information)? (?:v(?:ersion)? ?)?3(?:\.0)?"),
    ("PUBLIC_DOMAIN", r"(?:u\.?s\.? )?public domain"),
    ("MIT", r"(?:the )?mit(?: licen[cs]e)?"),
)


def _normal(value):
    return " ".join(value.lower().split())


def _term(value):
    if type(value) is not str or len(value) > 300:
        return "UNKNOWN"
    value = _normal(value).strip(" .").removeprefix("the ")
    value = re.sub(r" \(ogl\)| \(cc by(?:-sa)? 4\.0\)$", "", value)
    value = re.sub(r"\bv\.(?=[23])", "v", value)
    cc = re.fullmatch(r"https?://(?:www\.)?creativecommons\.org/licenses/(by(?:-nc)?(?:-sa|-nd)?)/([1-4]\.0)/?", value)
    ogl = re.fullmatch(r"https?://(?:www\.)?nationalarchives\.gov\.uk/doc/open-government-licence/"
                       r"version/([23])(?:\.0)?/?", value)
    spdx = re.fullmatch(r"(?:https?://spdx\.org/licenses/)?(ogl-uk-[23]\.0|cc-by(?:-sa)?-4\.0)/?", value)
    if cc:
        value = "cc " + cc[1] + " " + cc[2]
    if ogl:
        value = "ogl " + ogl[1]
    if spdx:
        value = spdx[1].replace("ogl-uk-", "ogl-")
    value = re.sub(r"[-_]+", " ", value)
    value = re.sub(r"(?: international| unported)?(?: (?:public )?licen[cs]e)?$", "", value)
    for code, pattern in _LICENSE_PATTERNS:
        if re.fullmatch(pattern, value):
            return code
    return "UNKNOWN"


# These are literal scale checks, excluded from certified component counts.
_SCALE = {
    "eidc": {"drainage_regions": r"(?:hydrometric )?(?:drainage )?regions", "catchments": r"catchments"},
    "pvdaq": {"open_systems": r"(?:open|publicly available) pvdaq systems"},
    "matr": {"cells": r"(?:commercial )?(?:lfp |lithium.ion )?cells"},
    "ukds_info": {"installations": r"(?:residential )?(?:heat pumps|installations)", "regions": "regions"},
    "ukds_catalog": {"installations": r"(?:residential )?(?:heat pumps|installations)", "regions": "regions"},
    "epa_airdata": {"cbsas": r"(?:metropolitan )?cbsas", "monitors": r"regulatory monitors"},
    "aurn": {"sites": r"(?:monitoring )?sites"},
    "pangaea": {"catchments": "(?:catchments|basins)"},
    "ucar": {"catchments": "catchments", "huc02": r"huc[- ]?0?2 regions"},
    "xjtu": {"bearings": "bearings"}, "pcoe": {"bearings": "bearings"},
}
_MARKERS = {
    "quant": {"THREE_CITY_COLOCATION", "SCOPE_UNRESOLVED"},
    "ukds_info": {"THREE_SHARED_COLD_SNAPS"}, "ukds_catalog": {"THREE_SHARED_COLD_SNAPS"},
    "epa_airdata": {"SITE_CATALOG", "MONITOR_CATALOG"},
    "uscrn": {"FEDERAL_ORIGIN"}, "defra_rights": {"EXCLUSIONS_UNRESOLVED"},
    "ucar": {"FINER_HUC_METADATA"},
}
_STATION_KEYS = {"contiguous", "alaska", "hawaii", "states", "climate_divisions"}
_STATES = frozenset(("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
                     "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY").split())


def _station_counts(raw):
    """Project only station ID, jurisdiction and optional climate division."""
    lines = iter(raw.splitlines())
    columns = [re.sub(rb"[^a-z0-9]", b"", s.lower()) for s in next(lines, b"").split(b"\t")]

    def column(*keys, optional=False):
        indices = [i for i, name in enumerate(columns) if name in keys]
        _require(len(indices) == 1 or (not indices and optional))
        return indices[0] if indices else None

    ident = next((column(key) for key in (b"wban", b"stationid", b"stationnumber") if key in columns), None)
    _require(ident is not None)
    country = column(b"country", optional=True)
    state = column(b"state", b"stateprov", b"stateprovince", b"statecode")
    division = column(b"climatedivision", b"climdiv", b"climatedivisionid", optional=True)
    stations = {}
    for line in lines:
        if not line.strip():
            continue
        row = line.split(b"\t")
        _require(len(row) == len(columns))
        if country is not None and row[country].strip().upper() != b"US":
            continue
        code = row[state].strip().decode("ascii").upper()
        if code in {"PR", "VI", "GU", "AS", "MP", "DC"}:
            continue
        key = row[ident].strip()
        block = row[division].strip() if division is not None else b""
        _require(code in _STATES and re.fullmatch(rb"[A-Za-z0-9_-]{1,32}", key))
        if not re.fullmatch(rb"[0-9]{1,4}", block) or not int(block):
            block = None
        else:
            block = int(block)
        _require(stations.setdefault(key, (code, block)) == (code, block))
    _require(stations)
    ak, hi = (sum(s == code for s, _ in stations.values()) for code in ("AK", "HI"))
    return dict(contiguous=len(stations) - ak - hi, alaska=ak, hawaii=hi,
                states=len({s for s, _ in stations.values()}),
                climate_divisions=(len(set(stations.values()))
                                   if all(d is not None for _, d in stations.values()) else None))


def _unique(items):
    result = dict(items)
    _require(len(result) == len(items))
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=lambda _: _require(False))


# Walk the JSON framing without decoding the contents of discarded fields.
# In particular even a file list containing apparent metadata stays opaque.
_TOKEN = re.compile(
    rb'[ \t\r\n]*("(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"'
    rb'|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[Ee][+-]?[0-9]+)?|true|false|null|[][{},:])')


def _release_fields(raw, name):
    fields = {"doi": True, "license": True, "rights": True}
    if name == "quant":
        fields["description"] = True
    if name in _INVENTORY_SOURCES:
        fields["parent_catalog"] = True
    pos = 0

    def token():
        nonlocal pos
        match = _TOKEN.match(raw, pos)
        _require(match)
        pos = match.end()
        return match.span(1)

    def value(span, wanted, depth):
        _require(depth <= 64)
        start, end = span
        kind = raw[start:start + 1]
        _require(kind not in (b"]", b"}", b":", b","))
        if kind in (b"[", b"{"):
            obj = kind == b"{"
            close = b"}" if obj else b"]"
            result = {}
            item = token()
            if raw[item[0]:item[1]] != close:
                while True:
                    projection = None
                    if obj:
                        _require(raw[item[0]:item[0] + 1] == b'"')
                        if isinstance(wanted, dict):
                            key = _json(raw[item[0]:item[1]])
                            projection = wanted.get(key)
                            _require(key not in result)
                        colon = token()
                        _require(raw[colon[0]:colon[1]] == b":")
                        item = token()
                    parsed = value(item, projection, depth + 1)
                    if projection:
                        result[key] = parsed
                    sep = token()
                    if raw[sep[0]:sep[1]] == close:
                        break
                    _require(raw[sep[0]:sep[1]] == b",")
                    item = token()
            if isinstance(wanted, dict):
                _require(obj)
                return result
        if wanted is True:
            return _json(raw[start:pos])
        return None

    record = value(token(), {"id": True, "doi": True, "metadata": fields}, 0)
    _require(not raw[pos:].strip())
    return record


def _json_ld_terms(data):
    """Read only Dataset grants at the root or in its immediate graph."""
    def values(value):
        return value if isinstance(value, list) else (value,)

    def grant_terms(grant):
        if isinstance(grant, str):
            yield _term(grant)
        elif isinstance(grant, dict):
            for field in ("@id", "sameAs", "name"):
                for value in values(grant.get(field)):
                    if isinstance(value, str):
                        yield _term(value)

    try:
        roots = values(_json(data))
    except (ValueError, RecursionError):
        return
    dataset_types = ("Dataset", "https://schema.org/Dataset", "http://schema.org/Dataset")
    for root in roots:
        if not isinstance(root, dict):
            continue
        for node in (root, *values(root.get("@graph"))):
            if not isinstance(node, dict) or not any(t in dataset_types for t in values(node.get("@type"))):
                continue
            for grant in values(node.get("license")):
                yield from grant_terms(grant)


class _CatalogPage(HTMLParser):
    """Project metadata fields without following links or collecting bodies of file tables."""

    def __init__(self, name):
        super().__init__()
        self.name = name
        self.terms = set()
        self.flags = set()
        self.scales = {k: set() for k in _SCALE.get(name, {})}
        self.inventory = None
        self._skip = None
        self._catalog_script = False
        self._json_ld = False
        self._license_label = False
        self._license_link = False

    def handle_starttag(self, tag, attrs):
        if self._skip:
            return
        props = dict(attrs)
        if (tag == "script" and props.get("id") == "parent-catalog"
                and props.get("type") == "application/json" and self.name in _INVENTORY_SOURCES):
            self._catalog_script = True
        elif tag == "script" and _normal(props.get("type") or "") == "application/ld+json":
            self._json_ld = True
        elif tag in ("script", "style", "nav", "footer", "title", "noscript", "template"):
            self._skip = tag
        elif tag == "meta":
            field = (props.get("name") or props.get("property") or "").lower()
            if field == "dc.rights" and (props.get("content") or "").strip() == "info:eu-repo/semantics/openAccess":
                return
            if field in {"dc.rights", "dcterms.license", "dc.license", "data-license"}:
                self.terms.add(_term(props.get("content")))
        elif tag in ("a", "link"):
            if tag == "a":
                self._license_link = self._license_label or (
                    self.name == "eidc" and "license" in (props.get("rel") or "").lower().split())
            # Only an exact rights URI can yield a code. No href is retained.
            if self._license_link or self._license_label or props.get("itemprop") == "license":
                code = _term(props.get("href"))
                if code != "UNKNOWN":
                    self.terms.add(code)

    def handle_endtag(self, tag):
        if self._skip == tag:
            self._skip = None
        if tag == "script":
            self._catalog_script = False
            self._json_ld = False
        if tag == "a" and self._license_link:
            self._license_link = False
            self._license_label = False
        if tag in ("tr", "p", "dd", "li") or (self.name == "ucar" and tag == "td"):
            self._license_label = False

    def handle_data(self, data):
        if self._skip:
            return
        if self._catalog_script:
            _require(self.inventory is None)
            self.inventory = _json(data)
            return
        if self._json_ld:
            self.terms.update(_json_ld_terms(data))
            return
        text = _normal(data)
        if not text:
            return
        name = self.name
        label = re.fullmatch(r"(?:(?:dataset|data|study|release) )?(?:licen[cs]e|rights|licensing)\b *:? *(.*)", text)
        if self._license_link:
            # An unversioned summary link can accompany a precise Dataset grant.
            # Preserve explicit conflicting versions even outside the code list.
            value = label[1] if label else text
            term = _term(value)
            if (term != "UNKNOWN" or re.search(r"\b(?:v(?:ersion)? ?\d+|\d+\.\d+|all rights reserved)\b", value)
                    or (label and value and value not in {"ogl", "open government licence"})):
                self.terms.add(term)
        elif label:
            self._license_label = not label[1]
            if label[1]:
                self.terms.add(_term(label[1]))
        elif self._license_label and not (name == "ucar" and text == ":"):
            term = _term(text)
            if term != "UNKNOWN":
                self.terms.add(term)
            self._license_label = False
        if name in {"ukds_info", "ukds_catalog"}:
            # UKDS information sheets also express the grant as a sentence.
            grant = re.search(r"\b(?:licensed|available|released|distributed) under (?:the )?"
                              r"((?:uk )?(?:open government licen[cs]e|ogl)(?: for public sector information)? "
                              r"(?:v(?:ersion)? ?)?[23](?:\.0)?)\.?$", text)
            if (re.search(r"\b(?:data|dataset|study|collection|public[- ]sector information)\b",
                          text[:grant.start()] if grant else text)
                    and not re.search(r"\b(?:no|not|never|except|exceptions?|unless|excluding|previously|"
                                      r"formerly|if|other|article|paper|or)\b", text)):
                if grant:
                    self.terms.add(_term(grant[1]))
                elif re.search(r"\b(?:(?:licensed|available|released|distributed) under(?: the)?|"
                               r"subject to the following licen[cs]e:?)$", text):
                    self._license_label = True
            if re.fullmatch(r"(?:3|three) shared regional cold[- ]snap (?:blocks|shocks)\.?", text):
                self.flags.add("THREE_SHARED_COLD_SNAPS")
        if name in {"epa_rights", "noaa_rights"} and re.search(
            r"\b(?:data|monitoring data|federal works|works of the (?:us|u\.s\.) government) "
            r"(?:are|is) (?:in the )?public domain\b", text
        ) and not re.search(r"\b(?:not|exceptions?|unless|except|may|most|some)\b", text):
            self.terms.add("PUBLIC_DOMAIN")
        if name == "uscrn" and re.search(r"\buscrn data (?:are|is) (?:a )?(?:federal works?|produced by noaa)\b", text):
            self.flags.add("FEDERAL_ORIGIN")
        if name == "defra_rights" and re.search(r"\b(?:except|exclusions?|third.party)\b", text):
            self.flags.add("EXCLUSIONS_UNRESOLVED")
        if name == "epa_airdata":
            for item in ("site", "monitor"):
                if re.fullmatch(item + r"(?:s)? (?:metadata|listing|descriptions?|catalog)", text):
                    self.flags.add(item.upper() + "_CATALOG")
        if name == "ucar" and re.search(r"\bhuc[- ]?0?[46] (?:regions|metadata|codes)\b", text):
            self.flags.add("FINER_HUC_METADATA")
        for key, pattern in _SCALE.get(name, {}).items():
            for match in re.finditer(r"(?<![\d,.])([1-9]\d{0,5}|[1-9]\d{0,2},\d{3}) " + pattern + r"\b", text):
                self.scales[key].add(int(match[1].replace(",", "")))


def _zenodo(name, raw):
    """Read the pinned release identity, public terms and physical scope."""
    record = _release_fields(raw, name)
    release = PINNED_CATALOG_ENDPOINTS[name]["url"].rsplit("/", 1)[1]
    meta = record["metadata"]
    _require(type(meta) is dict and str(record["id"]) == release)
    for obj in (record, meta):
        if "doi" in obj:
            _require(obj["doi"] == "10.5281/zenodo." + release)
    page = _CatalogPage(name)
    license_field = meta.get("license")
    if license_field is not None:
        page.terms.add(_term(license_field.get("id") if type(license_field) is dict else license_field))
    for grant in meta.get("rights", []):
        page.terms.add(_term(grant.get("id") if type(grant) is dict else grant))
    page.inventory = meta.get("parent_catalog")
    if name == "quant":
        # Only the physical co-location clause and constituent grant are relevant.
        text = _normal(re.sub(r"<[^<>]{0,512}>", " ", meta.get("description", "")))
        text = re.sub(r"[\u2010-\u2013]", "-", text)
        locations = r"(?:uk |british )?(?:urban )?(?:cities|sites)\b"
        three = r"\b(?:three|3) " + locations
        evidence = (r"\b(?:(?:co[- ]?|col)locat(?:e[ds]?|ions?|ing)|"
                    r"reference (?:measurements|monitors|instruments))\b")
        scope = re.compile("|".join((
            evidence + r".{0,180}" + three,
            three + r".{0,180}" + evidence,
            r"\bacross (?:at least |more than )?" + three,
        )))
        for clause in re.split(r"[.!?]", text):
            if not scope.search(clause):
                continue
            page.flags.add("THREE_CITY_COLOCATION")
            if re.search(r"\b(?:not|never|no|subset|some|more than|at least|additional|other|"
                         r"elsewhere|example|including|four|outside|among|partly|beyond)\b", clause):
                page.flags.add("SCOPE_UNRESOLVED")
                break
        if "THREE_CITY_COLOCATION" in page.flags and re.search(r"\b(?:additional|other|four|4) " + locations, text):
            page.flags.add("SCOPE_UNRESOLVED")
        if re.search(r"\b(?:reference|constituent) (?:data|streams) (?:are )?(?:licensed )?under "
                     r"(?:the )?(?:ogl|open government licence) v?3\.0\b", text):
            page.terms.add("OGL_V3_0")
    return page


# Optional separately published parent inventory. No counts, eligibility
# switches, precomputed components or allocations from the publisher are trusted.
# Each link value is a global group identifier, never a declaration of a split.
_HYDRO = {"eidc", "pangaea", "ucar"}
_MANDATORY_LINKS = {"physical_device_or_rig", "physical_site_or_farm",
                    "common_shock_block", "acquisition_campaign"}
_INPUT_ERRORS = (ValueError, TypeError, AttributeError, KeyError, IndexError, OverflowError, RecursionError)


def _opaque(value):
    _require(type(value) is str and value and value.strip() == value and len(value) <= 512)
    return _sha(value.encode("utf-8"))


def _identifiers(values):
    _require(type(values) is list)
    return [_opaque(v) for v in values]


def _parent_catalog(name, catalog):
    """Project only ownership, coverage, dependencies and prospective support.

    The optional JSON block lives in metadata.parent_catalog or the HTML
    parent-catalog data script. Coverage and per-parent provenance commitments
    bind the publisher's separate metadata. A missing field earns no credit.
    Dates are replaced by ordered commitments after padding for the embargo.
    """
    _require(type(catalog) is dict and type(catalog["parents"]) is list and catalog["parents"])
    lag = catalog["lag_embargo_days"]
    _require(_integer(lag) and (lag > 0) == (name in {"matr", "quant", "xjtu"}))
    parents = []
    for p in catalog["parents"]:
        start, end = p["start_day"], p["end_day"]
        _require(_integer(start, -10**7, 10**7) and _integer(end, start, 10**7))
        links = p["links"]
        _require(type(links) is dict and links.keys() == design.EDGE_REASONS)
        row = dict(unit=_opaque(p["id"]), source=_opaque(p["source"]), owner=_opaque(p["owner"]),
                   provenance_sha256=p["provenance_sha256"], start=start, end=end + lag,
                   core=_identifiers(p["core_rows"]), challenge=_identifiers(p["challenge_rows"]),
                   links={k: _identifiers(v) for k, v in links.items()})
        if name in _HYDRO:
            row["drainage"] = _opaque(p["drainage"])
        if name == "eidc":
            # The historical 114 Cal gauges cannot simply be subtracted from
            # 671. Require independent clearance for each retained parent.
            row["non_v2_provenance_sha256"] = p["non_v2_provenance_sha256"]
        parents.append(row)
    result = dict(coverage_sha256=catalog["coverage_sha256"], parents=parents,
                  calibration_required=catalog["calibration_required"],
                  funded_probes=catalog.get("funded_probes"))
    if name == "quant":
        result["separation_sha256"] = catalog.get("separation_sha256")
    return result


def _check_inventory(name, inv, days=None):
    keys = {"coverage_sha256", "parents", "calibration_required", "funded_probes"}
    if name == "quant":
        keys.add("separation_sha256")
        _require(inv["separation_sha256"] is None or _digest(inv["separation_sha256"]))
    _require(type(inv) is dict and inv.keys() == keys and _digest(inv["coverage_sha256"])
             and type(inv["parents"]) is list and 0 < len(inv["parents"]) <= MAX_BYTES // 128
             and type(inv["calibration_required"]) is bool
             and (inv["funded_probes"] is None or _integer(inv["funded_probes"], 0, CONFIRMATION_PLAN.max_probes)))
    ids, rows = set(), set()
    fields = {"unit", "owner", "source", "provenance_sha256"}
    if name in _HYDRO:
        fields.add("drainage")
    if name == "eidc":
        fields.add("non_v2_provenance_sha256")
    for p in inv["parents"]:
        _require(type(p) is dict and p.keys() == fields | {"start", "end", "links", "core", "challenge"}
                 and all(_digest(p[k]) for k in fields) and p["unit"] not in ids
                 and type(p["links"]) is dict and p["links"].keys() == design.EDGE_REASONS)
        ids.add(p["unit"])
        if days is not None:
            _require(days[p["start"]] <= days[p["end"]])
        for key, group in (*p["links"].items(), ("core", p["core"]), ("challenge", p["challenge"])):
            _require(type(group) is list and all(map(_digest, group)) and len(set(group)) == len(group)
                     and (group or key not in _MANDATORY_LINKS))
        owned = p["core"] + p["challenge"]
        _require(owned and len(set(owned)) == len(owned) and rows.isdisjoint(owned))
        rows.update(owned)


def _blind_clock(observed):
    order = sorted({p[k] for doc in observed.values() if doc.get("inventory")
                    for p in doc["inventory"]["parents"] for k in ("start", "end")})
    tokens = {d: _opaque("day/" + str(d)) for d in order}
    projected = observed.copy()
    for name, doc in observed.items():
        if inv := doc.get("inventory"):
            parents = [dict(p, start=tokens[p["start"]], end=tokens[p["end"]]) for p in inv["parents"]]
            projected[name] = dict(doc, inventory=dict(inv, parents=parents))
    return projected, list(tokens.values())


def _observe(name, raw):
    if raw is None or raw is _TIMEOUT:
        return {"status": "TIMEOUT" if raw is _TIMEOUT else _MISSING}
    _check_bytes(raw)
    digest = _sha(raw)
    page = _CatalogPage(name)
    try:
        types = PINNED_CATALOG_ENDPOINTS[name]["content_types"]
        counts = {}
        if name == "stations":
            counts = _station_counts(raw)
        elif types == _JSON:
            page = _zenodo(name, raw)
        elif types == _TEXT:
            # GitHub license files are reconciliation evidence only.
            lines = raw.decode("utf-8-sig").splitlines()
            page.terms.add(next((_term(line) for line in lines[:8] if _term(line) != "UNKNOWN"), "UNKNOWN"))
        else:
            try:
                html = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                _require(name == "ukds_info")
                html = raw.decode("cp1252")
            page.feed(html)
            page.close()
            _require(not page._catalog_script)
            counts = {k: next(iter(v)) for k, v in page.scales.items() if len(v) == 1}
        inventory = None
        if page.inventory is not None:
            try:
                projected = _parent_catalog(name, page.inventory)
                _check_inventory(name, projected)
                inventory = projected
            except _INPUT_ERRORS:
                pass  # A malformed optional inventory cannot certify a parent.
        return dict(status="OBSERVED", sha256=digest, license_codes=sorted(page.terms),
                    markers=sorted(page.flags), counts=counts, inventory=inventory)
    except (*_INPUT_ERRORS, AssertionError):
        return dict(status="REJECTED_METADATA", sha256=digest)


def _check_observations(observed, day_order):
    _require(type(observed) is dict and observed.keys() == PINNED_CATALOG_ENDPOINTS.keys()
             and type(day_order) is list and all(map(_digest, day_order))
             and len(day_order) == len(set(day_order)))
    days = {day: index for index, day in enumerate(day_order)}
    used = set()
    for name, doc in observed.items():
        _require(type(doc) is dict)
        if doc["status"] in (_MISSING, "TIMEOUT"):
            _require(doc.keys() == {"status"})
            continue
        _require(_digest(doc["sha256"]))
        if doc["status"] == "REJECTED_METADATA":
            _require(doc.keys() == {"status", "sha256"})
            continue
        _require(doc["status"] == "OBSERVED" and doc.keys() == {
            "status", "sha256", "license_codes", "markers", "counts", "inventory"})
        codes, flags, counts = doc["license_codes"], doc["markers"], doc["counts"]
        _require(codes == sorted(set(codes)) and set(codes) <= _TERMS
                 and flags == sorted(set(flags)) and set(flags) <= _MARKERS.get(name, set())
                 and type(counts) is dict)
        if name == "stations":
            _require(not codes and counts.keys() == _STATION_KEYS)
            conus, ak, hi = (counts[k] for k in ("contiguous", "alaska", "hawaii"))
            total, states, divisions = conus + ak + hi, counts["states"], counts["climate_divisions"]
            _require(all(_integer(n) for n in (conus, ak, hi)) and _integer(total, 1)
                     and _integer(states, 1, 50)
                     and int(conus > 0) <= states - bool(ak) - bool(hi) <= min(48, conus)
                     and (divisions is None or _integer(divisions, states, total)))
        else:
            _require(counts.keys() <= _SCALE.get(name, {}).keys()
                     and all(_integer(n, 1, 999999) for n in counts.values()))
        if doc["inventory"] is not None:
            _require(name in _INVENTORY_SOURCES)
            _check_inventory(name, doc["inventory"], days)
            for p in doc["inventory"]["parents"]:
                used.update((p["start"], p["end"]))
    _require(used == days.keys())
    return days


def _license(candidate, documents):
    """Reconcile mirrors together but require a grant for each constituent."""
    sources = CATALOG[candidate].sources
    terms = {s: set(documents[s].get("license_codes", ())) for s in sources}
    if candidate == "P6_EPA_AQS":
        terms = {"epa_rights": terms["epa_rights"]}
    elif candidate == "P7_NOAA_USCRN":
        terms = {"noaa_rights": terms["noaa_rights"]}
    elif candidate == "R1_UK_AURN":
        terms = {"defra_rights": terms["defra_rights"]}
    grants = set().union(*terms.values())
    if not grants:
        return _MISSING if documents[next(iter(terms))]["status"] != "OBSERVED" else _UNRESOLVED
    federation = candidate in {"P8B_CARE_FED", "R3_WIND_FED_ALT", "R4_BEARINGS"}
    if federation:
        if any(codes and codes <= _DENIED for codes in terms.values()):
            return _BLOCKED
        if not all(len(codes) == 1 and codes <= _ALLOWED for codes in terms.values()):
            return _UNRESOLVED
        if candidate != "R4_BEARINGS" and not grants <= {"CC_BY_4_0", "CC_BY_SA_4_0"}:
            return _UNRESOLVED
        return "ELIGIBLE"
    if candidate == "P2_BDG2" and (not all(terms.values()) or len(grants) != 1):
        return _UNRESOLVED
    if candidate == "P4_MIT_BATTERY" and not terms["matr"]:
        return _UNRESOLVED
    if grants <= _DENIED:
        return _BLOCKED
    if candidate == "P8A_QUANT":
        return "ELIGIBLE" if grants == {"CC_BY_4_0", "OGL_V3_0"} else _UNRESOLVED
    if len(grants) != 1 or not grants <= _ALLOWED:
        return _UNRESOLVED
    if candidate == "P7_NOAA_USCRN" and "FEDERAL_ORIGIN" not in documents["uscrn"].get("markers", ()):
        return _UNRESOLVED
    if candidate == "R1_UK_AURN" and documents["defra_rights"].get("markers"):
        return _UNRESOLVED
    return "ELIGIBLE"


def _ceiling(candidate, documents):
    entry = CATALOG[candidate]
    if entry.structural_ceiling is not None:
        return entry.structural_ceiling, candidate != "R4_BEARINGS"
    first = documents[entry.sources[0]]
    counts = first.get("counts", {})
    if candidate == "P5_UK_EOH":
        if any("THREE_SHARED_COLD_SNAPS" in documents[s].get("markers", ()) for s in entry.sources):
            return 3, True
    if candidate == "P8A_QUANT":
        if first.get("markers") == ["THREE_CITY_COLOCATION"]:
            inv = first.get("inventory")
            if not inv or not inv["separation_sha256"]:
                return 3, True
            # An assertion of independence or an approval digest alone does
            # not document forty distinct sites, campaigns and shock blocks.
            for reason in _MANDATORY_LINKS:
                if len({p["links"][reason][0] for p in inv["parents"]}) < MIN_COMPONENTS:
                    return 3, True
    if candidate == "P7_NOAA_USCRN":
        stations = documents["stations"].get("counts")
        if stations:
            total = sum(stations[k] for k in ("contiguous", "alaska", "hawaii"))
            # A partial table cannot prove a small ceiling across the full frame.
            cap = stations["climate_divisions"] or total
            if cap >= MIN_COMPONENTS or (stations["contiguous"] >= 114 and stations["alaska"] and stations["hawaii"]):
                return cap, stations["climate_divisions"] is not None
    if candidate == "P3_NREL_PVDAQ" and counts.get("open_systems", 0) >= MIN_COMPONENTS:
        return counts["open_systems"], False
    # Scale mentions cannot create a new exclusion. Only corroborate the
    # specified publisher totals. HUC-02 and state counts do not bind storms.
    reference = {
        "P1_CAMELS_GB": ("catchments", 671), "P4_MIT_BATTERY": ("cells", 124),
        "P5_UK_EOH": ("installations", 742), "R2A_CAMELS_CL": ("catchments", 516),
        "R2B_CAMELS_US": ("catchments", 671),
    }
    if candidate in reference:
        key, expected = reference[candidate]
        if counts.get(key) == expected:
            return expected, False
    return None, False


def lineage_upper_bound(candidates, *, physical=None):
    """Maximum compatible count. Group conflicts need not be transitive."""
    possible = set(candidates)
    _require(possible <= CATALOG.keys())
    best = {frozenset(): 0}
    for name, groups in EXCLUSIVE_GROUPS.items():
        if name in possible:
            if physical is not None:
                groups = (*groups, physical[name])
            for used, count in tuple(best.items()):
                if used.isdisjoint(groups):
                    combined = used.union(groups)
                    best[combined] = max(best.get(combined, 0), count + 1)
    return max(best.values())


def _inventory_source(candidate):
    # The alternatives share CARE. The alternate release needs its own coverage.
    return "engie" if candidate == "R3_WIND_FED_ALT" else CATALOG[candidate].sources[0]


_INVENTORY_SOURCES = frozenset(map(_inventory_source, CATALOG_ORDER))


def _roster(documents, days):
    """Union all eight kinds of shared identifiers before projecting any parent."""
    owners, roots, edges, roster = {}, {}, set(), []
    for candidate, entry in CATALOG.items():
        name = _inventory_source(candidate)
        inventory = documents[name].get("inventory") or {}
        units, sources = [], set(entry.sources)
        for p in inventory.get("parents", ()):
            unit = p["unit"]
            evidence = (p["owner"], p["source"], p["provenance_sha256"])
            _require(owners.setdefault(unit, evidence) == evidence)
            sources.add(p["source"])
            units.append(design.ParentUnitSpec(
                unit, len(p["core"]), len(p["challenge"]), days[p["start"]], days[p["end"]],
                tuple(p["core"] + p["challenge"])))
            for reason, labels in p["links"].items():
                for label in labels:
                    root = roots.setdefault((reason, label), unit)
                    if root != unit:
                        edges.add((min(root, unit), max(root, unit), reason))
            if "drainage" in p:
                root = roots.setdefault(("drainage", p["drainage"]), unit)
                if root != unit:
                    edges.add((min(root, unit), max(root, unit), "common_shock_block"))
        # End times already include the full embargo before clock blinding.
        roster.append(design.ProjectDesignSpec(
            candidate, tuple(sorted(sources)), tuple(units), temporal=entry.temporal,
            requires_calibration_pool=inventory.get("calibration_required", False),
            exclusive_groups=entry.exclusive_groups))
    # Cross-project edges may be declared once anywhere in the full roster.
    index = {u.unit_id: i for i, spec in enumerate(roster) for u in spec.units}
    by_owner = [[] for _ in roster]
    for a, b, reason in sorted(edges):
        by_owner[index[a]].append(design.DependencyEdge(a, b, reason))
    return tuple(replace(p, edges=tuple(e)) for p, e in zip(roster, by_owner, strict=True))


def _graph_gate(roster, ready, documents):
    """Run only after both counts reach K. No allocation is exported or retained."""
    if not all(p.units for p in roster):
        return "INCOMPLETE_GLOBAL_ROSTER"
    # Ineligible entries still connect aliases. Move them behind all competing
    # entries, preserving relative priority, and never credit such an allocation.
    ordered = tuple(sorted(roster, key=lambda p: p.project_id not in ready))
    audit = design.audit_v3_portfolio_design(ordered, _MINIMUM)
    if audit.status != "V3_DESIGN_FEASIBLE" or len(audit.allocations) != K_MIN:
        return "ALLOCATION_UNVERIFIED"
    lookup = {p.project_id: p for p in roster}
    for pos, assignment in enumerate(audit.allocations, 1):
        spec = lookup[assignment.project_id]
        floors = design._portfolio_floors(spec, _MINIMUM, pos)
        if spec.project_id not in ready or not design.verify_six_pool_allocation_witness(
                spec, assignment, floors, projects=roster):
            return "ALLOCATION_UNVERIFIED"
    power = design.compute_v3_component_power_audit(audit)
    statistical = [b for b in audit.bundles if b.kind == "S-"]
    if (power.status != "PASS" or [b.j for b in statistical] != list(range(1, 21))
            or len(audit.outer_folds) != K_MIN):
        return "POWER_OR_FOLDS_UNVERIFIED"
    for bundle in statistical:
        inventory = documents[_inventory_source(bundle.project_id)]["inventory"]
        usable = inventory["funded_probes"]
        if (usable is None or usable > len(bundle.evidence_components)
                or _iid_power(bundle.j, usable) < Fraction(9, 10)):
            return "FUNDED_POWER_UNVERIFIED"
        # A shorter cohort also lacks the registered finite-population witness.
        if usable != CONFIRMATION_PLAN.max_probes:
            return "FUNDED_POWER_UNVERIFIED"
    return "VERIFIED"


def _candidate(candidate, documents):
    entry = CATALOG[candidate]
    license_status = _license(candidate, documents)
    upper, shock = _ceiling(candidate, documents)
    primary = documents[_inventory_source(candidate)]
    # A complete separate inventory bounds the number of intact components
    # before merging. The protocol ceilings still apply to every federation.
    if primary.get("inventory") and entry.structural_ceiling is None and not shock:
        n = len(primary["inventory"]["parents"])
        if upper is None or n < upper:
            upper, shock = n, False
    exclusions = []
    if upper is not None and upper < MIN_COMPONENTS:
        exclusions.append("BELOW_40_COMPONENT_FLOOR")
        if shock:
            exclusions.append("COMMON_SHOCK_COLLAPSE_BELOW_40")
    if license_status == _BLOCKED:
        exclusions.append("INELIGIBLE_LICENSE")
    separate = primary.get("inventory") is not None
    if candidate == "P1_CAMELS_GB":
        separate &= primary.get("counts") == {"drainage_regions": 98, "catchments": 671}
    if candidate == "P7_NOAA_USCRN":
        separate = documents["stations"]["status"] == "OBSERVED"
    metadata_status = _VERIFIED if separate else (
        _MISSING if primary["status"] != "OBSERVED" else _BUNDLED)
    return dict(candidate_id=candidate, exclusive_groups=list(entry.exclusive_groups),
                license_status=license_status, separate_metadata_status=metadata_status,
                optimistic_component_upper_bound=upper, optimistic_exclusion_reasons=exclusions)


def _assessment(documents, days, timed_out):
    # First prove the optimistic bound. No graph search, role assignment or
    # project selection can turn seven compatible slots into eight.
    rows = [_candidate(cid, documents) for cid in CATALOG_ORDER]
    possible = [r["candidate_id"] for r in rows if not r["optimistic_exclusion_reasons"]]
    optimistic = lineage_upper_bound(possible)
    # Count intact components only from declared ownership and link evidence.
    # No graph computation is necessary after a certified impossibility.
    roster, counts, physical = (), {}, None
    graph_status = "NOT_RUN"
    if optimistic >= K_MIN and days and not timed_out:
        try:
            roster = _roster(documents, days)
            index = design._global_component_index((p.units, p.edges) for p in roster)
            aliases = design._project_lineages(roster, index)
            physical = {p.project_id: aliases[i] for i, p in enumerate(roster)}
            counts = {p.project_id: len({index[u.unit_id].component_id for u in p.units})
                      for p in roster if p.units}
        except ValueError:
            graph_status = "INCONSISTENT_GLOBAL_ROSTER"
    ready, blockers = [], {}
    for row in rows:
        cid = row["candidate_id"]
        count = counts.get(cid)
        cap = row["optimistic_component_upper_bound"]
        # Reject inconsistent or incomplete proofs, including proposed escapes
        # from the city grouping without independent ambient-reference evidence.
        if (row["separate_metadata_status"] != _VERIFIED
                or (cap is not None and count is not None and count > cap)
                or (cid == "P8A_QUANT" and not (documents["quant"].get("inventory") or {}).get("separation_sha256"))):
            count = None
        row["certified_component_upper_bound"] = count
        if cid not in possible:
            continue
        if count is not None and count < MIN_COMPONENTS:
            # Complete ownership can tighten the preliminary bound through
            # dependencies that were invisible in the aggregate catalog.
            row["optimistic_component_upper_bound"] = count
            row["optimistic_exclusion_reasons"].append("BELOW_40_COMPONENT_FLOOR")
            possible.remove(cid)
            continue
        pending = []
        if row["license_status"] != "ELIGIBLE":
            pending.append("LICENSE_UNRESOLVED")
        if count is None:
            pending.append("SEPARATE_METADATA_UNAVAILABLE")
        if pending:
            if any(documents[s]["status"] in (_MISSING, "TIMEOUT") for s in CATALOG[cid].sources):
                pending.append(_MISSING)
            blockers[cid] = pending
        else:
            ready.append(cid)
    optimistic = lineage_upper_bound(possible)
    conflicts = {}
    for group in (_P8, _WIND, _R2):
        members = [c for c in possible if group in EXCLUSIVE_GROUPS[c]]
        if len(members) > 1:
            conflicts[group] = dict(reason="EXCLUSIVE_GROUP_CONFLICT", alternatives=members)
    certified = lineage_upper_bound(ready, physical=physical)
    if certified < K_MIN <= lineage_upper_bound(ready) and graph_status == "NOT_RUN":
        graph_status = "SHARED_PROJECT_LINEAGE"
    if optimistic < K_MIN:
        disposition = _STOP
    elif timed_out or all(d["status"] == _MISSING for d in documents.values()):
        disposition = _INCONCLUSIVE
    elif certified < K_MIN:
        disposition = _HOLD
    else:
        try:
            graph_status = _graph_gate(roster, ready, documents)
        except ValueError:
            graph_status = "ALLOCATION_UNVERIFIED"
        disposition = _PASS if graph_status == "VERIFIED" else _HOLD
    return dict(candidates=rows, optimistic_possible_lineages_count=optimistic,
                optimistic_possible_candidates=possible, exclusive_group_conflicts=conflicts,
                certified_metadata_ready_lineages_count=certified, certified_metadata_ready_candidates=ready,
                unresolved_blockers=blockers, global_graph_audit=graph_status, disposition=disposition)


def _receipt(observed, day_order, timing, mode, assessment):
    evidence = dict(source_observations=observed, ordered_clock_sha256=day_order)
    body = dict(schema_version=SCHEMA_VERSION, turn14_ruling_sha256=TURN14_RULING_SHA256,
                specification_sha256=SPEC_SHA256, reader_sha256=_sha(Path(__file__).read_bytes()),
                endpoint_policy_sha256=_sha(canonical_json(_ROUTES)), acquisition_mode=mode,
                required_lineages=K_MIN, position_floors=list(POSITION_FLOORS),
                minimum_component_floor=MIN_COMPONENTS, total_component_floor=TOTAL_COMPONENTS,
                iid_power_sensitivity=power_sensitivity(), evidence_sha256=_sha(canonical_json(evidence)),
                prohibited_actions_confirmed_zero=dict.fromkeys(_PROHIBITED, 0),
                **evidence, **timing, **assessment)
    return dict(body, body_sha256=_sha(canonical_json(body)))


class MetadataSanitizationError(ValueError):
    """An observation or derived verdict is outside the export grammar."""


def verify_export_sanitization(receipt) -> None:
    """Replay decisions from the signed projection, including graph and power gates.

    Only detached signature verification authenticates the observation commitments.
    Sanitization alone cannot attest the publisher, host or operator.
    """
    try:
        _require(type(receipt) is dict)
        mode = receipt["acquisition_mode"]
        _require(mode in ("PINNED_CLI", "OFFLINE_SUPPLIED"))
        docs, order = receipt["source_observations"], receipt["ordered_clock_sha256"]
        days = _check_observations(docs, order)
        start, finish = (datetime.fromisoformat(receipt[k]) for k in ("started_at_utc", "finished_at_utc"))
        budget = receipt["timeout_seconds"]
        elapsed = (finish - start).total_seconds()
        _require(start.tzinfo == finish.tzinfo == timezone.utc and elapsed >= 0
                 and type(budget) is float and 0 <= budget <= MAX_WALL_SECONDS)
        timing = _timing(start, finish, budget, docs)
        assessment = _assessment(docs, days, timing["timed_out"])
        expected = _receipt(docs, order, timing, mode, assessment)
        _require(canonical_json(receipt) == canonical_json(expected))
    except _INPUT_ERRORS:
        raise MetadataSanitizationError("unsafe Arena A metadata receipt") from None


def _timing(start, finish, seconds, docs):
    elapsed = (finish - start).total_seconds()
    return dict(clock_basis=_CLOCK, started_at_utc=start.isoformat(timespec="microseconds"),
                finished_at_utc=finish.isoformat(timespec="microseconds"),
                elapsed_seconds=elapsed, timeout_seconds=float(seconds),
                timed_out=elapsed >= seconds or any(d["status"] == "TIMEOUT" for d in docs.values()))


def _run(sources, seconds, *, live):
    _require(type(seconds) in (int, float) and 0 <= seconds <= MAX_WALL_SECONDS)
    _require(PINNED_CATALOG_ENDPOINTS == _pins())
    collected = {}
    started = datetime.now(timezone.utc)
    tick = time.monotonic_ns()
    deadline = tick / 1_000_000_000 + seconds

    def finalize(missing):
        # Only completely projected sources enter the receipt, including when
        # the timer interrupted a later document or the graph replay.
        docs, order = _blind_clock({s: collected.get(s, {"status": missing})
                                    for s in PINNED_CATALOG_ENDPOINTS})
        days = _check_observations(docs, order)
        timed_out = missing == "TIMEOUT" or any(d["status"] == "TIMEOUT" for d in docs.values())
        assessment = _assessment(docs, days, timed_out)
        finish = started + timedelta(microseconds=(time.monotonic_ns() - tick) // 1000)
        timing = _timing(started, finish, seconds, docs)
        if timing["timed_out"] and not timed_out:
            assessment = _assessment(docs, days, True)
        receipt = _receipt(docs, order, timing, "PINNED_CLI" if live else "OFFLINE_SUPPLIED", assessment)
        verify_export_sanitization(receipt)
        return receipt

    try:
        _remaining(deadline)
        with _wall_alarm(deadline) if live else nullcontext():
            inputs = fetch_pinned_sources(deadline) if live else sources.items()
            for name, raw in inputs:
                _remaining(deadline)
                collected[name] = _observe(name, raw)
            _remaining(deadline)
            receipt = finalize(_MISSING)
            _remaining(deadline)
            return receipt
    except (_DeadlineExpired, TimeoutError):
        return finalize("TIMEOUT")
    except (OSError, HTTPException):
        return finalize(_MISSING)


def evaluate_metadata_inventory(sources, *, max_wall_seconds=MAX_WALL_SECONDS):
    """Evaluate only a mapping of pinned aliases to in-memory bytes. Missing means unavailable."""
    _require(isinstance(sources, Mapping) and sources.keys() <= PINNED_CATALOG_ENDPOINTS.keys())
    for raw in sources.values():
        _check_bytes(raw)
    return _run(sources, max_wall_seconds, live=False)


def _outside_custody(path):
    return not any(p.lower() == "raw_cache" or p.lower().startswith("stage0_k0")
                   for p in path.parts)


def _read_signing_key(path):
    """Check both path and descriptor before reading a single-link raw operator key."""
    path = Path(path).absolute()
    forbidden = {".zip", ".tgz", ".tar", ".gz", ".bz2", ".xz", ".csv", ".tsv", ".parquet",
                 ".hdf5", ".h5", ".mat", ".nc", ".json", ".jsonl", ".cudf", ".dudf"}
    if (not _outside_custody(path) or "workflow" in (p.lower() for p in path.parts)
            or any(s.lower() in forbidden for s in path.suffixes) or path.name.lower() in forbidden
            or path.resolve(strict=True) != path):
        raise ValueError("operator key must be outside data custody and free of links")

    def check(info):
        if not stat.S_ISREG(info.st_mode) or info.st_size != 32 or info.st_nlink != 1:
            raise ValueError("a single regular 32-byte Ed25519 private key is required")

    info = path.lstat()
    check(info)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        opened = os.fstat(fd)
        check(opened)
        _require(os.path.samestat(info, opened))
        key = os.read(fd, 33)
        _require(len(key) == 32)
        return key
    finally:
        os.close(fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Turn 14 Arena A public metadata and rights screen")
    parser.add_argument("--output", required=True, type=Path, help="new receipt file")
    parser.add_argument("--signature-output", type=Path, help="new detached signature file (default stdout)")
    parser.add_argument("--signing-key", type=Path, help="operator's raw 32-byte Ed25519 private key")
    parser.add_argument("--timeout-seconds", type=float, default=MAX_WALL_SECONDS)
    args = parser.parse_args(argv)
    if not 0 <= args.timeout_seconds <= MAX_WALL_SECONDS:
        parser.error("timeout must be between 0 and 180 seconds")
    paths = [p.absolute() for p in (args.output, args.signature_output) if p]
    if (len(set(paths)) != len(paths) or any(not _outside_custody(p) or p.resolve() != p
                                            or not p.parent.is_dir() or p.exists() or p.is_symlink()
                                            for p in paths)):
        parser.error("each output requires a distinct new path outside data custody")

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    key = (Ed25519PrivateKey.from_private_bytes(_read_signing_key(args.signing_key))
           if args.signing_key else Ed25519PrivateKey.generate())
    public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    receipt = _run(None, args.timeout_seconds, live=True)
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
