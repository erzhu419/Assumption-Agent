"""Offline qualification of the structured A-1 inventory using invented inputs.

Turn 18 §6.2 supersedes the following v2 expectations.
* Missing public/operational fields, partial parents and fork contradictions
  now fail projection. Valid fork controls supply both parent identifiers.
* Unresolved or late repo observations halt the pass, even alongside aliases
  or nonpublic flags. The former 70-attempt first-row failure now stops at one.
  Only complete, in-window envelopes can reserve or quarantine an identity.
* The unvisited suffix after any global stop is skipped, including after timeout.
  A repo cutoff failure takes precedence over a later scheduled timeout.
* Advertised empty pages and publication before creation require a local HOLD.
  Valid cutoff controls therefore keep publication at or after creation.
* Signed scope, policy and checkout now bind both rulings under schema v3.

Round 46 fixtures pair private repositories with a matching visibility. The
offline clock advances with dispatch pacing, including for clean controls.
Signed finishes must stay inside both the wall budget and authorization.
"""

import ast
from dataclasses import FrozenInstanceError
from datetime import timedelta
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from math import ceil
import os
from pathlib import Path
import signal
import socket
import urllib.error
import urllib.request

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from hegel_dual.stage0 import arena_a1_json_metadata_custodian as c


@pytest.fixture(autouse=True)
def deny_transport(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network or opener access during offline qualification")

    for name in ("socket", "getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, forbidden)
    monkeypatch.setattr(urllib.request, "build_opener", forbidden)


def test_import_and_attribute_isolation():
    forbidden = {
        "arena_a1_metadata_inventory", "HTMLParser", "html", "markdown_it",
        "RIGHTS_RESTRICTION", "NORMATIVE_SAFETY_CLAUSE", "CONFIGURATION_SCOPE",
    }
    for node in ast.walk(ast.parse(Path(c.__file__).read_bytes())):
        if isinstance(node, ast.ImportFrom):
            assert forbidden.isdisjoint((node.module or "").split("."))
        elif isinstance(node, ast.alias):
            assert forbidden.isdisjoint(node.name.split("."))
            assert node.asname not in forbidden
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert forbidden.isdisjoint(node.value.split("."))


def repo_slug(index):
    return f"lab/program{index}"


def roster_payload(size=24):
    return {"nominees": [
        {"slot": f"N{i:02}", "nominee_id": f"TEST_{i:02}",
         "repo_slug": repo_slug(i), "expected_repo_id": None,
         "inclusion_reason_code": "CONTROL_PROGRAM"}
        for i in range(1, size + 1)
    ]}


def parse_roster(payload):
    return c.ProspectiveRoster.from_json(c.canonical_json(payload))


@pytest.mark.parametrize("size", [24, 32])
def test_frozen_roster_and_defaults(size):
    payload = roster_payload(size)
    roster = parse_roster(payload)
    assert [n.slot for n in roster.nominees] == [n["slot"] for n in payload["nominees"]]
    assert roster.max_release_pages == 2 and roster.releases_per_page == 20
    assert roster.max_total_requests == size * 4
    assert roster.max_bytes_per_endpoint == 512 * 1024 and roster.max_wall_seconds == 180.0
    with pytest.raises(FrozenInstanceError):
        roster.nominees[0].slot = "N19"
    with pytest.raises(FrozenInstanceError):
        roster.max_release_pages = 1
    payload["nominees"].reverse()
    assert parse_roster(payload).roster_sha256 != roster.roster_sha256


@pytest.mark.parametrize("size", [0, 23, 33])
def test_roster_size_rejected(size):
    with pytest.raises(ValueError):
        parse_roster(roster_payload(size))


@pytest.mark.parametrize("key", ["slot", "nominee_id", "repo_slug", "expected_repo_id"])
def test_repeated_identity_rejected(key):
    payload = roster_payload()
    first, second = payload["nominees"][:2]
    first["expected_repo_id"] = 1
    second[key] = first[key].swapcase() if key in {"nominee_id", "repo_slug"} else first[key]
    with pytest.raises(ValueError):
        parse_roster(payload)


@pytest.mark.parametrize("key,archived", [
    ("repo_slug", ("PX4/PX4-Autopilot", "commaai/openpilot", "ros-navigation/navigation2",
                   "JMRI/JMRI", "LinuxCNC/linuxcnc", "esphome/esphome", "foxBMS/foxbms-2",
                   "EVerest/EVerest")),
    ("nominee_id", ("PX4_AUTOPILOT", "OPENPILOT", "NAVIGATION2", "JMRI", "LINUXCNC",
                    "ESPHOME", "FOXBMS_2", "EVEREST")),
])
def test_originals_excluded_even_with_case_changes(key, archived):
    payload = roster_payload()
    for original in archived:
        for spelling in (original, original.swapcase()):
            payload["nominees"][0][key] = spelling
            with pytest.raises(ValueError):
                parse_roster(payload)


@pytest.mark.parametrize("key,value", [
    ("slot", "N00"), ("slot", "N1"), ("slot", "N33"), ("slot", "N01\n"),
    ("nominee_id", ""), ("repo_slug", "org/.."), ("repo_slug", "org/a%2Fb"),
    ("repo_slug", "org/repo?query"), ("repo_slug", "org/repo/extra"),
    ("expected_repo_id", 0), ("expected_repo_id", True), ("expected_repo_id", 1.0),
    ("inclusion_reason_code", "arbitrary text"), ("extra", "FIELD"),
])
def test_invalid_nominee_field(key, value):
    payload = roster_payload()
    payload["nominees"][0][key] = value
    with pytest.raises(ValueError):
        parse_roster(payload)


@pytest.mark.parametrize("key,value", [
    ("max_release_pages", 0), ("max_release_pages", 6), ("max_release_pages", True),
    ("releases_per_page", 0), ("releases_per_page", 51), ("releases_per_page", 2.0),
    ("max_bytes_per_endpoint", 0), ("max_bytes_per_endpoint", 524289),
    ("max_total_requests", 95), ("max_total_requests", 97), ("max_total_requests", 96.0),
    ("max_wall_seconds", 0.0), ("max_wall_seconds", 300.1), ("max_wall_seconds", True),
    ("roster_sha256", "a" * 64), ("unapproved", "FIELD"),
])
def test_invalid_roster_policy(key, value):
    with pytest.raises(ValueError):
        parse_roster({**roster_payload(), key: value})


def test_noncanonical_roster_encoding():
    with pytest.raises(ValueError):
        c.ProspectiveRoster.from_json(json.dumps(roster_payload(), indent=2).encode())


def repo(repo_id=1):
    return {"id": repo_id, "full_name": repo_slug(repo_id), "private": False, "visibility": "public",
            "fork": False, "parent": None, "created_at": "2020-02-29T12:00:00Z",
            "default_branch": "private-branch-name", "archived": False, "disabled": False,
            "license": {"spdx_id": "MIT"}}


def release(release_id=1):
    return {"id": release_id, "published_at": "2024-10-12T06:05:04Z",
            "draft": False, "prerelease": False, "tag_name": f"opaque-tag-{release_id}",
            "target_commitish": "opaque-target"}


def project(kind, payload):
    return c._project_json(kind, c.canonical_json(payload))


def test_opaque_fields_and_utc_dates():
    source = repo(2**63 - 1) | {"fork": True, "parent": {"id": 12, "full_name": "Other/Parent"}}
    row = project("repo", source)
    assert row["repo_id_sha256"] == sha256(str(source["id"]).encode()).hexdigest()
    assert row["parent_repo_id_sha256"] == sha256(b"12").hexdigest()
    assert row["repo_slug_sha256"] == sha256(source["full_name"].lower().encode("ascii")).hexdigest()
    assert row["parent_repo_slug_sha256"] == sha256(b"other/parent").hexdigest()
    assert row["private"] is False and row["visibility"] == "public"
    assert row["created_at"] == "2020-02-29T12:00:00Z" and row["default_branch_present"] is True
    assert row["spdx_id"] == "MIT"
    assert not {"id", "parent", "default_branch", "full_name"} & row.keys()
    assert b"Other/Parent" not in c.canonical_json(row) and b"lab/program" not in c.canonical_json(row)
    assert b"private-branch-name" not in c.canonical_json(row)
    item = release() | {"tag_name": "v2/opaque-\u03b1"}
    [observed] = project("releases", [item])
    assert observed["published_at"] == "2024-10-12T06:05:04Z"
    for key in ("tag_name", "target_commitish"):
        assert observed[key + "_sha256"] == sha256(item[key].encode()).hexdigest()
        assert key not in observed
    assert project("releases", [release() | {"published_at": None}])[0]["published_at"] is None


@pytest.mark.parametrize("kind", ["repo", "license"])
def test_unknown_spdx_never_exports_custom_text(kind):
    payload = repo() if kind == "repo" else {}
    payload["license"] = {"spdx_id": "Custom-Proprietary-License"}
    row = project(kind, payload)
    assert row["spdx_id"] == "UNKNOWN"
    assert b"Custom-Proprietary-License" not in c.canonical_json(row)


def test_nonfork_allows_absent_or_null_parent():
    data = repo()
    projected = project("repo", data)
    del data["parent"]
    assert project("repo", data) == projected
    assert projected["parent_repo_id_sha256"] is projected["parent_repo_slug_sha256"] is None


MIN_REPO = {
    "id": 1, "full_name": "a/b", "private": False, "visibility": "public", "fork": False,
    "created_at": "2020-02-29T12:00:00Z", "default_branch": "a", "archived": False, "disabled": False,
}
MIN_RELEASE = {
    "id": 1, "published_at": None, "draft": True, "prerelease": True,
    "tag_name": "x", "target_commitish": "y",
}


@pytest.mark.parametrize("kind,payload", [
    ("license", {}), ("license", {"license": {"spdx_id": "MIT"}}),
    ("repo", MIN_REPO),
    ("repo", MIN_REPO | {"private": True, "visibility": "PRIVATE", "archived": True, "disabled": True}),
    ("repo", MIN_REPO | {"license": {"spdx_id": "BSD-3-Clause"}}),
    ("repo", MIN_REPO | {"fork": True, "parent": {"id": 2, "full_name": "c/d"}}),
    ("repo", MIN_REPO | {"private": True, "visibility": "private", "license": {"spdx_id": "MIT"},
                         "fork": True, "parent": {"id": 2, "full_name": "c/d"}}),
    ("releases", []), ("releases", [MIN_RELEASE]),
    ("releases", [MIN_RELEASE, MIN_RELEASE | {
        "id": 2**63 - 1, "published_at": "2024-01-01T00:00:00Z", "draft": False,
        "prerelease": False, "tag_name": "z",
    }]),
])
def test_minimum_wire_size_is_attained_by_compact_json(kind, payload):
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    projection = c._project_json(kind, raw)
    assert c._min_valid_json_bytes(kind, projection) == len(raw)


def test_compact_json_boundary_matrix():
    counts = [0, 0]

    def check(kind, payload, slack=0):
        raw = c.canonical_json(payload)
        projection = c._project_json(kind, raw)
        assert len(raw) == c._min_valid_json_bytes(kind, projection) + slack
        counts[slack] += 1

    flags = (False, True)
    for spdx in (None, *sorted(c._SPDX)):
        license_data = {} if spdx is None else {"license": {"spdx_id": spdx}}
        check("license", license_data)
        for visibility, fork, archived, disabled in product(c._VISIBILITIES, flags, flags, flags):
            payload = MIN_REPO | license_data | {
                "visibility": visibility, "private": visibility != "public", "fork": fork,
                "archived": archived, "disabled": disabled,
            }
            if fork:
                payload["parent"] = {"id": 2, "full_name": "c/d"}
            # Internal and private have the same projection, with a one-byte size difference.
            check("repo", payload, slack=int(visibility == "internal"))
    check("releases", [])
    for identity, published, draft, prerelease in product((1, 10, 2**63 - 1), (None, NOW), flags, flags):
        check("releases", [MIN_RELEASE | {
            "id": identity, "published_at": published, "draft": draft, "prerelease": prerelease,
        }])
    assert counts == [569, 256]


@pytest.mark.parametrize("kind,payload", [
    ("license", {"license": {"spdx_id": "custom"}}),
    ("repo", MIN_REPO | {"private": True, "visibility": "internal"}),
    ("repo", repo(2**63 - 1) | {"default_branch": "release/α"}),
    ("releases", [release() | {"tag_name": "α", "target_commitish": "💡"}]),
])
def test_wire_bound_allows_longer_or_discarded_fields(kind, payload):
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert c._min_valid_json_bytes(kind, c._project_json(kind, raw)) < len(raw)


@pytest.mark.parametrize("patch", [
    {"fork": True, "parent": {"id": False}}, {"fork": True, "parent": {}},
    {"fork": True, "parent": {"full_name": "other/parent"}},
    {"fork": True, "parent": {"id": 2, "full_name": "LAB/Program1"}},
    {"fork": True, "parent": {"id": 2, "full_name": "invalid"}},
    {"full_name": ""}, {"full_name": "lab/."}, {"full_name": "lab/.."},
    {"full_name": "lab/name.git"}, {"full_name": "lab/foo/bar"}, {"full_name": "lab/na\u00efve"},
    {"private": 0}, {"private": None}, {"visibility": False}, {"visibility": None},
    {"fork": 0}, {"archived": 1}, {"disabled": "false"}, {"default_branch": ""},
    {"created_at": "2023-02-29T00:00:00Z"}, {"created_at": "2024-01-01T00:00:00+00:00"},
    {"id": True}, {"id": 0}, {"id": 2**63}, {"id": 2.0}, {"id": "2"},
])
def test_repo_ambiguities(patch):
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        project("repo", repo() | patch)


@pytest.mark.parametrize("branch", [
    "a b", "a\tb", "a\u00a0b", "a\u2003b", "x..y", "x@{y", "/main", "main/", "x//y",
    ".main", "main.", "a/.b", "a.lock", "a.lock/b", "-main", "@", "HEAD", "x" * 256,
    *("a" + char + "b" for char in "~^:?*[\\"),
    *("a" + chr(code) + "b" for code in (*range(32), 127)),
])
def test_invalid_branch_never_projects_to_present(branch):
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        project("repo", repo() | {"default_branch": branch})


@pytest.mark.parametrize("branch", ["a", "release/v1.2", "feature/α", "x" * 255])
def test_valid_branch_projects_to_presence_only(branch):
    assert project("repo", repo() | {"default_branch": branch}) == project("repo", repo())


@pytest.mark.parametrize("patch", [
    {"id": False}, {"id": 2**63}, {"id": -1}, {"draft": 0}, {"prerelease": None},
    {"tag_name": ""}, {"tag_name": 1}, {"target_commitish": ""}, {"target_commitish": False},
    {"published_at": "2024-01-01"}, {"published_at": "2024-10-12T06:05:60Z"},
])
def test_invalid_release_fields(patch):
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        project("releases", [release() | patch])


@pytest.mark.parametrize("extra", [
    b'"fork":false', br'"\u0066ork":true', br'"extra":{"a":1,"\u0061":2}',
    b'"extra":{"x":null,"x":null}', b'"extra":"\xff"', b'"extra":"\x00"',
    br'"extra":"\q"', br'"extra":"\ud800"', b'"extra":NaN', b'"extra":01',
    b'"extra":[0,]', b'"extra":' + b'[' * 64 + b']' * 64,
])
def test_invalid_json_even_inside_discarded_envelope(extra):
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        c._project_json("repo", b"{" + extra + b"," + c.canonical_json(repo())[1:])


def test_exact_depth_boundary_and_trailing_garbage():
    raw = b'{"extra":' + b"[" * 63 + b"]" * 63 + b"," + c.canonical_json(repo())[1:]
    assert c._project_json("repo", raw) == project("repo", repo())
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        c._project_json("repo", raw + b"\n{}")


def validate_pages(*pages, per_page=2, max_pages=2):
    projected = [project("releases", page) for page in pages]
    return c._validate_pages(projected, per_page, max_pages)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("change", [
    {"published_at": "2025-01-01T00:00:00Z"}, {"target_commitish": "other-target"},
])
def test_same_tag_different_release_never_first_wins(reverse, change):
    first = release()
    second = first | {"id": 2} | change
    pair = [second, first] if reverse else [first, second]
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        validate_pages(pair)
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        validate_pages(pair[:1], pair[1:], per_page=1)


@pytest.mark.parametrize("patch", [
    {"tag_name": "another"}, {"target_commitish": "another"}, {"published_at": None},
    {"draft": True}, {"prerelease": True},
])
def test_same_id_conflicting_release(patch):
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        validate_pages([release(), release() | patch])


@pytest.mark.parametrize("pages", [
    [[], [1]], [[1], [2]], [[1, 2], [2]], [[1, 2], [1, 2]], [[1, 2, 3]],
])
def test_ambiguous_pagination(pages):
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        validate_pages(*[[release(i) for i in page] for page in pages])


def test_truncation_only_at_full_cap():
    assert validate_pages([]) is False
    assert validate_pages([release(1), release(2)], [release(3)]) is False
    assert validate_pages([release(1), release(2)], [release(3), release(4)]) is True


IGNORED_TEXT = (
    "non-commercial.7z", "No redistribution of station data.csv",
    "No redistribution of station data (1).csv", "- No redistribution. See manual.pdf",
    'Safety must stop. See "No redistribution of station data (1).csv".',
    'See "Safety must stop (1).csv".', 'See “Safety must stop (1).csv”.',
    r'See "C:\docs\Safety must stop (1).csv".',
    "- No redistribution as stated in the attached license.tar.gz",
    "- No redistribution per license.pdf", "- No redistribution of docs/file.tar.gz.",
    "Filename: 'Safety must stop (1).csv'", "Filename:'Safety must stop (1).csv'",
    "Safety must stop. Filename:'No redistribution of station data (1).csv'",
    "- No redistribution of ./firmware", "- No redistribution of ./firmware.bin",
    "Safety must stop.\n   No redistribution.", "Safety must stop.\n    No redistribution.",
    "- Safety must stop.\n    No redistribution.", "    Safety must stop.",
    "Safety must stop.\n[m]: /manual\n  \"No redistribution.\"",
    'Safety must stop.\n\n[Read the manual][m]\n\n[m]: /manual\n  "No redistribution."',
    'Safety must stop.\n\n[Read the manual][m]\n\n[m]: /manual\n"No redistribution."',
    '[Read the manual][m]\n\n[m]: /manual\n  "Safety must stop."',
    '[Read](<./part 1) manual.pdf> "Safety must stop.")',
    'Safety must stop. [Read](<./part 1) manual.pdf> "No redistribution.")',
    "<p>\n    No redistribution.\n</p>", "    <body>Safety must stop.</body>",
    '<div role="treegrid grid"><div role="row group"><div role="gridcell cell">'
    'Safety must stop.</div></div></div>',
    '<div role="table"><div role="row"><div role="cell">Safety must stop.</div></div></div>',
    '<p>Safety must stop.</p>\n<div role="treegrid grid">\n    </div><p>No redistribution.</p>',
    "Proprietary", "All rights reserved", "SECRET_BODY",
)


@pytest.mark.parametrize("kind", ["repo", "license", "releases"])
def test_envelope_isolation_and_counterexample_invariance(monkeypatch, kind):
    base = {"repo": repo(), "license": {"license": {"spdx_id": "MIT"}}, "releases": release()}[kind]

    def observe(extra):
        item = base | extra
        return project(kind, [item] if kind == "releases" else item)

    baseline = observe({})
    original = json.loads
    forbidden = {json.dumps(token, ensure_ascii=escape)[1:-1].encode()
                 for token in IGNORED_TEXT for escape in (True, False)}

    def restricted_loads(data, *args, **kwargs):
        raw = data.encode() if isinstance(data, str) else bytes(data)
        if any(token in raw for token in forbidden):
            pytest.fail("Discarded text reached the JSON decoder")
        return original(data, *args, **kwargs)

    monkeypatch.setattr(json, "loads", restricted_loads)
    for token in IGNORED_TEXT:
        fields = dict.fromkeys(("description", "body", "content", "html_url", "download_url", "name"), token)
        fields.update(assets=[{"name": token, "id": 999}], author={"name": token, "fork": True})
        assert observe(fields) == baseline


def paced_clock(monkeypatch, start):
    """Advance both clocks without sleeping. Round fractional dispatch times up for UTC."""
    origin = c._timestamp(start)
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(c.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(c.time, "sleep", advance)
    monkeypatch.setattr(c, "_utc_clock", lambda: origin + timedelta(seconds=ceil(elapsed)))


@pytest.fixture
def no_delay(monkeypatch):
    paced_clock(monkeypatch, NOW)


class FakeResponse(BytesIO):
    def __init__(self, url, payload, *, status=200, headers=None):
        raw = payload if isinstance(payload, bytes) else c.canonical_json(payload)
        super().__init__(raw)
        self.url = url
        self.status = status
        self.headers = {"Content-Type": "application/json", "Content-Length": str(len(raw))}
        self.headers.update(headers or {})
        self.read_sizes = []

    def geturl(self):
        return self.url

    def read(self, amount):
        self.read_sizes.append(amount)
        return super().read(amount)


REPO_URLS = [f"https://api.github.com/repos/{entry['repo_slug']}"
             for entry in roster_payload(32)["nominees"]]


def good_response(url):
    base, separator, endpoint = url.partition("/releases?")
    if separator:
        assert endpoint.endswith("&page=1")
        payload = [release(REPO_URLS.index(base) + 1)]
    elif url.endswith("/license"):
        assert url.removesuffix("/license") in REPO_URLS
        payload = {"license": {"spdx_id": "MIT"}}
    else:
        payload = repo(REPO_URLS.index(url) + 1)
    return FakeResponse(url, payload)


class FakeOpener:
    def __init__(self, callback=good_response):
        self.callback = callback
        self.requests = []

    @property
    def urls(self):
        return [request.full_url for request in self.requests]

    def open(self, request, *, timeout):
        assert 0 < timeout <= 300
        self.requests.append(request)
        return self.callback(request.full_url)


def collect(callback=good_response, payload=None):
    roster = parse_roster(payload if payload is not None else roster_payload())
    opener = FakeOpener(callback)
    frame = roster.public_frame()
    summary = c._collect(frame, c._Transport(roster, opener))
    log = summary["observed_access_log"]
    cutoff = c._timestamp(c._utc_now())
    c.verify_access_log_and_summary(frame, summary, cutoff)
    assert summary == c._replay(frame, log, summary["stop_reason"], cutoff)
    assert summary["total_requests"] == len(opener.requests)
    return summary, opener


def assert_terminal(summary, visited, cause=None, endpoint=None):
    halted = cause is not None
    reason = "END_OF_ROSTER"
    if halted:
        reason = cause if cause in ("TIMEOUT", "RATE_LIMIT") else "GLOBAL_IDENTITY_FAILURE"
    assert summary["stop_reason"] == reason
    assert summary["terminal_record"] == {
        "halted": halted, "stop_reason": reason, "stop_cause": cause,
        "trigger_slot": endpoint.split(".")[0] if endpoint else None,
        "trigger_endpoint": endpoint, "visited_nominee_count": visited,
        "skipped_nominee_count": len(summary["nominees"]) - visited,
    }
    assert summary["pass_status"] == ("HALTED_ZERO_CLEARANCE_NO_CAPACITY_CONCLUSION" if halted
                                      else "DIAGNOSTIC_END_OF_ROSTER_NO_CLEARANCE")
    assert summary["pass_complete"] is (not halted)
    assert summary["pass_clearance_awarded"] is summary["usable_capacity_conclusion"] is False
    assert summary["zero_clearance_enforced"] is True
    assert all(type(row["quarantined"]) is bool for row in summary["nominees"])
    assert summary["quarantined_slots"] == sorted(
        row["slot"] for row in summary["nominees"] if row["quarantined"]
    )
    for row in summary["nominees"][visited:]:
        assert row["disposition"] == row["identity_status"] == "SKIPPED_AFTER_GLOBAL_STOP"
        assert row["endpoint_statuses"] == {}
        assert row["repo_id_sha256"] is row["parent_repo_id_sha256"] is None
        assert row["release_count_observed"] is None


def assert_first_repo_stop(summary, urls, cause="PROJECTION_AMBIGUOUS"):
    assert urls == REPO_URLS[:1]
    assert summary["total_requests"] == summary["failed_requests"] == 1
    assert [row["slot"] for row in summary["nominees"]] == [f"N{i:02d}" for i in range(1, 25)]
    assert_terminal(summary, 1, cause, "N01.repo")
    [event] = summary["observed_access_log"]
    assert event == {"endpoint": "N01.repo", "status": cause,
                     "bytes_read": summary["total_bytes"], "projection": None}
    row = summary["nominees"][0]
    assert row["identity_status"] == "IDENTITY_UNESTABLISHED"
    assert row["endpoint_statuses"] == {"N01.repo": cause}
    assert row["disposition"] == "HOLD_INCOMPLETE_OR_AMBIGUOUS_METADATA"
    assert row["repo_id_sha256"] is row["parent_repo_id_sha256"] is None
    assert row["release_count_observed"] is None


def test_exact_allowlist_headers_and_short_page_stop(no_delay):
    summary, opener = collect()
    assert opener.urls == [
        url + suffix for url in REPO_URLS[:24]
        for suffix in ("", "/license", "/releases?per_page=20&page=1")
    ]
    for request in opener.requests:
        assert request.get_method() == "GET" and request.data is None
        assert {name.lower(): value for name, value in request.header_items()} == {
            "accept-encoding": "identity", "accept": "application/vnd.github+json, application/json",
        }
    assert summary["total_requests"] == 72 and summary["failed_requests"] == 0
    assert_terminal(summary, 24)
    for event in summary["observed_access_log"][2::3]:
        assert event["pagination_next_advertised"] is False and event["pagination_last_page"] is None
    assert all(row["disposition"] == "JSON_METADATA_OBSERVED_HUMAN_REVIEW_REQUIRED"
               for row in summary["nominees"])
    assert all(row["snapshot_anomalies"] == [] for row in summary["nominees"])


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_redirect_handler_never_follows_or_drains(code):
    handler = c._NoRedirect()
    url = REPO_URLS[0]
    response = FakeResponse(url, b"unused", status=code, headers={"Location": REPO_URLS[1]})
    assert handler.redirect_request(None, response, code, "", response.headers, REPO_URLS[1]) is None
    assert getattr(handler, f"http_error_{code}")(None, response, code, "", response.headers) is response
    assert response.read_sizes == []


def read_repo(response, cap=512 * 1024):
    roster = parse_roster(roster_payload() | {"max_bytes_per_endpoint": cap})
    transport = c._Transport(roster, FakeOpener(lambda url: response))
    event = transport("N01", "repo", None)
    assert response.closed
    return event


@pytest.mark.parametrize("headers", [
    {"Content-Type": "text/plain"}, {"Content-Type": "application/json; charset=latin1"},
    {"Content-Type": 'application/json; charset="utf-8'},
    {"Content-Type": "text/html"}, {"Content-Encoding": "gzip"}, {"Content-Range": "bytes 0-1/2"},
    {"Content-Disposition": 'attachment; filename="data.json"'}, {"Content-Length": "-1"},
    {"Content-Length": "+99"}, {"content-length": "1"}, {"Transfer-Encoding": "chunked"},
])
def test_invalid_transport_headers_prevent_reads(headers):
    response = FakeResponse(REPO_URLS[0], repo(), headers=headers)
    assert read_repo(response)["status"] == "INVALID_HEADERS"
    assert response.read_sizes == []


@pytest.mark.parametrize("prefix", [
    b"PK\x03\x04", b"\x1f\x8b", b"\x7fELF", b"%PDF-", b"\x89PNG", b"\xff\xd8\xff",
    b"GIF8", b"BZh", b"\xfd7zXZ", b"7z\xbc\xaf", b"Rar!", b"\x00",
])
def test_binary_signatures_rejected_before_projection(prefix, monkeypatch):
    monkeypatch.setattr(c, "_project_json", lambda *args: pytest.fail("Binary reached projection"))
    response = FakeResponse(REPO_URLS[0], prefix + c.canonical_json(repo()))
    assert read_repo(response)["status"] == "BINARY"


def test_byte_caps_do_not_read_a_sentinel_and_declared_length_must_arrive():
    url = REPO_URLS[0]
    body = c.canonical_json(repo())
    cap = len(body)
    declared = FakeResponse(url, body + b"x")
    assert read_repo(declared, cap)["status"] == "BYTE_LIMIT"
    assert declared.read_sizes == []
    for data in (body, body + b"x"):
        unknown = FakeResponse(url, data)
        del unknown.headers["Content-Length"]
        assert read_repo(unknown, cap) == {
            "status": "BYTE_LIMIT", "projection": None, "bytes_read": cap,
        }
        assert unknown.read_sizes == [cap]
    short = FakeResponse(url, body, headers={"Content-Length": str(cap + 1)})
    assert read_repo(short)["status"] == "TRUNCATED"
    exact = FakeResponse(url, body, headers={"Content-Type": "application/vnd.github+json; charset=UTF-8"})
    assert read_repo(exact, cap)["status"] == "OK"
    unknown = FakeResponse(url, body)
    del unknown.headers["Content-Length"]
    assert read_repo(unknown, cap + 1)["status"] == "OK"


@pytest.mark.parametrize("failure", ["timeout", "alarm", "rate_limit"])
def test_terminal_failure_preserves_only_attempted_prefix(failure, no_delay):
    def respond(url):
        if url == REPO_URLS[1] + "/license":
            if failure == "timeout":
                raise TimeoutError
            if failure == "alarm":
                signal.raise_signal(signal.SIGALRM)
            return FakeResponse(url, {}, status=429)
        return good_response(url)

    previous = signal.getsignal(signal.SIGALRM)
    summary, opener = collect(respond)
    assert signal.getsignal(signal.SIGALRM) == previous
    log = summary["observed_access_log"]
    assert [event["endpoint"] for event in log] == [
        "N01.repo", "N01.license", "N01.releases.p1", "N02.repo", "N02.license",
    ]
    assert opener.urls[-1] == REPO_URLS[1] + "/license"
    expected = "RATE_LIMIT" if failure == "rate_limit" else "TIMEOUT"
    assert log[-1]["status"] == summary["stop_reason"] == expected
    assert summary["failed_requests"] == 1
    assert_terminal(summary, 2, expected, "N02.license")


@pytest.mark.parametrize("case,status", [
    ("redirect", "REDIRECT"), ("location", "REDIRECT"), ("wrong_url", "REDIRECT"),
    ("missing", "HTTP_ERROR"), ("connection", "TRANSPORT_ERROR"),
    ("timeout", "TIMEOUT"), ("rate_limit", "RATE_LIMIT"),
    ("truncated", "TRUNCATED"), ("headers", "INVALID_HEADERS"),
    ("absent_id", "PROJECTION_AMBIGUOUS"), ("bad_id", "PROJECTION_AMBIGUOUS"),
    ("absent_name", "PROJECTION_AMBIGUOUS"),
])
def test_failed_identity_stops_entire_pass(case, status, no_delay):
    def respond(url):
        if url != REPO_URLS[0]:
            return good_response(url)
        if case == "connection":
            raise OSError("invented transport failure")
        if case == "timeout":
            raise TimeoutError
        if case == "truncated":
            return FakeResponse(url, b"x" * 30, headers={"Content-Length": "31"})
        if case == "headers":
            return FakeResponse(url, repo(), headers={"Content-Type": "text/plain"})
        response = FakeResponse(url, repo(False) if case == "bad_id" else repo())
        if case in ("absent_id", "absent_name"):
            missing = "id" if case == "absent_id" else "full_name"
            return FakeResponse(url, {k: v for k, v in repo().items() if k != missing})
        if case == "wrong_url":
            response.url = REPO_URLS[1]
        if case == "location":
            response.headers["Location"] = url
        response.status = {"missing": 404, "redirect": 302, "rate_limit": 429}.get(case, 200)
        return response

    summary, opener = collect(respond)
    assert_first_repo_stop(summary, opener.urls, status)
    if case == "truncated":
        assert summary["total_bytes"] == 30


@pytest.mark.parametrize("patch,missing", [
    pytest.param({"full_name": repo_slug(2)}, ["created_at"], id="missing_created"),
    pytest.param({"full_name": repo_slug(2)}, ["default_branch"], id="missing_default"),
    pytest.param({"full_name": repo_slug(2)}, ["id"], id="missing_ID"),
    pytest.param({}, ["private", "visibility", "archived", "disabled"], id="no_public"),
    pytest.param({"fork": True, "parent": {"id": 2}}, [], id="missing_parent_slug"),
    ({"fork": True, "parent": {"id": 1, "full_name": repo_slug(2)}}, []),
    ({"fork": True, "parent": {"id": 2, "full_name": "LAB/Program1"}}, []),
    ({"fork": True, "parent": {"full_name": repo_slug(2)}}, []),
    ({"fork": True}, ["parent"]), ({"fork": True}, []), ({}, ["fork"]),
    ({"fork": False, "parent": {"id": 5}}, []),
    ({"fork": False, "parent": {"id": 2, "full_name": repo_slug(2)}}, []),
])
def test_incomplete_or_inconsistent_repo_envelope(patch, missing, no_delay):
    data = repo() | patch
    for key in missing:
        del data[key]
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        project("repo", data)
    summary, opener = collect(lambda url: FakeResponse(url, data))
    assert_first_repo_stop(summary, opener.urls)


@pytest.mark.parametrize("field", ["private", "visibility", "archived", "disabled"])
@pytest.mark.parametrize("bad_value", ["omitted", None, 0])
def test_public_and_operational_fields_must_be_explicit_and_typed(field, bad_value, no_delay):
    data = repo()
    if bad_value == "omitted":
        del data[field]
    else:
        data[field] = bad_value
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        project("repo", data)
    summary, opener = collect(lambda url: FakeResponse(url, data))
    assert_first_repo_stop(summary, opener.urls)


def test_unknown_repo_failure_stops_by_default():
    assert c._TRUSTWORTHY_REPO_NOBODY_STATUSES == frozenset()
    frame = parse_roster(roster_payload()).public_frame()
    calls = []

    def exchange(slot, kind, page):
        calls.append((slot, kind, page))
        return {"status": "UNEXPECTED_STATUS", "bytes_read": 0, "projection": None}

    summary = c._collect(frame, exchange)
    assert calls == [("N01", "repo", None)]
    assert_terminal(summary, 1, "UNEXPECTED_STATUS", "N01.repo")
    assert summary["total_requests"] == summary["failed_requests"] == 1
    cutoff = c._timestamp(c._utc_now())
    c.verify_access_log_and_summary(frame, summary, cutoff)
    assert c._replay(frame, summary["observed_access_log"], "GLOBAL_IDENTITY_FAILURE", cutoff) == summary


@pytest.mark.parametrize("status", [
    "OK", "IDENTITY_MISMATCH", "NONPUBLIC_REPOSITORY", "untrusted text https://example.invalid", None,
])
def test_bodyless_repo_cannot_claim_resolution_or_export_text(status):
    frame, cutoff = parse_roster(roster_payload()).public_frame(), c._timestamp(NOW)

    def exchange(slot, kind, page):
        assert (slot, kind, page) == ("N01", "repo", None)
        return {"status": status, "bytes_read": 0, "projection": None}

    summary = c._collect(frame, exchange)
    assert_terminal(summary, 1, "PROJECTION_AMBIGUOUS", "N01.repo")
    c.verify_access_log_and_summary(frame, summary, cutoff)
    summary["observed_access_log"][0]["status"] = status
    summary["nominees"][0]["endpoint_statuses"]["N01.repo"] = status
    summary["terminal_record"]["stop_cause"] = status
    with pytest.raises(ValueError):
        c.verify_access_log_and_summary(frame, summary, cutoff)


@pytest.mark.parametrize("bad_tail", [b',"id":2}', b',"discarded":"\xff"}', b',"hidden": [}'])
def test_bad_json_after_complete_repo_fields_stops_globally(no_delay, bad_tail):
    raw = c.canonical_json(repo() | {"full_name": repo_slug(2)})[:-1] + bad_tail
    summary, opener = collect(lambda url: FakeResponse(url, raw))
    assert_first_repo_stop(summary, opener.urls)


def test_mid_roster_failure_seals_quarantine_and_observed_prefix(no_delay):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {"full_name": "other/renamed"})
        if url == REPO_URLS[2]:
            return FakeResponse(url, b"{", headers={"Content-Length": "3"})
        return good_response(url)

    summary, opener = collect(respond)
    assert opener.urls == [REPO_URLS[0], REPO_URLS[1], REPO_URLS[1] + "/license",
                           REPO_URLS[1] + "/releases?per_page=20&page=1", REPO_URLS[2]]
    assert summary["total_requests"] == 5 and summary["failed_requests"] == 2
    assert_terminal(summary, 3, "TRUNCATED", "N03.repo")
    first, second, third = summary["nominees"][:3]
    assert first["disposition"] == c._QUARANTINE and first["identity_status"] == "IDENTITY_MISMATCH"
    assert second["disposition"] == c._REVIEW and second["release_count_observed"] == 1
    assert third["disposition"] == c._HOLD and third["endpoint_statuses"] == {"N03.repo": "TRUNCATED"}


@pytest.mark.parametrize("kind", ["license", "releases"])
@pytest.mark.parametrize("failure", ["HTTP_ERROR", "TRUNCATED", "PROJECTION_AMBIGUOUS"])
def test_post_identity_failures_are_local_holds(kind, failure, no_delay):
    failed = REPO_URLS[0] + ("/license" if kind == "license" else "/releases?per_page=20&page=1")

    def respond(url):
        if url != failed:
            return good_response(url)
        if failure == "HTTP_ERROR":
            return FakeResponse(url, {}, status=404)
        if failure == "TRUNCATED":
            return FakeResponse(url, b"{", headers={"Content-Length": "3"})
        return FakeResponse(url, b"{")

    summary, opener = collect(respond)
    assert_terminal(summary, 24)
    first, second = summary["nominees"][:2]
    assert first["identity_status"] == "IDENTITY_ESTABLISHED"
    endpoint = "N01.license" if kind == "license" else "N01.releases.p1"
    assert first["endpoint_statuses"][endpoint] == failure
    assert first["disposition"] == c._HOLD and summary["failed_requests"] == 1
    if kind == "releases":
        assert first["release_count_observed"] is None
    assert opener.urls.count(failed) == 1 and second["disposition"] == c._REVIEW


def test_bound_identity_mismatch_stops_before_continuation(no_delay):
    payload = roster_payload()
    payload["nominees"][0]["expected_repo_id"] = 1000
    payload["nominees"][1]["expected_repo_id"] = 2
    summary, opener = collect(payload=payload)
    assert opener.urls[:2] == REPO_URLS[:2]
    first, second = summary["nominees"][:2]
    assert first["endpoint_statuses"] == {"N01.repo": "IDENTITY_MISMATCH"}
    assert first["identity_status"] == "IDENTITY_MISMATCH"
    assert second["identity_status"] == "IDENTITY_ESTABLISHED"
    assert second["repo_id_sha256"] == sha256(b"2").hexdigest()


@pytest.mark.parametrize("relationship", ["same_id", "parent_first", "child_first", "prebound_parent"])
def test_alias_discovery_quarantines_both_and_stops_further_access(relationship, no_delay):
    payload = roster_payload()
    if relationship == "prebound_parent":
        payload["nominees"][1]["expected_repo_id"] = 2

    def respond(url):
        if relationship == "same_id" and url == REPO_URLS[1]:
            return FakeResponse(url, repo(2) | {"id": 1})
        child = 2 if relationship == "parent_first" else 1
        if relationship != "same_id" and url == REPO_URLS[child - 1]:
            parent = {"id": 3 - child, "full_name": "other/renamed"}
            return FakeResponse(url, repo(child) | {"fork": True, "parent": parent})
        return good_response(url)

    summary, opener = collect(respond, payload)
    assert all(row["disposition"] == "QUARANTINED_ALIAS_OR_IDENTITY_CONFLICT"
               for row in summary["nominees"][:2])
    if relationship == "prebound_parent":
        assert opener.urls[:2] == [REPO_URLS[0], REPO_URLS[2]]
    else:
        assert opener.urls[3:5] == REPO_URLS[1:3]


@pytest.mark.parametrize("patch,disposition", [
    ({"fork": True, "parent": {"id": 99, "full_name": "other/parent"}}, "BLOCKED_FORK_OR_RESTRICTED_SPDX"),
    ({"license": {"spdx_id": "SSPL-1.0"}}, "BLOCKED_FORK_OR_RESTRICTED_SPDX"),
    ({"license": None}, "HOLD_INCOMPLETE_OR_AMBIGUOUS_METADATA"),
    ({"license": {"spdx_id": "BSD-2-Clause"}}, "HOLD_INCOMPLETE_OR_AMBIGUOUS_METADATA"),
    ({"archived": True}, "HOLD_INCOMPLETE_OR_AMBIGUOUS_METADATA"),
])
def test_diagnostic_disposition(patch, disposition, no_delay):
    summary, _ = collect(lambda url: FakeResponse(url, repo() | patch)
                         if url == REPO_URLS[0] else good_response(url))
    assert summary["nominees"][0]["disposition"] == disposition


@pytest.mark.parametrize("case", ["empty", "short", "full", "repeated_id", "same_tag", "overfull"])
def test_bounded_pass_pagination(case, no_delay):
    base = REPO_URLS[0] + "/releases?per_page=2&page="
    first = [release(1), release(2)]
    second = [release(3), release(4)]
    if case == "empty":
        first = []
    elif case == "short":
        second = second[:1]
    elif case == "repeated_id":
        second[0] = first[1]
    elif case == "same_tag":
        second[0] = first[1] | {"id": 3, "published_at": "2024-11-01T00:00:00Z"}
    elif case == "overfull":
        first.append(release(3))

    def respond(url):
        if url.startswith(base):
            return FakeResponse(url, {base + "1": first, base + "2": second}[url])
        return good_response(url)

    payload = roster_payload() | {"releases_per_page": 2, "max_release_pages": 2}
    summary, opener = collect(respond, payload)
    row = summary["nominees"][0]
    pages = 1 if case in ("empty", "overfull") else 2
    assert [url for url in opener.urls if url.startswith(base)] == [base + str(i + 1) for i in range(pages)]
    assert row["releases_pagination_truncated"] is (case == "full")
    assert row["release_count_observed"] == {"empty": 0, "short": 3, "full": 4}.get(case)
    if case != "short":
        assert row["disposition"] == "HOLD_INCOMPLETE_OR_AMBIGUOUS_METADATA"
    if case == "empty":
        assert row["snapshot_anomalies"] == []
    if case in ("overfull", "same_tag", "repeated_id"):
        assert row["endpoint_statuses"][f"N01.releases.p{pages}"] == "PROJECTION_AMBIGUOUS"


HEAD = "1" * 40
RUN = "bf053172-9864-45b3-8792-2369c4d52a16"
NOW = "2026-12-23T12:00:00Z"


def public(key):
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ).hex()


def signed(fields, key):
    message = {k: v for k, v in fields.items() if k != "signature_hex"}
    return {**message, "signature_hex": key.sign(c.canonical_json(message)).hex()}


class OfflineRun:
    def __init__(self, directory, payload):
        self.base = directory
        self.output = directory / "output"
        self.output.mkdir()
        self.operator, self.human, self.witness = [
            Ed25519PrivateKey.from_private_bytes(bytes([i]) * 32) for i in (1, 2, 3)
        ]
        self.key = directory / "operator.key"
        self.key.write_bytes(bytes([1]) * 32)
        self.roster_file = directory / "roster.json"
        self.roster_file.write_bytes(c.canonical_json(payload))
        self.roster = c.load_roster(self.roster_file)
        self.auth_file = directory / "authorization.json"
        self.witness_file = directory / "witness.json"
        self.options = {
            "--reviewed-git-head": HEAD, "--run-id": RUN, "--signing-key": self.key,
            "--roster-file": self.roster_file, "--output-dir": self.output,
            "--human-auth-pubkey-hex": public(self.human), "--human-authorization-file": self.auth_file,
            "--witness-pubkey-hex": public(self.witness), "--external-witness-file": self.witness_file,
        }
        self.scope = c.authorization_scope(
            self.roster, HEAD, RUN, public(self.operator), public(self.human),
            public(self.witness), self.output,
        )
        self.scope.update(review_basis_sha256=sha256(b"invented scope and review basis").hexdigest(),
                          issued_at_utc="2026-12-23T11:00:00Z", expires_at_utc="2026-12-23T13:00:00Z")
        self.authorize()

    def authorize(self, auth_patch=None, witness_patch=None, *, human=None, witness=None):
        self.auth = signed(self.scope | (auth_patch or {}), human or self.human)
        self.auth_file.write_bytes(c.canonical_json(self.auth))
        start = c.start_commitment(self.auth, self.operator)
        self.commitment = signed({
            **c.witness_scope(start), "witnessed_at_utc": "2026-12-23T11:30:00Z",
            **(witness_patch or {}),
        }, witness or self.witness)
        self.witness_file.write_bytes(c.canonical_json(self.commitment))

    def run(self):
        return c.main([str(part) for item in self.options.items() for part in item])

    def success(self, monkeypatch, callback=good_response):
        self.opener = FakeOpener(callback)
        monkeypatch.setattr(c, "_build_opener", lambda: self.opener)
        assert self.run() == 0
        raw = (self.output / "inventory.json").read_bytes()
        detached = (self.output / "inventory.sig").read_bytes()
        self.operator.public_key().verify(detached, raw)
        c.verify_export_sanitization(raw, roster=self.roster, human_auth_pubkey_hex=public(self.human),
                                     witness_pubkey_hex=public(self.witness), detached_signature=detached)
        assert len(self.opener.urls) == json.loads(raw)["total_requests"]
        return raw, detached


@pytest.fixture
def offline_directory(tmp_path, monkeypatch, no_delay):
    def reject_opener():
        pytest.fail("Pre-access checks must complete before constructing an opener")

    def checkout(head):
        assert head == HEAD

    monkeypatch.setattr(c, "_build_opener", reject_opener)
    monkeypatch.setattr(c, "_verify_checkout", checkout)
    return tmp_path


@pytest.fixture
def offline(offline_directory):
    payload = roster_payload()
    payload["nominees"][0]["expected_repo_id"] = 1
    return OfflineRun(offline_directory, payload)


@pytest.fixture
def unbound(offline_directory):
    return OfflineRun(offline_directory, roster_payload() | {"releases_per_page": 2})


def verify_resigned(run, body):
    fields = {k: v for k, v in body.items() if k not in ("signature_hex", "body_sha256")}
    raw = c.canonical_json(c._seal(fields, run.operator))
    c.verify_export_sanitization(
        raw, roster=run.roster, human_auth_pubkey_hex=public(run.human),
        witness_pubkey_hex=public(run.witness), detached_signature=run.operator.sign(raw),
    )
    return raw


def paced_finish(start, total_requests):
    duration = timedelta(seconds=ceil(c._min_dispatch_seconds(total_requests)))
    return c._utc_text(c._timestamp(start) + duration)


def run_against_control(run, monkeypatch, callback):
    """Compare signed observations with the same roster, commitments, directory and start."""
    raw, _ = run.success(monkeypatch, callback)
    receipt = json.loads(raw)
    clean, _ = collect(payload=run.roster.payload())
    body = {k: v for k, v in receipt.items() if k not in ("signature_hex", "body_sha256")}
    # A shortened or halted pass cannot supply the finish time for a full control.
    body["finished_at_utc"] = paced_finish(body["started_at_utc"], clean["total_requests"])
    control = c._seal(body | clean, run.operator)
    c.verify_export_sanitization(control, roster=run.roster)
    assert control["nominees"][0]["disposition"] == c._REVIEW
    assert receipt["observed_access_log"] != control["observed_access_log"]
    assert receipt["body_sha256"] != control["body_sha256"]
    assert receipt["signature_hex"] != control["signature_hex"]
    assert b"lab/program" not in raw and b"https://" not in raw and b"SECRET_BODY" not in raw
    return receipt


def requests_for(run, index):
    base = REPO_URLS[index]
    return [url for url in run.opener.urls if url == base or url.startswith(base + "/")]


@pytest.mark.parametrize("name", ["lab/program2", "LAB/PROGRAM2"])
def test_signed_unbound_slug_collision_preempts_both_slots(unbound, monkeypatch, name):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {"full_name": name})
        return good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    assert_terminal(receipt, 24)
    first, second = receipt["nominees"][:2]
    assert first["identity_status"] == "IDENTITY_MISMATCH"
    assert first["endpoint_statuses"] == {"N01.repo": "IDENTITY_MISMATCH"}
    assert second["endpoint_statuses"] == {}
    assert first["disposition"] == second["disposition"] == c._QUARANTINE
    assert requests_for(unbound, 0) == [REPO_URLS[0]] and not requests_for(unbound, 1)
    projection = receipt["observed_access_log"][0]["projection"]
    assert projection["repo_slug_sha256"] == sha256(b"lab/program2").hexdigest()
    assert name.encode() not in c.canonical_json(receipt)


@pytest.mark.parametrize("patch", [
    {"private": True, "visibility": "public"}, {"private": False, "visibility": "private"},
    {"visibility": ""}, {"visibility": "???"}, {"default_branch": " "}, {"default_branch": "\u0000"},
    {"visibility": "internal"}, {"visibility": " public"}, {"visibility": "public "},
    {"visibility": "publİc"}, {"private": True, "visibility": "prıvate"},
    {"visibility": "nonpublic"}, {"visibility": "SECRET_BODY"},
])
def test_malformed_repo_stops_signed_pass_at_first_attempt(unbound, monkeypatch, patch):
    data = repo() | patch
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        project("repo", data)
    raw, _ = unbound.success(monkeypatch, lambda url: FakeResponse(url, data))
    receipt = json.loads(raw)
    assert_first_repo_stop(receipt, unbound.opener.urls)
    assert receipt["terminal_record"]["skipped_nominee_count"] == 23
    assert receipt["quarantined_slots"] == []


@pytest.mark.parametrize("visibility", ["private", "internal", "PrIvAtE", "INTERNAL"])
def test_signed_nonpublic_repo_advances_without_followups(unbound, monkeypatch, visibility):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {"private": True, "visibility": visibility})
        return good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    assert_terminal(receipt, 24)
    first = receipt["nominees"][0]
    assert first["endpoint_statuses"] == {"N01.repo": "NONPUBLIC_REPOSITORY"}
    assert first["identity_status"] == "NONPUBLIC_REJECTED" and first["disposition"] == c._HOLD
    assert requests_for(unbound, 0) == [REPO_URLS[0]]
    assert receipt["total_requests"] == 70 and receipt["failed_requests"] == 1
    projection = receipt["observed_access_log"][0]["projection"]
    assert projection["private"] is True and projection["visibility"] == "nonpublic"
    assert first["repo_id_sha256"] == projection["repo_id_sha256"]
    assert unbound.opener.urls[1] == REPO_URLS[1] and receipt["quarantined_slots"] == []


@pytest.mark.parametrize("change", [{"private": False}, {"visibility": "public"}])
def test_resigned_contradictory_nonpublic_projection_is_invalid(unbound, monkeypatch, change):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {"private": True, "visibility": "private"})
        return good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    log = receipt["observed_access_log"]
    assert log[0]["status"] == "NONPUBLIC_REPOSITORY"
    log[0]["projection"].update(change)
    with pytest.raises(ValueError):
        c._replay(receipt["frame"], log, receipt["stop_reason"], c._timestamp(NOW))
    forbid_replay(monkeypatch)
    assert_tampering_rejected(unbound, receipt)


def test_case_insensitive_public_scope_does_not_allow_missing_flags(no_delay):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {"full_name": "LAB/Program1", "visibility": "PuBliC"})
        if url == REPO_URLS[1]:
            data = repo(2)
            del data["private"], data["visibility"]
            return FakeResponse(url, data)
        return good_response(url)

    summary, opener = collect(respond)
    assert summary["nominees"][0]["disposition"] == c._REVIEW
    assert summary["observed_access_log"][0]["projection"]["visibility"] == "public"
    assert opener.urls[3:] == [REPO_URLS[1]]
    assert_terminal(summary, 2, "PROJECTION_AMBIGUOUS", "N02.repo")
    assert summary["observed_access_log"][3]["projection"] is None


@pytest.mark.parametrize("parent", ["lab/program2", *sorted(c.ARCHIVED_ORIGINAL_NOMINEE_SLUGS)])
def test_signed_parent_name_preempts_continuation_and_unbound_alias(unbound, monkeypatch, parent):
    def respond(url):
        if url == REPO_URLS[0]:
            parent_id = 2 if parent == repo_slug(2) else 502
            data = repo() | {"fork": True, "parent": {"id": parent_id, "full_name": parent}}
            return FakeResponse(url, data)
        return good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    assert_terminal(receipt, 24)
    first, second = receipt["nominees"][:2]
    assert first["disposition"] == c._QUARANTINE and first["endpoint_statuses"] == {"N01.repo": "OK"}
    assert requests_for(unbound, 0) == [REPO_URLS[0]]
    projection = receipt["observed_access_log"][0]["projection"]
    assert projection["parent_repo_slug_sha256"] == sha256(parent.lower().encode("ascii")).hexdigest()
    assert parent.encode() not in c.canonical_json(receipt)
    if parent == "lab/program2":
        assert second["disposition"] == c._QUARANTINE and second["endpoint_statuses"] == {}
        assert not requests_for(unbound, 1)
    else:
        assert second["disposition"] == c._REVIEW


@pytest.mark.parametrize("second_parent", [
    {"id": 502, "full_name": "OTHER/Parent"}, {"id": 501, "full_name": "other/renamed"},
])
def test_signed_forks_sharing_parent_quarantine_both(unbound, monkeypatch, second_parent):
    def respond(url):
        if url in REPO_URLS[:2]:
            index = REPO_URLS.index(url)
            parent = second_parent if index else {"id": 501, "full_name": "other/parent"}
            return FakeResponse(url, repo(index + 1) | {"fork": True, "parent": parent})
        return good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    assert all(row["disposition"] == c._QUARANTINE for row in receipt["nominees"][:2])
    assert len(requests_for(unbound, 0)) == 3 and requests_for(unbound, 1) == [REPO_URLS[1]]
    assert b"other/" not in c.canonical_json(receipt).lower()


RELEASES_URL = REPO_URLS[0] + "/releases"
PAGE_URL = RELEASES_URL + "?per_page=2&page="


def link(page, relation):
    return f'<{PAGE_URL}{page}>; rel="{relation}"'


@pytest.mark.parametrize("advertised,last", [
    pytest.param(True, 2, id="empty_advertised"),
    pytest.param(True, None, id="next_without_last"),
    pytest.param(True, 3, id="next_and_later_last"),
    pytest.param(False, None, id="unadvertised_probe"),
])
def test_empty_second_page_after_full_first(advertised, last, no_delay):
    base = RELEASES_URL + "?per_page=1&page="

    def respond(url):
        if url == base + "1" and advertised:
            header = f'<{base}2>; rel="next"'
            if last is not None:
                header += f', <{base}{last}>; rel="last"'
            return FakeResponse(url, [release()], headers={"Link": header})
        if url.endswith("&page=2"):
            return FakeResponse(url, [])
        return good_response(url)

    summary, opener = collect(respond, roster_payload() | {"releases_per_page": 1})
    assert_terminal(summary, 24)
    assert opener.urls[2:4] == [base + "1", base + "2"]
    assert summary["observed_access_log"][2]["pagination_next_advertised"] is advertised
    first, second = summary["nominees"][:2]
    assert first["snapshot_anomalies"] == (["ADVERTISED_NEXT_EMPTY_PAGE"] if advertised else [])
    assert first["disposition"] == (c._HOLD if advertised else c._REVIEW)
    assert second["disposition"] == c._REVIEW and second["snapshot_anomalies"] == []


@pytest.mark.parametrize("last,empty_page", [(2, 2), (3, 2), (3, 3), (1, 2)])
def test_signed_empty_page_covered_only_by_earlier_last(offline_directory, monkeypatch, last, empty_page):
    run = OfflineRun(offline_directory, roster_payload() | {
        "releases_per_page": 2, "max_release_pages": empty_page,
    })

    def respond(url):
        if url == PAGE_URL + "1":
            return FakeResponse(url, [release(), release(2)], headers={"Link": link(last, "last")})
        if url == PAGE_URL + str(empty_page):
            return FakeResponse(url, [])
        if url == PAGE_URL + "2":
            return FakeResponse(url, [release(3), release(4)])  # No Link on this middle page.
        return good_response(url)

    raw, _ = run.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert_terminal(receipt, 24)
    assert receipt["total_requests"] == 72 + empty_page - 1
    first, second = receipt["nominees"][:2]
    assert first["endpoint_statuses"][f"N01.releases.p{empty_page}"] == "OK"
    assert first["release_count_observed"] == 2 * (empty_page - 1)
    assert second["disposition"] == c._REVIEW and second["snapshot_anomalies"] == []
    if empty_page > last:
        assert first["snapshot_anomalies"] == [] and first["disposition"] == c._REVIEW
    else:
        assert first["snapshot_anomalies"] == ["ADVERTISED_LAST_EMPTY_PAGE"]
        assert first["disposition"] == c._HOLD
        first.update(snapshot_anomalies=[], disposition=c._REVIEW)
        forbid_replay(monkeypatch)
        assert_tampering_rejected(run, receipt)


@pytest.mark.parametrize("second", ["empty", "failed", "capped"])
def test_earlier_provenance_anomaly_survives_incomplete_pagination(unbound, monkeypatch, second):
    def respond(url):
        if url == PAGE_URL + "1":
            early = {"published_at": "2010-01-01T00:00:00Z"}
            return FakeResponse(url, [release() | early, release(2) | early],
                                headers={"Link": link(2, "next")})
        if url == PAGE_URL + "2":
            if second == "failed":
                return FakeResponse(url, {}, status=503)
            return FakeResponse(url, [] if second == "empty" else [release(3), release(4)])
        return good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert_terminal(receipt, 24)
    first = receipt["nominees"][0]
    expected = ["RELEASE_PUBLISHED_BEFORE_REPO_CREATED"]
    if second == "empty":
        expected.append("ADVERTISED_NEXT_EMPTY_PAGE")
    assert first["snapshot_anomalies"] == expected and first["disposition"] == c._HOLD
    assert first["release_count_observed"] == {"empty": 2, "failed": None, "capped": 4}[second]
    assert first["releases_pagination_truncated"] is (second == "capped")
    first["snapshot_anomalies"].clear()
    with pytest.raises(ValueError):
        verify_resigned(unbound, receipt)


@pytest.mark.parametrize("later_draft", [False, True], ids=["release_before_repo", "later_page_draft"])
def test_release_before_repo_is_unresolved_provenance(unbound, monkeypatch, later_draft):
    early = release(3) | {"published_at": "2010-01-01T00:00:00Z", "draft": later_draft}

    def respond(url):
        if url == PAGE_URL + "1":
            return FakeResponse(url, [release(), release(2)] if later_draft else [early])
        if url == PAGE_URL + "2":
            return FakeResponse(url, [early])
        return good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    assert_terminal(receipt, 24)
    first, second = receipt["nominees"][:2]
    assert first["snapshot_anomalies"] == ["RELEASE_PUBLISHED_BEFORE_REPO_CREATED"]
    assert first["disposition"] == c._HOLD
    assert second["disposition"] == c._REVIEW and second["snapshot_anomalies"] == []


@pytest.mark.parametrize("header", [
    link(3, "next"), link(1, "prev"), link(2, "first"), link(0, "last"),
    link(2, "next") + ", " + link(1, "last"), link(2, "next") + ", " + link(2, "NEXT"),
    link(2, "next").replace("api.github.com", "api.github.com.example.org"),
    link(2, "next").replace("https://", "http://"), link(2, "next").replace("program1", "program2"),
    link(2, "next").replace("per_page=2", "per_page=1"), link(2, "next").replace("per_page=2&", ""),
    link(2, "next").replace(">", "&page=2>"), link(2, "next").replace(">", "&extra=1>"),
    link(2, "next").replace(">", "#fragment>"), link(2, "next").replace('"next"', "next"),
    link(2, "next") + '; rel="last"', link(2, "next") + ",", link(2, "unknown"), "", "SECRET_BODY",
])
def test_signed_invalid_link_stops_before_reading_page(unbound, monkeypatch, header):
    response = FakeResponse(PAGE_URL + "1", [release()], headers={"Link": header})

    def respond(url):
        return response if url == response.url else good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    assert response.closed and not response.read_sizes
    row = receipt["nominees"][0]
    assert row["endpoint_statuses"]["N01.releases.p1"] == "INVALID_HEADERS"
    assert row["disposition"] == c._HOLD and row["release_count_observed"] is None
    assert requests_for(unbound, 0) == [REPO_URLS[0], REPO_URLS[0] + "/license", PAGE_URL + "1"]


@pytest.mark.parametrize("rows", [[], [release()]])
@pytest.mark.parametrize("header,has_next,last", [
    (link(2, "next"), True, None), (link(3, "last"), False, 3),
    (link(2, "next") + ", " + link(3, "last"), True, 3),
])
def test_signed_short_page_with_more_advertised_is_ambiguous(unbound, monkeypatch, rows, header,
                                                            has_next, last):
    def respond(url):
        if url == PAGE_URL + "1":
            return FakeResponse(url, rows, headers={"Link": header})
        return good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    event = receipt["observed_access_log"][2]
    assert event["status"] == "PROJECTION_AMBIGUOUS" and event["projection"] is None
    assert event["pagination_next_advertised"] is has_next and event["pagination_last_page"] == last
    first = receipt["nominees"][0]
    assert first["disposition"] == c._HOLD and first["release_count_observed"] is None
    assert requests_for(unbound, 0)[2:] == [PAGE_URL + "1"]


@pytest.mark.parametrize("second_link", [None, link(2, "last")])
def test_short_second_page_cannot_discard_an_earlier_last_page(unbound, monkeypatch, second_link):
    def respond(url):
        if url == PAGE_URL + "1":
            return FakeResponse(url, [release(), release(2)], headers={"Link": link(3, "last")})
        if url == PAGE_URL + "2":
            headers = {} if second_link is None else {"Link": second_link}
            return FakeResponse(url, [release(3)], headers=headers)
        return good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    first = receipt["nominees"][0]
    assert first["endpoint_statuses"]["N01.releases.p2"] == "PROJECTION_AMBIGUOUS"
    assert first["disposition"] == c._HOLD and first["release_count_observed"] is None
    assert receipt["nominees"][1]["disposition"] == c._REVIEW
    assert requests_for(unbound, 0)[2:] == [PAGE_URL + "1", PAGE_URL + "2"]


@pytest.mark.parametrize("last", [2, 3])
def test_valid_links_never_extend_schedule_or_clear_full_cap_hold(unbound, monkeypatch, last):
    def respond(url):
        if url == PAGE_URL + "1":
            header = f'<{RELEASES_URL}?page=2&per_page=2>; rel="next", ' + link(last, "last")
            return FakeResponse(url, [release(), release(2)], headers={"Link": header})
        if url == PAGE_URL + "2":
            entries = [link(1, "first"), link(1, "prev"), link(last, "last")]
            if last == 3:
                entries.append(link(3, "next"))
            return FakeResponse(url, [release(3), release(4)], headers={"Link": ", ".join(entries)})
        return good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert RELEASES_URL.encode() not in raw
    assert requests_for(unbound, 0)[2:] == [PAGE_URL + "1", PAGE_URL + "2"]
    pages = receipt["observed_access_log"][2:4]
    assert [event["pagination_next_advertised"] for event in pages] == [True, last == 3]
    assert all(event["pagination_last_page"] == last and event["status"] == "OK" for event in pages)
    first = receipt["nominees"][0]
    assert first["releases_pagination_truncated"] and first["release_count_observed"] == 4
    assert first["disposition"] == c._HOLD


@pytest.mark.parametrize("header", [link(2, "prev"), link(1, "last"), link(2, "next")])
def test_invalid_second_page_relations(header, no_delay):
    def respond(url):
        if url == PAGE_URL + "1":
            return FakeResponse(url, [release(), release(2)])
        if url == PAGE_URL + "2":
            return FakeResponse(url, [release(3)], headers={"Link": header})
        return good_response(url)

    summary, _ = collect(respond, roster_payload() | {"releases_per_page": 2})
    first = summary["nominees"][0]
    assert first["endpoint_statuses"]["N01.releases.p2"] == "INVALID_HEADERS"
    assert first["disposition"] == c._HOLD and first["release_count_observed"] is None


ONE_SECOND_LATER = "2026-12-23T12:00:01Z"
AFTER_FIRST_RELEASE = "2026-12-23T12:00:02Z"
FUTURE = "2099-01-01T00:00:00Z"


@pytest.mark.parametrize("near_future", [True, False])
@pytest.mark.parametrize("field", ["created_at", "published_at"])
def test_signed_future_metadata_is_held(unbound, monkeypatch, field, near_future):
    # The repository is observed at start, and the first release one second later.
    future = ONE_SECOND_LATER if field == "created_at" else AFTER_FIRST_RELEASE
    if not near_future:
        future = FUTURE

    def respond(url):
        if field == "created_at" and url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {field: future})
        if field == "published_at" and url == PAGE_URL + "1":
            return FakeResponse(url, [release() | {field: future}])
        return good_response(url)

    receipt = run_against_control(unbound, monkeypatch, respond)
    assert receipt["finished_at_utc"] == paced_finish(NOW, receipt["total_requests"])
    first = receipt["nominees"][0]
    event = receipt["observed_access_log"][0 if field == "created_at" else 2]
    assert event["status"] == "PROJECTION_AMBIGUOUS" and event["projection"] is None
    assert first["disposition"] == c._HOLD and first["release_count_observed"] is None
    assert len(requests_for(unbound, 0)) == (1 if field == "created_at" else 3)
    if field == "created_at":
        assert_first_repo_stop(receipt, unbound.opener.urls)
    else:
        assert_terminal(receipt, 24)
    assert future.encode() not in c.canonical_json(receipt)


def test_acquisition_uses_observation_time_even_if_release_precedes_sealing(unbound, monkeypatch):
    def respond(url):
        if url == PAGE_URL + "1":
            future_draft = release(2) | {"published_at": AFTER_FIRST_RELEASE, "draft": True}
            return FakeResponse(url, [release(), future_draft])
        return good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert receipt["finished_at_utc"] > AFTER_FIRST_RELEASE
    first = receipt["nominees"][0]
    assert first["endpoint_statuses"]["N01.releases.p1"] == "PROJECTION_AMBIGUOUS"
    assert first["disposition"] == c._HOLD and first["release_count_observed"] is None
    assert requests_for(unbound, 0)[2:] == [PAGE_URL + "1"]


def test_signed_observations_at_exact_snapshot_second_are_valid(unbound, monkeypatch):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {"created_at": NOW})
        if url == PAGE_URL + "1":
            return FakeResponse(url, [release() | {"published_at": ONE_SECOND_LATER}])
        return good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    log = receipt["observed_access_log"]
    assert log[0]["projection"]["created_at"] == NOW
    assert log[2]["projection"][0]["published_at"] == ONE_SECOND_LATER
    assert receipt["nominees"][0]["disposition"] == c._REVIEW
    monkeypatch.setattr(c, "_utc_clock", lambda: pytest.fail("Replay consulted the current clock"))
    c.verify_export_sanitization(raw, roster=unbound.roster)


@pytest.mark.parametrize("option", [
    "--reviewed-git-head", "--run-id", "--roster-file", "--signing-key", "--output-dir",
    "--human-authorization-file", "--human-auth-pubkey-hex", "--external-witness-file",
    "--witness-pubkey-hex",
])
def test_missing_cli_prerequisite_never_opens(offline, option):
    del offline.options[option]
    assert offline.run() == 2
    assert not list(offline.output.iterdir())


@pytest.mark.parametrize("head", ["0" * 40, "A" * 40, "1" * 39, "2" * 40])
def test_unreviewed_or_invalid_head(offline, head):
    offline.options["--reviewed-git-head"] = head
    assert offline.run() == 2


@pytest.mark.parametrize("patch", [
    {"expires_at_utc": NOW}, {"expires_at_utc": "2026-12-23T11:50:00Z"},
    {"issued_at_utc": "2026-12-23T12:01:00Z"}, {"review_basis_sha256": "0" * 64},
    {"roster_sha256": "1" * 64}, {"custodian_sha256": "2" * 64},
    {"turn17_ruling_sha256": "a" * 64}, {"turn18_ruling_sha256": "b" * 64},
    {"endpoint_policy_sha256": "3" * 64}, {"reviewed_git_head": "a" * 40},
    {"run_id": "d2f82b4a-035f-4011-92a9-a513bbf0c44e"}, {"text": "SECRET_BODY"},
])
def test_invalid_human_scope_even_when_signed_and_witnessed(offline, patch):
    offline.authorize(patch)
    assert offline.run() == 2
    assert not list(offline.output.iterdir())


@pytest.mark.parametrize("patch", [
    {"run_id": "d2f82b4a-035f-4011-92a9-a513bbf0c44e"}, {"start_sha256": "9" * 64},
    {"witnessed_at_utc": "2026-12-23T10:59:59Z"}, {"witnessed_at_utc": "2026-12-23T12:00:01Z"},
    {"operator_public_key_hex": "a" * 64}, {"reviewed_git_head": "6" * 40},
    {"roster_sha256": "3" * 64}, {"custodian_sha256": "1" * 64}, {"endpoint_policy_sha256": "2" * 64},
])
def test_unbound_or_out_of_window_external_witness(offline, patch):
    offline.authorize(witness_patch=patch)
    assert offline.run() == 2


@pytest.mark.parametrize("case", [
    "bad_human_signature", "bad_witness_signature", "missing_human_file", "missing_witness_file",
    "same_witness", "same_human", "same_reviewers", "untrusted_witness", "short_roster",
    "substitution", "dirty", "noncanonical", "local_only",
])
def test_gate_fails_before_access(offline, monkeypatch, case):
    if case == "bad_human_signature":
        offline.authorize(human=offline.witness)
    elif case == "bad_witness_signature":
        offline.authorize(witness=offline.human)
    elif case == "missing_human_file":
        offline.options["--human-authorization-file"] = offline.base / "missing"
    elif case == "missing_witness_file":
        offline.options["--external-witness-file"] = offline.base / "missing"
    elif case == "same_witness":
        offline.options["--witness-pubkey-hex"] = public(offline.operator)
        offline.authorize({"witness_public_key_hex": public(offline.operator)}, witness=offline.operator)
    elif case == "same_human":
        offline.options["--human-auth-pubkey-hex"] = public(offline.operator)
        offline.authorize({"human_public_key_hex": public(offline.operator)}, human=offline.operator)
    elif case == "same_reviewers":
        offline.options["--witness-pubkey-hex"] = public(offline.human)
        offline.authorize({"witness_public_key_hex": public(offline.human)}, witness=offline.human)
    elif case == "untrusted_witness":
        offline.options["--witness-pubkey-hex"] = "f" * 64
    elif case in ("short_roster", "substitution"):
        offline.roster_file.write_bytes(c.canonical_json(roster_payload(23 if case == "short_roster" else 24)))
    elif case == "dirty":
        def dirty(head):
            raise ValueError("invented dirty checkout")
        monkeypatch.setattr(c, "_verify_checkout", dirty)
    elif case == "noncanonical":
        offline.auth_file.write_bytes(offline.auth_file.read_bytes() + b"\n")
    else:
        offline.witness_file.write_bytes(c.canonical_json({"witnessed_at_utc": NOW}))
    assert offline.run() == 2
    assert not list(offline.output.iterdir())


@pytest.mark.parametrize("case", [
    "key_symlink", "key_hardlink", "key_parent_link", "key_short", "key_long", "key_directory",
    "output_link", "output_parent_link", "output_file", "output_missing", "other_directory",
    "inventory.json", "inventory.sig", "existing_symlink", "existing_hardlink",
])
def test_file_custody_and_exclusive_creation(offline, case):
    link = offline.base / "link"
    key = offline.key
    directory = offline.output
    if case == "key_symlink":
        link.symlink_to(key)
        key = link
    elif case == "key_hardlink":
        os.link(key, link)
    elif case == "key_parent_link":
        link.symlink_to(offline.base)
        key = link / key.name
    elif case in ("key_short", "key_long"):
        key.write_bytes(b"x" * (31 if case == "key_short" else 33))
    elif case == "key_directory":
        key = offline.base
    elif case == "output_link":
        link.symlink_to(directory)
        directory = link
    elif case == "output_parent_link":
        link.symlink_to(offline.base)
        directory = link / directory.name
    elif case == "output_file":
        directory = key
    elif case == "output_missing":
        directory = link
    elif case == "other_directory":
        link.mkdir()
        directory = link
    elif case == "existing_symlink":
        (directory / "inventory.sig").symlink_to(link)
    elif case == "existing_hardlink":
        os.link(offline.roster_file, directory / "inventory.json")
    else:
        (directory / case).write_bytes(b"preserved")
    before = {p.name: p.read_bytes() if p.is_file() else None for p in offline.output.iterdir()}
    offline.options.update({"--signing-key": key, "--output-dir": directory})
    assert offline.run() == 2
    assert before == {p.name: p.read_bytes() if p.is_file() else None for p in offline.output.iterdir()}


@pytest.mark.parametrize("name", ["workflow", "stage0_k0_v22", "RAW_CACHE", "custody", "stage0_arena_b"])
@pytest.mark.parametrize("option", ["--signing-key", "--output-dir"])
def test_protected_components(offline, name, option):
    protected = offline.base / name
    protected.mkdir()
    if option == "--signing-key":
        path = protected / "key"
        path.write_bytes(offline.key.read_bytes())
    else:
        path = protected
        with pytest.raises(ValueError):
            with c._directory(path):
                pytest.fail("Protected directory opened")
    offline.options[option] = path
    assert offline.run() == 2


@pytest.mark.parametrize("turn", [17, 18])
def test_ruling_pins_independently_change_endpoint_policy(offline, monkeypatch, turn):
    original = c.endpoint_policy_sha256(offline.roster)
    monkeypatch.setattr(c, f"TURN{turn}_RULING_SHA256", "d" * 64)
    assert c.endpoint_policy_sha256(offline.roster) != original
    assert offline.run() == 2
    assert not list(offline.output.iterdir())


def test_offline_cli_signatures_and_no_reuse(offline, monkeypatch, capsys):
    raw, detached = offline.success(monkeypatch)
    printed = json.loads(capsys.readouterr().out)
    assert printed["inventory_sha256"] == sha256(raw).hexdigest()
    assert printed["signature_sha256"] == sha256(detached).hexdigest()
    assert set(p.name for p in offline.output.iterdir()) == {"inventory.json", "inventory.sig"}
    receipt = json.loads(raw)
    assert c.canonical_json(receipt) == raw
    c.verify_export_sanitization(receipt)
    assert receipt["schema_version"] == "hegel_dual.arena_a1.json_metadata_custodian.v3"
    assert receipt["turn17_ruling_sha256"] == "e05b7705f6e0d352da79542d74217ad282b25c2a6f8baa06ca31718361e65d55"
    assert receipt["turn18_ruling_sha256"] == "0557dacc39d28d0e2d04ba3596957408b7acd9c0da0cf4e7d102de80f3b9b3c3"
    for turn in (17, 18):
        key = f"turn{turn}_ruling_sha256"
        assert receipt[key] == receipt["human_authorization"][key]
    assert_terminal(receipt, 24)
    assert receipt["custodian_sha256"] == sha256(Path(c.__file__).read_bytes()).hexdigest()
    assert receipt["roster_sha256"] == sha256(c.canonical_json(offline.roster.payload())).hexdigest()
    assert receipt["endpoint_policy_sha256"] == c.endpoint_policy_sha256(offline.roster)
    assert receipt["source_admission"] == "NONE" and receipt["census_execution"] == "HOLD"
    assert receipt["unresolved_items"] == [
        "COMPLETE_AUTHORSHIP", "COMPLETE_ANCESTRY_DAG", "NATIVE_PROPERTY_SEMANTICS",
        "PER_ASSET_LEGAL_GRANTS", "SIGNED_STRUCTURED_HUMAN_REVIEW",
    ]
    assert receipt["envelope_isolation"] == {
        "transport_separate_from_projection": True, "discarded_fields_never_deserialized": True,
        "free_text_classification_enabled": False,
    }
    assert receipt["total_requests"] == 72 and len(receipt["nominees"]) == 24
    assert receipt["total_bytes"] == sum(event["bytes_read"] for event in receipt["observed_access_log"])
    for word in (b"private-branch-name", b"opaque-tag-", b"opaque-target", b'"expected_repo_id"',
                 b'"repo_id"', b'"parent"', b"https://", b"SECRET_BODY"):
        assert word not in raw
    for obj, signer in ((receipt["human_authorization"], offline.human),
                        (receipt["start_commitment"], offline.operator),
                        (receipt["external_witness"], offline.witness), (receipt, offline.operator)):
        payload = {k: v for k, v in obj.items() if k != "signature_hex"}
        signer.public_key().verify(bytes.fromhex(obj["signature_hex"]), c.canonical_json(payload))
    body = {k: v for k, v in receipt.items() if k not in ("body_sha256", "signature_hex")}
    assert sha256(c.canonical_json(body)).hexdigest() == receipt["body_sha256"] == printed["body_sha256"]
    monkeypatch.setattr(c, "_build_opener", lambda: pytest.fail("Replayed authorization"))
    assert offline.run() == 2
    assert (offline.output / "inventory.json").read_bytes() == raw


def test_verifier_rejects_wrong_external_pins_bytes_and_signatures(offline, monkeypatch):
    raw, detached = offline.success(monkeypatch)
    for invalid in (raw + b"\n", raw[:-1], b'{"extra":true,' + raw[1:], raw.replace(b'"NONE"', b'"GO"')):
        with pytest.raises(ValueError):
            c.verify_export_sanitization(invalid)
    for kw in ({"detached_signature": detached[:-1]}, {"detached_signature": b"x" * 64},
               {"human_auth_pubkey_hex": public(offline.witness)},
               {"witness_pubkey_hex": public(offline.operator)}, {"roster": parse_roster(roster_payload())}):
        with pytest.raises(ValueError):
            c.verify_export_sanitization(raw, **kw)
    for field in ("body_sha256", "signature_hex"):
        record = json.loads(raw)
        record[field] = "a" * len(record[field])
        with pytest.raises(ValueError):
            c.verify_export_sanitization(record)


def test_resigning_cannot_bypass_schema_or_replay(offline, monkeypatch):
    raw, _ = offline.success(monkeypatch)

    def change(path, value):
        body = json.loads(raw)
        del body["signature_hex"], body["body_sha256"]
        item = body
        for part in path[:-1]:
            item = item[part]
        item[path[-1]] = value
        body["body_sha256"] = sha256(c.canonical_json(body)).hexdigest()
        with pytest.raises(ValueError):
            c.verify_export_sanitization(signed(body, offline.operator))

    for key in ("custodian_sha256", "endpoint_policy_sha256", "roster_sha256",
                "turn17_ruling_sha256", "turn18_ruling_sha256"):
        change([key], "f" * 64)
    for name in ("start_commitment", "human_authorization", "external_witness"):
        change([name, "signature_hex"], "1" * 128)
    for field in ("draft", "prerelease"):
        change(["observed_access_log", 2, "projection", 0, field], 0)
    for path, value in [
        (["source_admission"], "GO"), (["census_execution"], "GO"), (["extra"], "SECRET_BODY"),
        (["unresolved_items"], []), (["envelope_isolation", "free_text_classification_enabled"], 0),
        (["frame", "max_wall_seconds"], 44.0), (["total_requests"], 71), (["total_bytes"], 0),
        (["failed_requests"], True), (["stop_reason"], "TIMEOUT"), (["nominees"], []),
        (["nominees", 0, "disposition"], "APPROVED"), (["nominees", 0, "release_count_observed"], True),
        (["nominees", 0, "endpoint_statuses", "N01.repo"], "TIMEOUT"),
        (["nominees", 0, "repo_id_sha256"], "a" * 64), (["nominees", 0, "new"], "SECRET_BODY"),
        (["observed_access_log", 0, "endpoint"], "N02.repo"),
        (["observed_access_log", 0, "projection", "archived"], 0),
        (["observed_access_log", 0, "projection", "fork"], True),
        (["observed_access_log", 0, "projection", "repo_id_sha256"], "Z" * 64),
        (["observed_access_log", 0, "projection", "repo_slug_sha256"],
         sha256(b"lab/program2").hexdigest()),
        (["observed_access_log", 0, "projection", "parent_repo_slug_sha256"], "f" * 64),
        (["observed_access_log", 0, "projection", "private"], True),
        (["observed_access_log", 0, "projection", "private"], 0),
        (["observed_access_log", 0, "projection", "visibility"], "nonpublic"),
        (["observed_access_log", 0, "projection", "visibility"], "SECRET_BODY"),
        (["observed_access_log", 0, "projection", "created_at"], "2020-02-29"),
        (["observed_access_log", 0, "status"], "NONPUBLIC_REPOSITORY"),
        (["observed_access_log", 0, "status"], "IDENTITY_MISMATCH"),
        (["observed_access_log", 0, "pagination_next_advertised"], False),
        (["observed_access_log", 1, "projection", "name"], "SECRET_BODY"),
        (["observed_access_log", 1, "projection", "spdx_id"], "SECRET_BODY"),
        (["observed_access_log", 2, "pagination_next_advertised"], True),
        (["observed_access_log", 2, "pagination_next_advertised"], 0),
        (["observed_access_log", 2, "pagination_last_page"], 3),
        (["observed_access_log", 2, "pagination_last_page"], True),
        (["observed_access_log", 2, "pagination_last_page"], 0),
        (["observed_access_log", 2, "link"], link(2, "next")),
        (["observed_access_log", 2, "projection", 0, "id"], True),
        (["observed_access_log", 2, "projection", 0, "published_at"], "2024-04-31"),
        (["observed_access_log", 2, "projection", 0, "published_at"], "2024-10-12"),
        (["observed_access_log", 2, "projection", 0, "tag_name_sha256"], "raw-tag"),
        (["observed_access_log", 2, "projection", 0, "target_commitish_sha256"], "raw-target"),
        (["observed_access_log", 2, "status"], "PROJECTION_AMBIGUOUS"),
        (["observed_access_log", 2, "bytes_read"], 524289),
        (["observed_access_log"], json.loads(raw)["observed_access_log"][:-1]),
    ]:
        change(path, value)


@pytest.mark.parametrize("future", ["2026-12-23T12:00:37Z", FUTURE])
@pytest.mark.parametrize("field", ["created_at", "published_at"])
def test_resigned_future_metadata_rejected_against_finish_time(unbound, monkeypatch, field, future):
    raw, _ = unbound.success(monkeypatch)
    body = json.loads(raw)
    del body["signature_hex"], body["body_sha256"]
    # Even a one-second overrun of the 72-attempt finish must be rejected.
    assert body["finished_at_utc"] == "2026-12-23T12:00:36Z"
    log = body["observed_access_log"]
    projection = log[0]["projection"] if field == "created_at" else log[2]["projection"][0]
    projection[field] = future
    forged = c._seal(body, unbound.operator)
    monkeypatch.setattr(c, "_utc_clock", lambda: c._timestamp("2100-01-01T00:00:00Z"))
    with pytest.raises(ValueError):
        c.verify_export_sanitization(forged, roster=unbound.roster)


def test_cli_preserves_signed_timeout_receipt(offline, monkeypatch):
    def timeout(url):
        if url == REPO_URLS[1]:
            raise TimeoutError
        return good_response(url)

    raw, _ = offline.success(monkeypatch, timeout)
    receipt = json.loads(raw)
    assert receipt["total_requests"] == 4 and receipt["stop_reason"] == "TIMEOUT"
    assert receipt["observed_access_log"][-1] == {
        "endpoint": "N02.repo", "bytes_read": 0, "projection": None, "status": "TIMEOUT",
    }
    assert len(receipt["nominees"]) == 24
    assert receipt["nominees"][1]["disposition"] == c._HOLD
    assert_terminal(receipt, 2, "TIMEOUT", "N02.repo")


@pytest.mark.parametrize("wall,attempts,visited,trigger", [
    (1.0, 2, 1, "N01.releases.p1"), (35.0, 70, 24, "N24.license"),
])
def test_dispatch_schedule_must_fit_actual_signed_frame(offline_directory, monkeypatch, wall, attempts,
                                                        visited, trigger):
    assert [c._min_dispatch_seconds(n) for n in (0, 1, 2, 72)] == [0.0, 0.0, 0.5, 35.5]
    summary, _ = collect()
    assert summary["total_requests"] == 72
    run = OfflineRun(offline_directory, roster_payload() | {"max_wall_seconds": wall})
    frame, cutoff = run.roster.public_frame(), c._timestamp(NOW)
    # The exact lower bound is inclusive. The maximum request cap is not an actual count.
    c.verify_access_log_and_summary(frame | {"max_wall_seconds": 35.5}, summary, cutoff)
    with pytest.raises(ValueError, match="dispatch schedule"):
        c.verify_access_log_and_summary(frame, summary, cutoff)
    with pytest.raises(ValueError, match="dispatch schedule"):
        c._replay(frame, summary["observed_access_log"], summary["stop_reason"], cutoff)

    # Use valid authorizations for the short budget so the policy hash still matches.
    raw, _ = run.success(monkeypatch)
    short = json.loads(raw)
    assert_terminal(short, visited, "TIMEOUT", trigger)
    assert short["total_requests"] == attempts
    if wall == 35.0:
        short["finished_at_utc"] = paced_finish(short["started_at_utc"], 72)
    with pytest.raises(ValueError, match="dispatch schedule"):
        verify_resigned(run, short | summary)


def test_collection_never_dispatches_beyond_minimum_wall_budget(no_delay):
    # Simulate an exchange that would ignore pacing and never signal a timeout.
    frame = parse_roster(roster_payload() | {"max_wall_seconds": 0.75}).public_frame()
    calls = []

    def exchange(slot, kind, page):
        calls.append((slot, kind, page))
        payload = repo() if kind == "repo" else {}
        return {"status": "OK", "projection": project(kind, payload),
                "bytes_read": len(c.canonical_json(payload))}

    summary = c._collect(frame, exchange)
    assert calls == [("N01", "repo", None), ("N01", "license", None)]
    assert_terminal(summary, 1, "TIMEOUT", "N01.releases.p1")
    c.verify_access_log_and_summary(frame, summary, c._timestamp(NOW))


def test_resigned_elapsed_time_must_accommodate_pacing_and_wall_limit(offline, monkeypatch):
    raw, _ = offline.success(monkeypatch)
    receipt = json.loads(raw)
    assert receipt["total_requests"] == 72 and receipt["started_at_utc"] == NOW
    assert receipt["finished_at_utc"] == paced_finish(NOW, 72)
    for seconds in (-1, 0, 1, 34, 35, 36, 180, 181):
        receipt["finished_at_utc"] = c._utc_text(c._timestamp(NOW) + timedelta(seconds=seconds))
        if 35 <= seconds <= 180:  # The signed clock truncates seconds. The minimum is 35.5s.
            verify_resigned(offline, receipt)
        else:
            with pytest.raises(ValueError):
                verify_resigned(offline, receipt)


def two_pages_for_first_nominee(url):
    if url == PAGE_URL + "1":
        return FakeResponse(url, [release(), release(2)])
    if url == PAGE_URL + "2":
        return FakeResponse(url, [])
    return good_response(url)


@pytest.mark.parametrize("attempts,elapsed,valid", [
    (72, 34, False), (72, 35, True), (73, 35, False), (73, 36, True),
    (3, 0, False), (3, 1, True),
])
def test_signed_dispatch_interval_boundaries(unbound, monkeypatch, attempts, elapsed, valid):
    def respond(url):
        if attempts == 3 and url == PAGE_URL + "1":
            raise TimeoutError
        return two_pages_for_first_nominee(url) if attempts == 73 else good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert receipt["total_requests"] == attempts
    receipt["finished_at_utc"] = c._utc_text(c._timestamp(NOW) + timedelta(seconds=elapsed))
    if valid:
        verify_resigned(unbound, receipt)
    else:
        with pytest.raises(ValueError, match="signed interval too short"):
            verify_resigned(unbound, receipt)


@pytest.mark.parametrize("wall,attempts,elapsed", [(0.75, 2, 1), (35.75, 72, 36)])
def test_fractional_wall_allows_crossing_whole_seconds(offline_directory, monkeypatch, wall, attempts,
                                                       elapsed):
    run = OfflineRun(offline_directory, roster_payload() | {"max_wall_seconds": wall})
    origin = c._timestamp(NOW) + timedelta(milliseconds=800)
    monkeypatch.setattr(c, "_utc_clock", lambda: origin + timedelta(seconds=c.time.monotonic()))
    finished = c._utc_text(c._timestamp(NOW) + timedelta(seconds=elapsed))

    def respond(url):
        if url.startswith(REPO_URLS[23] + "/releases?"):
            return FakeResponse(url, [release(24) | {"published_at": finished}])
        return good_response(url)

    raw, _ = run.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert receipt["started_at_utc"] == NOW and receipt["finished_at_utc"] == finished
    assert receipt["total_requests"] == attempts and receipt["failed_requests"] == 0
    if attempts == 2:
        assert_terminal(receipt, 1, "TIMEOUT", "N01.releases.p1")
    else:
        assert_terminal(receipt, 24)
        assert receipt["observed_access_log"][-1]["projection"][0]["published_at"] == finished


@pytest.mark.parametrize("wall,valid", [(36.5, False), (36.50000000000001, True)])
def test_signed_wall_tightens_first_observation_without_rounding(offline_directory, monkeypatch,
                                                                wall, valid):
    payload = roster_payload() | {"releases_per_page": 2, "max_wall_seconds": wall}
    run = OfflineRun(offline_directory, payload)
    raw, _ = run.success(monkeypatch, two_pages_for_first_nominee)
    receipt = json.loads(raw)
    log = receipt["observed_access_log"]
    assert len(log) == 73
    receipt["finished_at_utc"] = "2026-12-23T12:00:37Z"
    log[0]["projection"]["created_at"] = AFTER_FIRST_RELEASE
    for item in log[2]["projection"]:
        item["published_at"] = AFTER_FIRST_RELEASE
    # The finish alone permits +2s. The wall requires +2s < 1 + wall - 35.5s.
    cutoff = c._timestamp(receipt["finished_at_utc"])
    c.verify_access_log_and_summary(receipt["frame"], receipt, cutoff)
    c._replay(receipt["frame"], log, receipt["stop_reason"], cutoff)
    if valid:
        verify_resigned(run, receipt)
    else:
        forbid_replay(monkeypatch)
        with pytest.raises(ValueError):
            verify_resigned(run, receipt)


def test_reconciled_one_byte_successes_rejected_even_when_resigned(offline, monkeypatch):
    raw, _ = offline.success(monkeypatch)
    receipt = json.loads(raw)
    log = receipt["observed_access_log"]
    assert receipt["total_requests"] == len(log) == 72 and all(e["status"] == "OK" for e in log)
    for event in log:
        event["bytes_read"] = 1
    receipt["total_bytes"] = 72
    with pytest.raises(ValueError):
        c._replay(receipt["frame"], log, receipt["stop_reason"], c._timestamp(NOW))
    forbid_replay(monkeypatch)
    assert_tampering_rejected(offline, receipt)


def compact_responses(repos):
    def respond(url):
        if url.endswith("/license"):
            return FakeResponse(url, {})
        if "/releases?" in url:
            return FakeResponse(url, [])
        return FakeResponse(url, repos[url])

    return respond


def test_matched_repository_bytes_and_public_aggregate(offline_directory, monkeypatch):
    payload = roster_payload()
    repos = {}
    for index, nominee in enumerate(payload["nominees"], 1):
        slug = f"org-{index:02}/repo-{index:02}"
        nominee.update(repo_slug=slug, expected_repo_id=1000 + index)
        repos[f"https://api.github.com/repos/{slug}"] = MIN_REPO | {"id": 1000 + index, "full_name": slug}

    run = OfflineRun(offline_directory, payload)
    raw, _ = run.success(monkeypatch, compact_responses(repos))
    receipt = json.loads(raw)
    frame, log = receipt["frame"], receipt["observed_access_log"]
    cutoff = c._timestamp(receipt["finished_at_utc"])
    assert len(log) == 72 and receipt["total_bytes"] == 4464
    assert all(e["bytes_read"] == 182 for e in log[::3])
    assert c._min_valid_json_bytes("repo", log[0]["projection"]) == 168
    assert c._min_valid_json_bytes("repo", log[0]["projection"], slug_len=14, id_len=4) == 182

    # With one short record there is still enough aggregate slack in the public log.
    log[0]["bytes_read"] -= 1
    receipt["total_bytes"] -= 1
    c.verify_access_log_and_summary(frame, receipt, cutoff)
    with pytest.raises(ValueError, match="repository identity bytes"):
        c.verify_access_log_and_summary(frame, receipt, cutoff, roster=run.roster)
    with pytest.raises(ValueError, match="repository identity bytes"):
        verify_resigned(run, receipt)

    for event in log[::3]:
        event["bytes_read"] = 168
    receipt["total_bytes"] = sum(e["bytes_read"] for e in log)
    assert receipt["total_bytes"] == 4128
    with pytest.raises(ValueError, match="distinct repository IDs"):
        c._replay(frame, log, receipt["stop_reason"], cutoff)
    forbid_replay(monkeypatch)
    with pytest.raises(ValueError, match="distinct repository IDs"):
        c.verify_access_log_and_summary(frame, receipt, cutoff)
    with pytest.raises(ValueError, match="repository identity bytes"):
        verify_resigned(run, receipt)


@pytest.mark.parametrize("size,duplicate", [(24, False), (32, False), (24, True)])
def test_distinct_id_bytes_use_tightest_observation_including_negatives(no_delay, size, duplicate):
    payload = roster_payload(size)
    repos = {}
    for index, nominee in enumerate(payload["nominees"], 1):
        slug = "a/" + "0123456789abcdefghijklmnopqrstuvwxyz"[index]
        nominee["repo_slug"] = slug
        repo_data = MIN_REPO | {"full_name": slug, "id": index - int(duplicate and index > 3)}
        if index == 1:
            repo_data["full_name"] = "x/y"
        elif index == 2:
            repo_data.update(private=True, visibility="private")
        elif index == 3 and duplicate:
            # A roomier second occurrence of N01's ID cannot pay for another ID.
            repo_data.update(id=1, default_branch="longer")
        repos[f"https://api.github.com/repos/{slug}"] = repo_data

    summary, _ = collect(compact_responses(repos), payload)
    frame, cutoff = parse_roster(payload).public_frame(), c._timestamp(c._utc_now())
    log = summary["observed_access_log"]
    events = [e for e in log if e["endpoint"].endswith(".repo")]
    assert [e["status"] for e in events[:3]] == ["IDENTITY_MISMATCH", "NONPUBLIC_REPOSITORY", "OK"]
    assert sum(e["bytes_read"] == 169 for e in events) == size - int(duplicate) - 9
    events[-1]["bytes_read"] -= 1
    summary["total_bytes"] -= 1
    with pytest.raises(ValueError, match="distinct repository IDs"):
        c.verify_access_log_and_summary(frame, summary, cutoff)


@pytest.mark.parametrize("archived", [False, True])
def test_compact_fork_requires_known_parent_lengths(offline_directory, monkeypatch, archived):
    payload = roster_payload()
    payload["nominees"][0]["repo_slug"] = "a/b"
    parent = {"id": 1002, "full_name": repo_slug(2)}
    if archived:
        parent = {"id": 2, "full_name": min(c.ARCHIVED_ORIGINAL_NOMINEE_SLUGS)}
    else:
        payload["nominees"][1]["expected_repo_id"] = 1002
    run = OfflineRun(offline_directory, payload)
    fork = MIN_REPO | {"fork": True, "parent": parent}

    def respond(url):
        return FakeResponse(url, fork) if url.endswith("/a/b") else good_response(url)

    raw, _ = run.success(monkeypatch, respond)
    receipt = json.loads(raw)
    first = receipt["observed_access_log"][0]
    assert first["bytes_read"] == c._min_valid_json_bytes(
        "repo", first["projection"], parent_slug_len=len(parent["full_name"]),
        parent_id_len=len(str(parent["id"])),
    )
    first["bytes_read"] -= 1
    receipt["total_bytes"] -= 1
    if archived:
        with pytest.raises(ValueError, match="repository identity bytes"):
            c.verify_access_log_and_summary(receipt["frame"], receipt, c._timestamp(NOW))
    with pytest.raises(ValueError, match="repository identity bytes"):
        verify_resigned(run, receipt)


@pytest.mark.parametrize("license_data,releases", [
    ({}, []), ({"license": {"spdx_id": "MIT"}}, [MIN_RELEASE]),
])
def test_signed_compact_responses_at_all_three_minima(offline_directory, monkeypatch, license_data, releases):
    payload = roster_payload()
    payload["nominees"][0]["repo_slug"] = MIN_REPO["full_name"]
    run = OfflineRun(offline_directory, payload)
    base = "https://api.github.com/repos/a/b"
    responses = {
        base: MIN_REPO | license_data, base + "/license": license_data,
        base + "/releases?per_page=20&page=1": releases,
    }

    def respond(url):
        return FakeResponse(url, responses[url]) if url in responses else good_response(url)

    raw, _ = run.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert receipt["total_requests"] == 72 and receipt["failed_requests"] == 0
    for kind, event in zip(("repo", "license", "releases"), receipt["observed_access_log"][:3]):
        assert event["bytes_read"] == c._min_valid_json_bytes(kind, event["projection"])


@pytest.mark.parametrize("index,kind,status,patch", [
    (0, "repo", "OK", {"fork": True, "parent": {"id": 99, "full_name": "other/parent"}}),
    (0, "repo", "NONPUBLIC_REPOSITORY", {"private": True, "visibility": "internal"}),
    (0, "repo", "IDENTITY_MISMATCH", {"full_name": repo_slug(5)}),
    (1, "license", "OK", {}),
    (2, "releases", "OK", {}),
])
def test_each_projection_requires_its_full_minimum_wire_size(unbound, monkeypatch, index, kind, status,
                                                             patch):
    def respond(url):
        return FakeResponse(url, repo() | patch) if url == REPO_URLS[0] else good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    frame, log = receipt["frame"], receipt["observed_access_log"]
    event = log[index]
    assert event["status"] == status
    minimum = c._min_valid_json_bytes(kind, event["projection"])
    assert event["bytes_read"] >= minimum > 2
    event["bytes_read"] = minimum - 1
    receipt["total_bytes"] = sum(e["bytes_read"] for e in log)

    # An undersized exchange cannot authorize further access to a repository or
    # reserve a colliding identity. Later endpoint failures only hold that row.
    transport = c._Transport(unbound.roster, FakeOpener(respond))

    def exchange(slot, endpoint, page):
        result = transport(slot, endpoint, page)
        if slot == "N01" and endpoint == kind:
            result["bytes_read"] = minimum - 1
        return result

    summary = c._collect(frame, exchange)
    assert summary["observed_access_log"][index]["status"] == "PROJECTION_AMBIGUOUS"
    assert summary["quarantined_slots"] == []
    if kind == "repo":
        assert_first_repo_stop(summary, transport.opener.urls)
    else:
        assert_terminal(summary, 24)
        assert summary["nominees"][0]["disposition"] == c._HOLD
    with pytest.raises(ValueError):
        c._replay(frame, log, receipt["stop_reason"], c._timestamp(NOW))
    forbid_replay(monkeypatch)
    assert_tampering_rejected(unbound, receipt)


@pytest.mark.parametrize("relationship", ["alias", "child"])
def test_mismatch_keeps_the_prebound_identity_reserved(relationship, no_delay):
    payload = roster_payload()
    payload["nominees"][0]["expected_repo_id"] = 901

    def respond(url):
        if url == REPO_URLS[1]:
            parent = {"id": 901, "full_name": "other/parent"}
            patch = {"id": 901} if relationship == "alias" else {"fork": True, "parent": parent}
            return FakeResponse(url, repo(2) | patch)
        return good_response(url)

    summary, opener = collect(respond, payload)
    assert opener.urls[:3] == REPO_URLS[:3]
    assert all(row["disposition"] == "QUARANTINED_ALIAS_OR_IDENTITY_CONFLICT"
               for row in summary["nominees"][:2])


@pytest.mark.parametrize("headers", [{"Retry-After": "10"}, {"X-RateLimit-Remaining": "0"}])
@pytest.mark.parametrize("raised", [True, False])
def test_explicit_rate_limit_stops_even_on_http_error(headers, raised, no_delay):
    def limited(url):
        if raised:
            raise urllib.error.HTTPError(url, 403, "refused", headers, None)
        return FakeResponse(url, {}, status=403, headers=headers)

    summary, opener = collect(limited)
    assert opener.urls == REPO_URLS[:1]
    assert summary["stop_reason"] == "RATE_LIMIT"


def test_expiry_mid_pass_prevents_further_attempts(offline, monkeypatch):
    # Expiration must be reachable within this pass's 180-second wall budget.
    offline.authorize({"expires_at_utc": ONE_SECOND_LATER})

    def expire(url):
        monkeypatch.setattr(c, "_utc_clock", lambda: c._timestamp(offline.auth["expires_at_utc"]))
        return good_response(url)

    raw, _ = offline.success(monkeypatch, expire)
    receipt = json.loads(raw)
    assert_terminal(receipt, 1, "TIMEOUT", "N01.license")
    assert receipt["total_requests"] == 1 and receipt["failed_requests"] == 0
    assert [e["endpoint"] for e in receipt["observed_access_log"]] == ["N01.repo"]


def test_deadline_before_attempt_has_no_fictitious_access(monkeypatch):
    roster = parse_roster(roster_payload())
    opener = FakeOpener()
    transport = c._Transport(roster, opener)
    clock = iter([1.0, 1.0, transport.deadline + 1.0])
    monkeypatch.setattr(c.time, "monotonic", lambda: next(clock))
    frame = roster.public_frame()
    summary = c._collect(frame, transport)
    assert_terminal(summary, 0, "TIMEOUT", "N01.repo")
    assert opener.urls == summary["observed_access_log"] == []
    assert summary["total_requests"] == summary["total_bytes"] == summary["failed_requests"] == 0
    cutoff = c._timestamp(NOW)
    c.verify_access_log_and_summary(frame, summary, cutoff)
    assert c._replay(frame, [], "TIMEOUT", cutoff) == summary
    summary["terminal_record"]["trigger_endpoint"] = "N01.license"
    with pytest.raises(ValueError):
        c.verify_access_log_and_summary(frame, summary, cutoff)


def test_preexisting_alarm_blocks_pass(offline, monkeypatch):
    monkeypatch.setattr(c.signal, "getitimer", lambda timer: (1.0, 0.0))
    assert offline.run() == 2
    assert not list(offline.output.iterdir())


@pytest.mark.parametrize("kind,page", [
    ("license", 1), ("repo", "extra"), ("releases", 0), ("releases", 3),
    ("releases", "1&other=2"), ("releases", True), ("unapproved", None),
])
def test_transport_rejects_unscheduled_paths_and_pages(kind, page):
    opener = FakeOpener()
    transport = c._Transport(parse_roster(roster_payload()), opener)
    with pytest.raises(ValueError):
        transport("N01", kind, page)
    assert not opener.urls


def test_maximum_frame_request_and_page_limits(no_delay):
    def full_pages(url):
        if "/releases?" not in url:
            return good_response(url)
        base, number = url.split("/releases?per_page=50&page=")
        assert base in REPO_URLS and number in "12345"
        start = (int(number) - 1) * 50
        return FakeResponse(url, [release(start + i) for i in range(1, 51)])

    payload = roster_payload(32) | {
        "max_release_pages": 5, "releases_per_page": 50,
        "max_wall_seconds": 300.0, "max_total_requests": 224,
    }
    roster = parse_roster(payload)
    assert parse_roster(roster.payload() | {"roster_sha256": roster.roster_sha256}) == roster
    summary, opener = collect(full_pages, payload)
    assert summary["total_requests"] == len(set(opener.urls)) == 224
    assert all(n["release_count_observed"] == 250 and n["releases_pagination_truncated"]
               and n["disposition"] == "HOLD_INCOMPLETE_OR_AMBIGUOUS_METADATA"
               for n in summary["nominees"])


@pytest.mark.parametrize("invalid", [b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80",
                                      b"\xf0\x90\x80", br"\udc00", br"\ud800\u0061"])
def test_strict_utf8_in_nested_discarded_values(invalid):
    raw = b'{"license":{"name":"' + invalid + b'","spdx_id":"MIT"}}'
    with pytest.raises(ValueError, match="PROJECTION_AMBIGUOUS"):
        c._project_json("license", raw)


def test_nested_opaque_and_discarded_strings_with_real_utf8():
    item = release() | {"tag_name": "opaque-\U0001f4a1", "target_commitish": "a\\b/c"}
    escaped = project("releases", [item])
    raw = json.dumps([item | {"body": "\U0001f4a1\nSECRET_BODY"}], ensure_ascii=False).encode()
    assert c._project_json("releases", raw) == escaped
    assert escaped[0]["tag_name_sha256"] == sha256(item["tag_name"].encode()).hexdigest()


def test_signed_cli_never_decodes_or_exports_envelope_text(offline, monkeypatch):
    marker = "SECRET_BODY"
    original_loads = json.loads

    def guarded(data, *args, **kwargs):
        assert marker not in (data if isinstance(data, str) else data.decode())
        return original_loads(data, *args, **kwargs)

    def respond(url):
        with good_response(url) as response:
            data = original_loads(response.getvalue())
        item = data[0] if isinstance(data, list) else data
        item.update(description=marker, body=marker, content=marker, assets=[{"name": marker}])
        if "license" in item:
            item["license"].update(name=marker, html_url=marker)
        return FakeResponse(url, data)

    monkeypatch.setattr(json, "loads", guarded)
    raw, _ = offline.success(monkeypatch, respond)
    assert marker.encode() not in raw
    assert original_loads(raw)["failed_requests"] == 0


@pytest.mark.parametrize("case", ["clean", "other_head", "dirty", "different_source",
                                  "different_ruling_17", "different_ruling_18"])
def test_checkout_preflight_with_invented_git_responses(monkeypatch, case):
    read_bytes = Path.read_bytes
    rulings = {17: b"invented earlier ruling", 18: b"invented new ruling"}

    def invented_ruling(path):
        for turn, ruling in rulings.items():
            if path.name == f"Hegel_Dual_T{turn}_Independent_Ruling.md":
                return b"changed" if case == f"different_ruling_{turn}" else ruling
        return read_bytes(path)

    def local_git(command, *, env, stderr):
        assert command[:3] == ["git", "--no-optional-locks", "-C"]
        assert env["GIT_NO_LAZY_FETCH"] == "1"
        action = command[4]
        if action == "rev-parse":
            return (("2" * 40 if case == "other_head" else HEAD) + "\n").encode()
        if action == "status":
            return b" M changed.py" if case == "dirty" else b""
        assert command[4:] == ["show", f"{HEAD}:hegel_dual/stage0/arena_a1_json_metadata_custodian.py"]
        return b"unreviewed" if case == "different_source" else Path(c.__file__).read_bytes()

    monkeypatch.setattr(Path, "read_bytes", invented_ruling)
    for turn, ruling in rulings.items():
        monkeypatch.setattr(c, f"TURN{turn}_RULING_SHA256", sha256(ruling).hexdigest())
    monkeypatch.setattr(c.subprocess, "check_output", local_git)
    if case == "clean":
        c._verify_checkout(HEAD)
    else:
        with pytest.raises(ValueError):
            c._verify_checkout(HEAD)


WINDOW_START = "2026-12-23T00:02:00Z"
WINDOW_END = "2026-12-23T00:05:00Z"
WINDOW_EXPIRY = "2026-12-23T00:10:00Z"
EARLY_EXPIRY = "2026-12-23T00:03:10Z"
OBSERVATION_WINDOWS = pytest.mark.parametrize("expires,observed,finished,valid", [
    (WINDOW_EXPIRY, "2026-12-23T00:03:01Z", "2026-12-23T00:04:00Z", True),
    (EARLY_EXPIRY, "2026-12-23T00:03:11Z", "2026-12-23T00:04:00Z", False),
    (WINDOW_EXPIRY, "2026-12-23T00:05:05Z", "2026-12-23T00:06:00Z", False),
    (WINDOW_EXPIRY, FUTURE, "2099-01-01T00:01:00Z", False),
    (WINDOW_EXPIRY, "2026-12-23T00:04:59Z", "2026-12-23T00:05:10Z", True),
    (EARLY_EXPIRY, EARLY_EXPIRY, "2026-12-23T00:04:00Z", True),
    (WINDOW_EXPIRY, "2026-12-23T00:05:00Z", "2026-12-23T00:05:10Z", True),
])


def authorize_observation_window(run, expires):
    run.authorize({"issued_at_utc": "2026-12-23T00:00:00Z", "expires_at_utc": expires},
                  {"witnessed_at_utc": "2026-12-23T00:01:00Z"})
    assert run.roster.max_wall_seconds == 180.0


@pytest.mark.parametrize("created,published,valid", [
    (0, 1, True), (1, 2, True), (2, 2, False), (36, 36, False),
    (0, 3, False), (0, 36, False),
])
def test_per_event_observation_cutoffs(unbound, monkeypatch, created, published, valid):
    authorize_observation_window(unbound, "2026-12-23T09:00:00Z")
    paced_clock(monkeypatch, "2026-12-23T08:00:00Z")
    raw, _ = unbound.success(monkeypatch)
    receipt = json.loads(raw)
    assert receipt["started_at_utc"] == "2026-12-23T08:00:00Z"
    assert receipt["finished_at_utc"] == "2026-12-23T08:00:36Z"
    frame, log = receipt["frame"], receipt["observed_access_log"]
    assert len(log) == 72 and log[-1]["endpoint"] == "N24.releases.p1"
    # Keep publication at or after creation so the nominee dispositions stay unchanged.
    log[0]["projection"]["created_at"] = f"2026-12-23T08:00:{created:02}Z"
    log[2]["projection"][0]["published_at"] = f"2026-12-23T08:00:{published:02}Z"
    log[-1]["projection"][0]["published_at"] = receipt["finished_at_utc"]
    cutoff = c._timestamp(receipt["finished_at_utc"])
    if valid:
        c.verify_access_log_and_summary(frame, receipt, cutoff)
        replay = c._replay(frame, log, receipt["stop_reason"], cutoff)
        assert replay["nominees"] == receipt["nominees"]
        verify_resigned(unbound, receipt)
    else:
        with pytest.raises(ValueError):
            c._replay(frame, log, receipt["stop_reason"], cutoff)
        forbid_replay(monkeypatch)
        with pytest.raises(ValueError):
            c.verify_access_log_and_summary(frame, receipt, cutoff)
        with pytest.raises(ValueError):
            verify_resigned(unbound, receipt)


ALIAS_NAME = {"full_name": "lab/program2"}
ALIAS_PARENT = {"parent": {"id": 502, **ALIAS_NAME}}
ALIAS_FORK = {"fork": True, **ALIAS_PARENT}
ALIAS_FINISH = "2026-12-23T00:03:00Z"
AFTER_ALIAS_FINISH = "2026-12-23T00:03:01Z"


def alias_responses(patch):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo(1) | {"id": 501} | patch)
        if url == REPO_URLS[1]:
            return FakeResponse(url, repo(2) | {"id": 502})
        return good_response(url)

    return respond


@pytest.mark.parametrize("patch", [
    ALIAS_NAME | {"created_at": AFTER_ALIAS_FINISH},
    ALIAS_NAME | {"created_at": FUTURE},
    ALIAS_NAME | {"id": 502, "created_at": AFTER_ALIAS_FINISH},
    ALIAS_NAME | {"id": 502, "created_at": FUTURE},
    ALIAS_FORK | {"created_at": AFTER_ALIAS_FINISH},
    ALIAS_FORK | {"created_at": FUTURE},
    ALIAS_FORK | {"private": True, "visibility": "private", "created_at": FUTURE},
    ALIAS_NAME | {"private": True, "visibility": "private", "created_at": FUTURE},
    ALIAS_PARENT | {"fork": False},
    ALIAS_PARENT | {"fork": False, "private": True, "visibility": "private", "created_at": FUTURE},
])
def test_signed_partial_alias_failure_stops_before_any_continuation(unbound, monkeypatch, patch):
    authorize_observation_window(unbound, WINDOW_EXPIRY)
    now = c._timestamp(WINDOW_START)
    monkeypatch.setattr(c, "_utc_clock", lambda: now)
    respond = alias_responses(patch)

    def observe(url):
        nonlocal now
        now = c._timestamp(ALIAS_FINISH)
        return respond(url)

    raw, _ = unbound.success(monkeypatch, observe)
    receipt = json.loads(raw)
    assert receipt["started_at_utc"] == WINDOW_START and receipt["finished_at_utc"] == ALIAS_FINISH
    assert all(n.expected_repo_id is None for n in unbound.roster.nominees[:2])
    assert_first_repo_stop(receipt, unbound.opener.urls)
    assert b"identity_projection" not in raw and b"lab/program" not in raw


@pytest.mark.parametrize("patch,status", [
    (ALIAS_FORK | {"private": True, "visibility": "internal"}, "NONPUBLIC_REPOSITORY"),
    (ALIAS_NAME | {"private": True, "visibility": "private"}, "IDENTITY_MISMATCH"),
])
def test_signed_nonpublic_alias_retains_all_reservations(unbound, monkeypatch, patch, status):
    receipt = run_against_control(unbound, monkeypatch, alias_responses(patch))
    assert_terminal(receipt, 24)
    assert requests_for(unbound, 0) == [REPO_URLS[0]] and requests_for(unbound, 1) == []
    assert receipt["total_requests"] == 67 and receipt["failed_requests"] == 1
    first, second = receipt["nominees"][:2]
    assert first["disposition"] == second["disposition"] == c._QUARANTINE
    assert first["endpoint_statuses"] == {"N01.repo": status} and second["endpoint_statuses"] == {}
    assert first["identity_status"] == {
        "IDENTITY_MISMATCH": "IDENTITY_MISMATCH", "NONPUBLIC_REPOSITORY": "NONPUBLIC_REJECTED",
    }[status]
    event = receipt["observed_access_log"][0]
    assert event["status"] == status
    evidence = event["projection"]
    expected_id = sha256(str(patch.get("id", 501)).encode()).hexdigest()
    assert evidence["repo_id_sha256"] == first["repo_id_sha256"] == expected_id
    assert evidence["repo_slug_sha256"] == sha256(patch.get("full_name", repo_slug(1)).encode()).hexdigest()
    assert evidence["parent_repo_id_sha256"] == first["parent_repo_id_sha256"] == (
        sha256(b"502").hexdigest() if "parent" in patch else None)
    assert evidence["parent_repo_slug_sha256"] == (
        sha256(b"lab/program2").hexdigest() if "parent" in patch else None)
    assert b"private-branch-name" not in c.canonical_json(receipt)


@pytest.mark.parametrize("change", ["quarantine", "schedule", "status", "parent", "late", "extra"])
def test_resigned_alias_requires_exact_quarantine_and_evidence(unbound, monkeypatch, change):
    raw, _ = unbound.success(monkeypatch, alias_responses(ALIAS_FORK))
    receipt = json.loads(raw)
    event = receipt["observed_access_log"][0]
    assert event["status"] == "OK"
    assert receipt["nominees"][1]["disposition"] == c._QUARANTINE
    if change == "quarantine":
        receipt["nominees"][1]["disposition"] = c._HOLD
    elif change == "schedule":
        # Give the unauthorized N02 attempts enough time and retain both quarantine flags.
        control, _ = collect(alias_responses({}), unbound.roster.payload())
        receipt["nominees"][1] = control["nominees"][1] | {"quarantined": True, "disposition": c._QUARANTINE}
        receipt["observed_access_log"][1:1] = control["observed_access_log"][3:6]
        receipt["total_requests"] += 3
        receipt["finished_at_utc"] = paced_finish(receipt["started_at_utc"], receipt["total_requests"])
        receipt["total_bytes"] = sum(e["bytes_read"] for e in receipt["observed_access_log"])
    elif change == "status":
        event["status"] = receipt["nominees"][0]["endpoint_statuses"]["N01.repo"] = "IDENTITY_MISMATCH"
        receipt["failed_requests"] = 1
    elif change == "parent":
        event["projection"]["parent_repo_slug_sha256"] = sha256(b"other/parent").hexdigest()
    elif change == "late":
        event["projection"]["created_at"] = FUTURE
    else:
        event["identity_projection"] = {"full_name": "SECRET_BODY"}
    with pytest.raises(ValueError):
        verify_resigned(unbound, receipt)


@pytest.mark.parametrize("complete", [True, False])
def test_expected_id_mismatch_reserves_every_conflicting_slot(offline_directory, monkeypatch, complete):
    payload = roster_payload()
    for index, expected in ((0, 501), (1, 502), (3, 504)):
        payload["nominees"][index]["expected_repo_id"] = expected
    run = OfflineRun(offline_directory, payload)
    # Four independent collisions can only be resolved from a complete, in-window envelope.
    patch = {"id": 502, "full_name": repo_slug(3), "parent": {"id": 504, "full_name": repo_slug(5)},
             "private": True, "visibility": "private", "fork": True}
    if not complete:
        patch.update(fork=False, created_at=FUTURE)
    raw, _ = run.success(monkeypatch, alias_responses(patch))
    receipt = json.loads(raw)
    if not complete:
        assert_first_repo_stop(receipt, run.opener.urls)
        return
    assert_terminal(receipt, 24)
    assert receipt["nominees"][0]["identity_status"] == "IDENTITY_MISMATCH"
    assert receipt["observed_access_log"][0]["status"] == "IDENTITY_MISMATCH"
    assert all(row["disposition"] == c._QUARANTINE for row in receipt["nominees"][:5])
    assert requests_for(run, 0) == [REPO_URLS[0]]
    assert all(not requests_for(run, index) for index in range(1, 5))
    assert run.opener.urls[1] == REPO_URLS[5]
    receipt["observed_access_log"][0]["status"] = "NONPUBLIC_REPOSITORY"
    receipt["nominees"][0].update(identity_status="NONPUBLIC_REJECTED",
                                  endpoint_statuses={"N01.repo": "NONPUBLIC_REPOSITORY"})
    with pytest.raises(ValueError):
        verify_resigned(run, receipt)


@pytest.mark.parametrize("prebound", [False, True])
@pytest.mark.parametrize("complete", [True, False])
def test_expected_id_mismatch_needs_complete_envelope(offline_directory, monkeypatch, prebound, complete):
    payload = roster_payload()
    payload["nominees"][0]["expected_repo_id"] = 501
    if prebound:
        payload["nominees"][1]["expected_repo_id"] = 502
    run = OfflineRun(offline_directory, payload)
    patch = {"id": 502, "private": True, "visibility": "private"}
    if not complete:
        patch.update(fork=True, parent=None, created_at=FUTURE)
    raw, _ = run.success(monkeypatch, alias_responses(patch))
    receipt = json.loads(raw)
    if not complete:
        assert_first_repo_stop(receipt, run.opener.urls)
        return
    assert_terminal(receipt, 24)
    first, second = receipt["nominees"][:2]
    assert first["endpoint_statuses"] == {"N01.repo": "IDENTITY_MISMATCH"}
    assert first["disposition"] == second["disposition"] == c._QUARANTINE
    assert requests_for(run, 0) == [REPO_URLS[0]]
    # With no matching slug, an unbound nominee first reveals its ID on the repo response.
    assert requests_for(run, 1) == ([] if prebound else [REPO_URLS[1]])


def test_late_seal_cannot_recover_ambiguous_archived_parent(unbound, monkeypatch):
    archived = sorted(c.ARCHIVED_ORIGINAL_NOMINEE_SLUGS)[0]
    patch = {"fork": True, "parent": {"id": 502, "full_name": archived},
             "created_at": ONE_SECOND_LATER}

    raw, _ = unbound.success(monkeypatch, alias_responses(patch))
    receipt = json.loads(raw)
    receipt["finished_at_utc"] = "2026-12-23T12:00:02Z"
    raw = verify_resigned(unbound, receipt)
    assert_first_repo_stop(json.loads(raw), unbound.opener.urls)
    assert archived.encode() not in raw and ONE_SECOND_LATER.encode() not in raw
    receipt["observed_access_log"][0]["identity_projection"] = {"created_after_cutoff": True}
    with pytest.raises(ValueError):
        verify_resigned(unbound, receipt)


@pytest.mark.parametrize("status", ["PROJECTION_AMBIGUOUS", "TRANSPORT_ERROR", "BINARY", "BYTE_LIMIT"])
def test_signed_repo_failure_without_projection_cannot_reserve_identity(unbound, monkeypatch, status):
    def respond(url):
        if url != REPO_URLS[0]:
            return good_response(url)
        if status == "TRANSPORT_ERROR":
            raise OSError("invented failure")
        if status == "BINARY":
            return FakeResponse(url, b"PK\x03\x04")
        if status == "BYTE_LIMIT":
            size = unbound.roster.max_bytes_per_endpoint + 1
            return FakeResponse(url, {}, headers={"Content-Length": str(size)})
        return FakeResponse(url, c.canonical_json(repo() | ALIAS_NAME) + b"}")

    raw, _ = unbound.success(monkeypatch, respond)
    assert_first_repo_stop(json.loads(raw), unbound.opener.urls, status)


@pytest.mark.parametrize("status,invalid_size", [
    ("HTTP_ERROR", 524288), ("REDIRECT", 1), ("RATE_LIMIT", 1), ("INVALID_HEADERS", 1),
    ("BINARY", 0), ("BYTE_LIMIT", 1), ("BYTE_LIMIT", 524287),
])
def test_impossible_transport_bytes_rejected_at_every_stage(unbound, monkeypatch, status, invalid_size):
    def respond(url):
        if status == "INVALID_HEADERS":
            return FakeResponse(url, {}, headers={"Content-Type": "text/plain"})
        if status == "BINARY":
            return FakeResponse(url, b"\x00")
        if status == "BYTE_LIMIT":
            return FakeResponse(url, {}, headers={"Content-Length": "524289"})
        return FakeResponse(url, {}, status={"HTTP_ERROR": 404, "REDIRECT": 302, "RATE_LIMIT": 429}[status])

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    frame, log = receipt["frame"], receipt["observed_access_log"]
    [event] = log
    assert event["endpoint"] == "N01.repo" and event["status"] == status
    assert event["bytes_read"] == int(status == "BINARY")
    event["bytes_read"] = receipt["total_bytes"] = invalid_size
    exchange_result = {k: v for k, v in event.items() if k != "endpoint"}
    with pytest.raises(ValueError):
        c._collect(frame, lambda *args: exchange_result)
    with pytest.raises(ValueError):
        c._replay(frame, log, receipt["stop_reason"], c._timestamp(NOW))
    forbid_replay(monkeypatch)
    assert_tampering_rejected(unbound, receipt)


@pytest.mark.parametrize("status,sizes", [
    ("BINARY", (1, 512)), ("BYTE_LIMIT", (0, 512)), ("TRUNCATED", (0, 1, 512)),
    ("TIMEOUT", (0, 1, 512)), ("TRANSPORT_ERROR", (0, 1, 512)), ("PROJECTION_AMBIGUOUS", (0, 1, 512)),
])
def test_transport_byte_boundaries_at_configured_cap(status, sizes):
    frame = parse_roster(roster_payload() | {"max_bytes_per_endpoint": 512}).public_frame()
    cutoff = c._timestamp(NOW)
    for size in sizes:
        event = {"status": status, "bytes_read": size, "projection": None}
        summary = c._collect(frame, lambda *args: event)
        assert summary["total_bytes"] == size and summary["total_requests"] == 1
        c.verify_access_log_and_summary(frame, summary, cutoff)
        assert c._replay(frame, summary["observed_access_log"], summary["stop_reason"], cutoff) == summary


@OBSERVATION_WINDOWS
@pytest.mark.parametrize("field", ["created_at", "published_at"])
def test_resigned_observation_window(unbound, monkeypatch, field, expires, observed, finished, valid):
    authorize_observation_window(unbound, expires)
    paced_clock(monkeypatch, WINDOW_START)
    raw, _ = unbound.success(monkeypatch)
    receipt = json.loads(raw)
    assert receipt["started_at_utc"] == WINDOW_START
    assert receipt["total_requests"] == 72 and receipt["failed_requests"] == 0
    assert receipt["stop_reason"] == "END_OF_ROSTER"
    assert receipt["nominees"][0]["disposition"] == c._REVIEW
    receipt["finished_at_utc"] = finished
    log = receipt["observed_access_log"]
    # The final nominee can be observed in the finish second, including its two followups.
    projection = log[-3]["projection"] if field == "created_at" else log[-1]["projection"][0]
    monkeypatch.setattr(c, "_utc_clock", lambda: pytest.fail("Replay consulted the current clock"))
    # Round 46 rejects late seals independently of the observations. Then check
    # the same metadata against a separate receipt ending at the signed limit.
    if finished > min(expires, WINDOW_END):
        with pytest.raises(ValueError):
            verify_resigned(unbound, receipt)
        receipt["finished_at_utc"] = min(expires, WINDOW_END)
    verify_resigned(unbound, receipt)
    projection[field] = observed
    if valid:
        if field == "created_at":
            log[-1]["projection"][0]["published_at"] = observed
        verify_resigned(unbound, receipt)
    else:
        with pytest.raises(ValueError):
            verify_resigned(unbound, receipt)


@OBSERVATION_WINDOWS
@pytest.mark.parametrize("field", ["created_at", "published_at"])
def test_in_flight_observation_window(unbound, monkeypatch, field, expires, observed, finished, valid):
    authorize_observation_window(unbound, expires)
    # Model the last possible in-window response for each former late seal.
    finished = min(finished, expires, WINDOW_END)
    is_repo = field == "created_at"
    now = c._timestamp(WINDOW_START)
    monkeypatch.setattr(c, "_utc_clock", lambda: now)

    def respond(url):
        nonlocal now
        if url == (REPO_URLS[0] if is_repo else PAGE_URL + "1"):
            # Metadata may still claim a time later than the final response.
            now = c._timestamp(finished)
            data = repo() | {field: observed} if is_repo else [release() | {field: observed}]
            return FakeResponse(url, data)
        # Stop at the next dispatch so no further pacing interval is needed after the response.
        if url == (REPO_URLS[0] + "/license" if is_repo else REPO_URLS[1]):
            raise TimeoutError
        return good_response(url)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert receipt["started_at_utc"] == WINDOW_START and receipt["finished_at_utc"] == finished
    if is_repo and not valid:
        assert_first_repo_stop(receipt, unbound.opener.urls)
    else:
        assert receipt["stop_reason"] == "TIMEOUT"
    event = receipt["observed_access_log"][0 if is_repo else 2]
    if valid:
        assert event["status"] == "OK"
        projection = event["projection"] if is_repo else event["projection"][0]
        assert projection[field] == observed
    else:
        assert event["status"] == "PROJECTION_AMBIGUOUS" and event["projection"] is None
        assert receipt["nominees"][0]["disposition"] == c._HOLD
        if is_repo:
            assert requests_for(unbound, 0) == [REPO_URLS[0]]


@pytest.mark.parametrize("expiry,late", [
    (EARLY_EXPIRY, "2026-12-23T00:03:11Z"),
    (WINDOW_EXPIRY, "2026-12-23T00:05:01Z"),
])
@pytest.mark.parametrize("endpoint", ["repo", "later_page_draft"])
def test_direct_collection_bounds_late_in_flight_responses(unbound, monkeypatch, expiry, late, endpoint):
    # Exercise arrivals beyond each limit directly, without claiming a valid late seal.
    now = c._timestamp(WINDOW_START)
    monkeypatch.setattr(c, "_utc_clock", lambda: now)

    def respond(url):
        nonlocal now
        if endpoint == "repo" and url == REPO_URLS[0]:
            now = c._timestamp(late)
            return FakeResponse(url, repo() | {"created_at": late})
        if url == PAGE_URL + "1":
            return FakeResponse(url, [release(), release(2) | {"published_at": None}])
        if url == PAGE_URL + "2":
            now = c._timestamp(late)
            return FakeResponse(url, [release(3) | {"draft": True, "published_at": late}])
        return good_response(url)

    transport = c._Transport(unbound.roster, FakeOpener(respond), c._timestamp(expiry))
    summary = c._collect(unbound.roster.public_frame(), transport)
    if endpoint == "repo":
        assert_first_repo_stop(summary, transport.opener.urls)
        return
    first = summary["nominees"][0]
    assert first["endpoint_statuses"]["N01.releases.p1"] == "OK"
    assert first["endpoint_statuses"]["N01.releases.p2"] == "PROJECTION_AMBIGUOUS"
    assert first["disposition"] == c._HOLD and first["release_count_observed"] is None


def forbid_replay(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The independent check must validate the submitted record before replay")

    monkeypatch.setattr(c, "_collect", forbidden)
    monkeypatch.setattr(c, "_replay", forbidden)


def test_collision_quarantine_survives_http_stop_before_reserved_slot(unbound, monkeypatch):
    def respond(url):
        if url == REPO_URLS[0]:
            return FakeResponse(url, repo() | {"full_name": repo_slug(5)})
        assert url == REPO_URLS[1]
        return FakeResponse(url, {}, status=503)

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert unbound.opener.urls == REPO_URLS[:2]
    assert_terminal(receipt, 2, "HTTP_ERROR", "N02.repo")
    assert receipt["quarantined_slots"] == ["N01", "N05"]
    first, fifth = receipt["nominees"][0], receipt["nominees"][4]
    assert first["quarantined"] is fifth["quarantined"] is True
    assert first["disposition"] == c._QUARANTINE
    assert fifth["disposition"] == fifth["identity_status"] == "SKIPPED_AFTER_GLOBAL_STOP"
    assert fifth["endpoint_statuses"] == {}
    # Removing both indications must still fail against independently reconstructed reservations.
    fifth["quarantined"] = False
    receipt["quarantined_slots"] = ["N01"]
    forbid_replay(monkeypatch)
    assert_tampering_rejected(unbound, receipt)


@pytest.fixture
def stopped_receipt(unbound, monkeypatch):
    def respond(url):
        if url == REPO_URLS[0]:
            # N02 is preempted within the prefix. N05 is still unvisited when N03 fails.
            data = repo() | ALIAS_NAME | {"fork": True, "parent": {"id": 5, "full_name": repo_slug(5)}}
            return FakeResponse(url, data)
        if url == REPO_URLS[2]:
            return FakeResponse(url, b"{", headers={"Content-Length": "2"})
        pytest.fail("Unexpected dispatch beyond the two authorized attempts")

    raw, _ = unbound.success(monkeypatch, respond)
    receipt = json.loads(raw)
    assert_terminal(receipt, 3, "TRUNCATED", "N03.repo")
    assert receipt["total_requests"] == receipt["failed_requests"] == 2
    assert [e["endpoint"] for e in receipt["observed_access_log"]] == ["N01.repo", "N03.repo"]
    first, second = receipt["nominees"][:2]
    assert first["disposition"] == second["disposition"] == c._QUARANTINE
    assert second["endpoint_statuses"] == {}
    assert receipt["quarantined_slots"] == ["N01", "N02", "N05"]
    assert receipt["nominees"][4]["quarantined"] is True
    forbid_replay(monkeypatch)
    c.verify_access_log_and_summary(unbound.roster.public_frame(), receipt, c._timestamp(NOW))
    return receipt


def assert_tampering_rejected(run, receipt):
    with pytest.raises(ValueError):
        c.verify_access_log_and_summary(run.roster.public_frame(), receipt, c._timestamp(NOW))
    with pytest.raises(ValueError):
        verify_resigned(run, receipt)


@pytest.mark.parametrize("change", [
    "missing_list", "unsorted", "duplicate", "omitted_slot", "missing_flag", "false_flag", "integer_flag",
])
def test_signed_quarantine_list_and_row_flags_are_mandatory(stopped_receipt, unbound, change):
    slots = stopped_receipt["quarantined_slots"]
    fifth = stopped_receipt["nominees"][4]
    if change == "missing_list":
        del stopped_receipt["quarantined_slots"]
    elif change == "unsorted":
        slots.reverse()
    elif change == "duplicate":
        slots.append("N05")
    elif change == "omitted_slot":
        slots.remove("N05")
    elif change == "missing_flag":
        del fifth["quarantined"]
    elif change == "false_flag":
        fifth["quarantined"] = False
    else:
        fifth["quarantined"] = 1
    assert_tampering_rejected(unbound, stopped_receipt)


@pytest.mark.parametrize("key,value", [
    ("halted", False), ("halted", 1), ("stop_reason", "END_OF_ROSTER"),
    ("stop_cause", "PROJECTION_AMBIGUOUS"), ("trigger_slot", "N02"),
    ("trigger_endpoint", "N03.license"), ("visited_nominee_count", 2),
    ("skipped_nominee_count", 22), ("visited_nominee_count", 3.0),
])
def test_independent_check_rejects_inconsistent_terminal_record(stopped_receipt, unbound, key, value):
    stopped_receipt["terminal_record"][key] = value
    assert_tampering_rejected(unbound, stopped_receipt)


@pytest.mark.parametrize("key,value", [
    ("total_requests", 3), ("total_bytes", 0), ("failed_requests", 1),
    ("stop_reason", "TIMEOUT"), ("pass_status", "DIAGNOSTIC_END_OF_ROSTER_NO_CLEARANCE"),
    ("pass_complete", True), ("pass_clearance_awarded", True), ("pass_clearance_awarded", 0),
    ("zero_clearance_enforced", False), ("usable_capacity_conclusion", True),
])
def test_independent_check_rejects_accounting_or_clearance_changes(stopped_receipt, unbound, key, value):
    stopped_receipt[key] = value
    assert_tampering_rejected(unbound, stopped_receipt)


@pytest.mark.parametrize("change", [
    "missing_terminal", "missing_visit", "removed_quarantine", "suffix_status", "suffix_disposition",
    "suffix_identity", "extra_dispatch", "reordered_prefix", "partial_projection",
])
def test_independent_check_rejects_fabricated_prefix_or_suffix(stopped_receipt, unbound, change):
    rows, log = stopped_receipt["nominees"], stopped_receipt["observed_access_log"]
    if change == "missing_terminal":
        del stopped_receipt["terminal_record"]
    elif change == "missing_visit":
        del rows[1]
    elif change == "removed_quarantine":
        rows[0]["disposition"] = c._HOLD
    elif change == "suffix_status":
        rows[3]["endpoint_statuses"] = {"N04.repo": "OK"}
    elif change == "suffix_disposition":
        rows[4]["disposition"] = c._QUARANTINE
    elif change == "suffix_identity":
        rows[-1]["identity_status"] = "IDENTITY_ESTABLISHED"
    elif change == "extra_dispatch":
        # Reconcile the totals and move the claimed terminal point past the first stop.
        log.append(log[-1] | {"endpoint": "N04.repo"})
        rows[3].update(disposition=c._HOLD, identity_status="IDENTITY_UNESTABLISHED",
                       endpoint_statuses={"N04.repo": "TRUNCATED"})
        stopped_receipt.update(total_requests=3, failed_requests=3,
                               total_bytes=sum(e["bytes_read"] for e in log))
        stopped_receipt["terminal_record"].update(trigger_slot="N04", trigger_endpoint="N04.repo",
                                                  visited_nominee_count=4, skipped_nominee_count=20)
    elif change == "reordered_prefix":
        log.reverse()
    else:
        log[-1]["identity_projection"] = {"created_after_cutoff": True}
    assert_tampering_rejected(unbound, stopped_receipt)


@pytest.mark.parametrize("suffix,cause,endpoint", [
    ("", "PROJECTION_AMBIGUOUS", "N24.repo"),
    ("/license", "TIMEOUT", "N24.license"),
    ("/releases?per_page=20&page=1", "RATE_LIMIT", "N24.releases.p1"),
])
def test_last_slot_failure_cannot_claim_end_of_roster(no_delay, monkeypatch, suffix, cause, endpoint):
    def respond(url):
        if url != REPO_URLS[23] + suffix:
            return good_response(url)
        if cause == "TIMEOUT":
            raise TimeoutError
        return FakeResponse(url, b"{", status=429 if cause == "RATE_LIMIT" else 200)

    summary, _ = collect(respond)
    assert_terminal(summary, 24, cause, endpoint)
    frame, cutoff = parse_roster(roster_payload()).public_frame(), c._timestamp(NOW)
    with pytest.raises(ValueError):
        c._replay(frame, summary["observed_access_log"], "END_OF_ROSTER", cutoff)
    forbid_replay(monkeypatch)
    summary.update(stop_reason="END_OF_ROSTER", pass_complete=True,
                   pass_status="DIAGNOSTIC_END_OF_ROSTER_NO_CLEARANCE")
    summary["terminal_record"].update(halted=False, stop_reason="END_OF_ROSTER",
                                      trigger_slot=None, trigger_endpoint=None, stop_cause=None)
    with pytest.raises(ValueError):
        c.verify_access_log_and_summary(frame, summary, cutoff)


@pytest.mark.parametrize("change", ["missing_flag", "nonpublic", "mismatch", "parent_alias", "late"])
def test_independent_check_rejects_unauthorized_followups(no_delay, monkeypatch, change):
    summary, _ = collect()
    frame = parse_roster(roster_payload()).public_frame()
    row = summary["nominees"][0]
    event = summary["observed_access_log"][0]
    projection = event["projection"]
    reason = None
    if change == "missing_flag":
        del projection["disabled"]
    elif change == "late":
        projection["created_at"] = FUTURE
    else:
        # Use real projected sizes and consistent reservations to isolate the extra dispatches.
        reason = "out-of-order or unauthorized dispatch"
        patch = {
            "nonpublic": {"private": True, "visibility": "private"},
            "mismatch": {"full_name": "other/renamed"},
            "parent_alias": {"fork": True, "parent": {"id": 2, "full_name": repo_slug(2)}},
        }[change]
        control, _ = collect(lambda url: FakeResponse(url, repo() | patch)
                             if url == REPO_URLS[0] else good_response(url))
        event.update(control["observed_access_log"][0])
        summary["total_bytes"] = sum(e["bytes_read"] for e in summary["observed_access_log"])
        summary["failed_requests"] = control["failed_requests"]
        summary["quarantined_slots"] = control["quarantined_slots"]
        for actual, expected in zip(summary["nominees"][:2], control["nominees"][:2]):
            actual.update(quarantined=expected["quarantined"], disposition=expected["disposition"])
        row.update(identity_status=control["nominees"][0]["identity_status"],
                   parent_repo_id_sha256=event["projection"]["parent_repo_id_sha256"])
        row["endpoint_statuses"]["N01.repo"] = event["status"]
    forbid_replay(monkeypatch)
    with pytest.raises(ValueError, match=reason):
        c.verify_access_log_and_summary(frame, summary, c._timestamp(NOW))
