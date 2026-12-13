"""Offline release custodian and closed, read-only compatibility workloads.

Only wheel bytes are historical software. The replica deployment, downstream
contracts and authority changes are experimental. An indexed client is a
provenance lead, not evidence that its entire test suite broke or even ran.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses
import gzip
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any
from urllib.parse import urlparse
from zipfile import ZipFile

from .accounting import MeteredChildProcess
from .family_registry import FrozenFamilyRegistry, RegistryCandidate
from .preflight import canonical_json_bytes, strict_sha256
from .seal import assert_ancestry_allowed, assert_not_sealed_manifest


DOMAIN = "release_preflight"
WHEELHOUSE = Path.home() / ".cache/cepr_drift_wheelhouse"
LOCK_PATH = Path(__file__).with_name("data") / "release_registry_v1.json"
CUTOFF = datetime(2026, 12, 1, tzinfo=timezone.utc)
REPRODUCTION = 1
PREFIX = tuple(range(2, 10))
DIAGNOSTICS = {"cal": 10, **{f"q{i}": 11 + i for i in range(6)}}
CONFIRMATION = 17
PRIVATE_BATCHES = ((18, 19), (20, 21), (22, 23), (24, 25, 26))
PAYLOADS = (REPRODUCTION, *PREFIX, *DIAGNOSTICS.values(), CONFIRMATION,
            *(n for batch in PRIVATE_BATCHES for n in batch))
INTERVENTIONS = {
    "origin": "experimental protocol interventions on historical wheel pairs",
    "genuine": "withdraw R", "sham": "withdraw R_sham",
    "reinstated": "withdraw R and issue a covering R_prime",
}
PROVENANCE_SCOPE = "verified_historical_upstream_wheel_divergence_with_experimental_downstream_governance"
CLAUSES = ("majority", "parity", "all", "any", "primary_and_either", "primary_or_both")
TRANSFER = {
    "origin": "experimental rolling upgrade with independently versioned replicas",
    "calibration": "gateway version XOR selector_polarity selects one of two ordered triples",
    "informative": "replica_order assigns lanes to pools; probe_polarities mark lanes switching versions",
    "contract": "use later build iff selected clause holds on deployed operation divergences from prior",
    "allocation": "domain-separated digest of both wheel byte streams sets gateway and replica versions",
    "families": "patch and immutable wheel commitment fix the selector, lanes, rollout and two clauses",
    "null": "invariant deployment on the original pool, uninformative diagnostics",
    "broken_transfer": "unstable replica lease across reads, either deployment possible",
    "confirmation": "independent stability and replica lease check on a fresh operation after scope freeze",
    "downstream": "C stable export, B stable replay, A benign and compatibility batch on new scope",
}
WITHHELD = "stateful replica changes parser or API semantics mid-batch"


def compatibility_law(patch: str, immutable: str) -> dict[str, Any]:
    """No placements, outcomes or selection by family order enter this derivation."""
    digest = bytes.fromhex(strict_sha256(("release-compatibility-v1", patch, immutable)))
    return {
        **TRANSFER,
        "selector_polarity": digest[0] & 1,
        "probe_polarities": [byte & 1 for byte in digest[1:7]],
        "replica_order": sorted(range(6), key=lambda i: digest[7+i]),
        "clauses": [CLAUSES[byte % len(CLAUSES)] for byte in digest[13:15]],
    }


@dataclass(frozen=True)
class ArtifactPin:
    name: str
    version: str
    filename: str
    sha256: str
    upload_utc: str
    metadata_sha256: str
    role: str
    repository: str = "wheelhouse"


@dataclass(frozen=True)
class CommitPin:
    repository: str
    commit: str
    tree_sha256: str


@dataclass(frozen=True)
class LicenseRecord:
    filename: str
    licenses: tuple[str, ...]
    license_files: dict[str, str]
    metadata_sha256: str


@dataclass(frozen=True)
class DependencyEdge:
    client: str
    version: str
    upstream: str
    requirements: tuple[str, ...]
    import_paths: tuple[str, ...]
    evidence: str


@dataclass(frozen=True)
class ReleaseFamilyManifest:
    upstream_project: str
    before_version: str
    after_version: str
    release_utc: str
    release_note_sha256: str
    upstream_patch_sha256: str
    source_artifacts: tuple[ArtifactPin, ...]
    client_commits: tuple[CommitPin, ...]
    license_records: tuple[LicenseRecord, ...]
    environment_lock_sha256: str
    build_image_sha256: str
    dependency_edges: tuple[DependencyEdge, ...]
    ancestry_keys: tuple[str, ...]
    public_contract_sha256: str
    diagnostic_catalog_sha256: str
    confirmation_catalog_sha256: str
    private_tests_commitment: str
    intervention_commitment: str
    transfer_law_commitment: str
    compatibility: dict[str, Any]
    interventions: dict[str, str]
    transfer_law: dict[str, Any]
    withheld_mechanism_commitment: str
    pinned_external_clients_count: int
    client_commits_count: int
    provenance_scope: str = PROVENANCE_SCOPE
    release_note_source: str = "after wheel METADATA description"
    build_image_source: str = "direct zipimport, SHA-256 of CPython executable"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("publication date lacks timezone")
    return stamp.astimezone(timezone.utc)


# Conservative allowlist of the licenses encountered in the cached releases.
# Classifier-only evidence is retained even for old wheels without a LICENSE.
def _licenses(metadata, record, texts: list[str]) -> tuple[str, ...]:
    classifiers = [*metadata.get_all("Classifier", ()), *(record.get("classifiers") or ())]
    declared = " ".join(str(x or "") for x in (
        metadata.get("License-Expression"), metadata.get("License"),
        record.get("license_expression"), record.get("license"),
        *(x for x in classifiers if x.startswith("License ::")),
    )).lower()
    if re.search(r"proprietary|non[- ]commercial|licenseRef-|all rights reserved only", declared, re.I):
        return ()
    known = {
        "MIT": r"\bmit\b", "BSD": r"\bbsd\b", "Apache-2.0": r"apache(?: software license|[- ]2| license,? version 2)",
        "PSF": r"python software foundation|\bpsfl\b|\bpsf-2\.0\b", "ISC": r"\bisc\b",
        "MPL-2.0": r"\b(?:mpl[- ]?|mozilla public license (?:version )?)2(?:\.0)?\b(?!\.\d)",
        "LGPL": r"\blgpl", "GPL": r"\bgpl", "Unlicense": r"\bunlicense\b",
    }
    result = {k for k, pattern in known.items() if re.search(pattern, declared)}
    text = " ".join(" ".join(texts).lower().split())
    if not result:
        if "permission is hereby granted, free of charge" in text and "to deal in the software" in text:
            result.add("MIT")
        if "redistribution and use in source and binary forms" in text and "disclaimer" in text:
            result.add("BSD")
        if "apache license version 2.0" in text:
            result.add("Apache-2.0")
        if "mozilla public license version 2.0" in text:
            result.add("MPL-2.0")
    return tuple(sorted(result))


_GENERIC = {"gmail.com", "googlemail.com", "users.noreply.github.com", "users.sourceforge.net",
            "lists.sourceforge.net", "yahoo.com", "hotmail.com", "outlook.com", "googlegroups.com"}


def _ancestry(name, record, metadata, dependencies):
    # Put both endpoints into the same namespace as the dependency itself.
    keys = {f"dependency_edge_pkg:{n}" for n in (name, *dependencies)}
    urls = [*(record.get("project_urls") or {}).values(), record.get("home_page"), metadata.get("Home-page")]
    urls.extend(v.partition(",")[2].strip() for v in metadata.get_all("Project-URL", ()))
    for url in urls:
        parsed = urlparse((url or "").lower())
        parts = parsed.path.strip("/").split("/")
        if parsed.hostname in {"github.com", "gitlab.com", "bitbucket.org", "codeberg.org", "gitlab.org",
                                "foss.heptapod.net"}:
            if len(parts) >= 2 and parts[0] not in ("sponsors", "orgs", "topics", "features"):
                keys.add("repo_org:" + parts[0])
                keys.add("fork_or_clone:" + "/".join(parts[:2]).removesuffix(".git"))
        elif parsed.hostname == "sourceforge.net" and len(parts) >= 2 and parts[0] in {"p", "projects"}:
            keys.add("repo_org:sourceforge/" + parts[1])
        elif parsed.hostname and parsed.hostname.endswith((".sourceforge.io", ".sourceforge.net")):
            keys.add("repo_org:sourceforge/" + parsed.hostname.split(".")[0])
        elif parsed.hostname and parsed.hostname.endswith(".github.io"):
            keys.add("repo_org:" + parsed.hostname.split(".")[0])
    for role in ("author", "maintainer"):
        names = [record.get(role), metadata.get(role)]
        for display, address in getaddresses([record.get(role + "_email") or "", metadata.get(role + "-email") or ""]):
            names.append(display)
            if "@" in address:
                address = address.casefold()
                domain = address.rsplit("@", 1)[1]
                keys.add("maintainer_key:" + address)
                if domain and domain not in _GENERIC:
                    keys.add("maintainer_key:@" + domain)
        for value in names:
            for person in re.split(r",| and ", (value or "").casefold()):
                person = " ".join(person.split())
                if person not in {"", "unknown", "see authors", "individual contributors"}:
                    keys.add("maintainer_key:" + person)
    return keys


def _pip_body(url: str) -> Path:
    key = hashlib.sha224(url.encode()).hexdigest()
    return (Path.home() / ".cache/pip/http-v2").joinpath(*key[:5], key + ".body")


def _pip_record(name: str, version: str):
    """Use the cached PyPI Simple JSON and its exact content-addressed wheel."""
    raw = _pip_body(f"https://pypi.org/simple/{name}/").read_bytes()
    data = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    item = next(x for x in data["files"] if x["filename"].startswith(f"{name.replace('-', '_')}-{version}-")
                and x["filename"].endswith("none-any.whl"))
    return {
        "name": name, "version": version, "wheel_filename": item["filename"],
        "wheel_sha256": item["hashes"]["sha256"], "upload_time_iso_8601": item["upload-time"],
        "wheel_url": item["url"],
    }


def _verified_bytes(pin: ArtifactPin, root: Path) -> bytes:
    if Path(pin.filename).name != pin.filename:
        raise ValueError("invalid filename")
    if pin.repository == "pip":
        path = _pip_body(_pip_record(pin.name, pin.version)["wheel_url"])
    else:
        path = root / "wheels" / pin.filename
    if pin.repository == "pip" and not path.exists():
        # Legacy CacheControl embeds the ZIP as the first msgpack binary field.
        path = Path(str(path).replace("/http-v2/", "/http/")).with_suffix("")
        data = path.read_bytes()
        start = data.index(b"PK\x03\x04")
        size = int.from_bytes(data[start-4:start], "big")
        data = data[start:start+size]
    else:
        data = path.read_bytes()
    if _sha(data) != pin.sha256:
        raise ValueError(f"wheel SHA-256 mismatch for {pin.filename}")
    return data


@dataclass
class _Audit:
    pin: ArtifactPin
    license: LicenseRecord
    keys: set[str]
    sources: dict[str, str]
    requirements: tuple[str, ...]
    imports: tuple[str, ...]
    description: str


def _audit(root, item, role, upstream):
    repository = "wheelhouse" if "meta_sha256" in item else "pip"
    name = normalize(item["name"])
    if repository == "wheelhouse":
        path = root / "pypi_json" / f"{item['normalized_name']}__{item['version']}.json"
        if path.parent != root / "pypi_json":
            raise ValueError("invalid metadata filename")
        raw = path.read_bytes()
        if _sha(raw) != item["meta_sha256"]:
            raise ValueError(f"PyPI JSON SHA-256 mismatch for {name}")
        record = json.loads(raw)
        assert_not_sealed_manifest(record, context=name)
        if any(item.get(k) != v for k, v in record.items()):
            raise ValueError(f"index mismatch for {name}")
    else:
        record = item
        raw = canonical_json_bytes(record)
    pin = ArtifactPin(name, record["version"], record["wheel_filename"], record["wheel_sha256"],
                      record["upload_time_iso_8601"], _sha(raw), role, repository)
    with ZipFile(io.BytesIO(_verified_bytes(pin, root))) as archive:
        names = archive.namelist()
        meta_file, = (n for n in names if n.count("/") == 1 and n.endswith(".dist-info/METADATA"))
        data = archive.read(meta_file)
        metadata = BytesParser(policy=policy.default).parsebytes(data)
        if normalize(metadata["Name"]) != name or metadata["Version"] != pin.version:
            raise ValueError(f"wheel identity mismatch for {name}")
        notices = {n: archive.read(n) for n in names
                   if re.match(r"(licen[sc]e|copying|notice)", Path(n).name, re.I) and not n.endswith("/")}
        licenses = _licenses(metadata, record, [b.decode(errors="replace") for b in notices.values()])
        license_record = LicenseRecord(pin.filename, licenses, {n: _sha(b) for n, b in notices.items()}, _sha(data))
        requirements = tuple(sorted({str(r) for r in (
            *metadata.get_all("Requires-Dist", ()), *(record.get("requires_dist") or ()),
        )}))
        deps = {normalize(re.match(r"[\w.-]+", v.strip())[0]) for v in requirements
                if not re.search(r"\bextra\s*==", v, re.I)}
        keys = _ancestry(name, record, metadata, deps)
        sources, imports = {}, []
        package = {"attrs": "attrs?", "python-dateutil": "dateutil", "ruamel-yaml": r"ruamel\.yaml"}.get(
            upstream, upstream.replace("-", "_")
        )
        pattern = re.compile(r"(?m)^\s*(?:from|import) " + package + r"\b")
        for filename in sorted(names):
            if filename.endswith(".py"):
                source = archive.read(filename)
                sources[filename] = _sha(source)
                # A distribution-wide classifier can concern other files.
                module = _MODULES.get(name, name.replace("-", "_")).replace(".", "/")
                if filename in {module + ".py", module + "/__init__.py"} and (
                    b"this module has been placed in the public domain" in source[:1024].lower()
                ):
                    license_record = LicenseRecord(pin.filename, (), license_record.license_files, _sha(data))
                if role == "client" and pattern.search(source.decode(errors="replace")):
                    imports.append(filename)
    return _Audit(pin, license_record, keys, sources, requirements, tuple(imports),
                  _sha(metadata.get_payload(decode=True) or b""))


def _edge(client: _Audit, project: str) -> DependencyEdge:
    reqs = tuple(r for r in client.requirements if normalize(re.match(r"[\w.-]+", r)[0]) == project)
    evidence = "source import" if client.imports else "declared dependency" if reqs else "index association only"
    return DependencyEdge(client.pin.name, client.pin.version, project, reqs, client.imports, evidence)


# These functions are shipped as trusted source to a -I -S child. No source,
# expression, path or raw input supplied by a policy is ever evaluated.
_MODULES = {
    "packaging": "packaging.version", "python-dateutil": "dateutil", "python-slugify": "slugify",
    "boltons": "boltons.iterutils", "pygments": "pygments.lexers", "docutils": "docutils.nodes",
    "defusedxml": "defusedxml.ElementTree", "dnspython": "dns.name", "ruamel-yaml": "ruamel.yaml",
    "pyjwt": "jwt", "python-ulid": "ulid", "python-box": "box", "python-dotenv": "dotenv",
    "semantic-version": "semantic_version", "charset-normalizer": "charset_normalizer",
    "parso": "parso.utils", "pyflakes": "pyflakes.api",
}


def _case(project, m, n, change):
    """The sensitive API and an independent compatible use of the same package."""
    import io
    import math
    import sys

    # Separate public reproduction, prefix, single-call diagnostics, invariant
    # confirmation and held-out batch use. Vary structures as well as values.
    shape = (n - 1) % 3
    match project:
        case "pyparsing":
            word = m.Word(m.nums)
            return word.parse_string(str(n)).as_list() if change else word.parseString(str(n)).asList()
        case "tomli":
            text = f"value={n}"
            return m.load(io.StringIO(text)) if change else m.loads(text)
        case "packaging":
            return str(m.parse(f"{n}.broken" if change else f"{n}.1"))
        case "attrs":
            cls = m.make_class("M", ["x", "y"])
            return cls(math.nan, n) == cls(math.nan, n) if change else cls(n, n) == cls(n, n)
        case "marshmallow":
            return m.fields.Int(missing=n).deserialize(m.missing) if change else m.fields.Int().deserialize(str(n))
        case "httpx":
            return m.Request("POST", "https://example.invalid", json={"n": n}).content if change else m.Headers({"n": str(n)})["n"]
        case "click":
            return m.Choice([n] if change else [str(n)]).convert(str(n), None, None)
        case "urllib3":
            return m.util.Retry(total=n, method_whitelist=["GET"]).total if change else m.util.Retry(total=n).total
        case "more-itertools":
            return list(m.batched(range(n), 2) if change else m.chunked(range(n), 2))
        case "importlib-metadata":
            point = m.EntryPoint(str(n), "app:run", "cmd")
            return list(dict([point])) if change else point.name
        case "semver":
            partial = (str(n), f"{n}.1", f"{n}.2")[shape]
            return str(m.VersionInfo.parse(partial, optional_minor_and_patch=True) if change
                       else m.VersionInfo.parse(f"{n}.0.0"))
        case "markdown":
            return m.markdown(f"abc ** * x ** {n}" if change else f"**{n}**")
        case "sqlparse":
            query = (f"select {n}", f"select a, {n} from t", f"select sum(a) from t where b = {n}")[shape]
            return m.format(query + (" qualify true" if change else ""), keyword_case="upper")
        case "croniter":
            return m.croniter.is_valid(f"{n} 0 * * *" + (" 0 2030" if change else ""))
        case "tenacity":
            fn = m.retry(lambda x: x)
            value = (n, [n], {"key": n})[shape]
            return (fn(value), fn.statistics["attempt_number"]) if change else fn(value)
        case "networkx":
            graph = (m.path_graph, m.cycle_graph, m.star_graph)[shape](n)
            return m.node_link_data(graph, edges="links")["links"] if change else graph.number_of_edges()
        case "tabulate":
            rows = ([[n]], [[n, n+1]], [[n], [-n]])[shape]
            return m.tabulate(rows, intfmt="04d") if change else m.tabulate(rows)
        case "cachetools":
            cache = m.TLRUCache(n, lambda k, v, t: t + 1) if change else m.LRUCache(n)
            return cache.setdefault((n, (n, n), str(n))[shape], n)
        case "babel":
            return m.core.parse_locale(f"en_US@v{n}" if change else f"en_US_{1000+n}")
        case "python-dateutil":
            if change:
                return m.easter.easter(1980+n).isoformat()
            from dateutil.parser import parse
            return parse(f"{1980+n}-03-01").isoformat()
        case "jmespath":
            if change:
                rows = [{"a": float(j % 2), "b": bool(j % 2), "id": n+j} for j in range(n, n+shape+1)]
                return m.search("[?a == b].id", rows)
            return m.search("rows[0].id", {"rows": [{"id": n}]})
        case "tomlkit":
            value = m.loads(f"x = {n}" + ("", " # value", "\ny = true")[shape])["x"]
            return (value / 2 if change else value).as_string()
        case "boltons":
            return m.pairwise([n, n+1], end=0) if change else m.pairwise([n, n+1])
        case "humanize":
            return m.metric(n*1000, unit="m") if change else m.intcomma(n*1000)
        case "natsort":
            return (m.natsorted([f"x{n}", "x"+"0"*(shape+1)+str(n)], alg=m.ns.PRESORT) if change
                    else m.natsorted([f"x{n+1}", f"x{n}"]))
        case "chardet":
            text = ("payload", "a,b,c\n", "<tag/>")[shape]*6 + str(n)
            return m.detect(text.encode("utf-16-le" if change else "ascii"))["encoding"]
        case "voluptuous":
            return m.Any(m.In([n, ("a", "b", "c")[shape]]), int)(n+1 if change else n)
        case "pygments":
            if change:
                return list(m.get_lexer_by_name("graphql").get_tokens(f"{{field{n}}}"))[1][1]
            return list(m.get_lexer_by_name("python").get_tokens(str(n)))[0][1]
        case "docutils":
            node = m.paragraph("", str(n))
            return m.section("", node, m.paragraph("", str(n+1)))[0].previous_sibling() is None if change else node.astext()
        case "parse":
            return m.parse("{:%Y-%m-%d}", f"2024-01-{n:02d}")[0].day if change else m.parse("{:d}", str(n))[0]
        case "defusedxml":
            if change:
                try:
                    m.fromstring((f"<x>{n}", f"<x>{n}</y>", f"<x>{n}&bad;</x>")[shape])
                except Exception as exc:
                    return isinstance(exc, sys.modules["xml.etree.ElementTree"].ParseError)
            return m.fromstring(f"<x>{n}</x>").text
        case "platformdirs":
            return m.site_cache_dir(f"probe{n}") if change else m.site_data_dir(f"probe{n}")
        case "pluggy":
            manager = m.PluginManager("pkg")
            manager.set_blocked(str(n))
            if change:
                manager.unblock(str(n))
            return manager.is_blocked(str(n))
        case "iniconfig":
            options = {"encoding": "utf8"} if change else {}
            return m.IniConfig("a", f"[s]\na={n}", **options)["s"]["a"]
        case "dnspython":
            obj = m.from_text(("x", "a.x", "a.b.x")[shape] + f"{n}.example.")
            return (obj.successor(m.from_text("example.")) if change else obj).to_text()
        case "mistune":
            text = (f"text {n}", f"**{n}**", f"- item {n}")[shape]
            return m.markdown(text, renderer="ast") if change else m.markdown(f"# Title {n}")
        case "xlrd":
            header = (bytes.fromhex("d0cf11e0a1b11ae1"), b"csv,table,", b"spreadsheet:")[shape]
            return m.inspect_format(content=header+str(n).encode()) if change else m.xldate_as_tuple(n+62, 0)
        case "jsonpointer":
            prefix = ("x", "escaped~1name", "items/0")[shape]
            return (repr(type("RecordPath", (m.JsonPointer,), {})(f"/{prefix}/{n}")) if change
                    else m.resolve_pointer({"x": n}, "/x"))
        case "structlog":
            return (m.processors.MaybeTimeStamper()(None, "info", {"timestamp": n}) if change
                    else m.processors.JSONRenderer()(None, "info", {"event": n}))
        case "hyperlink":
            query = ("a=x+", "a=&b=x+", "a=x%20y+")[shape]
            return (m.DecodedURL.from_text(f"https://example.org/?{query}{n}").query if change
                    else m.URL.from_text(f"https://example.org/a/{n}").path)
        case "email-validator":
            record = m.validate_email(f"x{n}@example.org", check_deliverability=False)
            return record.normalized if change else record.email
        case "pyjwt":
            data = f"item-{n}".encode()
            return m.utils.force_unicode(data) if change else m.utils.base64url_encode(data)
        case "pathspec":
            patterns = ["*.log", "!keep.log"]
            spec = (m.GitIgnoreSpec.from_lines(patterns) if change
                    else m.PathSpec.from_lines("gitwildmatch", patterns))
            return spec.match_file(f"logs/{n}.log")
        case "isodate":
            return (m.parse_duration(f"P{n}D", as_timedelta_if_possible=False).days if change
                    else m.parse_date(f"2024-02-{n:02d}").day)
        case "python-ulid":
            data = n.to_bytes(16, "big")
            return str(m.ULID.parse(data) if change else m.ULID.from_bytes(data))
        case "netaddr":
            address = m.IPAddress(f"10.0.0.{n}")
            return address.is_private() if change else int(address)
        case "semantic-version":
            version = m.Version(f"{n}.0.0+2")
            if change:
                # Compare sorting keys for releases differing only in build metadata.
                return version.precedence_key < m.Version(f"{n}.0.0+10").precedence_key
            return str(version.next_minor())
        case "json5":
            data = f"{{value:{n},}}".encode()
            return m.loads(data, "utf-8") if change else m.loads(data, encoding="utf-8")
        case "xmltodict":
            return (m.parse(f"<doc><!--{n}--></doc>", process_comments=True)["doc"]["#comment"] if change
                    else m.parse(f"<doc>{n}</doc>")["doc"])
        case "sortedcontainers":
            items = m.SortedDict({n: "b"})
            return list(items | {n-1: "a"}) if change else items.peekitem()
        case "bidict":
            pairs = {f"item{n}": n}
            return (m.FrozenOrderedBidict if change else m.bidict)(pairs).inverse[n]
        case "python-box":
            key = f"item{n}"
            box = m.Box({"row": {key: n}}, box_dots=True)
            return f"row.{key}" in box if change else box.row[key]
        case "markdown2":
            kind = ("NOTE", "TIP", "WARNING")[shape]
            return (m.markdown(f"> [!{kind}]\n> Item {n}", extras=["alerts"]) if change
                    else m.markdown(f"**{n}**"))
        case "lark":
            # An omitted optional term can produce a placeholder child.
            parser = m.Lark('start: NUM ["+" NUM]\nNUM: /[0-9]+/')
            return len(parser.parse(str(n) if change else f"{n}+1").children)
        case "sqlglot":
            return m.transpile(f"SELECT {n} AS id", write="athena" if change else "sqlite")
        case "gast":
            tree = m.parse(f"x = {n}")
            return m.unparse(tree) if change else tree.body[0].value.value
        case "parso":
            source = b"# coding: latin-1\r# caf\xe9\r" if change else b"# plain\n"
            return m.python_bytes_to_unicode(source + str(n).encode())
        case "pycodestyle":
            line = f"assert d.has_key({n})\n" if change else f"assert {n} in d\n"
            return m.Checker(lines=[line], quiet=True).check_all()
        case "pyflakes":
            from pyflakes.reporter import Reporter
            source = f"def f():\n    item{n}: int\n" if change else f"item = {n}\n"
            return m.check(source, "probe.py", Reporter(io.StringIO(), io.StringIO()))
        case "python-dotenv":
            # A comment-only stream leaves the child environment untouched.
            return (m.load_dotenv(stream=io.StringIO(f"# config {n}\n")) if change
                    else m.dotenv_values(stream=io.StringIO(f"N={n}\n"))["N"])
        case "schedule":
            return m.next_run(tag=f"group{n}") if change else m.every(n).minutes.interval
        case "backoff":
            return (next(m.expo(factor=n)) if change
                    else m.on_predicate(m.constant)(lambda x: x)(n))
        case "pypdf":
            writer = m.PdfWriter()
            if change:
                writer.pdf_header = f"%PDF-1.{n % 8}".encode()
                return writer.pdf_header
            page = writer.add_blank_page(width=n, height=n+1)
            return int(page.mediabox.width)
        case "distro":
            root = f"/image{n}"
            dist = m.LinuxDistribution(root_dir=root, os_release_file=f"{root}/etc/os-release")
            return dist.include_uname if change else dist.etc_dir
        case "colorama":
            buffer = io.StringIO()
            stream = m.AnsiToWin32(buffer, convert=False, strip=True)
            stream.write(f"{m.Fore.RED}{n}{m.Style.RESET_ALL}")
            if change:
                stream.flush()
            return buffer.getvalue()
        case "idna":
            return m.encode(f"STRA\u1e9eE{n}.example" if change else f"shop{n}.example", uts46=True)
        case "charset-normalizer":
            data = f"sample {n}".encode()
            return m.is_binary(data) if change else str(m.from_bytes(data).best())
        case "chevron":
            return (m.render("{{items.0}}", {"items": [n]}) if change
                    else m.render("{{name}}", {"name": n}))
        case "fqdn":
            return m.FQDN(f"node.{n}" if change else f"node{n}.example").is_valid
        case "toml":
            return m.loads(f"x = [{{ nested = {{ y = {n} }}, z = 0 }}]" if change else f"x = {n}")["x"]
        case _:
            raise LookupError("no verified workload")


def _worker():
    import importlib
    import json
    import os
    import sys
    import warnings

    warnings.simplefilter("ignore")
    project, module, values = json.load(sys.stdin)
    # Isolated mode ignores PYTHONPATH. Admit just the verified archives.
    paths = os.environ["PYTHONPATH"].split(os.pathsep)
    sys.path[:0] = paths

    def read_only(event, args):
        if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            raise PermissionError("read-only operation")
        if event in {"os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.system",
                     "socket.connect", "socket.getaddrinfo", "subprocess.Popen"}:
            raise PermissionError("offline operation")

    sys.addaudithook(read_only)
    try:
        m = importlib.import_module(module)
        if not m.__file__.startswith(paths[0] + "/"):
            raise ImportError("wrong module origin")
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__ + ":" + str(getattr(exc, "name", ""))}))
        return

    def run(n, change):
        try:
            result = _case(project, m, n, change)
            return ["return", type(result).__name__, repr(result)]
        except (ImportError, PermissionError):
            raise
        except Exception as exc:
            return ["raise", type(exc).__name__]

    try:
        cases = {str(n): [run(n, True), run(n, False)] for n in values}
        print(json.dumps({"cases": cases}))
    except (ImportError, PermissionError) as exc:
        print(json.dumps({"error": type(exc).__name__ + ":" + str(getattr(exc, "name", ""))}))


_WORKER = inspect.getsource(_case) + "\n" + inspect.getsource(_worker) + "\n_worker()"
WORKLOAD_HASH = strict_sha256((_WORKER, _MODULES, REPRODUCTION, PREFIX, DIAGNOSTICS, CONFIRMATION,
                              PRIVATE_BATCHES, INTERVENTIONS, TRANSFER, WITHHELD))


def replica_allocation(wheels: tuple[ArtifactPin, ArtifactPin]) -> tuple[int, ...]:
    """Private experimental placement. No extra diagnostics or verification outcomes."""
    digest = hashlib.sha256(b"release_preflight/rolling-upgrade/v1")
    for pin in wheels:
        digest.update(_verified_bytes(pin, WHEELHOUSE))
    return tuple((digest.digest()[0] >> i) & 1 for i in range(7))


def _validate_payloads(payloads):
    if not payloads or any(type(n) is not int or n not in PAYLOADS for n in payloads):
        raise ValueError("unknown sanitized payload")


def run_wheel(pin: ArtifactPin, dependencies: tuple[ArtifactPin, ...], payloads: tuple[int, ...],
              root: Path = WHEELHOUSE) -> tuple[dict, float]:
    """Run fixed probes in one cold interpreter. Return measured child CPU separately."""
    _validate_payloads(payloads)
    archives = [_verified_bytes(p, root) for p in (pin, *dependencies)]
    module = _MODULES.get(pin.name, pin.name.replace("-", "_"))
    request = canonical_json_bytes((pin.name, module, payloads))
    with TemporaryDirectory() as directory:
        # Only the verified ZIP payloads are mounted, including legacy pip
        # cache entries with headers/trailers. No installation or build.
        paths = []
        for wheel, data in zip((pin, *dependencies), archives):
            path = Path(directory) / wheel.filename
            path.write_bytes(data)
            path.chmod(0o400)
            paths.append(path)
        with MeteredChildProcess(
            [sys.executable, "-B", "-I", "-S", "-c", _WORKER], cwd=directory,
            env={"PYTHONPATH": os.pathsep.join(map(str, paths)), "HOME": "/nonexistent",
                 "LC_ALL": "C.UTF-8", "TZ": "UTC"}, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ) as child:
            try:
                raw, _ = child.communicate(request, timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate()
                return {"error": "timeout"}, child.cpu_sec
            if child.returncode:
                return {"error": "worker failure"}, child.cpu_sec
            return json.loads(raw), child.cpu_sec


# Only immutable API outputs live here. No deployments, purchases, decisions
# or verdicts are cached. The prefix populates this in the parent before fork.
_WHEEL_BATCHES = {}


def run_wheel_batch(pin: ArtifactPin, dependencies: tuple[ArtifactPin, ...],
                    payloads: tuple[int, ...] = PAYLOADS) -> tuple[dict, float]:
    """Serve detached case records, charging wait4 CPU only to the cold caller."""
    _validate_payloads(payloads)
    if payloads == (REPRODUCTION,):
        # Public eligibility and reproducibility checks must exercise only
        # this case, and each check needs its own fresh interpreter.
        return run_wheel(pin, dependencies, payloads)
    key = pin.sha256, tuple(d.sha256 for d in dependencies), WORKLOAD_HASH
    cases = _WHEEL_BATCHES.get(key)
    cpu = 0.
    if cases is None:
        reply, cpu = run_wheel(pin, dependencies, PAYLOADS)
        if "cases" not in reply:
            return reply, cpu
        # The worker emits a pair of flat string arrays for each payload.
        # Freeze the entire batch before publishing any of it.
        cases = MappingProxyType({
            n: tuple(tuple(operation) for operation in reply["cases"][str(n)]) for n in PAYLOADS
        })
        _WHEEL_BATCHES[key] = cases
    return {"cases": {str(n): [list(op) for op in cases[n]] for n in payloads}}, cpu


def _verify_cases(wheels, dependencies, root, reasons):
    # Eligibility never depends on bank coverage, diagnostic partitions or
    # private downstream cases. Use only the separate public reproduction.
    results = []
    for pin in wheels:
        first, _ = run_wheel(pin, dependencies, (REPRODUCTION,), root)
        if "error" in first:
            reasons.append(f"{pin.role} isolated execution: {first['error']}")
        elif first != run_wheel(pin, dependencies, (REPRODUCTION,), root)[0]:
            reasons.append(f"{pin.role} unreproducible probe")
        results.append(first)
    evidence = {"workload_sha256": WORKLOAD_HASH, "reproduction_payload": REPRODUCTION,
                "execution_sha256": [strict_sha256(r) for r in results]}
    if len(results) != 2 or any("error" in r for r in results):
        return evidence
    before, after = (r["cases"] for r in results)
    evidence["reproduction"] = [row[str(REPRODUCTION)] for row in (before, after)]
    (left, check), (right, other) = evidence["reproduction"]
    if left == right or left[0] == right[0] == "raise":
        reasons.append("no reproducible compatibility divergence")
    if check != other or check[0] != "return":
        reasons.append("compatible invariant not established")
    return evidence


# Same supporting wheels in both interpreters. No ambient site packages.
_DEPENDENCIES = {
    "packaging": (("pyparsing", "3.1.4"),),
    "marshmallow": (("packaging", "22.0"), ("typing-extensions", "4.15.0")),
    "croniter": (("python-dateutil", "2.9.0.post0"), ("six", "1.16.0"), ("pytz", "2022.1")),
    "python-dateutil": (("six", "1.16.0"),),
    "importlib-metadata": (("zipp", "4.1.2"),),
    "babel": (("pytz", "2022.1"),),
    "email-validator": (("dnspython", "2.7.0"), ("idna", "3.20")),
    "hyperlink": (("idna", "3.20"),),
    "inflect": (("more-itertools", "10.5.0"),),
    "bleach": (("packaging", "22.0"), ("six", "1.16.0")),
    "isodate": (("six", "1.16.0"),),
    "munch": (("six", "1.16.0"),),
    "pypdf": (("typing-extensions", "4.15.0"),),
}


def _candidate(pair, catalog, root, interpreter):
    project = normalize(pair["upstream_project"])
    assert_ancestry_allowed((project,), context="wheelhouse")
    reasons = []
    upstream, clients, deps = [], [], []
    for role in ("before", "after"):
        item = pair[role]
        if not item["ok"]:
            reasons.append(f"{role}: {item['error']}")
            continue
        audit = _audit(root, item, role, project)
        if audit.pin.name != project or audit.pin.version != pair.get(role + "_version", item["ver"]):
            raise ValueError("wheel pair identity mismatch")
        upstream.append(audit)
    for item in pair.get("downstream_clients", ()):
        clients.append(_audit(root, item, "client", project))
    for item in pair.get("downstream_failures", ()):
        reasons.append(f"missing client: {item['pkg']} {item['ver']}")
    for name, version in _DEPENDENCIES.get(project, ()):
        item = catalog.get((name, version)) or _pip_record(name, version)
        deps.append(_audit(root, item, "dependency", project))
    keys = {f"upstream_project:{project}"}
    # Check active requirements against the actual isolated runtime, including
    # lazy imports. Grouping above also retains conditional non-extra ancestry.
    from packaging.requirements import Requirement

    versions = {a.pin.name: a.pin.version for a in deps}
    missing = set()
    for a in (*upstream, *deps):
        for raw in a.requirements:
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate():
                continue
            name = normalize(req.name)
            if name not in versions or not req.specifier.contains(versions[name]):
                missing.add(name)
    if missing:
        reasons.append("unavailable required dependencies: " + ", ".join(sorted(missing)))
    audits = [*upstream, *clients, *deps]
    for a in audits:
        keys.update(a.keys)
        if a.pin.role == "client":
            keys.add(f"client_lineage:{a.pin.name}")
        if not a.license.licenses:
            reasons.append(f"no OSI license established for exercised code: {a.pin.filename}")
        if _timestamp(a.pin.upload_utc) >= CUTOFF:
            reasons.append(f"published outside cutoff: {a.pin.filename}")

    after = next((a for a in upstream if a.pin.role == "after"), None)
    release = after.pin.upload_utc if after else "unavailable"
    patch = ""
    if len(upstream) == 2:
        before, after = upstream
        if _timestamp(before.pin.upload_utc) >= _timestamp(release):
            reasons.append("nonchronological publication")
        old, new = before.sources, after.sources
        delta = [(name, old.get(name), new.get(name)) for name in sorted(old.keys() | new.keys())
                 if old.get(name) != new.get(name)]
        if not delta:
            reasons.append("no changed Python source")
        else:
            patch = strict_sha256(delta)
            keys.add("common_patch:" + patch)
    dependencies = tuple(a.pin for a in deps)
    evidence = _verify_cases([a.pin for a in upstream], dependencies, root, reasons)
    pins = tuple(a.pin for a in audits)
    immutable = strict_sha256([(p.filename, p.sha256) for p in pins])
    transfer = compatibility_law(patch, immutable)
    workload = (project, immutable, WORKLOAD_HASH)
    manifest = ReleaseFamilyManifest(
        project, pair["before"]["ver"], pair["after"]["ver"], release,
        after.description if after else "", patch, pins, (), tuple(a.license for a in audits),
        strict_sha256((sys.version, interpreter, [asdict(p) for p in pins if p.role != "client"])),
        interpreter, tuple(_edge(client, project) for client in clients), tuple(sorted(keys)),
        strict_sha256((workload, PREFIX, transfer)),
        strict_sha256((workload, DIAGNOSTICS)), strict_sha256((workload, CONFIRMATION)),
        strict_sha256((workload, PRIVATE_BATCHES, transfer)), strict_sha256(INTERVENTIONS), strict_sha256(transfer),
        evidence, INTERVENTIONS, transfer, strict_sha256((workload, WITHHELD)),
        pinned_external_clients_count=len(clients), client_commits_count=0,
    )
    dossier = asdict(manifest)
    return RegistryCandidate(f"release-{project}", DOMAIN, release, immutable, manifest.ancestry_keys,
                             not reasons, tuple(reasons), strict_sha256(dossier), dossier)


def discover_releases(root: Path = WHEELHOUSE) -> FrozenFamilyRegistry:
    index = json.loads((root / "wheelhouse_index.json").read_bytes())
    assert_not_sealed_manifest(index, context="release discovery")
    pairs = index["pairs"] + index["failures"]
    if (len(index["pairs"]), len(index["failures"])) != (index["complete_pair_count"], index["failed_pair_count"]):
        raise ValueError("incomplete discovery ledger")
    catalog = {(normalize(item["name"]), item["version"]): item for pair in pairs
               for item in [pair["before"], pair["after"], *pair.get("downstream_clients", [])] if item["ok"]}
    if {w.name for w in (root / "wheels").glob("*.whl")} != {v["wheel_filename"] for v in catalog.values()}:
        raise ValueError("wheelhouse contents differ from index")
    interpreter = _sha(Path(sys.executable).read_bytes())
    return FrozenFamilyRegistry.freeze(_candidate(p, catalog, root, interpreter) for p in pairs)
