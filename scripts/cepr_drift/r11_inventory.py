"""Read the frozen registries and verify local release bytes without running workloads."""
from collections import Counter
from dataclasses import asdict
from email import policy
from email.parser import BytesParser
from hashlib import sha256
from importlib.metadata import distributions
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import site
import sys
from zipfile import ZipFile

from cepr_drift import release_registry as releases, warehouse_roots as roots
from cepr_drift.family_registry import FrozenFamilyRegistry
from cepr_drift.preflight import strict_sha256
from cepr_drift.seal import assert_not_sealed_manifest


PHASES = ("development", "controlled", "conditional_canary", "reserve")
PIP_DEPS = {"idna": "3.20", "six": "1.16.0", "zipp": "4.1.2",
            "pytz": "2022.1", "typing-extensions": "4.15.0"}
# Complete test dependency lock recorded in the Round 12b manifest.
PACKAGE_LOCK = (
    "absl-py==2.1.0", "exceptiongroup==1.3.1", "immutabledict==4.3.1",
    "iniconfig==2.3.0", "numpy==2.2.6", "ortools==9.14.6206", "packaging==24.2",
    "pandas==2.3.1", "pluggy==1.6.0", "protobuf==6.31.1", "pygments==2.20.0",
    "pytest==9.0.3", "python-dateutil==2.9.0.post0", "pytz==2022.1", "six==1.16.0",
    "tomli==2.4.1", "typing-extensions==4.15.0", "tzdata==2026.1",
)


def _cached(path):
    return {"path": "~/" + str(path.relative_to(Path.home())), "sha256": sha256(path.read_bytes()).hexdigest()}


def _catalog():
    root = releases.WHEELHOUSE
    path = root / "wheelhouse_index.json"
    index = json.loads(path.read_bytes())
    assert_not_sealed_manifest(index, context="release closeout")
    receipt = _cached(path)
    if receipt["sha256"] != "31bc7fe4194e67e1670fcc7970fea677af085babf1cc5a4310c8c0ddf9ec397b":
        raise ValueError("wheelhouse discovery index differs from closeout")
    pairs = index["pairs"] + index["failures"]
    catalog = {item["wheel_filename"]: item for pair in pairs
               for item in (pair["before"], pair["after"], *pair.get("downstream_clients", ())) if item["ok"]}
    if set(catalog) != {p.name for p in (root / "wheels").glob("*.whl")}:
        raise ValueError("wheelhouse contents differ from the discovery index")
    failures = []
    for pair in index["failures"]:
        missing = {side: pair[side] for side in ("before", "after") if not pair[side]["ok"]}
        failures.append(dict(project=pair["upstream_project"], **missing))
    receipt.update(complete_pairs=len(index["pairs"]), failed_pairs=len(failures), failures=failures)
    return catalog, receipt


def _audit_artifact(pin, license_record, catalog, upstream):
    """The offline resolver checks wheel bytes even for rejected and merged candidates."""
    root = releases.WHEELHOUSE
    if pin.repository == "pip":
        item = releases._pip_record(pin.name, pin.version)
        metadata = releases._pip_body(f"https://pypi.org/simple/{pin.name}/")
        wheel = releases._pip_body(item["wheel_url"])
        if not wheel.exists():  # _verified_bytes extracts the ZIP from legacy CacheControl.
            wheel = Path(str(wheel).replace("/http-v2/", "/http/")).with_suffix("")
    else:
        item = catalog[pin.filename]
        metadata = root / "pypi_json" / f"{item['normalized_name']}__{pin.version}.json"
        wheel = root / "wheels" / pin.filename
    audit = releases._audit(root, item, pin.role, upstream)
    if audit.pin != pin or strict_sha256(asdict(audit.license)) != strict_sha256(license_record):
        raise ValueError(f"artifact or license mismatch for {pin.filename}")
    row = {**asdict(pin), "wheel_record": _cached(wheel), "metadata_record": _cached(metadata),
           "licenses": license_record["licenses"], "license_files": license_record["license_files"],
           "wheel_metadata_sha256": license_record["metadata_sha256"], "references": []}
    del row["role"]  # A single wheel can have multiple roles across families.
    if not row["licenses"]:
        with ZipFile(BytesIO(releases._verified_bytes(pin, root))) as archive:
            name, = (n for n in archive.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA"))
            meta = BytesParser(policy=policy.default).parsebytes(archive.read(name))
        row["declared_license_evidence"] = [
            str(x) for x in (meta.get("License"), meta.get("License-Expression"),
                             *(c for c in meta.get_all("Classifier", ()) if c.startswith("License ::"))) if x
        ]
        if not row["declared_license_evidence"]:
            raise ValueError(f"missing license evidence for {pin.filename}")
    return row, audit.sources


def _release_inventory(interpreter):
    registry = FrozenFamilyRegistry.load(releases.LOCK_PATH)
    catalog, index = _catalog()
    artifacts, sources, candidates = {}, {}, []
    for candidate in registry.candidates:
        m = candidate.manifest
        pins = m["source_artifacts"]
        environment = (sys.version, interpreter, [p for p in pins if p["role"] != "client"])
        if interpreter != m["build_image_sha256"] or strict_sha256(environment) != m["environment_lock_sha256"]:
            raise ValueError(f"release interpreter or environment changed for {candidate.family_id}")
        sides = {}
        for raw, lic in zip(pins, m["license_records"], strict=True):
            pin = releases.ArtifactPin(**raw)
            key = pin.sha256
            if key not in artifacts:
                artifacts[key], sources[key] = _audit_artifact(pin, lic, catalog, m["upstream_project"])
            row = artifacts[key]
            if (any(row[k] != v for k, v in raw.items() if k != "role") or
                    lic != dict(filename=pin.filename, licenses=row["licenses"],
                                license_files=row["license_files"], metadata_sha256=row["wheel_metadata_sha256"])):
                raise ValueError(f"inconsistent cross-reference for {pin.filename}")
            row["references"].append({"family_id": candidate.family_id, "role": pin.role})
            if pin.role in ("before", "after"):
                sides[pin.role] = sources[key]
        if len(sides) == 2:
            old, new = sides["before"], sides["after"]
            delta = [(k, old.get(k), new.get(k)) for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)]
            if (strict_sha256(delta) if delta else "") != m["upstream_patch_sha256"]:
                raise ValueError(f"upstream patch mismatch for {candidate.family_id}")
        candidates.append(dict(family_id=candidate.family_id, eligible=candidate.eligible,
                               rejection_reasons=candidate.rejection_reasons, dossier_sha256=candidate.dossier_sha256,
                               upstream_patch_sha256=m["upstream_patch_sha256"],
                               environment_lock_sha256=m["environment_lock_sha256"]))
    rows = sorted(artifacts.values(), key=lambda r: r["filename"])
    splits = {phase: getattr(registry, phase) for phase in PHASES}
    eligible = sum(c.eligible for c in registry.candidates)
    counts = dict(candidates=len(candidates), eligible=eligible, rejected=len(candidates) - eligible,
                  merged=eligible - len(registry.components), components=len(registry.components),
                  references=sum(len(r["references"]) for r in rows), distinct=len(rows),
                  **Counter(r["repository"] for r in rows))
    if (counts != dict(candidates=85, eligible=65, rejected=20, merged=26, components=39,
                       references=205, distinct=192, wheelhouse=187, pip=5)
            or {r["name"]: r["version"] for r in rows if r["repository"] == "pip"} != PIP_DEPS
            or {r["filename"] for r in rows if r["repository"] == "wheelhouse"} != set(catalog)
            or list(map(len, splits.values())) != [8, 12, 3, 16]):
        raise ValueError("release roster, dependencies or inventory size changed")
    return dict(registry_commitment=registry.registry_commitment, discovery_index=index,
                components=registry.components, splits=splits, candidates=candidates, counts=counts, artifacts=rows,
                resolver="cepr_drift.release_registry._verified_bytes. Restore only listed cache records under ~. "
                         "The idna legacy cache record contains the ZIP. Each artifact sha256 covers the ZIP itself.",
                licenses_note="Empty normalized licenses retain the registry rejection and wheel declarations.")


def _warehouse_inventory():
    registry = roots.load_registry()
    records = registry["roots"]
    locked = [roots.get_root(row["family_id"]) for row in records]
    splits = {phase: [r["family_id"] for r in records if r["phase"] == phase] for phase in PHASES}
    layouts = {r[key] for r in records for key in ("observed_layout_commitment", "deployment_layout_commitment")}
    if (len(records) != 25 or len(roots.group_components(locked)) != 25 or registry["mergers"]
            or sorted(locked, key=roots.order_hash) != locked
            or any(roots.order_hash(root) != row["immutable_hash"] for root, row in zip(locked, records))
            or list(map(len, splits.values())) != [8, 12, 3, 2]
            or len({r["canonical_topology_digest"] for r in records}) != 25 or len(layouts) != 50):
        raise ValueError("warehouse lineage, topology, split or layout commitment mismatch")
    return dict(registry, splits=splits, verification="Checked generator sources, grouping, ordering and saved "
                "topology and layout commitments. No layouts or deployment forks constructed.")


def _package_lock():
    """Read distribution metadata in test-environment order, even under -I."""
    paths = [site.getusersitepackages(), *site.getsitepackages()]
    for pin in PACKAGE_LOCK:
        name, version = pin.split("==")
        dist = next(distributions(name=name, path=paths), None)
        if (dist is None or releases.normalize(dist.metadata.get("Name", "")) != name
                or dist.version != version):
            raise ValueError(f"missing or changed package metadata for {pin}")
    return list(PACKAGE_LOCK)


def inventory(manifest):
    """Add the observed verification environment separately from historical run evidence."""
    binary = Path(sys.executable).resolve()
    digest = sha256(binary.read_bytes()).hexdigest()
    manifest["release"] = _release_inventory(digest)
    manifest["warehouse"] = _warehouse_inventory()
    cpu = dict(line.split(":", 1) for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
               if ":" in line)
    cpu = {k.strip(): v.strip() for k, v in cpu.items()}
    manifest["environment"] = dict(
        python=dict(path=str(binary), sha256=digest, implementation=platform.python_implementation(),
                    version=sys.version, release_environment_locks_verified=85),
        package_lock=_package_lock(),
        package_verification="Checked the 18 locked test distributions by name and version in installed metadata, "
                             "searching the user site before system sites. The isolated verifier does not add "
                             "these paths to sys.path, import the test packages or attest their code bytes.",
        observed_hardware=dict(platform=platform.platform(), model=cpu.get("model name"),
                               logical_cpus=os.cpu_count(), cores_per_socket=cpu.get("cpu cores"),
                               allowed_cpus=sorted(os.sched_getaffinity(0))),
        historical_execution="run_r10._single_core pins the calling thread to the highest allowed logical CPU. "
                             "The original CPU identity and hardware are not independently attested. Hardware and "
                             "test package versions here describe this verification environment.",
    )
