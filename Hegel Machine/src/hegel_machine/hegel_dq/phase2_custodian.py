"""Offline Phase 2 registration and one-shot custodian capability.

Keep both the registration directory and HEGEL_DQ_REGISTRY_ROOT on persistent,
append-only storage shared by all runners. The latter defaults to the custodian's
~/.local/state/hegel_dq/phase2_registry, independent of the receipt directory.
The custodian supplies HEGEL_DQ_REGISTRATION_KEY (32 random bytes in
hex) out of band. HMAC authenticates the complete manifest within that trust
boundary. It does not supply an independent public timestamp or attest that an
exposure declaration is true. No data are touched at import.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import re
import shlex
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import distributions
from pathlib import Path
from urllib.parse import urlsplit

from .v2_external_seal import CAMBRIDGE_SHA256, _CAMBRIDGE_DIR

FROZEN_BASE_COMMIT = "d80b649794519cb8dc6e4562454c0fd2280557ce"
V2_REPORT_SHA256 = "80475b5fdc61444f982d6b4b81578a4d5207435c82125e41723d0794c471a06a"
STUDY_SEED = 20261218
_PROTOCOL = "Hegel Machine/docs/hegel_dq/PREREGISTRATION_PHASE2_EXTERNAL.md"
_SUITES = tuple(f"test_hegel_dq_phase2_{part}_synthetic.py" for part in ("wl", "cs", "runner"))
ALLOWED_ETH_DATASETS = (
    "wt_intake_impulse_v1",
    "lt_test_v1",
    "wt_changepoints_v1",
    "lt_walks_v1",
)
EXCLUDED_ETH_DATASETS = ("wt_pressure_control_v1", "lt_proximal_v1")


class CustodyViolationError(RuntimeError):
    """Refuse access, including on incomplete or unverifiable registration."""


class ChecksumConflictError(CustodyViolationError):
    """Published or registered digests disagree with the delivered bytes."""


def _require(condition, message):
    if not condition:
        raise CustodyViolationError(message)


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _signature(payload):
    key = os.environ.get("HEGEL_DQ_REGISTRATION_KEY", "")
    _require(re.fullmatch("[a-fA-F0-9]{64}", key), "Missing custodian authentication key")
    return hmac.digest(bytes.fromhex(key), _canonical(payload), "sha256").hex()


def _deposit(path, payload):
    """Exclusive creation also arbitrates races between independent runners."""
    signed = {**payload, "signature_hmac_sha256": _signature(payload)}
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
        with os.fdopen(fd, "wb") as stream:
            stream.write(_canonical(signed) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as exc:
        raise CustodyViolationError(f"Cannot create immutable {path.name}") from exc
    return signed


def _file_hash(path):
    _require(not path.is_symlink() and path.is_file(), f"Expected regular file {path.name}")
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise CustodyViolationError(f"Cannot hash {path.name}") from exc


def _archives():
    # Only opaque byte streams. Never enumerate members or infer new pins.
    digests = {name: _file_hash(_CAMBRIDGE_DIR / name) for name in CAMBRIDGE_SHA256}
    if digests != CAMBRIDGE_SHA256:
        raise ChecksumConflictError("Cambridge archive SHA-256 mismatch")
    return digests


def _git(root, *args):
    try:
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            stderr=subprocess.PIPE,
            text=True,
        ).rstrip("\n")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CustodyViolationError("Cannot establish registration checkout and ancestry") from exc


def _clean_commit(root):
    _require(
        root
        == Path(__file__).resolve().parents[4]
        == Path(_git(root, "rev-parse", "--show-toplevel")),
        "Custodian is outside registered checkout",
    )
    _require(not _git(root, "status", "--porcelain=v1", "--untracked-files=all"), "Dirty code tree")
    _git(root, "merge-base", "--is-ancestor", FROZEN_BASE_COMMIT, "HEAD")
    return _git(root, "rev-parse", "HEAD")


def _code_paths(root):
    names = _git(
        root,
        "ls-files",
        "-z",
        "--",
        ":(top,glob)Hegel Machine/src/hegel_machine/hegel_dq/phase2_*.py",
        ":(top,glob)Hegel Machine/tests/test_hegel_dq_phase2*.py",
    ).split("\0")
    paths = [root / name for name in names if name]
    _require(
        len(paths) == 10
        and Path(__file__).resolve() in paths
        and all(root / "Hegel Machine/tests" / name in paths for name in _SUITES),
        "Incomplete or unexpected Phase 2 code manifest",
    )
    return paths


def _environment_lock():
    thread_vars = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": platform.processor(),
        "cpu_count": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "threads": {name: os.environ.get(name) for name in thread_vars},
        "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
    }


def _eth_ids(ids):
    ids = (ids,) if isinstance(ids, str) else ids
    _require(isinstance(ids, (list, tuple, set, frozenset)), "Expected explicit ETH release IDs")
    for name in ids:
        _require(name in ALLOWED_ETH_DATASETS, f"Excluded or undeclared ETH release {name!r}")
    return tuple(ids)


def _synthetic_nodeids():
    project = Path(__file__).resolve().parents[3]
    suites = tuple((f"tests/{name}", _file_hash(project / "tests" / name)) for name in _SUITES)
    return _collect_synthetic(project, suites)


@lru_cache(maxsize=1)
def _collect_synthetic(project, suites):
    """Count parametrized items from this checkout. Invalidate on any suite edit."""
    paths = [path for path, _digest in suites]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(("src", "scripts")),
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
    )
    env.pop("PYTEST_PLUGINS", None)
    env.pop("HEGEL_DQ_REGISTRATION_KEY", None)
    try:
        listing = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-o",
                "addopts=",
                "-W",
                "error",
                "-p",
                "no:cacheprovider",
                "--color=no",
                *paths,
            ],
            cwd=project,
            env=env,
            stderr=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise CustodyViolationError("Cannot collect Phase 2 synthetic tests") from exc
    nodes = tuple(line for line in listing.splitlines() if "::" in line)
    _require(
        {node.partition("::")[0] for node in nodes} == set(paths)
        and re.findall(r"(?m)^(\d+) tests collected in ", listing) == [str(len(nodes))],
        "Incomplete Phase 2 synthetic collection",
    )
    return nodes


def _quiet_invocation(command):
    # pyproject.toml selects -q. Preserve the actual command (e.g. bash set -x)
    # immediately above the progress output, since quiet pytest omits filenames.
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    return (
        len(words) >= 8
        and all(
            w == "+" or w.startswith(("PYTHONPATH=", "PYTHONDONTWRITEBYTECODE="))
            for w in words[:-8]
        )
        and Path(words[-8]).name == "pytest"
        and words[-7:-3] == ["-W", "error", "-p", "no:cacheprovider"]
        and set(words[-3:]) == {f"Hegel Machine/tests/{name}" for name in _SUITES}
    )


def _check_transcript(transcript):
    message = "Missing successful synthetic test transcript for all three Phase 2 suites"
    log = re.sub(r"\x1b\[[0-9;]*m", "", transcript).strip().replace("\r\n", "\n")
    body, _, summary = log.rpartition("\n")
    nodes = _synthetic_nodeids()
    total = str(len(nodes))
    _require(
        re.findall(r"\b(\d+) passed\b", summary) == [total]
        and not re.search(r"\b\d+ passed\b", body)
        and not re.search(
            r"\b[1-9]\d*\s+(failed|errors?|skipped|xfailed|xpassed|deselected)\b", log, re.I
        ),
        message,
    )
    collected = list(re.finditer(r"(?m)^(?:collecting \.\.\. )?collected (\d+) items *$", body))
    if collected:
        _require(len(collected) == 1 and collected[0][1] == total, message)
        progress = body[collected[0].end() :]
    else:
        command = re.search(r"(?m)^([^\n]+)\n(?=\.+ +\[ *\d+%\]$)", body)
        _require(command and _quiet_invocation(command[1]) and body.endswith("[100%]"), message)
        progress = body[command.end() :]

    # Standard pytest wraps dots onto continuation lines within each suite.
    counts, verbose = Counter(), Counter()
    module = None
    for line in progress.strip().splitlines():
        item = re.sub(r" *\[ *\d+%\]$", "", line).removeprefix("Hegel Machine/")
        if item.startswith("test_"):  # pytest launched inside tests/
            item = f"tests/{item}"
        if item.endswith(" PASSED"):
            verbose[item.removesuffix(" PASSED")] += 1
        else:
            name, _, dots = item.rpartition(" ")
            _require(re.fullmatch(r"\.+", dots), message)
            module = name or module
            counts[module] += len(dots)
    if verbose:
        _require(collected and not counts and verbose == Counter(nodes), message)
    elif collected:
        _require(counts == Counter(node.partition("::")[0] for node in nodes), message)
    else:
        _require(counts == {None: len(nodes)}, message)


def _check_metadata(metadata):
    # Track C imports the custody gates, so share its schedule validator lazily.
    from .phase2_track_c import _CELLS, _registered_schedule

    _require(
        isinstance(metadata, dict)
        and isinstance(metadata.get("provenance"), str)
        and metadata["provenance"].strip()
        and metadata.get("state") == "V"
        and metadata.get("conditioning_cycles") == 30
        and isinstance(metadata.get("cycle_ids_reset"), bool)
        and metadata.get("discharge_definition")
        in ("terminal_discharge_capacity", "odd_cycle_discharge_capacity"),
        "Missing or invalid registered Cambridge chronology metadata",
    )
    cells = metadata.get("cells", {})
    endpoints = metadata.get("scheduled_last_even_cycle", {})
    _require(
        isinstance(cells, dict)
        and isinstance(endpoints, dict)
        and (cells.keys() | endpoints.keys()) <= set(_CELLS),
        "Invalid registered Cambridge schedule",
    )
    members = {"eis_member", "capacity_member"}
    for cell in cells.keys() | endpoints.keys():
        layout = cells.get(cell, {})
        _require(
            isinstance(layout, dict)
            and layout.keys() <= members | {"last_even_cycle", "early_end_of_life", "truncated"}
            and all(
                isinstance(layout[k], str) and layout[k].strip() for k in members & layout.keys()
            ),
            f"Invalid registered Cambridge cell metadata for {cell}",
        )
        try:
            _registered_schedule(cell, metadata)
        except ValueError as exc:
            raise CustodyViolationError(f"Invalid registered Cambridge schedule: {exc}") from exc


def _check_scoring_paths(command, receipt, output=None):
    try:
        words = shlex.split(command)
        receipt_path, output_path = (
            Path(words[words.index(flag) + 1]) for flag in ("--receipt", "--output")
        )
    except (ValueError, IndexError) as exc:
        raise CustodyViolationError("Missing registered scoring paths") from exc
    _require(
        words.count("--receipt") == words.count("--output") == 1
        and receipt_path == receipt == receipt.resolve()
        and output_path == output_path.resolve()
        and output_path != receipt
        and (output is None or output_path == Path(output).absolute()),
        "Actual receipt or output path differs from registered scoring paths",
    )


def _registry_lock(registry_id):
    _require(registry_id.strip() == registry_id and registry_id, "Invalid registry ID")
    default = Path.home() / ".local/state/hegel_dq/phase2_registry"
    root = Path(os.environ.get("HEGEL_DQ_REGISTRY_ROOT", default))
    _require(root == root.resolve(), "Expected canonical absolute registry root")
    return root / (hashlib.sha256(registry_id.encode()).hexdigest() + ".lock")


def _manifest(path, root, protocol, registry_id, *, verify_archives):
    lock = path.parent / "one_shot_lock"
    registry_lock = _registry_lock(registry_id)
    _require(
        not os.path.lexists(lock) and not os.path.lexists(registry_lock),
        "One-shot run already reserved or completed",
    )
    _require(
        protocol == root / _PROTOCOL == protocol.resolve()
        and _git(root, "ls-files", "--error-unmatch", "--", _PROTOCOL) == _PROTOCOL,
        "Expected tracked Phase 2 registration protocol",
    )
    return {
        "registration_path": str(path),
        "one_shot_lock": str(lock),
        "registry_lock": str(registry_lock),
        "frozen_base_commit": FROZEN_BASE_COMMIT,
        "v2_report_sha256": V2_REPORT_SHA256,
        "analysis_commit": _clean_commit(root),
        "study_seed": STUDY_SEED,
        "protocol_path": str(protocol),
        "protocol_sha256": _file_hash(protocol),
        "code_sha256": {str(p.relative_to(root)): _file_hash(p) for p in _code_paths(root)},
        "environment": _environment_lock(),
        "cambridge_sha256": _archives() if verify_archives else dict(CAMBRIDGE_SHA256),
        "allowed_eth_datasets": list(ALLOWED_ETH_DATASETS),
        "excluded_eth_datasets": list(EXCLUDED_ETH_DATASETS),
        "file_allowlist": [*CAMBRIDGE_SHA256, *ALLOWED_ETH_DATASETS],
        "policies": {
            "W": [
                "predictive",
                "always",
                "never",
                "fixed_horizon",
                "calibration_static",
                "repeated",
                "pooled",
                "direct",
                "sham",
                "expiry",
                "session",
                "full_setting",
            ],
            "L": [
                "gain",
                "guarded_gain",
                "affine",
                "setting_aware",
                "augmented",
                "adaptive",
                "always",
                "never",
                "calibration_static",
                "myopic",
                "joint",
                "session",
            ],
            "C": ["update", "no_update", "persistence", "pooled_ridge_with_cycle"],
            "S": ["full", "lazy", "indexed", "live", "direct", "analytic_sqrt"],
        },
        "data_dictionary": {
            "W": "50 pressure differences per impulse, exhaust RPM, hatch command degrees",
            "L": "IR1 count, source current, detector size and integration time, red command",
            "C": "State V Hz and complex ohms on even t, odd discharge Q(t+1)/Q0",
            "S": "Randles-CPE synthetic current A, squared voltage margin V^2, DFN SEI thickness m",
        },
    }


def build_registration_receipt(
    receipt_path,
    repo_root,
    *,
    protocol_path,
    authors,
    custodian,
    registry_id,
    marquis2019_exposure,
    synthetic_test_output,
    scoring_command,
    eth_catalogue_revision,
    source_urls,
    cambridge_metadata=None,
    published_eth_sha256=None,
):
    """Sign and deposit once. Supply the actual pytest transcript and lead author first.

    Source URLs are keyed by the two sealed filenames and four exact ETH release
    IDs. Require contemporaneous Cambridge metadata. Registration records
    published pins without touching either sealed archive.
    """
    _require(isinstance(authors, (tuple, list)) and authors, "Missing authors")
    for field in (
        *authors,
        custodian,
        registry_id,
        marquis2019_exposure,
        synthetic_test_output,
        scoring_command,
        eth_catalogue_revision,
    ):
        _require(isinstance(field, str) and field.strip(), "Incomplete registration declaration")
    _check_transcript(synthetic_test_output)
    _require(
        isinstance(source_urls, dict)
        and set(source_urls) == {*CAMBRIDGE_SHA256, *ALLOWED_ETH_DATASETS}
        and all(
            isinstance(u, str) and urlsplit(u).scheme == "https" and urlsplit(u).hostname
            for u in source_urls.values()
        ),
        "Incomplete source URL manifest",
    )
    for text in (scoring_command, *source_urls.values()):
        _eth_ids(re.findall(r"(?:wt|lt)_[a-z0-9_]+_v\d+", text))
    published = {} if published_eth_sha256 is None else published_eth_sha256
    _require(
        isinstance(published, dict)
        and all(
            k in ALLOWED_ETH_DATASETS and isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
            for k, v in published.items()
        ),
        "Invalid published ETH digests",
    )
    _check_metadata(cambridge_metadata)
    path = Path(receipt_path).absolute()
    _check_scoring_paths(scoring_command, path)
    payload = _manifest(
        path,
        Path(repo_root).resolve(),
        Path(protocol_path).absolute(),
        registry_id,
        verify_archives=False,
    )
    payload.update(
        signed_utc=datetime.now(timezone.utc).isoformat(),
        authors=list(authors),
        analysis_lead=authors[0],
        custodian=custodian,
        registry_id=registry_id,
        exposure={
            "Marquis2019": marquis2019_exposure,
            "Chen2020": "v2_holdout",
            "Cambridge": "hash only, zero extracted records, published methods consulted",
        },
        eth_catalogue_revision=eth_catalogue_revision,
        source_urls=source_urls,
        published_eth_sha256=published,
        cambridge_metadata=cambridge_metadata,
        synthetic_test_output=synthetic_test_output,
        synthetic_test_sha256=hashlib.sha256(synthetic_test_output.encode()).hexdigest(),
        scoring_command=scoring_command,
    )
    return _deposit(path, payload)


def verify_registration_receipt(receipt_path, repo_root, *, requested_eth_datasets=()):
    """Check the signature before trusting any paths or opening opaque archives."""
    _eth_ids(requested_eth_datasets)
    return _verify_receipt(receipt_path, repo_root, verify_archives=True)


def _verify_receipt(receipt_path, repo_root, *, verify_archives):
    path = Path(receipt_path).absolute()
    _require(not path.is_symlink() and path.is_file(), "Missing regular registration receipt")
    try:
        data = json.loads(path.read_bytes())
        signature = data.pop("signature_hmac_sha256")
        _require(
            hmac.compare_digest(signature, _signature(data)), "Registration signature mismatch"
        )
        _require(
            all(
                data[key]
                for key in (
                    "authors",
                    "custodian",
                    "registry_id",
                    "source_urls",
                    "eth_catalogue_revision",
                    "scoring_command",
                )
            )
            and data["analysis_lead"] == data["authors"][0]
            and data["exposure"]["Marquis2019"]
            and data["synthetic_test_sha256"]
            == hashlib.sha256(data["synthetic_test_output"].encode()).hexdigest(),
            "Incomplete registration declaration",
        )
        _require(
            datetime.fromisoformat(data["signed_utc"]) <= datetime.now(timezone.utc),
            "Future registration timestamp",
        )
        _check_transcript(data["synthetic_test_output"])
        _check_metadata(data["cambridge_metadata"])
        _check_scoring_paths(data["scoring_command"], path)
        expected = _manifest(
            path,
            Path(repo_root).resolve(),
            Path(data["protocol_path"]),
            data["registry_id"],
            verify_archives=verify_archives,
        )
        for key, value in expected.items():
            _require(data[key] == value, f"Registration mismatch for {key}")
        return {**data, "signature_hmac_sha256": signature}
    except (TypeError, ValueError, OSError, KeyError, AttributeError) as exc:
        raise CustodyViolationError("Malformed or incomplete registration receipt") from exc


# Object identity, process ID and an independent snapshot bind the grant. The
# runner never receives a string credential that can be saved and replayed.
_GRANTS = {}


def issue_custodian_token(
    receipt_path,
    repo_root,
    *,
    execute_one_shot=False,
    requested_eth_datasets=(),
    expected_command=None,
    output_path=None,
):
    """Consume the run before any release. A crash cannot silently reopen it.

    The registered runner verifies sealed bytes at the Cambridge access gate
    so a bad archive receives its own disposition alongside independent tracks.
    """
    _require(execute_one_shot is True, "Explicit execute_one_shot=True required")
    releases = _eth_ids(requested_eth_datasets)
    _require(
        (expected_command is None) == (output_path is None),
        "Runner requires both command and output path",
    )
    if expected_command is not None:
        _check_scoring_paths(expected_command, Path(receipt_path).absolute(), output_path)
    receipt = _verify_receipt(receipt_path, repo_root, verify_archives=expected_command is None)
    if expected_command is not None:
        _require(receipt["scoring_command"] == expected_command, "Scoring command mismatch")
    reservation = {
        "registration": receipt["signature_hmac_sha256"],
        "registry_id": receipt["registry_id"],
        "reserved_utc": datetime.now(timezone.utc).isoformat(),
        "requested_eth_datasets": releases,
    }
    registry_lock = Path(receipt["registry_lock"])
    try:
        registry_lock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise CustodyViolationError("Cannot establish persistent registry") from exc
    # Exclusive creation arbitrates simultaneous issuances, even for receipts
    # in different directories. Never roll back a partially consumed run.
    _deposit(registry_lock, reservation)
    _deposit(Path(receipt["one_shot_lock"]), reservation)
    token = object()
    _GRANTS[token] = (os.getpid(), receipt, releases)
    return token


def _grant(token):
    _require(
        type(token) is object and token in _GRANTS and _GRANTS[token][0] == os.getpid(),
        "Missing or invalid custodian token",
    )
    return _GRANTS[token][1:]


def pin_eth_release(token, dataset_id, payload, *, source_url, catalogue_revision, checks):
    """Pin one already-delivered opaque byte stream on the first authorized run.

    No download or parsing here. The receiving custodian supplies the audit
    results from the corresponding adapter. Retain a failed first receipt too,
    so a checksum conflict or an unsupported schema cannot trigger repinning.
    """
    receipt, releases = _grant(token)
    _require(dataset_id in releases, "Release outside the one-shot request")
    _require(isinstance(payload, bytes) and payload, "Missing immutable release payload")
    digest = hashlib.sha256(payload).hexdigest()
    expected = receipt["published_eth_sha256"].get(dataset_id)
    required = ("provenance", "release", "no_prior_duplicates", "schema", "units", "chronology")
    attestations = {key: isinstance(checks, dict) and checks.get(key) is True for key in required}
    audit = {
        **attestations,
        "source_url": source_url == receipt["source_urls"][dataset_id],
        "catalogue_revision": catalogue_revision == receipt["eth_catalogue_revision"],
        "checksum": expected is None or expected == digest,
    }
    path = Path(receipt["one_shot_lock"]).with_suffix(f".{dataset_id}.json")
    pin = _deposit(
        path,
        {
            "registration": receipt["signature_hmac_sha256"],
            "release": dataset_id,
            "release_utc": datetime.now(timezone.utc).isoformat(),
            "sha256": digest,
            "checks": audit,
            "supported": all(audit.values()),
        },
    )
    _require(pin["supported"], f"Release {dataset_id} failed {[k for k in audit if not audit[k]]}")
    return pin


def require_custodian_token(token, eis_zip_path, cap_zip_path):
    """Validate the exact registered inputs, then reserve one Cambridge release."""
    receipt, _ = _grant(token)
    for path, name in ((eis_zip_path, "EIS_data.zip"), (cap_zip_path, "Capacity_data.zip")):
        _require(
            Path(path).absolute() == (_CAMBRIDGE_DIR / name).absolute(),
            f"Unexpected Cambridge path for {name}",
        )
    if _archives() != receipt["cambridge_sha256"]:
        raise ChecksumConflictError("Cambridge release mismatch")
    _deposit(
        Path(receipt["one_shot_lock"]).with_suffix(".cambridge"),
        {
            "registration": receipt["signature_hmac_sha256"],
            "release_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return deepcopy(receipt["cambridge_metadata"])


def record_extracted_inputs(token, hashes):
    """Append signed per-input digests supplied by the authorized loader only."""
    receipt, _ = _grant(token)
    lock = Path(receipt["one_shot_lock"])
    _require(lock.with_suffix(".cambridge").is_file(), "Cambridge access was not reserved")
    _require(
        isinstance(hashes, dict)
        and hashes
        and all(
            name.partition("/")[0] in CAMBRIDGE_SHA256
            and name.partition("/")[2]
            and re.fullmatch("[a-f0-9]{64}", digest)
            for name, digest in hashes.items()
        ),
        "Invalid extracted input manifest",
    )
    return _deposit(
        lock.with_suffix(".inputs.json"),
        {
            "registration": receipt["signature_hmac_sha256"],
            "extracted_sha256": hashes,
        },
    )
