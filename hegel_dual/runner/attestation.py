"""Ed25519 attestation for the M0 decision and its nine sibling artifacts."""

import base64
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "docs/architecture/HEGEL_DUAL_M0_PROTOCOL_V2_2.md"
STAGE0_PROTOCOL = "docs/architecture/HEGEL_DUAL_STAGE0_PROTOCOL_V1.md"
PROTOCOL_SHA256 = "21fea8ef3b6ae28276a02f604ae650179b5ef7876c4b73f780a6345e68c9da9a"
STAGE0_SHA256 = "275a2d74cc9d3882aab7058a6e7ce19d753e154c5074a2feddb4782d82b3f98b"
DEFAULT_KEY = Path.home() / ".config/hegel_dual/m0_ed25519_key.pem"
ARTIFACTS = frozenset({
    "design_and_split_manifest.json", "trust_root_and_closure_record.json",
    "canonical_event_logs.jsonl", "certificate_and_dependency_index.json",
    "resource_ledger_176.json", "policy_checkpoints_and_scores.json",
    "replay_support_and_parity_table.json", "diagnostics_d01_d11.json", "per_case_outcomes.json",
})


def _canonical(data):
    # All fields are signed, including timing data and public key metadata.
    return json.dumps(data, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode()


def revision_binding():
    """Hash a sorted path-to-SHA256 map, including new sources before the first commit."""
    if (_sha((ROOT / PROTOCOL).read_bytes()) != PROTOCOL_SHA256
            or _sha((ROOT / STAGE0_PROTOCOL).read_bytes()) != STAGE0_SHA256):
        raise ValueError("protocol SHA-256 mismatch")
    paths = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
                 "hegel_dual", "tests/hegel_dual").split("\0")
    files = {p: _sha((ROOT / p).read_bytes()) for p in paths if p}
    return dict(git_head_sha=_git("rev-parse", "HEAD").strip(),
                git_branch=_git("branch", "--show-current").strip(),
                git_tree_dirty=bool(_git("status", "--porcelain", "--untracked-files=normal")),
                protocol_path=PROTOCOL, protocol_sha256=PROTOCOL_SHA256,
                stage0_protocol_path=STAGE0_PROTOCOL,
                stage0_protocol_sha256=STAGE0_SHA256,
                code_tree_sha256=_sha(_canonical(files)), code_files_sha256=files)


def _private_key(path):
    path = Path(path or DEFAULT_KEY).expanduser()
    if path.resolve().is_relative_to(ROOT) or path.is_symlink():
        raise ValueError("signing key must be a regular file outside the worktree")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            info = os.fstat(f.fileno())
            if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_uid != os.getuid()):
                raise ValueError("expected owner-only signing key (0600)")
            key = serialization.load_pem_private_key(f.read(), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("expected Ed25519 key")
        return key
    with os.fdopen(fd, "wb") as f:
        key = Ed25519PrivateKey.generate()
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    return key


def _signer(public):
    raw = public.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return "ed25519-sha256:" + _sha(raw)


def sign_decision(decision, key_path=None):
    private = _private_key(key_path)
    public = private.public_key()
    pem = public.public_bytes(serialization.Encoding.PEM,
                              serialization.PublicFormat.SubjectPublicKeyInfo).decode("ascii")
    metadata = dict(signer_id=_signer(public), signing_algorithm="Ed25519", public_key_pem=pem)
    signed = dict(decision, attestation=metadata)
    payload = _canonical(signed)
    metadata.update(signed_payload_sha256=_sha(payload),
                    signature_b64=base64.b64encode(private.sign(payload)).decode("ascii"))
    return signed


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate signed field")
    return obj


def verified_snapshot(path, *, require_clean_git: bool = True):
    """Return the signed sheet and the exact sibling bytes checked against it."""
    try:
        path = Path(path)
        if path.is_symlink():
            raise ValueError("indirect decision sheet")
        sheet = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        attestation = sheet["attestation"].copy()
        signature = base64.b64decode(attestation.pop("signature_b64"), validate=True)
        expected = attestation.pop("signed_payload_sha256")
        payload = _canonical(dict(sheet, attestation=attestation))
        public = serialization.load_pem_public_key(attestation["public_key_pem"].encode("ascii"))
        if (not isinstance(public, Ed25519PublicKey) or attestation["signing_algorithm"] != "Ed25519"
                or attestation["signer_id"] != _signer(public) or expected != _sha(payload)):
            raise ValueError("invalid signer or payload hash")
        public.verify(signature, payload)
        dirty = sheet["git_tree_dirty"]
        if not isinstance(dirty, bool) or sheet["criteria"]["clean_revision"] is not (not dirty):
            raise ValueError("inconsistent revision")
        if dirty and (require_clean_git or sheet["verdict"] == "M0_PASS"):
            raise ValueError("dirty revision")
        hashes = sheet["artifact_sha256"]
        if (sheet["protocol_path"] != PROTOCOL or sheet["stage0_protocol_path"] != STAGE0_PROTOCOL
                or sheet["protocol_sha256"] != PROTOCOL_SHA256 or sheet["stage0_protocol_sha256"] != STAGE0_SHA256
                or sheet["code_tree_sha256"] != _sha(_canonical(sheet["code_files_sha256"]))
                or hashes.keys() != ARTIFACTS):
            raise ValueError("invalid protocol, code hash or artifact set")
        data = {}
        for name, checksum in hashes.items():
            artifact = path.parent / name
            if artifact.is_symlink():
                raise ValueError(f"indirect artifact {name}")
            data[name] = artifact.read_bytes()
            if _sha(data[name]) != checksum:
                raise ValueError(f"SHA-256 mismatch for {name}")
        return sheet, data
    except (OSError, KeyError, TypeError, AttributeError, InvalidSignature, UnsupportedAlgorithm) as exc:
        raise ValueError("decision signature or artifact verification failed") from exc


def verify_decision_sheet(path, *, require_clean_git: bool = True) -> bool:
    """Verify the signed revision and artifacts offline. A dirty tree can never pass."""
    try:
        verified_snapshot(path, require_clean_git=require_clean_git)
        return True
    except ValueError:
        return False
