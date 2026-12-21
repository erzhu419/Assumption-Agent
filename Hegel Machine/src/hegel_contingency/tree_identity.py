"""Leaf identity shared by offline synthesis, the worker and Python 3.8 telemetry."""
from hashlib import sha256
import re


def canonical_leaf_uid(tree_sha256: str, leaf_path: str) -> str:
    """Identify a terminal path, including the empty path of an unsplit tree."""
    if type(tree_sha256) is not str or not re.fullmatch("[0-9a-f]{64}", tree_sha256):
        raise ValueError("expected a lowercase SHA-256 digest")
    if type(leaf_path) is not str or not re.fullmatch("[01]{0,3}", leaf_path):
        raise ValueError("invalid leaf path")
    return sha256(f"hc-leaf-uid/1:{tree_sha256}:{leaf_path}".encode("utf-8")).hexdigest()
