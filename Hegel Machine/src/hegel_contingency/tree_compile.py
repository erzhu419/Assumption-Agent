"""Offline tree compilation and atomic leaf edits. Masks only request candidates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .canonical import canonical_digest
from .tree_schema import (
    FRONT, _AUTO_LIBRARY, _check_action, _validated_tree, _version, tree_digest, validate_patch,
)


GRID24 = tuple((dv, y, d) for dv in (500, 1000, 2000, 3000)
               for y in (-400, 0, 400) for d in ("EARLY", "FULL"))
GRID28 = GRID24 + tuple((0, y, d) for y in (-400, 400) for d in ("EARLY", "FULL"))
GRID68 = GRID28 + tuple((dv, y, d) for dv in (0, 500, 1000, 2000, 3000)
                        for y in (-250, -150, 150, 250) for d in ("EARLY", "FULL"))
_GRIDS = {"v1": GRID24, "v2": GRID28, "v3": GRID68}
GATES = {"STANDARD": (500, 500), "STRICT": (1000, 1000)}
PASS = (0, 0, 0, 0, 0)


def action_masks(action, *, library_version="v1") -> Tuple[int, int, int, int, int]:
    """Bit i names grid row i. The three masks are ordered by occluder sign."""
    version = _version(library_version)
    _check_action(action, version)
    if action["mode"] == "PASS":
        return PASS
    masks = [0, 0, 0]
    for i, (speed, shift, duration) in enumerate(_GRIDS[version]):
        band = "ZERO" if speed == 0 else "LIGHT" if speed <= 1000 else "FIRM"
        if action["dv"] not in ("ANY", band) or action["duration"] not in ("ANY", duration):
            continue
        for sign in (-1, 0, 1):
            if (action["lat"] == "ANY" or (action["lat"] == "ZERO" and shift == 0)
                    or (action["lat"] == "AWAY" and sign * shift < 0)):
                masks[sign + 1] |= 1 << i
    if not any(masks):
        raise ValueError("no contract expresses this preparation")
    return (*masks, *GATES[action["gate"]])


def _compiled_digest(tree_sha256, version, code):
    return canonical_digest({"schema": "hc-compiled-tree/1", "tree_sha256": tree_sha256,
                             "library_version": version, "code": [list(row) for row in code]})


@dataclass(frozen=True)
class CompiledTree:
    bytecode: tuple
    tree_sha256: str
    bytecode_sha256: str
    library_version: str
    offline: bool
    allow_priority: bool
    leaf_paths: Tuple[str, ...]
    compiled_bytecode_digest: str

    def verify_identity(self) -> None:
        """Check imported compiler output before using it for a guard or receipt."""
        _version(self.library_version)
        if (canonical_digest(self.bytecode) != self.bytecode_sha256
                or _compiled_digest(self.tree_sha256, self.library_version, self.bytecode)
                != self.compiled_bytecode_digest
                or tuple(row[1] for row in self.bytecode if row[0] == "L") != self.leaf_paths):
            raise ValueError("stale compiled tree identity")


def compile_tree(tree, *, offline=False, allow_priority=True,
                 library_version=_AUTO_LIBRARY, upgrade_v2=False) -> CompiledTree:
    """Inherit a tree's tag. Widening a pinned v2 tree to v3 requires upgrade_v2=True."""
    if any(type(flag) is not bool for flag in (offline, allow_priority, upgrade_v2)):
        raise ValueError("expected Boolean compiler options")
    tree, version = _validated_tree(tree, library_version)
    if tree.get("library_version") == "v2" and version == "v3" and not upgrade_v2:
        raise ValueError("compiling a v2 document for v3 requires upgrade_v2=True")
    max_depth, max_leaves = (2, 3) if offline else (3, 6)
    code = []
    paths = []

    def visit(node, path, used):
        index = len(code)
        code.append(None)
        if "leaf" in node:
            paths.append(path)
            if len(paths) > max_leaves:
                raise ValueError("leaf cap exceeded")
            code[index] = ("L", path, action_masks(node["leaf"], library_version=version))
        else:
            feature = node["test"]["feature"]
            if len(path) >= max_depth or feature in used:
                raise ValueError("depth cap exceeded or repeated feature on path")
            if (offline and feature not in FRONT) or (feature == "priority_bp" and not allow_priority):
                raise ValueError("undeclared sensor or priority arm")
            seen = used.union((feature,))
            no = visit(node["no"], path + "0", seen)
            yes = visit(node["yes"], path + "1", seen)
            code[index] = ("P", path, feature, node["test"]["ge"], no, yes)
        return index

    visit(tree["root"], "", set())
    bytecode = tuple(code)
    tree_sha256 = tree_digest(tree)
    return CompiledTree(bytecode, tree_sha256, canonical_digest(bytecode), version,
                        offline, allow_priority, tuple(paths),
                        _compiled_digest(tree_sha256, version, bytecode))


def compiled_bytecode_digest(tree, *, offline=False, allow_priority=True,
                             library_version=_AUTO_LIBRARY, upgrade_v2=False) -> str:
    """Bind the AST, resolved action library and code. Untagged trees default to V1."""
    return compile_tree(tree, offline=offline, allow_priority=allow_priority,
                        library_version=library_version, upgrade_v2=upgrade_v2).compiled_bytecode_digest


def apply_patch(tree, patch, *, allowed_evidence, offline=False, allow_priority=True,
                library_version=_AUTO_LIBRARY, upgrade_v2=False) -> dict:
    """Validate the parent and the full edited tree before returning a detached AST."""
    new, _ = _validated_tree(tree, library_version)
    parent = compile_tree(new, offline=offline, allow_priority=allow_priority,
                          library_version=library_version, upgrade_v2=upgrade_v2)
    # A tagged patch can select a library only for an unpinned v1 parent.
    option = parent.library_version if parent.library_version != "v1" else library_version
    patch = validate_patch(patch, library_version=option)
    if patch["parent"] != parent.tree_sha256:
        raise ValueError("stale tree")
    if isinstance(allowed_evidence, str) or patch["evidence"] not in allowed_evidence:
        raise ValueError("unregistered evidence")
    version = _version(option, patch)
    if version != "v1":
        new["library_version"] = version
    node = new["root"]
    for bit in patch["target"]:
        if "leaf" in node:
            raise ValueError("address below a leaf")
        node = node["yes" if bit == "1" else "no"]
    if "leaf" not in node:
        raise ValueError("target must be a terminal leaf")
    if patch["op"] == "REPLACE":
        if patch["action"] == node["leaf"]:
            raise ValueError("unchanged leaf")
        node["leaf"] = patch["action"]
    else:
        if patch["no"] == patch["yes"]:
            raise ValueError("vacuous split")
        node.clear()
        node.update(test=patch["test"], no={"leaf": patch["no"]}, yes={"leaf": patch["yes"]})
    result = compile_tree(new, offline=offline, allow_priority=allow_priority, library_version=version)
    if parent.library_version != version:
        # A tagged proposal cannot silently widen an unrelated V1 ANY leaf.
        # A deliberate bank upgrade compiles the parent with the new library.
        masks = {row[1]: row[2] for row in result.bytecode if row[0] == "L"}
        for row in parent.bytecode:
            if row[0] == "L" and row[1] != patch["target"] and masks[row[1]] != row[2]:
                raise ValueError("library change alters an untouched leaf")
    return new
