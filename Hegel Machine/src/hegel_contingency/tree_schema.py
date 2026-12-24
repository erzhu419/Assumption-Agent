"""Closed tree and patch grammar. Compilation checks the deployment limits."""
from __future__ import annotations

import json
import re

from .canonical import canonical_digest

FRONT = frozenset(("heavy", "overlap_bp", "edge_proximity_bp", "expansion_milli",
                   "closing_milli", "emerged"))
CUTS = {
    "heavy": (1,), "overlap_bp": (1000, 3000, 6000),
    "edge_proximity_bp": (8500, 9350, 9750), "expansion_milli": (100, 250, 500),
    "closing_milli": (25, 50, 100), "emerged": (1,),
    "priority_bp": (5000, 7500, 9000), "rear_ref_mm": (0, 1000, 3000),
    "left_clear": (1,), "right_clear": (1,), "vop500_bp": (250, 500, 1000),
}
V3_ONLY_CUTS = {
    "stop_margin_mm": (-2000, 0, 3000, 8000),
    "opt_loss_500_bp": (1000, 2500, 5000, 7500),
    "full_rear_margin_mm": (0, 1000, 3000, 6000),
}
CUTS_V3 = {**CUTS, **V3_ONLY_CUTS}
EMPTY_TREE = {"schema": "hegel-tree/1", "root": {"leaf": {"mode": "PASS"}}}
_LIMIT = 16384
# An omitted option inherits a document tag, otherwise it defaults to V1.
_AUTO_LIBRARY = object()
_DV = {
    "v1": ("LIGHT", "FIRM", "ANY"),
    "v2": ("ZERO", "LIGHT", "FIRM", "ANY"),
    "v3": ("ZERO", "LIGHT", "FIRM", "ANY"),
}
_TAGS = {"v1": (), "v2": ("v2",), "v3": ("v2", "v3")}
_LAT = ("ZERO", "AWAY", "ANY")
_DURATION = ("EARLY", "FULL", "ANY")
_GATE = ("STANDARD", "STRICT")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _reject_number(token):
    raise ValueError("expected an integer JSON number")


def parse(raw: bytes) -> dict:
    """Decode a single bounded UTF-8 object before any proposal processing."""
    if type(raw) is not bytes or len(raw) > _LIMIT:
        raise ValueError("expected at most 16 KiB of UTF-8 bytes")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                         parse_float=_reject_number, parse_constant=_reject_number)
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc
    if type(obj) is not dict:
        raise ValueError("expected a JSON object")
    pending = [(obj, 1)]
    while pending:
        container, depth = pending.pop()
        if depth > 16:
            raise ValueError("excessive JSON nesting")
        children = container.values() if type(container) is dict else container
        pending.extend((value, depth + 1) for value in children if type(value) in (dict, list))
    return obj


def tree_digest(obj) -> str:
    return canonical_digest(obj)


def _version(library_version, obj=None):
    if library_version is not _AUTO_LIBRARY and (
            type(library_version) is not str or library_version not in _DV):
        raise ValueError("unknown action library")
    if type(obj) is dict and "library_version" in obj:
        tag = obj["library_version"]
        if tag not in ("v2", "v3"):
            raise ValueError("only v2 and v3 trees and patches carry a library tag")
        if library_version is _AUTO_LIBRARY:
            return tag
        if tag not in _TAGS[library_version]:
            raise ValueError("action library conflicts with document tag")
    return "v1" if library_version is _AUTO_LIBRARY else library_version


def _fields(obj, *names):
    if type(obj) is not dict or obj.keys() != set(names) or any(type(k) is not str for k in obj):
        raise ValueError(f"expected exactly the fields {names}")


def _check_action(action, version):
    if type(action) is dict and action.get("mode") == "PASS":
        _fields(action, "mode")
        return
    _fields(action, "mode", "dv", "lat", "duration", "gate")
    if (action["mode"] != "PREP" or action["dv"] not in _DV[version]
            or action["lat"] not in _LAT or action["duration"] not in _DURATION
            or action["gate"] not in _GATE):
        raise ValueError("invalid preparation action")


def cuts_for_version(version):
    """V1 and V2 share the frozen predicate catalog and its execution digest."""
    return CUTS_V3 if _version(version) == "v3" else CUTS


def _check_test(test, version):
    _fields(test, "feature", "ge")
    feature, cut = test["feature"], test["ge"]
    cuts = cuts_for_version(version)
    if type(feature) is not str or type(cut) is not int or cut not in cuts.get(feature, ()):
        raise ValueError("unknown predicate or non-catalog cut")


def _snapshot(obj):
    """Detach aliases and enforce native types before JSON can coerce them."""
    if type(obj) is not dict:
        raise ValueError("expected a JSON object")
    remaining = _LIMIT

    def copy(value):
        nonlocal remaining
        if type(value) is dict:
            # Count braces, colons and commas in the compact encoding.
            remaining -= 2 + len(value) + max(0, len(value) - 1)
            if remaining < 0 or any(type(k) is not str for k in value):
                raise ValueError("oversized object or invalid key")
            return {copy(k): copy(v) for k, v in value.items()}
        if type(value) not in (str, int):
            raise ValueError("expected a string, integer or object")
        remaining -= len(json.dumps(value))
        if remaining < 0:
            raise ValueError("oversized proposal")
        return value

    try:
        return copy(obj)
    except RecursionError as exc:
        raise ValueError("excessive nesting or cyclic proposal") from exc


def validate_tree(obj, *, library_version=_AUTO_LIBRARY) -> dict:
    """Standalone admission keeps its v1/v2 default. Pin v3 for its wider masks."""
    tree, version = _validated_tree(obj, library_version)
    if library_version is _AUTO_LIBRARY and version == "v3":
        raise ValueError("standalone validation requires an explicit v3 library")
    return tree


def _validated_tree(obj, library_version):
    """Resolve the action library on the same detached AST used for compilation."""
    tree = _snapshot(obj)
    version = _version(library_version, tree)
    tag = ("library_version",) if "library_version" in tree else ()
    _fields(tree, "schema", "root", *tag)
    if tree["schema"] != "hegel-tree/1":
        raise ValueError("invalid tree schema")
    pending = [tree["root"]]
    while pending:
        node = pending.pop()
        if type(node) is dict and "leaf" in node:
            _fields(node, "leaf")
            _check_action(node["leaf"], version)
        else:
            _fields(node, "test", "no", "yes")
            _check_test(node["test"], version)
            pending.extend((node["no"], node["yes"]))
    return tree, version


def validate_patch(obj, *, library_version=_AUTO_LIBRARY) -> dict:
    patch = _snapshot(obj)
    version = _version(library_version, patch)
    common = ["schema", "parent", "target", "evidence", "op"]
    if "library_version" in patch:
        common.append("library_version")
    if patch.get("op") == "REPLACE":
        _fields(patch, *common, "action")
        _check_action(patch["action"], version)
    elif patch.get("op") == "SPLIT":
        _fields(patch, *common, "test", "no", "yes")
        _check_test(patch["test"], version)
        for side in ("no", "yes"):
            _check_action(patch[side], version)
    else:
        raise ValueError("invalid patch operation")
    if patch["schema"] != "tree-patch/1":
        raise ValueError("invalid patch schema")
    for digest in (patch["parent"], patch["evidence"]):
        if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("expected a lowercase SHA-256 digest")
    if type(patch["target"]) is not str or not re.fullmatch("[01]{0,3}", patch["target"]):
        raise ValueError("invalid leaf address")
    return patch


def build_json_schema(library_version="v1") -> dict:
    """Export the reference Draft 2020-12 grammar without a validator dependency."""
    version = _version(library_version)

    def obj(**fields):
        return {"type": "object", "properties": fields, "required": list(fields),
                "additionalProperties": False}

    def document(**fields):
        schema = obj(**fields)
        if _TAGS[version]:
            schema["properties"]["library_version"] = enum(*_TAGS[version])
        return schema

    def enum(*values):
        return {"enum": list(values)}

    def ref(name):
        return {"$ref": "#/$defs/" + name}

    sha = {"type": "string", "pattern": "^[0-9a-f]{64}$", "minLength": 64, "maxLength": 64}
    address = {"type": "string", "pattern": "^[01]{0,3}$", "maxLength": 3}
    common = dict(schema=enum("tree-patch/1"), parent=sha, target=address, evidence=sha)
    leaf, test, node = ref("LeafActionSpec"), ref("PredicateExpr"), ref("Node")
    definitions = {
        "PredicateExpr": {"oneOf": [
            obj(feature=enum(k), ge={"type": "integer", **enum(*v)})
            for k, v in cuts_for_version(version).items()
        ]},
        "LeafActionSpec": {"oneOf": [
            obj(mode=enum("PASS")),
            obj(mode=enum("PREP"), dv=enum(*_DV[version]), lat=enum(*_LAT),
                duration=enum(*_DURATION), gate=enum(*_GATE)),
        ]},
        "Node": {"oneOf": [obj(leaf=leaf), obj(test=test, no=node, yes=node)]},
        "Tree": document(schema=enum("hegel-tree/1"), root=node),
        "TreeRevisionPatch": {"oneOf": [
            document(**common, op=enum("REPLACE"), action=leaf),
            document(**common, op=enum("SPLIT"), test=test, no=leaf, yes=leaf),
        ]},
    }
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$defs": definitions,
            "oneOf": [ref("Tree"), ref("TreeRevisionPatch")]}
