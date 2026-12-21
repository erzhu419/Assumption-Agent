"""Execution identity, independent proposal lineage and replayable tree paths."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
import re

from .contracts import _digest
from .receipts import canonical_digest
from .seal import PolicySeal
from .tree_compile import CompiledTree, GATES, GRID24, GRID28, compile_tree
from .tree_runtime import RouteDecision, route
from .tree_schema import CUTS, FRONT, _version, build_json_schema


def compute_source_manifest(root_dir) -> dict[str, str]:
    """Hash exact bytes relative to the package root, including nested assets."""
    root = Path(root_dir)
    if not root.is_dir():
        raise ValueError("expected a source directory")
    manifest = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("source manifests require a self-contained directory")
        if path.suffix in (".py", ".json") and path.is_file():
            manifest[path.relative_to(root).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return manifest


@dataclass(frozen=True, slots=True)
class TreeExecutionSeal:
    """Deployed identities only. A null prior explicitly identifies no prior file."""

    tree_sha256: str
    bytecode_sha256: str
    compiler_sha256: str
    predicate_catalog_sha256: str
    action_catalog_sha256: str
    threshold_catalog_sha256: str
    guard_bank_sha256: str
    prior_sha256: str | None
    physical_library_sha256: str
    follower_model_sha256: str
    recovery_sha256: str
    source_manifest_sha256: str
    library_version: str
    offline: bool
    allow_priority: bool

    def __post_init__(self):
        _version(self.library_version)
        if type(self.offline) is not bool or type(self.allow_priority) is not bool:
            raise ValueError("invalid compiler options")
        for name, value in asdict(self).items():
            if name.endswith("_sha256") and not (name == "prior_sha256" and value is None):
                _digest(value)

    @classmethod
    def create(cls, compiled: CompiledTree, *, guard_bank_sha256: str, prior_sha256: str | None,
               physical_library_sha256: str, follower_model_sha256: str, recovery_sha256: str,
               root_dir=Path(__file__).parent, tree: dict | None = None) -> TreeExecutionSeal:
        """Seal trusted compiler output. Supply the AST to check imported bytecode."""
        if tree is not None and compiled != compile_tree(
                tree, offline=compiled.offline, allow_priority=compiled.allow_priority,
                library_version=compiled.library_version):
            raise ValueError("compiler output does not match the supplied tree")
        if canonical_digest(compiled.bytecode) != compiled.bytecode_sha256:
            raise ValueError("stale bytecode digest")
        manifest = compute_source_manifest(root_dir)
        version = compiled.library_version
        actions = build_json_schema(version)["$defs"]["LeafActionSpec"]
        grid = GRID24 if version == "v1" else GRID28
        return cls(
            tree_sha256=compiled.tree_sha256, bytecode_sha256=compiled.bytecode_sha256,
            compiler_sha256=sha256(Path(__file__).with_name("tree_compile.py").read_bytes()).hexdigest(),
            predicate_catalog_sha256=canonical_digest({"cuts": CUTS, "front": sorted(FRONT)}),
            action_catalog_sha256=canonical_digest({"grid": grid, "grammar": actions}),
            threshold_catalog_sha256=canonical_digest(GATES), guard_bank_sha256=guard_bank_sha256,
            prior_sha256=prior_sha256, physical_library_sha256=physical_library_sha256,
            follower_model_sha256=follower_model_sha256, recovery_sha256=recovery_sha256,
            source_manifest_sha256=canonical_digest(manifest), library_version=version,
            offline=compiled.offline, allow_priority=compiled.allow_priority,
        )

    def digest(self) -> str:
        return canonical_digest({"schema": "tree-execution/1", **asdict(self)})

    def bind(self, policy: PolicySeal) -> PolicySeal:
        """Extend the existing verifier component, preserving all 16 stack identities."""
        parts = dict(policy.components)
        parts["verifier"] = canonical_digest({"verifier": parts["verifier"],
                                              "tree_execution": self.digest()})
        return replace(policy, components=tuple(parts.items()))


@dataclass(frozen=True, slots=True)
class TreeProvenanceSeal:
    """Offline history. Identical deployments can have different evidence records."""

    parent_sha256: str | None
    proposal_sha256: str
    evidence_sha256: str
    acceptance_records_sha256: str

    def __post_init__(self):
        if self.parent_sha256 is not None:
            _digest(self.parent_sha256)
        for value in (self.proposal_sha256, self.evidence_sha256, self.acceptance_records_sha256):
            _digest(value)

    def digest(self) -> str:
        return canonical_digest({"schema": "tree-provenance/1", **asdict(self)})


@dataclass(frozen=True, slots=True)
class TreePathReceipt:
    tree_sha256: str
    node_path: str
    predicate_trace: tuple[tuple[str, int, int | None, str], ...]
    mask: int
    status: str
    owner_leaf: str | None
    receipt_digest: str

    @classmethod
    def create(cls, compiled: CompiledTree, decision: RouteDecision,
               owner_leaf: str | None = None) -> TreePathReceipt:
        if owner_leaf is not None and owner_leaf not in compiled.leaf_paths:
            raise ValueError("unknown maneuver owner")
        fields = dict(tree_sha256=compiled.tree_sha256, node_path=decision.path,
                      predicate_trace=decision.predicate_trace, mask=decision.mask,
                      status=decision.status, owner_leaf=owner_leaf)
        digest = canonical_digest({"schema": "tree-path/1", "bytecode": compiled.bytecode_sha256,
                                   "gamma_b_bp": decision.gamma_b_bp,
                                   "gamma_d_bp": decision.gamma_d_bp, **fields})
        return cls(**fields, receipt_digest=digest)

    def verify(self, compiled: CompiledTree, obs: dict, sign: int = 0, *,
               owner_leaf: str | None = None) -> None:
        """Replay from the causal snapshot and independently tracked owner."""
        if canonical_digest(compiled.bytecode) != compiled.bytecode_sha256:
            raise AssertionError("stale bytecode digest")
        expected = self.create(compiled, route(compiled, obs, sign), owner_leaf)
        # Python tuple equality would accept a Boolean in place of an integer.
        if canonical_digest(asdict(self)) != canonical_digest(asdict(expected)):
            raise AssertionError("tree path, inputs or maneuver owner differ from replay")


def summarize_smoke(row: dict) -> dict:
    """Audit prior binding and the first exact 16-sample 10 Hz window of a DEV shard."""
    run = row.get("run") or {}
    ticks = run.get("decisions") or []
    prior = run.get("prior_sha256")
    expected = ((row.get("seal") or {}).get("settings") or {}).get("prior_sha256")
    flags = set()
    if row.get("status") != "PASS":
        flags.add("failed_attempt")
    if not ticks:
        flags.add("no_decisions")
    if ("prior_sha256" not in run or prior != expected or
            prior is not None and (type(prior) is not str or not re.fullmatch("[0-9a-f]{64}", prior))):
        flags.add("missing_or_mismatched_prior_binding")
    if row.get("arm") == "G6" and prior is None:
        flags.add("no_G6_video_file")
    seen = set()
    last = -1
    first = None
    for tick in ticks:
        stamp = tick["observation"]["decision_ns"]
        if stamp <= last:
            flags.add("clock_order")
        last = stamp
        seen.add(stamp)
        if first is None and all(stamp - i * 100_000_000 in seen for i in range(16)):
            first = tick["frame"]
        receipt = tick["receipt"]
        if "prior_sha256" not in receipt or receipt["prior_sha256"] != prior:
            flags.add("receipt_prior_mismatch")
    launch = (run.get("timeline") or {}).get("launch_frame")
    if launch is not None and (first is None or first > launch):
        flags.add("launch_before_full_history")
    if first is None:
        flags.add("no_complete_clock_window")
    return {"first_full_clock_frame": first, "flags": sorted(flags)}
