"""Execution identity, independent proposal lineage and replayable tree paths."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
import re

from .contracts import _digest
from .lattice import GRID, GRID_V2, GRID_V3
from .receipts import canonical_digest
from .seal import PolicySeal
from .tree_compile import CompiledTree, GATES, GRID24, GRID28, GRID68, compile_tree
from .tree_identity import canonical_leaf_uid
from .tree_runtime import RouteDecision, route
from .tree_schema import FRONT, _version, build_json_schema, cuts_for_version


_LIBRARIES = {"v1": (GRID24, GRID), "v2": (GRID28, GRID_V2), "v3": (GRID68, GRID_V3)}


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
    compiled_bytecode_digest: str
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
        _digest(self.compiled_bytecode_digest)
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
                library_version=compiled.library_version, upgrade_v2=compiled.library_version == "v3"):
            raise ValueError("compiler output does not match the supplied tree")
        compiled.verify_identity()
        manifest = compute_source_manifest(root_dir)
        version = compiled.library_version
        actions = build_json_schema(version)["$defs"]["LeafActionSpec"]
        grid, _ = _LIBRARIES[version]
        return cls(
            tree_sha256=compiled.tree_sha256, bytecode_sha256=compiled.bytecode_sha256,
            compiled_bytecode_digest=compiled.compiled_bytecode_digest,
            compiler_sha256=sha256(Path(__file__).with_name("tree_compile.py").read_bytes()).hexdigest(),
            predicate_catalog_sha256=canonical_digest({"cuts": cuts_for_version(version),
                                                       "front": sorted(FRONT)}),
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
    cold_start_audit_sha256: str | None = None

    def __post_init__(self):
        if self.parent_sha256 is not None:
            _digest(self.parent_sha256)
        if self.cold_start_audit_sha256 is not None:
            _digest(self.cold_start_audit_sha256)
        for value in (self.proposal_sha256, self.evidence_sha256, self.acceptance_records_sha256):
            _digest(value)

    def digest(self) -> str:
        return canonical_digest({"schema": "tree-provenance/1", **asdict(self)})

    def with_cold_start_audit(self, decisions) -> TreeProvenanceSeal:
        """Only bind a successful audit of the recorded observation and feedback stream."""
        ticks = tuple(decisions)
        audit = audit_cold_start(ticks)
        if audit["flags"]:
            raise ValueError(f"cold-start audit failed {audit['flags']}")
        return replace(self, cold_start_audit_sha256=canonical_digest(
            {"schema": "hc-cold-start/1", "decisions": ticks, "audit": audit}))


@dataclass(frozen=True, slots=True)
class TreePathReceipt:
    tree_sha256: str
    compiled_bytecode_digest: str
    node_path: str
    leaf_path: str | None
    leaf_uid: str | None
    predicate_trace: tuple[tuple[str, int, int | None, str], ...]
    mask: int
    route_status: str
    owner_leaf: str | None
    selected_contract_id: str | None
    receipt_digest: str

    @property
    def status(self) -> str:
        return self.route_status

    @classmethod
    def create(cls, compiled: CompiledTree, decision: RouteDecision,
               owner_leaf: str | None = None,
               selected_contract_id: str | None = None) -> TreePathReceipt:
        compiled.verify_identity()
        masks = (decision.mask,)
        if owner_leaf is not None:
            # An ongoing maneuver may outlive the original route and occluder sign.
            masks = next((row[2][:3] for row in compiled.bytecode
                          if row[0] == "L" and row[1] == owner_leaf), ())
            if not any(masks):
                raise ValueError("maneuver owner must be a requesting leaf")
        if selected_contract_id is not None:
            _, contracts = _LIBRARIES[compiled.library_version]
            if not any(q.contract_id == selected_contract_id and any(m & (1 << i) for m in masks)
                       for i, q in enumerate(contracts[1:])):
                raise ValueError("selected contract outside leaf mask")
        leaf = None if decision.status == "UNKNOWN" else decision.path
        uid = None if leaf is None else canonical_leaf_uid(compiled.tree_sha256, leaf)
        fields = dict(tree_sha256=compiled.tree_sha256, node_path=decision.path,
                      compiled_bytecode_digest=compiled.compiled_bytecode_digest,
                      leaf_path=leaf, leaf_uid=uid, selected_contract_id=selected_contract_id,
                      predicate_trace=decision.predicate_trace, mask=decision.mask,
                      route_status=decision.status, owner_leaf=owner_leaf)
        digest = canonical_digest({"schema": "tree-path/2",
                                   "gamma_b_bp": decision.gamma_b_bp,
                                   "gamma_d_bp": decision.gamma_d_bp, **fields})
        return cls(**fields, receipt_digest=digest)

    def verify(self, compiled: CompiledTree, obs: dict, sign: int = 0, *,
               owner_leaf: str | None = None, selected_contract_id: str | None = None) -> None:
        """Additionally check maneuver state against the independent feedback log."""
        verify_tree_path_receipt(self, compiled, obs, sign)
        if (owner_leaf, selected_contract_id) != (self.owner_leaf, self.selected_contract_id):
            raise AssertionError("maneuver owner or selection differs from feedback")


def verify_tree_path_receipt(receipt: TreePathReceipt, compiled: CompiledTree,
                             snapshot: dict, occluder_sign: int = 0) -> bool:
    """Replay routing and verify the sealed maneuver against any recorded feedback.

    A feature-only snapshot establishes the route. Ownership and final contract
    selection can depend on earlier ticks and physical checks outside the router.
    """
    try:
        compiled.verify_identity()
        expected = TreePathReceipt.create(compiled, route(compiled, snapshot, occluder_sign),
                                          snapshot.get("owner_leaf", receipt.owner_leaf),
                                          snapshot.get("selected_contract_id", receipt.selected_contract_id))
        # Python tuple equality would accept a Boolean in place of an integer.
        if canonical_digest(asdict(receipt)) != canonical_digest(asdict(expected)):
            raise AssertionError("tree path or maneuver differs from replay")
    except (TypeError, ValueError) as exc:
        raise AssertionError("invalid compiled tree or path receipt") from exc
    return True


def audit_cold_start(decisions) -> dict:
    """Require 16 fresh 10 Hz front packets and affirmative worker telemetry.

    A packet carrying an empty view counts. A held view, another sensor or
    a decision clock alone cannot fill a slot. Recheck the window on each
    activation, including after a previously complete window has lapsed.
    """
    seen, front, flags = set(), set(), set()
    last = -1
    first_clock = first_ready = None
    for index, tick in enumerate(decisions):
        obs = tick.get("observation", tick)
        feedback = {**tick, **tick.get("receipt", {})}
        frame = tick.get("frame", index)
        stamp = obs.get("decision_ns")
        if type(stamp) is not int or stamp <= last:
            flags.add("clock_order")
            continue
        last = stamp
        seen.add(stamp)
        if any(p.get("sensor") == "front" and type(p.get("capture_ns")) is int
               and type(p.get("arrival_ns")) is int and p["capture_ns"] == p["arrival_ns"] == stamp
               for p in obs.get("packets", ())):
            front.add(stamp)
        window = {stamp - i * 100_000_000 for i in range(16)}
        if first_clock is None and window <= seen:
            first_clock = frame
        count = feedback.get("history_valid_count")
        ready = (feedback.get("history_ready") is True and type(count) is int
                 and count >= 16 and window <= front)
        if ready:
            if first_ready is None:
                first_ready = frame
        else:
            if feedback.get("history_ready") is True:
                flags.add("unverified_history_ready")
            if (feedback.get("trigger_activate") or feedback.get("trigger_status") == "ACTIVATE"
                    or feedback.get("prior_active") or feedback.get("tree_active")
                    or feedback.get("route_status") == "REQUEST"
                    or feedback.get("selected_contract_id") is not None
                    or feedback.get("owner_leaf") is not None):
                flags.add("activation_before_full_history")
    if first_clock is None:
        flags.add("no_complete_clock_window")
    if first_ready is None:
        flags.add("no_verified_front_history")
    return {"first_full_clock_frame": first_clock, "first_history_ready_frame": first_ready,
            "flags": sorted(flags)}


def summarize_smoke(row: dict) -> dict:
    """Audit prior binding, actual sensor readiness and launch timing of a DEV shard."""
    run = row.get("run") or {}
    ticks = run.get("decisions") or []
    prior = run.get("prior_sha256")
    expected = ((row.get("seal") or {}).get("settings") or {}).get("prior_sha256")
    audit = audit_cold_start(ticks)
    flags = set(audit["flags"])
    if row.get("status") != "PASS":
        flags.add("failed_attempt")
    if not ticks:
        flags.add("no_decisions")
    if ("prior_sha256" not in run or prior != expected or
            prior is not None and (type(prior) is not str or not re.fullmatch("[0-9a-f]{64}", prior))):
        flags.add("missing_or_mismatched_prior_binding")
    if row.get("arm") == "G6" and prior is None:
        flags.add("no_G6_video_file")
    for tick in ticks:
        receipt = tick["receipt"]
        if "prior_sha256" not in receipt or receipt["prior_sha256"] != prior:
            flags.add("receipt_prior_mismatch")
    launch = (run.get("timeline") or {}).get("launch_frame")
    first = audit["first_history_ready_frame"]
    if launch is not None and (first is None or first > launch):
        flags.add("launch_before_full_history")
    return {**audit, "flags": sorted(flags)}
