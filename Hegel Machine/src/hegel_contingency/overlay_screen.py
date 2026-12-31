"""Standalone overlay evaluation with one frozen reference panel and isolated candidate arms."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
import json
from math import hypot, isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from types import MappingProxyType
from typing import NamedTuple

from . import dev_criticality_v1, dev_manifest_v2
from .canonical import canonical_digest
from .certification import (
    JOINT_95_CERT_ALLOCATION, REGIMES, DualReferenceEpisodeOutcome,
    IncrementalOverlayCertificationVerdict, PairedEpisodeOutcome,
    _verified_win, assignment_map_digest, certify_incremental_overlay_policy,
)
from .contact_adjudication import ContactProfile, deserialize_harm_atoms, extract_harm_atoms, is_impulse_vector_v44
from .contracts import _digest
from .firewall import assert_no_forbidden_eval_path
from .ipc_protocol import decode_msg, encode_msg, make_packet_digest
from .receipts import ActuationFIFOV4, PhysicalIdentityWitnessV44, compute_physical_evidence_digest_v44
from .tree_telemetry import observation_feedback_digest_v44, observation_feedback_v44
from .tree_promotion import (
    OVERLAY_PROTOCOL_V2_DIGEST, OVERLAY_PROTOCOL_V4_3_VERSION, OVERLAY_PROTOCOL_V4_4_VERSION,
    OVERLAY_PROTOCOL_V4_4_DIGEST, PRE_DIVERGENCE_PHYSX_TOLERANCE_V44,
    DevEpisodeOutcome, PromotionStatus, RetentionReport,
    compute_overlay_retention_report, qualify_standalone_overlay,
)

# Independent acquisition identities from the Turn 8 review contract, controls.
AUTHORITATIVE_ORIGINAL_COMMIT = "56640365092962653c94c3543c0d32d265651bee"
AUTHORITATIVE_V2_WIRING_COMMIT = "693b47ce7c0f3561c8d59f8a45c72bae1812921e"
PIN = AUTHORITATIVE_ORIGINAL_COMMIT
AUTHORITATIVE_5664036_ENTRANTS = MappingProxyType({
    "empty_v3_T1": MappingProxyType(dict(
        tree_sha256="ad2924638c98ac4b4ef092151890b067e9fd5cf168dc0c9ffcfa947df0511fa8",
        leaf_support_sha256="d17812bfb5d26f6a9baee77d27a4a8a8282d537d4c85788f378f00977d30e25f",
        original_policy_seal="c1084733f6da97480ddf35e91a4d9098280a210a6de9cdbcc1129de8c3e4020b")),
    "video_v3_cand0": MappingProxyType(dict(
        tree_sha256="1a8dad20ef8c6a791d0da3969935970fa3615b3e1076d8759784789cd61bef51",
        leaf_support_sha256="964749384615e1b7508a5b05e43fc7d25897fe8c0ab83510b9020bedb5529d95",
        original_policy_seal="5d484c413888c1d8af2d14c3b2e0479383294eb01e1e199e9da92e0ebc076096")),
    "empty_v3_cand1": MappingProxyType(dict(
        tree_sha256="8c76a88a400f6b7d3e0d1b71326894ca1fdc9ad83cfb32ce10f0f7f54e7c0738",
        leaf_support_sha256="e37a35d3ebbb23f4afdd42c0d939766a988bc13337a5aab6e47a9770c8192f65",
        original_policy_seal="3669938f4c4e19c5378f31259cd18b7205fe4f02456f673702bc4a94af943fbb")),
})
AUTHORITATIVE_5664036_COMPARATORS = MappingProxyType({
    "B0": "d970289122b67183340cfe458f45a395b2f90f5a9c6de42ae05ae56477c6d18a",
    "B0_emg": "05af918e2f882390b48814d2d24efd85975b08bd36eaba765e4783ce35706d9f",
    "B5": "dc3e428f0d17be21903316a20bf438b179eeb717af9551e334f6916791b4cee5",
})
FROZEN_CRITICALITY_EXCLUSIONS = frozenset((*range(16, 20), *range(52, 56), *range(72, 76)))
ENTRANTS = ("empty_v3_T1", "video_v3_cand0", "empty_v3_cand1")
COMPARATORS = ("B0", "B0_emg", "B5")
TREE = "HEGEL_TREE"
ARMS = frozenset((*COMPARATORS, TREE))
STAGE_CELLS = dict(discover=192, dev_criticality=336, selection=64, unopened_confirmation=240,
                   replication_sealed=192, certification=2400)
PROJECT = Path(__file__).resolve().parents[2]


def _scripts():
    directory = str(PROJECT / "scripts/hegel_contingency")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import run_v4_online_hegel_loop as loop
    return loop


def read_document(value):
    if isinstance(value, (str, Path)):
        assert_no_forbidden_eval_path(value)
        return decode_msg(Path(value).read_bytes())
    return value


_PACKAGE = Path("src/hegel_contingency")
_RUNNER = "run_carla_dev12_matrix.py"
_FIXTURE = "run_carla_8fixtures.py"
_SCRIPTS = tuple(Path("scripts/hegel_contingency") / name for name in (_RUNNER, _FIXTURE))
_EVALUATOR = frozenset({"cert_cohort_adapter.py", "certification.py", "receipts.py",
                        "contact_adjudication.py", "tree_promotion.py", "overlay_screen.py", _RUNNER})


def _project(repo_root):
    root = Path(repo_root).resolve()
    return root / "Hegel Machine" if (root / "Hegel Machine").is_dir() else root


def _git(project, *args, data=None):
    return subprocess.check_output(["git", *args], cwd=project, input=data)


def _source_bytes(project, commit, *, include_native=False):
    """Match policy_seal's package-relative keys and its two extra script keys."""
    suffixes = (".py", ".json")
    if include_native:
        suffixes += (".c", ".h", ".cpp", ".hpp", ".pyx")
    if commit is None:
        files = {p.relative_to(project): p.read_bytes() for p in (project / _PACKAGE).rglob("*")
                 if p.suffix in suffixes and p.is_file()}
        files.update({p: (project / p).read_bytes() for p in _SCRIPTS})
    else:
        if not re.fullmatch(r"[0-9a-f]{7,40}|HEAD", commit):
            raise ValueError("expected a git revision")
        tree = _git(project, "ls-tree", "-rz", commit, "--", _PACKAGE, *_SCRIPTS)
        blobs = []
        for entry in tree.split(b"\0"):
            if entry:
                metadata, name = entry.split(b"\t", 1)
                path = Path(name.decode())
                if path.suffix in suffixes:
                    blobs.append((path, metadata.split()[-1]))
        stream = BytesIO(_git(project, "cat-file", "--batch", data=b"".join(k + b"\n" for _, k in blobs)))
        files = {}
        for path, blob in blobs:
            key, kind, size = stream.readline().split()
            files[path] = stream.read(int(size))
            if key != blob or kind != b"blob" or stream.read(1) != b"\n":
                raise ValueError("invalid pinned source object")
    sources = {p.relative_to(_PACKAGE).as_posix(): data for p, data in files.items() if _PACKAGE in p.parents}
    for path in _SCRIPTS:
        sources[("scripts/" if path.name in sources else "") + path.name] = files[path]
    return sources


def _hashes(sources):
    return {k: sha256(v).hexdigest() for k, v in sorted(sources.items())}


def source_hashes_at(repo_root, commit):
    return _hashes(_source_bytes(_project(repo_root), commit, include_native=True))


def _runtime_digest(hashes):
    # At the evaluated pin, lattice.py owns lane verification and contingency_arms.py
    # owns emergency control. Include every other immutable package source too.
    required = {"contingency_arms.py", "lattice.py", "tree_compile.py", "tree_schema.py",
                "tree_telemetry.py", "tree_runtime.py", "guard.py", "tree_guard.py", "contracts.py",
                "ipc_protocol.py", "collision_log.py", _FIXTURE}
    if not required <= hashes.keys():
        raise ValueError("incomplete runtime dependency evidence")
    return make_packet_digest({k: v for k, v in hashes.items() if k not in _EVALUATOR})


def compute_runtime_dependency_digest(repo_root):
    return _runtime_digest(source_hashes_at(repo_root, None))


def compute_runtime_dependency_digest_v3(repo_root):
    """Bind all package and runner sources and the backend actually executing them."""
    from ._native_kernel import get_native_backend_seal
    from .native_attestation_v3 import _runtime_sources_v3

    return make_packet_digest(dict(sources=_runtime_sources_v3(repo_root),
                                   native_backend=get_native_backend_seal()))


def _execution_nodes(source):
    """Protect existing implementation bodies, classes and rollout constants."""
    offline = {"_couple", "_load_panels", "_paired_outcome", "aggregate_jsonl", "_v2_manifest",
               "iter_jsonl", "_completed", "_discarded_retry_attempt",
               "_stage_regimes", "_matrix_parser", "_run_cli", "main", "EpisodeCouplingOutcome"}
    nodes = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
            if name in offline:
                continue
            if name == "_collect_matrix":
                # Manifest and seal preflight run before this exact boundary.
                connect = ast.dump(ast.parse("carla, client, versions = _connect(args)").body[0])
                start = next((i for i, stmt in enumerate(node.body) if ast.dump(stmt) == connect), None)
                if start is None:
                    raise ValueError("missing matrix rollout boundary")
                node.body = node.body[start:]
                # The sole permitted change after _connect is redacting the
                # final safety label. Compare every other statement verbatim.
                logged = ast.parse('if args.partition in SEALED_STAGES:\n'
                                   '    print(name, row["status"], flush=True)\n'
                                   'else:\n'
                                   '    print(name, row["status"], "safe=%s%s" % (row["safe"], suffix), flush=True)').body[0]
                for block in ast.walk(node):
                    if (isinstance(block, ast.Try) and block.finalbody
                            and ast.dump(block.finalbody[-1]) == ast.dump(logged)):
                        block.finalbody[-1] = logged.orelse[0]
        elif isinstance(node, ast.Assign):
            name = ast.dump(node.targets[0])
        else:
            continue
        if name in nodes:
            raise ValueError("duplicate matrix execution definition")
        nodes[name] = ast.dump(node)
    return nodes


def execution_equivalence(repo_root, old_commit=PIN, new_commit=None):
    """Verify the v2 pin against HEAD and local files, or against a historical Git tree."""
    if old_commit != PIN:
        raise ValueError("expected the registered evaluated commit")
    project = _project(repo_root)
    before = _source_bytes(project, old_commit)
    if new_commit is None:
        head = _git(project, "rev-parse", "HEAD").decode().strip()
        current = _source_bytes(project, None)
        candidates = (_source_bytes(project, head), current)
    else:
        if not isinstance(new_commit, str) or not re.fullmatch("[0-9a-f]{7,40}", new_commit):
            raise ValueError("expected a git commit SHA")
        try:
            head = _git(project, "rev-parse", "--verify", new_commit + "^{commit}").decode().strip()
        except subprocess.CalledProcessError as exc:
            raise ValueError("expected a git commit SHA") from exc
        current = _source_bytes(project, head)
        candidates = (current,)
    old, new = _hashes(before), _hashes(current)
    runtime = _runtime_digest(old)
    # CommandReceipt and TickReceipt share a module with the evaluator-only
    # coupling outcome, so compare those execution definitions independently.
    protected = {k: _execution_nodes(before[k]) for k in (_RUNNER, "receipts.py")}
    for sources in candidates:
        if _runtime_digest(_hashes(sources)) != runtime:
            raise ValueError("runtime dependency drift since evaluated pin")
        for filename, definitions in protected.items():
            actual = _execution_nodes(sources[filename])
            for key, code in definitions.items():
                if actual.get(key) != code:
                    raise ValueError(f"execution drift in {filename} {key}")
    changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    return dict(old_commit=old_commit, new_commit=head, changed_source_files=changed,
                runtime_dependency_digest=runtime, old_sources=old, new_sources=new)


def _normalize_draft(data):
    """Translate the review layout only once the final protocol is pinned."""
    controls, gates = data["controls"], data["common_gates"]
    prospective, selection = data["prospective_certification"], data["selection"]
    locked = data["before_selection"]
    if (controls["support_refit"] is not False or controls["learned_runtime_residual"] is not False
            or controls["guard"] != "CALIBRATED_GUARD" or controls["canonical_B5"] != "v2+legacy"
            or prospective["harm_limit_each"] != .05 or prospective["separate_exposure"]["cap"] != .25
            or prospective["separate_exposure"]["coupling_guaranteed_by_design"] is not False
            or prospective["min_net_credited_E_of_480"] != 120 or prospective["observed_harm_allowed"] != 0
            or prospective["initial_primary"] != 120 or prospective["ordered_reserves"] != 11
            or selection["automatic_stage3"] is not False or selection["B5_threshold_enabled"] is not False
            or selection["B5_required"] is not True or selection["winner_count_if_passed"] != 1
            or gates["legal_N_R_fraction"] != 1 or gates["incremental_harm_atoms"] != 0
            or gates["extra_native_harm_atoms"] != 0 or controls["timing"] != "exogenous"):
        raise ValueError("altered review thresholds")
    fields = dict(entrants=controls["three_frozen_entrants"],
                  comparator_seals=controls["original_comparator_seals"], preset=prospective["preset"],
                  harm_confidence=prospective["confidence_harm_each"],
                  efficacy_confidence=prospective["confidence_efficacy"],
                  exposure_confidence=prospective["separate_exposure"]["confidence"],
                  eps_n=gates["c_n_max"], eps_r=gates["c_r_max"],
                  protocol_digest=locked["final_protocol_sha256"])
    if any(data.get(key, value) != value for key, value in fields.items()):
        raise ValueError("conflicting review registration fields")
    data.update(fields)


_RECEIPT_DIGESTS = (
    "final_protocol_sha256", "freeze_and_test_receipts_digest",
    "launcher_environment_and_observation_schema_digest", "runtime_equivalence_and_DEV_readjudication_digest",
    "synthetic_end_to_end_CLI_and_release_test_digest",
    "predeclared_stage3_confirmation_and_replication_stop_rules_digest",
)
_ACQUISITION = "new_seals_and_six_old_to_new_mappings_or_unchanged_acquisition_pin"


def _check_receipts(data):
    if data["status"] != "LOCKED_FOR_SELECTION":
        raise ValueError("registration is not locked for Selection")
    receipts = data["before_selection"]
    for key in _RECEIPT_DIGESTS:
        _digest(receipts[key])
    pins = receipts["stage_specific_manifest_digests"]
    acquisition = receipts[_ACQUISITION]
    if (not re.fullmatch("[0-9a-f]{40}", receipts["wiring_commit"]) or receipts["wiring_commit"] == "0"*40
            or receipts["final_protocol_sha256"] != OVERLAY_PROTOCOL_V2_DIGEST
            or not isinstance(pins, dict) or "selection" not in pins
            or data.get("stage_specific_manifest_digests", pins) != pins):
        raise ValueError("incomplete or conflicting before_selection receipts")
    for digest in pins.values():
        _digest(digest)
    if "seal_migration" in data:
        _digest(acquisition)
        if acquisition != canonical_digest(data["seal_migration"]):
            raise ValueError("acquisition receipt differs from the seal migration")
        unchanged = None
    else:
        if acquisition != AUTHORITATIVE_ORIGINAL_COMMIT:
            raise ValueError("missing original acquisition pin")
        unchanged = acquisition
    if any(source.get("unchanged_acquisition_pin", unchanged) != unchanged for source in (data, receipts)):
        raise ValueError("expected either the unchanged acquisition pin or a seal migration")


def validate_overlay_registration(registration, *, allow_synthetic_identities=False):
    """Bind both original and active identities before inspecting any outcomes."""

    registration = read_document(registration)
    if not isinstance(registration, dict):
        raise ValueError("expected an overlay registration object")
    data = deepcopy(registration)
    try:
        _check_receipts(data)
        if data["schema"] == "turn8-review-contract-draft/1":
            _normalize_draft(data)
        elif data["schema"] != "turn8-overlay-registration/1":
            raise ValueError("invalid overlay registration schema")
        required = dict(preset="joint_95", harm_confidence=.995, efficacy_confidence=.975,
                        exposure_confidence=.95, eps_n=.05, eps_r=.05, protocol_digest=OVERLAY_PROTOCOL_V2_DIGEST)
        if (any(data.get(k) != v for k, v in required.items())
                or data.get("automatic_stage3", False) is not False
                or data.get("cert_allocation", "joint_95") != "joint_95"
                or data.get("harm_limit_each", .05) != .05
                or data.get("min_b5_retention", .70) != .70 or data.get("max_exposure_harm", .25) != .25
                or data.get("retention_contract", "option_b") != "option_b"):
            raise ValueError("altered overlay protocol, confidence allocation or threshold")
        entrants, comparators = data["entrants"], data["comparator_seals"]
        if set(entrants) != set(ENTRANTS) or set(comparators) != set(COMPARATORS):
            raise ValueError("expected three frozen entrants and all three comparator seals")
        if allow_synthetic_identities is not True and (
                comparators != AUTHORITATIVE_5664036_COMPARATORS or any(
                    entrants[name][k] != v for name, identity in AUTHORITATIVE_5664036_ENTRANTS.items()
                    for k, v in identity.items())):
            raise ValueError("unregistered original policy identity at 566403650")
        original = dict(comparators)
        for name, policy in entrants.items():
            _digest(policy["tree_sha256"])
            _digest(policy["leaf_support_sha256"])
            original[name] = policy["original_policy_seal"]
        for digest in original.values():
            _digest(digest)
        if len(set(original.values())) != 6:
            raise ValueError("expected six distinct original policy seals")
        active = original.copy()
        if "seal_migration" in data:
            table = data["seal_migration"]
            if set(table) != set(original):
                raise ValueError("seal migration must cover all six policies")
            proof = execution_equivalence(PROJECT)
            if proof["runtime_dependency_digest"] != compute_runtime_dependency_digest(PROJECT):
                raise ValueError("runtime dependency mismatch")
            schema = proof["new_sources"]["ipc_protocol.py"]
            for name, row in table.items():
                if (row["new_commit"] != data["before_selection"]["wiring_commit"]
                        or row["observation_schema_digest"] != schema
                        or row["old_policy_seal"] != original[name] or row["new_policy_seal"] == original[name] or any(
                        row[key] != proof[key] for key in _PROOF_FIELDS)):
                    raise ValueError("inconsistent seal migration or runtime proof")
                _digest(row["new_policy_seal"])
                active[name] = row["new_policy_seal"]
                reset, settings = row["worker_reset"], row["settings"]
                _digest(reset["settings_digest"])
                if (not reset["config"] or not settings
                        or row.get("settings_digest", reset["settings_digest"]) != reset["settings_digest"]):
                    raise ValueError("incomplete worker reset or settings")
                arm = name if name in COMPARATORS else TREE
                for side in ("old", "new"):
                    manifest = dict(code_commit=proof[side + "_commit"], sources=proof[side + "_sources"],
                                    settings=settings)
                    computed = _scripts().matrix._recorded_seal(arm, reset, manifest)
                    if computed.digest() != row[side + "_policy_seal"]:
                        raise ValueError("migration disagrees with worker reset")
                if name in entrants and any(settings[k] != entrants[name][k] or row.get(k, settings[k]) != settings[k]
                                            for k in ("tree_sha256", "leaf_support_sha256")):
                    raise ValueError("migration changes the frozen tree or support")
        if (len(set(active.values())) != 6 or data.get("active_seals", active) != active
                or any(p.get("active_policy_seal", active[n]) != active[n] for n, p in entrants.items())):
            raise ValueError("inconsistent active policy seals")
        data["active_seals"] = active
        return data
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("incomplete overlay registration") from exc


_PROOF_FIELDS = ("old_commit", "new_commit", "changed_source_files", "runtime_dependency_digest")


def migrate_policy_seals(archived, proof):
    """Replay both seal computations against the same recorded worker reset."""

    matrix = _scripts().matrix
    if set(archived) != set(COMPARATORS + ENTRANTS):
        raise ValueError("missing archived policy")
    table = {}
    for name, (run, manifest) in archived.items():
        if (manifest["code_commit"] != proof["old_commit"] or manifest["sources"] != proof["old_sources"]):
            raise ValueError("archived policy did not use the evaluated source pin")
        arm = name if name in COMPARATORS else "HEGEL_TREE"
        original = matrix._recorded_seal(arm, run, manifest).digest()
        migrated = dict(manifest, code_commit=proof["new_commit"], sources=proof["new_sources"])
        active = matrix._recorded_seal(arm, run, migrated).digest()
        settings = manifest["settings"]
        table[name] = dict(
            {key: proof[key] for key in _PROOF_FIELDS},
            old_policy_seal=original, new_policy_seal=active,
            tree_sha256=settings.get("tree_sha256"), tree_file_sha256=settings.get("tree_file_sha256"),
            leaf_support_sha256=settings.get("leaf_support_sha256"), prior_sha256=settings.get("prior_sha256"),
            settings_digest=run.get("settings_digest"), settings=settings, worker_reset=run,
            observation_schema_digest=proof["new_sources"]["ipc_protocol.py"],
            carla_versions=run.get("versions"))
    return table


def verify_support(entry, paths):
    """Compile the actual tree and load calibrated guards for every actuating leaf."""
    from . import tree_guard, tree_schema
    from .tree_compile import compile_tree

    if not paths or len(paths) != 2:
        raise ValueError("missing tree or leaf support")
    tree_path, support_path = map(Path, paths)
    for path in (tree_path, support_path):
        assert_no_forbidden_eval_path(path)
    raw, support_bytes = tree_path.read_bytes(), support_path.read_bytes()
    tree, support = tree_schema.parse(raw), decode_msg(support_bytes)
    compiled = compile_tree(tree, library_version="v3", upgrade_v2=True)
    if (compiled.tree_sha256 != entry["tree_sha256"]
            or sha256(support_bytes).hexdigest() != entry["leaf_support_sha256"]):
        raise ValueError("tree or support digest mismatch")
    guards = tree_guard.load_leaf_guards(compiled, support)
    for row in compiled.bytecode:
        if row[0] == "L" and any(row[2][:3]):
            leaf = support["leaves"].get(row[1], {})
            if leaf.get("status") != "ACTIVE_ELIGIBLE" or not guards or row[1] not in guards:
                raise ValueError("unsupported active leaf")
    return dict(tree_sha256=compiled.tree_sha256, tree_file_sha256=sha256(raw).hexdigest(),
                support_digest=entry["leaf_support_sha256"], leaf_support_digest=canonical_digest(support),
                compiled_bytecode_digest=compiled.compiled_bytecode_digest, authority_mode="CALIBRATED_GUARD")


def _paths(value):
    if isinstance(value, Mapping):
        if set(value) != set(COMPARATORS):
            raise ValueError("expected all comparator shards")
        return [path for name in COMPARATORS for path in _paths(value[name])]
    return [value] if isinstance(value, (str, Path)) else list(value)


def _check_stage_line(line, stage):
    # Check stamps before decoding trajectories from a mixed holdout file.
    if r"\u" in line:
        line = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), line)
    if set(re.findall(r'"partition"\s*:\s*"([^"]*)"', line)) != {stage}:
        raise ValueError("mixed or missing partition stamp")


_DIRECT_PAIRS = {
    "native_to_emergency": ("B0", "B0_emg"),
    "native_to_candidate": ("B0", TREE),
    "emergency_to_candidate": ("B0_emg", TREE),
    "native_to_b5": ("B0", "B5"),
    "parent_to_candidate": ("parent", TREE),
}


def _direct_pairs(panels, expected, arms):
    """Count missing edges even when an entire manifest cell is absent."""
    matrix = _scripts().matrix
    pairs = {}
    for name, (left, right) in _DIRECT_PAIRS.items():
        if left not in arms or right not in arms:
            continue
        receipts = pairs[name] = {}
        for key in sorted(expected):
            panel = panels.get(key, {})
            a, b = panel.get(left), panel.get(right)
            receipts["/".join(key)] = (matrix._couple(a, b.copy())
                                         if a and b and a.get("trace") and b.get("trace") else None)
    return pairs


class InvalidAttemptHistoryV4(ValueError):
    """Preserve the complete audit even when no cell can earn credit."""

    def __init__(self, reason, inventory):
        super().__init__(reason)
        self.attempt_inventory = inventory
        self.attempt_inventory_digest = canonical_digest(inventory)


MAX_INFRA_RETRIES_V44 = 2
MAX_STARTUP_DISCARDS_V44 = 8
MAX_PRE_DIVERGENCE_PHYSX_RETRIES_V44 = 16


def _check_attempt_v44(matrix, item, pins):
    """Check the retained two-sided producer receipt without consulting raw trajectories."""
    uid = item["attempt_uid"]
    checkpoint = item["checkpoint"]
    if (not isinstance(checkpoint, Mapping) or not matrix._verified_checkpoint_v44(checkpoint)
            or checkpoint["attempt_uid"] != uid):
        raise ValueError("missing or invalid v4/4 checkpoint")
    frame = checkpoint["last_confirmed_frame"]
    watermarks = checkpoint["callback_watermarks"]
    if any(watermarks[k] != frame for k in ("ego_collisions_drained_frame", "scene_contacts_drained_frame")):
        raise ValueError("incomplete callback drainage")
    fields = ("attempt_uid", "root_id", "regime", "attempt_index", "previous_attempt_uid", "parent_attempt_uid")
    for event, record in (("START", item["start"]), ("FINISH", item["finish"])):
        if (record["schema"] != "attempt-manifest-v4/4" or record["event_type"] != event
                or not record.get("timestamp_utc")
                or type(record["total_attempts_recorded"]) is not int or record["total_attempts_recorded"] < 1
                or record["sha256"] != canonical_digest({k: v for k, v in record.items() if k != "sha256"})
                or record["arm"] not in (item["arm"], item["arm"] if item["arm"] in COMPARATORS else TREE)
                or record["cell"] != [item["root_id"], item["regime"], record["arm"]]
                or any(record[k] != item[k] for k in fields)
                or any(record[k] != v or item[k] != v for k, v in pins.items())):
            raise ValueError("invalid v4/4 START or FINISH")
    finish = item["finish"]
    if matrix._event_timestamp_v44(item["start"]) > matrix._event_timestamp_v44(finish):
        raise ValueError("reversed v4/4 producer timestamps")
    _digest(finish["checkpoint_chain_digest"])
    if (any(finish[k] != item[k] for k in ("status", "attempt_class", "row_digest", "unobserved_final_rpc_effect"))
            or finish["checkpoint_digest"] != checkpoint["sha256"]
            or any(item["start"][k] != finish[k] for k in ("arm", "total_attempts_recorded", "telemetry_dir"))):
        raise ValueError("v4/4 FINISH disagrees with attempt")
    _digest(item["row_digest"])
    if item["unobserved_final_rpc_effect"] is not False:
        raise ValueError("UNOBSERVED_FINAL_RPC_EFFECT")
    if "run" in item:
        raise ValueError("unexpected raw trajectory in v4/4 inventory")
    matrix._timeout_evidence_v44(item, finish)
    contacts = checkpoint["observed_contacts"]
    for field, channel in (("collisions", "ego"), ("raw_scene_callbacks", "scene")):
        if type(item[field]) is not int or item[field] != sum(e[1] == channel for e in contacts):
            raise ValueError("v4/4 attempt contact count mismatch")
    # Known roles identify one actor each. Only an external role can conceal
    # multiple actor IDs at the same frame and ordered pair of roles.
    groups = [(t, a, b) for t, channel, a, b, _ in contacts if channel == "scene"]
    known = {group for group in groups if "external" not in group[1:]}
    external = [group for group in groups if "external" in group[1:]]
    if (type(item["scene_contacts"]) is not int
            or not len(known) + len(set(external)) <= item["scene_contacts"] <= len(known) + len(external)):
        raise ValueError("v4/4 grouped scene contact count mismatch")
    label = item["attempt_class"]
    if item["status"] == "PASS":
        if label != "PASS" or frame <= 0 or type(item.get("rescue_eligible", True)) is not bool:
            raise ValueError("invalid v4/4 PASS")
        _digest(item.get("applied_without_gear_digest"))
        _digest(item.get("observation_feedback_digest"))
    elif item["status"] == "DISCARDED":
        if label == "STARTUP_BEFORE_EXPOSURE":
            matrix._validate_startup_discard_v44(item, finish)
        elif label == matrix._PRE_DIV_CLASS_V44:
            matrix._validate_pre_divergence_discard_v44(item, finish)
        else:
            raise ValueError("unknown v4/4 discard class")
    elif item["status"] == "FAIL":
        matrix._validate_infra_failure_v44(item)
    else:
        raise ValueError("unknown v4/4 attempt status")


def verify_attempt_contacts_v44(arm, attempt):
    """Bind absolute compact scene clocks and relative ego events to the durable checkpoint."""
    checkpoint = attempt["checkpoint"]
    events = checkpoint["observed_contacts"]
    _digest(arm.get("observation_feedback_digest"))
    if (checkpoint["last_confirmed_frame"] != arm["ticks"]
            or any(not is_impulse_vector_v44(hit[4]) for hit in events)
            or any(checkpoint[k] != arm.get(k) for k in ("applied_commands_digest", "actor_states_digest"))
            or "finish" in attempt and (
                arm.get("applied_without_gear_digest") != attempt.get("applied_without_gear_digest")
                or arm["observation_feedback_digest"] != attempt.get("observation_feedback_digest")
                or _compact_non_gear_digest_v44(arm) != attempt.get("compact_non_gear_digest"))
            or canonical_digest(events) != arm.get("physical_callbacks_digest")
            or events != _endpoint_callbacks_v44(arm)):
        raise ValueError("changed v4/4 compact physical commitments")


def _check_compact_mode_v44(arm, *, archived=False):
    if archived is True:
        if arm.get("diagnostic_only") is not True or arm.get("archived_scene_sensor_coverage") != ["rear"]:
            raise ValueError("missing archived diagnostic coverage")
    elif (archived is not False or arm.get("diagnostic_only", False) is not False
          or "archived_scene_sensor_coverage" in arm):
        raise ValueError("archived diagnostic arm in live v4/4 evidence")


def _missing_actor_roles_v44(arm):
    """The terminal clock binds each missing local ID to an ego contact."""
    missing = arm.get("missing_actor_ids", [])
    if not isinstance(missing, list) or any(type(i) is not int for i in missing):
        raise ValueError("invalid missing actor IDs")
    roles = {}
    if missing:
        profile = arm["contact_profile"]
        if isinstance(profile, Mapping):
            profile = ContactProfile.from_dict(profile)
        for _, role, actor, _ in profile.raw_events or ():
            if actor in missing and (role == "external" or roles.setdefault(actor, role) != role):
                raise ValueError("ambiguous missing actor role")
    normalized = sorted(roles.values())
    if (sorted(roles) != missing or len(set(normalized)) != len(missing)
            or arm.get("missing_actor_roles", normalized) != normalized):
        raise ValueError("inconsistent missing actor roles")
    return normalized


def _endpoint_callbacks_v44(arm, *, archived=False):
    """Reconcile a standalone arm's expanded impulses with both contact clocks."""
    _check_compact_mode_v44(arm, archived=archived)
    events = arm.get("physical_callbacks", [])
    profile = arm["contact_profile"]
    if isinstance(profile, Mapping):
        profile = ContactProfile.from_dict(profile)
    if (profile.raw_events is None or any(actor == arm.get("ego_actor_id") for _, _, actor, _ in profile.raw_events)
            or canonical_digest(events) != arm["physical_callbacks_digest"]
            or profile.first_tick is not None and profile.followup_ticks != max(0, arm["ticks"] - profile.first_tick - 1)
            or events != sorted(events)):
        raise ValueError("changed v4/4 compact physical callbacks")
    ego, scene = Counter(), []
    for tick, channel, actor, other, vector in events:
        if (type(tick) is not int or not 0 <= tick <= arm["ticks"]
                or channel not in ("ego", "scene") or (channel == "ego") != (actor == "ego")
                or not is_impulse_vector_v44(vector) and not (archived and len(vector) <= 1)):
            raise ValueError("invalid v4/4 endpoint callback")
        if channel == "ego":
            ego[tick, other, hypot(*vector) if vector else None] += 1
        else:
            scene.append([arm["observation_start_frame"] + tick, actor, other])
    if (ego != Counter((tick, role, norm) for tick, role, _, norm in profile.raw_events)
            or scene != arm.get("scene_contact_events", [])):
        raise ValueError("changed v4/4 compact callback chronology")
    return events


def _verify_attempt_order_v44(matrix, inventory):
    """Equal UTC timestamps must still admit a sequential order across all producers."""
    by_uid = {item["attempt_uid"]: item for item in inventory}
    shards = defaultdict(dict)
    directories = {}
    for item in inventory:
        first, start = item["manifest_first_uid"], item["start"]
        index, directory = start["total_attempts_recorded"], start["telemetry_dir"]
        if (first not in by_uid or directory != by_uid[first]["start"]["telemetry_dir"]
                or directory is not None and (type(directory) is not str or not directory
                                              or directories.setdefault(directory, first) != first)
                or index in shards[first]):
            raise ValueError("invalid v4/4 producer shard or position")
        matrix._verify_producer_uid_v44(first, by_uid[first]["start"], start, item["finish"])
        shards[first][index] = item["attempt_uid"]
    if any(shard.get(1) != uid or max(shard) != len(shard) for uid, shard in shards.items()):
        raise ValueError("invalid v4/4 producer sequence")

    successors = defaultdict(list)
    indegree = {}
    for item in inventory:
        uid = item["attempt_uid"]
        first, start = item["manifest_first_uid"], item["start"]
        parent = item["parent_attempt_uid"]
        if parent is not None and by_uid[parent]["manifest_first_uid"] != first:
            raise ValueError("v4/4 attempt parent belongs to another producer shard")
        parents = {shards[first].get(start["total_attempts_recorded"] - 1),
                   parent, item.get("pre_divergence_ref_attempt_uid")} - {None}
        indegree[uid] = len(parents)
        for parent in parents:
            if matrix._event_timestamp_v44(by_uid[parent]["finish"]) > matrix._event_timestamp_v44(start):
                raise ValueError("reversed v4/4 producer timestamps")
            successors[parent].append(uid)
    ready = deque(uid for uid, count in indegree.items() if not count)
    visited = 0
    while ready:
        visited += 1
        for child in successors[ready.popleft()]:
            indegree[child] -= 1
            if not indegree[child]:
                ready.append(child)
    if visited < len(indegree):
        raise ValueError("cyclic v4/4 attempt or pre-divergence reference order")


def _verify_pre_divergence_references_v44(matrix, inventory, accepted):
    discards = [item for item in inventory if item["attempt_class"] == matrix._PRE_DIV_CLASS_V44]
    cited = defaultdict(set)
    for item in discards:
        arm, uid = item["pre_divergence_ref_arm"], item["pre_divergence_ref_attempt_uid"]
        ref = accepted.get((item["root_id"], item["regime"], arm))
        if ref is None or ref["attempt_uid"] != uid or arm == item["arm"]:
            raise ValueError("invalid v4/4 pre-divergence PASS reference")
        start, finish = item["start"], ref["finish"]
        if (matrix._event_timestamp_v44(finish) > matrix._event_timestamp_v44(start)
                or ref["manifest_first_uid"] == item["manifest_first_uid"]
                and finish["total_attempts_recorded"] >= start["total_attempts_recorded"]):
            raise ValueError("v4/4 pre-divergence PASS reference did not precede discard")
        tick = item["pre_divergence_mismatch_tick"]
        checkpoint = ref["checkpoint"]
        if (checkpoint["last_confirmed_frame"] <= tick
                or any(event[0] <= tick for event in checkpoint["observed_contacts"])):
            raise ValueError("v4/4 pre-divergence reference ended or had contact through mismatch")
        # The discard checkpoint is verified at precisely the mismatch tick.
        proof = dict(prefix_digest=item["pre_divergence_prefix_digest"],
                     applied_commands_prefix_digest=item["checkpoint"]["applied_commands_digest"],
                     obs_digest=item["pre_divergence_ref_obs_digest"])
        if ref.get("referenced_prefix_digests", {}).get(str(tick)) != proof:
            raise ValueError("invalid v4/4 pre-divergence observation or control prefix")
        cited[uid].add(str(tick))
    for ref in inventory:
        if set(ref.get("referenced_prefix_digests", {})) != cited.get(ref["attempt_uid"], set()):
            raise ValueError("uncited v4/4 pre-divergence commitments")


def _verify_inventory_prefixes_v44(inventory, episodes=None):
    """Bind actor, command and gear-free commitments across the entire receipt."""
    proofs, commands, projections = {}, {}, {}
    for item in inventory:
        final = item["checkpoint"]

        def bind(field, frame, digest):
            key = field, final["last_confirmed_frame"], final[field], frame
            if proofs.setdefault(key, digest) != digest:
                raise ValueError(f"contradictory v4/4 PASS {field} at the same frame")

        recovered = item["recovered_prefixes"] if item["status"] == "PASS" else {}
        for checkpoint in (final, *recovered.values()):
            frame = checkpoint["last_confirmed_frame"]
            key = frame, checkpoint["actor_states_digest"]
            applied = checkpoint["applied_commands_digest"]
            if commands.setdefault(key, applied) != applied:
                raise ValueError("contradictory v4/4 applied commands for actor states at the same frame")
            for field in ("applied_commands_digest", "actor_states_digest"):
                bind(field, frame, checkpoint[field])
        # Each reference also equals its discard checkpoint by
        # _verify_pre_divergence_references_v44. Bind it to every recovery
        # of the named PASS and of any equal complete command tape.
        for frame, reference in item.get("referenced_prefix_digests", {}).items():
            bind("applied_commands_digest", int(frame), reference["applied_commands_prefix_digest"])

        if item["status"] == "PASS":
            # Identical command tapes have one projection without gear, even
            # across roots or regimes that never have a direct comparison.
            end = final["last_confirmed_frame"]
            tape = end, final["applied_commands_digest"]
            shared = projections.setdefault(tape, {})
            terminal = "compact_non_gear_prefixes", str(end)
            digest = item["applied_without_gear_digest"]
            if shared.setdefault(terminal, digest) != digest:
                raise ValueError("inconsistent applied_without_gear_digest for equal command tapes")
            if episodes is not None:
                key = f"{item['root_id']}/{item['regime']}/exogenous"
                arm = episodes[key]["arms"][item["arm"]]
                for field in ("compact_non_gear_prefixes", "compact_non_gear_ticks"):
                    for index, value in arm.get(field, {}).items():
                        if shared.setdefault((field, index), value) != value:
                            raise ValueError(f"inconsistent shared {field} at {index}")


def validate_attempt_inventory_v44(inventory, expected_cells, *, follower_cohort=None, protocol_pins=None,
                                   episodes=None):
    """Every logical cell must have its first complete PASS and all recovered prefixes."""
    matrix = _scripts().matrix
    pins = dict(protocol_version=OVERLAY_PROTOCOL_V4_4_VERSION, protocol_digest=OVERLAY_PROTOCOL_V4_4_DIGEST,
                registration_digest=None)
    if protocol_pins is not None:
        if any(protocol_pins[k] != pins[k] for k in ("protocol_version", "protocol_digest")):
            raise ValueError("invalid v4/4 attempt pins")
        pins["registration_digest"] = protocol_pins["registration_digest"]
        if pins["registration_digest"] is not None:
            _digest(pins["registration_digest"])
    expected, accepted = set(expected_cells), {}
    if not isinstance(inventory, list) or not inventory or not expected:
        raise ValueError("MISSING_OR_ORPHAN_ATTEMPT")
    chains, previous_uid = defaultdict(list), ""
    try:
        for item in inventory:
            cell = item["root_id"], item["regime"], item["arm"]
            uid = item["attempt_uid"]
            if (cell not in expected or type(cell[0]) is not int or type(uid) is not str
                    or uid <= previous_uid or uid.strip() != uid or not uid.isprintable()
                    or type(item["attempt_index"]) is not int
                    or follower_cohort is not None and item["follower_cohort"] != follower_cohort):
                raise ValueError("invalid v4/4 cell, cohort or attempt identity")
            previous_uid = uid
            _check_attempt_v44(matrix, item, pins)
            chains[cell].append(item)
        for cell, chain in chains.items():
            chain.sort(key=lambda item: item["attempt_index"])
            counts = Counter(item["attempt_class"] for item in chain)
            if counts["STARTUP_BEFORE_EXPOSURE"] > MAX_STARTUP_DISCARDS_V44:
                raise ValueError("v4/4 startup discard limit exceeded")
            if counts[matrix._PRE_DIV_CLASS_V44] > MAX_PRE_DIVERGENCE_PHYSX_RETRIES_V44:
                raise ValueError("v4/4 pre-divergence PhysX retry limit exceeded")
            previous = None
            restarts = {}
            for index, item in enumerate(chain, 1):
                if (item["attempt_index"] != index or item["parent_attempt_uid"] != previous
                        or item["previous_attempt_uid"] != previous
                        or (item["status"] == "PASS") != (index == len(chain))):
                    raise ValueError("broken v4/4 attempt chain or missing first complete PASS")
                previous = item["attempt_uid"]
                if item["status"] == "FAIL":
                    restarts[previous] = item["checkpoint"]
            if len(restarts) > MAX_INFRA_RETRIES_V44:
                raise ValueError("v4/4 infrastructure retry limit exceeded")
            success = chain[-1]
            prefixes = success["recovered_prefixes"]
            if set(prefixes) != restarts.keys():
                raise ValueError("missing v4/4 recovery prefix")
            final = success["checkpoint"]
            by_frame = {final["last_confirmed_frame"]: final}
            physical = ("applied_commands_digest", "actor_states_digest", "callback_watermarks", "observed_contacts")
            for failed_uid, checkpoint in restarts.items():
                recovered = prefixes[failed_uid]
                if (not matrix._verified_checkpoint_v44(recovered)
                        or recovered["attempt_uid"] != success["attempt_uid"]
                        or recovered["last_confirmed_frame"] > final["last_confirmed_frame"]
                        or recovered["last_confirmed_frame"] != checkpoint["last_confirmed_frame"]
                        or any(checkpoint[k] != recovered[k] for k in physical)
                        or recovered["observed_contacts"] != [hit for hit in final["observed_contacts"]
                                                              if hit[0] <= recovered["last_confirmed_frame"]]):
                    raise ValueError("failed v4/4 physical or contact prefix recovery")
                same_frame = by_frame.setdefault(recovered["last_confirmed_frame"], recovered)
                if any(same_frame[k] != recovered[k] for k in physical):
                    raise ValueError("contradictory v4/4 PASS recovery at the same frame")
            accepted[cell] = success
        _verify_pre_divergence_references_v44(matrix, inventory, accepted)
        _verify_inventory_prefixes_v44(inventory, episodes)
        _verify_attempt_order_v44(matrix, inventory)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("MISSING_OR_ORPHAN_ATTEMPT") from exc
    if accepted.keys() != expected:
        raise ValueError("missing v4/4 PASS")
    return accepted


def _pre_divergence_trace_v44(run, tick, *, discarded):
    """Freeze the wire messages before a PASS transform can release its trajectory."""
    decisions = run["decisions"]
    if discarded:
        mismatch = run["pre_divergence_ref"]["mismatch_observation"]
    elif 0 < tick < len(decisions):
        mismatch = decisions[tick]["observation"]
    else:
        raise ValueError("v4/4 pre-divergence mismatch outside reference decisions")
    prefix = decisions[:tick]
    observations = [encode_msg(d["observation"]) for d in prefix]
    observations.append(encode_msg(mismatch))
    controls = [(encode_msg(d["receipt"]["u_selected"]), encode_msg(d["receipt"]["u_applied"]))
                for d in prefix]
    return observations, controls


def _reconcile_attempt_history_v44(raw_rows, expected_cells, *, attempt_manifest, transform_pass,
                                    validate_attempt, pins, use_physical_prefix):
    from .contact_adjudication import PhysicalPrefixV44

    matrix = _scripts().matrix
    inventory, accepted, recoveries = [], {}, {}
    root_digests = {}
    try:
        producer = matrix._AttemptManifestV4(attempt_manifest)
        # FINISH declarations precede raw replay. Retain only the cited PASS
        # prefixes, even when raw rows arrive in reverse attempt order.
        ref_ticks, ref_traces, discarded_traces = defaultdict(set), {}, {}
        for event in producer.pending.values():
            if event["attempt_class"] == matrix._PRE_DIV_CLASS_V44:
                ref_uid = event["pre_divergence_ref_attempt_uid"]
                tick = event["pre_divergence_mismatch_tick"]
                if (producer.pending.get(ref_uid, {}).get("status") != "PASS"
                        or type(tick) is not int or tick <= 0):
                    raise ValueError("missing v4/4 pre-divergence PASS reference or invalid mismatch tick")
                ref_ticks[ref_uid].add(tick)
        for raw in raw_rows:
            name, row = (raw["arm"], raw) if isinstance(raw, Mapping) else raw
            run = row.get("run") or {}
            uid, status = row["attempt_uid"], row["status"]
            cell = row["root_id"], row["regime"], name
            pins = _validate_protocol_declarations_v4(row, **pins)
            if (run.get("attempt_uid", uid) != uid or row.get("timing", "exogenous") != "exogenous"
                    or row["arm"] not in (name, name if name in COMPARATORS else TREE)
                    or any(source.get(k) for source in (row, run) for k in (
                        "physx_t0_retries", "discarded_retry_attempts", "discarded_retry_metadata"))
                    or pins["protocol_version"] != OVERLAY_PROTOCOL_V4_4_VERSION):
                raise ValueError("v4/4 attempt identity or pin mismatch")
            if validate_attempt is not None:
                validate_attempt(name, row)
            else:
                # Standalone reconciliation has no registration. Retries and their
                # PASS must still describe the same scenario in any arrival order.
                root_digest = make_packet_digest(row["root"])
                if root_digests.setdefault(row["root_id"], root_digest) != root_digest:
                    raise ValueError("inconsistent v4/4 attempt scenario")
            digest = make_packet_digest(row)
            prefix = PhysicalPrefixV44(run, retain_trace=True) if status == "PASS" else None
            recovered = {}
            start, finish = producer.verify(row, digest, physical_prefix=prefix, recovered_prefixes=recovered,
                                            worker_role=name)
            checkpoint = row["checkpoint"]
            item = dict(root_id=cell[0], regime=cell[1], arm=name, attempt_uid=uid, status=status,
                        attempt_index=row["attempt_index"], previous_attempt_uid=row["previous_attempt_uid"],
                        parent_attempt_uid=row["parent_attempt_uid"], attempt_class=row["attempt_class"],
                        unobserved_final_rpc_effect=row["unobserved_final_rpc_effect"],
                        follower_cohort=row.get("follower_cohort", run.get("follower_cohort")),
                        collisions=_attempt_count_v4(row, run, "collisions"),
                        scene_contacts=_attempt_count_v4(row, run, "scene_contacts"),
                        raw_scene_callbacks=sum(hit.get("raw_event_count", 1) for hit in run["scene_contacts"]),
                        row_digest=digest, checkpoint=checkpoint, start=start, finish=finish,
                        manifest_first_uid=producer.manifest_first_uid[uid], **pins)
            item.update(matrix._timeout_evidence_v44(row))
            inventory.append(item)
            if status == "FAIL":
                item.update(error=row.get("error", ""), infra_failure_class=row.get("infra_failure_class"))
            elif status == "DISCARDED":
                if item["attempt_class"] == matrix._PRE_DIV_CLASS_V44:
                    item.update({key: row.get(key) for key in matrix._PRE_DIV_FIELDS_V44})
                    discarded_traces[uid] = _pre_divergence_trace_v44(
                        run, item["pre_divergence_mismatch_tick"], discarded=True)
                elif item["attempt_class"] == "STARTUP_BEFORE_EXPOSURE":
                    item.update(error=row.get("error"), startup_discard_reason=row.get("startup_discard_reason"))
                    matrix._validate_startup_discard_v44(row, finish)
                else:
                    raise ValueError("unknown v4/4 discard class")
            if status == "PASS" and item["scene_contacts"]:
                item["rear_first_scene_contact_frame"] = matrix._first_rear_scene_contact(run)
            frame = checkpoint["last_confirmed_frame"]
            # producer.verify has independently rehashed the raw commands and snapshots.
            if frame != len(run["decisions"]) or row.get("ticks", frame) != frame:
                raise ValueError("missing or inconsistent raw v4/4 checkpoint")
            if status == "PASS":
                if cell in accepted:
                    raise ValueError("duplicate_PASS")
                if any(s.get("rescue_eligible", True) is not True for s in (row, run, row.get("metrics", {}))):
                    item["rescue_eligible"] = False
                item["applied_without_gear_digest"] = _applied_without_gear_digest_v44(prefix.controls)
                item["observation_feedback_digest"] = observation_feedback_digest_v44(
                    tuple(observation_feedback_v44(run["decisions"])))
                if uid in ref_ticks:
                    last = max(ref_ticks[uid])
                    first_contact = matrix._first_contact_tick_v44(row)
                    if first_contact is not None and first_contact <= last:
                        raise ValueError("v4/4 pre-divergence reference had contact through mismatch")
                    ref_traces[uid] = _pre_divergence_trace_v44(run, last, discarded=False)
                    decisions = run["decisions"]
                    ref_prefix = PhysicalPrefixV44(run)
                    item["referenced_prefix_digests"] = {
                        str(t): dict(prefix_digest=matrix._pre_divergence_prefix_digest_v44(decisions, t),
                                     applied_commands_prefix_digest=ref_prefix.advance(t)[0],
                                     obs_digest=matrix._pre_divergence_observation_digest_v44(
                                         decisions[t]["observation"], t))
                        for t in sorted(ref_ticks[uid])}
                item["recovered_prefixes"] = recovered
                if row["attempt_index"] > 1:
                    recoveries[cell] = recovered
                if transform_pass is None:
                    accepted[cell] = row
                elif use_physical_prefix:
                    accepted[cell] = transform_pass(name, row, physical_prefix=prefix)
                else:
                    accepted[cell] = transform_pass(name, row)
        producer.finish()
        for item in inventory:
            cell = item["root_id"], item["regime"], item["arm"]
            if item["status"] == "FAIL":
                if item["attempt_uid"] not in recoveries[cell]:
                    raise ValueError("invalid checkpoint horizon")
            # The last arm to arrive determines which earlier PASS prefixes
            # were needed. Commit them before signing the inventory.
            elif item["status"] == "PASS" and use_physical_prefix and isinstance(accepted[cell], Mapping):
                proof = _compact_non_gear_digest_v44(accepted[cell])
                if proof is not None:
                    item["compact_non_gear_digest"] = proof
        inventory.sort(key=lambda item: item["attempt_uid"])
        passes = validate_attempt_inventory_v44(inventory, expected_cells, protocol_pins=pins)
        for item in inventory:
            uid = item["attempt_uid"]
            if uid not in discarded_traces:
                continue
            ref_uid = item["pre_divergence_ref_attempt_uid"]
            tick = item["pre_divergence_mismatch_tick"]
            ref_obs, ref_controls = ref_traces[ref_uid]
            obs, controls = discarded_traces[uid]
            if obs[:tick] != ref_obs[:tick] or controls != ref_controls[:tick] or obs[tick] == ref_obs[tick]:
                raise ValueError("invalid v4/4 pre-divergence observation or control prefix")
        if transform_pass is None:
            # A stream may have yielded a mutable PASS before its failed attempts.
            for cell in recoveries.keys() | {c for c, item in passes.items() if item["attempt_uid"] in ref_ticks}:
                row, item = accepted[cell], passes[cell]
                checkpoint = item["checkpoint"]
                if (make_packet_digest(row) != item["row_digest"]
                        or PhysicalPrefixV44(row["run"]).advance(checkpoint["last_confirmed_frame"]) != (
                            checkpoint["applied_commands_digest"], checkpoint["actor_states_digest"])):
                    raise ValueError("v4/4 PASS row changed during recovery")
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise InvalidAttemptHistoryV4(str(exc), inventory) from exc
    return accepted, inventory, canonical_digest(inventory)


def validate_attempt_inventory_v4(inventory, expected_cells, *, follower_cohort=None, protocol_pins=None,
                                  protocol_version=None, episodes=None):
    """Replay the same cross-attempt checks on a bound DEV or stage inventory."""
    if (protocol_pins or {}).get("protocol_version", protocol_version) == OVERLAY_PROTOCOL_V4_4_VERSION:
        return validate_attempt_inventory_v44(inventory, expected_cells, follower_cohort=follower_cohort,
                                               protocol_pins=protocol_pins, episodes=episodes)
    fields = {"root_id", "regime", "arm", "attempt_uid", "status", "collisions",
              "scene_contacts", "row_digest", "discarded_retry_attempts", "attempt_index",
              "previous_attempt_uid", "follower_cohort"}
    if protocol_pins is not None:
        fields.update(protocol_pins)
        protocol_version = protocol_pins["protocol_version"]
    expected = set(expected_cells)
    accepted, retained, declared = {}, {}, {}
    chains = defaultdict(list)
    if not isinstance(inventory, list) or not expected:
        raise ValueError("missing v4 attempt inventory or assignment")
    for item in inventory:
        if not isinstance(item, Mapping):
            raise ValueError("invalid v4 attempt record")
        scene = (protocol_version == OVERLAY_PROTOCOL_V4_3_VERSION and item.get("status") == "PASS"
                 and item.get("scene_contacts"))
        if set(item) != (fields | {"rear_first_scene_contact_frame"} if scene else fields):
            raise ValueError("invalid v4 attempt record")
        frame = item.get("rear_first_scene_contact_frame")
        if frame is not None and type(frame) is not int:
            raise ValueError("invalid v4/3 rear scene contact frame")
        if protocol_pins is not None and any(item[k] != value for k, value in protocol_pins.items()):
            raise ValueError("mismatched v4 inventory protocol or registration")
        uid, status = item["attempt_uid"], item["status"]
        cell = item["root_id"], item["regime"], item["arm"]
        if (type(uid) is not str or not uid or uid != uid.strip() or not uid.isprintable()
                or status not in ("PASS", "FAIL", "DISCARDED") or type(cell[0]) is not int
                or type(cell[1]) is not str or type(cell[2]) is not str or cell not in expected):
            raise ValueError("unregistered cell or invalid v4 attempt identity")
        if uid in retained:
            raise ValueError("duplicate_attempt_uid")
        _digest(item["row_digest"])
        if follower_cohort is not None and item["follower_cohort"] != follower_cohort:
            raise ValueError("mismatched v4/2 inventory follower cohort")
        chains[cell].append(item)
        retained[uid] = cell, status
        for key in ("collisions", "scene_contacts"):
            count = item[key]
            if type(count) is not int or count < 0:
                raise ValueError("unknown_discarded_attempt_status" if status != "PASS"
                                 else "missing PASS contact log")
            if status != "PASS" and count:
                raise ValueError("contact_bearing_discarded_attempt")
        if status == "PASS":
            if cell in accepted:
                raise ValueError("duplicate_PASS")
            accepted[cell] = item
        retries = item["discarded_retry_attempts"]
        if not isinstance(retries, list) or status == "DISCARDED" and retries:
            raise ValueError("invalid discarded_retry_attempts")
        for retry in retries:
            if type(retry) is not str or retry in declared or retry == uid:
                raise ValueError("invalid or duplicate discarded_retry_attempt")
            declared[retry] = cell
    if list(retained) != sorted(retained):
        raise ValueError("noncanonical attempt inventory order")
    if accepted.keys() != expected:
        raise ValueError("missing_PASS")
    # A FAIL may be a separately recorded interrupted run before --resume.
    # A discarded startup, however, must be represented in both directions.
    for uid, cell in declared.items():
        if retained.get(uid) != (cell, "DISCARDED"):
            raise ValueError("missing_or_mismatched_retained_retry_attempt")
    if any(status == "DISCARDED" and uid not in declared for uid, (_, status) in retained.items()):
        raise ValueError("unlisted_discarded_attempt")
    for chain in chains.values():
        if any(type(item["attempt_index"]) is not int for item in chain):
            raise ValueError("missing producer attempt_index")
        previous, pending = None, []
        for index, item in enumerate(sorted(chain, key=lambda i: i["attempt_index"]), 1):
            if (item["attempt_index"] != index or item["previous_attempt_uid"] != previous
                    or item["status"] == "PASS" and index != len(chain)):
                raise ValueError("broken producer attempt_index chain")
            previous = item["attempt_uid"]
            if item["status"] == "DISCARDED":
                pending.append(previous)
            else:
                if item["discarded_retry_attempts"] != pending:
                    raise ValueError("mismatched_discarded_retry_order")
                pending = []
    return accepted


def _attempt_count_v4(row, run, key):
    """Matrix runs contain event lists, standalone retry receipts contain counts."""
    count = None
    for source in (row, run):
        if key in source:
            value = source[key]
            n = len(value) if isinstance(value, list) else value
            if type(n) is not int or n < 0 or count is not None and n != count:
                return None
            count = n
    return count


def _discarded_metadata_v4(row, run, item):
    """Project the independently acquired startup, preserving optional frame and clock fields."""
    keys = {"attempt", "timestamp_utc", "reason", "ticks", "t0_observation_diff",
            "protocol_version", "protocol_digest", "registration_digest"}
    result = {k: item[k] for k in ("attempt_uid", "collisions", "scene_contacts")}
    for source in (row, run):
        for key, value in source.items():
            if key in keys or key in ("frame", "timestamp", "started_at", "finished_at") or key.endswith("_frame"):
                if key in result and canonical_digest(result[key]) != canonical_digest(value):
                    raise ValueError("mismatched_discarded_retry_metadata")
                result[key] = value
    if (type(result.get("ticks")) is not int or result["ticks"] < 0
            or "decisions" in run and result["ticks"] != len(run["decisions"])):
        raise ValueError("mismatched_discarded_retry_metadata")
    return result


def _validate_protocol_declarations_v4(row, *, protocol_version=None, protocol_digest=None, registration_digest=None):
    """Registered /3 evidence needs positive stamps. Pre-registration DEV may lack them."""
    from .tree_promotion import OVERLAY_PROTOCOL_V4_2_VERSION, OVERLAY_PROTOCOL_V4_2_DIGEST, OVERLAY_PROTOCOL_V4_3_DIGEST

    protocols = {OVERLAY_PROTOCOL_V4_2_VERSION: OVERLAY_PROTOCOL_V4_2_DIGEST,
                 OVERLAY_PROTOCOL_V4_3_VERSION: OVERLAY_PROTOCOL_V4_3_DIGEST,
                 OVERLAY_PROTOCOL_V4_4_VERSION: OVERLAY_PROTOCOL_V4_4_DIGEST}
    pins = dict(protocol_version=protocol_version, protocol_digest=protocol_digest,
                registration_digest=registration_digest)
    matrix = _scripts().matrix
    sources = matrix._attempt_protocol_sources_v4(row)
    for source in [*sources, row.get("root", {})]:
        for key, expected in pins.items():
            if key in source:
                value = source[key]
                if (key == "registration_digest" and value is None and expected is None
                        and pins["protocol_version"] in (OVERLAY_PROTOCOL_V4_3_VERSION, OVERLAY_PROTOCOL_V4_4_VERSION)):
                    continue
                if type(value) is not str or expected is not None and expected != value:
                    raise ValueError("mismatched v4 attempt " + key)
                pins[key] = value
    version, digest = pins["protocol_version"], pins["protocol_digest"]
    if version is not None:
        if version not in protocols or digest is not None and digest != protocols[version]:
            raise ValueError("invalid v4 attempt protocol_version or protocol_digest")
        pins["protocol_digest"] = protocols[version]
    elif digest == OVERLAY_PROTOCOL_V4_3_DIGEST:
        pins["protocol_version"] = OVERLAY_PROTOCOL_V4_3_VERSION
    elif digest == OVERLAY_PROTOCOL_V4_4_DIGEST:
        pins["protocol_version"] = OVERLAY_PROTOCOL_V4_4_VERSION
    elif digest is not None and digest not in protocols.values():
        raise ValueError("invalid v4 attempt protocol_digest")
    if pins["registration_digest"] is not None:
        _digest(pins["registration_digest"])
    elif pins["protocol_version"] == OVERLAY_PROTOCOL_V4_4_VERSION and any(
            source.get("partition") in matrix._V4_STAGES for source in (row, row.get("run") or {}, row.get("root", {}))):
        raise ValueError("missing v4/4 stage registration_digest")
    elif pins["protocol_version"] == OVERLAY_PROTOCOL_V4_3_VERSION and any(
            source.get("partition") in matrix._V4_STAGES for source in (row, row.get("run") or {}, row.get("root", {}))):
        raise ValueError("missing v4/3 stage registration_digest")
    if matrix._registered_attempt_v43(pins) and any(
            source.get(k) != expected for source in sources for k, expected in pins.items()):
        raise ValueError("missing v4/3 attempt protocol or registration stamp")
    if pins["protocol_version"] == OVERLAY_PROTOCOL_V4_4_VERSION and any(
            k not in source or source[k] != expected for source in sources for k, expected in pins.items()):
        raise ValueError("missing v4/4 attempt protocol or registration stamp")
    return pins


def _attempt_inventory_item_v4(name, row, run, digest):
    """The historical inventory includes failed and discarded physical attempts."""
    return dict(root_id=row["root_id"], regime=row["regime"], arm=name,
                attempt_uid=row.get("attempt_uid"), status=row.get("status"),
                attempt_index=row.get("attempt_index"), previous_attempt_uid=row.get("previous_attempt_uid"),
                follower_cohort=row.get("follower_cohort", run.get("follower_cohort")),
                collisions=_attempt_count_v4(row, run, "collisions"),
                scene_contacts=_attempt_count_v4(row, run, "scene_contacts"),
                discarded_retry_attempts=[], row_digest=digest)


def reconcile_attempt_history_v4(raw_rows, expected_cells, *, attempt_manifest=None, transform_pass=None,
                                 validate_attempt=None, protocol_version=None, protocol_digest=None,
                                 registration_digest=None, use_physical_prefix=False):
    """Join declared retries to independently retained rows across the entire panel.

    Matrix rows are paired with their registered name because the parent and
    candidate share a worker arm. A transform can compact PASS trajectories
    during ingestion. No transformed result is authorized until all rows agree.
    """
    matrix = _scripts().matrix
    accepted, inventory, histories = {}, [], {}
    declared, retained = {}, {}
    pins = dict(protocol_version=protocol_version, protocol_digest=protocol_digest,
                registration_digest=registration_digest)
    if protocol_version is None and isinstance(attempt_manifest, (tuple, list)) and attempt_manifest:
        first = attempt_manifest[0]
        if isinstance(first, (tuple, list)) and first:
            first = first[0]
        if isinstance(first, Mapping) and first.get("schema") == "attempt-manifest-v4/4":
            protocol_version = pins["protocol_version"] = OVERLAY_PROTOCOL_V4_4_VERSION
    if protocol_version == OVERLAY_PROTOCOL_V4_4_VERSION or protocol_digest == OVERLAY_PROTOCOL_V4_4_DIGEST:
        return _reconcile_attempt_history_v44(raw_rows, expected_cells, attempt_manifest=attempt_manifest,
                                              transform_pass=transform_pass, validate_attempt=validate_attempt,
                                              pins=pins, use_physical_prefix=use_physical_prefix)
    inventory_pins = None
    error = None
    try:
        producer = matrix._AttemptManifestV4(attempt_manifest) if attempt_manifest is not None else None
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidAttemptHistoryV4(str(exc), inventory) from exc
    for raw in raw_rows:
        name, row = (raw["arm"], raw) if isinstance(raw, Mapping) else raw
        run = row.get("run") or {}
        uid, status = row.get("attempt_uid"), row.get("status")
        cell = row["root_id"], row["regime"], name
        item = _attempt_inventory_item_v4(name, row, run, make_packet_digest(row))
        inventory.append(item)
        try:
            worker = name if name in COMPARATORS else TREE
            pins = _validate_protocol_declarations_v4(row, **pins)
            if matrix._registered_attempt_v43(pins):
                inventory_pins = pins
                item.update({k: row[k] for k in inventory_pins})
            if (run.get("attempt_uid", uid) != uid or row.get("timing", "exogenous") != "exogenous"
                    or row["arm"] not in (name, worker)):
                raise ValueError("v4 attempt cell or UID mismatch")
            if validate_attempt is not None:
                validate_attempt(name, row)
            matrix._reject_exhausted_retries(row)
            if status == "DISCARDED":
                retained[uid] = _discarded_metadata_v4(row, run, item)
            declarations = []
            for source in (row, run):
                retries = source.get("discarded_retry_attempts", ())
                if not isinstance(retries, (list, tuple)):
                    raise ValueError("invalid discarded_retry_attempts")
                for index, retry in enumerate(retries):
                    if type(retry.get("attempt")) is not int or retry["attempt"] != index:
                        raise ValueError("mismatched_discarded_retry_metadata")
                    item["discarded_retry_attempts"].append(retry["attempt_uid"])
                    declared[retry["attempt_uid"]] = retry
                    declarations.append(retry)
                    if retry["collisions"] or retry["scene_contacts"]:
                        raise ValueError("contact_bearing_discarded_attempt")
                count = source.get("physx_t0_retries", 0)
                if type(count) is not int or count != len(retries):
                    raise ValueError("inconsistent PhysX retry count")
            for source in (row, run):
                if "discarded_retry_metadata" in source:
                    metadata = source["discarded_retry_metadata"]
                    if not isinstance(metadata, list) or canonical_digest(metadata) != canonical_digest(declarations):
                        raise ValueError("mismatched_discarded_retry_metadata")
            if item["discarded_retry_attempts"]:
                # Keep the worker's clock, reason and PhysX count checks. Retry
                # references aren't independent observations of those UIDs.
                if matrix._validate_retry_history(dict(row, arm=name), histories):
                    raise ValueError("unattributable legacy retry")
            if producer is not None:
                producer.verify(row, item["row_digest"])
            if status == "PASS" and cell not in accepted:
                if pins["protocol_version"] == OVERLAY_PROTOCOL_V4_3_VERSION and item["scene_contacts"]:
                    # Bind the raw callback clock independently of the compact arm's role labels.
                    item["rear_first_scene_contact_frame"] = matrix._first_rear_scene_contact(run)
                accepted[cell] = row if transform_pass is None else transform_pass(name, row)
        except (KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            error = error or str(exc)
    inventory.sort(key=lambda item: str(item["attempt_uid"]))
    try:
        if error is not None:
            raise ValueError(error)
        validate_attempt_inventory_v4(inventory, expected_cells, protocol_pins=inventory_pins,
                                      protocol_version=pins["protocol_version"])
        for uid, retry in declared.items():
            if canonical_digest(retry) != canonical_digest(retained[uid]):
                raise ValueError("mismatched_discarded_retry_metadata")
        if producer is None:
            raise ValueError("missing producer attempt_manifest")
        producer.finish()
    except ValueError as exc:
        raise InvalidAttemptHistoryV4(str(exc), inventory) from exc
    return accepted, inventory, canonical_digest(inventory)


def count_evidence_classes_v4(edges):
    """Count direct evidence, including zeroes for classes absent in a panel."""
    from .receipts import DirectEdgeEvidenceV4

    counts = dict.fromkeys(("STRICT_CAUSAL", "COMMON_PRIMARY_ONLY", "UNRESOLVED"), 0)
    for edge in edges.values() if isinstance(edges, Mapping) else edges:
        if isinstance(edge, Mapping):
            edge = DirectEdgeEvidenceV4.from_dict(edge)
        if type(edge) is not DirectEdgeEvidenceV4:
            raise ValueError("missing v4 direct edge evidence")
        if edge.strict_receipt.get("schema") == "direct-edge-v4/4":
            counts.setdefault("IMPACT_INTERVAL_AMBIGUITY", 0)
        counts[edge.classification] += 1
    return counts


def _scenario_identity_v4(row):
    """Match acquisition conditions across arms, ignoring simulator actor IDs."""
    run = row["run"]
    if (type(row.get("root_id")) not in (int, str) or not str(row["root_id"]).strip()
            or row.get("regime") not in REGIMES or row.get("timing") != "exogenous"
            or type(run.get("seed")) is not int
            or any(source.get("scenario_identity_match", True) is not True for source in (row, run))):
        return None
    fields = ("root_id", "root", "family_uid", "variant_uid", "mechanism", "regime", "timing", "partition",
              "seed", "versions", "models", "source_manifest_digest", "criticality_profile", "criticality_stratum",
              "follower_cohort", "follower_control", "follower_response_delay_s", "prehistory_s",
              "origin_m", "start_m", "reference_m", "verified_transparent_triggers",
              "initial_condition_digest", "initial_state_digest", "scenario_digest", "exogenous_world_digest",
              "actuation_delay_ticks", "actuation_delay_s",
              "obs_delay_ticks", "rear_response_delay_s")
    timeline = run["timeline"]
    launch = timeline.get("launch_frame")
    return canonical_digest(dict(
        sources=[{k: source[k] for k in fields if k in source} for source in (row, run, timeline)],
        roles=sorted(role for role, actor in run["actors"].items() if actor is not None),
        launch_tick=None if launch is None else launch - timeline["observation_start_frame"]))


class _ClockedRowV4(NamedTuple):
    profile: ContactProfile
    occupied: set
    missing_gear: int | None
    fifo: ActuationFIFOV4 | None


def _clocked_row_v4(row, *, fifo=None):
    """Validate both clocks and preserve every occupied contact role-frame."""
    from .contact_adjudication import extract_contact_profile, validate_trajectory_frames
    from .contracts import Command
    from .tree_telemetry import reference_motion_from_final_row

    run, metrics = row["run"], row["metrics"]
    motion = reference_motion_from_final_row(row)
    start = run["timeline"]["observation_start_frame"]
    if (row.get("status", "PASS") != "PASS" or type(row.get("safe")) is not bool
            or type(start) is not int or start < 0 or not motion
            or run.get("origin_frame", start) != start
            or type(metrics.get("ticks", motion.ticks)) is not int
            or metrics.get("ticks", motion.ticks) != motion.ticks
            or any(type(run.get(k)) is not list for k in ("collisions", "scene_contacts"))):
        raise ValueError("incomplete v4 trajectory or contact log")
    validate_trajectory_frames(run, start, require_decision_frames=True)
    profile = extract_contact_profile(run)
    checks = ("legal", "script_executed")
    if (any(type(metrics.get(k, True)) is not bool for k in checks)
            or row["safe"] != (profile.first_tick is None and motion.completed
                               and all(metrics.get(k, True) for k in checks))):
        raise ValueError("inconsistent v4 safety label")
    roles = {actor: role for role, actor in run["actors"].items()}
    occupied = {(tick, "ego", role) for tick, role, _, _ in profile.raw_events}
    for event in run["scene_contacts"]:
        actor = event.get("actor_id", run["actors"].get(event.get("actor_role")))
        other = event.get("other_actor_id")
        if (type(actor) is not int or actor not in roles or roles[actor] == "ego" or type(other) is not int
                or event.get("actor_role", roles[actor]) != roles[actor]
                or event.get("other_role", roles.get(other, "external")) != roles.get(other, "external")):
            raise ValueError("unbound v4 scene contact")
        occupied.add((event["frame"] - start, roles[actor], roles.get(other, "external")))

    missing_gear = None
    for tick, step in enumerate(run["decisions"]):
        receipt = step["receipt"]
        if "gear" not in receipt["u_applied"] and missing_gear is None:
            missing_gear = tick
        # Command defaults must never silently turn absent feedback into gear 0.
        Command(**receipt["u_applied"])
        Command(**receipt["u_selected"])
        if "decision_ns" in step["observation"]:
            ns = step["observation"]["decision_ns"]
            if type(ns) is not int or ns != tick * 50_000_000:
                raise ValueError("inconsistent v4 decision clock")
    return _ClockedRowV4(profile, occupied, missing_gear, fifo)


def reconstruct_direct_edge_v4(ref_row, cand_row):
    """Recompute direct prefix evidence on the arms' relative observation clocks."""
    return _reconstruct_validated_edge_v4(ref_row, cand_row, _clocked_row_v4(ref_row), _clocked_row_v4(cand_row))


def _applied_without_gear_digest_v44(controls):
    """Use the validated PhysicalPrefixV44 tape, omitting only automatic gear."""
    return make_packet_digest([control[:-1] for _, control in controls])


def _check_empty_prefixes_v44(arm):
    # Compact maps hash a JSON array. Checkpoints hash the streamed records.
    for field in ("compact_applied_prefixes", "compact_non_gear_prefixes"):
        proofs = arm.get(field, {})
        if not isinstance(proofs, Mapping) or "0" in proofs and proofs["0"] != make_packet_digest([]):
            raise ValueError(f"invalid empty command prefix in {field}")


def _compact_non_gear_digest_v44(arm):
    _check_empty_prefixes_v44(arm)
    prefixes = arm.get("compact_non_gear_prefixes", {})
    ticks = arm.get("compact_non_gear_ticks", {})
    if not prefixes and not ticks and "compact_observation_prefixes" not in arm and "compact_applied_prefixes" not in arm:
        return None
    proof = dict(prefixes=prefixes, ticks=ticks)
    if "compact_observation_prefixes" in arm:
        proof["observations"] = arm["compact_observation_prefixes"]
    if "compact_applied_prefixes" in arm:
        proof["applied"] = arm["compact_applied_prefixes"]
    return canonical_digest(proof)


class _PhysicalTraceV44(NamedTuple):
    profile: ContactProfile
    missing_gear: int | None
    fifo: ActuationFIFOV4
    scenario: str
    states: tuple
    controls: tuple
    contacts: tuple
    censoring: dict
    missing_actor_roles: tuple
    physical_evidence_digest: str
    applied_commands_digest: str
    actor_states_digest: str
    physical_callbacks_digest: str
    observation_feedback: tuple
    diagnostic_only: bool

    @property
    def missing_actor(self):
        return bool(self.missing_actor_roles)

    def bind_non_gear_prefixes(self, arm, horizon, tick, *, prefix_verified=True, numerical_end=None, gear=None):
        """Bind command prefixes through the matched horizon, even on unresolved edges."""
        prefixes = arm.setdefault("compact_non_gear_prefixes", {})
        if str(horizon) not in prefixes:
            prefixes[str(horizon)] = (arm["applied_without_gear_digest"] if horizon == len(self.controls)
                                      else _applied_without_gear_digest_v44(self.controls[:horizon]))
        applied = arm.setdefault("compact_applied_prefixes", {})
        # When gear is the first difference, retain the prefixes on both sides of it.
        gear_end = gear + 1 if gear is not None and (tick is None or gear <= tick) else None
        for end in (horizon, numerical_end, tick, gear, gear_end):
            if end is not None and str(end) not in applied:
                applied[str(end)] = make_packet_digest([u for _, u in self.controls[:end]])
        if tick is not None:
            index = str(tick)
            if index not in prefixes:
                prefixes[index] = _applied_without_gear_digest_v44(self.controls[:tick])
            arm.setdefault("compact_non_gear_ticks", {})[index] = make_packet_digest(self.controls[tick][1][:-1])
            if not prefix_verified:
                return
            observations = arm.setdefault("compact_observation_prefixes", {})
            if index not in observations:
                observations[index] = observation_feedback_digest_v44(self.observation_feedback, tick=tick)

    def compact_evidence(self, start):
        """Keep the same role-aligned impulses for standalone and checkpoint replay."""
        evidence = dict(physical_evidence_digest=self.physical_evidence_digest,
                        applied_commands_digest=self.applied_commands_digest,
                        observation_feedback_digest=observation_feedback_digest_v44(self.observation_feedback),
                        actuation_delay_ticks=self.fifo.delay,
                        physical_callbacks_digest=self.physical_callbacks_digest,
                        actor_states_digest=self.actor_states_digest)
        # Automatic gear alone cannot establish a policy effect, even without contact.
        evidence["applied_without_gear_digest"] = _applied_without_gear_digest_v44(self.controls)
        if self.missing_actor:
            evidence["missing_actor_roles"] = list(self.missing_actor_roles)
        if any(self.contacts):
            evidence["physical_callbacks"] = sorted(
                [tick, channel, actor, other, list(vector or ())]
                for channel, log in zip(("ego", "scene"), self.contacts)
                for tick, actor, other, vector in log)
        if self.contacts[1]:
            evidence["scene_contact_events"] = [[start + tick, actor, other]
                                                for tick, actor, other, _ in self.contacts[1]]
        return evidence


def _physical_trace_v44(row, observed=None, *, physical_prefix=None, archived_diagnostic=False):
    """Normalize one complete trajectory once for all direct comparisons of this arm."""
    from .contact_adjudication import (
        PhysicalPrefixV44, contact_censoring_metadata, normalized_physical_contacts_v44, physical_callbacks_v44,
    )

    run, metrics = row["run"], row["metrics"]
    roles = {actor: role for role, actor in run["actors"].items() if actor is not None}
    if "ego" not in roles.values() or len(roles) != sum(i is not None for i in run["actors"].values()):
        raise ValueError("missing or ambiguous physical actor identities")
    if observed is None:
        observed = _clocked_row_v4(dict(row, run=dict(run, actors={r: i for i, r in roles.items()})))
    fifo = observed.fifo or ActuationFIFOV4.from_row(row)
    scenario = _scenario_identity_v4(row)
    if scenario is None:
        raise ValueError("missing physical scenario identity")
    timeline = run["timeline"]
    ticks = len(run["decisions"])
    task = metrics.get("task_terminal_tick", timeline.get("task_terminal_tick", ticks))
    evidence = metrics.get("evidence_terminal_tick", timeline.get("evidence_terminal_tick", ticks))
    if (type(task) is not int or type(evidence) is not int or not 0 < task <= evidence == ticks
            or timeline.get("task_terminal_tick", task) != task
            or timeline.get("evidence_terminal_tick", evidence) != evidence):
        raise ValueError("invalid physical evidence clock")

    prefix = physical_prefix
    if prefix is None:
        prefix = PhysicalPrefixV44(run, archived_diagnostic=archived_diagnostic, retain_trace=True)
    elif (type(prefix) is not PhysicalPrefixV44 or prefix.run is not run or prefix.end != ticks
          or prefix.live or prefix.archived or archived_diagnostic
          or prefix.start != timeline["observation_start_frame"] or prefix.roles != roles
          or prefix.states is None or prefix.controls is None
          or len(prefix.states) != ticks + 1 or len(prefix.controls) != ticks):
        raise ValueError("physical prefix does not belong to this attempt")
    applied_digest, actor_digest = prefix.advance(ticks)
    callbacks = physical_callbacks_v44(run, archived_diagnostic=archived_diagnostic)
    contacts = normalized_physical_contacts_v44(run, observed.profile, callbacks=callbacks,
                                                archived_diagnostic=archived_diagnostic)
    callback_digest = canonical_digest(callbacks)
    censoring = contact_censoring_metadata(observed.profile, last_applied_frame=ticks)
    legal_full = metrics.get("legal_full", metrics["legal"])
    pre = metrics.get("legal_pre_contact", legal_full if observed.profile.first_tick is None or legal_full else None)
    if type(pre) is not bool or type(legal_full) is not bool or legal_full != metrics["legal"]:
        raise ValueError("inconsistent physical legality flags")
    identity = canonical_digest(dict(
        schema="physical-evidence-v4/4", scenario=scenario, fifo=asdict(fifo),
        applied_commands_digest=applied_digest, actor_states_digest=actor_digest,
        physical_callbacks_digest=callback_digest, diagnostic_only=archived_diagnostic,
        ticks=ticks, task_terminal_tick=task, evidence_terminal_tick=evidence,
        completed=metrics["completed"], timeout=metrics["timeout"], legal_full=legal_full,
        legal_pre_contact=pre, censoring=censoring))
    missing = tuple(sorted(roles[i] for i in run.get("missing_actor_ids", ())))
    return _PhysicalTraceV44(observed.profile, observed.missing_gear, fifo, scenario, tuple(prefix.states),
                             tuple(prefix.controls), contacts, censoring, missing,
                             identity, applied_digest, actor_digest, callback_digest,
                             tuple(observation_feedback_v44(run["decisions"])), archived_diagnostic)


def _missing_impulse_v44(traces):
    return any(not is_impulse_vector_v44(vector) for trace in traces for log in trace.contacts
               for _, _, _, vector in log)


def _identity_reason_v44(left, right, *, missing_gear, censored, missing_impulse):
    if missing_gear:
        return "missing_applied_gear"
    if missing_impulse:
        return "missing_contact_impulse"
    if censored:
        return "right_censored"
    return None if left == right else "physical_evidence_mismatch"


def build_physical_identity_witness_v44(ref_row, cand_row, ref_obs=None, cand_obs=None):
    """Recheck raw evidence even if a caller supplies observations from before an edit."""
    traces = []
    for row in (ref_row, cand_row):
        try:
            trace = _physical_trace_v44(row)
        except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError):
            trace = None
        traces.append(trace)
    return _identity_witness_from_traces_v44(ref_row, cand_row, *traces)


def _identity_witness_from_traces_v44(ref_row, cand_row, ref_trace, cand_trace):
    """Reuse the matched panel's validated traces for harm cancellation only."""
    traces = ref_trace, cand_trace
    digests = [t.physical_evidence_digest if t else None for t in traces]
    ids = [r.get("attempt_uid") for r in (ref_row, cand_row)]
    if not all(traces) or not all(ids) or any(t.missing_actor or t.diagnostic_only for t in traces):
        reason = "missing_physical_evidence"
    else:
        reason = _identity_reason_v44(
            *digests, missing_gear=any(t.missing_gear is not None for t in traces),
            censored=any(t.censoring["right_censored"] for t in traces),
            missing_impulse=_missing_impulse_v44(traces))
    return PhysicalIdentityWitnessV44(*digests, *ids, reason).to_dict()


def verify_physical_identity_witness_v44(witness, ref_arm, cand_arm, edge, *, archived=False):
    """Rebind the signed witness to both compact arm commitments and normalized contact clocks."""
    from .receipts import DirectEdgeEvidenceV4

    if isinstance(edge, Mapping):
        edge = DirectEdgeEvidenceV4.from_dict(edge)
    data = edge.strict_receipt
    if data.get("schema") != "direct-edge-v4/4":
        raise ValueError("missing v4/4 emergency comparison")
    arms = (ref_arm, cand_arm)
    digests = [a["physical_evidence_digest"] for a in arms]
    commitments = ("physical_evidence_digest", "applied_commands_digest", "actor_states_digest",
                   "physical_callbacks_digest")
    for arm in arms:
        for key in commitments:
            _digest(arm.get(key))
    ids = [a["attempt_uid"] for a in arms]
    endpoints = [_endpoint_callbacks_v44(arm, archived=archived) for arm in arms]
    missing = [_missing_actor_roles_v44(arm) for arm in arms]
    reason = _identity_reason_v44(
        *digests, missing_gear=data["missing_gear_tick"] is not None,
        censored=any(a["censoring"]["right_censored"] for a in arms),
        missing_impulse=data["missing_contact_impulse"])
    if any(len(e[4]) != 3 for tape in endpoints for e in tape) and not data["missing_contact_impulse"]:
        raise ValueError("omitted physical impulse mismatch")
    if archived or any(missing):
        reason = "missing_physical_evidence"
    if digests[0] == digests[1] and (
            missing[0] != missing[1] or any(ref_arm[k] != cand_arm[k] for k in commitments)
            or endpoints[0] != endpoints[1] or any(ref_arm.get(k) != cand_arm.get(k) for k in (
                "ticks", "task_terminal_tick", "evidence_terminal_tick", "completed", "timeout",
                "legal_full", "legal_pre_contact", "censoring"))
            or data["applied_decision_tick"] is not None or data["first_gear_divergence_tick"] is not None
            or data.get("post_drift_applied_decision_tick") is not None):
        raise ValueError("physical digest contradicts compact endpoint evidence")
    expected = PhysicalIdentityWitnessV44(*digests, *ids, reason).to_dict()
    if not all(ids) or canonical_digest(expected) != canonical_digest(witness):
        raise ValueError("unverified emergency/candidate identity witness")
    return expected["verified"]


def reconstruct_direct_edge_v44(ref_row, cand_row):
    """Adjudicate the first effective state frame, including delayed actuation."""
    from .contact_adjudication import extract_contact_profile
    from .receipts import DirectEdgeEvidenceV4, EpisodeCouplingOutcome

    def spawned(row):
        run = row["run"]
        actors = {r: i for r, i in run["actors"].items() if i is not None}
        return dict(run, actors=actors)

    incomplete = (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError)
    try:
        ref, cand = (_clocked_row_v4(dict(row, run=spawned(row))) for row in (ref_row, cand_row))
    except incomplete:
        # A diagnostic comparison may receive an incomplete command log. It
        # cannot attest to any prefix. Raw panel ingestion still rejects it.
        try:
            c = extract_contact_profile(spawned(ref_row)).first_tick
        except incomplete:
            c = None
        outcome = EpisodeCouplingOutcome(False, False, None, 0, "missing_physical_evidence")
        receipt = dict(asdict(outcome), schema="direct-edge-v4/4", divergence_kind=None,
                       selection_tick=None, actuation_source_tick=None, fifo_delay=None,
                       applied_decision_tick=None, effective_state_frame=None, contact_frame=c,
                       ref_first_contact_tick=c, first_gear_divergence_tick=None, missing_gear_tick=None,
                       missing_contact_impulse=True, prefix_verified=False,
                       verified_post_primary_policy_divergence=False)
        payload = dict(classification="UNRESOLVED", strict_receipt=receipt, prefix_end_applied_frame=0,
                       first_mismatch_tick=None, common_primary_tick=None, common_primary_roles=(),
                       primary_verified=False, suffix_verified=False, rescue_credit_allowed=False,
                       retention_credit_allowed=False, exposure_verified=False)
        return DirectEdgeEvidenceV4(**payload, evidence_digest=canonical_digest(payload))
    return _reconstruct_validated_edge_v44(ref_row, cand_row, ref, cand)


def _clipped_selections_match_v44(left, right, fifo):
    """Prove exact equality after clipping, including every subsequent offer."""
    from .contracts import Command

    def clipped(selected):
        u = dict(selected)
        for key, cap in fifo.limits:
            u[key] = min(cap, max(-cap, u[key]))
        return Command(**u)

    for tick, (a, b) in enumerate(zip(left, right)):
        x, y = a["receipt"]["u_selected"], b["receipt"]["u_selected"]
        if x != y and (tick + fifo.delay >= len(left) or clipped(x) != clipped(y)):
            # Offers still in the FIFO have no observed application to verify.
            return False
    return True


def _first_physical_drift_v44(ref_row, cand_row, ref_trace, cand_trace, raw_drift, *,
                              stop, ego_stop, archived_diagnostic, feedback_primary=None):
    """Track first physical, command and structural mismatches through the applied boundary."""
    from .contact_adjudication import PhysicalPrefixV44

    # Bound the scan by the original traces even if an iterator truncated a tape.
    end = min(len(ref_trace.states), len(cand_trace.states))
    if stop is not None:
        end = min(end, stop)

    def aligned(row, trace):
        changed = "physical snapshot tape mutated after trace sealing"
        try:
            run = row["run"]
            prefix = PhysicalPrefixV44(run, archived_diagnostic=archived_diagnostic, retain_trace=True)
            prefix.advance(end - 1)
        except (KeyError, TypeError, ValueError, OverflowError, IndexError, AttributeError) as exc:
            raise ValueError(changed) from exc
        if tuple(prefix.states) != trace.states[:end]:
            raise ValueError(changed)
        return prefix.roles, run["snapshots"][prefix.offset:prefix.offset + end]

    roles_a, snaps_a = aligned(ref_row, ref_trace)
    roles_b, snaps_b = aligned(cand_row, cand_trace)
    drift = cmd_drift = None
    for tick in range(raw_drift, end):
        a, b = snaps_a[tick], snaps_b[tick]
        if ({roles_a[i] for i in a.get("missing_actor_ids", ())}
                != {roles_b[i] for i in b.get("missing_actor_ids", ())}):
            return (tick if drift is None else drift), cmd_drift, tick
        left = {roles_a[s["actor_id"]]: s for s in a["actors"]}
        right = {roles_b[s["actor_id"]]: s for s in b["actors"]}
        if left.keys() != right.keys():
            return (tick if drift is None else drift), cmd_drift, tick
        for role, x in left.items():
            y = right[role]
            for key in ("extent", "box_offset"):
                if archived_diagnostic and key not in x and key not in y:
                    continue
                if key not in x or key not in y or tuple(x[key]) != tuple(y[key]):
                    return (tick if drift is None else drift), cmd_drift, tick
            if tick == ego_stop and role == "ego":
                continue
            # Match the prefix's JSON command representation, including signed zero.
            if (cmd_drift is None and x.get("command") is not y.get("command")
                    and make_packet_digest(x.get("command")) != make_packet_digest(y.get("command"))):
                if drift is None:
                    drift = tick
                # Post-contact feedback and autonomous gear changes have
                # separate diagnoses after the shared primary contact. Keep
                # scanning for actor loss even after commands have diverged.
                if feedback_primary is None or ego_stop is None or not feedback_primary < tick <= ego_stop:
                    cmd_drift = tick
            # A pose difference at impact must not hide a later actor's
            # different command at that same frame.
            if drift is not None or tick == ego_stop:
                continue
            limits = PRE_DIVERGENCE_PHYSX_TOLERANCE_V44["ego" if role == "ego" else "non_ego"]
            if (any(abs(x[k] - y[k]) > limits["pos_m"] for k in ("x", "y", "z"))
                    or any(abs(x[k] - y[k]) > limits["vel_mps"] for k in ("vx", "vy", "vz"))):
                drift = tick
                continue
            for key in ("yaw", "pitch", "roll"):
                delta = x[key] - y[key]
                # Avoid rounding an in-range difference upward by adding 180.
                if abs(delta) > 180.:
                    delta = ((delta + 180.) % 360.) - 180.
                if not abs(delta) <= limits["rot_deg"]:
                    drift = tick
                    break
            if archived_diagnostic and "angular_velocity" not in x and "angular_velocity" not in y:
                continue
            if ("angular_velocity" not in x or "angular_velocity" not in y
                    or any(abs(u - v) > limits["ang_vel_rps"]
                           for u, v in zip(x["angular_velocity"], y["angular_velocity"]))):
                drift = tick
    return drift, cmd_drift, None


def _impulse_vec_close_v44(left, right):
    if (left is None or right is None or len(left) != 3 or len(right) != 3):
        return False
    limits = PRE_DIVERGENCE_PHYSX_TOLERANCE_V44["impulse"]
    rel, abs_tol = limits["rel"], limits["abs"]
    return all(
        isfinite(u) and isfinite(v) and abs(u - v) <= max(abs_tol, rel * max(abs(u), abs(v)))
        for u, v in zip(left, right)
    )


def _vectors_match_v44(left_vecs, right_vecs):
    if len(left_vecs) != len(right_vecs):
        return False
    if Counter(left_vecs) == Counter(right_vecs):
        return True
    if any(v is None or len(v) != 3 for v in left_vecs) or any(v is None or len(v) != 3 for v in right_vecs):
        return False
    n = len(left_vecs)
    if n == 1:
        return _impulse_vec_close_v44(left_vecs[0], right_vecs[0])
    ls, rs = sorted(left_vecs), sorted(right_vecs)
    if all(_impulse_vec_close_v44(u, v) for u, v in zip(ls, rs)):
        return True
    # Equal expanded callbacks have identical neighbors, but each occurrence
    # still needs its own match. Share only the component comparisons.
    adj = {u: [j for j, v in enumerate(rs) if _impulse_vec_close_v44(u, v)] for u in set(ls)}
    match_l = [-1] * n
    match_r = [-1] * n
    for start in range(n):
        if match_l[start] != -1:
            continue
        parent_r = [-1] * n
        parent_l = [-1] * n
        queue = deque([start])
        found = -1
        while queue and found == -1:
            u = queue.popleft()
            for v in adj[ls[u]]:
                if parent_r[v] == -1:
                    parent_r[v] = u
                    nxt = match_r[v]
                    if nxt == -1:
                        found = v
                        break
                    parent_l[nxt] = v
                    queue.append(nxt)
        if found == -1:
            return False
        v = found
        while v != -1:
            u = parent_r[v]
            prev_v = match_l[u]
            match_l[u] = v
            match_r[v] = u
            v = prev_v
    return True


def first_contact_mismatch_v44(left_callbacks, right_callbacks, *, stop=None):
    """Return earliest relative tick where canonical contacts diverge beyond registered PhysX ULP tolerance."""
    left_norm = [(t, ch, actor, other, None if vec is None else tuple(vec))
                 for t, ch, actor, other, vec in left_callbacks if stop is None or t < stop]
    right_norm = [(t, ch, actor, other, None if vec is None else tuple(vec))
                  for t, ch, actor, other, vec in right_callbacks if stop is None or t < stop]
    if Counter(left_norm) == Counter(right_norm):
        return None
    left_by_t = defaultdict(lambda: defaultdict(list))
    right_by_t = defaultdict(lambda: defaultdict(list))
    for t, ch, actor, other, vec in left_norm:
        left_by_t[t][(ch, actor, other)].append(vec)
    for t, ch, actor, other, vec in right_norm:
        right_by_t[t][(ch, actor, other)].append(vec)
    for tick in sorted(left_by_t.keys() | right_by_t.keys()):
        la, ra = left_by_t.get(tick), right_by_t.get(tick)
        if la is None or ra is None or la.keys() != ra.keys():
            return tick
        for key, lvecs in la.items():
            if not _vectors_match_v44(lvecs, ra[key]):
                return tick
    return None


def _callback_stop_v44(effect, common):
    """Compare callbacks strictly before ego actuation takes effect at frame f.

    When f == common (IMPACT_INTERVAL_AMBIGUITY), ego already applied a
    different control during [common - 1, common], so real CARLA collision
    impulses at frame common legitimately differ across braking vs throttle
    arms. COMMON_PRIMARY_ONLY (f > common or f is None) still checks frame
    common inclusive.
    """
    return effect


def _reconstruct_validated_edge_v44(ref_row, cand_row, ref_evidence, cand_evidence):
    """A verified post-primary policy difference can support secondary attribution only."""
    from .contact_adjudication import MissingActorMismatchV44, RigidGeometryMismatchV44
    from .receipts import (ActuationMismatchV4, EpisodeCouplingOutcome, _GEAR_ONLY,
                           _UNEXPLAINED, build_direct_edge_evidence_v44)
    from .tree_telemetry import classify_trace_divergence_v4, control_diverged_v44

    ref, cand = ref_evidence.profile, cand_evidence.profile
    left, right = (row["run"]["decisions"] for row in (ref_row, cand_row))
    c = ref.first_tick
    common = c if c == cand.first_tick and ref.primary_roles == cand.primary_roles else None
    # Matched arms may have arrived much earlier in the stream. Use the exact
    # observations sealed at ingestion for every comparison and prefix proof.
    sequences = None
    if isinstance(ref_evidence, _PhysicalTraceV44) and isinstance(cand_evidence, _PhysicalTraceV44):
        sequences = ref_evidence.observation_feedback, cand_evidence.observation_feedback
        if len(sequences[0]) != len(left) or len(sequences[1]) != len(right):
            raise ValueError("changed v4/4 observation horizon")
    delta = classify_trace_divergence_v4(left, right, common_primary_tick=common,
                                         observation_sequences=sequences, exact=True)
    p = delta["first_physical_divergence_tick"]
    gear = delta["first_gear_divergence_tick"]
    obs = delta["first_observation_divergence_tick"]
    policy = delta["first_policy_divergence_tick"]
    first, end = delta["first_mismatch_tick"], delta["prefix_end_applied_frame"]
    kind = delta["classification"]
    missing = min((e.missing_gear for e in (ref_evidence, cand_evidence)
                   if e.missing_gear is not None), default=None)
    drift = cmd_drift = structural_drift = None
    s = q = contact = error = clipped_tick = post_drift_tick = post_drift_gear = None
    missing_impulse = False
    try:
        a = (ref_evidence if isinstance(ref_evidence, _PhysicalTraceV44)
             else _physical_trace_v44(ref_row, ref_evidence))
        q = a.fifo.delay
        b = (cand_evidence if isinstance(cand_evidence, _PhysicalTraceV44)
             else _physical_trace_v44(cand_row, cand_evidence))
        missing_impulse = _missing_impulse_v44((a, b))
        a.fifo.require_symmetric(b.fifo)
        if a.scenario != b.scenario:
            error = "scenario_identity_mismatch"
        raw_drift = next((x[0] for x, y in zip(a.states, b.states) if x != y), None)
        raw_contact = min((event[0] for x, y in zip(a.contacts, b.contacts)
                           for event in (Counter(x) - Counter(y)) + (Counter(y) - Counter(x))), default=None)
        actual = next((x[0] for x, y in zip(a.controls, b.controls) if x[1][:-1] != y[1][:-1]), None)
        if actual != p:
            p = actual
            error = _UNEXPLAINED
        ego_stop = None if p is None else p + 1
        if raw_contact is None:
            contact = None
        else:
            left_cb = [(t, ch, act, oth, vec)
                       for ch, log in zip(("ego", "scene"), a.contacts) for t, act, oth, vec in log]
            right_cb = [(t, ch, act, oth, vec)
                        for ch, log in zip(("ego", "scene"), b.contacts) for t, act, oth, vec in log]
            contact = first_contact_mismatch_v44(left_cb, right_cb, stop=_callback_stop_v44(ego_stop, common))
        # At p+1 ego actuation and motion may change, but other actors'
        # commands were computed before the intervention took effect.
        stop = None if ego_stop is None else ego_stop + 1
        if raw_drift is not None and (stop is None or raw_drift < stop):
            drift, cmd_drift, structural_drift = _first_physical_drift_v44(
                ref_row, cand_row, a, b, raw_drift, stop=stop, ego_stop=ego_stop,
                feedback_primary=common if kind in ("post_contact_numerical_divergence", _GEAR_ONLY) else None,
                archived_diagnostic=a.diagnostic_only or b.diagnostic_only)
        else:
            drift = raw_drift
        # A full FIFO replay also checks applications after contact. Restricting
        # replay to the first contact would lose the source of a later action.
        ls = a.fifo.verify(left, physical=p)
        rs = b.fifo.verify(right, physical=p)
        if (policy is not None and a.fifo.limits and len(left) == len(right)
                and all(x is None for x in (error, p, gear, obs, raw_drift, raw_contact, missing))
                and not (missing_impulse or a.missing_actor or b.missing_actor or a.diagnostic_only or b.diagnostic_only)
                and a.physical_evidence_digest == b.physical_evidence_digest
                and _clipped_selections_match_v44(left, right, a.fifo)):
            clipped_tick, first, kind = policy, None, "none"
        if p is not None:
            if (ls and rs and policy is not None and policy <= ls[0] == rs[0]
                    and control_diverged_v44(ls[1], rs[1])
                    and control_diverged_v44(left[ls[0]]["receipt"]["u_selected"],
                                             right[rs[0]]["receipt"]["u_selected"])):
                s = ls[0]
            else:
                error = _UNEXPLAINED
    except ActuationMismatchV4 as exc:
        error = exc.reason
    except (MissingActorMismatchV44, RigidGeometryMismatchV44) as exc:
        # Structural mismatches fail prefix validation before a state hash exists.
        drift = structural_drift = exc.tick
        error = "missing_physical_evidence"
    except (KeyError, TypeError, ValueError, OverflowError, IndexError, AttributeError):
        error = "missing_physical_evidence"

    f = None if p is None else p + 1
    horizon = min(len(left), len(right))
    first = min((t for t in (first, p, drift, contact, missing) if t is not None), default=None)
    if first is None and error is None:
        # A within-tolerance impulse can verify a common primary, but a
        # no-divergence receipt commits to the entire exact callback tape.
        first = raw_contact
    # Rigid geometry and actor presence must match through p + 1, or the
    # entire matched horizon when there is no applied intervention.
    if structural_drift is not None and structural_drift <= (horizon if f is None else f):
        error = "pre_divergence_physics_mismatch"
    # A verified FIFO response to later observation drift cannot establish
    # an independent intervention.
    elif (kind == "post_contact_numerical_divergence" and common is not None
            and error is None and missing is None and obs is not None and obs >= common
            and (cmd_drift is None or cmd_drift > common)
            and (drift is None or drift >= common) and (contact is None or contact > common)
            and all(t is None or t >= obs for t in (policy, p, gear))):
        # Preserve the measured response for the departure veto only.
        post_drift_tick, post_drift_gear = p, gear
        p = s = f = gear = None
        end = min(end, obs)
    elif missing is not None:
        error = "missing_applied_gear"
    elif cmd_drift is not None and (
            common is not None and cmd_drift <= common
            or f is not None and cmd_drift <= f):
        error = "pre_divergence_physics_mismatch"
    elif gear is not None and (p is None or gear < p):
        error = _GEAR_ONLY
    elif drift is not None and (drift < f if f is not None else common is None or drift < common):
        error = "pre_divergence_physics_mismatch"
    elif contact is not None and f is not None:
        error = "pre_divergence_contact_mismatch"
    elif obs is not None and (p is None or obs <= p):
        error = error or "observation_mismatch"
    elif p is not None:
        if c is not None and f > c and common is None:
            error = "unmatched_primary"
        elif kind != "policy_command_divergence" or s is None:
            error = error or _UNEXPLAINED
    elif policy is not None and clipped_tick is None:
        # A selection still in the FIFO at termination has no measured effect.
        # Only verified symmetric clipping can discharge a policy difference
        # on otherwise matching tapes.
        error = error or "unmatched_prefix"
    elif first is None and (ref_row["safe"] != cand_row["safe"] or any(
            ref_row["metrics"].get(k) != cand_row["metrics"].get(k) for k in (
                "completed", "timeout", "geometric_completed", "follower_tracking_ok", "legal"))):
        error = "outcome_mismatch"
    elif first is not None and (common is None or first < common or contact is not None and contact <= common):
        error = "unmatched_end" if first == end and len(left) != len(right) else "unmatched_prefix"

    post = False
    if error:
        outcome = EpisodeCouplingOutcome(False, False, None, first if first is not None else 0, error)
    elif p is not None and common is not None and f >= common:
        post = f > common
        reason = "post_primary_policy_divergence" if post else "impact_interval_ambiguity"
        outcome = EpisodeCouplingOutcome(False, False, None, first, reason)
    elif p is not None:
        outcome = EpisodeCouplingOutcome(True, True, first, None, "applied_divergence", f)
    elif first is None:
        outcome = EpisodeCouplingOutcome(True, False, None, None, "no_divergence")
    elif len(left) != len(right) and first == horizon:
        outcome = EpisodeCouplingOutcome(False, False, None, first, "unmatched_end")
    elif common is not None and any(t is not None and common <= t <= horizon
                                    for t in (obs, drift, contact, raw_contact)):
        kind = "post_contact_numerical_divergence"
        outcome = EpisodeCouplingOutcome(False, False, None, first, kind)
    else:
        error = "unmatched_prefix"
        outcome = EpisodeCouplingOutcome(False, False, None, first, error)
    receipt = dict(asdict(outcome), schema="direct-edge-v4/4", divergence_kind=kind,
                   selection_tick=s, actuation_source_tick=s, fifo_delay=q,
                   applied_decision_tick=p, effective_state_frame=f, contact_frame=c,
                   ref_first_contact_tick=c, first_gear_divergence_tick=gear, missing_gear_tick=missing,
                   missing_contact_impulse=missing_impulse, prefix_verified=error is None,
                   verified_post_primary_policy_divergence=post)
    if clipped_tick is not None and not error:
        receipt["clipped_ineffective_policy_diff_tick"] = clipped_tick
    if post_drift_tick is not None:
        receipt["post_drift_applied_decision_tick"] = post_drift_tick
    if post_drift_gear is not None:
        receipt["post_drift_gear_divergence_tick"] = post_drift_gear
    if outcome.reason == "post_contact_numerical_divergence":
        receipt["matched_horizon"] = horizon
    return build_direct_edge_evidence_v44(
        strict_receipt=receipt, ref_contact=ref, cand_contact=cand,
        ref_safe=ref_row["safe"], cand_safe=cand_row["safe"],
        scenario_identity_match=error is None, observations_match=error is None,
        earlier_scene_contact_mismatch=error is not None,
        prefix_end_applied_frame=end, first_mismatch_tick=first)


def _reconstruct_validated_edge_v4(ref_row, cand_row, ref_evidence, cand_evidence):
    """Reuse one validated contact log per arm across direct comparisons."""
    from .receipts import (
        _ASYMMETRIC_LIMITS, _GEAR_ONLY, _UNEXPLAINED, ActuationMismatchV4,
        EpisodeCouplingOutcome, build_direct_edge_evidence_v4,
    )
    from .tree_telemetry import classify_trace_divergence_v4, control_diverged

    ref, ref_events, ref_missing, ref_fifo = ref_evidence
    cand, cand_events, cand_missing, cand_fifo = cand_evidence
    identity = _scenario_identity_v4(ref_row)
    matched = identity is not None and identity == _scenario_identity_v4(cand_row)
    left, right = ref_row["run"]["decisions"], cand_row["run"]["decisions"]
    common = (ref.first_tick if ref.first_tick == cand.first_tick
              and ref.primary_roles == cand.primary_roles else None)
    delta = classify_trace_divergence_v4(left, right, common_primary_tick=common)
    kind = delta["classification"]
    observed = delta["first_observation_divergence_tick"]
    physical = delta["first_physical_divergence_tick"]
    policy = delta["first_policy_divergence_tick"]
    gear = delta["first_gear_divergence_tick"]
    applied = None if physical is None else left[physical]["applied_frame"] - left[0]["frame"]
    contact = min((event[0] for event in ref_events ^ cand_events), default=None)
    missing = min((t for t in (ref_missing, cand_missing) if t is not None), default=None)
    end = min(t for t in (delta["prefix_end_applied_frame"], missing) if t is not None)
    first = min((t for t in (delta["first_mismatch_tick"], contact, missing) if t is not None), default=None)
    outcomes = ("completed", "geometric_completed", "follower_tracking_ok", "timeout", "legal", "script_executed")
    if first is None and (ref_row["safe"] != cand_row["safe"] or any(
            ref_row["metrics"].get(k) != cand_row["metrics"].get(k) for k in outcomes)):
        first = len(left)

    # A change in the selected command can precede actual actuation by several
    # ticks. The coupled observation and contact prefix must cover that lag.
    source = attribution_error = None
    failure_tick = first if matched else 0
    try:
        # Worker replay already resolved all declarations, including the first
        # decision. Direct callers must establish the same episode-wide limits.
        ref_fifo = ref_fifo or ActuationFIFOV4.from_row(ref_row)
        cand_fifo = cand_fifo or ActuationFIFOV4.from_row(cand_row)
        ref_fifo.require_symmetric(cand_fifo)
        ref_source = ref_fifo.verify(left, physical=physical, contact=ref.first_tick)
        cand_source = cand_fifo.verify(right, physical=physical, contact=ref.first_tick)
        # At the credited FIFO source both the raw offers and their clipped
        # commands must differ. A previous clipped-away offer is insufficient.
        if (ref_source and cand_source and policy is not None and policy <= ref_source[0] == cand_source[0]
                and control_diverged(ref_source[1], cand_source[1])):
            tick = ref_source[0]
            if control_diverged(left[tick]["receipt"]["u_selected"], right[tick]["receipt"]["u_selected"]):
                source = tick
    except ActuationMismatchV4 as exc:
        attribution_error = exc
        first = min(first, exc.tick) if first is not None else exc.tick
        end = min(end, exc.tick)
    failures = []
    if observed is not None and (physical is None or observed <= physical):
        failures.append((observed, "observation_mismatch"))
    if contact is not None and (applied is None or contact < applied):
        failures.append((contact, "pre_divergence_contact_mismatch"))
    if attribution_error and attribution_error.reason == _ASYMMETRIC_LIMITS:
        reason, failure_tick = attribution_error.reason, attribution_error.tick
    elif not matched:
        reason = "scenario_identity_mismatch"
    elif missing is not None:
        reason = "missing_applied_gear"
    elif attribution_error:
        reason, failure_tick = attribution_error.reason, attribution_error.tick
    elif gear is not None and (physical is None or gear < physical):
        reason = _GEAR_ONLY
    elif physical is not None and source is None and (common is None or physical <= common):
        reason = _UNEXPLAINED
    elif failures:
        reason = min(failures)[1]
    elif common is not None and physical is not None and (physical >= common or first >= common - 1):
        reason = "common_contact_boundary"
    elif physical is not None:
        reason = "applied_divergence"
    elif first is not None:
        reason = "unmatched_end" if len(left) != len(right) else "outcome_mismatch"
    else:
        reason = "no_divergence"

    if reason == "applied_divergence":
        receipt = EpisodeCouplingOutcome(True, True, policy, None, reason, applied)
        boundary = applied
    elif reason == "no_divergence":
        receipt = EpisodeCouplingOutcome(True, False, None, None, reason)
        boundary = len(left) + 1
    else:
        receipt = EpisodeCouplingOutcome(False, False, None, failure_tick, reason)
        boundary = common if common is not None else len(left) + 1
    return build_direct_edge_evidence_v4(
        strict_receipt=receipt, actuation_source_tick=source,
        ref_contact=ref, cand_contact=cand,
        ref_safe=ref_row["safe"], cand_safe=cand_row["safe"], scenario_identity_match=matched,
        observations_match=missing is None and (observed is None or observed >= boundary),
        earlier_scene_contact_mismatch=contact is not None and contact < boundary,
        prefix_end_applied_frame=end, first_mismatch_tick=first, divergence_kind=kind)


def _pair_report(partitions):
    summaries = {}
    missing = uncoupled = 0
    for partition, pairs in partitions.items():
        summary = summaries[partition] = {}
        for name, receipts in pairs.items():
            absent = sorted(k for k, result in receipts.items() if result is None)
            failures = {k: asdict(r) for k, r in receipts.items()
                        if r is not None and not r.coupled_through_divergence}
            missing += len(absent)
            uncoupled += len(failures)
            summary[name] = dict(expected=len(receipts), coupled=len(receipts) - len(absent) - len(failures),
                                 diverged=sum(r.diverged for r in receipts.values() if r is not None),
                                 missing=absent, uncoupled=failures)
    return dict(missing_pairs=missing, uncoupled_pairs=uncoupled, direct_pair_couplings=summaries)


def _overlay_report(panels, candidates, pairs, *, support_ok=True, panel_complete=True, retention_contract=None):
    """Score the standalone route separately, using actual safety and native burden."""
    burden = {e.episode_id: e.burden for e in candidates}

    def outcomes(arm):
        for key, panel in sorted(panels.items()):
            row = panel[arm]
            episode = "/".join(key)
            yield DevEpisodeOutcome(
                episode, row["family_uid"], key[1], row["safe"],
                contact_profile=row.get("contact_profile"), legal=row.get("legal"),
                rescue_eligible=row.get("rescue_eligible"), burden=burden[episode] if arm == TREE else 0.)

    verdict = qualify_standalone_overlay(
        outcomes("B0"), outcomes("B0_emg"), outcomes(TREE),
        b5_outcomes=outcomes("B5") if "native_to_b5" in pairs else None, pair_couplings=pairs,
        support_ok=support_ok, panel_complete=panel_complete, retention_contract=retention_contract)
    return verdict.to_dict()


class OverlayPanel:
    """A fixed design shared by all isolated loads, including their stack checks."""

    def __init__(self, partition, manifest, *, registration=None, archived=None, excluded_root_ids=(),
                 attempt_audit=None):
        matrix = _scripts().matrix
        self.stage = partition
        self.manifest = manifest
        self.registration = registration
        if registration:
            check_stage_pin(registration, partition, manifest["sha256"])
        self.archived = archived
        self.stack = None
        rows = matrix._partition_roots(manifest, partition)
        excluded = tuple(excluded_root_ids)
        if partition == "dev_criticality":
            if (manifest["n_dev"] != 24 or len(rows) != 96 or len({r["family_uid"] for r in rows}) != 24
                    or len(excluded) != 12 or any(type(i) is not int for i in excluded)
                    or set(excluded) != FROZEN_CRITICALITY_EXCLUSIONS):
                raise ValueError("expected the original 24-family Criticality design and frozen exclusions")
        elif excluded:
            raise ValueError("root exclusions are restricted to DEV Criticality")
        self.roots = {str(r["root_id"]): r for r in rows if r["root_id"] not in excluded}
        families = defaultdict(set)
        for row in self.roots.values():
            families[row["family_uid"]].add(row["mechanism"])
        regimes = matrix.ALLOWED_REGIMES[partition]
        self.expected = {(uid, regime, "exogenous") for uid in self.roots for regime in regimes}
        if (len(self.expected) != STAGE_CELLS[partition] or len(self.roots) != 4 * len(families)
                or any(v != set(matrix.MECHANISMS) for v in families.values())):
            raise ValueError(f"wrong {partition} family or mechanism coverage")
        self.references = {}
        self.reference_trajectory_digests = {}
        self.family_count = len(families)
        self.attempts = [] if attempt_audit is None else attempt_audit

    def load(self, paths, arms, *, candidate=None, support=None, raw_harms=None):
        loop = _scripts()
        matrix = loop.matrix
        hashes = defaultdict(dict)
        observed = {}
        stage = self.stage
        migrated = (self.registration or {}).get("seal_migration")
        pinned_sources = source_hashes_at(PROJECT, PIN) if migrated else None

        def rows(path):
            yield from matrix.iter_jsonl(path, check_line=lambda line: _check_stage_line(line, stage))

        def verify(row):
            key = str(row["root_id"]), row["regime"], row["timing"]
            arm, run = row["arm"], row["run"]
            root = self.roots.get(key[0])
            if (key not in self.expected or arm not in arms or row["root"] != root
                    or row["root_id"] != root["root_id"] or row["mechanism"] != root["mechanism"]
                    or "regimes" in row or any(x.get("partition", stage) != stage for x in (row, run))
                    or run["source_manifest_digest"] != self.manifest["sha256"]):
                raise ValueError(f"episode outside {stage} assignment")
            if row["status"] == "FAIL":
                return  # The loader retains every prior attempt and rejects unresolved cells.
            metrics, seal = row["metrics"], row["seal"]
            if (not seal["sources"] or run["seed"] != matrix.fixtures.SEED + root["root_id"]
                    or run["prehistory_s"] != root["prehistory_s"]
                    or run["follower_cohort"] not in matrix.FOLLOWER_COHORTS
                    or any(run["versions"][k].split("-")[0] != "0.9.15" for k in ("client", "server"))):
                raise ValueError("unbound overlay execution stack")
            stack = seal["sources"], seal["code_commit"], run["versions"], run["follower_cohort"]
            if self.stack is None:
                self.stack = stack
            if self.stack != stack:
                raise ValueError("mixed execution stacks across policies")
            loop._verify_trajectory(root, run, metrics, stage)
            if (metrics["script_executed"] is not True or metrics["follower_tracking_ok"] is not True
                    or not matrix._follower_tracking_ok(key[1], run["timeline"], metrics)
                    or row["safe"] != matrix._adjudicate(run, metrics, seal["settings"])):
                raise ValueError("unverified overlay outcome")
            if arm == TREE:
                config = run["config"]
                if (not support or any(run.get(k) != v for k, v in support.items())
                        or config.get("library_version") != "v3" or config.get("allow_learned_residual")
                        or config.get("discover_prior_probe")):
                    raise ValueError("unbound tree, support or authority")
            name = candidate if arm == TREE else arm
            if migrated and not hashes[arm]:
                old = dict(seal, code_commit=PIN, sources=pinned_sources)
                if matrix._recorded_seal(arm, run, old).digest() != migrated[name]["old_policy_seal"]:
                    raise ValueError("active worker settings differ from original policy")
            if self.archived is not None:
                meta = {k: run[k] for k in (*matrix._TREE_AUTHORITY_FIELDS, "prior_sha256", "support_digest",
                                              "tree_sha256", "tree_file_sha256", "config", "versions") if k in run}
                previous = self.archived.setdefault(name, (meta, seal))
                if previous[1] != seal or previous[0].get("settings_digest") != meta.get("settings_digest"):
                    raise ValueError("different archived policy across DEV panels")
            # Each validated trace digest already binds packet, command and controller memory.
            hashes[arm]["/".join(key)] = make_packet_digest([
                [(d.get("frame"), d.get("applied_frame"), d["receipt"]["trace_digest"]) for d in run["decisions"]],
                run["timeline"].get("observation_start_frame"), run["actors"], run["collisions"],
                run.get("scene_contacts", []), metrics, row["safe"]])
            if isinstance(self, OverlayPanelV3):
                observed[key, arm] = self._observed_trajectory(row, hashes[arm]["/".join(key)])

        first_attempt = len(self.attempts)
        try:
            panels, seals, parity, failures = matrix._load_panels(
                _paths(paths), on_row=verify, iter_rows=rows, retain_traces=True, normalize_contacts=True,
                allow_certification=stage == "certification", allow_sealed_replication=stage == "replication_sealed",
                attempt_audit=self.attempts, raw_harms=raw_harms, engineering_screen=True, require_decision_frames=True)
        finally:
            for attempt in self.attempts[first_attempt:]:
                attempt["policy_name"] = candidate if attempt["arm"] == TREE else attempt["arm"]
                attempt["partition"] = stage
        if (failures or set(panels) != self.expected or set(seals) != set(arms)
                or any(set(p) != set(arms) for p in panels.values())):
            raise ValueError(f"incomplete {stage} panel")
        if self.registration or self.archived is not None:
            for arm, seal in seals.items():
                name = candidate if arm == TREE else arm
                if self.registration:
                    expected = self.registration["active_seals"][name]
                elif arm == TREE:
                    expected = AUTHORITATIVE_5664036_ENTRANTS[name]["original_policy_seal"]
                else:
                    expected = AUTHORITATIVE_5664036_COMPARATORS[name]
                if seal.digest() != expected:
                    raise ValueError(f"wrong {name} policy seal")
        for (key, arm), trajectory in observed.items():
            panels[key][arm]["trajectory"] = trajectory
        self.reference_trajectory_digests.update(
            {arm: canonical_digest(hashes[arm]) for arm in COMPARATORS if arm in arms})
        return panels, seals, parity


    def evaluate(self, panels, *, support_ok):
        loop = _scripts()
        matrix = loop.matrix
        pairs = _direct_pairs(panels, self.expected, ARMS)
        counts = _pair_report({self.stage: pairs})
        complete = (set(panels) == self.expected and all(p.keys() == ARMS for p in panels.values())
                    and len(pairs) == 4 and not counts["missing_pairs"])
        if not complete or counts["uncoupled_pairs"]:
            raise ValueError(f"incomplete or uncoupled {self.stage} panel: "
                             f"{counts['missing_pairs']} missing, {counts['uncoupled_pairs']} uncoupled")
        candidates, vectors, timelines = [], {}, {}
        for key, panel in sorted(panels.items()):
            uid, regime, _ = key
            episode = "/".join(key)
            timelines[episode] = {arm: row["normalized_contacts"] for arm, row in panel.items()}
            base, trial = panel["B0"], panel[TREE]
            burden = 0.
            if regime in ("N", "R"):
                speed = matrix._root_physics(self.roots[uid])["ego_speed_mps"]
                motion = base["motion"], trial["motion"]
                burden = matrix.telemetry.compute_legacy_profile_burden(*motion, v_ref=speed)
                vectors[episode] = matrix.telemetry.compute_full_horizon_burden(*motion, v_ref=speed)
            candidates.append(DevEpisodeOutcome(episode, trial["family_uid"], regime, trial["safe"],
                                                 burden=burden, legal=trial["legal"]))
        legacy, full = loop._burden_summary(candidates, vectors)
        binding = self.stage in ("unopened_confirmation", "certification")
        report = _overlay_report(panels, candidates, pairs, support_ok=support_ok,
                                        panel_complete=complete, retention_contract="option_b" if binding
                                        else "descriptive")
        if (report["uncoupled_pairs"] or report["missing_pairs"] or "missing_contact_clock" in report["failed_gates"]
                or report["retention_report"] is None):
            raise ValueError("invalid overlay comparison evidence")
        report.update(support_ok=support_ok, panel_complete=complete, cells_per_arm=len(panels),
                      root_count=len(self.roots), family_count=self.family_count,
                      direct_edge_count=sum(map(len, pairs.values())), manifest_sha256=self.manifest["sha256"],
                      direct_pair_couplings=counts["direct_pair_couplings"],
                      reference_trajectory_digests=dict(self.reference_trajectory_digests),
                      normalized_contact_timelines=timelines, full_horizon_burden=full,
                      burden_report=dict(c_n=legacy["N"], c_r=legacy["R"]),
                      legality_ok=all(e.legal is True for e in candidates if e.regime in ("N", "R")))
        return report, pairs

    def compare(self, reference_shards, candidates, supports, *, executor=None):
        if executor is None:
            self.references, _, _ = self.load(reference_shards, COMPARATORS)
            trials = ((name, self.load(paths, {TREE}, candidate=name, support=supports[name]))
                      for name, paths in candidates.items())
        else:
            trials = self._parallel_dev_loads(executor, reference_shards, candidates, supports)
        reports = {}
        for name, (loaded, seals, _) in trials:
            support = supports[name]
            panels = {key: {**refs, **loaded[key]} for key, refs in self.references.items()}
            report, _ = self.evaluate(panels, support_ok=bool(support))
            report.update(tree_sha256=support["tree_sha256"], leaf_support_sha256=support["support_digest"],
                          active_policy_seal=seals[TREE].digest())
            reports[name] = report
        return reports

    def _parallel_dev_loads(self, executor, reference_shards, candidates, supports):
        """One job per independent policy. Never send a loaded reference panel to a worker."""
        if self.stage not in ("dev_criticality", "discover") or self.archived is None:
            raise ValueError("parallel loads require archived DEV panels")
        refs = _paths(reference_shards)
        # HPC archives use one named file per reference. Keep combined or
        # striped inputs together so all attempts for an arm share one reader.
        labels = [Path(path).name.removesuffix(".gz").removesuffix(".jsonl") for path in refs]
        if len(labels) == len(COMPARATORS) and set(labels) == set(COMPARATORS):
            groups = [(None, [path], (arm,), None) for arm, path in zip(labels, refs)]
        else:
            groups = [(None, refs, COMPARATORS, None)]
        groups.extend((name, paths, (TREE,), supports[name]) for name, paths in candidates.items())
        # Snapshot the design before consuming any results. The previous DEV
        # stage's worker resets remain bound in every independent reader.
        design = copy(self)
        design.attempts, design.archived = [], self.archived.copy()
        design.references, design.reference_trajectory_digests = {}, {}
        jobs = deque(executor.submit(_load_dev_group, design, *group) for group in groups)
        # Always reconcile stacks, attempts and references in input order.
        for name, _, arms, _ in groups:
            result, stack, archived, hashes, attempts, error = jobs.popleft().result()
            self.attempts.extend(attempts)
            if error is not None:
                raise ValueError(error)
            if self.stack is None:
                self.stack = stack
            if self.stack != stack:
                raise ValueError("mixed execution stacks across policies")
            for arm in arms:
                policy = name or arm
                self.archived[policy] = archived[policy]
            if name is None:
                self.reference_trajectory_digests.update(hashes)
                for key, panel in result[0].items():
                    self.references.setdefault(key, {}).update(panel)
            else:
                yield name, result


def _load_dev_group(panel, name, paths, arms, support):
    try:
        result = panel.load(paths, arms, candidate=name, support=support)
    except _INVALID_INPUT as exc:
        return None, None, None, None, panel.attempts, str(exc)
    return result, panel.stack, panel.archived, panel.reference_trajectory_digests, panel.attempts, None


def readjudicate_panel(partition, manifest, reference_shards, candidate_shards_by_name,
                       tree_and_support_paths, archived, *, excluded_root_ids=(), attempt_audit=None, executor=None):
    if partition not in ("dev_criticality", "discover") or set(candidate_shards_by_name) != set(ENTRANTS):
        raise ValueError("expected three frozen DEV overlays")
    design = dev_criticality_v1 if partition == "dev_criticality" else dev_manifest_v2
    panel = OverlayPanel(partition, design._verify(read_document(manifest)), archived=archived,
                         excluded_root_ids=excluded_root_ids, attempt_audit=attempt_audit)
    supports = {name: verify_support(AUTHORITATIVE_5664036_ENTRANTS[name], tree_and_support_paths[name])
                for name in ENTRANTS}
    reports = panel.compare(reference_shards, candidate_shards_by_name, supports, executor=executor)
    families = sorted({r["family_uid"] for r in panel.roots.values()})
    for report in reports.values():
        report.update(original_policy_seal=report["active_policy_seal"],
                      manifest_sha256=panel.manifest["sha256"], family_uids=families)
        if partition == "dev_criticality" and "excluded_manifest_sha256" in panel.manifest:
            report["excluded_manifest_sha256"] = panel.manifest["excluded_manifest_sha256"]
    return reports


def _bounded(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def _qualification_failures(row):
    """Reconstruct the common screen gates from explicit evidence."""
    if (any(type(row[k]) is not bool for k in ("support_ok", "panel_complete", "legality_ok"))
            or any(type(row[k]) is not int or row[k] < 0 for k in ("missing_pairs", "uncoupled_pairs"))
            or any(type(row[k]) is not list for k in ("incremental_harm_atoms", "extra_native_harm_atoms",
                                                       "failed_gates"))
            or not _bounded(row["delta_e_vs_emg"], -1, 1)
            or any(not _bounded(row[k], 0, sys.float_info.max) for k in ("c_n", "c_r"))):
        raise ValueError("invalid qualification evidence")
    return [name for name, bad in (
        ("incremental_harm", row["incremental_harm_atoms"]),
        ("extra_native_harm_atoms", row["extra_native_harm_atoms"]),
        ("c_n", row["c_n"] > .05), ("c_r", row["c_r"] > .05), ("legality", not row["legality_ok"]),
        ("uncoupled_pairs", row["uncoupled_pairs"]), ("missing_pairs", row["missing_pairs"]),
        ("incomplete_panel", not row["panel_complete"]), ("support_ok", not row["support_ok"]),
        ("delta_e_vs_emg", row["delta_e_vs_emg"] <= 0),
    ) if bad]


def _check_coverage(row, stage):
    cells = STAGE_CELLS[stage]
    roots = cells // len(_scripts().matrix.ALLOWED_REGIMES[stage])
    counts = dict(cells_per_arm=cells, direct_edge_count=cells * 4, root_count=roots, family_count=roots // 4)
    if (row["protocol_digest"] != OVERLAY_PROTOCOL_V2_DIGEST
            or any(type(row[k]) is not int or row[k] != v for k, v in counts.items())):
        raise ValueError(f"invalid {stage} protocol or coverage")
    # Compact DEV summaries may omit the edge ledger. Confirmation may not.
    ledgers = [row[k] for k in ("direct_pair_couplings", "pair_audit") if k in row]
    if stage == "unopened_confirmation" and "direct_pair_couplings" not in row:
        raise ValueError("missing Confirmation direct edges")
    for ledger in ledgers:
        edges = ledger.get(stage, ledger)
        if (set(edges) != set(_DIRECT_PAIRS) - {"parent_to_candidate"} or any(
                any(type(r[k]) is not int or r[k] != cells for k in ("expected", "coupled"))
                or type(r["diverged"]) is not int or not 0 <= r["diverged"] <= cells
                or r["missing"] != [] or r["uncoupled"] != {}
                for r in edges.values())):
            raise ValueError(f"incomplete {stage} direct edges")
        if stage == "unopened_confirmation":
            gains = max(0, row["net_verified_E"]) + max(0, row["net_verified_ER"])
            if edges["emergency_to_candidate"]["diverged"] < gains:
                raise ValueError("Confirmation gains exceed emergency-to-candidate divergences")
            retention = row["retention_report"]
            if (edges["native_to_b5"]["diverged"] < retention["pooled_denominator"]
                    or edges["native_to_candidate"]["diverged"] < retention["pooled_numerator"]):
                raise ValueError("Confirmation rescues exceed native direct-edge divergences")


def _check_effects(row):
    for regime in ("E", "ER"):
        net, delta = row["net_verified_" + regime], row["delta_" + regime.lower() + "_vs_emg"]
        if (type(net) is not int or abs(net) > row["root_count"] or not _bounded(delta, -1, 1)
                or abs(delta - net / row["root_count"]) > 1e-9):
            raise ValueError("inconsistent verified gains and effect estimates")
    if row["net_verified_E"] <= 0:
        raise ValueError("nonpositive verified E gain")


def _family_set(values, count):
    if (not isinstance(values, list) or len(values) != count
            or any(not isinstance(uid, str) or not uid.strip() for uid in values) or len(set(values)) != count):
        raise ValueError("incomplete or duplicate panel family identities")
    return set(values)


def manifest_families(manifest, partition):
    return {r["family_uid"] for r in manifest["scenarios"] if r["partition"] == partition}


def check_dev_exclusion(stage, design, families, held_out, discover_digest):
    # Older W17 summaries omit the exclusion witness. When present it is the
    # digest of the whole dev-roots/2 design, including both sealed partitions.
    if stage == "dev_criticality" and design.get("excluded_manifest_sha256", discover_digest) != discover_digest:
        raise ValueError("Criticality exclusion differs from the Discover manifest")
    if not families.isdisjoint(held_out):
        raise ValueError(f"{stage} overlaps Selection or Confirmation families")


def validate_dual_dev_evidence(dual_dev_evidence, registration, *, selection_manifest=None, official_xmls=None):
    """Check the pinned W17 replay before any sealed collection or Selection scoring."""
    reg = registration
    evidence = read_document(dual_dev_evidence)
    if (not isinstance(evidence, Mapping) or evidence.get("status") != "READJUDICATED_DEV_PASS"
            or canonical_digest(evidence) != reg["before_selection"]["runtime_equivalence_and_DEV_readjudication_digest"]):
        raise ValueError("unverified DEV replay receipt or status")
    pins = reg["before_selection"]["stage_specific_manifest_digests"]
    manifest = None
    if selection_manifest is not None:
        manifest = dev_manifest_v2._verify(read_document(selection_manifest), official_xmls=official_xmls)
        check_stage_pin(reg, "selection", manifest["sha256"])
        selected = manifest_families(manifest, "selection")
        confirmation = manifest_families(manifest, "unopened_confirmation")
        discovered = manifest_families(manifest, "discover")
    else:
        # Replication and certification use other designs. Their independent
        # Selection lock pins the same v2 digest and the entire W17 receipt.
        selected = _family_set(evidence.get("selection_family_uids"), 4)
        confirmation = set()
        discovered = None
    if "selection_family_uids" in evidence and _family_set(evidence["selection_family_uids"], 4) != selected:
        raise ValueError("inconsistent W17 Selection families")
    if "confirmation_family_uids" in evidence:
        recorded = _family_set(evidence["confirmation_family_uids"], 12)
        if manifest is not None and recorded != confirmation:
            raise ValueError("inconsistent W17 Confirmation families")
        confirmation = recorded
    held_out = selected | confirmation
    evidence = evidence["dual_dev_evidence"]
    if set(evidence) != set(ENTRANTS):
        raise ValueError("missing shortlisted qualification")
    designs = {}
    for name, entry in reg["entrants"].items():
        for stage in ("discover", "dev_criticality"):
            row = evidence[name][stage]
            _check_coverage(row, stage)
            _check_effects(row)
            digest = row.get("manifest_sha256")
            _digest(digest)
            families = _family_set(row.get("family_uids"), row["family_count"])
            if designs.setdefault(stage, (digest, families)) != (digest, families):
                raise ValueError("mixed DEV replay designs")
            check_dev_exclusion(stage, row, families, held_out, pins["selection"])
            if stage == "discover" and (digest != pins["selection"] or discovered is not None and families != discovered):
                raise ValueError("Discover replay differs from the Selection design")
            if stage in pins:
                check_stage_pin(reg, stage, digest)
            if (row["status"] != PromotionStatus.QUALIFIED_STANDALONE_OVERLAY
                    or row["failed_gates"] != [] or _qualification_failures(row)
                    or row["active_policy_seal"] != reg["active_seals"][name]
                    or any(row[k] != entry[k] for k in ("tree_sha256", "leaf_support_sha256", "original_policy_seal"))):
                raise ValueError(f"unverified {stage} qualification for {name}")
    return manifest


def _winner(reg, name):
    entry = reg["entrants"][name]
    return dict(winner_name=name, winner_original_policy_seal=entry["original_policy_seal"],
                winner_active_policy_seal=reg["active_seals"][name], winner_tree_sha256=entry["tree_sha256"],
                winner_leaf_support_sha256=entry["leaf_support_sha256"])


def ranking_key(row):
    return (-(row["net_verified_E"] + row["net_verified_ER"]), row["c_n"] + row["c_r"],
            row["original_policy_seal_digest"])


_RANK_FIELDS = ("net_verified_E", "net_verified_ER", "c_n", "c_r")
_LOCK_FIELDS = (*_RANK_FIELDS, "status", "failed_gates", "delta_e_vs_emg", "uncoupled_pairs", "missing_pairs",
                "incremental_harm_atoms", "extra_native_harm_atoms", "support_ok", "panel_complete",
                "legality_ok", "active_policy_seal")


def _ranking(reg, verdicts):
    if set(verdicts) != set(ENTRANTS):
        raise ValueError("expected verdicts for all three entrants")
    survivors = []
    for name, row in verdicts.items():
        failed = _qualification_failures(row)
        status = PromotionStatus.REJECTED if failed else PromotionStatus.QUALIFIED_STANDALONE_OVERLAY
        if (row["status"] != status or row["failed_gates"] != failed
                or not row["panel_complete"] or not row["support_ok"] or row["missing_pairs"] or row["uncoupled_pairs"]
                or row["original_policy_seal"] != reg["entrants"][name]["original_policy_seal"]
                or row["active_policy_seal"] != reg["active_seals"][name]
                or any(type(row[k]) is not int or abs(row[k]) > 16 for k in _RANK_FIELDS[:2])
                or row["delta_e_vs_emg"] != row["net_verified_E"] / 16):
            raise ValueError(f"inconsistent Selection verdict for {name}")
        if not failed:
            survivors.append(dict(name=name, original_policy_seal_digest=row["original_policy_seal"],
                                  **{k: row[k] for k in _RANK_FIELDS}))
    return sorted(survivors, key=ranking_key)


def attempt_report(attempts):
    return dict(all_attempt_records=attempts, prior_contact_attempts=[a for a in attempts if a["prior_contact"]])


def _invalid(exc, attempts=()):
    return dict(status="STOP_INVALID_PANEL", automatic_stage3=False, failed_gates=[str(exc)],
                **attempt_report(list(attempts)))


def _invalid_selection(exc, attempts, sealed_audit_sink):
    # Do not echo shard contents, candidate identities or per-episode diagnostics.
    message = str(exc)
    reason = next((label for label in (
        "truncated or corrupt shard", "collision frame exceeds observed trajectory horizon",
        "snapshot frame exceeds observed trajectory horizon", "invalid collision frame",
        "retry exhaustion", "invalid retry history", "mixed or missing partition stamp",
        "unverified DEV replay receipt or status", "incomplete selection panel",
    ) if label in message), "invalid trajectory frames" if "frame" in message else "invalid Selection evidence")
    counts = defaultdict(Counter)
    for item in attempts:
        arm = item["arm"] if isinstance(item["arm"], str) and item["arm"] in ARMS else "unknown"
        status = item["status"] if item["status"] in ("PASS", "FAIL", "DISCARDED") else "unknown"
        counts[arm][status] += 1
    if sealed_audit_sink is not None:
        assert_no_forbidden_eval_path(sealed_audit_sink)
        path = Path(sealed_audit_sink)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation keeps existing shards and previous audits immutable.
        with open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
            json.dump(_invalid(exc, attempts), stream, sort_keys=True, allow_nan=False)
    return dict(status="STOP_INVALID_PANEL", automatic_stage3=False, failed_gates=[reason],
                redacted_attempt_summary={arm: dict(values) for arm, values in counts.items()})


def _registration_digest(registration):
    # A separately pinned lock can be appended after Selection without a circular hash.
    return canonical_digest({k: v for k, v in registration.items() if k != "selection_lock_digest"})


def _lock_pin(registration, expected):
    registered = registration.get("selection_lock_digest") if isinstance(registration, Mapping) else None
    if expected is None:
        expected = registered
    if expected is None:
        raise ValueError("independent expected_lock_digest is required")
    _digest(expected)
    if registered is not None and registered != expected:
        raise ValueError("conflicting independent Selection lock pins")
    return expected


def check_stage_pin(reg, stage, digest):
    receipts = reg.get("before_selection")
    pins = receipts.get("stage_specific_manifest_digests") if isinstance(receipts, dict) else None
    if not isinstance(pins, dict) or pins.get(stage) != digest:
        raise ValueError(f"unregistered {stage} manifest")
    _digest(digest)


_INVALID_INPUT = (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, IndexError,
                  OverflowError)


def evaluate_overlay_selection_only(registration, dual_dev_evidence, selection_manifest, reference_shards,
                                    candidate_shards_by_name, *, official_xmls=None, tree_and_support_paths=None,
                                    sealed_audit_sink=None):
    """Return no intermediate scores on invalid or incomplete evidence."""
    attempts = []
    try:
        registration = read_document(registration)
        reg = validate_overlay_registration(registration)
        manifest = validate_dual_dev_evidence(dual_dev_evidence, reg, selection_manifest=selection_manifest,
                                               official_xmls=official_xmls)
        if set(candidate_shards_by_name) != set(ENTRANTS) or set(tree_and_support_paths) != set(ENTRANTS):
            raise ValueError("expected exactly the three shortlisted candidates")
        supports = {name: verify_support(entry, tree_and_support_paths[name])
                    for name, entry in reg["entrants"].items()}
        panel = OverlayPanel("selection", manifest, registration=reg, attempt_audit=attempts)
        reports = panel.compare(reference_shards, candidate_shards_by_name, supports)
        opportunities = sum(k[1] == "E" and not p["B0_emg"]["safe"] and p["B0_emg"]["rescue_eligible"]
                            for k, p in panel.references.items())
        verdicts = {name: dict({k: report[k] for k in _LOCK_FIELDS},
                               original_policy_seal=reg["entrants"][name]["original_policy_seal"])
                    for name, report in reports.items()}
        ranking = _ranking(reg, verdicts)
        result = dict(candidates=reports, eligible_emergency_e_failures=opportunities,
                      reference_trajectory_digests=panel.reference_trajectory_digests, automatic_stage3=False,
                      ranking_table=ranking, **attempt_report(attempts))
        if not opportunities:
            return dict(result, status="STOP_NO_OPPORTUNITY")
        if not ranking:
            return dict(result, status="STOP_NO_WINNER")
        lock = dict(_winner(reg, ranking[0]["name"]), ranking_table=ranking, automatic_stage3=False,
                    selection_manifest_sha256=manifest["sha256"], registration_digest=_registration_digest(registration),
                    qualification_digest=reg["before_selection"]["runtime_equivalence_and_DEV_readjudication_digest"],
                    entrant_verdicts=verdicts,
                    comparator_trajectory_digests=panel.reference_trajectory_digests)
        lock["selection_lock_digest"] = canonical_digest(lock)
        return dict(result, status="LOCKED_SINGLE_WINNER", selection_lock=lock)
    except _INVALID_INPUT as exc:
        return _invalid_selection(exc, attempts, sealed_audit_sink)


def validate_selection_lock(selection_lock, registration, *, expected_lock_digest=None):
    """Bind an externally pinned lock and reconstruct the winner from every entrant."""
    registration = read_document(registration)
    reg = validate_overlay_registration(registration)
    return _verify_lock(read_document(selection_lock), reg, _registration_digest(registration), expected_lock_digest)


def _verify_lock(selection_lock, reg, registration_digest, expected_lock_digest):
    expected_lock_digest = _lock_pin(reg, expected_lock_digest)
    try:
        lock = dict(selection_lock)
        digest = lock.pop("selection_lock_digest")
        if (canonical_digest(lock) != digest or lock["automatic_stage3"] is not False
                or digest != expected_lock_digest
                or lock["qualification_digest"] != reg["before_selection"]["runtime_equivalence_and_DEV_readjudication_digest"]
                or lock["registration_digest"] != registration_digest):
            raise ValueError("invalid selection lock")
        check_stage_pin(reg, "selection", lock["selection_manifest_sha256"])
        _digest(lock["qualification_digest"])
        comparators = lock["comparator_trajectory_digests"]
        if set(comparators) != set(COMPARATORS):
            raise ValueError("incomplete comparator trajectory digests")
        for value in comparators.values():
            _digest(value)
        ranking = _ranking(reg, lock["entrant_verdicts"])
        if (not ranking or canonical_digest(lock["ranking_table"]) != canonical_digest(ranking)
                or any(lock[k] != v for k, v in _winner(reg, ranking[0]["name"]).items())):
            raise ValueError("winner substitution or inconsistent ranking")
        return ranking[0]["name"]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("incomplete selection lock") from exc


def evaluate_locked_overlay_confirmation(registration, selection_lock, confirmation_manifest, reference_shards,
                                         candidate_shards, *, official_xmls=None, tree_and_support_paths=None,
                                         expected_lock_digest=None):
    registration = read_document(registration)
    expected_lock_digest = _lock_pin(registration, expected_lock_digest)
    attempts = []
    try:
        reg = validate_overlay_registration(registration)
        lock = read_document(selection_lock)
        reg_digest = _registration_digest(registration)
        name = _verify_lock(lock, reg, reg_digest, expected_lock_digest)
        if isinstance(candidate_shards, Mapping):
            if set(candidate_shards) != {name}:
                raise ValueError("candidate substitution")
            candidate_shards = candidate_shards[name]
        paths = tree_and_support_paths[name] if isinstance(tree_and_support_paths, Mapping) else tree_and_support_paths
        support = verify_support(reg["entrants"][name], paths)
        stage = "unopened_confirmation"
        manifest = dev_manifest_v2._verify(read_document(confirmation_manifest), official_xmls=official_xmls)
        if manifest["sha256"] != lock["selection_manifest_sha256"]:
            raise ValueError("confirmation design differs from the locked v2 design")
        panel = OverlayPanel(stage, manifest, registration=reg, attempt_audit=attempts)
        report = panel.compare(reference_shards, {name: candidate_shards}, {name: support})[name]
        passed = report["status"] == PromotionStatus.QUALIFIED_STANDALONE_OVERLAY
        return dict(report, **_winner(reg, name), **attempt_report(attempts),
                    selection_lock=lock, selection_lock_digest=lock["selection_lock_digest"],
                    registration_digest=reg_digest, confirmation_cells=report["cells_per_arm"],
                    expected_edges=report["direct_edge_count"],
                    status="PASSED_OVERLAY_CONFIRMATION" if passed else PromotionStatus.REJECTED)
    except _INVALID_INPUT as exc:
        return _invalid(exc, attempts)


def validate_confirmation_report(confirmation, registration, *, expected_lock_digest=None):
    registration = read_document(registration)
    reg = validate_overlay_registration(registration)
    return _verify_confirmation(read_document(confirmation), reg, _registration_digest(registration), expected_lock_digest)


def _verify_confirmation(report, reg, registration_digest, expected_lock_digest):
    try:
        lock = report["selection_lock"]
        name = _verify_lock(lock, reg, registration_digest, expected_lock_digest)
        check_stage_pin(reg, "unopened_confirmation", report["manifest_sha256"])
        _check_coverage(report, "unopened_confirmation")
        _check_effects(report)
        if report["incremental_harm_atoms"] == [] and report["net_verified_ER"] < 0:
            raise ValueError("negative Confirmation E_R gain without incremental harm")
        if "burden_report" in report and any(
                not _bounded(report["burden_report"][key], 0, .05) or report["burden_report"][key] != report[key]
                for key in ("c_n", "c_r")):
            raise ValueError("contradictory Confirmation burden")
        native = deserialize_harm_atoms(report["native_harm_atoms"])
        inherited = deserialize_harm_atoms(report["m_native_harm_atoms"])
        extra = native - inherited
        if extra or extra != deserialize_harm_atoms(report["extra_native_harm_atoms"]):
            raise ValueError("unmatched Confirmation harm atoms")
        retention = RetentionReport.from_dict(report["retention_report"])
        if (report["status"] != "PASSED_OVERLAY_CONFIRMATION" or report["failed_gates"] != []
                or report["registration_digest"] != registration_digest
                or report["selection_lock_digest"] != lock["selection_lock_digest"]
                or report["manifest_sha256"] != lock["selection_manifest_sha256"]
                or any(report[k] != v for k, v in _winner(reg, name).items())
                or report["active_policy_seal"] != lock["winner_active_policy_seal"]
                or report["tree_sha256"] != lock["winner_tree_sha256"]
                or report["leaf_support_sha256"] != lock["winner_leaf_support_sha256"]
                or report["confirmation_cells"] != 240 or report["expected_edges"] != 960
                or _qualification_failures(report) or retention.incremental_B_pass is not True
                or abs(report["delta_e_vs_emg"] - report["net_verified_E"] / 48) > 1e-12):
            raise ValueError("contradictory Confirmation evidence")
        return name
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("incomplete Confirmation evidence") from exc


def evaluate_incremental_overlay_release(confirmation_report, certificate, *, registration,
                                         burden_report, legality_ok, support_ok, expected_lock_digest=None,
                                         expected_assignment_map_digest=None,
                                         expected_assignment_map: Mapping[str, tuple] | None = None):
    """Independently reconstruct the Confirmation and certification decisions."""
    registration = read_document(registration)
    expected_lock_digest = _lock_pin(registration, expected_lock_digest)
    rejected = PromotionStatus.REJECTED
    if type(certificate) is not IncrementalOverlayCertificationVerdict:
        return dict(status=rejected, failed_gates=["certificate_type"])
    try:
        confirmation_report = read_document(confirmation_report)
        validate_confirmation_report(confirmation_report, registration, expected_lock_digest=expected_lock_digest)
    except _INVALID_INPUT as exc:
        return dict(status=rejected, failed_gates=["registration_or_confirmation"], error=str(exc))
    c = certificate
    try:
        c.validate_statistics(expected_assignment_map_digest=expected_assignment_map_digest,
                              expected_assignment_map=expected_assignment_map)
        if (not all(x is True for x in (c.assignment_map_verified, c.four_edges_verified, c.causal_clocks_verified))
                or c.approved is not True or c.failed_gates != ()
                or c.policy_digest != confirmation_report["winner_active_policy_seal"]
                or c.protocol_digest != OVERLAY_PROTOCOL_V2_DIGEST or c.retention_contract != "option_b"
                or c.retention_report.incremental_B_pass is not True
                or c.harm_confidence != .995 or c.efficacy_confidence != .975 or c.exposure_confidence != .95
                or c.max_exposure_harm != .25 or c.coupling_guaranteed_by_design is not False
                or c.exposure_bound.n_total != 120 or c.exposure_bound.n_coupling_failures != 0
                or c.exposure_bound.conditional_harm_unknown is not False or c.exposure_bound.ucb_harm > .25
                or c.incremental_harm_atoms or c.extra_native_harm_atoms
                or any(row.n_roots != 120 or row.n_episodes != 480 or row.delta_limit != .05
                       or row.protected_harm_count or row.newly_lost or not 0 <= row.harm_ucb <= .05
                       or regime == "E" and not row.delta_lower > 0 for regime, row in c.regime_reports.items())):
            raise ValueError("unverified incremental certification")
    except _INVALID_INPUT as exc:
        return dict(status=rejected, failed_gates=["certificate"], error=str(exc))
    failed = [key for key, ok in (("support_ok", support_ok), ("legality", legality_ok)) if ok is not True]
    for key in ("c_n", "c_r"):
        if not isinstance(burden_report, Mapping) or not _bounded(burden_report.get(key), 0, .05):
            failed.append(key)
    return dict(status=rejected if failed else PromotionStatus.CERTIFIED_WITHIN_SCOPE, failed_gates=failed)


def _dual_rows(panels, edges, digest, roots=None):
    for key, panel in sorted(panels.items()):
        episode, root, regime = "/".join(key), key[0], key[1]
        family = panel["B0"]["family_uid"]

        def comparison(name, left, right):
            ref, trial = panel[left], panel[right]
            atoms = extract_harm_atoms(episode, family, regime, ref["contact_profile"], trial["contact_profile"],
                                       ref_safe=ref["safe"], cand_safe=trial["safe"])
            pair = PairedEpisodeOutcome(
                episode, root, regime, ref["safe"], trial["safe"], False, edges[name][episode],
                protected_harm=bool(atoms), rescue_eligible=ref["rescue_eligible"],
                ref_first_contact_tick=ref["contact_profile"].first_tick)
            return pair, atoms

        native, harms = comparison("native_to_candidate", "B0", TREE)
        emergency, incremental = comparison("emergency_to_candidate", "B0_emg", TREE)
        edge, inherited = comparison("native_to_emergency", "B0", "B0_emg")
        b5, _ = comparison("native_to_b5", "B0", "B5")
        if regime in ("E", "E_R") and _verified_win(b5):
            b5 = replace(b5, b5_rescued=True)
        identity = None
        if roots is not None:
            scenario = roots[root]
            identity = (family, scenario["corridor_uid"], root, scenario["mechanism"], regime, key[2],
                        scenario["criticality_stratum"], make_packet_digest(scenario["criticality_profile"]))
        yield DualReferenceEpisodeOutcome(native, emergency, b5, _verified_win(native), incremental,
                                          harms, inherited, family, digest, emergency_native_pair=edge,
                                          assignment_identity=identity)


def aggregate_overlay(paths, manifest, partition, *, registration, confirmation_report, tree_and_support_paths,
                      selection_lock=None, expected_lock_digest=None, attempt_audit=None):
    """Adjudicate one registered arm. Selection ranking is a separate all-candidate operation."""
    from .cert_cohort_adapter import build_cert_expected_assignment_map

    if partition == "selection":
        raise ValueError("Selection-16 must be adjudicated across all three frozen entrants via "
                         "evaluate_overlay_selection_only()")
    registration = read_document(registration)
    reg = validate_overlay_registration(registration)
    reg_digest = _registration_digest(registration)
    confirmation = read_document(confirmation_report)
    tree, support = tree_and_support_paths
    if not tree or not support:
        raise ValueError("incremental evaluation requires tree and support artifacts")
    assert_no_forbidden_eval_path(support)
    support_hash = sha256(Path(support).read_bytes()).hexdigest()
    names = [k for k, entry in reg["entrants"].items() if entry["leaf_support_sha256"] == support_hash]
    if len(names) != 1:
        raise ValueError("unregistered or ambiguous candidate")
    name, = names
    if partition in ("unopened_confirmation", "replication_sealed", "certification"):
        lock = read_document(selection_lock)
        if not isinstance(lock, Mapping):
            raise ValueError("sealed aggregation requires a selection lock")
        lock = lock.get("selection_lock", lock)
        if _verify_lock(lock, reg, reg_digest, expected_lock_digest) != name:
            raise ValueError("locked candidate substitution")
        expected_lock_digest = lock["selection_lock_digest"]
    if confirmation is not None:
        if _verify_confirmation(confirmation, reg, reg_digest, expected_lock_digest) != name:
            raise ValueError("confirmation winner substitution")
    authority = verify_support(reg["entrants"][name], (tree, support))
    design = OverlayPanel(partition, manifest, registration=reg, attempt_audit=attempt_audit)
    assignments = build_cert_expected_assignment_map(manifest) if partition == "certification" else None
    raw = []
    panels, seals, parity = design.load(paths, ARMS, candidate=name, support=authority, raw_harms=raw)
    report, pairs = design.evaluate(panels, support_ok=bool(authority))
    report.update(scope="Incremental overlay", partition=partition, failed_runs=[], conflicts=[], parity=parity,
                  raw_contact_harms=raw, raw_contact_count=len(raw), **attempt_report(design.attempts),
                  policy_seals={arm: seal.digest() for arm, seal in seals.items()})
    if partition == "certification":
        seal = seals[TREE]
        certificate = certify_incremental_overlay_policy(
            seal, _dual_rows(panels, pairs, seal.digest(), design.roots), expected_assignment_map=assignments,
            require_emergency_native_pair=True, delta_by_regime=dict.fromkeys(REGIMES, .05),
            **JOINT_95_CERT_ALLOCATION)
        if certificate.retention_report.to_dict() != report["retention_report"]:
            raise ValueError("inconsistent native retention across screen and certificate")
        report.update(incremental_certification=certificate.to_dict(), cert_allocation="joint_95",
                      cert_confidences=JOINT_95_CERT_ALLOCATION, cert_file_sha256=manifest["file_sha256"],
                      cert_canonical_sha256=manifest["canonical_sha256"],
                      sampling_frame_digest=manifest["sampling_frame_digest"])
        if confirmation is not None:
            report["release"] = evaluate_incremental_overlay_release(
                confirmation, certificate, registration=registration, burden_report=report["burden_report"],
                expected_assignment_map_digest=assignment_map_digest(assignments), expected_assignment_map=assignments,
                expected_lock_digest=expected_lock_digest,
                legality_ok=report["legality_ok"], support_ok=report["support_ok"])
    return report


class OverlayPanelV3(OverlayPanel):
    """Reuse the audited trajectory reader with a separately verified v3 design."""

    def __init__(self, partition, manifest, registration, *, attempt_audit=None):
        self.stage, self.manifest, self.registration = partition, manifest, registration
        self.stack = self.archived = None
        self.shard_evidence_digests = []
        self.references, self.reference_trajectory_digests = {}, {}
        self.attempts = [] if attempt_audit is None else attempt_audit
        rows = _scripts().matrix._partition_roots(manifest, partition)
        self.roots = {str(row["root_id"]): row for row in rows}
        self.family_count = len({r["family_uid"] for r in rows})
        regimes = OVERLAY_PROTOCOL_V3_SPEC["regimes"][partition]
        self.expected = {(root, r, "exogenous") for root in self.roots for r in regimes}

    def load(self, paths, arms, **kwargs):
        # Pin exact file bytes (including gzip members and discarded attempts),
        # independently of filenames, ordering and the decoded PASS records.
        files = [Path(path) for path in _paths(paths)]
        for path in files:
            assert_no_forbidden_eval_path(path)
        before = [path.stat() for path in files]
        result = super().load(files, arms, **kwargs)
        for path, initial in zip(files, before):
            digest = sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            final = path.stat()
            if (not os.path.samestat(initial, final) or initial.st_size != final.st_size
                    or initial.st_mtime_ns != final.st_mtime_ns or initial.st_ctime_ns != final.st_ctime_ns):
                raise ValueError("v3 shard changed during collection")
            self.shard_evidence_digests.append(digest.hexdigest())
        return result

    def _observed_trajectory(self, row, digest):
        from .contact_adjudication import extract_contact_profile
        from .ipc_protocol import _EGO_OPTIONAL
        from .overlay_v3 import _check_trajectory_bounds, _trajectory_source_digest
        run = row["run"]
        decisions = run["decisions"]
        geometry = set(_EGO_OPTIONAL)
        end = decisions[-1]["applied_frame"]
        if (any(type(run.get(k)) is not list for k in ("collisions", "scene_contacts"))
                or any(c["frame"] > end for k in ("collisions", "scene_contacts") for c in run[k])):
            raise ValueError("incomplete or out-of-horizon v3 contact log")
        if (run["follower_cohort"] != self.registration["follower_cohort"]
                or run.get("include_lane_geometry") is not True
                or any(not geometry.issubset(d["observation"]["ego"]) for d in decisions)):
            raise ValueError("unexpected v3 follower cohort or missing lane geometry")
        trajectory = dict(n_ticks=len(decisions), observation_start_frame=run["timeline"]["observation_start_frame"],
                          first_decision_frame=decisions[0]["frame"], last_applied_frame=end,
                          attempt_uid=row["attempt_uid"], trajectory_payload_digest=digest)
        _check_trajectory_bounds(trajectory, row["safe"])
        events = extract_contact_profile(run).raw_events
        if row["safe"] and events:
            raise ValueError("collision marked safe")
        snapshots = run.get("snapshots")
        if (not snapshots or not isinstance(snapshots[-1], Mapping)
                or type(snapshots[-1].get("frame")) is not int or snapshots[-1]["frame"] != end):
            raise ValueError("missing snapshot at the last applied frame")
        trajectory["trajectory_source_digest"] = _trajectory_source_digest(trajectory, events)
        return trajectory

    def evaluate(self, panels, *, support_ok):
        from .overlay_v3 import evaluate_panel_v3
        return evaluate_panel_v3(self, panels, support_ok=support_ok)


# Keep the original entry points, protocol and historical execution comparison intact.
from .tree_promotion import OVERLAY_PROTOCOL_V3_DIGEST, OVERLAY_PROTOCOL_V3_SPEC
from .overlay_v3 import (
    aggregate_overlay_v3, build_cross_manifest_exclusion_evidence_v3, compute_stage_manifest_digest_v3,
    evaluate_incremental_overlay_release_v3, evaluate_locked_overlay_confirmation_v3,
    evaluate_locked_overlay_replication_v3, evaluate_overlay_selection_v3,
    preflight_overlay_v3, validate_confirmation_report_v3, validate_overlay_registration_v3,
    validate_replication_report_v3, validate_selection_lock_v3,
)
