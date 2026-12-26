"""Offline Turn 8 DEV replay and execution-equivalent seal migration.

All six archived manifests are immutable. The new manifests change only the
source hashes and git revision. This command never collects simulator data.
For a Gitless worker, export the full execution_equivalence(PROJECT) result
from the reviewed checkout, then pass it via --execution-equivalence-json.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from hegel_contingency.certification import JOINT_95_CERT_ALLOCATION
from hegel_contingency.canonical import canonical_digest
from hegel_contingency import overlay_screen
from hegel_contingency.firewall import assert_no_forbidden_eval_path
from hegel_contingency.overlay_screen import (
    COMPARATORS, ENTRANTS, PIN, PROJECT, STAGE_CELLS, compute_runtime_dependency_digest, execution_equivalence,
    attempt_report, migrate_policy_seals, read_document, readjudicate_panel, source_hashes_at,
)
from hegel_contingency.tree_promotion import OVERLAY_PROTOCOL_V2_DIGEST


DEFAULT_WORKERS = min(4, os.cpu_count() or 1)
# canonical_digest(source_hashes_at(PROJECT, PIN)), obtained from the evaluated Git tree.
PIN_SOURCE_DIGEST = "d1edfb6f5eb383b13c94bb5bcff9e7aca6f0f703cd49a3d7b873d8a9a1f94ca5"


def _execution_proof(old_commit, path):
    if path is None:
        return execution_equivalence(PROJECT, old_commit)
    proof = read_document(path)
    old, live = proof["old_sources"], source_hashes_at(PROJECT, None)
    if (old_commit != PIN or proof["old_commit"] != PIN or canonical_digest(old) != PIN_SOURCE_DIGEST
            or not re.fullmatch("[0-9a-f]{40}", proof["new_commit"]) or proof["new_commit"] == "0"*40
            or proof["new_sources"] != live):
        raise ValueError("execution equivalence proof differs from pinned or on-disk sources")
    changed = sorted(k for k in old.keys() | live.keys() if old.get(k) != live.get(k))
    runtime = overlay_screen._runtime_digest(old)
    if (proof["changed_source_files"] != changed or proof["runtime_dependency_digest"] != runtime
            or overlay_screen._runtime_digest(live) != runtime):
        raise ValueError("inconsistent execution equivalence proof or runtime drift")
    return {key: proof[key] for key in (*overlay_screen._PROOF_FIELDS, "old_sources", "new_sources")}


def _shards(value):
    if isinstance(value, (list, tuple)):
        return [shard for entry in value for shard in _shards(entry)]
    assert_no_forbidden_eval_path(value)
    path = Path(value)
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.is_file() and p.name.endswith((".jsonl", ".jsonl.gz")))
    else:
        paths = [path] if path.is_file() else []
    if not paths:
        raise ValueError(f"missing DEV shards at {path}")
    return paths


def readjudicate_dev_overlays(*, dev_crit_manifest, discover_manifest, crit_ref_dir, discover_ref_dir,
                              crit_candidates, discover_candidates, tree_and_support_paths,
                              excluded_root_ids, old_commit=PIN, execution_equivalence_json=None,
                              workers=DEFAULT_WORKERS):
    """Read each shared reference panel once. Never replace archived policy seals."""
    attempts = []
    try:
        if any(set(group) != set(ENTRANTS) for group in (crit_candidates, discover_candidates, tree_and_support_paths)):
            raise ValueError("both DEV panels and support must cover exactly the three shortlisted entrants")
        if type(workers) is not int or workers < 1:
            raise ValueError("--workers must be a positive integer")
        proof = _execution_proof(old_commit, execution_equivalence_json)
        with (ProcessPoolExecutor(max_workers=min(workers, len(ENTRANTS) + len(COMPARATORS)))
              if workers > 1 else nullcontext()) as executor:
            result = _replay(dev_crit_manifest, read_document(discover_manifest), crit_ref_dir, discover_ref_dir,
                             crit_candidates, discover_candidates, tree_and_support_paths,
                             tuple(excluded_root_ids), proof, attempts, executor)
    except overlay_screen._INVALID_INPUT as exc:
        return overlay_screen._invalid(exc, attempts)
    return dict(result, **attempt_report(attempts))


def _replay(dev_crit_manifest, discover_manifest, crit_ref_dir, discover_ref_dir,
            crit_candidates, discover_candidates, tree_and_support_paths, excluded_root_ids, proof, attempts, executor):
    dev_crit_manifest = read_document(dev_crit_manifest)
    selected = overlay_screen.manifest_families(discover_manifest, "selection")
    confirmation = overlay_screen.manifest_families(discover_manifest, "unopened_confirmation")
    evidence = {name: {} for name in ENTRANTS}
    archived = {}
    for stage, manifest, refs, candidates in (
            ("dev_criticality", dev_crit_manifest, crit_ref_dir, crit_candidates),
            ("discover", discover_manifest, discover_ref_dir, discover_candidates)):
        overlay_screen.check_dev_exclusion(stage, manifest, overlay_screen.manifest_families(manifest, stage),
                                           selected | confirmation, discover_manifest["sha256"])
        shards = {name: _shards(path) for name, path in candidates.items()}
        results = readjudicate_panel(stage, manifest, _shards(refs), shards, tree_and_support_paths, archived,
                                     excluded_root_ids=excluded_root_ids if stage == "dev_criticality" else (),
                                     attempt_audit=attempts, executor=executor)
        for name in ENTRANTS:
            report = results[name]
            if report["cells_per_arm"] != STAGE_CELLS[stage]:
                raise ValueError("incomplete DEV panel")
            evidence[name][stage] = report
    table = migrate_policy_seals(archived, proof)
    entrants = {name: dict(identity) for name, identity in overlay_screen.AUTHORITATIVE_5664036_ENTRANTS.items()}
    for name in ENTRANTS:
        for report in evidence[name].values():
            if any(report[k] != v for k, v in entrants[name].items()):
                raise ValueError("archived DEV qualification identity changed between panels")
            # Keep the archived seal in original_policy_seal and bind its verified successor.
            report["active_policy_seal"] = table[name]["new_policy_seal"]
    # A replay supplies evidence for registration. It cannot attest the independent
    # freeze, launch environment, tests, or stop rules needed for a Selection lock.
    registration = dict(
        schema="turn8-overlay-registration/1", entrants=entrants, seal_migration=table,
        status="REVIEW_DRAFT_NOT_A_LAUNCH_AUTHORIZATION",
        comparator_seals=dict(overlay_screen.AUTHORITATIVE_5664036_COMPARATORS),
        active_seals={name: row["new_policy_seal"] for name, row in table.items()},
        preset="joint_95", **JOINT_95_CERT_ALLOCATION, eps_n=.05, eps_r=.05,
        protocol_digest=OVERLAY_PROTOCOL_V2_DIGEST)
    qualified = all(r["status"] == "QUALIFIED_STANDALONE_OVERLAY" for pair in evidence.values() for r in pair.values())
    return dict({k: v for k, v in proof.items() if k not in ("old_sources", "new_sources")}, seal_migration=table,
                status="READJUDICATED_DEV_PASS" if qualified else "STOP_INVALID_PANEL",
                dual_dev_evidence=evidence, registration=registration, excluded_root_ids=sorted(excluded_root_ids),
                selection_family_uids=sorted(selected), confirmation_family_uids=sorted(confirmation))


def _named_paths(items, *, support=False):
    paths = {}
    for item in items:
        name, _, value = item.partition("=")
        if not name or support and name in paths or not value:
            raise ValueError("expected NAME=PATH and one support pair per entrant")
        if support:
            tree, _, leaf_support = value.partition(":")
            if not tree or not leaf_support:
                raise ValueError("expected NAME=TREE_PATH:SUPPORT_PATH")
            paths[name] = Path(tree), Path(leaf_support)
        else:
            paths.setdefault(name, []).append(Path(value))
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dev-crit-manifest", "discover-manifest", "crit-ref-dir", "discover-ref-dir", "out-json"):
        parser.add_argument("--" + option, required=True, type=Path)
    for option in ("crit-candidate", "discover-candidate", "tree-support"):
        parser.add_argument("--" + option, required=True, action="append")
    parser.add_argument("--old-commit", default=PIN)
    parser.add_argument("--execution-equivalence-json", type=Path,
                        help="execution_equivalence() output for a matching checkout without Git")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="parallel policy readers per DEV panel (1 for sequential replay)")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--crit-exclude-roots", help="frozen root IDs, e.g. 16-19,52-55,72-75")
    scope.add_argument("--crit-ledger", type=Path, help="loop ledger.json with excluded_root_ids")
    args = parser.parse_args(argv)
    assert_no_forbidden_eval_path(args.out_json)
    if args.crit_ledger:
        ledger = read_document(args.crit_ledger)
        manifest_digest = read_document(args.dev_crit_manifest)["sha256"]
        if ledger.get("manifest_sha256", manifest_digest) != manifest_digest:
            raise ValueError("Criticality ledger manifest mismatch")
        excluded = ledger["excluded_root_ids"]
    else:
        from run_carla_dev12_matrix import parse_roots
        excluded = parse_roots(args.crit_exclude_roots, 96)
    result = readjudicate_dev_overlays(
        dev_crit_manifest=args.dev_crit_manifest, discover_manifest=args.discover_manifest,
        crit_ref_dir=args.crit_ref_dir, discover_ref_dir=args.discover_ref_dir,
        crit_candidates=_named_paths(args.crit_candidate), discover_candidates=_named_paths(args.discover_candidate),
        tree_and_support_paths=_named_paths(args.tree_support, support=True), old_commit=args.old_commit,
        excluded_root_ids=excluded, execution_equivalence_json=args.execution_equivalence_json,
        workers=args.workers)
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
    # A replay output must never overwrite a manifest, shard or artifact.
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    return 0 if result["status"] == "READJUDICATED_DEV_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
