"""Read-only V4 engineering screen or three-round Discover AULC comparison.

Supply --discover-dir (the online loop output), --manifest-v2, --official-xmls,
--selection-shard and --confirmation-shard. Each exogenous matrix needs B0 and
HEGEL_TREE, plus B5 on Unopened Confirmation. Shards may be split across files.
Alternatively use --compare-aulc-dirs DIR DIR ... to compare Discover ledgers.
"""
import argparse
from hashlib import sha256
import json
from math import inf, isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_v4_online_hegel_loop as loop
from hegel_contingency import dev_manifest_v2, tree_promotion
from hegel_contingency.certification import REGIMES
from hegel_contingency.firewall import assert_no_forbidden_eval_path
from hegel_contingency.tree_promotion import DevEpisodeOutcome, PromotionStatus

matrix = loop.matrix
ARM = loop.ARM


def _read(path, expected_sha=None):
    assert_no_forbidden_eval_path(path)
    raw = path.read_bytes()
    if expected_sha is not None and sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Discover digest mismatch for {path.name}")
    return matrix.decode_msg(raw)


def _admission(directory, manifest):
    """Replay the last admission, including when later rounds kept the winner."""
    ledger = _read(directory / "ledger.json")
    rounds = ledger["rounds"]
    if (ledger["partition"] != "discover" or ledger["timing"] != "exogenous"
            or tuple(ledger["regimes"]) != loop.REGIMES or not 1 <= len(rounds) <= 3
            or ledger["manifest_sha256"] != manifest["sha256"]
            or ledger["follower_cohort"] not in matrix.FOLLOWER_COHORTS
            or any(ledger["carla_versions"][k].split("-")[0] != "0.9.15" for k in ("client", "server"))):
        raise ValueError("invalid Discover ledger or manifest")
    winner = None
    for k, record in enumerate(rounds):
        path = directory / f"round_{k}.json"
        row = _read(path, record["sha256"])
        if (not record["sha256"] or record["file"] != path.name or record["round"] != k or row["round"] != k
                or record["status"] != row["status"]):
            raise ValueError("inconsistent Discover round")
        if row["status"] == PromotionStatus.ADMITTED_FOR_DEV:
            winner = row
    if (not winner or not winner.get("policy_digest") or not winner["support_sha256"]
            or winner["candidate_sha256"] != winner["tree_sha256"]
            or winner["support_sha256"] != ledger["leaf_support_sha256"]):
        raise ValueError("no seal-bound Discover admission for the frozen winner")

    version = ledger["library_version"]
    tree = _read(directory / f"T_{len(rounds)}.json")
    support = _read(directory / f"leaf_support_{len(rounds)}.json", winner["support_sha256"])
    compiled = loop.compile_tree(tree, library_version=version, allow_priority=False)
    if (compiled.tree_sha256 != ledger["tree_sha256"] or compiled.tree_sha256 != winner["tree_sha256"]
            or support["tree_sha256"] != compiled.tree_sha256
            or support["compiled_bytecode_digest"] != compiled.compiled_bytecode_digest):
        raise ValueError("unbound Discover tree or support")
    b0, parent, trial = ([DevEpisodeOutcome(**e) for e in winner[name]]
                         for name in ("b0", "incumbent", "candidate"))
    # Discover may use a subset of scenarios, always crossed with all four regimes.
    ids = {e.episode_id.split("/")[0] for e in b0}
    expected = {f"{r['root_id']}/{regime}/exogenous": (r["family_uid"], regime)
                for r in matrix._partition_roots(manifest, "discover") if str(r["root_id"]) in ids
                for regime in loop.REGIMES}
    noncontact = set(winner["noncontact_failures"])
    if ({e.episode_id: (e.root_id, e.regime) for e in b0} != expected
            or noncontact.difference(e.episode_id for e in b0 if not e.safe)
            or noncontact.intersection(ledger["b5_rescue_ids"])):
        raise ValueError("invalid Discover panel or rescue eligibility")
    entry = loop._dev_gate(parent, trial, b0, b5=ledger["b5_rescue_ids"],
                           noncontact_failures=noncontact,
                           support_ok=loop._support_ok(tree, support, version), panel_complete=True)
    if entry.status != PromotionStatus.ADMITTED_FOR_DEV or loop._json(loop._ledger(entry)) != winner["promotion"]:
        raise ValueError("Discover promotion does not replay")
    return ledger, entry, winner["policy_digest"]


def _partition(paths, manifest, partition, ledger, policy_digest):
    selection = partition == "selection"
    roots = {str(r["root_id"]): r for r in matrix._partition_roots(manifest, partition)}
    if len(roots) != (16 if selection else 48):
        raise ValueError(f"wrong manifest size for {partition}")
    expected = {(rid, regime, "exogenous") for rid in roots
                for regime in (loop.REGIMES if selection else REGIMES)}

    def verify(row):
        key = str(row["root_id"]), row["regime"], row["timing"]
        root = roots.get(key[0])
        if (row["status"] != "PASS" or key not in expected or row["root"] != root
                or row.get("partition", partition) != partition or "regimes" in row
                or row["mechanism"] != root["mechanism"] or row["arm"] not in ("B0", "B5", ARM)):
            raise ValueError(f"failed or unexpected {partition} episode")
        run, seal, metrics = row["run"], row["seal"], row["metrics"]
        if (run["source_manifest_digest"] != manifest["sha256"]
                or run["seed"] != matrix.fixtures.SEED + root["root_id"]
                or run["prehistory_s"] != root["prehistory_s"]
                or run["follower_cohort"] != ledger["follower_cohort"]
                or run["versions"] != ledger["carla_versions"] or seal["code_commit"] != ledger["code_commit"]
                or loop.canonical_digest(seal["sources"]) != ledger["sources_sha256"]):
            raise ValueError(f"unbound {partition} stack or scenario")
        if (metrics["script_executed"] is not True or metrics["follower_tracking_ok"] is not True
                or not matrix._follower_tracking_ok(row["regime"], run["timeline"], metrics)
                or any(t["observation"]["decision_ns"] != i * 50_000_000 for i, t in enumerate(run["decisions"]))
                or row["safe"] != matrix._adjudicate(run, metrics, seal["settings"])):
            raise ValueError(f"unverified {partition} outcome")
        if row["arm"] == ARM and (
                run["authority_mode"] != "CALIBRATED_GUARD"
                or run["config"]["library_version"] != ledger["library_version"]
                or run["tree_sha256"] != ledger["tree_sha256"]
                or run["support_digest"] != ledger["leaf_support_sha256"]):
            raise ValueError(f"unbound {partition} tree or support")

    panels, seals, _, failed = matrix._load_panels(paths, on_row=verify)
    arms = {"B0", ARM}
    if not selection or "B5" in seals:
        arms.add("B5")
    if failed or set(panels) != expected or any(set(p) != arms for p in panels.values()):
        raise ValueError(f"incomplete {partition} pairs")
    if seals[ARM].digest() != policy_digest:
        raise ValueError(f"{partition} PolicySeal disagrees with Discover")
    if any(not trial["coupling"].coupled_through_divergence
           for panel in panels.values() for arm, trial in panel.items() if arm != "B0"):
        raise ValueError(f"uncoupled {partition} pairs")
    return panels, seals


def _outcomes(panels):
    b0, b5, candidate = [], [], []
    for key, panel in sorted(panels.items()):
        base, trial = panel["B0"], panel[ARM]
        identity = loop._name(key), base["family_uid"], key[1]
        b0.append(DevEpisodeOutcome(*identity, base["safe"]))
        if "B5" in panel:
            pair = matrix._paired_outcome(key, panel, "B5")
            b5.append(DevEpisodeOutcome(*identity, (base["safe"] and panel["B5"]["safe"]) or pair.b5_rescued))
        # Selection has no separate B0 argument at the screen boundary.
        harm = bool(trial["contacts"] - base["contacts"]) or (base["safe"] and not trial["safe"])
        credited = trial["safe"] and (base["safe"] or base["rescue_eligible"])
        burden = loop._burden(base, trial["motion"]) if key[1] in ("N", "R") else 0.
        candidate.append(DevEpisodeOutcome(*identity, credited, protected_harm=harm, burden=burden))
    return candidate, b0, b5


def evaluate_screen(discover_dir, manifest_v2, official_xmls, selection_shards, confirmation_shards):
    manifest = dev_manifest_v2.load_manifest_v2(manifest_v2, official_xmls=official_xmls)
    ledger, entry, digest = _admission(discover_dir, manifest)
    selection, seals = _partition(selection_shards, manifest, "selection", ledger, digest)
    confirmation, frozen = _partition(confirmation_shards, manifest, "unopened_confirmation", ledger, digest)
    if any(frozen[arm] != seal for arm, seal in seals.items()):
        raise ValueError("mixed policy seals across partitions")
    selected, _, _ = _outcomes(selection)
    confirmed, b0, b5 = _outcomes(confirmation)
    result = tree_promotion.evaluate_engineering_screen(
        entry, selected, confirmed, b0, b5, policy_digest=digest)
    return dict(status=result.status.value, policy_digest=result.policy_digest,
                selection_cells=len(selection), confirmation_cells=len(confirmation),
                missing_pairs=0, uncoupled_pairs=0)


def matched_budget_aulc(curves):
    """Map each arm's four (cumulative rollouts, V_k) points to normalized areas."""
    if len(curves) < 2:
        raise ValueError("expected at least two arms")
    for points in curves.values():
        if (len(points) != 4 or points[0][0] != 0
                or any(type(b) not in (int, float) or not isfinite(b)
                       or type(v) not in (int, float) or not (isfinite(v) or v == -inf)
                       for b, v in points)
                or any(b <= a for (a, _), (b, _) in zip(points, points[1:]))):
            raise ValueError("expected K=3 scores on increasing rollout budgets from zero")
    common = min(points[-1][0] for points in curves.values())
    arms = {}
    for name, points in curves.items():
        full = tree_promotion.compute_aulc(points, normalize=True)
        matched = full  # A protected-harm veto invalidates the entire curve.
        if full != -inf and points[-1][0] > common:
            i = next(i for i, (b, _) in enumerate(points) if b >= common)
            left, v0 = points[i - 1]
            right, v1 = points[i]
            end = v1 if right == common else v0 + (v1 - v0) * (common - left) / (right - left)
            matched = tree_promotion.compute_aulc([*points[:i], (common, end)], normalize=True)
        arms[name] = dict(final_budget=points[-1][0], equal_k_aulc=full, matched_budget_aulc=matched)
    return dict(K=3, B_common=common, arms=arms)


def compare_aulc_dirs(directories):
    curves = {}
    for directory in directories:
        ledger = _read(directory / "ledger.json")
        arm = ledger["arm_name"]
        if arm in curves:
            raise ValueError("duplicate arm name")
        scores = [-inf if v == "-inf" else v for v in ledger["V_k"]]
        curves[arm] = list(zip(ledger["cumulative_rollouts"], scores, strict=True))
    return matched_budget_aulc(curves)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--discover-dir", type=Path)
    mode.add_argument("--compare-aulc-dirs", type=Path, nargs="+")
    parser.add_argument("--manifest-v2", type=Path)
    parser.add_argument("--official-xmls", type=Path, nargs=2)
    parser.add_argument("--selection-shard", type=Path, nargs="+")
    parser.add_argument("--confirmation-shard", type=Path, nargs="+")
    args = parser.parse_args(argv)
    inputs = args.manifest_v2, args.official_xmls, args.selection_shard, args.confirmation_shard
    try:
        if args.compare_aulc_dirs:
            if any(inputs):
                parser.error("screen inputs cannot be used with --compare-aulc-dirs")
            report = compare_aulc_dirs(args.compare_aulc_dirs)
        else:
            if not all(inputs):
                parser.error("screen requires the manifest, both XMLs and both partitions")
            report = evaluate_screen(args.discover_dir, *inputs)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(loop._json(report), sort_keys=True, allow_nan=False))
    return int(report.get("status") == PromotionStatus.REJECTED)


if __name__ == "__main__":
    sys.exit(main())
