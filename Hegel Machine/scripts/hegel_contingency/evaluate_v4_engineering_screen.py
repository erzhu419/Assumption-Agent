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
import re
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


def _discover_rounds(directory, ledger):
    """Read only the numbered files committed to by the Discover ledger."""
    records = ledger.get("rounds")
    if not isinstance(records, list) or not 1 <= len(records) <= 3:
        raise ValueError("invalid Discover rounds")
    for k, record in enumerate(records):
        path = directory / f"round_{k}.json"
        if (not isinstance(record, dict) or not record.get("sha256")
                or record.get("file") != path.name or record.get("round") != k):
            raise ValueError("inconsistent Discover round")
        row = _read(path, record["sha256"])
        if row.get("round") != k or not row.get("status") or record.get("status") != row["status"]:
            raise ValueError("inconsistent Discover round")
        yield row


def _admission(directory, manifest):
    """Replay the last admission, including when later rounds kept the winner."""
    ledger = _read(directory / "ledger.json")
    for field in ("b0_seal_digest", "b5_seal_digest"):
        digest = ledger.get(field)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"missing or invalid Discover {field}")
    if (ledger["partition"] != "discover" or ledger["timing"] != "exogenous"
            or tuple(ledger["regimes"]) != loop.REGIMES
            or ledger["manifest_sha256"] != manifest["sha256"]
            or ledger["follower_cohort"] not in matrix.FOLLOWER_COHORTS
            or any(ledger["carla_versions"][k].split("-")[0] != "0.9.15" for k in ("client", "server"))):
        raise ValueError("invalid Discover ledger or manifest")
    winner = winner_index = None
    admitted_pairs = []
    for k, row in enumerate(_discover_rounds(directory, ledger)):
        if k == 0 and row.get("t0_qualification", {}).get("status") == PromotionStatus.QUALIFIED_T0:
            winner = dict(row, status=PromotionStatus.QUALIFIED_T0,
                          policy_digest=row["incumbent_policy_digest"],
                          candidate_sha256=row["parent_sha256"], tree_sha256=row["parent_sha256"],
                          support_sha256=row["parent_support_sha256"], promotion=row["t0_qualification"],
                          b0_emg=row.get("incumbent_b0_emg"), candidate=row["incumbent"])
            winner_index = 0
        if row["status"] == PromotionStatus.ADMITTED_FOR_DEV:
            admitted_pairs.append(row.get("parent_coupling"))
            winner, winner_index = row, k + 1
        elif k == 0 and row["status"] == PromotionStatus.QUALIFIED_T0:
            winner, winner_index = row, 0
    if (not winner or not winner.get("policy_digest") or not winner["support_sha256"]
            or winner["candidate_sha256"] != winner["tree_sha256"]
            or winner["support_sha256"] != ledger["leaf_support_sha256"]):
        raise ValueError("no seal-bound Discover admission for the frozen winner")

    version = ledger["library_version"]
    rounds = ledger["rounds"]
    tree = _read(directory / f"T_{len(rounds)}.json")
    support = _read(directory / f"leaf_support_{len(rounds)}.json", winner["support_sha256"])
    compiled = loop.compile_tree(tree, library_version=version, allow_priority=False)
    if (compiled.tree_sha256 != ledger["tree_sha256"] or compiled.tree_sha256 != winner["tree_sha256"]
            or support["tree_sha256"] != compiled.tree_sha256
            or support["compiled_bytecode_digest"] != compiled.compiled_bytecode_digest):
        raise ValueError("unbound Discover tree or support")
    if "admitted_status" in ledger and (
            ledger["admitted_status"] != winner["status"] or ledger["admitted_round"] != winner_index
            or ledger["admitted_policy_digest"] != winner["policy_digest"]
            or ledger["admitted_tree"] != tree or ledger["admitted_support"] != support):
        raise ValueError("inconsistent frozen Discover admission")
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
    emergency = winner.get("b0_emg")
    if emergency is not None:
        emergency = [DevEpisodeOutcome(**e) for e in emergency]
    initial = winner["status"] == PromotionStatus.QUALIFIED_T0
    for pairs in admitted_pairs:
        if not isinstance(pairs, dict) or pairs.keys() != expected.keys() or any(
                not isinstance(p, dict) or p.get("coupled_through_divergence") is not True
                for p in pairs.values()):
            raise ValueError("uncoupled Discover candidate and parent")
    entry = loop._dev_gate(parent, trial, b0, b5=ledger["b5_rescue_ids"],
                           noncontact_failures=noncontact, qualify_t0=initial, b0_emg=emergency,
                           support_ok=loop._support_ok(tree, support, version), panel_complete=True)
    if entry.status != winner["status"] or loop._json(loop._ledger(entry)) != winner["promotion"]:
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
        loop._verify_trajectory(root, run, metrics, partition, rescue_eligible=row.get("rescue_eligible"))
        if (run["source_manifest_digest"] != manifest["sha256"]
                or run["seed"] != matrix.fixtures.SEED + root["root_id"]
                or run["prehistory_s"] != root["prehistory_s"]
                or run["follower_cohort"] != ledger["follower_cohort"]
                or run["versions"] != ledger["carla_versions"] or seal["code_commit"] != ledger["code_commit"]
                or loop.canonical_digest(seal["sources"]) != ledger["sources_sha256"]):
            raise ValueError(f"unbound {partition} stack or scenario")
        if (metrics["script_executed"] is not True or metrics["follower_tracking_ok"] is not True
                or not matrix._follower_tracking_ok(row["regime"], run["timeline"], metrics)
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
    for comparator in ("B0", "B5"):
        field = comparator.lower() + "_seal_digest"
        if comparator in arms and seals[comparator].digest() != ledger.get(field):
            raise ValueError(f"{partition} {comparator} PolicySeal disagrees with Discover")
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


def _verify_admitted_area(points, ledger):
    area = tree_promotion.compute_admitted_aulc(points)
    score = ledger.get("AULC_admitted")
    if type(score) not in (float, int) or not isfinite(score) or abs(area - score) > 1e-12:
        raise ValueError("admitted area disagrees with checkpoint ledger")
    return area


def _verified_admitted_curve(directory, ledger):
    """Replay the native fallback, optional T0 qualification and each accepted edit."""
    points = ledger.get("admitted_curve")
    if not isinstance(points, list) or not points or points[0] != [0, 0.]:
        raise ValueError("admitted_curve must start at the native B0 fallback")
    expected, scores = [[0, 0.]], []
    first = None
    budgets = ledger["cumulative_rollouts"]
    for k, row in enumerate(_discover_rounds(directory, ledger)):
        budget = row.get("cumulative_rollouts")
        if type(budget) is not int or budget != budgets[k + 1] or row.get("V_k") != ledger["V_k"][k + 1]:
            raise ValueError("Discover round and rollout checkpoints disagree")
        if k == 0:
            qualification, cost = row.get("t0_qualification"), row.get("qualification_budget")
            if (not isinstance(qualification, dict) or type(cost) is not int or not 0 < cost <= budget
                    or qualification.get("status") not in (PromotionStatus.QUALIFIED_T0, PromotionStatus.REJECTED)
                    or qualification.get("safety_score") != ledger["V_k"][0]):
                raise ValueError("invalid Discover T0 qualification")
            if qualification["status"] == PromotionStatus.QUALIFIED_T0:
                expected.append([cost, qualification.get("S_balanced")])
                first = cost
            scores.append(expected[-1][1])
        if row["status"] == PromotionStatus.ADMITTED_FOR_DEV:
            promotion = row.get("promotion")
            if not isinstance(promotion, dict) or promotion.get("status") != row["status"]:
                raise ValueError("invalid Discover admission")
            expected.append([budget, promotion.get("S_balanced")])
            if first is None:
                first = budget
        elif row["status"] not in (PromotionStatus.REJECTED, "NO_ADMISSIBLE_PROPOSAL"):
            raise ValueError("invalid Discover round status")
        elif budget > expected[-1][0]:
            expected.append([budget, expected[-1][1]])
        scores.append(expected[-1][1])
        if (row.get("S_balanced_k") != scores[-1]
                or row.get("time_to_first_admission", first) != first):
            raise ValueError("inconsistent admitted score or time in Discover round")
        _verify_admitted_area(expected, row)
    if (len(scores) != len(budgets) or points != expected or ledger.get("S_balanced_k") != scores
            or "time_to_first_admission" not in ledger or ledger["time_to_first_admission"] != first):
        raise ValueError("admitted_curve or first admission disagrees with Discover rounds")
    return points, _verify_admitted_area(points, ledger)


def compare_aulc_dirs(directories):
    curves, ledgers = {}, {}
    cohort = None
    fields = ("partition", "regimes", "timing", "manifest_sha256", "discover_root_ids",
              "follower_cohort", "code_commit", "sources_sha256", "b0_b5_sha256",
              "monitor_version", "conditional_recovery")
    for directory in directories:
        ledger = _read(directory / "ledger.json")
        if (any(not ledger.get(k) for k in fields if k != "conditional_recovery")
                or type(ledger.get("conditional_recovery")) is not bool
                or not isinstance(ledger["discover_root_ids"], list)):
            raise ValueError("incomplete Discover cohort or manifest")
        identity = {k: ledger[k] for k in fields}
        if cohort is None:
            cohort = identity
        elif cohort != identity:
            raise ValueError("mismatched Discover cohort, manifest or reference stack")
        arm = ledger["arm_name"]
        if arm in curves:
            raise ValueError("duplicate arm name")
        scores = [-inf if v == "-inf" else v for v in ledger["V_k"]]
        curves[arm] = list(zip(ledger["cumulative_rollouts"], scores, strict=True))
        ledgers[arm] = directory, ledger
    report = matched_budget_aulc(curves)
    common = report["B_common"]
    for arm, (directory, ledger) in ledgers.items():
        row = report["arms"][arm]
        row["AULC"] = row["equal_k_aulc"]
        points, area = _verified_admitted_curve(directory, ledger)
        row["AULC_admitted"] = area
        row["matched_budget_aulc_admitted"] = tree_promotion.compute_admitted_aulc(
            [(b, s) for b, s in points if b <= common] or [(0, 0.)], final_budget=common)
    return report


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
